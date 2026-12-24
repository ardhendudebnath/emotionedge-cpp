# Multi-session batching: what was measured and changed

The streaming server (`emotionedge serve`) runs one live pipeline per client. The sessions share one copy of each model, and on a GPU they batch their translations. This is the work on five questions about that, B1–B5:
- **B1:** do decode caps cut translations short?
- **B2:** do finals wait behind other work?
- **B3:** do the models get in each other's way on the GPU?
- **B4:** how many sessions fit in GPU memory?
- **B5:** what do whisper small's partials cost under load?

The measurements are below. Each change shipped with its evidence; changes that didn't help were measured, written down, and left out.

All latency figures come from the real engines on one laptop (RTX 5070 Ti laptop GPU, 12 GB, on mains power, power plan "Performance"), with jfk.wav streamed at speaking pace by `bench/load_server.py`. A/Bs interleave their arms in blocks, with the same binary in both arms.

| | Question | Outcome | PR |
|---|---|---|---|
| B1 | Do decode caps cut translations short? | Yes, silently: a flat 256-token cap on finals, and loops in 19 of 44 source languages. Limits now scale with the source, every cut is reported, and cut or looping finals are retried. | #28, #34 |
| — | Where does time go with N sessions? | Load harness and baseline: throughput peaks at 10 sessions. | #29, #31 |
| B4 | How many sessions fit in GPU memory? | About 10 on 12 GB with whisper small and paced partials (B5), 12 with whisper's decoder states shared (`asr.states: 6`), 10–12 with base. Two automatic limits were built and measured, and both were wrong. `--max-sessions` is set from a load test. Warm sessions now count against it: their replacements had overflowed the card. ONNX arena growth, cuDNN's algorithm search, CTranslate2's allocator and the warm-ups were measured too, and did not lower the peak. Capping Kokoro's syntheses (`tts.max_concurrent: 2`) lowers it by 1–2 GB, but 12 sessions were served no better: an option, not the default. | #32, #52, #54, #57 |
| B3 | Do the models get in each other's way? | Yes; emotion2vec+ is the largest GPU user under load. It is now batched across sessions. Thinning its partial estimates was ruled out. | #31, #33 |
| B2 | Do finals wait behind drafts? | Yes, when sessions start at different times. Two ways of reordering NLLB's work were measured: one helped the median but hurt the tail, the other was worse. Neither ships; arrival order stays. | this report |
| B5 | What do whisper small's partials cost under load? | Most of its capacity: each re-decodes the utterance and starts a draft translation. Partials are now paced by their decode time on the GPU: 12 sessions, first audio 4.4 → 2.1 s p50, a session alone as before. Skipping partials whose audio was late helped less and was dropped. | #51 |

## Baseline: where the time goes (#29, #31)

`bench/load_server.py` streams a WAV from N clients at once or staggered (one every 700 ms). It reports, per run:
- first audio and final caption latency, caption freshness and refusals;
- NLLB wait and run times (from a `--log debug` server log);
- GPU memory;
- each stage's busy time summed over sessions (`stage_time` in the session report): a per-model profile.

Measured on 2026-11-03 with whisper base, before emotion2vec+ was batched. The re-measure with whisper small is under B4.

| Sessions | GPU memory, loaded / peak | First audio p50, sync / staggered | Utterances/s |
|---|---|---|---|
| 1 | 3.0–3.5 / 3.5 GB | 330 / 318 ms | 0.30 |
| 3 | 4.7 / 4.9 GB | 586 / 420 ms | 0.87 |
| 8 | 7.5–8.0 / 8.8 GB | 1,170 / 1,692 ms | 2.2–2.3 |
| 10 | 9.3 / 11.3 GB | 1,442–1,642 / 2,642 ms | **2.75** |
| 12 | 10.2 / 11.9 GB | 3,158–5,062 / 3,900 ms | 2.4–2.7 |
| 16 | 11.9 / 11.9 GB | 36 s / 9.2 s | 1.3 |

Busy time per stage at 8 synchronized sessions, against 1 session:

| Stage | 1 session | 8 sessions |
|---|---|---|
| emotion (emotion2vec+) | 0.8 s | **36 s** |
| translate (NLLB) | 0.6 s | 23 s |
| asr | 1.1 s | 20 s |
| consistency (emotion2vec+ on the output) | 0.25 s | 11 s |
| tts | 0.28 s | 9 s |

## B1: decode limits (#28, #34)

- **Root cause:** finals had a flat 256-token cap and drafts 3 × source + 32. Neither said whether the model ended a decode or the cap cut it. A batch decodes to its longest member's cap, so a result depended on what it was batched with.
- **Measured:** all 1,012 FLORES-200 devtest sentences from each of the 44 source languages the runtime maps into Hindi, as finals and as half-sentence drafts: 89,056 decodes (`ml/eval/decode_limits.py`).
  - 22 finals and 12 drafts were repetition loops.
  - Everything else stayed within 2.0 × the source (finals) and 2.62 × (drafts).
- **Changes:**
  - **Limits:** finals 3 × source pieces + 32, drafts 2.5 × + 24, held per request inside batches.
  - **Retry:** a final cut at its limit is decoded once more with repetition penalty 1.2. If that is cut too, it is flagged `truncated` in the live event, gRPC and the session export.
  - **Drafts:** a cut draft is dropped, so its words are never committed as the final's prefix.
  - **Reporting:** every cut is counted (`ee_translate_truncated_total{pass, language, outcome}`) and logged.
- **Result:** the limits cut 17 finals and 10 drafts, every one a loop, with nothing else cut (42 and 21 tokens to spare). All 17 retries ended as whole sentences.
- **Multilingual regression:** chrF into Hindi rose in all 15 languages that had a cut final; for example English 56.70 → 56.74 and Korean 42.22 → 42.40. Only the cut sentences changed. BLEU was up or equal everywhere except Khmer (15.62 → 15.60). The full table is in the README, "Decode limits".
- **Loops that end inside the limit (#34):** 5 finals and 2 drafts. A repetition check catches them: under half the output's 4-grams distinct, over at least 12 pieces. On the decodes long enough to judge it flags those 7 and none of the other 44,391 finals and 34,687 drafts. They then get what a cut decode gets, and the retry ended all 5 finals as sentences.

## B4: GPU memory and overload (#32)

- **Root cause:** past the GPU's memory the driver spills into system memory. Nothing fails and nobody is refused; every model slows at once. At 14 sessions, ASR final decode reached 10 s and emotion fusion 17 s.
- **Two automatic limits were built (unit, ASan and TSan tested) and measured. Neither holds:**
  - **Refusing new sessions on free GPU memory (NVML):** memory the engines cached in a busy round reads as used, so 5 of 8 clients were refused in a round that fit. Simultaneous connections all passed before any had allocated.
  - **Counting sessions measured idle at start:** it measured ~400 MiB per session and allowed 15–17. A running session needs ~0.45 GB more, because the shared engines' allocators grow with how many sessions run at once. 12 sessions then reached 5–6 s first audio.
- **Result:** `--max-sessions` stays the control. Set it from a load test on the server's GPU: 8 here with whisper small, 10–12 with base. `apps/README.md` explains how.
- **Re-measured with whisper small (2026-12-20, `098e484`):** small, now the GPU's default, against base at 1, 6, 8, 10 and 12 sessions, the two alternating. Up to 8 sessions small serves as many utterances per second as base, with first audio about 30% later. At 12 it takes 4.5 s to first audio against 1.7 s, and serves 2.2 utterances/s against 3.0. Base still gains at 12 sessions now (against 2.4–2.7 utterances/s and 3.2–5.1 s in the November baseline), with emotion2vec+ batched and other changes since. The table is in `apps/README.md`.
- **Warm replacements overflowed the card (#52):** when the first session of a full server ended, the pool loaded every `--warm` replacement at once beside the sessions still running: 2N − 1 sessions with `--warm N --max-sessions N`.
  - The overflow went to system RAM (Windows' shared GPU memory: 1.0–1.3 GB at 10 sessions, 3.7 GB at 12). It stayed with the sessions loaded into it, and the next round on them waited 7.7–12.3 s for first audio at 10 sessions and 11.4–12.5 s at 12.
  - Earlier load tests ended on the staggered round, so this never showed.
  - The pool now keeps no more warm sessions than free slots. The next round then got 1.7 s at 10 and 2.1–2.3 s at 12, as the first did. Staggered rounds improved too: p95 4.9–7.4 → 3.8–4.7 s at 10 sessions.
- **A full server reloaded every model after a round (#53):** a session lets go of its engines when its pipeline finishes, before its client disconnects. With no warm session (the pool full), a round that finished together freed every shared model, and the replacements loaded them all again: 3–4 loads of each model in one server's three rounds.
  - Clients connecting 1 s later waited for that: `ready` 1.3–1.7 s at 4 sessions and 2.4–2.7 s at 12.
  - The pool now keeps the models from start to stop (`ModelRetention`, `core/runtime/shared_cache.hpp`). That is one load per model, and `ready` takes 1 ms at 4 sessions, 0.3–0.4 s at 12 (the replacements' own state). First audio, throughput, GPU peak and spill are unchanged within noise.
- **Where a session's GPU memory goes (#54, 2026-12-22):** each idle session after the first took 672 MiB with whisper small. Moving one engine at a time to the CPU attributed it:
  - whisper's decoder state ~320 MiB;
  - Kokoro ~320 MiB: its shared ONNX arena, grown by 12 warm-up syntheses at once;
  - emotion2vec+ ~45 MiB and ECAPA ~50 MiB;
  - NLLB ~0: one translator, ~1 GB fixed.

  Running, the ONNX arenas grow with how many sessions use a model at once and keep what they reached. After three rounds at 12 sessions Kokoro held 3.0–4.0 GB for at most 1.7–1.8 GB in use, and 3.0 GB for at most 1.5 GB with `asr.states: 6` or at 10 sessions. (#54 first reported 3.1 GB for 1.4–1.6 GB at 12 sessions: that was after one round.)
- **Whisper's states shared by the sessions (`asr.states: N`) fit 12 on the card.** A decode borrows a state for its call (`core/asr/whisper_engine.cpp`, `StatePool`). Each arm was a fresh server with three rounds (synchronized, staggered, synchronized), two blocks with the order reversed:
  - **12 sessions, one state each:** GPU memory in system RAM grew round after round, 0.7–0.8 → 1.4–1.9 → 2.3–2.8 GB. The staggered round took 5.1–5.9 s to first audio p50, the next synchronized round 3.4–5.2 s.
  - **12 sessions, 6 states:** nothing spilled. The staggered round took 3.7–4.9 s and the next synchronized round 1.8–2.6 s.
  - **8 states:** still spilled 1.3–1.8 GB by the second synchronized round.
  - **4 states:** also stayed on the card, but its p95 was later.
  - **At 10 sessions** the card did not run short. Sharing then cost p95 +0.3–0.6 s and up to 15% of throughput in synchronized rounds, where decodes waited 220–310 ms p50 for a state. The default stays one state per session, and `apps/README.md` recommends 6 for 12 sessions.
- **Levers that did not lower the peak (one 12-session server each, one synchronized round):**
  - ONNX Runtime arenas that grow by what is asked (`kSameAsRequested`) held more after a round, not less: Kokoro 3.3 GB against 3.0, emotion2vec+ 1.4 against 1.0, ECAPA 0.58 against 0.53, in hundreds of regions that could not merge.
  - cuDNN's heuristic convolution search changed no arena.
  - CTranslate2 without its cache or with `cuda_malloc_async` spilled 1.8 and 0.8 GB, against 0.7.
  - Kokoro's warm-ups off saved 1.0 GB idle, but the first round grew its arena back.

  These options were removed again.
- **Kokoro's syntheses capped (`tts.max_concurrent: N`, #57, 2026-12-22 to 24): an option, not the default.** Kokoro's arena is sized by how many clauses are synthesized at once. The limit is shared by the sessions, first come, first served, and held only for the model's run (`core/runtime/concurrency_limit.hpp`). Fresh servers with three rounds as for #54, with 4 runs per arm at 10 sessions and 2 at 12, the order reversed from block to block. The full table is in `apps/README.md`.

  | 12 sessions, third round | In system RAM | First audio p50 | p95 | Utterances/s | Peak, all rounds |
  |---|---|---|---|---|---|
  | No limit, one state each | 1.9 GB | 2.0–2.1 s | 4.0–4.5 s | 2.79–2.80 | 11.6 GB |
  | Cap 2 | none | 1.7–2.9 s | 2.5–6.3 s | 2.29–3.07 | 10.1–11.0 GB |
  | Cap 6 | 1.2 GB | 2.1–2.5 s | 3.0–3.8 s | 2.88–2.93 | 11.6 GB |
  | 6 decoder states | none | 1.7–2.3 s | 2.3–3.7 s | 2.86–3.05 | 10.0–11.0 GB |
  | Cap 2 and 6 states | none | 1.7–1.8 s | 3.3–3.5 s | 2.81–2.83 | 8.9 GB |

  - **Memory:** with a cap of 2 Kokoro's arena holds 1.0 GB instead of 3.0. With 4 or 6 it holds 2.0 GB, and 1.0–1.2 GB still spilled.
  - **12 sessions were served no better for it.** Clauses waited 390–850 ms p50 and about 2 s p95 for their turn in synchronized rounds.
  - **At 10 sessions and at one it cost nothing measurable.** 10 sessions, synchronized: first audio 1.33–1.63 s p50 against 1.37–1.68, 2.56–2.79 utterances/s against 2.61–2.75. One in real time: jfk.wav 397 ms p95 against 387–388, the sentences 643–647 ms in both.
  - **So no default changed.** For 12 sessions `asr.states: 6` stays the recommendation. The cap adds 1–2 GB of room on top, for a smaller card or a GPU that does something else too, at about 6% of the throughput.
  - **14 sessions with both** peaked at 9.2 GB with nothing spilled, but served 2.85–2.94 utterances/s, as 12 do. First audio took 2.4–3.9 s p50 synchronized and 5.1–5.3 s staggered. With memory out of the way, the GPU's time is the limit, so the capacity stays 12.
  - **Shrinking the arena after every synthesis (dropped):** Kokoro's went back to 0.5 GB each time and first audio did not suffer, but the peak stayed at 11.3–11.6 GB and 1.3 GB spilled in the third round. On top of the cap it changed nothing (one server each).
- **Does #54's result hold?** #54's check for a quiet machine looked at WSL's load average before each arm and could not see what Windows programs did. Measured again, with Windows watched during every run (for WSL, see the last point):
  - **The memory result holds:** 6 states keep 12 sessions on the card, one state each spills 1.9 GB by the third round.
  - **The speed-up is smaller:** in the third round the p50 is the same (1.7–2.3 s against 2.0–2.1) and the p95 lower (2.3–3.7 s against 4.0–4.5). #54 had 3.4–5.2 s p50 with one state each, so its machine was probably busier than it looked.
  - **The cost at 10 sessions** is about 3% of the throughput, and a p95 of up to 2.9 s against 1.9 s.
- **One crash, cause not proven.** A server with both options at 10 sessions died in its first round: a whisper decode stopped with "CUDA error: an illegal memory access was encountered", in the second in which Windows logged a GPU reset (nvlddmkm 153, "UCodeReset TDR occurred"). This laptop had logged GPU resets on six days before either option existed. 14 later servers with shared states, 7 of them at 10 sessions, had no error.
- **Runs that did not count.** Another project's simulations in WSL disturbed 7 runs that had passed the check: it watched Windows during a run, but WSL only before it. The cap then looked 2–3× slower in some rounds at 10 sessions, and shrinking twice as slow at 12. All 7 were repeated with both watched throughout, and neither effect was real. The runs that were kept from before had none of these simulations beside them, by the simulations' own logs; other WSL load was checked only before each of them.

## B3: models contending for the GPU (#31, #33)

- **Ruled out: thinning emotion2vec+'s partial estimates** (every 500 ms, on the last 1 s). The final emotion is smoothed from them. On the 48 RAVDESS clips, through the whole pipeline, the input emotion was read correctly at these rates:
  - every 500 ms (current): 0.647
  - every 1,000 ms: 0.569
  - none: 0.529
- **Batching emotion2vec+ across sessions:** the partials are all 1 s long, so they batch with no padding.
  - **Export:** a dynamic batch axis. Batched rows match single runs to 6e-6 in the logits, and alone the new export's logits are bit-identical to the old one's.
  - **Runtime:** one batcher per shared model, grouped by length. It is on only on a GPU with several sessions.
- **A/B, 8 sessions, 3 interleaved blocks:**

  | | Unbatched | Batched |
  |---|---|---|
  | Synchronized: first audio p50 / p95 | 1,502 / 1,650 ms | **1,296 / 1,453 ms** |
  | Staggered: first audio p50 / p95 | 3,022 / 4,062 ms | **2,512 / 3,278 ms** |
  | Staggered: emotion fusion p50 | **92 ms** | 228 ms |

  With staggered starts, emotion arrives later, because one worker serves the model's calls. It is off the critical path there. Run to run the spread overlaps: a likely gain, not a proven one.
- **To use it:** re-export emotion2vec+ with `ml/export/export_emotion2vec_onnx.py` (`models/README.md`). An older export runs unbatched, as before.

## B2: scheduling NLLB finals

- **Root cause:** with staggered starts, 69% of finals shared an NLLB batch with other sessions' drafts. They waited 696 ms p50 and ran 704 ms, against 321 ms for a final alone. Each slow mixed batch then held up the requests behind it. With synchronized starts, drafts and finals never mix (finals batch with finals, 142 ms).
- **Two policies were measured against arrival order (`fifo`)**, 8 staggered sessions, interleaved:

  | | fifo | finals first (finals and drafts apart, waiting finals first) | apart (finals and drafts apart, arrival order) |
  |---|---|---|---|
  | Runs | 6 / 4 | 6 | 4 |
  | First audio p50 | 1,940 / 2,041 ms | **1,775 ms** | 2,214 ms |
  | First audio p95 | **2,618 / 2,705 ms** | 3,058 ms | 3,378 ms |
  | Final caption p50 | 1,436 / 1,703 ms | **1,220 ms** | 1,826 ms |
  | NLLB final wait / run | 312 / 581 ms; 472 / 564 ms | 146 / 242 ms | 686 / 356 ms |
  | Longest caption wait p95 | **2,215 / 2,465 ms** | 3,145 ms | 2,920 ms |

  (fifo has two values: its runs in the finals-first A/B, then in the apart A/B.)

- **Finals first:** finals get much faster at NLLB. But drafts then wait (225 → 441 ms) and commit fewer words in time, so some finals decode more: the tail of first audio and of caption updates gets worse. That is the same lesson as both earlier draft-skipping experiments (`apps/README.md`).
- **Apart:** finals run faster but wait longer, behind separate draft batches instead of joining the one about to run. It is worse on both median and tail.
- **Result:** neither ships, and arrival order stays. With staggered starts, the delay comes from all the models sharing one GPU, not from the order NLLB runs its requests in.
- **Caveats:**
  - One A/B (apart) was cut short when the laptop came off mains during its third block, so it has 4 runs per arm.
  - An earlier attempt was discarded: a k3s cluster in WSL started part-way through and took the CPU and GPU (10–16 s first audio in both arms). The A/B script now checks for a quiet machine before every arm.

## B5: whisper small's partials under load (#51)

- **Question:** with whisper small on the GPU (#47) the server fit about 8 sessions, against 10–12 with base (B4). At 10 sessions small's ASR was busy twice as long as base's (58 against 30 s), and NLLB and emotion2vec+ slowed with it.
- **Partials every 0.5, 1 and 1.5 s** (`asr.partial_interval_ms`), 10 sessions, small, two blocks with the order reversed:

| Partials every | First audio p50, sync | Staggered | Utterances/s, sync | Busy, sync: ASR / NLLB |
|---|---|---|---|---|
| 0.5 s (shipped) | 1,802–1,882 ms | 3,332–3,938 ms | 2.41–2.49 | 56–59 / 56–66 s |
| 1 s | 1,402–1,518 ms | 2,922–3,090 ms | 2.66–2.68 | 41–43 / 25–27 s |
| 1.5 s | 1,140–1,300 ms | 1,698–1,722 ms | 2.68–2.69 | 30–31 / 10–13 s |

- **Why partials cost so much:** each one re-decodes the utterance so far, and its text starts an NLLB draft. A session's decodes run one at a time on its ASR thread, so a partial that is slow under load holds up the final queued behind it. A fixed 1.5 s would slow the captions of a session alone, though.
- **Skipping late partials (dropped):** a live session skipped a partial whose audio was already 250 or 500 ms behind real time. At 10 sessions, 250 ms took first audio from 1,832–1,862 ms (one round 3,852) to 1,540–1,600 ms, and 500 ms did nothing. ASR busy fell only from 56–61 to 52–54 s. A session catches up between partials, so its audio is seldom that late when the next one is due, even though every decode is slow.
- **Pacing by decode time (shipped):** `asr.partial_max_busy: 0.2` keeps a live session's partials within 20% of its time. After a partial that took d, the next waits 4d. Alone on the GPU a partial takes about 50 ms, so the 500 ms interval decides; when sessions contend, decodes slow down and partials space out. Against pacing off (two blocks, 4 synchronized rounds and 2 staggered per cell; the table is in `apps/README.md`):
  - 10 sessions: first audio 1,812–1,912 → 1,422–1,562 ms p50 synchronized; staggered unchanged (2,942–3,362 → 3,070–3,160 ms).
  - 12 sessions: 4,188–4,748 → 2,114–2,214 ms synchronized, 5.46 → 3.99–4.01 s staggered; 2.36–2.41 → 2.63–2.79 utterances/s.
  - A session alone, in real time: one partial skipped in 7 runs of jfk.wav and none in 3 of the three sentences, at the same latency (jfk.wav 381–406 → 377–406 ms p95, the sentences 647 → 646–647 ms).
- **0.1 (rejected):** faster under load (10 sessions staggered 2,132–2,220 ms), but alone it skipped 5 of jfk.wav's partials in every run and its p95 rose to 496–508 ms.
- **The CPU model is not paced** (`cpu_partial_max_busy: 0`, read like `cpu_language_switch_p`). Whisper base's partials take ~150 ms on the CPU even alone, so 0.2 skipped 6 of jfk.wav's partials and 4 of the sentences'. The effect was mixed (jfk.wav p95 909–1,008 → 1,008 ms, the sentences' p50 958–1,024 → 860–877 ms), so the CPU keeps every partial.
- **Caveats:** one input (jfk.wav) on one GPU. Base on the GPU was not re-measured with pacing. Offline runs never pace.

## On battery

Every comparison above was made on mains power: on battery, the same runs vary more and slow down as the battery drains, so A/Bs wait for mains. The baseline was also run once on battery, as this laptop is set up when unplugged (power plan "Silent"), while the battery fell from 46% to 35%.

| Sessions | First audio p50, sync / staggered: battery | p95, sync / staggered: battery | First audio p50, sync / staggered: mains |
|---|---|---|---|
| 1 | 422 / 360 ms | 440 / 492 ms | 330 / 318 ms |
| 3 | 760 / 608 ms | 828 / 712 ms | 586 / 420 ms |
| 8 | 1,662 / 3,850 ms | 3,482 / 12,708 ms | 1,050–1,162 / 1,918–2,488 ms |

- **Comparisons:** the mains figures at 8 sessions are from the B2 runs, with emotion2vec+ batched as on battery. At 1 and 3 sessions they are from the baseline (#29); batching does not apply to 1 session.
- **One session or a few:** about 30% slower on battery.
- **Eight:** the median is 1.5× (synchronized) to 2× (staggered) that on mains, the staggered p95 reaches 12.7 s, and throughput drops from about 2.2 to 1.9 utterances/s.
- **Caveats:** one run per cell. Battery and the "Silent" plan go together on this laptop, so their effects can't be separated.
- **Result:** a server meant for several sessions needs mains power.

## Not covered, and open

- **GPU contention with staggered starts:** NLLB slows while other sessions' ASR, emotion2vec+ and TTS share the GPU. The final translation pass is the largest step users wait on at 8 sessions. Reordering NLLB doesn't help (B2). What does is fewer partials under load (B5) and the capacity limit (B4).
- **Emotion-faithful MT data:** a local 8B LLM fell short of the NLLB teacher on round-trip meaning and emotion (#30); a stronger model or Hindi speakers are needed.

## Files

- **#28:** `core/translate/decode_limits.hpp`, `ct2_translator.cpp`, `translate_stage.{hpp,cpp}`, `translator.hpp`, `phrasebook.{hpp,cpp}`, `core/pipeline/recorder.{hpp,cpp}`, `core/runtime/frame.hpp`, `core/server/grpc_server.cpp`, `proto/emotionedge/v1/translator.proto`, `ml/eval/decode_limits.py`, `tests/translate/test_translate.cpp`, docs.
- **#34:** `core/translate/decode_limits.hpp`, `ct2_translator.cpp`, `translate_stage.cpp`, `translator.hpp`, `tests/translate/test_translate.cpp`, docs.
- **#29, #31:** `bench/load_server.py`, `core/pipeline/recorder.cpp` (`stage_time`), `tests/pipeline/test_pipeline_e2e.cpp`, docs.
- **#30:** `ml/data/llm_translate.py`, `ml/eval/eval_mt_targets.py`, docs.
- **#32:** `apps/README.md`.
- **#33:** `core/emotion/onnx_acoustic.cpp`, `emotion_stage.cpp`, `consistency_stage.cpp`, `ml/export/export_emotion2vec_onnx.py`, `tests/emotion/test_classifier_models.cpp`, docs.
- **This report:** `docs/batching.md`, `apps/README.md`, `README.md`.
- **#51:** `core/asr/partial_pacer.hpp`, `asr_stage.{hpp,cpp}`, `asr_engine.hpp`, `config/pipeline.engines.yaml`, `tests/asr/test_asr.cpp`, `tests/support/test_context.hpp`, docs.
- **#52:** `core/server/session_pool.{hpp,cpp}`, `apps/cli/main.cpp`, `tests/server/test_session_pool.cpp`, docs.
- **#53:** `core/runtime/shared_cache.{hpp,cpp}`, `core/server/session_pool.{hpp,cpp}`, `bench/load_server.py` (`ready` delay), `tests/runtime/test_shared_cache.cpp`, `tests/server/test_session_pool.cpp`, docs.
- **#54:** `core/asr/whisper_engine.cpp` (`states`), `asr_stage.cpp`, `core/runtime/onnx.{hpp,cpp}` (`log_gpu_memory`), `core/server/session_pool.cpp`, `config/pipeline.engines.yaml`, `tests/asr/test_asr.cpp`, docs.
- **#57:** `core/runtime/concurrency_limit.hpp`, `core/tts/kokoro_engine.cpp` (`max_concurrent`), `tts_engine.hpp`, `tts_stage.cpp`, `config/pipeline.engines.yaml`, `tests/runtime/test_concurrency_limit.cpp`, docs.
