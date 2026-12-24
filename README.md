# emotionedge-cpp

Real-time, emotion-preserving speech translation in C++. Speech flows through ASR, emotion
detection (valence / arousal / dominance), emotion-aware translation and expressive TTS in one
C++ process, with no Python at runtime. It is built for the edge, with a < 800 ms p95 target
from the moment the speaker stops to the first translated audio.

The design follows the *EmotionEdge-C++ Architecture* blueprint (v2). [docs/architecture.md](docs/architecture.md)
maps every box of it to code.

## Status

Roadmap phases 1–3 are done: the baseline pipe, emotion in (emotion2vec+, DistilRoBERTa, an
emotion-token NLLB LoRA) and emotion out (Kokoro-82M with learned style offsets). Phase 4 is in
progress: the models run on a GPU when there is one (see [Real engines](#real-engines)).

[docs/benchmark.md](docs/benchmark.md) has the current numbers, re-measured with one command. On
an RTX 5070 Ti laptop GPU, with whisper small, every latency target is met: jfk.wav runs end to
end in 324–332 ms p50 and 377–406 ms p95 (target < 800 ms p95), and three back-to-back sentences
in 647–661 ms p95, with [catch-up playout](#real-engines). A CPU alone misses it with Kokoro
(926–968 ms p95 on jfk.wav, whisper base); the fast CPU profile meets it (737–788 ms) without the
emotion out.

![emotionedge-desktop: captions with the emotion read from the voice, the Hindi translation and its ECS, and the live latency budget](docs/images/desktop.png)

- **Runtime (done).** Lock-free SPSC queues, a YAML-configured stage graph, thread-per-stage
  scheduling with core pinning, and backpressure that sheds stale partials but never audio.
  Also telemetry (latency budget, ECS, Prometheus, Perfetto) and a SHA-256-verified model
  registry.
- **Emotion path, end to end (done).** Prosody features, gated late fusion, the state tracker
  with hysteresis and emphasis, the MT control tokens, the controller's rules v1, and the ECS
  closed loop.
- **Stand-in engines (built in).** Scripted ASR, a phrasebook translator, and a formant voice
  that really renders the prosody plan. With these the whole pipeline runs, and is tested,
  without model files.
- **Real engine adapters (off by default).** whisper.cpp, ONNX Runtime (Silero VAD and an
  emotion2vec head), CTranslate2 (NLLB-200), Piper, and miniaudio for live I/O. Each is
  enabled with its CMake option.
- **Offline ML factory.** `ml/` holds the P1–P5 scripts, including the P5 quality gate.

## Quick start

It needs a C++20 compiler (GCC 12+, Clang 16+ or MSVC 2022) and CMake 3.24+. GoogleTest,
nlohmann/json and yaml-cpp are fetched at pinned, hash-verified versions, or come from vcpkg.

```bash
cmake --preset release
cmake --build build/release -j
ctest --test-dir build/release --output-on-failure
```

Run the blueprint's page-3 walkthrough end to end:

```bash
build/release/apps/emotionedge demo
```

```text
utterance 1  [0.38-2.11 s]
  1 HEARD       "I can't believe you did this!"
  2 FELT        anger    V -0.24  A +0.74  D +0.71  confidence 0.58  emphasis "believe"
  3 MT INPUT    <emo=anger a=0.74 reg=casual> I can't <em>believe</em> you did this!
  4 TRANSLATED  मुझे यकीन नहीं हो रहा कि तुमने ऐसा किया!   emphasis "यकीन"
  5 PROSODY     pitch +10%  range +19%  rate +7%  energy +2.6 dB  pause 75 ms  accent x1.30
  6 ECS         0.91 (target >= 0.75, 1 clause)
```

The demo synthesizes an angry source utterance, then detects the emotion from its prosody and
words. It finds the stressed word from energy peaks and translates with emotion control tokens.
It carries the emphasis to the Hindi word, plans the prosody, synthesizes it, and re-scores the
result (ECS).

Outputs land in `out/demo/`: `translated.wav`, `captions.srt` with emotion tags, `session.json`
and `metrics.prom`. Try `--conversation` (anger, sadness, joy), `--target es` or `--realtime`.
[apps/README.md](apps/README.md) covers the CLI.

### Latency benchmark

```bash
build/release/bench/ee_bench --repeat 3
```

It paces a synthetic conversation in real time and reports every row of the blueprint's latency
budget and its success targets.

On the stand-in engines this measures the runtime's own overhead, not the neural engines:

| | Measured | Target |
|---|---|---|
| End-to-end latency, p95 | 186 ms | < 800 ms |
| Emotion consistency (ECS) | 0.81 | ≥ 0.75 |
| Peak RAM | 53 MB | < 3 GB |
| Audio dropouts | 0 | 0 / hour |

## Real engines

```bash
cmake --preset engines -DEE_ONNXRUNTIME_ROOT=/path/to/onnxruntime   # also needs CTranslate2 + espeak-ng
python models/fetch_models.py --pair en-hi                          # whisper, Silero, Piper (+ convert NLLB)
build/engines/apps/emotionedge run --input speech.wav --config config/pipeline.engines.yaml
# no microphone recording at hand? speak test input with a Piper voice:
build/engines/apps/emotionedge say --engine piper --model-id tts.piper.en_US.lessac.medium \
    --text "I can't believe you did this! | I'm so sorry, I didn't mean to hurt you." --out speech.wav
```

Build CTranslate2 with oneDNN (`-DWITH_DNNL=ON`, apt `libdnnl-dev`; see the `engines` CI job) or
MKL. Its Ruy fallback runs NLLB INT8 about 1.7x slower on x86.

Measured on CPU only (Core Ultra 9 275HX under WSL2) with Silero v6, whisper base q5_1, NLLB-200
distilled-600M INT8 (oneDNN) and Piper `hi_IN-pratham-medium`, translating English into Hindi.
Inputs were whisper.cpp's `jfk.wav` (11 s, 4 utterances) and 10 s of Piper speech (3 utterances).
All 7 transcripts matched the speech.

| Row | Budget | p50 offline / real time | p95 offline / real time |
|---|---|---|---|
| ASR final decode | 220 ms | 174–178 / 231–252 ms | 218–364 / 356–477 ms |
| Translation, final pass | 120 ms | 260–365 / 291–389 ms | 373–504 / 406–479 ms |
| TTS first chunk | 160 ms | 87–162 / 97–158 ms | 135–166 / 141–186 ms |
| End to end | 800 ms (p95) | 520–696 / 795–942 ms | 795–890 / 1065–1229 ms |

Peak RAM is 1.2 GB. The remaining gap is NLLB-600M: a CPU decodes it at 160–310 ms per
sentence, even with MKL. Faster final passes need a GPU/NPU, a smaller or distilled MT model, or
shorter segments.

Phase 2 adds emotion2vec+ (voice) and DistilRoBERTa (words) to the emotion engine. With them,
"I'm so sorry, I didn't mean to hurt you." reads as sadness (V −0.51, A −0.33, D −0.25).
The prosody rules had called it anger.
- The endpoint emotion estimate takes ~140 ms, in parallel with the ASR final decode, so it
  adds nothing to end-to-end latency.
- Peak RAM is 1.7 GB: one emotion2vec+ session is shared by the emotion engine and the
  consistency check.

Phase 2 also adds an emotion-token LoRA for NLLB, which translates `<emo=… a=… reg=…> text`.
- It scores FLORES chrF 56.7 against 55.8 for plain NLLB-600M, and uses the casual Hindi
  register the expressivity profile asks for.
- Its final pass is faster: 207–252 ms p50.
- End to end, offline p95 is 762–827 ms and real-time p50 is 696–860 ms.

Phase 3 makes Kokoro-82M the TTS. It costs latency on CPU; the vocoder is 89% of its time.
- **First chunk:** ~270–315 ms p50 at 6 threads, against 80–160 ms for Piper.
- **End to end on jfk.wav:** 1130 ms p50 (Piper: 860 ms).
- **Keeping it in check:** the first clause is capped at 3 words, and Kokoro's ~0.5 s of silence
  around each clause is trimmed.
- **Barge-in on any speech is off in this config.** It used to cancel the last translation
  whenever the same speaker kept talking. Translations now queue, and Hindi runs 1.1–1.3× the
  English, so fast speech builds a playout queue: the "Playout buffer" row. Phase 4 brings
  barge-in back for other voices only.

Phase 4 runs the neural models on a GPU. The engines config sets `pipeline.device: auto`: whisper,
Kokoro, emotion2vec+, ECAPA and NLLB then run on CUDA when the build has it, and on the CPU
otherwise. DistilRoBERTa stays on the CPU, where its INT8 graph is faster (4 vs 10 ms). Real-time
runs, CPU forced (`--set pipeline.device=cpu`) → GPU, on an RTX 5070 Ti laptop GPU:

| Row | Budget | p50 ms | p95 ms |
|---|---|---|---|
| Emotion fusion | 40 ms | 227–236 → 47–69 | 271–323 → 69–231 |
| ASR final decode | 220 ms | 248–274 → 32–79 | 405–444 → 78–263 |
| Translation, final pass | 120 ms | 266–340 → 57–67 | 344–462 → 85–107 |
| TTS first chunk | 160 ms | 340–373 → 54–58 | 397–429 → 74–87 |
| End to end, jfk.wav (8 runs) | 800 ms (p95) | 1262 → **365–406** | 1652 → **611–631** |
| End to end, 3 back-to-back sentences | 800 ms (p95) | 1786 → 795–844 | 3375 → 1524–1551 |

- **jfk.wav meets the p95 target in every run.** It uses 5 s of CPU time instead of 51 s.
- **Back-to-back speech still misses it.** The rest there is the playout queue: the Hindi runs
  up to 2.4× as long as the English. See adaptive pacing below.
- **The emotion engine is now the slower branch at the endpoint.** On jfk.wav, emotion2vec+ takes
  47–57 ms p50 and whisper 32–37 ms; they run in parallel and the state tracker waits for both.
- **Same output quality:**
  - whisper on CUDA gives the same transcripts as on the CPU: jfk.wav, the three sentences, and
    RAVDESS WER 0.042 on 48 clips.
  - NLLB with INT8/FP16 on CUDA scores FLORES chrF 56.70, against 56.72 for INT8 on the CPU.
  - emotion2vec+ on CUDA matches the CPU to 0.002 in V·A·D.
  - Kokoro's export lost a per-phoneme ONNX `Loop` that took half its GPU time. Its durations
    are unchanged.

**Adaptive pacing** (phase 4) keeps the playout queue short. The Hindi runs 0.9–2.4× as long as
the English, so when the speaker talks on, translations queue behind each other. The TTS stage
raises an utterance's speaking rate, fixed for the whole utterance, when either:
- it would wait behind earlier audio: from 0.25 s of backlog, reaching the cap at 1.5 s;
- it would still be playing when the next translation is due (`fit_next`). The next is expected
  after the speaker's recent gap plus an utterance like this one.

The cap is 1.3×: Whisper-small's median CER on Kokoro's Hindi is 0.15 at 1.0×, 0.16 at 1.3× and
0.26 at 1.4× (`ml/eval/eval_tts_speed.py`). Real time on the GPU (whisper on the CPU), two runs
each:

| 3 back-to-back sentences | End to end p50 | End to end p95 | Playout buffer p95 |
|---|---|---|---|
| pacing off | 1163 ms | 2785 ms | 2130–2164 ms |
| **pacing on** | **942–991 ms** | **1674–1738 ms** | **1008–1087 ms** |

- **jfk.wav** is unchanged within noise: its gaps leave room.
- **RAVDESS:** none of the 51 utterances of the 48-clip set is sped up, since pauses separate
  them.
- **Limit:** the first utterance's length is predicted from the English calibration render,
  which runs about 30% short for Hindi. Later ones use the voice's measured pace.

**Catch-up playout** (phase 5) fixes what pacing cannot. Pacing fixes a speed when it renders,
guessing when the next sentence will come and how long the Hindi will run. On the benchmark's
sentences it spoke sentence 2 at 1.09×. But sentence 3 came about 0.2 s sooner than it expected,
and the Hindi ran 8% longer than predicted, so sentence 3's translation waited 0.5 s behind it.
Playback knows more: once the speaker starts talking again, another translation is on its way.
From then on, the device plays the translation still queued up to 1.3× faster
(`catch_up_speed`):
- **WSOLA**, pitch kept (`core/audio/time_compressor.cpp`), run in the audio callback
  (`RingSink::pull`): no allocation or locks.
- **Never the next translation's start:** compression stops before it, and the next one plays
  as synthesized. With nobody waiting, audio passes through untouched.
- **Ramped**, 1.0× to 1.3× over 0.2 s, and back.
- **First audio is marked when it plays**, not when it is queued, so the latency rows count the
  time caught up.

Real time on the GPU, 8 runs each, in 4 interleaved blocks:

| | Sentences p95 | Sentences playout buffer p95 | jfk.wav p95 | Dropouts |
|---|---|---|---|---|
| catch-up off | 1677 ms (max 1875) | 1255 ms | 692 ms | 0 |
| **catch-up on** | **688 ms (max 822)** | **306 ms** | **510 ms** | **0** |

- **Every run with catch-up beat every run without.** Each block rendered its own Piper input,
  and the gaps between the sentences differed by up to 0.2 s, hence the spread. The benchmark
  now renders Piper without its noise, so the input is the same every time.
- **Intelligibility:** at 1.3×, Whisper-small's median CER is 0.144 on catch-up and 0.162 on
  Kokoro rendering at 1.3× (24 sentences × 4 voices, `eval_tts_speed.py --stretcher`). That is
  within the comparison's noise: at 1.0×, where catch-up passes the audio through, its capped
  mean differs by 0.014 between renders.
- **The benchmark** with catch-up met every latency target on the GPU (657–696 ms p95 on the
  sentences, in October). On the CPU, jfk.wav's playout buffer p95 fell from 500–778 to 58–154 ms,
  and its end to end to 1040–1065 ms p95; the sentences were at 1222–1287 ms.
  [docs/benchmark.md](docs/benchmark.md) has the current numbers.

**Fast CPU profile** (`config/pipeline.cpu-fast.yaml`) meets the latency target without a GPU, by
giving up the emotion out. On the CPU, each stage after the endpoint takes 150–300 ms: ASR
~260, translation ~230, Kokoro's first clause ~300, run one after another. Kokoro was the place
to save: its vocoder costs ~300 ms per short clause at 3, 6 or 12 threads alike, and
normalizes over the whole clause, so it cannot be cut into chunks. The profile replaces it with
Piper's Hindi voice (~85 ms per short clause) and streams the translation (below). Real time on
the CPU:

| End to end p95, median (range) | Default (Kokoro), 8 runs | **Fast profile (Piper)**, 5 runs |
|---|---|---|
| jfk.wav | 1145 ms (max 1294) | **758 ms (737–788)** |
| 3 back-to-back sentences | 1256 ms (max 1491) | **680 ms (614–745)** |

What it gives up, on the 48-clip RAVDESS set (CPU, 2 runs each):

| | Kokoro | Piper |
|---|---|---|
| Output heard as the input's emotion | 0.39–0.41 | 0.35–0.36 |
| Output heard as non-neutral | 0.19–0.23 | 0.00–0.02 |
| Arousal CCC, input vs output | 0.08–0.13 | 0.00–0.01 |
| ECS (lenient: a neutral output scores well) | 0.82–0.83 | 0.82–0.83 |

Piper takes the controller's rate, loudness and pauses, but not pitch, range or contour, nor
Kokoro's style offsets and learned plan, and it has one voice. The emotion in, the translation
and the captions are unchanged. A profile is a config's `base` plus `set` overrides, each as
`--set` would apply it.

**Streaming final pass** (`translate.stream`, on in the fast profile): NLLB decodes the first
five words greedily and sends them ahead (`kLeading`). The controller plans them, from T6 while
T4 decodes the rest, and the TTS speaks their first clause. The rest is translated with them as
its prefix, and the final adds only the words after that clause. If the final arrives first, the
early words are dropped and nothing changes. Emphasized words keep their place: the stopped
decode returns NLLB's attention for the words it has.
- **Quality:** FLORES-200 chrF 56.72 → 56.55 on the CPU (`eval_mt.py --stream-words 5`). Now and
  then the greedy start reads worse: "मैं तुम्हें ऐसा करने के लिए विश्वास नहीं कर सकता" became
  "मैं तुम्हें यह किया विश्वास नहीं कर सकता".
- **In the fast profile** it saves 60–125 ms (6 runs each, interleaved): jfk.wav p95 948 → 891
  ms, the sentences 964 → 839 ms. That session ran on battery, at ~25% more CPU time for the
  same work than the profile's figures above, measured on mains power.
- **Off by default.** With Kokoro on the CPU it saved little and cost more (8 runs each):
  jfk.wav p95 1145 → 1093 ms, but back-to-back sentences 1256 → 1589 ms. The first clause
  waits while Kokoro still renders the previous sentence, and is paced before the whole length
  is known. Piper renders in ~60 ms, so neither happens there.
- **Emphasis by attention:** the translate stage had stripped `<em>` before NLLB, so emphasis
  fell back to word position, often wrong across English and Hindi word order. NLLB now places
  it by attention, as the adapter was built to; RAVDESS transfer is unchanged.

**Decode limits** (`translate.final_ratio`/`final_margin`, `draft_ratio`/`draft_margin`,
`retry_penalty`). A final translation may decode up to 3 × its source's pieces + 32 tokens, a
caption draft 2.5 × + 24, after its target prefix. Before, finals stopped silently at 256 tokens.
A decode that reaches its limit without ending is never silent:
- **A final** is decoded once more with a repetition penalty of 1.2. If that is cut too, it goes
  out flagged `truncated`, in the live `translation` event, the gRPC `Translation` and the session
  export.
- **A draft** is dropped, so its words never become the prefix the final pass keeps.
- **Every cut** is counted in `ee_translate_truncated_total{pass, language, outcome}` (`recovered`,
  `cut`, `dropped`, `looped`) and logged with the utterance, source language and token counts.
- **Loops that end inside the limit** are treated the same way (`loop_distinct`,
  `loop_min_pieces`): the output's 4-grams of pieces are under half distinct, over at least 12
  pieces.
- **In a batch**, which decodes to its longest member's limit, each result is held to its own, so
  it does not depend on what it was batched with.

Measured on all 1,012 FLORES-200 devtest sentences from each of the 44 source languages the
runtime maps into Hindi, decoded as the runtime decodes them (emotion LoRA, neutral prefix, beam
2, INT8/FP16 on the GPU) with no cap below 1,024 tokens. Drafts are each sentence's first half
(`ml/eval/decode_limits.py`).

| | Finals | Drafts |
|---|---|---|
| Decodes | 44,528 | 44,528 |
| Repetition loops (under half their 4-grams distinct, or no end by 1,024) | 22, 10 never ending | 12, 2 never ending |
| Every other decode: output / source pieces, p99 and max | 1.47, 2.0 | 1.67, 2.62 |
| Cut by the limit | 17, all loops | 10, all loops |
| Room left for the closest other decode | 42 tokens | 21 tokens |

- **What the limits cut** were loops: finals in 15 languages, drafts in 8, 19 languages in all.
  English has one: "आग को बुझाते हुए" repeated for a sentence about firefighters.
- **All 17 cut finals ended on the retry**, as whole sentences. One still reads wrongly in places
  (a Chinese sentence about the Latin word "civilis"), where before it repeated "लातिन" to the
  cap.
- **Loops inside the limit:** 5 final loops and 2 draft loops end on their own under it, as
  "घुमाया जा सकता है, घुमाया जा सकता है, …". The repetition check flags those 7, and none of the
  other 44,391 finals and 34,687 drafts that are long enough to judge. The lowest score among the
  others is 0.50, against at most 0.46 for the loops. The retry ended all 5 finals as sentences
  (distinct 0.74–1.00).
- **Translation quality** goes up slightly wherever a final was cut, since only the cut sentences
  change. FLORES-200 devtest into Hindi, before (finals capped at 256 tokens) and after, in the
  same batches. The other 29 languages have no final cut, so nothing changes there:

  | From | Finals cut | chrF | BLEU |
  |---|---|---|---|
  | English | 1 | 56.70 → 56.74 | 31.35 → 31.36 |
  | German | 1 | 47.93 → 48.00 | 21.36 → 21.38 |
  | Russian | 1 | 44.94 → 44.98 | 18.20 → 18.21 |
  | Chinese | 1 | 41.44 → 41.51 | 15.59 → 15.63 |
  | Korean | 2 | 42.22 → 42.40 | 15.59 → 15.65 |
  | Bengali | 2 | 47.47 → 47.57 | 20.71 → 20.75 |
  | Vietnamese | 1 | 43.90 → 43.93 | 18.20 → 18.20 |
  | Dutch | 1 | 43.34 → 43.39 | 16.51 → 16.52 |
  | Persian | 1 | 45.83 → 45.88 | 19.81 → 19.82 |
  | Swahili | 1 | 45.68 → 45.74 | 20.96 → 20.97 |
  | Czech | 1 | 45.93 → 45.96 | 19.81 → 19.81 |
  | Hungarian | 1 | 44.30 → 44.33 | 18.05 → 18.05 |
  | Danish | 1 | 48.68 → 48.73 | 22.38 → 22.38 |
  | Khmer | 1 | 40.83 → 40.89 | 15.62 → 15.60 |
  | Lao | 1 | 42.63 → 42.70 | 17.15 → 17.16 |

**Speaker-aware barge-in** (phase 4) lets a listener interrupt the translation, while the
interpreted speaker can talk on over it. When speech starts while the translation plays, the
speaker stage embeds its first 1.5 s with ECAPA-TDNN and judges it with a `VoiceGate`:
- **Another voice** cancels the translation.
- **The speaker's own voice** does not. The reference print is enrolled from the speaker's
  utterances and refined by each later one in that voice. The gate arms once 3 are in.
- **The translation's own voice**, coming back through an open loudspeaker, does not either.
  Its print comes from the TTS output on a feedback edge.

Measured on RAVDESS (`ml/eval/eval_speaker_verification.py`; 24 actors, all on one studio
microphone, so a hard case), with a 1.5 s probe and threshold 0.25:

| Speaker reference | Speaker wrongly cut off | Another voice missed (same gender) |
|---|---|---|
| warm: 8 earlier utterances | 1.8% | 12.6% (25%) |
| cold: 3 neutral utterances | 8.3% | 6.9% (14%) |

Echo is told apart cleanly. Kokoro's voice scores ≥ 0.59 against its own print, and people
score ≤ 0.32 against it. End to end in real time:
- jfk.wav followed by another man or a woman: JFK talking on over his own translation scores
  0.71 and does not interrupt, while the newcomer (−0.01, 0.06) does.
- A simulated speaker echo of the translation scores 0.54–0.55 against the output voice and is
  ignored.
- No barge-in fires in the single-speaker runs.

Limits:
- The interruption takes effect 1.5 s into the new speech. Shorter interjections are judged on
  what there is, at least 0.5 s.
- The echo is not interrupted, but it is still transcribed and translated. Echo cancellation
  (1.2) is not built yet.

**Echo cancellation** (1.2) is open. Use headphones. On an open loudspeaker the translation
comes back into the microphone, gets transcribed and translated again, and garbles the
speaker's next words. Two cancellers were measured on a simulated loudspeaker → room →
microphone loop (`--echo-sim -6`: -6 dB, 40 ms, 250 ms reverberation, a soft-clipping speaker),
in real time on jfk.wav. Neither was adopted:

| Run (2 each) | "Ask not!" / "what your country can do for you!" | Echo removed | Speaker over the translation |
|---|---|---|---|
| headphones, no canceller | correct | – | – |
| headphones, WebRTC AEC3 on | broken ("¡Mira!", "Doc!") | – | clean → -2 dB signal-to-residual |
| loudspeaker, no canceller | garbled ("After 9 my American son…") | – | – |
| loudspeaker, WebRTC AEC3 | fragmented ("Etc!", "You!") | 8.6–14.7 dB | +0.6 → -1.4 to -2.6 dB |
| loudspeaker, SpeexDSP | one garbled | 4 dB | -0.4 → -3.9 dB |

What the runs show:
- **AEC3 works on clean signals.** On synthetic echoes of the same speech, offline, it removed
  48–74 dB.
- **In this use it fails.** The speaker talks over the translation all the time, and AEC3
  attenuates them whenever the translation plays, even with no echo at all. Lowering its
  initial echo-path assumption needs an AEC3 configuration that webrtc-audio-processing 1.3
  does not expose.
- **The echo delay still jumps.** The reference was late 4–13 times per run.

What landed:
- **The reference.** It used to be taken when audio was queued for playback, up to seconds
  before it sounded. It is now what the device plays (`RingSink::set_played_tap`), consumed in
  lockstep with the microphone; a late block is replaced by silence and skipped when it comes.
- **The test loop.** `--echo-sim` simulates the loudspeaker in real-time runs, and
  `frontend.record` saves the microphone with the aligned reference. That is the data a
  canceller is tuned on.
- **Real hardware is the next test.** A canceller still has to be tuned there.

**Background noise** (1.2, phase 5). `ml/eval/eval_noise.py` mixes white, pink and babble noise
into 192 RAVDESS clips at set SNRs and runs the whole pipeline on each mix (`ml/README.md`,
"Background noise"). Noise costs a lot even at 20 dB:
- WER rises from 0.05 to 0.17–0.27;
- the voice's emotion is read right less often (0.62 → 0.54–0.57);
- 7 clips are missed outright.

What the runs found:
- **The VAD** (Silero) lost speech in steady noise, because its recurrent state drifts. Mostly
  fixed: a second state, refreshed every 4 s between utterances, can start utterances the
  drifting one misses. Missed utterances in white and pink noise fell from 121 to 75, with none
  lost and the endpoints unmoved on clean speech. In babble the fresh state also hears the other
  talkers, so 170 utterances started between the speaker's, against 25 (`refresh_s: 0` turns it
  off). What steady noise still costs is mostly the recognizer's. Beam search doesn't help
  (whisper base mishears the words; it doesn't lose them in the search), so a larger whisper model
  or noise suppression (RNNoise) is next, and either needs a download.
- **Babble** (other people talking) never lets the VAD hear silence, so utterances run to the
  15 s cut, and other talkers' speech gets translated. Neither the speaker's ECAPA voice print nor
  their level told their utterances from the others' well enough: either would drop a third or
  more of the speaker's own (`ml/README.md`, "Telling the speaker from the babble"). A
  target-speaker VAD or source separation is what's needed, which means a new model.
- **A half character from whisper** (babble made it hallucinate CJK) broke the session's JSON
  export. Fixed: whisper's words are kept valid UTF-8, and the export replaces what isn't.
- **A looping translation crashed.** On those long garbled transcripts, the decode limit had
  grown past NLLB's 1024 positions. Fixed: the limit is held to them.
- **Language ID flipped** on short or noisy utterances: 15 of 212 clean ones came out as Korean,
  German, Japanese and so on. Fixed: the session's language prior keeps the source language
  unless whisper is at least 0.7 sure of another one.
  - Clean WER 0.076 → 0.053.
  - Synthesised Hindi in an English-started session is now transcribed as Hindi 86–95% of the
    time, against about half before.
- **The recognizer:** on a GPU, whisper small replaces base. WER falls from 0.056 to 0.036 clean
  and by 17–34% in white and pink noise (0.260 → 0.171 at white 20 dB). The emotion is read as
  before, and there is no measurable end-to-end latency cost, for 130–250 MB more GPU memory.
  On the CPU, small's final decode takes ~2.5 s, so the CPU keeps base (`asr.cpu_model_id`;
  `ml/README.md`, "Whisper small").
  - Small's language prior switches at 0.8 (base keeps 0.7): clean WER 0.036 → 0.026, and
    synthesised Hindi transcribed as Hindi 237 → 249 of 270 utterances.

**Learned prosody plan** (phase 4, the blueprint's ECS-trained controller). For sadness, the
controller's rate, pitch, range and final contour for Kokoro come from a search against the
consistency judge (`ml/train/learn_controller.py`). The other emotions keep rules v1.

The plan is tuned at the strengths the controller applies it: it scales a plan by how far the
detected emotion reaches toward its prototype, about 0.7 on RAVDESS. A plan tuned at full
strength alone passed every offline check, but turned every sad clause into fear in the
pipeline.

An emotion must pass three checks:
- an independent judge agrees on held-out sentences;
- Whisper CER holds;
- end to end on RAVDESS, it gains over run-to-run noise.

Over 4 runs each, on the clauses read as sad:

| | Valence | Arousal | Dominance | ECS on sad clips |
|---|---|---|---|---|
| rules | +0.06 … +0.10 | 0.16 … 0.27 | −0.02 … −0.03 | 0.811–0.822 |
| learned | −0.15 … −0.30 | 0.20 … 0.28 | −0.23 … −0.32 | 0.816–0.834 |

- **Sadness:** valence and dominance now move toward the emotion, which the style offsets alone
  never managed. Arousal does not drop, so the judge mostly labels these clauses fear, not
  sadness.
- **Joy and surprise:** they passed offline, but end to end neither changed beyond run-to-run
  noise, so `plan_emotions` leaves them on the rules.
- **Off switch:** `--set controller.learned_plan=false` brings back the rules.

`ml/README.md` has the full tables.

To build for CUDA you need three pieces:
- ONNX Runtime's GPU package;
- a CTranslate2 built with `-DWITH_CUDA=ON -DWITH_CUDNN=ON`;
- for whisper, `EE_WHISPER_CUDA` with a CUDA toolkit (nvcc).

```bash
cmake --preset engines -DEE_ONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-gpu_cuda12-1.30.0 \
    -DCMAKE_PREFIX_PATH=/path/to/ctranslate2-cuda \
    -DEE_WHISPER_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DCUDAToolkit_ROOT=/path/to/cuda-12.8
# CUDA 12 + cuDNN 9 runtime libraries on the loader path, e.g. from pip:
#   nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
```

The measurements used:
- **CTranslate2:** the `libctranslate2` shipped in the `ctranslate2==4.8.2` wheel. It is built
  with CUDA 12 and uses the same C++ ABI as GCC 13, so the v4.8.2 headers work with it.
- **The toolkit (no sudo):** NVIDIA's redistributable archives `cuda_nvcc`, `cuda_cudart` and
  `cuda_cccl` 12.8 (82 MB, from developer.download.nvidia.com/compute/cuda/redist), plus the
  cuBLAS headers and libraries from the pip wheel. The pip `nvidia-cuda-nvcc-cu12` wheel is not
  enough: it carries only `ptxas`.
- **Compute target:** one architecture (`CMAKE_CUDA_ARCHITECTURES=120`, Blackwell) keeps the
  ggml CUDA build to a few minutes.

| CMake option | Adds | Needs |
|---|---|---|
| `EE_WITH_WHISPER` | whisper.cpp streaming ASR | fetched automatically |
| `EE_WHISPER_CUDA` | whisper.cpp's CUDA backend | CUDA toolkit (nvcc); set `CMAKE_CUDA_ARCHITECTURES` |
| `EE_WITH_ONNXRUNTIME` | Silero VAD, emotion2vec head, ORT execution providers | ONNX Runtime release (`EE_ONNXRUNTIME_ROOT`) or vcpkg |
| `EE_WITH_CTRANSLATE2` | NLLB-200 via CTranslate2 + SentencePiece | CTranslate2 install, SentencePiece |
| `EE_WITH_PIPER` | Piper voices | ONNX Runtime, espeak-ng |
| `EE_WITH_MINIAUDIO` | `emotionedge live` (mic → speaker) | fetched automatically |
| `EE_WITH_WEBSOCKET` | `emotionedge serve`: WebSocket streaming server (5.3) | fetched automatically (IXWebSocket); `wss://` with OpenSSL |
| `EE_WITH_GRPC` | `emotionedge serve --grpc-port`: gRPC streaming server (5.3), and the `stream` client | gRPC and protobuf installed (apt: `libgrpc++-dev protobuf-compiler-grpc`); with CTranslate2 it also builds SentencePiece |
| `EE_WITH_DESKTOP` | `emotionedge-desktop`: the desktop app (5.3) | `EE_WITH_MINIAUDIO`, X11 headers; Dear ImGui, GLFW, HarfBuzz and the font are fetched |

[models/README.md](models/README.md) lists every model with its license, and
[docs/licenses.md](docs/licenses.md) says what each build may be used for:
- The stand-in build is permissive throughout.
- NLLB-200 (CC-BY-NC-4.0) makes every build that translates non-commercial.
- espeak-ng (GPL-3.0), linked by `EE_WITH_PIPER`, puts binaries that include it under the GPL.
- This repository has no license of its own yet.

### ONNX Runtime's telemetry is off

EmotionEdge's own metrics stay in local files. ONNX Runtime's official Linux and macOS packages,
though, report to Microsoft by default: usage events and a persistent device id, sent to
`mobile.events.data.microsoft.com` (`Privacy.md` in the package). So every program here sets
`ORT_DISABLE_TELEMETRY=1` before ONNX Runtime starts (`core/runtime/onnx.cpp`), and the uploader
is never created.

- **To turn it on,** run with `ORT_DISABLE_TELEMETRY=0`. A value you set is never replaced.
- **It also cost time.** On a network where that host didn't answer, `emotionedge run` on jfk.wav
  hung for 127 s at exit (2026-12-24).
- **Leftovers:** earlier builds with ONNX Runtime 1.30 left the device id and an event database in
  `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`, and an empty `/tmp/mat-debug-<pid>.log` per
  run. Nothing here uses them.
- **Python:** the `ml/` scripts that import `onnxruntime` set the same default.
- **Windows:** ONNX Runtime logs to Windows' own event tracing (ETW) there and ignores the
  variable. Nothing here changes that.

### Install

```bash
cmake --install build/release --prefix ~/.local     # or /usr/local, /opt/emotionedge, ...
```

| Installed to | What |
|---|---|
| `bin/` | `emotionedge`, and `emotionedge-desktop` when built |
| `lib/` | whisper.cpp's and ggml's shared libraries, when whisper is built |
| `share/emotionedge/config/` | the pipeline configs |
| `share/emotionedge/models/` | `manifest.json` and `fetch_models.py` |
| `share/emotionedge/fonts/` | the desktop app's caption font |
| `share/doc/EmotionEdge/` | `THIRD_PARTY_NOTICES.md` and the licence texts |

The apps find their configs and font from their own location, so an install runs without the
source or build tree. A config in the working directory still comes first.

- **Models:** `python3 ~/.local/share/emotionedge/models/fetch_models.py --pair en-hi` fetches
  them into the install. To use models kept elsewhere, pass
  `--set pipeline.models=/path/to/manifest.json`.
- **Shared libraries:** whisper.cpp builds itself and ggml as shared libraries, and these go to
  `lib/`. The others (ONNX Runtime, CTranslate2, espeak-ng, gRPC) are not copied. The binaries
  load them from where they were when the binaries were linked.
- **`THIRD_PARTY_NOTICES.md`** lists the build's components with their licences. The licence
  texts of the components compiled into the binaries are installed beside it.
- **Fetched dependencies** install nothing of their own.

## Layout

```
core/            C++20 runtime (one static library per module)
  runtime/       frames, SPSC queues, scheduler, YAML config, model registry, ORT runtime
  audio/         capture, ring, DSP, VAD & segmenter, playback, speaker encoder
  asr/           streaming ASR, LocalAgreement-2, whisper.cpp adapter
  emotion/       prosody, acoustic, lexical, fusion, state tracker (3.1), consistency (5.2)
  translate/     control tokens, glossary, wait-k, emphasis, CTranslate2 adapter
  prosody/       emotion controller, expressivity profiles, style vectors
  tts/           clause chunker, formant stand-in, Piper adapter
  telemetry/     metrics, latency budget, ECS, Perfetto trace
  pipeline/      stage registry, outputs (5.3), session runner, demo input
  server/        live sessions for the streaming APIs (5.3): WebSocket, gRPC
apps/            emotionedge CLI; desktop/: the desktop app; web/: clients for the server
bench/           latency harness (ee_bench)
config/          pipeline graphs, expressivity profiles, emotion space, phrasebook
models/          manifest.json + fetch script (model files are not committed)
proto/           the gRPC API (emotionedge.v1.Translator)
ml/              offline Python factory: data, train, distill, export, eval
tests/           GoogleTest unit + end-to-end "golden audio" tests
docs/            blueprint -> code map, benchmark report, licences
cmake/           dependencies, backends, install layout and third-party notices
```

## Development

```bash
cmake --preset debug && cmake --build build/debug -j && ctest --test-dir build/debug
cmake --preset asan  && cmake --build build/asan -j  && ctest --test-dir build/asan    # ASan + UBSan
cmake --preset tsan  && cmake --build build/tsan -j  && ctest --test-dir build/tsan    # ThreadSanitizer
python -m unittest discover -s ml/tests
```

Offline runs (`emotionedge run`, `demo`, and the tests) use a deterministic single-thread
scheduler, so results are reproducible. `--realtime` and `live` run one thread per stage group,
as in the blueprint's threading model. After an intentional change to the audio output,
regenerate the golden features with `EE_UPDATE_GOLDEN=1 ctest -R PipelineE2E`.

### 64-bit ARM (Jetson class)

The runtime builds for aarch64 Linux, natively or cross-compiled from x86-64 with
`cmake/toolchains/aarch64-linux-gnu.cmake`. When QEMU is installed, `ctest` runs the target's
tests under it:

```bash
sudo apt-get install g++-aarch64-linux-gnu qemu-user-static        # Debian/Ubuntu
cmake -S . -B build/arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake
cmake --build build/arm64 -j && ctest --test-dir build/arm64
```

The packages can also be unpacked without root (`apt-get download`, `dpkg -x`). Then pass
`-DEE_CROSS_ROOT=<unpacked>/usr -DEE_CROSS_GCC_SUFFIX=-13`, and point the absolute paths in the
unpacked `libc.so` and `libm.so` linker scripts at the copy.

- **What it covers:** the core, the stand-in engines, the CLI and the latency harness, warning-free
  under `-Werror` (GCC 13.3).
- **Under QEMU 8.2:** all tests pass, the golden-audio and threaded real-time ones included, so
  the offline pipeline gives the same audio as on x86-64.
- **whisper.cpp** (`-DEE_WITH_WHISPER=ON`) also builds for aarch64, with its CPU backend
  (NEON). Under QEMU, jfk.wav through the real base model gave the same transcripts as on
  x86-64, apart from one period. That is float rounding between NEON and AVX.
- **CI** builds and tests it natively on GitHub's ARM runner, whisper.cpp included, and
  cross-compiles it with the toolchain file.
- **Still to come:** the other real engines need aarch64 builds of ONNX Runtime and CTranslate2,
  and on a Jetson, CUDA from JetPack. That step needs the board or its JetPack sysroot.

## Roadmap

1. **Baseline pipe** (done). Capture → VAD → whisper.cpp → NLLB → Piper, with telemetry from
   day one.
2. **Emotion in** (done). emotion2vec+ and the DistilRoBERTa lexical model replace the stand-ins,
   plus an NLLB-600M LoRA that reads the emotion control prefix. All are the defaults in
   `config/pipeline.engines.yaml`; `ml/README.md` has their scores.
3. **Emotion out** (done). Kokoro-82M (StyleTTS2 family) with controller-driven durations, F0
   and contour, learned per-emotion style offsets, and the ECAPA-TDNN voice print. See
   `ml/README.md` for what transfers: arousal and dominance, not yet valence.
4. **Closed loop & speed** (in progress). Done: GPU execution (CUDA for whisper.cpp, ORT and
   CTranslate2, `pipeline.device: auto`), adaptive pacing of the playout queue, speaker-aware
   barge-in, the echo path's test loop, and a learned prosody plan for sadness.
   Next:
   - **Emotion-faithful MT data.** A local 8B LLM fell short of the NLLB teacher, so this needs a
     stronger model or Hindi speakers.
   - **An echo canceller** tuned on real hardware.
   - **A better arbiter for emotion out.** Judged as the runtime plays it, the two automatic
     judges disagree: re-learned style offsets pleased the training judge but not the
     independent one, and plans that win on held-out sentences fade on RAVDESS (`ml/README.md`).
     A third judge (IEMOCAP) failed its check on RAVDESS. The same check showed the independent
     judge is reliable for anger and joy but not for sadness. So sadness needs listening tests
     before any more learning.
5. **Ship** (in progress). Done:
   - the public benchmark report (`ml/eval/benchmark.py`, [docs/benchmark.md](docs/benchmark.md));
   - the streaming APIs (`emotionedge serve`, [apps/README.md](apps/README.md)): WebSocket and
     gRPC ([`proto/`](proto/emotionedge/v1/translator.proto)) on one pool of warm sessions, with
     browser, Python and C++ clients, TLS and a bearer token;
   - the desktop app (`emotionedge-desktop`): live captions with shaped Hindi, emotion and the
     latency budget;
   - one copy of each model for all the server's sessions: 0.6 GB of GPU memory per extra
     session instead of 1.9 GB;
   - speculative finals: ASR and emotion start their final pass inside the 160 ms endpoint
     hangover (jfk.wav end to end p50 397 → 348 ms, the same transcripts on RAVDESS);
   - translations batched across the server's sessions on the GPU: three clients at once
     991 → 582 ms end to end p50, one client unchanged;
   - catch-up playout: while newer speech waits, the queued translation plays up to 1.3× faster
     (WSOLA). Three back-to-back sentences on the GPU: 1677 → 688 ms end to end p95, the last
     latency target met;
   - a fast CPU profile (Piper, streamed translation) that meets the latency target without a
     GPU, giving up the emotion out: jfk.wav 758 ms end to end p95 on the CPU;
   - multi-session work ([docs/batching.md](docs/batching.md)), measured with a load harness:
     - decode limits measured on 44 source languages, with every cut reported and retried;
     - the session capacity: about 10 sessions on a 12 GB GPU with whisper small, 12 with its
       decoder states shared (`asr.states: 6`), 10–12 with base, so `--max-sessions` comes from
       a load test;
     - partials paced by their decode time under load: 12 sessions of whisper small, first audio
       4.4 → 2.1 s p50, a session alone as before;
     - warm sessions kept within `--max-sessions`: their replacements no longer overflow the
       GPU into system RAM, where 10 sessions loaded during a staggered round took 7.7–12.3 s to
       first audio, against 1.7 s now;
     - the shared models kept loaded while the server runs: a full server no longer reloads them
       all after a round, so the next clients get `ready` in 1 ms instead of 1.3–1.7 s (4
       sessions) and in 0.3–0.4 s instead of 2.4–2.7 s (12);
     - emotion2vec+ batched across sessions;
   - the runtime on 64-bit ARM, the Jetson class of board: stand-in engines, built and tested
     natively in CI and cross-compiled (see "64-bit ARM");
   - whisper small on a GPU (base on the CPU): WER 17–36% lower, clean and in steady noise.

   Next:
   - robustness to noise ("Background noise"): noise suppression, and a target-speaker model
     for babble (both need a download);
   - the real engines on a Jetson (JetPack's CUDA), and Android;
   - before a release, a license for this repository and permission for, or replacements of,
     the models that limit use ([docs/licenses.md](docs/licenses.md)).

Every phase ends with the P5 quality gate: `ml/eval/quality_gate.py --benchmark` checks the
benchmark's results against the last accepted run (`ml/README.md`, "Quality gate").
