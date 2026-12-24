# apps/

## `emotionedge` (CLI)

```bash
emotionedge demo                      # blueprint walkthrough: synthetic angry "I can't believe you did this!" -> Hindi
emotionedge demo --conversation       # anger, sadness, joy
emotionedge demo --target es --realtime
emotionedge run --input speech.wav --script words.json   # stand-in ASR fed by a word script
emotionedge run --input speech.wav --config config/pipeline.engines.yaml   # real engines
emotionedge live                      # microphone -> speaker (build with -DEE_WITH_MINIAUDIO=ON)
emotionedge say --engine piper --model-id tts.piper.en_US.lessac.medium --text "One. | Two." --out speech.wav
                                      # test input for real ASR: '|' separates utterances (--gap seconds)
emotionedge models verify             # SHA-256 check of models/manifest.json
emotionedge stages                    # registered stage types
emotionedge serve --port 8080 --grpc-port 50051   # WebSocket and gRPC, one live session per client
emotionedge stream --input speech.wav             # gRPC client for serve (-DEE_WITH_GRPC=ON)
emotionedge-desktop                   # desktop app: live captions, emotion, latency (-DEE_WITH_DESKTOP=ON)
emotionedge run --input speech.wav --config config/pipeline.engines.yaml --realtime --echo-sim -6 \
    --set frontend.record=out/echo/run   # what an open loudspeaker would do, recorded
```

Echo (front end, 1.2):
- `--echo-sim DB` (with `--realtime`) feeds what is played back into the input through a
  simulated loudspeaker and room: soft clipping, `--echo-rt60-ms` of reverberation (250) and
  `--echo-delay-ms` of delay (40).
- `--set frontend.record=PREFIX` writes what the pipeline hears (`PREFIX_mic.wav`, 16 kHz). When
  audio plays, it also writes what played, aligned sample by sample with the microphone
  (`PREFIX_ref.wav`): the input an echo canceller works from.

Outputs go to `--out DIR` (default `out/<command>`):

- `translated.wav`: the translated speech.
- `mix.wav`: written with `--mix-source-db`. The original speech sits under the translation and is
  ducked while the translation plays.
- `captions.srt`: live captions with emotion tags.
- `session.json`: per-utterance transcript, emotion, MT input, translation, prosody plan, ECS and
  latency budget.
- `metrics.prom`: Prometheus text exposition.
- `trace.json`: written with `--trace`. Open it in ui.perfetto.dev.

Any setting can be overridden with `--set stage.param=value`, for example
`--set translate.engine=ct2`. `say` takes `--set tts.param=value`.

Devices:
- `--set pipeline.device=cpu` (or `cuda`, or `auto`, which the engines config uses) applies to
  every stage that does not name its own `device`.
  - `auto` uses CUDA when the build has it, and otherwise stays on the CPU without a warning.
  - `cuda`, or `auto` in a CUDA build, warns when it has to fall back to the CPU: no GPU, or
    CUDA/cuDNN libraries missing from the loader path.
- `--set emotion.acoustic_device=cuda` / `lexical_device` place a stage's two models separately.
- `--set tts.ort_profile=out/kokoro` writes ONNX Runtime's per-node profile (op, device, time),
  e.g. to find nodes that leave the GPU.
- `gpu_id` picks the GPU.

## `emotionedge serve` (streaming APIs, 5.3)

Two transports share one pool of live sessions, so the warm sessions and the session limit are
for both:

| Transport | Build | Option | Clients |
|---|---|---|---|
| WebSocket | `-DEE_WITH_WEBSOCKET=ON`: fetches IXWebSocket v12.0.1 (BSD-3), pinned; TLS with OpenSSL if found, no zlib | `--port 8080` (0: off) | browsers, anything with WebSockets |
| gRPC | `-DEE_WITH_GRPC=ON`: an installed gRPC and protobuf (apt: `libgrpc++-dev protobuf-compiler-grpc libprotobuf-dev protobuf-compiler`) | `--grpc-port 50051` (default: off) | generated from [`proto/emotionedge/v1/translator.proto`](../proto/emotionedge/v1/translator.proto), any language |

```bash
emotionedge serve --config config/pipeline.engines.yaml --port 8080 --grpc-port 50051 [--host 127.0.0.1] [--max-sessions 1] [--warm 1]
python apps/web/stream_wav.py speech.wav --url ws://127.0.0.1:8080/   # WebSocket reference client (pip install websockets)
emotionedge stream --input speech.wav --grpc 127.0.0.1:50051         # gRPC reference client (C++, typed stubs)
```

Both listen on localhost, unencrypted and open, by default. Before exposing them, add TLS and a
token (see below).

Open `apps/web/index.html` for a browser client. It streams the microphone or a WAV file, and
shows live captions with the emotion and ECS while the translation plays. Serve the folder
(`python -m http.server -d apps/web`) if the browser refuses the microphone on `file://`.

Each client gets one live session, the same threaded graph as `live` (`core/server/session_pool.cpp`):
- **The speaker is the client.** The translated speech goes out at playback pace, as a sound card
  would take it, so adaptive pacing and barge-in behave as they do on a device.
- **Sessions are kept warm.** Loading a session's models takes seconds, so the server keeps
  `--warm` sessions (default 1) loaded ahead of time. A connection takes one and gets `ready` at
  once. The replacement loads when a session ends, not while one runs.

  On the real engines (jfk.wav, 6 connections per setting, interleaved):

  | Setting | `ready` after connecting | End-to-end p95 |
  |---|---|---|
  | `--warm 0` | 2.9–6.1 s | 690–729 ms |
  | `--warm 1` | 0.03–0.06 s | 628–858 ms |

  The warm medians match the cold ones, with a wider spread. Loading the replacement during the
  next session instead added 300–450 ms to the p95 of half the connections.

  No more are kept warm than there are free slots (`--max-sessions` less the running sessions).
  Before, the first session to end in a full server loaded every `--warm` replacement at once,
  beside the sessions still running. With `--warm N --max-sessions N` that went past the GPU's
  memory, and the driver put the overflow in system RAM. It stayed with the sessions loaded into
  it, so the next clients found every model slow: at 10 sessions, ASR final decode took 1.1–3.9 s
  p50 against 0.3–0.4 s. Whisper small, jfk.wav, each arm a fresh server with `--warm N
  --max-sessions N` and three rounds: synchronized, staggered (sessions end one by one while the
  others run), then synchronized on the sessions loaded during the staggered round. Two blocks
  with the order reversed (2026-12-21):

  | Sessions | Staggered first audio p50, before / capped | Staggered p95 | Next synchronized round, p50 | GPU memory in system RAM after the staggered round |
  |---|---|---|---|---|
  | 8 | 2,222–2,922 / 2,272–2,560 ms | 3,622–3,642 / 2,922–3,042 ms | 1,343–1,512 / 1,342–1,472 ms | 0.1 / 0.1 GB |
  | 10 | 3,372–3,462 / 2,420–3,132 ms | 4,908–7,428 / 3,792–4,692 ms | **7,650–12,290** / 1,652–1,662 ms | 1.0–1.3 / 0.1 GB |
  | 12 | 4,794–5,210 / 3,912–4,751 ms | 10,358–13,164 / 5,462–6,974 ms | **11,400–12,532** / 2,072–2,294 ms | 3.7 / 0.1 GB |

  - **The first synchronized round runs the same code in both arms:** 1,322–1,652 ms p50 at 8
    and 10 sessions, 2,242–2,882 ms at 12. Its spread is the noise.
  - **System RAM here is Windows' shared GPU memory** on the discrete GPU (`\GPU Adapter
    Memory(*)\Shared Usage`). nvidia-smi counts only the card's own memory, so there a spill
    reads as less memory for the same sessions: 8.7–9.0 GB loaded before the next round at 10
    sessions, against 9.6 GB capped.
  - **The spill went back** once the sessions holding it ended.
  - **Earlier load tests ended on the staggered round**, so the next round's collapse never
    showed. Their staggered figures (below) include the overflow.

  The shared models stay loaded while the server runs. A session lets go of its engines when its
  pipeline finishes, seconds before its client has heard the last of its speech and disconnects.
  A full server keeps no warm session, so when its sessions finished together, nothing held the
  models any more. The server freed whisper, NLLB, Kokoro, emotion2vec+ and ECAPA, then loaded
  them all again for the replacements. Now the pool keeps every model a session loads until it
  stops. That adds no memory: at other times a warm or running session holds them anyway.
  `--warm 0` still frees them when idle.

  Whisper small, jfk.wav, each arm a fresh server with `--warm N --max-sessions N` and three
  synchronized rounds 1 s apart. Clients in rounds 2–3 take the sessions loaded while the
  previous round disconnected. Two blocks with the order reversed (2026-12-22):

  | Sessions | Loads of each model per server, before / kept | `ready` after a round, before / kept | First audio p50, rounds 2–3 |
  |---|---|---|---|
  | 4 | 4 / 1 | 1.33–1.71 s / 1 ms | 700–759 / 738–840 ms |
  | 12 | 3–4 / 1 | 2.38–2.65 s / 0.29–0.39 s | 2,022–3,900 / 1,672–2,282 ms |

  - **First audio is the same within noise.** Round 1 runs the same code in both arms and spans
    678–719 ms p50 at 4 sessions and 2,152–3,498 ms at 12. The kept arm's 4 sessions ran 20–90 ms
    higher in every round, round 1 included. Throughput, GPU peak (11.6–11.9 GB at 12) and
    system RAM in use for GPU memory (1.0–1.5 GB at its busiest) did not change.
  - **At 12 sessions a round can miss the reload:** in one block, round 3 found the models still
    held (`ready` in 2 ms). Whether every session had let go before the first replacement loaded
    is down to timing.
  - **The 0.3 s left at 12** is 12 replacements building their own state (whisper's decoder
    state, warm-up decodes) at once.
- **Sessions are never reused.** A session learns its speaker: the voice print, the emotion
  state, the closed-loop correction. When the connection ends, its session is discarded.

  Its memory then goes back to the system (`malloc_trim`, on glibc). Its threads free the
  engines' buffers into glibc's per-thread arenas, which keep the pages otherwise. Over 10
  sessions, one at a time, RSS went from 1.8 GB to a 3.0–3.6 GB plateau without the trim, and
  to 2.1–2.3 GB with it. After 8 sessions with 3 at once: 3.9–4.1 GB without, 2.8 GB with.
- **Models are shared.** Each model is loaded once per process, and every session uses it:
  - **Whisper:** one context per model and device, with a decoder state per session.
  - **NLLB:** one CTranslate2 translator. On a GPU, sentences that sessions translate at the
    same moment run as one batch (`translate.batch: auto`). On the CPU, each session that may
    run at once (`--max-sessions`) gets a replica, and the replicas share the weights.
    `translate.batch` and `translate.replicas` override.
  - **ONNX Runtime models:** one session per model. On a GPU, emotion2vec+ batches the sessions'
    1 s partial estimates (below).

  A session still holds its own state: its voice print, emotion state and decoder buffers.
  `--max-sessions` refuses connections beyond the limit, and warm sessions count against it:
  no more are kept than there are free slots. `--warm 0` loads on connect instead.

  On the real engines (RTX 5070 Ti, jfk.wav, `--max-sessions 3`), against each session loading
  its own models:

  | | Own models | Shared |
  |---|---|---|
  | GPU memory, 3 sessions loaded | 6.6 GB | 5.1 GB |
  | Each session after the first | 1.9 GB | 0.6 GB (the NLLB replicas are allocated with the first) |
  | 1 client, end to end p50 | 389–438 ms | 397–414 ms |
  | 3 clients at once, p50 | 1130–1360 ms | 1163–1393 ms |

  Transcripts and translations are the same either way.
- **Translations are batched across sessions.** A sentence that a session sends while the
  model is busy waits for the running batch. It then goes in the next one, with every other
  session's sentence that arrived meanwhile (`core/runtime/batcher.hpp`). On an idle model
  nothing waits. The GPU decodes three sentences in one batch in about the time one takes,
  where three replicas running side by side each took several times as long.

  jfk.wav on the real engines, interleaved over 3 blocks (end to end p50, medians):

  | | Replica per session | Batched |
  |---|---|---|
  | 1 client | 348 ms | 348 ms |
  | 3 clients at once | 991 ms (926–1098) | **582 ms** (549–614) |
  | 3 at once, p95 | 1226–1546 ms | 807–860 ms |
  | final translation pass, 3 at once | 381 ms | 150 ms |

  Every translation is the same either way, solo or with three at once. Three at once still
  take about 1.7× as long as one, since the other stages share the GPU too.

  Skipping the wait-k drafts while other sessions translate made this worse. Three at once went
  from 4.3 to 6.4 s p50, and the final pass from 1.5 to 3.2 s, interleaved over 3 blocks on a
  slow day for this laptop. The drafts translate most of the sentence ahead of time. The final
  pass keeps their prefix, which CTranslate2 reads in one step, and decodes only the rest word
  by word. Without drafts, the whole sentence is decoded word by word on the busy GPU.

  A gentler version did not help either: skip a session's draft only while the batch is busy,
  but never let its captions go a second without one. On mains power, 3 at once, 18 clients per
  arm in 3 interleaved blocks: finals waited for the batch 46 ms p50 with it and 43 ms without,
  end to end was 565 ms p50 against 549 ms, and the longest wait for a caption update grew from
  780 to 1080 ms (median client). What finals wait for is mostly other sessions' finals:
  `--log debug` prints each NLLB request's wait, batch and run time.
- **How many sessions fit.** `bench/load_server.py` streams a WAV from N clients at once
  (`--start sync`) or one every 700 ms (`--start stagger`). It reports what the clients saw, how
  NLLB requests waited and ran (from a `--log debug` server log), and GPU memory (`--gpu`). On the
  real engines (RTX 5070 Ti laptop GPU, 11.9 GB, on mains power with the battery full), jfk.wav, a
  server with `--warm N --max-sessions N` per row. Whisper small (the GPU's default) against base
  (`--set asr.model_id=asr.whisper.base.q5_1`), the two alternating, 2 synchronized rounds and 1
  staggered each (2026-12-20, `098e484`):

  | Sessions | GPU memory peak, small / base | First audio p50 sync, small / base | Staggered, small / base | Utterances/s sync, small / base |
  |---|---|---|---|---|
  | 1 | 3.1–3.6 / 2.9 GB | 320–330 / 318–330 ms | 328 / 382 ms | 0.29 / 0.29 |
  | 6 | 7.3–8.0 / 6.6–7.1 GB | 1,058–1,162 / 852–872 ms | 1,402 / 558 ms | 1.63 / 1.66 |
  | 8 | 9.1–9.4 / 7.9–9.2 GB | 1,392–1,402 / 1,050–1,102 ms | 2,232 / 1,578 ms | 2.13 / 2.15–2.19 |
  | 10 | 11.2–11.6 / 9.7–11.7 GB | 1,802–2,422 / 1,262–1,282 ms | 3,582 / 2,038 ms | 2.32–2.49 / 2.64–2.68 |
  | 12 | 11.6–11.7 / 11.5–11.7 GB | **4,488–4,628** / 1,662–1,672 ms | 5,920 / 3,099 ms | 2.17–2.22 / **3.00–3.08** |

  That table is from before partials were paced. With `asr.partial_max_busy` (0.2 in the engines
  config), a live session's partial decodes take at most that share of its time: after a partial
  that took d, the next waits 4d. Whisper small, pacing off against 0.2 and 0.1, two blocks with
  the order reversed, 4 synchronized rounds and 2 staggered per cell:

  | Sessions | First audio p50 sync, off / 0.2 / 0.1 | Staggered, off / 0.2 / 0.1 | Utterances/s sync, off / 0.2 / 0.1 |
  |---|---|---|---|
  | 10 | 1,812–1,912 / 1,422–1,562 / 1,190–1,424 ms | 2,942–3,362 / 3,070–3,160 / 2,132–2,220 ms | 2.48–2.51 / 2.49–2.64 / 2.63–2.69 |
  | 12 | 4,188–4,748 / **2,114–2,214** / 1,742–2,652 ms | 5,462–5,464 / 3,992–4,008 / 3,102–3,272 ms | 2.36–2.41 / 2.63–2.79 / 2.69–3.03 |

  - **Partials were small's cost.** Each one re-decodes the utterance so far and starts a draft
    translation, and a session's decodes run one at a time, so a slow partial holds up the final
    behind it. At 10 sessions, partials every 1.5 s instead of 0.5 s cut first audio from 1.8 to
    1.1–1.3 s p50 and the translation stage's work by 80% (`docs/batching.md`, B5). A fixed 1.5 s
    would slow the captions of a session alone, so the pacer spaces partials only once they slow
    down.
  - **0.2 leaves a session alone as it was.** In real time on the GPU it skipped one partial in 7
    runs of jfk.wav and none in 3 of the three sentences: jfk.wav 377–406 ms end to end p95
    against 381–406 ms unpaced, the sentences 646–647 ms against 647 ms. 0.1 was faster under
    load, but alone it skipped partials in every run and jfk.wav rose to 496–508 ms.
  - **Base on the CPU is not paced** (`cpu_partial_max_busy: 0`): its partials take ~150 ms even
    alone, so 0.2 skipped 4–6 per input there.
  - **With paced partials, whisper small serves about 10 sessions here**, at the first audio it
    had at 8 unpaced. Base was not re-measured with pacing.
  - **12 sessions fit with whisper's decoder states shared: `--set asr.states=6`.** By default
    each session keeps its own decoder state, ~270 MiB of GPU memory for small (buffers for the
    KV caches and the encoder and decoder graphs). With `asr.states: N`, the sessions share N
    states. A decode borrows one for its call, and waits when all N are busy. At 12 sessions the
    card ran short without it. GPU memory spilled into system RAM (Windows' shared GPU memory)
    grew round after round: 0.7–0.8 GB in the first synchronized round, 1.4–1.9 GB in the
    staggered one, 2.3–2.8 GB in the next synchronized round. First audio grew with it. Whisper
    small, each arm a fresh server with `--warm N --max-sessions N` and three rounds
    (synchronized, staggered, synchronized). Two blocks with the order reversed (2026-12-22):

    | Sessions, round | First audio p50, own / 6 / 4 states | p95 | Utterances/s | Peak GPU memory | In system RAM |
    |---|---|---|---|---|---|
    | 10, sync | 1,644–1,935 / 1,554–1,732 / 1,262–1,693 ms | 1,802–2,102 / 2,128–2,568 / 1,752–2,558 ms | 2.57–2.95 / 2.46–2.86 / 2.42–2.68 | 11.1–11.2 / 9.6–10.2 / 8.9 GB | none |
    | 10, staggered | 3,160–3,512 / 3,128–3,219 / 2,890–3,278 ms | 4,502–4,673 / 4,512–4,942 / 4,283–4,923 ms | 1.67–1.83 / 1.76–1.90 / 1.82–1.83 | | none |
    | 12, first sync | 1,762–2,132 / 2,018–2,392 / 1,952–2,118 ms | 2,812–4,522 / 3,358–3,878 / 3,802–4,308 ms | 3.03–3.39 / 2.75 / 2.69–2.76 | 11.6 / 10.0–11.0 / 9.2 GB | 0.7–0.8 GB / none / none |
    | 12, staggered | **5,142–5,933** / 3,682–4,883 / 4,072–4,212 ms | **8,455–9,290** / 5,192–7,702 / 5,582–6,372 ms | 1.85 / 1.87–2.14 / 1.92–2.08 | | 1.4–1.9 GB / none / none |
    | 12, next sync | **3,350–5,221** / 1,764–2,602 / 2,054–2,634 ms | 4,092–5,342 / 2,560–4,079 / 4,192–4,808 ms | 2.80–2.94 / 3.03–3.04 / 2.60–2.70 | 11.2 / 10.0–11.0 / 9.3–10.2 GB | 2.3–2.8 GB / none / none |

    - **6 is the number for 12 sessions on this card.** 8 states (12 sessions, two more blocks)
      still spilled 1.3–1.8 GB by the second synchronized round. 4 kept everything on the card
      too, but waited longer for a state: first audio p95 4.2–4.8 s in that round, against
      2.6–4.1 s with 6.
    - **Sharing costs time when every session decodes at once.** In a synchronized round, decodes
      waited 220–310 ms p50 for a state (none in staggered rounds). At 10 sessions the card did
      not run short, so sharing only cost: p95 +0.3–0.6 s and up to 15% fewer utterances per
      second in synchronized rounds. The default stays one state per session.
    - **A session alone is unchanged:** it has one state either way.
    - **Measured again on a machine watched for load** (the table under the next point): the memory
      result holds, the speed-up is smaller. The runs above did not check what Windows programs
      were doing, and their servers with one state each were slower than the same servers later:
      3.4–5.2 s to first audio p50 in the last round, against 2.0–2.1 s. There, 6 states gave the
      same p50 as one each, and a p95 of 2.3–3.7 s against 4.0–4.5 s. At 10 sessions sharing took
      about 3% of the throughput, and p95 reached 2.9 s against 1.9 s.
  - **Capping Kokoro's syntheses saves 1–2 GB but serves no better: `--set tts.max_concurrent=2`.**
    ONNX Runtime's GPU memory pool grows to what the busiest moment took and keeps it: 3.0 GB for
    Kokoro, for 1.1–1.6 GB in use. With `tts.max_concurrent: N`, all sessions together synthesize
    at most N clauses at once, and the others wait, first come, first served. With 2 the pool
    stays at 1.0 GB. Servers and rounds as above, 4 runs per arm at 10 sessions and 2 at 12, the
    order reversed from block to block (2026-12-22 to 24, on `07c37c6`). "Both" is 6 states and a
    cap of 2:

    | Sessions, round | First audio p50, neither / cap 2 / 6 states / both | p95 | Utterances/s | Peak GPU memory | In system RAM |
    |---|---|---|---|---|---|
    | 10, both sync | 1.37–1.68 / 1.33–1.63 / 1.33–1.76 / 1.27–1.51 s | 1.69–1.86 / 1.72–1.97 / 1.67–2.90 / 1.78–2.70 s | 2.61–2.75 / 2.56–2.79 / 2.47–2.68 / 2.47–2.77 | 11.1–11.2 / 9.1 / 9.6–9.7 / 7.6–7.7 GB | none |
    | 10, staggered | 3.06–3.47 / 2.82–3.49 / 2.71–3.32 / 2.81–3.33 s | 4.31–5.06 / 4.31–5.03 / 3.93–5.16 / 4.42–5.88 s | 1.58–1.77 / 1.58–1.74 / 1.62–1.87 / 1.61–1.81 | | none |
    | 12, first sync | 1.67–2.32 / 2.10–2.19 / 2.00–2.30 / 1.83–1.96 s | 3.89–4.06 / 3.39–3.67 / 2.34–3.90 / 3.95–4.32 s | 2.79–2.84 / 2.76–3.02 / 2.75–3.15 / 2.69–2.72 | 11.6 / 10.1 / 10.0–11.0 / 8.9 GB | **0.7–0.8 GB** / none / none / none |
    | 12, staggered | 3.93–3.95 / 4.14–4.25 / 3.20–3.67 / 3.99–4.03 s | 5.32–5.94 / 6.03–7.52 / 5.20–5.25 / 5.75–6.66 s | 1.90–1.94 / 1.74–1.82 / 1.77–1.83 / 1.74–1.77 | | **0.7 GB** / none / none / none |
    | 12, next sync | 2.01–2.13 / 1.70–2.91 / 1.74–2.26 / 1.70–1.82 s | 4.02–4.50 / 2.52–6.30 / 2.30–3.74 / 3.32–3.54 s | 2.79–2.80 / 2.29–3.07 / 2.86–3.05 / 2.81–2.83 | 11.4 / 10.2–11.0 / 11.0 / 8.9 GB | **1.9 GB** / none / none / none |

    - **The default stays no limit** (`auto`). A cap of 2 kept 12 sessions on the card, but first
      audio and throughput were no better for it: clauses waited 390–850 ms p50 and about 2 s p95
      for their turn in synchronized rounds. At 10 sessions it cost nothing measurable. Neither
      did it for a session alone in real time (jfk.wav 397 ms end to end p95 against 387–388, the
      sentences 643–647 against 643–647; medians of 5 runs, two blocks).
    - **For 12 sessions, 6 decoder states are the better choice.** Add the cap when the card must
      hold something else too, or is smaller: with both, 12 sessions peak at 8.9 GB and 10 at
      7.7 GB. Against 6 states alone that cost about 6% of the throughput at 12.
    - **2 is the number.** 4 and 6 let the pool grow to 2.0 GB, and 1.0–1.2 GB still spilled by the
      last round.
    - **14 sessions fit with both, but gain nothing:** 9.2 GB at the peak, nothing spilled and
      nobody refused, but 2.85–2.94 utterances/s, as at 12. First audio took 2.4–3.9 s p50
      synchronized (p95 5.6–6.1 s) and 5.1–5.3 s staggered. The GPU's time is the limit there, not
      its memory.
    - **One server crashed.** With both options at 10 sessions, a whisper decode stopped with
      "CUDA error: an illegal memory access was encountered" in the second in which Windows logged
      a GPU reset. The cause is not proven. This laptop had logged such resets on six days before
      either option existed, and 14 later servers with shared states, 7 of them at 10 sessions,
      ran without an error.
    - **Check WSL's load as well as Windows'.** Another project's simulations, running in WSL,
      disturbed five of these runs (and both that shrank the pool, below) unnoticed at first. They
      made the cap look 2–3× slower in some rounds at 10 sessions. Those runs were repeated, and
      the disturbed ones are not in the table.
  - **The other memory levers tried did not help** (12 sessions, one server and one synchronized
    round each, 2026-12-22). Each ONNX model's GPU arena keeps what it grew to. At 12 sessions,
    Kokoro's held 3.0 GB after one round and 3.0–4.0 GB after three, for at most 1.7–1.8 GB in use:
    it doubles as it grows, for 12 syntheses at once.
    - **Shrinking Kokoro's arena after every synthesis** (ONNX Runtime's
      `memory.enable_memory_arena_shrinkage`; three rounds, 2026-12-24) brought it back to 0.5 GB
      each time, at the same first audio. But the other models took the room: the peak stayed at
      11.3–11.6 GB, and 1.3 GB spilled in the third round. With a cap of 2 as well, nothing
      spilled, as with the cap alone, and the peak was no lower (11.0–11.1 GB). Removed again.
    - **Arenas that grow by what is asked** (ONNX Runtime's `kSameAsRequested`) held more, not
      less, once a round had run: Kokoro 3.3 GB against 3.0, emotion2vec+ 1.4 against 1.0, ECAPA
      0.58 against 0.53. Freed blocks in hundreds of small regions could not be merged.
    - **cuDNN's heuristic algorithm search** in place of the exhaustive one changed no arena.
    - **CTranslate2's allocator** (`CT2_CUDA_CACHING_ALLOCATOR_CONFIG` with no cache, or
      `CT2_CUDA_ALLOCATOR=cuda_malloc_async`) spilled as much or more: 1.8 and 0.8 GB, against 0.7.
    - **Warm-ups:** every Kokoro engine synthesizes a phrase when its session loads, 12 at once at
      start. Without them, 12 idle sessions took 1.0 GB less, but the first round grew Kokoro's
      arena back to 3.0 GB, so the peak did not move.
  - **Unpaced, whisper small fit about 8 sessions.** Up to 8 it serves as many utterances per
    second as base, with first audio about 30% later at 6 and 8 sessions. At 10 its peak memory
    reaches 11.2–11.6 GB of the card's 11.9. At 12 first audio takes 4.5 s against base's 1.7 s,
    and throughput is 28% lower.
  - **Small's extra memory grows with the sessions:** loaded and idle, 0.15 GB more than base at
    1 session and 0.5 GB at 12 (10.2 against 9.7 GB). At the peak of synchronized decodes it is
    about 1.2 GB more at 6 and 8 sessions (8.0 against 7.1 GB, 9.1 against 7.9 GB).
  - **A server for many sessions can trade small's accuracy for capacity:** base still gains at
    12 sessions. Run it with `--set asr.model_id=asr.whisper.base.q5_1 --set
    asr.language_switch_p=0.7`; base needs the lower threshold to switch to a Hindi speaker
    (`ml/README.md`, "Whisper small").
  - **Past the card's memory, everyone gets slow.** In November's run (base, before emotion2vec+
    was batched), 14 sessions reached 6.5–24.7 s first audio and 16 reached 36 s: every model
    slows at once (ASR final decode 10 s and emotion fusion 17 s p50 in one run), as when the
    driver spills GPU memory into system memory. No allocation fails and no client is refused.
    Windows shows the spill as shared GPU memory: with whisper small, a synchronized round of 12
    sessions put 0.6–0.8 GB there at its busiest, growing to 2.3–2.8 GB over the next rounds,
    and one of 10 sessions 0.1–0.2 GB ("Sessions are kept warm", above). With
    `asr.states: 6`, 12 sessions spilled nothing (above).
  - **Set `--max-sessions` from a load test on the server's own GPU**, at most what the table
    shows before latency climbs: 10 here with small and paced partials, 12 with
    `--set asr.states=6` as well, 10–12 with base. `--set tts.max_concurrent=2` does not raise
    it: 14 sessions then fit in memory, but wait longer and get no more done (above). Two ways of
    setting it from GPU memory were built and measured, and neither holds:
    - **Free memory, read as sessions load:** memory the engines cached in a busy round reads as
      used, so 5 of 8 clients were refused in a round that fit. Connections arriving together all
      passed the check before any of them had allocated.
    - **A session count, measured as warm sessions load idle:** it measured 375–424 MiB per
      session after the first and allowed 15–17 sessions. A running session takes about 0.45 GB
      more: at 8 sessions, memory went from 5.7 GB loaded to a 9.3 GB peak. 12 sessions then
      reached 5.2–6.2 s first audio p50 and 16 reached 13–14 s, with nobody refused.
  - **What grows first** (November, base), per stage p50 at 8 synchronized sessions against one: emotion fusion
    18 → 410 ms, TTS first chunk 55 → 225 ms, final translation 62 → 185 ms, ASR final decode 0 →
    ~120 ms. Each session's report (`stage_time`) adds up the time each stage spent processing,
    and the harness sums it over the sessions: a per-model profile under load.
  - **emotion2vec+ is batched across sessions** (`emotion.acoustic_batch: auto`, with an export
    that has a dynamic batch axis). It was the largest user of the GPU at 8 synchronized
    sessions: the emotion stage busy 36 s and the consistency check 11 s, against 23 s for NLLB.
    Every session's partial estimates are 1 s windows, so they batch without padding. Each row
    gets what it would alone (to 6e-6 in the logits), and waveforms of other lengths run alone.
    8 sessions, 3 interleaved blocks, medians of the runs:

    | | Unbatched | Batched |
    |---|---|---|
    | Synchronized (6 runs): first audio p50 / p95 | 1,502 / 1,650 ms | **1,296 / 1,453 ms** |
    | final caption p50 | 1,083 ms | **913 ms** |
    | emotion fusion p50 | 522 ms | **371 ms** |
    | Staggered (3 runs): first audio p50 / p95 | 3,022 / 4,062 ms | **2,512 / 3,278 ms** |
    | emotion fusion p50 | **92 ms** | 228 ms |

    Staggered arrivals seldom share a batch, and all of the model's calls now go through one
    worker, so emotion comes later. It is off the critical path there, behind the final
    translation (600–1,000 ms). Run to run, the spread overlaps: a likely gain, not a proven one.
  - **Fewer partial emotion estimates are not a free cut.** While someone speaks, the emotion
    stage runs emotion2vec+ every 500 ms on the last second, and the final emotion is smoothed
    from them. Through the whole pipeline on the 48 RAVDESS clips (`eval_ecs.py`, offline), the
    input emotion was read right 0.647 of the time, 0.569 with them every 1,000 ms, and 0.529
    with none.
  - **Staggered starts are slower than synchronized ones** from 8 sessions on. NLLB's batches are
    small (1–3 requests instead of about 4), and they run while other sessions' models use the
    GPU. NLLB was busy 13.9 s for the same 72 requests that took it 3.2 s synchronized. A final
    waited up to 0.8 s behind them, and up to 2.6 s at 10 sessions.
  - **Reordering NLLB's work does not help.** Staggered, 69% of finals shared a batch with other
    sessions' drafts and took twice as long as a final alone. At 8 staggered sessions, against
    arrival order:
    - **Finals first** (finals and drafts apart, waiting finals first): first audio p50 1,940 →
      1,775 ms, but p95 2,618 → 3,058 ms, and the longest wait for a caption update p95 2,215 →
      3,145 ms. Drafts that wait commit fewer words in time, so some finals decode more.
    - **Apart, in arrival order:** p50 2,041 → 2,214 ms and p95 2,705 → 3,378 ms. Finals then
      wait behind separate draft batches.

    Neither ships. The figures are in [docs/batching.md](../docs/batching.md), with the rest of
    the multi-session work.

The WebSocket protocol, on `ws://HOST:PORT/?rate=16000`, where `rate` is the client's sample rate
(sessions run at 16 kHz; the server resamples other rates):

| Direction | Frame | Content |
|---|---|---|
| client → server | binary | mono 16-bit little-endian PCM at `rate` |
| client → server | text | `{"type": "end"}`: no more speech; finish, play out, then `done` |
| server → client | text | `{"type": "ready", input_rate, output_rate, source_language, target_language}` once the models are loaded. Audio sent earlier is buffered, up to 30 s |
| server → client | text | one event per result, each with `type` and `utterance`: `transcript` (partial and final), `emotion` (V·A·D, label, confidence, emphasis), `translation` (drafts and the final; `truncated: true` on a final cut at its decode limit), `prosody` (the controller's plan), `consistency` (ECS and what 5.2 heard, per clause), `playout` |
| server → client | text | `{"type": "done", "session": {...}}`: the session export, after the last audio. Or `{"type": "error", message}` |
| server → client | binary | the translated speech: mono 16-bit little-endian PCM at `output_rate` (24 kHz), in 10 ms blocks. Silence is not sent |

Events come in pipeline order, and `done` comes last. Audio is a separate stream, as it plays.
So an utterance's first audio can arrive a few milliseconds before its `translation` event: key
captions on `utterance`, not on arrival order.

Measured through the server on the real engines (RTX 5070 Ti), the server's own end-to-end
telemetry matched the in-process runs of the time (the 2026-10-05 [benchmark](../docs/benchmark.md),
before speculative finals):

| Input | End to end through the server | In-process benchmark, 2026-10-05 |
|---|---|---|
| jfk.wav | p50 373 ms, p95 610 ms | p50 381–389 ms, p95 628–647 ms |
| 3 back-to-back sentences | p50 877 ms, p95 1655 ms | p50 844–893 ms, p95 1648–1687 ms |

The client saw 360–442 ms from the end of an utterance to its first translated audio, where no
earlier translation was still playing.

### gRPC

The `emotionedge.v1.Translator` service has one bidirectional streaming call, `Translate`, with
the same content as the WebSocket protocol, typed:

| | Messages |
|---|---|
| requests | an optional `StreamConfig {sample_rate}`, then `audio` (16-bit PCM bytes), then `EndOfSpeech` |
| responses | `Ready`, then as they happen `Transcript`, `Emotion` (an `EmotionPoint`: label, V·A·D), `Translation`, `Prosody`, `Consistency` (ECS and the `EmotionPoint` heard), `Playout`, and `audio` (the translated speech, 16-bit PCM at `Ready.output_rate`); last `Done {session_json}` or `Error` |
| status | `RESOURCE_EXHAUSTED` beyond `--max-sessions`, `INVALID_ARGUMENT` for a sample rate outside 8–192 kHz, `CANCELLED` when the client hangs up |

Generate a client for any language from the proto, for example
`python -m grpc_tools.protoc -I proto --python_out=. --grpc_python_out=. emotionedge/v1/translator.proto`.
`emotionedge stream` (`apps/cli/main.cpp`) is a C++ one: it streams a WAV at speaking pace and
prints the captions.

On the real engines (jfk.wav, warm session):

| Transport | End to end p50 | End to end p95 |
|---|---|---|
| gRPC, 2 calls | 381–389 ms | 595–631 ms |
| WebSocket, same server | 471 ms | 721 ms |

Both are in line with the in-process benchmark.

**Building gRPC with the engines:** Ubuntu's SentencePiece (for the NLLB tokenizer) carries its
own copy of protobuf and exports it. Next to gRPC's protobuf, that crashed the process. So with
`EE_WITH_GRPC` and `EE_WITH_CTRANSLATE2`, the build fetches SentencePiece v0.2.0 (pinned) and
builds it against the system protobuf, with its own abseil kept private.

### TLS and a token

Both transports take the same settings:

```bash
emotionedge serve --host 0.0.0.0 --port 8443 --grpc-port 50051 \
    --tls-cert server.pem --tls-key server.key --token-file token.txt
emotionedge stream --input speech.wav --grpc myhost:50051 --tls-ca ca.pem --token "$(cat token.txt)"
python apps/web/stream_wav.py speech.wav --url wss://myhost:8443/ --ca ca.pem --token "$(cat token.txt)"
```

| Setting | WebSocket | gRPC |
|---|---|---|
| `--tls-cert` / `--tls-key` (PEM) | `wss://` (IXWebSocket with OpenSSL; a build without OpenSSL refuses to start with them) | SSL server credentials |
| `--token` / `--token-file` | `Authorization: Bearer <token>` on the handshake, or `?token=` from browsers, which cannot set the header (the browser client has a token field). Refused: an `unauthorized` error, then close code 1008 | `authorization: Bearer <token>` metadata; refused with `UNAUTHENTICATED` |

- **No session is taken** for a refused client.
- **Tokens are compared in constant time.** `--token-file` keeps the token out of the process
  list.
- **Prefer the header to `?token=`:** a URL can end up in proxy logs and browser history.
- **A warning is printed** when `--host` is reachable from other machines but TLS or the token
  is missing. The token is only worth something over TLS.
- **No latency cost.** On the real engines, a plain and a secure server ran side by side (jfk.wav,
  5 interleaved runs each, medians):

  | | `ready` after connecting | End-to-end p50 / p95 |
  |---|---|---|
  | gRPC, plaintext | 0.00 s | 389 / 611 ms |
  | gRPC, TLS + token | 0.01 s | 373 / 614 ms |
  | WebSocket, `ws://` | 0.03 s | 397 / 614 ms |
  | WebSocket, `wss://` + token | 0.05 s | 389 / 631 ms |
- **Test certificates:** `tests/data/tls` holds a test-only CA and a localhost certificate for
  the tests. Its key is public: never serve with it.

Limit: **a client that stops reading** stalls its own session's playback.

## `emotionedge-desktop` (desktop app, 5.3)

![The desktop app after three sentences, real engines on an RTX 5070 Ti](../docs/images/desktop.png)

One window with the pipeline in-process:
- the captions: what was said, the emotion read from the voice (label and V·A·D), the Hindi as
  it is drafted and then finalized, and the ECS of the speech that played, with the emotion each
  clause sounded like;
- the latency budget, live: p50 and p95 per stage against the blueprint's budget, the
  translation queued to play, and dropouts;
- the microphone and speaker, and Listen / Play file / Stop.

Built with `-DEE_WITH_MINIAUDIO=ON -DEE_WITH_DESKTOP=ON`. It needs the X11 development headers
(apt: `libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev`). Wayland desktops,
WSLg included, run it through XWayland.

```bash
emotionedge-desktop --config config/pipeline.engines.yaml        # then Listen, or Play file
emotionedge-desktop --input speech.wav --mute --screenshot shot.png  # render one frame and exit
```

Hindi needs text shaping: vowel signs reorder and consonants join into conjuncts. Dear ImGui
does not do that. So HarfBuzz 14.5.1 (MIT) shapes each caption, and the glyphs are rasterized
by index into a texture ImGui draws from (`apps/desktop/shaped_text.cpp`). Dear ImGui v1.92.9b
(MIT), GLFW 3.5.1 (zlib) and HarfBuzz are fetched at pinned, hash-verified versions. So is Noto
Sans Devanagari (SIL Open Font License 1.1), the font for both scripts; the build puts its
license next to it.

`--screenshot` renders into a hidden window and saves a frame, by default one second after the
session ends. That is how the UI is checked without a person at the screen. CI runs it under
Xvfb on the stand-in engines and keeps the image. The microphone path is the same as
`emotionedge live`; it was not exercised for this change.

## Planned (roadmap phase 5 "Ship")

- **Android and Jetson** builds.
