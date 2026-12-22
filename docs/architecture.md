# Architecture: blueprint → code

This maps each box of the *EmotionEdge-C++ Architecture* blueprint (v2) to the code that
implements it, with its status in this first pass.

**Status key:**
- **done**: implemented and tested.
- **stand-in**: a transparent built-in engine that keeps the pipeline runnable without model files.
- **adapter**: the real engine's adapter, compiled with its CMake option (off by default).
- **planned**: named roadmap phase.

## Real-time C++ core

One process, no Python at runtime. Stages exchange `Frame`s (`core/runtime/frame.hpp`) through
lock-free SPSC queues and implement the blueprint's contract:

```cpp
struct IStage { virtual void process(Frame&) = 0; };   // core/runtime/stage.hpp (+ open/tick/close)
```

The graph (stages, edges, threads) is YAML: `config/pipeline.yaml`, or `config/pipeline.engines.yaml`
for the real engines.

### 01 · Capture

| Box | Code | Status |
|---|---|---|
| 1.1 Audio capture: miniaudio, 16 kHz mono f32, 20 ms frames, zero-alloc callback, SPSC ring | `audio/device.cpp`, `audio/ring_buffer.hpp`, `audio/frontend.cpp` | done; miniaudio **adapter** (`EE_WITH_MINIAUDIO`) |
| 1.2 Front-end DSP: echo cancel (reference = our TTS), neural noise suppression, AGC + loudness | `audio/dsp.cpp`, `audio/frontend.cpp`, `audio/echo_sim.cpp` | AGC + limiter **done**. Echo cancellation: the reference path is **done**. It is tapped where the device plays (`RingSink::set_played_tap`) and consumed in lockstep with the microphone. `EchoSimulator` closes the loudspeaker → microphone loop for real-time file runs (`--echo-sim`). The canceller is **open**: SpeexDSP and WebRTC AEC3 were measured and not adopted (README, "Echo cancellation"). RNNoise (`INoiseSuppressor`) **planned**. What noise costs without it is measured (`ml/eval/eval_noise.py`; README, "Background noise"). In steady noise the loss started at the VAD (1.3), whose recurrent state drifted (now mostly fixed), and the rest is the recognizer's. In babble, the AGC lifts the other talkers between phrases, and endpointing fails |
| 1.3 VAD & segmenter: speech/silence every ~30 ms, 160 ms hangover, partial chunks, barge-in | `audio/speech_detector.cpp`, `audio/silero_detector.cpp`, `audio/segmenter.cpp` | **done** (energy detector **stand-in**; Silero v5/v6 **adapter**, `EE_WITH_ONNXRUNTIME`). In steady noise Silero's recurrent state drifts, so it keeps a second state, refreshed every 4 s between utterances, that may start an utterance but not prolong one: missed utterances in white and pink noise fell from 121 to 75 (README, "Background noise"). Its barge-in fires on any speech; the engines config uses 1.4's speaker-aware one instead |
| 1.4 Speaker encoder: ECAPA-TDNN, 192-d voice print for the TTS | `audio/speaker.cpp`, `audio/ecapa_encoder.cpp` | ECAPA-TDNN (SpeechBrain, exact ONNX export) **done**; pitch voice print **stand-in**. Every print also carries the speaker's median F0, which picks the TTS voice. ECAPA cosine against synthetic voices gets the gender right for only 11/24 RAVDESS actors; F0 gets 23/24. Speaker-aware barge-in **done** (phase 4, `VoiceGate`): speech over the playing translation is judged after 1.5 s, and only another voice cancels it. The interpreted speaker talking on, and the translation's own echo, do not |

### 02 · Perceive

| Box | Code | Status |
|---|---|---|
| 2.1 Streaming ASR: whisper.cpp, LocalAgreement-2, partial + final, word timestamps, language ID | `asr/local_agreement.cpp`, `asr/asr_stage.cpp`, `asr/whisper_engine.cpp` | **done**; scripted **stand-in**; whisper.cpp **adapter** (`EE_WITH_WHISPER`). CUDA backend with `EE_WHISPER_CUDA`: final decode 32–37 ms p50 on jfk.wav, against ~230 ms on the CPU, with identical transcripts. Speculative final (phase 5, `speculate_ms`, `runtime/speculation.hpp`): the final decode starts 96 ms into the 160 ms endpoint hangover (the segmenter marks quiet windows `kQuiet`), on the audio so far padded with silence to the hangover's length. It is used if no speech follows; it is tentative, so a dropped one leaves no detected language behind. jfk.wav end to end p50 397 → 348 ms, p95 639 → 582 ms; RAVDESS WER unchanged. Language prior (phase 5, `asr/language_prior.hpp`): whisper names each utterance's language from its first second, and short shouts and noise flip it. The session starts in the source language and moves only when whisper is at least 0.7 sure of another one (`language_switch_p`) |
| 2.2 Emotion engine: acoustic (emotion2vec), prosody (F0 · energy · rate · jitter), lexical (DistilRoBERTa), gated late fusion, EMA | `emotion/prosody_features.cpp`, `emotion/acoustic.cpp`, `emotion/onnx_acoustic.cpp`, `emotion/lexical.cpp`, `emotion/fusion.cpp`, `emotion/emotion_stage.cpp` | fusion, EMA, prosody features (YIN F0) **done**; emotion2vec+ base and DistilRoBERTa (with a C++ byte-level BPE tokenizer) through ONNX Runtime **done** (phase 2: classifiers mapped to V·A·D by `emotion/class_mapping.cpp`); prosody-rules and lexicon remain as **stand-ins** for builds without ORT. The acoustic final is speculative too (`speculate_ms`, as in 2.1): 65 → 22 ms after the endpoint on jfk.wav, RAVDESS input accuracy 32 → 33 of 48 |

### 03 · Understand

| Box | Code | Status |
|---|---|---|
| 3.1 Context & emotion state: join text + emotion, hysteresis, emphasis = energy peaks on word timestamps | `emotion/state_tracker.cpp`, `emotion/fusion.cpp` | **done** |
| 3.2 Emotion-aware translation: NLLB-200 INT8 on CTranslate2, `<emo=… a=… reg=…>` control tokens, wait-k drafts, final re-translation keeping the prefix, emphasis → target words, glossary, neutral fallback below τ | `translate/*` | **done**; phrasebook **stand-in**; CTranslate2 + SentencePiece **adapter** (`EE_WITH_CTRANSLATE2`); phase-2 NLLB-600M LoRA trained on the control prefix (`ml/train/finetune_nllb_lora.py`). MT output is stripped of any echoed `<emo=…>` span before TTS and captions. Streaming final pass (phase 5, `stream: on` in `pipeline.cpu-fast.yaml`, off by default): the first `stream_words` words are decoded greedily and sent ahead (`frame_flags::kLeading`), the controller (on T6, free while T4 decodes and T5 synthesizes) plans them and the TTS speaks their first clause while the rest is translated with them as prefix. Emphasis is aligned by NLLB's attention (the `<em>` markup reaches the adapter: `ITranslator::reads_markup`) |
| 3.3 Expressivity profiles per language | `prosody/expressivity.cpp`, `config/expressivity.yaml` | **done** (values are placeholders to calibrate) |

### 04 · Express

| Box | Code | Status |
|---|---|---|
| 4.1 Emotion controller: V·A·D → pitch, range, rate, energy, pauses, voice quality; relative to the target baseline; emphasis boosts; closed-loop correction; 128-d style vector | `prosody/controller.cpp`, `prosody/controller_stage.cpp`, `prosody/style.cpp` | rules v1 + closed loop **done**. Learned plan **done** (phase 4, `LearnedProsody`): rate, pitch, range and contour per emotion are searched against the consistency judge at the strengths the controller applies them (`ml/train/learn_controller.py`). An emotion is adopted only if an independent judge agrees on held-out sentences; `plan_emotions` then keeps those that also gained end to end. For Kokoro that is sadness, whose output valence and dominance now move toward it (arousal does not yet); the other emotions keep the rules. For Kokoro, per-emotion offsets in its 256-d style space are learned against an emotion classifier (`ml/train/learn_style_offsets.py`) and applied by V·A·D strength and confidence. The 128-d placeholder anchors remain for other engines |
| 4.2 Expressive TTS: StyleTTS2 on style vector + voice print, clause chunker, HiFi-GAN 24 kHz, Piper/VITS fallback | `tts/clause_chunker.cpp`, `tts/formant_synth.cpp`, `tts/piper_engine.cpp`, `tts/tts_stage.cpp` | chunker **done** (first clause cappable for slow vocoders). Kokoro-82M (StyleTTS2 family, 24 kHz) **done** (`tts/kokoro_engine.cpp`, `tts/kokoro_g2p.cpp` = misaki's G2P ported to C++): the controller drives its durations, F0 shift, range, accents and final contour. On CUDA a clause takes ~70–95 ms whatever its length. Adaptive pacing **done** (phase 4, `PacingConfig`): an utterance is spoken up to 1.3× faster when it would wait behind earlier audio, or would outlast the speaker's usual gap. Piper **fallback**; formant **stand-in** |

### 05 · Deliver

| Box | Code | Status |
|---|---|---|
| 5.1 Playback: 60 ms jitter buffer, chunk crossfade, AEC reference, source ducking | `audio/playback.cpp`, `pipeline/session.cpp` (`mix_with_ducking`) | **done**; publishes how far playout runs behind (`AudioIo::playout_delay`) for 4.2's pacing. Catch-up (phase 5): while newer speech waits, the device plays the queued translation up to 1.3× faster (`audio/time_compressor.cpp`, WSOLA in `RingSink::pull`), never into the next one's start; first audio is then marked as it plays |
| 5.2 Emotion consistency: ECS = 1 − ‖ΔVAD‖/2√3, nudge 4.1 below threshold, log per utterance | `emotion/consistency_stage.cpp`, `telemetry/ecs.hpp` | **done**; with the engines config the output is judged by emotion2vec+ (language-agnostic, one session shared with 2.2) |
| 5.3 Outputs: speaker, live captions with emotion tags, gRPC/WebSocket, CLI/desktop, WAV + SRT/JSON | `pipeline/recorder.cpp`, `server/session_pool.cpp`, `server/websocket_server.cpp`, `server/grpc_server.cpp`, `server/security.cpp`, `proto/`, `apps/cli`, `apps/web` | CLI, WAV, SRT, JSON **done**. WebSocket and gRPC **done** (phase 5, `emotionedge serve`, `EE_WITH_WEBSOCKET`, `EE_WITH_GRPC`). Both transports share one pool of warm live sessions, one session per client. Speech comes in; each result goes out as the recorder receives it (`event_json`; typed messages over gRPC), and the translated speech at playback pace. It adds no measurable latency. Both take TLS (`--tls-cert`/`--tls-key`: `wss://`, SSL credentials) and a bearer token (`--token`/`--token-file`, compared in constant time; refused before a session is taken). Desktop app **done** (`apps/desktop`, `EE_WITH_DESKTOP`): Dear ImGui with captions, emotion, ECS and the live latency budget, built on `pipeline/live_view.cpp`. Its Hindi is shaped by HarfBuzz, which ImGui cannot do. |

## Edge runtime (cross-cutting)

| Service | Code | Status |
|---|---|---|
| Inference runtime: ORT execution providers CPU / CUDA / TensorRT / OpenVINO / CoreML / NNAPI, IOBinding, INT8/FP16 | `runtime/onnx.cpp`; device profiles in `models/manifest.json`; `pipeline.device` in the YAML | CUDA **done** (phase 4, measured on an RTX 5070 Ti): `pipeline.device: auto` puts Kokoro, emotion2vec+, ECAPA, NLLB (CTranslate2 CUDA, INT8/FP16) and whisper.cpp (`EE_WHISPER_CUDA` builds) on the GPU when the build has it, and falls back to the CPU otherwise. Devices can differ per model in one stage (`acoustic_device`, `lexical_device`). Other EPs: **adapter** (selection only). Silero binds its output buffers |
| Scheduler: thread per stage, core-pinned, lock-free queues + backpressure, drops stale partials, never audio | `runtime/graph.cpp`, `runtime/spsc_queue.hpp`, `runtime/thread_util.cpp` | **done** (deterministic single-thread mode for offline runs and tests) |
| Telemetry: per-stage p50/p95, RTF, ECS, queue depth, Perfetto trace, Prometheus | `telemetry/*` | **done** |
| Model registry: SHA-256 verified files, hot-swap per language pair, device profiles | `runtime/model_registry.cpp`, `runtime/sha256.cpp` | **done** |
| Shared models: each loaded once per process, used by every session (the streaming server's) | `runtime/shared_cache.{hpp,cpp}`, `runtime/batcher.hpp`, `runtime/onnx.cpp`, `asr/whisper_engine.cpp`, `translate/ct2_translator.cpp` | **done** (phase 5): whisper.cpp shares a context and keeps a decoder state per session. CTranslate2 shares one translator. On a GPU, sessions' sentences that arrive while it is busy go in its next batch (`runtime/batcher.hpp`): three clients at once 991 → 582 ms end to end p50 on jfk.wav, one client unchanged. On the CPU, each session that may run at once gets a replica, and the replicas share the weights. Every ORT model is one session. With 3 sessions on the GPU: 5.1 GB instead of 6.6 GB, 0.6 GB per extra session instead of 1.9 GB, same latency. The server keeps the models loaded between sessions (`ModelRetention`): a full server had reloaded them all after each round |
| Config & plugins: YAML pipeline graph, `IStage` for new engines, language packs | `runtime/config.cpp`, `runtime/stage_registry.cpp`, `pipeline/builtin_stages.cpp` | **done** |

## Threading model (p.2)

| Thread | Blueprint | `config/pipeline.yaml` |
|---|---|---|
| T0 | audio I/O callback | miniaudio device callbacks (`audio/device.cpp`) or `PacedFeeder`/`PacedDrain` in benchmarks |
| T1 | DSP + VAD, 20 ms tick | `frontend`, `segmenter` |
| T2 | streaming ASR | `asr` |
| T3 | emotion engine | `emotion`, `speaker`, `consistency` |
| T4 | state + MT + controller | `state`, `translate`, `controller` (`pipeline.engines.yaml`: `state`, `translate`) |
| T5 | TTS + vocoder | `tts` |
| T6 | playback | `playback`, `recorder` (`pipeline.cpu-fast.yaml`: also `controller`, so it plans a streamed translation's leading words while T4 decodes the rest and T5 synthesizes) |
| T7 | telemetry flush | built into the scheduler (`telemetry.flush_ms`) |

A thread pins to a core set (`cores: [2, 3, 4, 5]`, or `core: N`). Worker threads that an engine
starts from it inherit the set: whisper.cpp starts its ggml workers on every decode. So the set
must cover the stage's `threads`, and `validate()` rejects a config where it does not. With four
spinning whisper workers pinned to one core, the real-time pipeline stalled.

## Latency budget (p.2)

`ee_bench` measures every row from per-utterance milestones (`telemetry/telemetry.cpp`). The
table below is the real-time paced run over 9 utterances (Release build on a WSL2 x86-64 dev
machine, stand-in engines). It measures the runtime's own overhead, not the neural engines.
[benchmark.md](benchmark.md) has the same rows for the real engines, on CPU and GPU.

| Row | Budget | p50 | p95 |
|---|---|---|---|
| VAD endpoint hangover | 160 ms | 170 ms | 174 ms |
| Emotion fusion (parallel) | 40 ms | 3.6 ms | 4.6 ms |
| ASR final decode | 220 ms | 0.4 ms | 1.6 ms |
| Emotion state | 10 ms | 0.4 ms | 0.6 ms |
| Translation, final pass | 120 ms | 0.1 ms | 0.2 ms |
| Emotion controller | 5 ms | 0.0 ms | 0.1 ms |
| TTS first chunk | 160 ms | 5.6 ms | 11.6 ms |
| Playout buffer | 60 ms | 0.4 ms | 0.6 ms |
| **End to end** | **< 800 ms p95** | 186 ms (p95) | |

The same run met the other success targets too: ECS 0.81 (≥ 0.75), peak RAM 53 MB (< 3 GB) and
0 dropouts. The hangover row is 5 × 32 ms detector windows plus up to one window of detection
phase.

## Emotion model (p.3)

Every stage speaks V·A·D (`core/emotion/emotion_types.hpp`). The label prototypes are read off
the blueprint's map and shared with `ml/` through `config/emotion_space.json`. The controller
reproduces the walkthrough plan (pitch +15 %, range +30 %, rate +10 %, energy +4 dB, pause 80 ms,
accent ×1.4); `tests/prosody/test_controller.cpp` checks it. `emotionedge demo` runs the whole
walkthrough end to end, and `tests/pipeline/test_pipeline_e2e.cpp` checks every step of it.
