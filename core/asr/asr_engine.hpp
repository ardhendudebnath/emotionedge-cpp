#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/asr/transcript.hpp"
#include "core/runtime/config.hpp"
#include "core/runtime/model_registry.hpp"

namespace ee {

struct AsrRequest {
    std::span<const float> audio;   ///< mono: the utterance so far, from its first sample
    int sample_rate = 16000;        ///< whisper.cpp requires 16 kHz
    double utterance_start_s = 0.0; ///< input-timeline position of audio[0]
    bool final = false;             ///< endpoint reached: last decode of this utterance
    std::string_view language;      ///< hint; "" or "auto" = detect
    /// An early final that may be thrown away (speculate_ms): the engine keeps nothing it learns
    /// from it, such as the language it detected for the utterance.
    bool tentative = false;
};

struct AsrResult {
    std::vector<Word> words;  ///< times relative to audio[0]
    std::string language;     ///< the language transcribed in, ISO 639-1
    /// When this decode detected the language: the most probable one and its probability. It
    /// differs from `language` when the session's language prior overruled it (LanguagePrior).
    std::string detected_language;
    float detected_p = 0.0f;
};

/// Speech recognizer slot (blueprint 2.1). Engines re-decode the whole utterance on each call;
/// the streaming stage turns successive hypotheses into stable partials (LocalAgreement-2).
class IAsrEngine {
public:
    virtual ~IAsrEngine() = default;
    [[nodiscard]] virtual AsrResult transcribe(const AsrRequest& request) = 0;
};

/// `engine: scripted` (+ `script`) or `whisper` (+ `model`/`model_id`, `cpu_model`/`cpu_model_id`,
/// `threads`, `beam`, `language_prior`, `language_switch_p`/`cpu_language_switch_p`: LanguagePrior).
[[nodiscard]] std::unique_ptr<IAsrEngine> make_asr_engine(const Params& params, const ModelRegistry* registry);

/// The params key of the whisper model to load. A model that suits a GPU can be far too slow on
/// the CPU (whisper small decodes ~13x slower there than base), so `cpu_model` (a path) or
/// `cpu_model_id` names the one to load when the engine runs on the CPU; otherwise "model".
[[nodiscard]] std::string whisper_model_key(const Params& params, bool on_gpu);

/// The params for the model `key` names: with the CPU model, `cpu_language_switch_p` and
/// `cpu_partial_max_busy` (if set) replace `language_switch_p` and `partial_max_busy`. Each
/// model's language detections need their own threshold: small names Hindi right more often than
/// base, so it can switch at a surer p (LanguagePrior). And base's partials on the CPU take ~150 ms
/// even alone, where pacing (PartialPacer) would skip some.
[[nodiscard]] Params whisper_params(const Params& params, const std::string& key);

/// The ASR stage's params for the model its engine loads: whisper_params for a whisper engine
/// (in a build with whisper), `params` otherwise.
[[nodiscard]] Params asr_stage_params(const Params& params);

#if defined(EE_HAVE_WHISPER)
[[nodiscard]] std::unique_ptr<IAsrEngine> make_whisper_engine(const std::string& model_path, const Params& params);
/// Whether a whisper engine with these params runs on a GPU: not `device: cpu` (or `gpu: false`),
/// and whisper.cpp was built with a GPU backend.
[[nodiscard]] bool whisper_runs_on_gpu(const Params& params);
#endif

}  // namespace ee
