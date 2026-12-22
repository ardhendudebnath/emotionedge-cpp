#include "core/asr/asr_stage.hpp"

#include <algorithm>

#include "core/asr/scripted_engine.hpp"
#include "core/runtime/log.hpp"
#include "core/telemetry/telemetry.hpp"

namespace ee {

std::string whisper_model_key(const Params& params, bool on_gpu) {
    return !on_gpu && (params.has("cpu_model_id") || params.has("cpu_model")) ? "cpu_model" : "model";
}

Params whisper_params(const Params& params, const std::string& key) {
    Params out = params;
    if (key != "cpu_model") return out;
    for (const std::string name : {"language_switch_p", "partial_max_busy"}) {
        if (params.has("cpu_" + name)) out.set(name, params.str("cpu_" + name));
    }
    return out;
}

Params asr_stage_params(const Params& params) {
#if defined(EE_HAVE_WHISPER)
    if (params.str("engine", "scripted") == "whisper")
        return whisper_params(params, whisper_model_key(params, whisper_runs_on_gpu(params)));
#endif
    return params;
}

std::unique_ptr<IAsrEngine> make_asr_engine(const Params& params, const ModelRegistry* registry) {
    const std::string kind = params.str("engine", "scripted");
    if (kind == "scripted") {
        const std::string script = params.str("script");
        if (script.empty()) throw ConfigError("asr engine 'scripted' needs a 'script' file (see ScriptedAsrEngine)");
        return std::make_unique<ScriptedAsrEngine>(ScriptedAsrEngine::from_file(script));
    }
    if (kind == "whisper") {
#if defined(EE_HAVE_WHISPER)
        const std::string key = whisper_model_key(params, whisper_runs_on_gpu(params));
        const std::string model = resolve_model_path(params, registry, key);
        if (model.empty()) throw ConfigError("asr engine 'whisper' needs a 'model' path or 'model_id'");
        const Params engine_params = whisper_params(params, key);
        if (key == "cpu_model")
            log::info("asr: on the CPU, so ", params.str("cpu_model_id", model), " (cpu_model), language_switch_p ",
                      engine_params.str("language_switch_p", "0.7"), ", partial_max_busy ",
                      engine_params.str("partial_max_busy", "0"));
        return make_whisper_engine(model, engine_params);
#else
        (void)registry;
        throw ConfigError("asr engine 'whisper' needs a build with -DEE_WITH_WHISPER=ON");
#endif
    }
    throw ConfigError("unknown asr engine '" + kind + "' (scripted | whisper)");
}

void StreamingAsrStage::open(StageContext& ctx) {
    ctx_ = &ctx;
    const Params& p = ctx.params();
    rate_ = ctx.pipeline().sample_rate;
    // The session's language prior starts in the pipeline's source language (LanguagePrior).
    Params engine_params = p;
    if (!engine_params.has("language_prior")) engine_params.set("language_prior", ctx.pipeline().source_language);
    // whisper's `states: N` are shared by every session the process runs: no more than those.
    if (!engine_params.has("sessions")) engine_params.set("sessions", std::to_string(ctx.services().sessions));
    engine_.publish(std::shared_ptr<IAsrEngine>(make_asr_engine(engine_params, ctx.services().models)));
    agreement_ = LocalAgreement(static_cast<int>(p.integer("agreement", 2)));
    partial_interval_ = static_cast<std::size_t>(rate_ * p.integer("partial_interval_ms", 500) / 1000);
    min_partial_ = static_cast<std::size_t>(rate_ * p.integer("min_partial_ms", 1000) / 1000);
    const double max_busy = asr_stage_params(p).number("partial_max_busy", 0.0);
    if (max_busy < 0.0 || max_busy > 1.0) throw ConfigError("asr: partial_max_busy must be in [0, 1] (0 or 1 = no pacing)");
    pacer_ = PartialPacer(ctx.deterministic() ? 0.0 : max_busy);
    language_hint_ = p.str("language", ctx.pipeline().source_language);
    audio_.reserve(static_cast<std::size_t>(rate_) * 20);
    speculation_ = SpeculationTracker(static_cast<std::size_t>(rate_ * p.integer("speculate_ms", 0) / 1000));
    speculate_pad_ = static_cast<std::size_t>(rate_ * p.integer("speculate_pad_ms", 0) / 1000);
    auto& metrics = ctx.services().telemetry->metrics();
    kept_ = &metrics.counter("ee_speculative_finals_kept_total",
                             "Final passes started in the endpoint hangover and used", {{"stage", "asr"}});
    wasted_ = &metrics.counter("ee_speculative_finals_wasted_total",
                               "Final passes started in the endpoint hangover, dropped as speech resumed", {{"stage", "asr"}});
    overruled_ = &metrics.counter("ee_asr_language_overruled_total",
                                  "Utterances whose detected language the session's language prior overruled");
    skipped_partials_ = &metrics.counter("ee_asr_partials_skipped_total",
                                         "Partial decodes skipped to keep partials within partial_max_busy");
}

void StreamingAsrStage::partial() {
    const TimePoint start = ctx_->now();
    if (!pacer_.ready(start)) {
        skipped_partials_->inc();
        return;
    }
    emit_partial(transcribe(false));
    pacer_.decoded(start, ctx_->now());
}

void StreamingAsrStage::process(Frame& f) {
    if (f.kind != FrameKind::Audio || f.utterance == 0) return;
    if (f.utterance != utterance_) {
        utterance_ = f.utterance;
        audio_.clear();
        agreement_.reset();
        next_partial_at_ = std::max(partial_interval_, min_partial_);
        start_pos_ = f.stream_pos;
        src_start_ = f.src_start;
        last_partial_.clear();
        language_.clear();
        speculation_.reset();
    }
    audio_.insert(audio_.end(), f.audio.begin(), f.audio.end());

    if (f.has(frame_flags::kEndpoint)) {
        src_start_ = f.src_start;
        src_end_ = f.src_end;
        origin_ = f.t_origin;
        if (speculation_.holds()) {  // decoded in the hangover; only quiet audio came since
            kept_->inc();
            if (!early_.language.empty()) language_ = early_.language;
            note_language(early_);
            emit_final(early_);
        } else {
            emit_final(transcribe(true));
        }
        speculation_.reset();
        utterance_ = 0;
        return;
    }
    switch (speculation_.on_audio(f)) {
    case SpeculationTracker::Event::Start: early_ = transcribe(true, true); return;
    case SpeculationTracker::Event::Cancel: wasted_->inc(); break;
    case SpeculationTracker::Event::None: break;
    }
    if (audio_.size() >= next_partial_at_) {
        partial();
        while (next_partial_at_ <= audio_.size()) next_partial_at_ += partial_interval_;
    }
}

AsrResult StreamingAsrStage::transcribe(bool final, bool early) {
    const std::shared_ptr<IAsrEngine> engine = engine_.acquire();
    AsrRequest request;
    request.audio = audio_;
    request.tentative = early;
    if (early && speculate_pad_ > 0) {
        padded_.assign(audio_.begin(), audio_.end());
        padded_.resize(audio_.size() + speculate_pad_, 0.0f);
        request.audio = padded_;
    }
    request.sample_rate = rate_;
    request.utterance_start_s = static_cast<double>(start_pos_) / rate_;
    request.final = final;
    request.language = language_hint_;

    const TimePoint t0 = Clock::now();
    AsrResult result = engine->transcribe(request);
    const double decode_s = seconds_between(t0, Clock::now());
    const double audio_s = static_cast<double>(audio_.size()) / rate_;
    if (audio_s > 0.0) ctx_->services().telemetry->record_rtf(static_cast<float>(decode_s / audio_s));
    if (!early && !result.language.empty()) language_ = result.language;  // an early final's, if it is used
    if (!early) note_language(result);
    return result;
}

void StreamingAsrStage::note_language(const AsrResult& result) {
    if (result.detected_language.empty()) return;
    log::debug("asr: utterance ", utterance_, " heard as ", result.detected_language, " (p ", result.detected_p,
               "), transcribed in ", result.language);
    if (result.detected_language != result.language) overruled_->inc();
}

void StreamingAsrStage::emit_final(const AsrResult& result) {
    ctx_->services().telemetry->mark(utterance_, telemetry::Milestone::AsrFinal, ctx_->now());
    const std::vector<Word> words = agreement_.finalize(result.words);
    emit(words, static_cast<std::uint32_t>(words.size()), true);
}

void StreamingAsrStage::emit_partial(const AsrResult& result) {
    agreement_.update(result.words);
    const std::vector<Word> words = agreement_.current();
    const std::string text = join_words(words);
    if (text.empty() || text == last_partial_) return;  // nothing new to show
    last_partial_ = text;
    emit(words, static_cast<std::uint32_t>(agreement_.committed().size()), false);
}

void StreamingAsrStage::emit(const std::vector<Word>& words, std::uint32_t stable, bool final) {
    Frame& out = ctx_->make(FrameKind::Transcript);
    out.utterance = utterance_;
    out.stream_pos = start_pos_;
    out.src_start = src_start_;
    out.src_end = src_end_;
    out.t_origin = origin_;
    out.flags = final ? frame_flags::kFinal : 0u;
    out.words = words;
    out.text = join_words(words);
    out.stable_words = stable;
    out.language = language_.empty() ? language_hint_ : language_;
    if (out.language == "auto") out.language = ctx_->pipeline().source_language;
    ctx_->emit(out);
}

}  // namespace ee
