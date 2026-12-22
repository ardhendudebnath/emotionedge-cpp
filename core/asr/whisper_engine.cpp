// whisper.cpp adapter (blueprint 2.1). Compiled only with -DEE_WITH_WHISPER=ON.
#include <ggml-backend.h>
#include <whisper.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "core/asr/asr_engine.hpp"
#include "core/asr/language_prior.hpp"
#include "core/runtime/log.hpp"
#include "core/runtime/shared_cache.hpp"
#include "core/runtime/utf8.hpp"

namespace ee {

namespace {

void forward_whisper_log(ggml_log_level level, const char* text, void* /*user_data*/) {
    std::string_view line(text);
    while (!line.empty() && line.back() == '\n') line.remove_suffix(1);
    if (level == GGML_LOG_LEVEL_ERROR) {
        log::error("whisper: ", line);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        log::warn("whisper: ", line);
    } else if (level == GGML_LOG_LEVEL_INFO && !line.empty()) {
        log::debug("whisper: ", line);
    }
}

/// The first GPU device ggml was built with (CUDA, Metal, Vulkan, ...), if any.
const char* ggml_gpu_name() {
    for (std::size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) return ggml_backend_dev_description(dev);
    }
    return nullptr;
}

// Whisper's encoder always sees a 30 s window (1500 positions, 50 per second). Utterances are a
// few seconds long, so `audio_ctx: auto` encodes a shorter window: the audio plus a margin in
// 128-position steps, never below kMinAutoCtx. Much shorter windows are fragile. On jfk.wav,
// 256 lost a 0.7 s "Ask not" and 384 hallucinated "[MUSIC]" into a fallback loop, while 512
// matched the full window at ~3x less compute. `audio_ctx: 0` keeps the full window.
constexpr int kFullAudioCtx = 1500;
constexpr int kMinAutoCtx = 512;
constexpr int kCtxPerSecond = 50;

int auto_audio_ctx(std::size_t samples) {
    const int needed = static_cast<int>((samples * kCtxPerSecond + WHISPER_SAMPLE_RATE - 1) / WHISPER_SAMPLE_RATE);
    const int padded = (needed + 64 + 127) / 128 * 128;  // >= 1.3 s of margin
    return std::clamp(padded, kMinAutoCtx, kFullAudioCtx);
}

/// The model's weights, loaded once per process for each file and device. Every engine decodes
/// against them with its own whisper_state (KV caches, compute buffers, backends), which
/// whisper.cpp allows from several threads at once.
std::shared_ptr<whisper_context> shared_context(const std::string& model_path, const whisper_context_params& cparams) {
    static SharedCache<whisper_context> contexts;
    const std::string key = std::filesystem::weakly_canonical(model_path).string() +
                            (cparams.use_gpu ? "|gpu" + std::to_string(cparams.gpu_device) : std::string("|cpu"));
    return contexts.get(key, [&] {
        whisper_context* ctx = whisper_init_from_file_with_params_no_state(model_path.c_str(), cparams);
        if (ctx == nullptr) throw ConfigError("cannot load whisper model '" + model_path + "'");
        return std::shared_ptr<whisper_context>(ctx, whisper_free);
    });
}

/// Decoder states that the engines of one context share (`states: N`), N at most. A decode
/// borrows one for its call only. Every call starts afresh: no_context clears the prompt, and
/// whisper.cpp re-seeds its decoders' generators. Which state serves a call does not change its
/// result. A state holds its KV caches, compute buffers and GPU backend: about 320 MiB of GPU
/// memory for whisper small, per session without a pool.
class StatePool {
public:
    StatePool(std::shared_ptr<whisper_context> ctx, std::size_t size) : ctx_(std::move(ctx)) {
        for (std::size_t i = 0; i < size; ++i) {
            whisper_state* state = whisper_init_state(ctx_.get());
            if (state == nullptr) {
                for (whisper_state* s : all_) whisper_free_state(s);
                throw ConfigError("cannot allocate whisper state " + std::to_string(i + 1) + " of " + std::to_string(size));
            }
            all_.push_back(state);
        }
        idle_ = all_;
    }
    ~StatePool() {
        for (whisper_state* s : all_) whisper_free_state(s);
    }
    StatePool(const StatePool&) = delete;
    StatePool& operator=(const StatePool&) = delete;

    /// A state, returned to the pool when the lease ends.
    class Lease {
    public:
        Lease(StatePool& pool, whisper_state* state) : pool_(&pool), state_(state) {}
        ~Lease() {
            if (pool_ != nullptr) pool_->release(state_);
        }
        Lease(Lease&& other) noexcept : pool_(std::exchange(other.pool_, nullptr)), state_(other.state_) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease& operator=(Lease&&) = delete;
        [[nodiscard]] whisper_state* get() const noexcept { return state_; }

    private:
        StatePool* pool_;
        whisper_state* state_;
    };

    /// Waits while every state is in use. `waited_ms` is how long it waited.
    Lease acquire(double& waited_ms) {
        const auto start = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return !idle_.empty(); });
        whisper_state* state = idle_.back();
        idle_.pop_back();
        waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return Lease(*this, state);
    }

    /// Runs `warm` once on each state, the first time any engine asks: a state's first decode
    /// pays for allocations and its GPU backend's start-up, which no utterance should.
    template <typename Warm>
    void warm_once(Warm&& warm) {
        std::call_once(warmed_, [&] {
            for (whisper_state* s : all_) warm(s);
        });
    }

    [[nodiscard]] std::size_t size() const noexcept { return all_.size(); }

private:
    void release(whisper_state* state) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            idle_.push_back(state);
        }
        cv_.notify_one();
    }

    std::shared_ptr<whisper_context> ctx_;  ///< outlives the states
    std::vector<whisper_state*> all_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<whisper_state*> idle_;
    std::once_flag warmed_;
};

/// The state pool for a context and size, shared like the context.
std::shared_ptr<StatePool> shared_pool(const std::string& model_path, const whisper_context_params& cparams,
                                       const std::shared_ptr<whisper_context>& ctx, std::size_t size) {
    static SharedCache<StatePool> pools;
    const std::string key = std::filesystem::weakly_canonical(model_path).string() +
                            (cparams.use_gpu ? "|gpu" + std::to_string(cparams.gpu_device) : std::string("|cpu")) +
                            "|" + std::to_string(size);
    return pools.get(key, [&] {
        log::info("asr: ", size, " whisper state(s) shared by the sessions");
        return std::make_shared<StatePool>(ctx, size);
    });
}

/// `states`: auto = each engine its own state (one per session), else how many the engines of
/// one model and device share, at most `sessions` (the sessions the process may run at once).
std::size_t pooled_states(const Params& params) {
    const std::string states = params.str("states", "auto");
    if (states == "auto") return 0;
    const std::int64_t n = params.integer("states", 0);
    if (n < 1) throw ConfigError("asr: states must be auto or at least 1");
    const std::int64_t sessions = std::max<std::int64_t>(1, params.integer("sessions", n));
    return static_cast<std::size_t>(std::min(n, sessions));
}

class WhisperEngine final : public IAsrEngine {
public:
    WhisperEngine(const std::string& model_path, const Params& params)
        : threads_(static_cast<int>(params.integer("threads", 4))),
          beam_(static_cast<int>(params.integer("beam", 1))) {
        const std::string ctx = params.str("audio_ctx", "auto");
        if (ctx != "auto") {
            audio_ctx_ = static_cast<int>(params.integer("audio_ctx", 0));
            if (audio_ctx_ < 0 || audio_ctx_ > kFullAudioCtx) {
                throw ConfigError("asr: audio_ctx must be auto or 0.." + std::to_string(kFullAudioCtx));
            }
        }
        if (LanguagePrior::enabled(params)) prior_.emplace(LanguagePrior::from(params));
        whisper_log_set(forward_whisper_log, nullptr);
        whisper_context_params cparams = whisper_context_default_params();
        // A GPU backend is used only when whisper.cpp was built with one (EE_WHISPER_CUDA,
        // Metal, ...); `device: cpu` keeps a GPU build on the CPU.
        const std::string device = params.str("device", "auto");
        cparams.use_gpu = params.flag("gpu", device != "cpu");
        cparams.gpu_device = static_cast<int>(params.integer("gpu_id", 0));
        const std::size_t pooled = pooled_states(params);
        ctx_ = shared_context(model_path, cparams);
        if (pooled > 0) {
            pool_ = shared_pool(model_path, cparams, ctx_, pooled);
        } else {
            state_ = whisper_init_state(ctx_.get());
            if (state_ == nullptr) throw ConfigError("cannot allocate a whisper state for '" + model_path + "'");
        }
        if (cparams.use_gpu) {
            if (const char* gpu = ggml_gpu_name()) {
                log::info("asr: whisper.cpp on ", gpu);
            } else if (device == "cuda") {
                log::warn("asr: whisper.cpp was built without a GPU backend (EE_WHISPER_CUDA); using the CPU");
            }
        }
        if (params.flag("warmup", true)) {
            // One throwaway decode at load: the first utterance should not pay for first-touch
            // allocations and thread start-up.
            const std::vector<float> silence(WHISPER_SAMPLE_RATE, 0.0f);
            AsrRequest warm;
            warm.audio = silence;
            warm.final = true;
            warm.language = "en";
            warm.utterance_start_s = -1.0;
            if (pool_) {
                pool_->warm_once([&](whisper_state* state) { (void)transcribe_with(state, warm); });
            } else {
                (void)transcribe(warm);
            }
        }
    }
    ~WhisperEngine() override {
        if (state_ != nullptr) whisper_free_state(state_);
    }
    WhisperEngine(const WhisperEngine&) = delete;
    WhisperEngine& operator=(const WhisperEngine&) = delete;

    AsrResult transcribe(const AsrRequest& r) override {
        if (!pool_) return transcribe_with(state_, r);
        double waited_ms = 0.0;
        const StatePool::Lease lease = pool_->acquire(waited_ms);
        if (waited_ms >= 1.0) {
            log::debug("asr: waited ", std::lround(waited_ms), " ms for a whisper state (", r.final ? "final" : "partial",
                       ")");
        }
        return transcribe_with(lease.get(), r);
    }

private:
    AsrResult transcribe_with(whisper_state* state, const AsrRequest& r) {
        if (r.sample_rate != WHISPER_SAMPLE_RATE) throw std::runtime_error("whisper.cpp needs 16 kHz audio");
        whisper_full_params wp =
            whisper_full_default_params(beam_ > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
        if (beam_ > 1) wp.beam_search.beam_size = beam_;
        wp.n_threads = threads_;
        wp.print_progress = false;
        wp.print_realtime = false;
        wp.print_special = false;
        wp.print_timestamps = false;
        wp.no_context = true;       // each call re-decodes the whole utterance
        wp.single_segment = false;
        wp.token_timestamps = true;  // word-level timestamps for emphasis alignment (3.1)
        wp.suppress_blank = true;
        wp.suppress_nst = true;  // no "[MUSIC]" / "(laughs)" annotations in the transcript
        // A partial cut mid-word often decodes with low confidence, and temperature fallback would
        // then re-decode it up to five times while the endpoint waits. Only finals get fallback.
        if (!r.final) wp.temperature_inc = 0.0f;
        wp.audio_ctx = audio_ctx_ < 0 ? auto_audio_ctx(r.audio.size()) : audio_ctx_;

        // Automatic language ID costs a second encoder pass, so it runs on the first decode of an
        // utterance only; the partials and the final that follow reuse the detected language.
        const bool detect = r.language.empty() || r.language == "auto";
        if (r.utterance_start_s != utterance_start_s_) {
            utterance_start_s_ = r.utterance_start_s;
            utterance_language_.clear();
        }
        AsrResult out;
        if (!detect) {
            language_ = r.language;
        } else if (!utterance_language_.empty()) {
            language_ = utterance_language_;
        } else if (prior_ && !r.audio.empty()) {
            // Detected here, not inside whisper_full, which keeps only the winner: the prior needs
            // its probability. The cost is the same encoder pass whisper_full spends on it.
            std::tie(out.detected_language, out.detected_p) = detect_language(state, r.audio);
            language_ = prior_->choose(out.detected_language, out.detected_p, !r.tentative);
        } else {
            language_ = "auto";
        }
        wp.language = language_.c_str();  // "auto" = whisper_full's own language ID
        wp.detect_language = false;       // true would detect and stop without transcribing

        whisper_context* ctx = ctx_.get();
        if (whisper_full_with_state(ctx, state, wp, r.audio.data(), static_cast<int>(r.audio.size())) != 0) {
            throw std::runtime_error("whisper_full failed");
        }
        const int lang = whisper_full_lang_id_from_state(state);
        out.language = lang >= 0 ? whisper_lang_str(lang) : language_;
        // A tentative decode's language, detected from a fragment, must not stick to the
        // utterance if the decode is dropped (speech resumed after a pause).
        if (detect && !r.tentative) utterance_language_ = out.language;
        const whisper_token eot = whisper_token_eot(ctx);
        for (int s = 0; s < whisper_full_n_segments_from_state(state); ++s) {
            for (int t = 0; t < whisper_full_n_tokens_from_state(state, s); ++t) {
                const whisper_token_data d = whisper_full_get_token_data_from_state(state, s, t);
                if (d.id >= eot) continue;  // timestamps, language and control tokens
                const std::string piece = whisper_full_get_token_text_from_state(ctx, state, s, t);
                if (piece.empty()) continue;
                const float t0 = static_cast<float>(d.t0) * 0.01f;  // centiseconds
                const float t1 = static_cast<float>(d.t1) * 0.01f;
                if (piece.front() == ' ' || out.words.empty()) {
                    out.words.push_back({piece.substr(piece.front() == ' ' ? 1 : 0), t0, t1, d.p});
                } else {
                    Word& w = out.words.back();
                    w.text += piece;
                    w.t1 = std::max(w.t1, t1);
                    w.probability = std::min(w.probability, d.p);
                }
            }
        }
        // Byte-level tokens: a decode can end or turn mid-character (babble made whisper
        // hallucinate CJK that way). Half characters are dropped, not passed downstream.
        for (Word& w : out.words) w.text = valid_utf8(w.text);
        std::erase_if(out.words, [](const Word& w) { return w.text.empty(); });
        return out;
    }

    /// The most probable language of `audio`, and its probability.
    std::pair<std::string, float> detect_language(whisper_state* state, std::span<const float> audio) {
        whisper_context* ctx = ctx_.get();
        if (whisper_pcm_to_mel_with_state(ctx, state, audio.data(), static_cast<int>(audio.size()), threads_) != 0) {
            throw std::runtime_error("whisper: mel spectrogram failed");
        }
        std::vector<float> probs(static_cast<std::size_t>(whisper_lang_max_id() + 1), 0.0f);
        const int id = whisper_lang_auto_detect_with_state(ctx, state, 0, threads_, probs.data());
        if (id < 0) throw std::runtime_error("whisper: language detection failed");
        return {whisper_lang_str(id), probs[static_cast<std::size_t>(id)]};
    }

    std::shared_ptr<whisper_context> ctx_;  ///< shared weights
    whisper_state* state_ = nullptr;        ///< this engine's decoder (states: auto)
    std::shared_ptr<StatePool> pool_;       ///< states shared with other engines (states: N)
    int threads_;
    int beam_;
    int audio_ctx_ = -1;  ///< -1 = auto
    std::string language_;
    double utterance_start_s_ = -1.0;
    std::string utterance_language_;     ///< language detected for the current utterance
    std::optional<LanguagePrior> prior_;  ///< the session's language (language_prior: off = none)
};

}  // namespace

std::unique_ptr<IAsrEngine> make_whisper_engine(const std::string& model_path, const Params& params) {
    return std::make_unique<WhisperEngine>(model_path, params);
}

bool whisper_runs_on_gpu(const Params& params) {
    return params.flag("gpu", params.str("device", "auto") != "cpu") && ggml_gpu_name() != nullptr;
}

}  // namespace ee
