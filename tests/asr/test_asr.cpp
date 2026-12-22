#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

#include "core/asr/asr_stage.hpp"
#include "core/asr/language_prior.hpp"
#include "core/asr/local_agreement.hpp"
#include "core/asr/scripted_engine.hpp"
#include "core/audio/wav.hpp"
#include "support/signals.hpp"
#include "support/test_context.hpp"

namespace ee {
namespace {

std::vector<Word> words(std::initializer_list<const char*> texts) {
    std::vector<Word> out;
    float t = 0.0f;
    for (const char* text : texts) {
        out.push_back({text, t, t + 0.2f, 1.0f});
        t += 0.25f;
    }
    return out;
}

std::vector<std::string> texts(const std::vector<Word>& ws) {
    std::vector<std::string> out;
    for (const Word& w : ws) out.push_back(w.text);
    return out;
}

// The session's language holds against unsure detections ("Kids!" heard as Japanese) and gives
// way to a sure one, which then becomes the session's.
TEST(LanguagePrior, KeepsTheSessionsLanguageUnlessSureOfAnother) {
    LanguagePrior prior("en", 0.7f);
    EXPECT_EQ(prior.choose("ja", 0.55f, true), "en");
    EXPECT_EQ(prior.choose("en", 0.30f, true), "en");
    EXPECT_EQ(prior.session(), "en");
    EXPECT_EQ(prior.choose("hi", 0.93f, false), "hi");  // a tentative decode: transcribed in it,
    EXPECT_EQ(prior.session(), "en");                    // but the session does not move
    EXPECT_EQ(prior.choose("hi", 0.93f, true), "hi");
    EXPECT_EQ(prior.session(), "hi");
    EXPECT_EQ(prior.choose("ur", 0.50f, true), "hi");  // and now holds against unsure detections
    EXPECT_EQ(prior.choose("en", 0.60f, true), "hi");
}

TEST(LanguagePrior, StartsWithoutALanguageAndTakesTheFirstSureOne) {
    LanguagePrior prior("", 0.8f);
    EXPECT_EQ(prior.choose("de", 0.40f, true), "de");  // nothing to keep: whisper's choice
    EXPECT_EQ(prior.session(), "");
    EXPECT_EQ(prior.choose("en", 0.90f, true), "en");
    EXPECT_EQ(prior.session(), "en");
    EXPECT_EQ(prior.choose("de", 0.40f, true), "en");
}

TEST(LanguagePrior, Params) {
    Params p;
    EXPECT_TRUE(LanguagePrior::enabled(p));
    EXPECT_EQ(LanguagePrior::from(p).session(), "");  // auto: no start
    EXPECT_FLOAT_EQ(LanguagePrior::from(p).switch_p(), 0.7f);
    p.set("language_prior", "hi");
    p.set("language_switch_p", "0.9");
    const LanguagePrior hi = LanguagePrior::from(p);
    EXPECT_EQ(hi.session(), "hi");
    EXPECT_FLOAT_EQ(hi.switch_p(), 0.9f);
    p.set("language_prior", "off");
    EXPECT_FALSE(LanguagePrior::enabled(p));
    p.set("language_prior", "en");
    p.set("language_switch_p", "1.5");
    EXPECT_THROW((void)LanguagePrior::from(p), ConfigError);
}

TEST(LocalAgreement, CommitsWhatTwoConsecutiveHypothesesAgreeOn) {
    LocalAgreement la(2);
    EXPECT_EQ(la.update(words({"I", "can't"})), 0u);  // a single hypothesis is never trusted
    EXPECT_TRUE(la.committed().empty());
    EXPECT_EQ(la.update(words({"I", "can't", "believe"})), 2u);
    EXPECT_EQ(texts(la.committed()), (std::vector<std::string>{"I", "can't"}));
    EXPECT_EQ(texts(la.tentative()), (std::vector<std::string>{"believe"}));
    EXPECT_EQ(la.update(words({"I", "can't", "believe", "you"})), 1u);
    EXPECT_EQ(texts(la.current()), (std::vector<std::string>{"I", "can't", "believe", "you"}));
}

TEST(LocalAgreement, CommittedWordsSurviveRevisions) {
    LocalAgreement la(2);
    la.update(words({"I", "can't", "leave"}));
    la.update(words({"I", "can't", "believe"}));  // agree on "I can't" only
    EXPECT_EQ(texts(la.committed()), (std::vector<std::string>{"I", "can't"}));
    // The engine now revises an early word; the committed prefix stays and alignment falls back to time.
    la.update(words({"Hi", "can't", "believe", "you"}));
    EXPECT_EQ(texts(la.committed()).front(), "I");
    const auto final = la.finalize(words({"I", "can't", "believe", "you", "did", "this!"}));
    EXPECT_EQ(texts(final), (std::vector<std::string>{"I", "can't", "believe", "you", "did", "this!"}));
}

TEST(LocalAgreement, NormalizesCaseAndPunctuation) {
    EXPECT_EQ(LocalAgreement::normalize("This!"), "this");
    EXPECT_EQ(LocalAgreement::normalize("\"can't,\""), "can't");
    LocalAgreement la(2);
    la.update(words({"hello", "world"}));
    EXPECT_EQ(la.update(words({"Hello,", "World."})), 2u);
}

TEST(ScriptedAsrEngine, RevealsWordsAsTheAudioArrives) {
    auto engine = ScriptedAsrEngine::from_json(R"({"language": "en", "words": [
        {"w": "I", "t0": 1.00, "t1": 1.20}, {"w": "can't", "t0": 1.25, "t1": 1.60},
        {"w": "believe", "t0": 1.65, "t1": 2.10}, {"w": "later", "t0": 9.0, "t1": 9.4}]})");
    const std::vector<float> audio(static_cast<std::size_t>(16000 * 0.75), 0.0f);  // 0.9 .. 1.65 s
    AsrRequest req;
    req.audio = audio;
    req.utterance_start_s = 0.9;
    AsrResult partial = engine.transcribe(req);
    ASSERT_EQ(partial.words.size(), 2u);  // "believe" has not ended yet
    EXPECT_NEAR(partial.words[0].t0, 0.10f, 1e-5f);  // relative to the utterance start
    req.final = true;
    const std::vector<float> longer(static_cast<std::size_t>(16000 * 1.4), 0.0f);
    req.audio = longer;
    EXPECT_EQ(engine.transcribe(req).words.size(), 3u);
    EXPECT_EQ(engine.transcribe(req).language, "en");
    EXPECT_THROW((void)ScriptedAsrEngine::from_json(R"({"words": [{"t0": 1}]})"), ConfigError);
}

TEST(StreamingAsrStage, EmitsStablePartialsThenTheFinalTranscript) {
    const auto script_path = std::filesystem::temp_directory_path() / "ee_asr_script.json";
    std::vector<Word> spoken;
    const char* names[] = {"one", "two", "three", "four", "five", "six", "seven", "eight"};
    for (int i = 0; i < 8; ++i) spoken.push_back({names[i], 0.5f + 0.3f * static_cast<float>(i), 0.75f + 0.3f * static_cast<float>(i), 1.0f});
    std::ofstream(script_path) << make_asr_script(spoken, 0.0, "en");

    test::RecordingContext ctx;
    ctx.mutable_pipeline().sample_rate = 16000;
    ctx.mutable_params().set("engine", "scripted");
    ctx.mutable_params().set("script", script_path.string());
    ctx.telemetry().begin_utterance(1);
    StreamingAsrStage stage;
    stage.open(ctx);

    const auto audio = test::silence(3.0, 16000);  // content does not matter to the scripted engine
    for (std::size_t pos = 0; pos < audio.size(); pos += 512) {
        Frame f;
        f.reset(FrameKind::Audio);
        f.utterance = 1;
        f.stream_pos = static_cast<std::int64_t>(pos) + 4000;  // utterance starts at 0.25 s
        f.sample_rate = 16000;
        f.flags = pos == 0 ? frame_flags::kSpeechStart : 0u;
        f.audio.assign(audio.begin() + static_cast<std::ptrdiff_t>(pos),
                       audio.begin() + static_cast<std::ptrdiff_t>(std::min(audio.size(), pos + 512)));
        stage.process(f);
    }
    Frame endpoint;
    endpoint.reset(FrameKind::Audio);
    endpoint.utterance = 1;
    endpoint.flags = frame_flags::kEndpoint | frame_flags::kFinal;
    endpoint.src_start = 0.25;
    endpoint.src_end = 2.9;
    stage.process(endpoint);

    const auto transcripts = ctx.of(FrameKind::Transcript);
    ASSERT_GE(transcripts.size(), 3u);
    std::uint32_t last_stable = 0;
    for (std::size_t i = 0; i + 1 < transcripts.size(); ++i) {
        EXPECT_FALSE(transcripts[i].is_final());
        EXPECT_GE(transcripts[i].stable_words, last_stable);  // committed words only grow
        last_stable = transcripts[i].stable_words;
    }
    const Frame& final = transcripts.back();
    EXPECT_TRUE(final.is_final());
    EXPECT_EQ(final.text, "one two three four five six seven eight");
    EXPECT_NEAR(final.words[0].t0, 0.25f, 1e-4f);  // 0.5 s absolute, utterance starts at 0.25 s
    EXPECT_DOUBLE_EQ(final.src_end, 2.9);
    EXPECT_EQ(final.language, "en");
    EXPECT_GT(ctx.telemetry().rtf().count, 0u);
    EXPECT_GE(ctx.telemetry().milestone_us(1, telemetry::Milestone::AsrFinal), 0);
    std::filesystem::remove(script_path);
}

// speculate_ms: the final decode starts in the endpoint hangover. A quiet run that speech
// interrupts throws its early decode away; the one that reaches the endpoint is used as it is.
TEST(StreamingAsrStage, StartsTheFinalDecodeInTheHangover) {
    const auto script_path = std::filesystem::temp_directory_path() / "ee_asr_speculate.json";
    std::vector<Word> spoken;
    const char* names[] = {"one", "two", "three", "four", "five", "six", "seven", "eight"};
    for (int i = 0; i < 8; ++i) spoken.push_back({names[i], 0.5f + 0.3f * static_cast<float>(i), 0.75f + 0.3f * static_cast<float>(i), 1.0f});
    std::ofstream(script_path) << make_asr_script(spoken, 0.0, "en");

    test::RecordingContext ctx;
    ctx.mutable_pipeline().sample_rate = 16000;
    ctx.mutable_params().set("engine", "scripted");
    ctx.mutable_params().set("script", script_path.string());
    ctx.mutable_params().set("speculate_ms", "64");
    ctx.telemetry().begin_utterance(1);
    StreamingAsrStage stage;
    stage.open(ctx);

    // Absolute seconds: a 150 ms pause after "three", then speech to 2.85 s and the hangover.
    const auto quiet = [](double t) { return (t >= 1.40 && t < 1.55) || t >= 2.95; };
    const auto audio = test::silence(3.0, 16000);
    for (std::size_t pos = 0; pos < audio.size(); pos += 512) {
        Frame f;
        f.reset(FrameKind::Audio);
        f.utterance = 1;
        f.stream_pos = static_cast<std::int64_t>(pos) + 4000;  // utterance starts at 0.25 s
        f.sample_rate = 16000;
        f.flags = (pos == 0 ? frame_flags::kSpeechStart : 0u) |
                  (quiet(0.25 + static_cast<double>(pos) / 16000.0) ? frame_flags::kQuiet : 0u);
        f.audio.assign(audio.begin() + static_cast<std::ptrdiff_t>(pos),
                       audio.begin() + static_cast<std::ptrdiff_t>(std::min(audio.size(), pos + 512)));
        stage.process(f);
    }
    Frame endpoint;
    endpoint.reset(FrameKind::Audio);
    endpoint.utterance = 1;
    endpoint.flags = frame_flags::kEndpoint | frame_flags::kFinal;
    endpoint.src_start = 0.25;
    endpoint.src_end = 2.9;
    stage.process(endpoint);

    const auto transcripts = ctx.of(FrameKind::Transcript);
    ASSERT_FALSE(transcripts.empty());
    EXPECT_EQ(std::count_if(transcripts.begin(), transcripts.end(), [](const Frame& t) { return t.is_final(); }), 1);
    EXPECT_TRUE(transcripts.back().is_final());
    EXPECT_EQ(transcripts.back().text, "one two three four five six seven eight");
    auto& metrics = ctx.telemetry().metrics();
    EXPECT_EQ(metrics.counter("ee_speculative_finals_kept_total", "", {{"stage", "asr"}}).value(), 1u);
    EXPECT_EQ(metrics.counter("ee_speculative_finals_wasted_total", "", {{"stage", "asr"}}).value(), 1u);
    EXPECT_GE(ctx.telemetry().milestone_us(1, telemetry::Milestone::AsrFinal), 0);
    std::filesystem::remove(script_path);
}

TEST(PartialPacer, SpacesPartialsByTheirDecodeTime) {
    const TimePoint t = Clock::now();
    PartialPacer pacer(0.2);  // partials at most 20% of the time: rest 4x each decode
    EXPECT_TRUE(pacer.enabled());
    EXPECT_TRUE(pacer.ready(t));
    pacer.decoded(t, add_seconds(t, 0.1));
    EXPECT_FALSE(pacer.ready(add_seconds(t, 0.45)));
    EXPECT_TRUE(pacer.ready(add_seconds(t, 0.51)));
    pacer.decoded(add_seconds(t, 0.51), add_seconds(t, 0.53));  // a fast decode: ready again soon
    EXPECT_FALSE(pacer.ready(add_seconds(t, 0.6)));
    EXPECT_TRUE(pacer.ready(add_seconds(t, 0.62)));
    for (const double off : {0.0, 1.0, -0.5}) {
        PartialPacer none(off);
        EXPECT_FALSE(none.enabled());
        none.decoded(t, add_seconds(t, 5.0));
        EXPECT_TRUE(none.ready(add_seconds(t, 5.0)));
    }
}

// partial_max_busy: a live session skips a partial that comes due before the pacer allows. The
// final still comes, and offline runs decode every partial.
TEST(StreamingAsrStage, PacesLivePartialsByTheirDecodeTime) {
    const auto script_path = std::filesystem::temp_directory_path() / "ee_asr_paced.json";
    std::vector<Word> spoken;
    const char* names[] = {"one", "two", "three", "four", "five", "six", "seven", "eight"};
    for (int i = 0; i < 8; ++i) spoken.push_back({names[i], 0.5f + 0.3f * static_cast<float>(i), 0.75f + 0.3f * static_cast<float>(i), 1.0f});
    std::ofstream(script_path) << make_asr_script(spoken, 0.0, "en");

    struct Outcome {
        long partials = 0;
        std::string final_text;
        std::uint64_t skipped = 0;
    };
    // Streams 3 s, each frame processed as its audio ends; every decode takes `decode_s`.
    const auto run = [&](bool live, const char* max_busy, double decode_s) {
        test::RecordingContext ctx;
        ctx.mutable_pipeline().sample_rate = 16000;
        ctx.mutable_params().set("engine", "scripted");
        ctx.mutable_params().set("script", script_path.string());
        ctx.mutable_params().set("partial_max_busy", max_busy);
        if (live) ctx.set_live();
        ctx.telemetry().begin_utterance(1);
        StreamingAsrStage stage;
        stage.open(ctx);
        const TimePoint start = Clock::now();
        const auto audio = test::silence(3.0, 16000);
        for (std::size_t pos = 0; pos < audio.size(); pos += 512) {
            Frame f;
            f.reset(FrameKind::Audio);
            f.utterance = 1;
            f.stream_pos = static_cast<std::int64_t>(pos) + 4000;
            f.sample_rate = 16000;
            f.t_origin = add_seconds(start, static_cast<double>(pos) / 16000.0);
            f.flags = pos == 0 ? frame_flags::kSpeechStart : 0u;
            f.audio.assign(audio.begin() + static_cast<std::ptrdiff_t>(pos),
                           audio.begin() + static_cast<std::ptrdiff_t>(std::min(audio.size(), pos + 512)));
            ctx.set_now(add_seconds(f.t_origin, static_cast<double>(f.audio.size()) / 16000.0), decode_s);
            stage.process(f);
        }
        Frame endpoint;
        endpoint.reset(FrameKind::Audio);
        endpoint.utterance = 1;
        endpoint.flags = frame_flags::kEndpoint | frame_flags::kFinal;
        endpoint.t_origin = add_seconds(start, 2.9);
        stage.process(endpoint);

        Outcome out;
        for (const Frame& t : ctx.of(FrameKind::Transcript)) {
            if (t.is_final()) out.final_text = t.text;
            else ++out.partials;
        }
        out.skipped = ctx.telemetry().metrics().counter("ee_asr_partials_skipped_total", "").value();
        return out;
    };
    const std::string all = "one two three four five six seven eight";
    const Outcome unpaced = run(true, "0", 0.2);
    EXPECT_GE(unpaced.partials, 3);  // due every 0.5 s from 1 s
    EXPECT_EQ(unpaced.skipped, 0u);
    EXPECT_EQ(unpaced.final_text, all);

    // 200 ms decodes, at most 20% busy: each partial rests 0.8 s, so the next one due is skipped.
    const Outcome slow = run(true, "0.2", 0.2);
    EXPECT_GT(slow.partials, 0);
    EXPECT_LT(slow.partials, unpaced.partials);
    EXPECT_GT(slow.skipped, 0u);
    EXPECT_EQ(slow.final_text, all);

    // 10 ms decodes rest 40 ms, well inside the 500 ms interval: nothing changes.
    const Outcome fast = run(true, "0.2", 0.01);
    EXPECT_EQ(fast.partials, unpaced.partials);
    EXPECT_EQ(fast.skipped, 0u);

    const Outcome offline = run(false, "0.2", 0.2);
    EXPECT_EQ(offline.partials, unpaced.partials);
    EXPECT_EQ(offline.skipped, 0u);
    EXPECT_EQ(offline.final_text, all);

    for (const char* bad_value : {"-0.1", "1.5"}) {
        test::RecordingContext bad;
        bad.mutable_params().set("engine", "scripted");
        bad.mutable_params().set("script", script_path.string());
        bad.mutable_params().set("partial_max_busy", bad_value);
        StreamingAsrStage stage;
        EXPECT_THROW(stage.open(bad), ConfigError);
    }
    std::filesystem::remove(script_path);
}

TEST(StreamingAsrStage, ReportsMissingEnginesClearly) {
    test::RecordingContext ctx;
    ctx.mutable_params().set("engine", "scripted");  // no script
    StreamingAsrStage stage;
    EXPECT_THROW(stage.open(ctx), ConfigError);
#if !defined(EE_HAVE_WHISPER)
    ctx.mutable_params().set("engine", "whisper");
    EXPECT_THROW(stage.open(ctx), ConfigError);
#endif
}

TEST(WhisperModel, TheCpuModelIsLoadedOnlyOffTheGpu) {
    Params p;
    p.set("model_id", "asr.whisper.small.q5_1");
    EXPECT_EQ(whisper_model_key(p, true), "model");
    EXPECT_EQ(whisper_model_key(p, false), "model");  // no CPU model: the one model everywhere
    p.set("cpu_model_id", "asr.whisper.base.q5_1");
    EXPECT_EQ(whisper_model_key(p, true), "model");
    EXPECT_EQ(whisper_model_key(p, false), "cpu_model");
    Params paths;
    paths.set("model", "small.bin");
    paths.set("cpu_model", "base.bin");
    EXPECT_EQ(whisper_model_key(paths, false), "cpu_model");
}

TEST(WhisperModel, TheCpuModelHasItsOwnLanguageThreshold) {
    Params p;
    p.set("language_switch_p", "0.8");
    p.set("cpu_language_switch_p", "0.7");
    EXPECT_FLOAT_EQ(whisper_params(p, "model").real("language_switch_p", 0.0f), 0.8f);
    EXPECT_FLOAT_EQ(whisper_params(p, "cpu_model").real("language_switch_p", 0.0f), 0.7f);
    Params one;  // no CPU threshold: the one threshold for both models
    one.set("language_switch_p", "0.8");
    EXPECT_FLOAT_EQ(whisper_params(one, "cpu_model").real("language_switch_p", 0.0f), 0.8f);
    EXPECT_FALSE(whisper_params(one, "cpu_model").has("cpu_language_switch_p"));
}

TEST(WhisperModel, TheCpuModelHasItsOwnPartialPacing) {
    Params p;
    p.set("partial_max_busy", "0.2");
    p.set("cpu_partial_max_busy", "0");
    EXPECT_DOUBLE_EQ(whisper_params(p, "model").number("partial_max_busy", -1.0), 0.2);
    EXPECT_DOUBLE_EQ(whisper_params(p, "cpu_model").number("partial_max_busy", -1.0), 0.0);
    p.set("engine", "scripted");  // not whisper: the stage's own params
    EXPECT_DOUBLE_EQ(asr_stage_params(p).number("partial_max_busy", -1.0), 0.2);
#if defined(EE_HAVE_WHISPER)
    p.set("engine", "whisper");
    p.set("device", "cpu");
    p.set("cpu_model_id", "asr.whisper.base.q5_1");
    EXPECT_DOUBLE_EQ(asr_stage_params(p).number("partial_max_busy", -1.0), 0.0);
#endif
}

#if defined(EE_HAVE_WHISPER)
TEST(WhisperModel, DeviceCpuNeverCountsAsTheGpu) {
    Params p;
    p.set("device", "cpu");
    EXPECT_FALSE(whisper_runs_on_gpu(p));
    Params off;
    off.set("gpu", "false");
    EXPECT_FALSE(whisper_runs_on_gpu(off));
}

// Engines sharing decoder states (`states: N`), on the real model: EE_WHISPER_MODEL=<ggml-*.bin>
// and EE_WHISPER_WAV=<16 kHz speech, e.g. whisper.cpp's samples/jfk.wav>. A decode borrows a
// state for its call only, so engines that share one decode as they would with their own.
TEST(WhisperModel, EnginesSharingStatesDecodeAsWithTheirOwn) {
    const char* model = std::getenv("EE_WHISPER_MODEL");
    const char* wav = std::getenv("EE_WHISPER_WAV");
    if (model == nullptr || wav == nullptr) GTEST_SKIP() << "set EE_WHISPER_MODEL and EE_WHISPER_WAV to run";
    const WavData speech = read_wav(wav);
    ASSERT_EQ(speech.sample_rate, 16000);
    Params own;
    own.set("threads", "2");
    own.set("language", "en");
    own.set("language_prior", "off");
    Params shared = own;
    shared.set("states", "1");
    shared.set("sessions", "4");
    AsrRequest request;
    request.audio = speech.samples;
    request.final = true;
    request.language = "en";

    const auto alone = make_whisper_engine(model, own);
    const std::vector<std::string> expected = texts(alone->transcribe(request).words);
    ASSERT_FALSE(expected.empty());
    const auto a = make_whisper_engine(model, shared);
    const auto b = make_whisper_engine(model, shared);  // the same single state
    AsrResult from_a;
    std::thread other([&] { from_a = a->transcribe(request); });
    const AsrResult from_b = b->transcribe(request);  // one of the two waits for the other
    other.join();
    EXPECT_EQ(texts(from_a.words), expected);
    EXPECT_EQ(texts(from_b.words), expected);
    EXPECT_EQ(texts(a->transcribe(request).words), expected);  // and again, on the state b used

    Params none = own;
    none.set("states", "0");
    EXPECT_THROW((void)make_whisper_engine(model, none), ConfigError);
}
#endif

}  // namespace
}  // namespace ee
