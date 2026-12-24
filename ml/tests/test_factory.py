"""Tests for the dependency-free parts of the ML factory: python -m unittest discover ml/tests"""
from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))
sys.path.insert(0, str(ML / "eval"))
sys.path.insert(0, str(ML / "export"))
sys.path.insert(0, str(ML / "train"))

from emotionedge_ml import emotion_space as es  # noqa: E402
from emotionedge_ml import metrics  # noqa: E402
import quality_gate  # noqa: E402
import write_manifest  # noqa: E402


class EmotionSpaceTest(unittest.TestCase):
    def test_ecs_matches_the_blueprint_formula(self):
        src = (-0.62, 0.78, 0.55)
        self.assertAlmostEqual(es.emotion_consistency(src, src), 1.0)
        self.assertAlmostEqual(es.emotion_consistency((-1, -1, -1), (1, 1, 1)), 0.0)
        out = (-0.53, 0.68, 0.55)
        expected = 1 - math.hypot(0.09, 0.10) / (2 * math.sqrt(3))
        self.assertAlmostEqual(es.emotion_consistency(src, out), expected, places=6)

    def test_prototypes_match_the_cpp_core(self):
        # core/emotion/emotion_types.hpp prototype(): the C++ test checks the same file.
        self.assertEqual(es.PROTOTYPES["anger"], (-0.62, 0.78, 0.55))
        self.assertEqual(es.PROTOTYPES["fear"], (-0.45, 0.50, -0.55))
        self.assertEqual(len(es.PROTOTYPES), 7)
        self.assertEqual(es.ECS_TARGET, 0.75)

    def test_dataset_labels_map_onto_the_blueprint_space(self):
        self.assertEqual(es.nearest_label(es.label_to_vad("ANG")), "anger")
        self.assertEqual(es.nearest_label(es.label_to_vad("happy")), "joy")
        self.assertEqual(es.nearest_label((0.05, -0.02, 0.0)), "neutral")
        with self.assertRaises(KeyError):
            es.label_to_vad("bored")

    def test_classifier_label_map(self):
        # emotion2vec+ class names: aliases, disgust's own position, and abstaining classes.
        labels = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "<unk>"]
        m = es.label_map(labels, reliability=(0.6, 0.9, 0.6), languages=["*"])
        self.assertEqual(m["abstain"], ["other", "<unk>"])
        self.assertEqual(m["neutral"], "neutral")
        self.assertEqual(tuple(m["vad"]["angry"]), es.PROTOTYPES["anger"])
        self.assertEqual(tuple(m["vad"]["disgusted"]), es.EXTRA_POSITIONS["disgust"])
        self.assertEqual(m["languages"], ["*"])
        self.assertNotIn("other", m["vad"])
        with self.assertRaises(KeyError):
            es.label_map(["bored"])


class MetricsTest(unittest.TestCase):
    def test_wer_ignores_case_and_punctuation(self):
        self.assertAlmostEqual(metrics.wer(["I can't believe you did this!"], ["i cant believe you did it"]), 2 / 6)
        self.assertEqual(metrics.wer(["same words"], ["Same, words."]), 0.0)

    def test_ccc(self):
        self.assertAlmostEqual(metrics.ccc([0.1, 0.5, 0.9], [0.1, 0.5, 0.9]), 1.0)
        self.assertLess(metrics.ccc([0.1, 0.5, 0.9], [0.9, 0.5, 0.1]), 0.0)
        shifted = metrics.ccc([0.1, 0.5, 0.9], [0.4, 0.8, 1.2])  # correlated but biased
        self.assertLess(shifted, 0.9)

    def test_macro_f1(self):
        self.assertAlmostEqual(metrics.macro_f1(["anger", "joy"], ["anger", "joy"]), 1.0)
        self.assertAlmostEqual(metrics.macro_f1(["anger", "joy"], ["anger", "anger"]), (2 / 3 + 0) / 2)

    def test_bleu_fallback_is_bounded(self):
        score = metrics.bleu(["the cat sat on the mat"], ["the cat sat on the mat"])
        self.assertGreater(score, 99.0)
        self.assertEqual(metrics.bleu(["a b c d"], ["x y z w"]), 0.0)


class QualityGateTest(unittest.TestCase):
    def status(self, rows, name):
        return next(r for r in rows if r["metric"] == name)["status"]

    def test_detects_regressions_and_target_misses(self):
        baseline = {"ecs": 0.81, "end_to_end_p95_ms": 200.0, "wer": 0.10}
        ok = quality_gate.evaluate({"ecs": 0.805, "end_to_end_p95_ms": 215.0, "wer": 0.102}, baseline)
        self.assertEqual({self.status(ok, m) for m in ("ecs", "end_to_end_p95_ms", "wer")}, {"ok"})
        bad = quality_gate.evaluate({"ecs": 0.78, "end_to_end_p95_ms": 240.0, "wer": 0.2}, baseline)
        self.assertEqual({self.status(bad, m) for m in ("ecs", "end_to_end_p95_ms", "wer")}, {"FAIL"})
        target = quality_gate.evaluate({"ecs": 0.70, "end_to_end_p95_ms": 850.0}, {})
        self.assertEqual(self.status(target, "ecs"), "FAIL")
        self.assertEqual(self.status(target, "end_to_end_p95_ms"), "FAIL")
        self.assertEqual(self.status(target, "comet"), "skipped")

    def test_reads_the_cpp_bench_report(self):
        bench = {"end_to_end_ms": {"p95": 186.4, "count": 9}, "asr_rtf": {"p95": 0.12},
                 "ecs": {"mean": 0.81, "count": 14}, "peak_rss_mb": 53.0, "dropout_samples": 0}
        m = quality_gate.from_bench(bench)
        self.assertEqual(m["end_to_end_p95_ms"], 186.4)
        self.assertEqual(m["ecs"], 0.81)
        self.assertEqual(m["dropout_samples"], 0.0)

    def benchmark(self, rtf=0.07, gpu="GPU A", asr="asr.whisper.base.q5_1", dropped=0.0):
        def run(e2e_p95, rss, drops=0.0):
            return {"end_to_end_p95_ms": e2e_p95, "asr_rtf_p95": rtf, "peak_rss_mb": rss, "dropout_samples": drops}

        return {"environment": {"commit": "abc", "date": "2026-12-18 07:03 UTC", "config": "config/pipeline.engines.yaml",
                                "cpu": "CPU", "gpu": gpu, "models": [{"id": asr}, {"id": "mt.nllb"}]},
                "measured": {"mt": {"commit": "old", "date": "2026-10-30 19:16 UTC"}},
                "latency": {"auto": {"jfk": [run(350, 1980), run(390, 2020), run(348, 1975)],
                                     "sentences": [run(630, 2000), run(642, 2060, drops=dropped), run(628, 1990)]},
                            "cpu": {"jfk": [run(1100, 2200)]}},
                "transfer": {"device": "auto", "runs": [{"wer": 0.04, "ecs_mean": 0.83}, {"wer": 0.05, "ecs_mean": 0.82},
                                                        {"wer": 0.04, "ecs_mean": 0.84}]},
                "emotion": {"device": "auto", "ravdess": {"emotion_uar": 0.80, "emotion_f1": 0.73, "ccc_valence": 0.86,
                                                          "ccc_arousal": 0.84, "ccc_dominance": 0.83},
                            "meld": {"emotion_uar": 0.43, "emotion_f1": 0.41}},
                "mt": {"model": "mt.nllb", "auto": {"chrf": 56.7, "bleu": 31.4}, "cpu": {"chrf": 56.72, "bleu": 31.5}}}

    def test_reads_the_benchmark_results(self):
        m = quality_gate.from_benchmark(self.benchmark(dropped=12.0))
        self.assertEqual(m["end_to_end_p95_ms"], 630)      # each input's median over runs, then the worst input
        self.assertEqual(m["peak_rss_mb"], 2000)
        self.assertEqual(m["dropout_samples"], 12.0)       # the worst run
        self.assertEqual((m["wer"], m["ecs"]), (0.04, 0.83))
        self.assertEqual((m["emotion_uar_acoustic"], m["emotion_f1"], m["emotion_uar_lexical"]), (0.80, 0.73, 0.43))
        self.assertEqual((m["chrf"], m["bleu"]), (56.7, 31.4))
        self.assertNotIn("comet", m)
        cpu = quality_gate.from_benchmark(self.benchmark(), "cpu")  # transfer and emotion ran on auto only
        self.assertEqual((cpu["end_to_end_p95_ms"], cpu["chrf"]), (1100, 56.72))
        self.assertFalse({"wer", "ecs", "emotion_uar_acoustic"} & set(cpu))

    def test_benchmark_baseline_records_its_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old.json", Path(tmp) / "new.json"
            old.write_text(json.dumps(self.benchmark()))
            new.write_text(json.dumps(self.benchmark(rtf=0.2, gpu="GPU B", asr="asr.whisper.small.q5_1")))
            baseline = Path(tmp) / "baseline.json"
            baseline.write_text(json.dumps({"description": "kept", "metrics": {}}))
            self.assertEqual(quality_gate.main(["--benchmark", str(old), "--baseline", str(baseline), "--update-baseline"]), 0)
            doc = json.loads(baseline.read_text())
            self.assertEqual(doc["description"], "kept")
            self.assertEqual(doc["source"]["suites"]["mt"], {"commit": "old", "date": "2026-10-30 19:16 UTC"})
            self.assertEqual(doc["source"]["suites"]["latency"]["commit"], "abc")
            self.assertEqual(quality_gate.not_comparable(doc["source"], doc["source"]), [])
            source = quality_gate.benchmark_source(json.loads(new.read_text()), "auto")
            self.assertEqual(quality_gate.not_comparable(source, doc["source"]), ["gpu 'GPU B', baseline 'GPU A'"])
            self.assertEqual(quality_gate.model_changes(source, doc["source"]),
                             "+asr.whisper.small.q5_1, -asr.whisper.base.q5_1")
            # The ASR real-time factor nearly tripled: within its target, but a regression.
            self.assertEqual(quality_gate.main(["--benchmark", str(new), "--baseline", str(baseline)]), 1)

    def test_cli_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.json"
            baseline.write_text(json.dumps({"metrics": {"ecs": 0.81}}))
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps({"ecs": 0.82}))
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"ecs": 0.60}))
            self.assertEqual(quality_gate.main(["--candidate", str(good), "--baseline", str(baseline)]), 0)
            self.assertEqual(quality_gate.main(["--candidate", str(bad), "--baseline", str(baseline)]), 1)


class ManifestTest(unittest.TestCase):
    def test_add_and_rehash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "asr").mkdir()
            (root / "asr" / "model.bin").write_bytes(b"abc")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"schema": 1, "models": []}))
            write_manifest.main(["--manifest", str(manifest), "add", "--id", "asr.test", "--task", "asr",
                                 "--format", "ggml", "--path", "asr/model.bin"])
            entry = json.loads(manifest.read_text())["models"][0]
            self.assertEqual(entry["sha256"], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            self.assertEqual(entry["bytes"], 3)
            (root / "asr" / "model.bin").write_bytes(b"abcd")
            write_manifest.main(["--manifest", str(manifest), "rehash"])
            self.assertEqual(json.loads(manifest.read_text())["models"][0]["bytes"], 4)

    def test_repository_manifest_is_consistent(self):
        manifest = json.loads((ML.parent / "models" / "manifest.json").read_text(encoding="utf-8"))
        ids = {m["id"] for m in manifest["models"]}
        for pack in manifest["language_packs"].values():
            self.assertTrue(set(pack.values()) <= ids)
        for m in manifest["models"]:
            self.assertIn(m["task"], {"vad", "asr", "emotion.acoustic", "emotion.lexical", "speaker", "mt", "tts"})
            if m.get("sha256"):
                self.assertRegex(m["sha256"], r"^[0-9a-f]{64}$")

    def test_every_model_states_its_license_and_is_documented(self):
        # docs/licenses.md and models/README.md list every model, so a new one can't ship unlisted.
        repo = ML.parent
        manifest = json.loads((repo / "models" / "manifest.json").read_text(encoding="utf-8"))
        docs = {name: (repo / name).read_text(encoding="utf-8") for name in ("docs/licenses.md", "models/README.md")}
        for m in manifest["models"]:
            license = m.get("license", "")
            self.assertTrue(license and not license.lower().startswith(("see ", "unknown")), m["id"])
            for name, text in docs.items():
                self.assertIn(f"`{m['id']}`", text, f"{m['id']} is missing from {name}")


class ControlPrefixTest(unittest.TestCase):
    def test_training_prefix_matches_the_runtime_format(self):
        sys.modules.setdefault("torch", None)  # the module imports torch lazily; the helper does not need it
        import finetune_nllb_lora

        self.assertEqual(finetune_nllb_lora.control_prefix("anger", 0.78, "casual"), "<emo=anger a=0.8 reg=casual>")
        self.assertEqual(finetune_nllb_lora.control_prefix("neutral", -0.04, "formal"), "<emo=neutral a=0.0 reg=formal>")


class ControllerSearchTest(unittest.TestCase):
    def test_rules_and_strengths_match_the_cpp_controller(self):
        import learn_controller as lc

        # tests/prosody/test_controller.cpp: the blueprint walkthrough plan for anger in Hindi,
        # "pitch +15%  range +30%  rate +10%", and a falling end for its dominance.
        r = lc.rules(es.PROTOTYPES["anger"])
        self.assertAlmostEqual((r["speed"] - 1) * 100, 10.0, delta=0.5)
        self.assertAlmostEqual((2 ** (r["pitch_st"] / 12) - 1) * 100, 15.0, delta=1.0)
        self.assertAlmostEqual((r["range"] - 1) * 100, 30.0, delta=1.0)
        self.assertAlmostEqual(r["fall"], 0.55)
        # A learned plan at 60% strength: 60% of each change (the C++ test's sadness case).
        part = lc.scaled({"speed": 0.8, "pitch_st": 1.5, "range": 0.9, "fall": 0.4}, 0.6)
        self.assertAlmostEqual((part["speed"] - 1) * 100, -12.0)
        self.assertAlmostEqual(part["fall"], 0.24)
        self.assertEqual(lc.rules_at("sadness", 1.0), lc.clamp(lc.rules(es.PROTOTYPES["sadness"])))
        self.assertEqual(lc.scaled(r, 0.0), lc.NEUTRAL)

    def test_clauses_match_the_cpp_chunker(self):
        import learn_controller as lc

        # tests/tts/test_tts.cpp: what the TTS stage renders one clause at a time.
        self.assertEqual(lc.runtime_clauses("I really cannot believe you did this to me"),
                         ["I really cannot", "believe you did this to me"])
        self.assertEqual(lc.runtime_clauses("one two three four"), ["one two three four"])  # >= 2 words left
        self.assertEqual(lc.runtime_clauses("Well, I looked everywhere for it; then I found it under the sofa. Done!",
                                            max_first_words=0),
                         ["Well, I looked everywhere for it;", "then I found it under the sofa. Done!"])
        self.assertEqual(lc.runtime_clauses("मुझे बहुत अफ़सोस है। मेरा इरादा तुम्हें दुख पहुँचाने का नहीं था।", max_first_words=0),
                         ["मुझे बहुत अफ़सोस है।", "मेरा इरादा तुम्हें दुख पहुँचाने का नहीं था।"])


class BenchmarkReportTest(unittest.TestCase):
    def test_ranges_and_target_verdicts(self):
        import benchmark

        self.assertEqual(benchmark.span([406.2, 365.4]), "365–406")
        self.assertEqual(benchmark.span([0.0421, 0.0424], 3), "0.042")  # equal at this precision
        self.assertEqual(benchmark.span([None]), "–")
        self.assertEqual(benchmark.spread([631.0, 614.4, 627.8]), "628 (614–631)")
        self.assertEqual(benchmark.spread([614.4, 631.0]), "614–631")  # too few runs for a median

        def run(e2e_p95):
            return {"rows": {"ASR final decode": {"p50": 35.0, "p95": 60.0, "target": 220.0}},
                    "end_to_end_p50_ms": e2e_p95 - 200, "end_to_end_p95_ms": e2e_p95, "asr_rtf_p95": 0.03,
                    "peak_rss_mb": 2048.0, "dropout_samples": 0.0, "cpu_s": 11.0, "audio_s": 11.0,
                    "gpu_mem_mb": 1500.0, "wer": 0.0}

        results = {"environment": {"commit": "abc"}, "settings": {"runs": 2},
                   "latency": {"cpu": {"jfk": [run(1600), run(1650)]},
                               "auto": {"jfk": [run(611), run(631)], "sentences": [run(900), run(950)]}},
                   "transfer": {"device": "auto", "clips": 48, "runs": [{"wer": 0.042, "ecs_mean": 0.82}]}}
        report = benchmark.render(results)
        self.assertIn("| End to end p95, jfk.wav (real time) | < 800 ms | 1600–1650 ms, **missed** | 611–631 ms, met |",
                      report)
        self.assertIn("| Emotion consistency (ECS), RAVDESS | ≥ 0.75 | – | 0.820, met |", report)
        self.assertIn("| ASR final decode | 220 ms | 35 | 60 | 35 | 60 |", report)
        self.assertIn("| ASR WER | RAVDESS, 48 clips | 0.042 |", report)
        self.assertNotIn("earlier runs", report)

        # A run of some suites keeps the others' results: the report dates those by their own run.
        results["environment"]["date"] = "2026-12-18 07:03 UTC"
        results["measured"] = {"latency": {"commit": "abc", "date": "2026-12-18 07:03 UTC"},
                               "transfer": {"commit": "old", "date": "2026-10-30 19:16 UTC"},
                               "mt": {"commit": "old", "date": "2026-10-30 19:16 UTC"}}  # no mt results: not named
        self.assertIn("Suites from earlier runs: transfer at `old` (2026-10-30 19:16 UTC).", benchmark.render(results))


class MtCorpusTest(unittest.TestCase):
    def test_cleaning_filters_and_label_coverage(self):
        from data import build_mt_corpus as corpus

        self.assertEqual(corpus.clean("It\x92s  fine… “ok”"), "It's fine... \"ok\"")
        self.assertFalse(corpus.usable("[NAME] is great", 1, 30))
        self.assertFalse(corpus.usable("see https://x.y now", 1, 30))
        self.assertFalse(corpus.usable("too short", 3, 30))
        self.assertTrue(corpus.usable("This is great fun", 3, 30))
        # Every GoEmotions label reaches a blueprint label through the Ekman grouping.
        for label in corpus.GOEMOTIONS:
            self.assertIn(es.DATASET_LABELS[corpus.TO_EKMAN[label]], es.PROTOTYPES)

    def test_leak_detector(self):
        import eval_mt

        self.assertTrue(eval_mt.leaks("<emo=anger a=0.8 reg=casual> मुझे यकीन नहीं"))
        self.assertTrue(eval_mt.leaks("emo=joy मैं खुश हूँ"))
        self.assertFalse(eval_mt.leaks("मुझे बहुत खेद है।"))


class JudgeCalibrationTest(unittest.TestCase):
    def test_four_way_and_prototype_measures(self):
        import eval_judges as ej

        p = ej.four_way({"neutral": 0.1, "anger": 0.2, "joy": 0.1, "sadness": 0.1, "fear": 0.5})
        self.assertAlmostEqual(sum(p.values()), 1.0)
        self.assertAlmostEqual(p["anger"], 0.4)  # fear is dropped, the four renormalised
        for c in ej.FOUR:
            self.assertEqual(ej.nearest(es.PROTOTYPES[c]), c)
        self.assertAlmostEqual(ej.along((0.0, 0.0, 0.0), "sadness"), 0.0)
        self.assertAlmostEqual(ej.along(es.PROTOTYPES["anger"], "anger"), math.hypot(*es.PROTOTYPES["anger"]))
        self.assertLess(ej.along(es.PROTOTYPES["joy"], "sadness"), 0.0)

    def test_pairs_match_actor_sentence_and_repetition(self):
        import eval_judges as ej

        # RAVDESS: modality-channel-emotion-intensity-statement-repetition-actor.
        verdicts = {
            "03-01-01-01-01-01-01.wav": {"neutral": 0.7, "anger": 0.1, "joy": 0.1, "sadness": 0.1},
            "03-01-05-01-01-01-01.wav": {"neutral": 0.1, "anger": 0.8, "joy": 0.0, "sadness": 0.1},  # win
            "03-01-05-02-01-01-01.wav": {"neutral": 0.8, "anger": 0.1, "joy": 0.0, "sadness": 0.1},  # tie
            "03-01-04-01-01-01-01.wav": {"neutral": 0.9, "anger": 0.0, "joy": 0.0, "sadness": 0.05},  # loss
            "03-01-04-01-02-01-01.wav": {"neutral": 0.0, "anger": 0.0, "joy": 0.0, "sadness": 1.0},  # no neutral twin
        }
        r = ej.pair_rates(sorted(verdicts), verdicts.get)
        self.assertEqual(r["n"], 3)
        self.assertAlmostEqual(r["anger"], 0.75)
        self.assertAlmostEqual(r["anger/normal"], 1.0)
        self.assertAlmostEqual(r["anger/strong"], 0.5)
        self.assertAlmostEqual(r["sadness"], 0.0)
        self.assertAlmostEqual(r["all"], 0.5)
        # V·A·D verdicts are compared by their projection onto the emotion's prototype.
        vad = {"03-01-01-01-01-01-02.wav": (0.0, 0.0, 0.0), "03-01-03-02-01-01-02.wav": (0.2, 0.6, 0.3)}
        self.assertAlmostEqual(ej.pair_rates(sorted(vad), vad.get)["joy/strong"], 1.0)

    def test_four_way_scores(self):
        import eval_judges as ej

        s = ej.four_way_scores([("anger", "anger", 0.9), ("anger", "anger", 0.8), ("sadness", "neutral", 0.6),
                                ("joy", "joy", 0.7)])
        self.assertAlmostEqual(s["accuracy"], 0.75)
        self.assertAlmostEqual(s["recall"]["sadness"], 0.0)
        self.assertAlmostEqual(s["balanced_accuracy"], (1 + 0 + 1) / 3)  # over the classes with clips
        self.assertNotIn("neutral", s["recall"])
        self.assertEqual(s["confusion"]["sadness"]["neutral"], 1)
        self.assertAlmostEqual(s["mean_top_probability"], 0.75)


class NoiseRobustnessTest(unittest.TestCase):
    def test_score_session_against_the_clips(self):
        import eval_noise as en

        clips = [{"id": "03-01-05-02-01-01-01", "label": "angry", "start": 1.0, "end": 4.0},
                 {"id": "03-01-04-02-01-01-01", "label": "sad", "start": 6.0, "end": 9.0},
                 {"id": "03-01-03-02-01-01-01", "label": "happy", "start": 11.0, "end": 14.0}]

        def utt(start, end, text, label):
            return {"source": {"start": start, "end": end, "text": text}, "emotion": {"label": label}}

        session = {"utterances": [
            utt(1.2, 2.0, "Kids are", "neutral"),                   # clip 1, split in two:
            utt(2.1, 3.8, "talking by the door.", "anger"),         # the longer part decides: right
            utt(6.1, 8.9, "Kids are talking by the floor.", "fear"),  # clip 2: one word wrong, emotion wrong
            utt(9.6, 10.4, "Hey.", "joy"),                          # in a gap: extra
        ]}  # clip 3: missed
        s = en.score_session(session, clips)
        self.assertEqual((s["clips"], s["utterances"], s["missed"], s["extra"]), (3, 4, 1, 1))
        self.assertAlmostEqual(s["emotion_accuracy"], 1 / 3)  # a missed clip counts as wrong
        self.assertAlmostEqual(s["wer"], (0 + 1 + 6) / 18)    # the missed clip's 6 words are deletions


class TelemetryTest(unittest.TestCase):
    def test_scripts_turn_onnxruntime_telemetry_off_before_importing_it(self):
        setting = re.compile(r'^os\.environ\.setdefault\("ORT_DISABLE_TELEMETRY", "1"\)', re.M)
        imports = re.compile(r"^\s*(?:import|from) onnxruntime\b", re.M)
        checked = 0
        for path in ML.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            first = imports.search(text)
            if first is None:
                continue
            checked += 1
            with self.subTest(script=path.relative_to(ML).as_posix()):
                self.assertIsNotNone(setting.search(text, 0, first.start()))
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
