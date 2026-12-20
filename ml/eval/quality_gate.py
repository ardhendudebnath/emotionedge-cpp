#!/usr/bin/env python3
"""P5 quality gate: "every phase ends with the P5 quality gate: WER, COMET, emotion F1, ECS and
latency must not regress" (blueprint p.4).

    python ml/eval/quality_gate.py --benchmark out/benchmark/results.json [--device auto]
    python ml/eval/quality_gate.py --bench out/bench/bench.json --baseline ml/eval/baseline.stand-in.json
    python ml/eval/quality_gate.py --candidate metrics.json [--baseline ...] [--update-baseline]

Inputs (any mix; later ones win on a shared metric):
- `--benchmark`: the results of ml/eval/benchmark.py on the real engines (see from_benchmark).
  `baseline.json` is the shipped configuration's, measured the same way.
- `--bench`: ee_bench's JSON report, the stand-in engines' runtime cost; `baseline.stand-in.json`
  is theirs.
- `--candidate`: any other metrics, a flat JSON object (see emotionedge_ml.metrics).

A metric fails if it regresses past its tolerance against the baseline, or misses the blueprint's
absolute success targets. Metrics absent from the candidate are reported as skipped. Exit status 1
on any failure. `--update-baseline` writes the candidate as the new baseline, and with
`--benchmark` records which runs it came from: a later gate warns when the machine, the config or
the device differ from the baseline's.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Rule:
    higher_is_better: bool
    tolerance: float          # allowed regression
    relative: bool = False    # tolerance is a fraction of the baseline
    target: Optional[float] = None  # blueprint success target (absolute)


RULES: Dict[str, Rule] = {
    "wer": Rule(False, 0.005),
    "bleu": Rule(True, 0.5),
    "comet": Rule(True, 0.005),
    "emotion_f1": Rule(True, 0.01),
    # ml/eval/eval_emotion.py on the C++ models: RAVDESS (voice) and MELD test (words).
    "emotion_uar_acoustic": Rule(True, 0.01),
    "emotion_uar_lexical": Rule(True, 0.01),
    "chrf": Rule(True, 0.5),
    "ccc_valence": Rule(True, 0.01),
    "ccc_arousal": Rule(True, 0.01),
    "ccc_dominance": Rule(True, 0.01),
    "ecs": Rule(True, 0.01, target=0.75),
    "end_to_end_p95_ms": Rule(False, 0.10, relative=True, target=800.0),
    # Over 5 runs of the same build, the median moved by up to 9% (bootstrap, jfk.wav on the GPU).
    "asr_rtf_p95": Rule(False, 0.20, relative=True, target=0.3),
    "peak_rss_mb": Rule(False, 0.10, relative=True, target=3072.0),
    "dropout_samples": Rule(False, 0.0, target=0.0),
}


def from_bench(bench: dict) -> Dict[str, float]:
    """Metrics from the ee_bench JSON report."""
    out: Dict[str, float] = {}
    if bench.get("end_to_end_ms", {}).get("count"):
        out["end_to_end_p95_ms"] = float(bench["end_to_end_ms"]["p95"])
    if "asr_rtf" in bench:
        out["asr_rtf_p95"] = float(bench["asr_rtf"]["p95"])
    if bench.get("ecs", {}).get("count"):
        out["ecs"] = float(bench["ecs"]["mean"])
    if "peak_rss_mb" in bench:
        out["peak_rss_mb"] = float(bench["peak_rss_mb"])
    if "dropout_samples" in bench:
        out["dropout_samples"] = float(bench["dropout_samples"])
    return out


def median(values) -> Optional[float]:
    xs = sorted(float(v) for v in values if v is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def from_benchmark(results: dict, device: str = "auto") -> Dict[str, float]:
    """Metrics from ml/eval/benchmark.py's results.json, for one of its devices ("auto" or "cpu").

    - Real-time runs (latency suite): each input's median over runs of the end-to-end p95, the ASR
      real-time factor p95 and peak RAM, then the worst input. Dropouts: the worst run.
    - WER and ECS: the transfer suite's median over runs (RAVDESS, 48 clips, offline).
    - Emotion UAR, macro F1 and CCC: the emotion stage on RAVDESS (from the voice); emotion UAR
      from the words on MELD.
    - chrF and BLEU: FLORES-200 devtest on `device`.
    The transfer and emotion suites count only if they ran on `device`. Medians, so one slow run
    does not fail the gate; the benchmark report's target verdicts take the worst run."""
    out: Dict[str, float] = {}
    inputs = results.get("latency", {}).get(device, {})
    for key in ("end_to_end_p95_ms", "asr_rtf_p95", "peak_rss_mb"):
        per_input = [m for m in (median(r.get(key) for r in runs) for runs in inputs.values()) if m is not None]
        if per_input:
            out[key] = max(per_input)
    drops = [r["dropout_samples"] for runs in inputs.values() for r in runs if r.get("dropout_samples") is not None]
    if drops:
        out["dropout_samples"] = float(max(drops))
    transfer = results.get("transfer", {})
    if transfer.get("device") == device:
        for name, key in (("wer", "wer"), ("ecs", "ecs_mean")):
            value = median(r.get(key) for r in transfer.get("runs", []))
            if value is not None:
                out[name] = value
    emotion = results.get("emotion", {})
    if emotion.get("device") == device:
        voice, words = emotion.get("ravdess", {}), emotion.get("meld", {})
        for name, source, key in (("emotion_uar_acoustic", voice, "emotion_uar"), ("emotion_f1", voice, "emotion_f1"),
                                  ("ccc_valence", voice, "ccc_valence"), ("ccc_arousal", voice, "ccc_arousal"),
                                  ("ccc_dominance", voice, "ccc_dominance"), ("emotion_uar_lexical", words, "emotion_uar")):
            if key in source:
                out[name] = float(source[key])
    mt = results.get("mt", {}).get(device, {})
    for key in ("chrf", "bleu"):
        if key in mt:
            out[key] = float(mt[key])
    return out


def benchmark_source(results: dict, device: str) -> dict:
    """What a baseline from these benchmark results was measured on, and when each suite ran."""
    env = results.get("environment", {})
    suites = {s: results.get("measured", {}).get(s) or {k: env.get(k) for k in ("commit", "date")}
              for s in ("latency", "transfer", "emotion", "mt") if s in results}
    return {"device": device, "config": env.get("config"), "cpu": env.get("cpu"), "gpu": env.get("gpu"),
            "models": [m.get("id") for m in env.get("models", [])],
            "suites": {s: {"commit": m.get("commit"), "date": m.get("date")} for s, m in suites.items()}}


def not_comparable(candidate: dict, baseline: dict) -> List[str]:
    """Where the candidate ran on something other than the baseline did: another device, config
    file or machine makes the comparison meaningless."""
    return [f"{key} {candidate.get(key)!r}, baseline {baseline.get(key)!r}" for key in ("device", "config", "cpu", "gpu")
            if baseline.get(key) is not None and candidate.get(key) != baseline.get(key)]


def model_changes(candidate: dict, baseline: dict) -> str:
    """The models the candidate's config names that the baseline's did not (+), and the reverse (-)."""
    new, old = set(candidate.get("models", [])), set(baseline.get("models", []))
    return ", ".join([f"+{m}" for m in sorted(new - old)] + [f"-{m}" for m in sorted(old - new)])


def evaluate(candidate: Dict[str, float], baseline: Dict[str, float]) -> List[dict]:
    rows = []
    for name, rule in RULES.items():
        if name not in candidate:
            rows.append({"metric": name, "status": "skipped"})
            continue
        value = float(candidate[name])
        problems = []
        if name in baseline:
            base = float(baseline[name])
            slack = rule.tolerance * abs(base) if rule.relative else rule.tolerance
            regressed = value < base - slack if rule.higher_is_better else value > base + slack
            if regressed:
                problems.append(f"regressed from {base:g}")
        if rule.target is not None:
            if rule.higher_is_better and value < rule.target:
                problems.append(f"below target {rule.target:g}")
            if not rule.higher_is_better:
                missed = value > rule.target if rule.target == 0.0 else value >= rule.target
                if missed:
                    problems.append(f"misses target {'0' if rule.target == 0.0 else '< ' + format(rule.target, 'g')}")
        rows.append({"metric": name, "value": value, "baseline": baseline.get(name),
                     "status": "FAIL" if problems else "ok", "detail": "; ".join(problems)})
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, help="ml/eval/benchmark.py's results.json (real engines)")
    parser.add_argument("--device", default="auto", help="which of the benchmark's devices to gate (default auto)")
    parser.add_argument("--bench", type=Path, help="ee_bench JSON report (stand-in engines)")
    parser.add_argument("--candidate", type=Path, help="other metrics, a flat JSON object")
    parser.add_argument("--baseline", type=Path, default=HERE / "baseline.json")
    parser.add_argument("--update-baseline", action="store_true", help="write the candidate as the new baseline")
    args = parser.parse_args(argv)

    candidate: Dict[str, float] = {}
    source: Optional[dict] = None
    if args.benchmark:
        results = json.loads(args.benchmark.read_text(encoding="utf-8"))
        if args.device not in results.get("latency", {}) and args.device not in results.get("mt", {}):
            parser.error(f"{args.benchmark} has no runs on device {args.device!r}")
        candidate.update(from_benchmark(results, args.device))
        source = benchmark_source(results, args.device)
        print("benchmark: " + "; ".join(f"{s} at {m['commit']} ({m['date']})" for s, m in source["suites"].items()))
    if args.bench:
        candidate.update(from_bench(json.loads(args.bench.read_text())))
    if args.candidate:
        candidate.update({k: float(v) for k, v in json.loads(args.candidate.read_text()).items() if isinstance(v, (int, float))})
    if not candidate:
        parser.error("give --benchmark, --bench and/or --candidate")

    baseline_doc = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.exists() else {}
    baseline = {k: v for k, v in baseline_doc.get("metrics", {}).items()}
    if source and baseline_doc.get("source"):
        for problem in not_comparable(source, baseline_doc["source"]):
            print(f"warning: not comparable with the baseline: {problem}")
        changes = model_changes(source, baseline_doc["source"])
        if changes:
            print(f"models changed since the baseline: {changes}")
    rows = evaluate(candidate, baseline)

    print(f"{'metric':<20} {'value':>12} {'baseline':>12}  status")
    for r in rows:
        if r["status"] == "skipped":
            print(f"{r['metric']:<20} {'-':>12} {'-':>12}  skipped")
            continue
        base = "-" if r["baseline"] is None else f"{r['baseline']:.4g}"
        print(f"{r['metric']:<20} {r['value']:>12.4g} {base:>12}  {r['status']}  {r['detail']}")
    failed = [r for r in rows if r["status"] == "FAIL"]

    if args.update_baseline:
        baseline_doc["metrics"] = {**baseline, **candidate}
        if source:
            baseline_doc["source"] = source
        args.baseline.write_text(json.dumps(baseline_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"baseline updated: {args.baseline}")
    print("quality gate: " + ("FAILED" if failed else "passed"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
