"""Public agent-memory recall benchmark gate (Phase 0).

Compares the measured metrics against the committed baseline with small
tolerances so recall regressions fail CI while intentional improvements can
update benchmarks/agent-memory/baseline.json.
"""
from __future__ import annotations

import json
import sys

from conftest import PLUGIN_ROOT

sys.path.insert(0, str(PLUGIN_ROOT / "tools"))
import agent_memory_bench as bench  # noqa: E402

TOL = 0.03
NEG_TOL = 0.05


def _metrics(report: dict, lane: str) -> dict:
    return report["all"] if lane == "all" else report["lanes"][lane]


def test_public_benchmark_meets_baseline():
    dataset = PLUGIN_ROOT / "benchmarks" / "agent-memory"
    baseline = json.loads((dataset / "baseline.json").read_text(encoding="utf-8"))
    report = bench.run_benchmark(dataset)
    assert report["cases"] == baseline["all"]["positives"] + baseline["all"]["negatives"]
    for lane in ("prompt", "path", "failure", "all"):
        got = _metrics(report, lane)
        base = _metrics(baseline, lane)
        assert got["hit@1"] >= base["hit@1"] - TOL, f"{lane} hit@1 regressed: {got} vs {base}"
        assert got["hit@2"] >= base["hit@2"] - TOL, f"{lane} hit@2 regressed: {got} vs {base}"
        assert got["mrr"] >= base["mrr"] - TOL, f"{lane} mrr regressed: {got} vs {base}"
        assert got["injected_precision"] >= base["injected_precision"] - TOL, f"{lane} injected_precision regressed: {got} vs {base}"
        assert got["decision_accuracy"] >= base["decision_accuracy"] - TOL, f"{lane} decision_accuracy regressed: {got} vs {base}"
        assert got["f1"] >= base["f1"] - TOL, f"{lane} f1 regressed: {got} vs {base}"
        assert got["zero_hit_rate"] <= base["zero_hit_rate"] + NEG_TOL, f"{lane} zero_hit regressed: {got} vs {base}"
        assert got["neg_fp_rate"] <= base["neg_fp_rate"] + NEG_TOL, f"{lane} neg_fp regressed: {got} vs {base}"


def test_benchmark_dataset_is_valid_and_neutral():
    dataset = PLUGIN_ROOT / "benchmarks" / "agent-memory"
    corpus, cases = bench.load_dataset(dataset)
    assert len(corpus) >= 40 and len(cases) >= 80
    assert {c["lane"] for c in cases} >= {"prompt", "path", "failure"}
    # cases refer to notes only through ids + observable input fields
    allowed = {"id", "lane", "query", "tool", "file", "command", "tool_response", "is_error", "expected", "tags", "note"}
    for c in cases:
        assert set(c) <= allowed, f"unexpected case fields: {c['id']} {set(c) - allowed}"
        if c["lane"] == "prompt":
            assert isinstance(c.get("query"), str) and c["query"].strip()
