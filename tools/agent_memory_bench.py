#!/usr/bin/env python3
"""Phase-0 public regression benchmark for agent-memory recall.

The dataset (`benchmarks/agent-memory/`) is implementation-neutral: a corpus of
memory records + cases defined as observable behaviour ("given this prompt or
this agent action, which notes should be recalled, or should it stay silent?").
Cases never inspect plugin internals. The bundled adapter drives this plugin
through its public surfaces (search_memory for prompt recall, the real
action_recall.py hook process for path/failure action recall); other memory
systems can add adapters with the same three methods:

    prepare(corpus)                 -> ingest records
    recall_prompt(query)            -> ordered list of note ids
    recall_action(case)             -> ordered list of note ids

Metrics are precision-first, but injected precision is always reported together
with decision accuracy / F1 so abstention can't game it: hit@1/hit@2/MRR on
positives, injected_precision (micro precision over returned notes; silence is
not counted), decision_accuracy (positive -> top-1 expected, negative -> empty),
F1 of injected precision and positive-case recall, zero-hit rate on positives
and false-positive rate on cases with expected == [].

Usage:
  python3 tools/agent_memory_bench.py [--json] [--label NAME]
  python3 tools/agent_memory_bench.py --write-baseline
  python3 tools/agent_memory_bench.py --semantic [--write-baseline]   # needs fastembed
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
DATASET = ROOT / "benchmarks" / "agent-memory"
sys.path.insert(0, str(SCRIPTS))

import memory_core as mc  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:
            raise ValueError(f"bad JSON line in {path}: {exc}")
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def load_dataset(dataset_dir: Path) -> tuple[list[dict], list[dict]]:
    corpus = load_jsonl(dataset_dir / "corpus.jsonl")
    cases = load_jsonl(dataset_dir / "cases_prompt.jsonl") + load_jsonl(dataset_dir / "cases_action.jsonl")
    ids = [str(r.get("id") or "") for r in corpus]
    if len(set(ids)) != len(ids) or any(not i for i in ids):
        raise ValueError("corpus ids must be non-empty and unique")
    known = set(ids)
    for c in cases:
        exp = c.get("expected")
        if not isinstance(exp, list):
            raise ValueError(f"case {c.get('id')} has no expected list")
        bad = [x for x in exp if x not in known]
        if bad:
            raise ValueError(f"case {c.get('id')} expects unknown note ids: {bad}")
    return corpus, cases


def serialize_note(rec: dict) -> str:
    """Write one neutral corpus record as a frontmatter markdown note."""
    lines = [
        "---",
        f"name: {rec['id']}",
        f"description: {json.dumps(str(rec.get('description') or ''), ensure_ascii=False)}",
        "metadata:",
        f"  type: {rec.get('type') or 'project'}",
    ]
    for key in ("paths", "failure_codes", "failure_triggers", "triggers"):
        val = rec.get(key)
        if val:
            lines.append(f"{key}: {json.dumps(val, ensure_ascii=False)}")
    lines += ["---", "", str(rec.get("body") or "").rstrip(), ""]
    return "\n".join(lines)


class PluginAdapter:
    """Drives living-memory through its observable recall surfaces."""

    name = "plugin"

    def __init__(self, semantic: bool = False, semantic_model: str | None = None,
                 semantic_backend: str | None = None, semantic_preset: str | None = None,
                 semantic_min_cos: float | None = None, semantic_gate_cos: float | None = None):
        self.semantic = bool(semantic)
        self.root = Path(tempfile.mkdtemp(prefix="lm-bench-"))
        self.project = self.root / "project"
        (self.project / ".claude").mkdir(parents=True)
        self.proj_dir = self.root / "claude_projects" / "-bench-project"
        self.memory_dir = self.proj_dir / "memory"
        self.state_dir = self.proj_dir / ".living-memory-state"
        self.global_dir = self.root / "global-empty"
        self.memory_dir.mkdir(parents=True)
        self.state_dir.mkdir(parents=True)
        self.global_dir.mkdir(parents=True)
        self._old_global = os.environ.get("LIVING_MEMORY_GLOBAL_DIR")
        os.environ["LIVING_MEMORY_GLOBAL_DIR"] = str(self.global_dir)
        self._old_daemon = os.environ.get("LIVING_MEMORY_EMBED_DAEMON")
        if self.semantic:
            # benchmark is single-process: embed in-process, don't spawn the daemon
            os.environ["LIVING_MEMORY_EMBED_DAEMON"] = "0"
        self.cfg = mc.load_config(self.project)
        if semantic_model:
            self.cfg["recall_semantic_model"] = semantic_model
        if semantic_backend:
            self.cfg["recall_semantic_backend"] = semantic_backend
        if semantic_preset:
            self.cfg["recall_semantic_http_preset"] = semantic_preset
        if semantic_min_cos is not None:
            self.cfg["recall_semantic_min_cos"] = semantic_min_cos
        if semantic_gate_cos is not None:
            self.cfg["recall_semantic_gate_cos"] = semantic_gate_cos
        self._limit = int(self.cfg.get("recall_limit", 2))

    def prepare(self, corpus: list[dict]) -> None:
        (self.memory_dir / "MEMORY.md").write_text("# Memory Index\n\n", encoding="utf-8")
        for rec in corpus:
            (self.memory_dir / f"{rec['id']}.md").write_text(serialize_note(rec), encoding="utf-8")
        if self.semantic:
            import semantic_recall as sr
            if sr.semantic_enabled(self.cfg):
                # cold vector build synchronously so the first query is not lexical-only
                for _ in range(2):
                    if not sr._build_vectors(self.memory_dir, self.cfg, self.state_dir):
                        break

    def recall_prompt(self, query: str) -> list[str]:
        entries = mc.search_memory(query, self.memory_dir, limit=self._limit + (4 if self.semantic else 0),
                                   cfg=self.cfg, state_dir=self.state_dir)
        out: list[str] = []
        seen: set[str] = set()
        for e in entries[:self._limit]:
            slug = str(e.get("slug") or "")
            if slug and slug not in seen:
                out.append(slug)
                seen.add(slug)
        if self.semantic:
            try:
                import semantic_recall as sr
                max_add = max(0, int(self.cfg.get("recall_semantic_max_add", 1)))
                if max_add > 0:
                    scores: dict = {}
                    cands = sr.semantic_candidates(query, self.memory_dir, self.cfg, self.state_dir,
                                                  top_k=5, scores_out=scores)
                    top = next((str(c.get("slug") or "") for c in cands if c.get("slug")), "")
                    if top and top not in seen:
                        out = ([top] + out[:max(0, self._limit - 1)])[:self._limit]
                    gate_cos = float(self.cfg.get("recall_semantic_gate_cos", 0.45))
                    if scores and gate_cos > 0:
                        out = [x for x in out if scores.get(x, 0.0) >= gate_cos]
            except Exception:
                pass
        return out

    def recall_action(self, case: dict) -> list[str]:
        sid = f"bench-{case['id']}"
        transcript = self.proj_dir / f"{sid}.jsonl"
        transcript.write_text("", encoding="utf-8")
        lane = case.get("lane")
        if lane == "path":
            file_path = self.project / str(case.get("file") or "")
            call = {
                "tool_name": str(case.get("tool") or "Read"),
                "tool_input": {"file_path": str(file_path)},
            }
        elif lane == "failure":
            call = {
                "tool_name": "Bash",
                "tool_input": {"command": str(case.get("command") or "")},
                "tool_response": case.get("tool_response"),
                "is_error": bool(case.get("is_error", True)),
            }
        else:
            raise ValueError(f"unknown action lane: {lane}")
        event = {
            "session_id": sid,
            "transcript_path": str(transcript),
            "cwd": str(self.project),
            "hook_event_name": "PostToolBatch",
            "tool_calls": [call],
        }
        env = dict(os.environ)
        env["LIVING_MEMORY_GLOBAL_DIR"] = str(self.global_dir)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "action_recall.py")],
            input=json.dumps(event, ensure_ascii=False),
            capture_output=True, text=True, encoding="utf-8",
            cwd=str(self.project), env=env, timeout=30,
        )
        raw = proc.stdout.strip()
        if not raw:
            return []
        try:
            out = json.loads(raw)
        except Exception:
            return []
        ctx = (out.get("hookSpecificOutput") or {}).get("additionalContext") or ""
        ids = re.findall(r"^- \[[^\]]+\] ([^:\n]+):", ctx, flags=re.MULTILINE)
        res: list[str] = []
        for i in ids:
            i = i.strip()
            if i and i not in res:
                res.append(i)
        return res

    def close(self) -> None:
        if self._old_global is None:
            os.environ.pop("LIVING_MEMORY_GLOBAL_DIR", None)
        else:
            os.environ["LIVING_MEMORY_GLOBAL_DIR"] = self._old_global
        if self._old_daemon is None:
            os.environ.pop("LIVING_MEMORY_EMBED_DAEMON", None)
        else:
            os.environ["LIVING_MEMORY_EMBED_DAEMON"] = self._old_daemon
        shutil.rmtree(self.root, ignore_errors=True)


def _round(x: float) -> float:
    return round(float(x), 4)


def score_cases(cases: list[dict], returned: dict[str, list[str]]) -> dict:
    pos = [c for c in cases if c.get("expected")]
    neg = [c for c in cases if not c.get("expected")]
    hit1 = hit2 = zero_hit = correct_decisions = 0
    rr_sum = 0.0
    returned_total = tp_total = 0
    misses: list[str] = []
    false_positives: list[str] = []
    false_silences: list[str] = []
    for c in cases:
        exp = list(c.get("expected") or [])
        got = list(returned.get(c["id"]) or [])
        returned_total += len(got)
        if exp:
            tp = sum(1 for x in got if x in exp)
            tp_total += tp
            if got and got[0] in exp:
                hit1 += 1
                correct_decisions += 1
            if any(x in exp for x in got[:2]):
                hit2 += 1
            rank = next((i + 1 for i, x in enumerate(got) if x in exp), 0)
            if rank:
                rr_sum += 1.0 / rank
            else:
                zero_hit += 1
                false_silences.append(c["id"])
            if rank != 1:
                misses.append(c["id"])
        else:
            if got:
                false_positives.append(c["id"])
            else:
                correct_decisions += 1
    n_pos = len(pos)
    n_neg = len(neg)
    n_all = n_pos + n_neg
    prec = (tp_total / returned_total) if returned_total else 0.0
    rec = (hit2 / n_pos) if n_pos else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "positives": n_pos,
        "negatives": n_neg,
        "hit@1": _round(hit1 / n_pos) if n_pos else 0.0,
        "hit@2": _round(hit2 / n_pos) if n_pos else 0.0,
        "mrr": _round(rr_sum / n_pos) if n_pos else 0.0,
        "injected_precision": _round(prec),
        "decision_accuracy": _round(correct_decisions / n_all) if n_all else 0.0,
        "f1": _round(f1),
        "zero_hit_rate": _round(zero_hit / n_pos) if n_pos else 0.0,
        "neg_fp_rate": _round(len(false_positives) / n_neg) if n_neg else 0.0,
        "injection_rate": _round((n_pos - zero_hit + len(false_positives)) / max(1, n_all)),
        "returned": returned_total,
        "misses": misses,
        "false_positives": false_positives,
        "false_silences": false_silences,
    }


def run_benchmark(dataset_dir: Path = DATASET, adapter_name: str = "plugin",
                  semantic: bool = False, semantic_model: str | None = None,
                  semantic_backend: str | None = None, semantic_preset: str | None = None,
                  semantic_min_cos: float | None = None,
                  semantic_gate_cos: float | None = None) -> dict:
    if adapter_name == "plugin":
        adapter = PluginAdapter(semantic=semantic, semantic_model=semantic_model,
                                semantic_backend=semantic_backend,
                                semantic_preset=semantic_preset,
                                semantic_min_cos=semantic_min_cos,
                                semantic_gate_cos=semantic_gate_cos)
    else:
        raise SystemExit(f"unknown adapter: {adapter_name}")
    try:
        corpus, cases = load_dataset(dataset_dir)
        adapter.prepare(corpus)
        returned: dict[str, list[str]] = {}
        for c in cases:
            if c.get("lane") == "prompt":
                returned[c["id"]] = adapter.recall_prompt(str(c.get("query") or ""))
            else:
                returned[c["id"]] = adapter.recall_action(c)
    finally:
        adapter.close()
    lanes: dict[str, list[dict]] = {}
    for c in cases:
        lanes.setdefault(str(c.get("lane")), []).append(c)
    report = {
        "adapter": adapter_name,
        "semantic": bool(semantic),
        "semantic_model": (adapter.cfg.get("recall_semantic_model") if semantic else None),
        "dataset": str(dataset_dir),
        "cases": len(cases),
        "lanes": {name: score_cases(cs, returned) for name, cs in lanes.items()},
        "all": score_cases(cases, returned),
        "per_case": {cid: returned.get(cid, []) for cid in sorted(returned)},
    }
    return report


def format_summary(report: dict, label: str = "") -> str:
    lines = []
    if label:
        lines.append(f"[{label}]")
    for name in list(report.get("lanes", {}).keys()) + ["all"]:
        m = report.get("all") if name == "all" else report.get("lanes", {}).get(name)
        if not m:
            continue
        lines.append(
            f"{name:7s} n={m['positives']}+{m['negatives']}  hit@1={m['hit@1']:.3f}  hit@2={m['hit@2']:.3f}  "
            f"MRR={m['mrr']:.3f}  prec_inj={m['injected_precision']:.3f}  dec_acc={m['decision_accuracy']:.3f}  "
            f"F1={m['f1']:.3f}  zero_hit={m['zero_hit_rate']:.3f}  neg_fp={m['neg_fp_rate']:.3f}"
        )
    a = report["all"]
    if a["false_positives"]:
        lines.append("false positives: " + ", ".join(a["false_positives"]))
    if a["false_silences"]:
        lines.append("false silences: " + ", ".join(a["false_silences"]))
    elif a["misses"]:
        lines.append("not top-1: " + ", ".join(a["misses"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Public regression benchmark for agent-memory recall")
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--adapter", default="plugin")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--semantic", action="store_true",
                    help="enable the optional semantic add-on (needs fastembed, or HTTP backend below)")
    ap.add_argument("--semantic-model", default=None,
                    help="override recall_semantic_model for this run (e.g. a smaller cached model)")
    ap.add_argument("--semantic-backend", default=None,
                    help="semantic backend: local (fastembed) or http (OpenAI-compatible); default from config")
    ap.add_argument("--semantic-preset", default=None,
                    help="HTTP preset: opencode-go (Go base URL + session header + local key); "
                         "implies --semantic-backend http")
    ap.add_argument("--semantic-min-cos", type=float, default=None,
                    help="override recall_semantic_min_cos for this run")
    ap.add_argument("--semantic-gate-cos", type=float, default=None,
                    help="override recall_semantic_gate_cos for this run")
    ap.add_argument("--label", default="")
    ap.add_argument("--write-baseline", action="store_true",
                    help="write measured metrics to <dataset>/baseline.json")
    args = ap.parse_args(argv)
    dataset_dir = Path(args.dataset).resolve()
    report = run_benchmark(dataset_dir, args.adapter, semantic=args.semantic,
                           semantic_model=args.semantic_model,
                           semantic_backend=args.semantic_backend,
                           semantic_preset=args.semantic_preset,
                           semantic_min_cos=args.semantic_min_cos,
                           semantic_gate_cos=args.semantic_gate_cos)
    if args.write_baseline:
        baseline = {
            "version": 1,
            "adapter": report["adapter"],
            "semantic": report["semantic"],
            "semantic_model": report.get("semantic_model"),
            "lanes": report["lanes"],
            "all": report["all"],
        }
        out = dataset_dir / ("baseline-semantic.json" if args.semantic else "baseline.json")
        out.write_text(json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_summary(report, args.label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
