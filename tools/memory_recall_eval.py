#!/usr/bin/env python3
"""Offline evaluation of prompt-recall ranking against a labelled query set.

Queries file (JSONL), one object per line:
  {"query": "текст запроса", "expected": ["memory-slug", ...]}
  {"query": "unrelated prompt", "expected": []}          # negative (no-hit) case

Example:
  python3 tools/memory_recall_eval.py --memory-dir ~/.claude/projects/<slug>/memory \
      --queries queries.jsonl --limit 2
  python3 tools/memory_recall_eval.py ... --sweep recall_min_score=1.0,2.0,4.0,10.0

The script ranks with the same code path the UserPromptSubmit hook uses
(memory_core._rank_index, "memory" kind), applying config overrides on top of
config.json defaults. It never writes index caches or mutates memory files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import memory_core as mc  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate living-memory recall ranking")
    ap.add_argument("--memory-dir", required=True, help="directory with memory .md files")
    ap.add_argument("--queries", required=True, help="JSONL with query/expected objects")
    ap.add_argument("--limit", type=int, default=2, help="number of recalled entries (recall_limit)")
    ap.add_argument("--config", default="", help="JSON file with config overrides")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one config value (repeatable, JSON-parsed)")
    ap.add_argument("--sweep", default="", metavar="KEY=V1,V2,...",
                    help="run one evaluation per value of KEY and print a comparison table")
    ap.add_argument("--json", action="store_true", help="print full metrics as JSON")
    ap.add_argument("--verbose", action="store_true", help="print per-query results")
    ap.add_argument("--label", default="", help="label for the summary line")
    return ap.parse_args(argv)


def coerce(value: str):
    try:
        return json.loads(value)
    except Exception:
        return value


def load_queries(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict) or not str(obj.get("query") or "").strip():
            continue
        exp = obj.get("expected") or []
        if isinstance(exp, str):
            exp = [exp]
        rows.append({
            "query": str(obj["query"]).strip(),
            "expected": [str(x) for x in exp],
        })
    return rows


def evaluate(index: dict, queries: list[dict], cfg: dict, limit: int,
             verbose: bool = False) -> dict:
    pos_n = 0
    hit1 = hitk = 0
    mrr = 0.0
    top_scores: list[float] = []
    neg_n = neg_fp = 0
    details: list[dict] = []
    for row in queries:
        expected = row["expected"]
        ranked = mc._rank_index(index, row["query"], cfg, "memory")
        slugs = [str(c["item"].get("slug") or "") for c in ranked]
        scores = [round(float(c["score"]), 3) for c in ranked]
        top = slugs[:limit]
        if expected:
            pos_n += 1
            exp = set(expected)
            if top and top[0] in exp:
                hit1 += 1
            rank = next((i + 1 for i, s in enumerate(slugs) if s in exp), 0)
            if 0 < rank <= limit:
                hitk += 1
            if rank:
                mrr += 1.0 / rank
            top_scores.append(scores[0] if scores else 0.0)
        else:
            neg_n += 1
            if top:
                neg_fp += 1
        if verbose:
            details.append({
                "query": row["query"], "expected": expected, "returned": top,
                "scores": scores[:limit],
                "status": "hit" if (expected and set(top) & set(expected)) else ("miss" if expected else ("fp" if top else "ok")),
            })
    return {
        "positives": pos_n,
        "hit@1": round(hit1 / pos_n, 4) if pos_n else 0.0,
        "hit@k": round(hitk / pos_n, 4) if pos_n else 0.0,
        "mrr": round(mrr / pos_n, 4) if pos_n else 0.0,
        "mean_top_score": round(sum(top_scores) / pos_n, 3) if pos_n else 0.0,
        "negatives": neg_n,
        "false_positive_rate": round(neg_fp / neg_n, 4) if neg_n else 0.0,
        "details": details,
    }


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = parse_args(argv[1:])
    memory_dir = Path(args.memory_dir).expanduser()
    if not memory_dir.is_dir():
        print(f"memory dir not found: {memory_dir}", file=sys.stderr)
        return 2
    queries = load_queries(Path(args.queries))
    if not queries:
        print("no queries loaded", file=sys.stderr)
        return 2

    base = mc.load_config()
    base["recall_index_cache"] = False
    if args.config:
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            base.update(data)
    for item in args.set:
        if "=" not in item:
            print(f"bad --set value: {item}", file=sys.stderr)
            return 2
        k, v = item.split("=", 1)
        base[k.strip()] = coerce(v.strip())

    idx = mc._load_memory_index(memory_dir, memory_dir, dict(base, recall_index_cache=False))

    if not args.sweep:
        res = evaluate(idx, queries, base, args.limit, verbose=args.verbose)
        res["label"] = args.label
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(
                f"{args.label or 'eval'}: n={res['positives']} hit@1={res['hit@1']:.3f} "
                f"hit@{args.limit}={res['hit@k']:.3f} MRR={res['mrr']:.3f} "
                f"neg_fp={res['false_positive_rate']:.3f} ({res['negatives']} neg)"
            )
            for d in res.get("details", []):
                print(f"  [{d['status']:4}] {d['query'][:60]!r} exp={d['expected']} got={d['returned']} {d['scores']}")
        return 0

    if "=" not in args.sweep:
        print("bad --sweep value", file=sys.stderr)
        return 2
    key, values = args.sweep.split("=", 1)
    print(f"{'value':>10}  hit@1  hit@k    MRR  neg_fp")
    for v in values.split(","):
        if not v.strip():
            continue
        cfg = dict(base)
        cfg[key.strip()] = coerce(v.strip())
        res = evaluate(idx, queries, cfg, args.limit)
        print(
            f"{v.strip():>10}  {res['hit@1']:.3f}  {res['hit@k']:.3f}  {res['mrr']:.3f}  "
            f"{res['false_positive_rate']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
