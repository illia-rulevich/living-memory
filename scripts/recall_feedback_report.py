#!/usr/bin/env python3
"""Aggregate recall-feedback.jsonl for memory curation (/living-memory:dream or manual review).

Reads `<project-state-dir>/recall-feedback.jsonl` (written by the UserPromptSubmit hook and
the SessionEnd reflect_bg assessor) and prints:
  * recall totals and zero-hit prompts (queries where nothing was recalled),
  * per-memory/skill counts of used / ignored / misleading judgements with suggestions,
  * recent unique zero-hit queries.

Usage: recall_feedback_report.py [--days N] [--state-dir PATH] [--json]
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from memory_core import clip, slugify_project


def parse_args(argv: list[str]) -> dict:
    opts = {"days": None, "state_dir": None, "json": False}
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--days" and i + 1 < len(argv):
            opts["days"] = float(argv[i + 1])
            i += 2
        elif a == "--state-dir" and i + 1 < len(argv):
            opts["state_dir"] = argv[i + 1]
            i += 2
        elif a == "--json":
            opts["json"] = True
            i += 1
        else:
            print(f"unknown argument: {a}", file=sys.stderr)
            raise SystemExit(2)
    return opts


def resolve_state_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    cwd = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    return Path.home() / ".claude" / "projects" / slugify_project(cwd) / ".living-memory-state"


def parse_ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except Exception:
        return None


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    opts = parse_args(argv)
    state_dir = resolve_state_dir(opts["state_dir"])
    path = state_dir / "recall-feedback.jsonl"
    if not path.exists():
        print(f"No recall feedback yet: {path}")
        return 0

    cutoff = None
    if opts["days"]:
        cutoff = datetime.now() - timedelta(days=opts["days"])

    recall_events = 0
    zero_hit_queries: list[dict] = []
    per_slug: dict[str, dict] = defaultdict(lambda: {
        "kind": "",
        "recalled": 0,
        "used": 0,
        "ignored": 0,
        "misleading": 0,
        "last_ts": "",
        "suggestions": Counter(),
        "evidence": [],
    })
    total_hits = 0
    judgements = 0
    bad_lines = 0
    skipped_eval = 0
    by_source: dict[str, dict] = defaultdict(lambda: {"events": 0, "hits": 0, "zero_hit": 0, "shadow": 0})
    triggers: Counter = Counter()
    judgements_by_source: dict[str, Counter] = defaultdict(Counter)

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                bad_lines += 1
                continue
            if not isinstance(rec, dict):
                bad_lines += 1
                continue
            ts = parse_ts(rec.get("ts"))
            if cutoff and ts and ts < cutoff:
                continue
            if str(rec.get("session") or "") == "eval-session":
                skipped_eval += 1
                continue
            event = rec.get("event")
            if event == "recall":
                source = str(rec.get("source") or "prompt")
                if rec.get("shadow"):
                    by_source[source]["shadow"] += 1
                    continue
                recall_events += 1
                by_source[source]["events"] += 1
                triggers[str(rec.get("trigger") or source)] += 1
                hits = rec.get("hits") if isinstance(rec.get("hits"), list) else []
                if not hits:
                    by_source[source]["zero_hit"] += 1
                    if source == "prompt":
                        zero_hit_queries.append({
                            "ts": str(rec.get("ts") or ""),
                            "query": clip(str(rec.get("query") or ""), 200),
                        })
                    continue
                for h in hits:
                    if not isinstance(h, dict):
                        continue
                    slug = str(h.get("slug") or h.get("name") or "").strip()
                    if not slug:
                        continue
                    item = per_slug[slug.lower()]
                    item["kind"] = item["kind"] or str(h.get("kind") or "")
                    item["recalled"] += 1
                    item["last_ts"] = max(item["last_ts"], str(rec.get("ts") or ""))
                    total_hits += 1
                    by_source[source]["hits"] += 1
            elif event == "judgement":
                source = str(rec.get("source") or "prompt")
                outcome = str(rec.get("outcome") or "").strip().lower()
                if outcome in ("used", "ignored", "misleading"):
                    judgements_by_source[source][outcome] += 1
                judgements += 1
                slug = str(rec.get("slug") or "").strip()
                if not slug:
                    continue
                item = per_slug[slug.lower()]
                item["kind"] = str(rec.get("kind") or item["kind"] or "")
                if outcome in ("used", "ignored", "misleading"):
                    item[outcome] += 1
                item["last_ts"] = max(item["last_ts"], str(rec.get("ts") or ""))
                suggestion = clip(str(rec.get("suggestion") or ""), 240)
                if suggestion:
                    item["suggestions"][suggestion] += 1
                if outcome == "misleading":
                    ev = clip(str(rec.get("evidence") or ""), 300)
                    if ev:
                        item["evidence"].append(ev)

    report = {
        "file": str(path),
        "recall_events": recall_events,
        "total_hits": total_hits,
        "judgements": judgements,
        "zero_hit_count": len(zero_hit_queries),
        "bad_lines": bad_lines,
        "skipped_eval": skipped_eval,
        "by_source": dict(by_source),
        "triggers": dict(triggers),
        "judgements_by_source": {k: dict(v) for k, v in judgements_by_source.items()},
        "slugs": {
            slug: {
                "kind": d["kind"],
                "recalled": d["recalled"],
                "used": d["used"],
                "ignored": d["ignored"],
                "misleading": d["misleading"],
                "last_ts": d["last_ts"],
                "suggestions": d["suggestions"].most_common(5),
                "misleading_evidence": d["evidence"][-3:],
            }
            for slug, d in sorted(
                per_slug.items(),
                key=lambda kv: (kv[1]["ignored"] + kv[1]["misleading"] * 2, kv[1]["recalled"]),
                reverse=True,
            )
        },
        "zero_hit_queries": zero_hit_queries[-30:],
    }
    if opts["json"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print(f"Recall feedback report: {path}")
    print(
        f"recall events={recall_events}, recalled entries={total_hits}, judgements={judgements}, "
        f"zero-hit prompts={len(zero_hit_queries)}" + (f", unreadable lines={bad_lines}" if bad_lines else "")
        + (f", skipped eval records={skipped_eval}" if skipped_eval else "")
    )
    if by_source:
        parts = []
        for src, d in sorted(by_source.items()):
            parts.append(f"{src}: events={d['events']} hits={d['hits']} zero_hit={d['zero_hit']}"
                         + (f" shadow={d['shadow']}" if d.get("shadow") else ""))
        print("by source: " + "; ".join(parts))
    if triggers:
        print("triggers: " + ", ".join(f"{k}={v}" for k, v in sorted(triggers.items())))

    if report["slugs"]:
        print("\nPer memory/skill (sorted by ignored/misleading weight):")
        for slug, d in list(report["slugs"].items())[:50]:
            outcomes = f"used={d['used']} ignored={d['ignored']} misleading={d['misleading']}"
            print(f"- {slug} [{d['kind'] or '?'}]: recalled={d['recalled']} {outcomes} last={d['last_ts']}")
            for suggestion, n in d["suggestions"]:
                suffix = f" (x{n})" if n > 1 else ""
                print(f"    suggestion: {suggestion}{suffix}")
            for ev in d["misleading_evidence"]:
                print(f"    misleading evidence: {ev}")
    else:
        print("\nNo recalled entries logged yet.")

    if zero_hit_queries:
        print("\nRecent zero-hit prompts (nothing recalled; look for missing memories/keywords):")
        seen = set()
        shown = 0
        for q in reversed(zero_hit_queries):
            key = q["query"].lower()
            if key in seen:
                continue
            seen.add(key)
            print(f"- [{q['ts']}] {q['query']}")
            shown += 1
            if shown >= 20:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
