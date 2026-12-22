#!/usr/bin/env python3
"""Aggregate recall-feedback.jsonl for memory curation (/living-memory:dream or manual review).

Reads `<project-state-dir>/recall-feedback.jsonl` (written by the UserPromptSubmit hook,
action_recall.py and the SessionEnd reflect_bg assessor) and prints:
  * recall totals and zero-hit prompts (queries where nothing was recalled),
  * per-memory/skill counts of used / ignored / misleading judgements with suggestions,
  * a utility proxy: marginal (counterfactual) judgements essential|helpful|redundant|harmful,
    knowable_without_recall, shrinkage-smoothed used/marginal rates, and injected-token cost
    joined from recall-injections.jsonl,
  * stale/fresh split: a judgement is stale when the note was edited after the recall,
  * recent unique meaningful zero-hit queries.

Usage: recall_feedback_report.py [--days N] [--state-dir PATH] [--json]
       [--memory-dir PATH] [--project-root PATH]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from memory_core import clip, global_memory_dir, list_skills, read_memory_entries, slugify_project
from recall_text import STOPWORDS, clean_query_text, tokenize_query

OUTCOMES = ("used", "ignored", "misleading")
FRESHNESS = ("fresh", "stale", "unknown")
MARGINAL_VALUES = ("essential", "helpful", "redundant", "harmful")
MARGINAL_WEIGHTS = {"essential": 1.0, "helpful": 0.5, "redundant": 0.0, "harmful": -1.0}
# Empirical-Bayes shrinkage: pseudo-observations at the corpus prior mean, so a note with
# 1-2 judgements cannot dominate the ranking over a note with 8 judgements.
UTILITY_PRIOR_STRENGTH = 4.0
CHARS_PER_TOKEN = 4
# Fewer than two content terms (and no meaningful identifier) is a follow-up/screenshot
# fragment that the query analyzer itself cannot recall on; those are counted separately.
ZERO_HIT_MIN_TERMS = 2


def parse_args(argv: list[str]) -> dict:
    opts = {
        "days": None,
        "state_dir": None,
        "json": False,
        "memory_dir": None,
        "project_root": None,
    }
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--days" and i + 1 < len(argv):
            opts["days"] = float(argv[i + 1])
            i += 2
        elif a == "--state-dir" and i + 1 < len(argv):
            opts["state_dir"] = argv[i + 1]
            i += 2
        elif a == "--memory-dir" and i + 1 < len(argv):
            opts["memory_dir"] = argv[i + 1]
            i += 2
        elif a == "--project-root" and i + 1 < len(argv):
            opts["project_root"] = argv[i + 1]
            i += 2
        elif a == "--json":
            opts["json"] = True
            i += 1
        else:
            print(f"unknown argument: {a}", file=sys.stderr)
            raise SystemExit(2)
    return opts


def resolve_project_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    return Path(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())


def resolve_state_dir(explicit: str | None, project_root: Path) -> Path:
    if explicit:
        return Path(explicit)
    return Path.home() / ".claude" / "projects" / slugify_project(str(project_root)) / ".living-memory-state"


def resolve_memory_dir(explicit: str | None, project_root: Path) -> Path:
    if explicit:
        return Path(explicit)
    return Path.home() / ".claude" / "projects" / slugify_project(str(project_root)) / "memory"


def parse_ts(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except Exception:
        return None


def build_note_maps(project_root: Path, memory_dir: Path) -> tuple[dict, dict]:
    """Return (aliases, paths) keyed by (kind, lower_case_slug/name)."""
    aliases: dict[tuple[str, str], str] = {}
    paths: dict[tuple[str, str], Path] = {}

    def register(kind: str, slug, name, path) -> None:
        slug_l = str(slug or "").strip().lower()
        if not slug_l:
            return
        key = (kind, slug_l)
        aliases[key] = slug_l
        name_l = str(name or "").strip().lower()
        if name_l:
            aliases.setdefault((kind, name_l), slug_l)
        if path is not None:
            try:
                paths[key] = Path(path)
            except Exception:
                pass

    try:
        for e in read_memory_entries(memory_dir):
            register("memory", e.get("slug"), e.get("name"), e.get("path"))
    except Exception:
        pass
    try:
        gdir = global_memory_dir()
        if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
            for e in read_memory_entries(gdir):
                slug_l = str(e.get("slug") or "").strip().lower()
                if ("memory", slug_l) not in aliases and ("memory", slug_l) not in paths:
                    register("memory", e.get("slug"), e.get("name"), e.get("path"))
    except Exception:
        pass
    try:
        for s in list_skills(project_root):
            register("skill", s.get("slug"), s.get("name"), s.get("path"))
    except Exception:
        pass
    return aliases, paths


def canonical_slug(aliases: dict, kind: str, raw) -> str:
    low = str(raw or "").strip().lower()
    return aliases.get((kind, low), low)


def is_meaningful_query(query: str) -> bool:
    terms, identifiers = tokenize_query(query)
    if len(terms) >= ZERO_HIT_MIN_TERMS:
        return True
    for group in identifiers:
        for key in group:
            if key and key not in STOPWORDS:
                return True
    return False


def _query_hash(query: str) -> str:
    norm = " ".join(str(query or "").lower().split())
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()[:16]


def load_injection_records(state_dir: Path) -> list[dict]:
    p = state_dir / "recall-injections.jsonl"
    if not p.exists():
        return []
    out: list[dict] = []
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict) and rec.get("event") == "injection":
                out.append(rec)
    except Exception:
        pass
    return out


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _marginal_score(counts: dict) -> float | None:
    n = sum(int(v) for v in counts.values())
    if not n:
        return None
    val = sum(MARGINAL_WEIGHTS.get(k, 0.0) * int(v) for k, v in counts.items())
    return round(val / n, 4)


def _shrunk(value_sum: float, n: int, prior: float,
            strength: float = UTILITY_PRIOR_STRENGTH) -> float:
    return round((value_sum + strength * prior) / (n + strength), 4) if (n + strength) > 0 else prior


def _tokens(chars: int) -> int:
    return (int(chars) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN if chars else 0


def _pct(value) -> str:
    return f"{value * 100:.1f}%" if value is not None else "n/a"


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    opts = parse_args(argv)
    project_root = resolve_project_root(opts["project_root"])
    state_dir = resolve_state_dir(opts["state_dir"], project_root)
    memory_dir = resolve_memory_dir(opts["memory_dir"], project_root)
    path = state_dir / "recall-feedback.jsonl"
    if not path.exists():
        print(f"No recall feedback yet: {path}")
        return 0

    aliases, note_paths = build_note_maps(project_root, memory_dir)
    mtime_cache: dict[tuple[str, str], datetime | None] = {}

    def note_mtime(kind: str, slug: str) -> datetime | None:
        key = (kind, slug)
        if key in mtime_cache:
            return mtime_cache[key]
        val = None
        note_path = note_paths.get(key)
        if note_path is not None:
            try:
                val = datetime.fromtimestamp(note_path.stat().st_mtime)
            except Exception:
                val = None
        mtime_cache[key] = val
        return val

    cutoff = None
    if opts["days"]:
        cutoff = datetime.now() - timedelta(days=opts["days"])

    records: list[dict] = []
    bad_lines = 0
    skipped_eval = 0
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
            records.append(rec)

    # Latest recall time for each (session, source, query, kind, slug) hit.
    recall_times: dict[tuple, datetime] = {}
    for rec in records:
        if rec.get("event") != "recall" or rec.get("shadow"):
            continue
        ts = parse_ts(rec.get("ts"))
        if ts is None:
            continue
        source = str(rec.get("source") or "prompt")
        session = str(rec.get("session") or "")
        query = str(rec.get("query") or "")
        for h in rec.get("hits") or []:
            if not isinstance(h, dict):
                continue
            kind = str(h.get("kind") or "memory").strip().lower() or "memory"
            slug = canonical_slug(aliases, kind, h.get("slug") or h.get("name") or "")
            if not slug:
                continue
            key = (session, source, query, kind, slug)
            old = recall_times.get(key)
            if old is None or ts > old:
                recall_times[key] = ts

    # Latest judgement wins per (session, source, query, kind, slug): re-assessments
    # (`reassess: true`) and repeated extractor runs supersede earlier verdicts.
    latest_judgements: dict[tuple, tuple[int, dict]] = {}
    for idx, rec in enumerate(records):
        if rec.get("event") != "judgement":
            continue
        raw_slug = str(rec.get("slug") or "").strip()
        kind = str(rec.get("kind") or "memory").strip().lower() or "memory"
        canon = canonical_slug(aliases, kind, raw_slug) if raw_slug else ""
        key = (
            str(rec.get("session") or ""), str(rec.get("source") or "prompt"),
            str(rec.get("query") or ""), kind, canon or raw_slug.lower(),
        )
        prev = latest_judgements.get(key)
        if prev is None or idx > prev[0]:
            latest_judgements[key] = (idx, rec)

    # Injection journal index for cost attribution (rendered_chars / per-hit chars).
    journal_by_key: dict[tuple, list[dict]] = defaultdict(list)
    for jrec in load_injection_records(state_dir):
        lane = str(jrec.get("lane") or "prompt")
        trig = str(jrec.get("trigger") or lane)
        key = (str(jrec.get("session") or ""), lane, trig, str(jrec.get("query_hash") or ""))
        journal_by_key[key].append(jrec)

    def match_journal(rec: dict) -> dict | None:
        source = str(rec.get("source") or "prompt")
        trigger = str(rec.get("trigger") or source)
        cands = journal_by_key.get((
            str(rec.get("session") or ""), source, trigger,
            _query_hash(str(rec.get("query") or "")),
        ))
        if not cands:
            return None
        pool = [c for c in cands if not c.get("shadow")] or cands
        ets = parse_ts(rec.get("ts"))
        best = None
        best_delta = None
        for c in pool:
            jts = parse_ts(c.get("ts"))
            if ets and jts:
                d = abs((ets - jts).total_seconds())
                if best_delta is None or d <= best_delta:
                    best, best_delta = c, d
            elif best is None:
                best = c
        return best

    recall_events = 0
    zero_hit_queries: list[dict] = []
    zero_hit_total = 0
    zero_hit_trivial = 0
    per_slug: dict[str, dict] = defaultdict(lambda: {
        "kind": "",
        "recalled": 0,
        "semantic_recalled": 0,
        "used": 0,
        "ignored": 0,
        "misleading": 0,
        **{label: {o: 0 for o in OUTCOMES} for label in FRESHNESS},
        "marginal": {m: 0 for m in MARGINAL_VALUES},
        "knowable_true": 0,
        "knowable_false": 0,
        "injected_chars": 0,
        "cost_events": 0,
        "last_ts": "",
        "suggestions": Counter(),
        **{f"{label}_suggestions": Counter() for label in FRESHNESS},
        "evidence": [],
    })
    total_hits = 0
    semantic_hits = 0
    judgements = 0
    outcome_totals = {o: 0 for o in OUTCOMES}
    marginal_totals = {m: 0 for m in MARGINAL_VALUES}
    marginal_judged = 0
    knowable_true = 0
    knowable_false = 0
    fresh_utility = {
        "judgements": 0,
        "used": 0, "ignored": 0, "misleading": 0,
        "marginal": {m: 0 for m in MARGINAL_VALUES},
        "marginal_judged": 0,
        "knowable_true": 0, "knowable_false": 0,
    }
    cost_events = 0
    injected_chars = 0
    freshness_totals = {label: {"judgements": 0, **{o: 0 for o in OUTCOMES}} for label in FRESHNESS}
    by_source: dict[str, dict] = defaultdict(lambda: {
        "events": 0, "hits": 0, "semantic_hits": 0, "zero_hit": 0, "shadow": 0,
        "judged": 0, "used": 0, "ignored": 0, "misleading": 0,
        "marginal": {m: 0 for m in MARGINAL_VALUES},
        "marginal_judged": 0,
        "injected_chars": 0, "cost_events": 0,
    })
    triggers: Counter = Counter()
    judgements_by_source: dict[str, Counter] = defaultdict(Counter)

    for rec in records:
        if rec.get("event") != "recall":
            continue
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
                zero_hit_total += 1
                raw_query = str(rec.get("query") or "")
                if is_meaningful_query(raw_query):
                    cleaned = " ".join(clean_query_text(raw_query).split())
                    zero_hit_queries.append({
                        "ts": str(rec.get("ts") or ""),
                        "query": clip(cleaned or raw_query, 200),
                    })
                else:
                    zero_hit_trivial += 1
            continue
        jrec = match_journal(rec)
        hit_chars: dict[tuple[str, str], int] = {}
        if jrec is not None:
            cost_events += 1
            by_source[source]["cost_events"] += 1
            try:
                event_chars = int(jrec.get("rendered_chars") or 0)
            except (TypeError, ValueError):
                event_chars = 0
            injected_chars += event_chars
            by_source[source]["injected_chars"] += event_chars
            for jh in jrec.get("hits") or []:
                if not isinstance(jh, dict):
                    continue
                jkind = str(jh.get("kind") or "memory").strip().lower() or "memory"
                jslug = str(jh.get("slug") or jh.get("name") or "").strip().lower()
                try:
                    ch = int(jh.get("chars") or 0)
                except (TypeError, ValueError):
                    ch = 0
                hit_chars[(jkind, jslug)] = hit_chars.get((jkind, jslug), 0) + ch
        for h in hits:
            if not isinstance(h, dict):
                continue
            raw_slug = str(h.get("slug") or h.get("name") or "").strip()
            if not raw_slug:
                continue
            kind = str(h.get("kind") or "memory").strip().lower() or "memory"
            slug_key = canonical_slug(aliases, kind, raw_slug) or raw_slug.lower()
            item = per_slug[slug_key]
            item["kind"] = item["kind"] or str(h.get("kind") or "")
            item["recalled"] += 1
            item["last_ts"] = max(item["last_ts"], str(rec.get("ts") or ""))
            total_hits += 1
            by_source[source]["hits"] += 1
            if h.get("semantic"):
                item["semantic_recalled"] += 1
                semantic_hits += 1
                by_source[source]["semantic_hits"] += 1
            if jrec is not None:
                ch = hit_chars.get((kind, raw_slug.lower()))
                if ch is None:
                    ch = hit_chars.get((kind, slug_key))
                if ch is not None:
                    item["injected_chars"] += ch
                    item["cost_events"] += 1

    for _idx, rec in sorted(latest_judgements.values(), key=lambda x: x[0]):
        source = str(rec.get("source") or "prompt")
        outcome = str(rec.get("outcome") or "").strip().lower()
        raw_slug = str(rec.get("slug") or "").strip()
        kind = str(rec.get("kind") or "memory").strip().lower() or "memory"
        canon = canonical_slug(aliases, kind, raw_slug) if raw_slug else ""
        slug_key = canon or raw_slug.lower()
        judgements += 1
        if outcome in OUTCOMES:
            outcome_totals[outcome] += 1
        key = (str(rec.get("session") or ""), source, str(rec.get("query") or ""), kind, canon)
        recall_ts = recall_times.get(key)
        mtime = note_mtime(kind, canon) if canon else None
        if recall_ts is None or mtime is None:
            freshness = "unknown"
        elif recall_ts < mtime:
            freshness = "stale"
        else:
            freshness = "fresh"
        freshness_totals[freshness]["judgements"] += 1
        sd = by_source[source]
        if outcome in OUTCOMES:
            freshness_totals[freshness][outcome] += 1
            judgements_by_source[source][outcome] += 1
            sd["judged"] += 1
            sd[outcome] += 1
        if freshness == "fresh":
            fresh_utility["judgements"] += 1
            if outcome in OUTCOMES:
                fresh_utility[outcome] += 1
        marginal = str(rec.get("marginal") or "").strip().lower()
        if marginal in MARGINAL_WEIGHTS:
            marginal_totals[marginal] += 1
            marginal_judged += 1
            sd["marginal"][marginal] += 1
            sd["marginal_judged"] += 1
            if freshness == "fresh":
                fresh_utility["marginal"][marginal] += 1
                fresh_utility["marginal_judged"] += 1
        knowable = rec.get("knowable_without_recall")
        if isinstance(knowable, bool):
            if knowable:
                knowable_true += 1
                if freshness == "fresh":
                    fresh_utility["knowable_true"] += 1
            else:
                knowable_false += 1
                if freshness == "fresh":
                    fresh_utility["knowable_false"] += 1
        if not raw_slug:
            continue
        item = per_slug[slug_key]
        item["kind"] = str(rec.get("kind") or item["kind"] or "")
        if outcome in OUTCOMES:
            item[outcome] += 1
            item[freshness][outcome] += 1
        if marginal in MARGINAL_WEIGHTS:
            item["marginal"][marginal] += 1
        if isinstance(knowable, bool):
            item["knowable_true" if knowable else "knowable_false"] += 1
        item["last_ts"] = max(item["last_ts"], str(rec.get("ts") or ""))
        suggestion = clip(str(rec.get("suggestion") or ""), 240)
        if suggestion:
            item["suggestions"][suggestion] += 1
            item[f"{freshness}_suggestions"][suggestion] += 1
        if outcome == "misleading":
            ev = clip(str(rec.get("evidence") or ""), 300)
            if ev:
                item["evidence"].append(ev)

    # ---- utility proxy: rates, empirical-Bayes shrinkage, cost -------------------
    judged_total = sum(outcome_totals.values())
    prior_used_rate = round(outcome_totals["used"] / judged_total, 4) if judged_total else 0.5
    raw_prior_marginal = _marginal_score(marginal_totals)
    prior_marginal_score = raw_prior_marginal if raw_prior_marginal is not None else 0.0
    knowable_total = knowable_true + knowable_false

    def finalize_slug(d: dict) -> None:
        judged = d["used"] + d["ignored"] + d["misleading"]
        d["judged"] = judged
        d["used_rate"] = _rate(d["used"], judged)
        d["shrunk_used_rate"] = _shrunk(d["used"], judged, prior_used_rate)
        m_counts = d["marginal"]
        m_n = sum(m_counts.values())
        d["marginal_judged"] = m_n
        d["marginal_score"] = _marginal_score(m_counts)
        if m_n:
            m_sum = sum(MARGINAL_WEIGHTS[k] * v for k, v in m_counts.items())
            d["shrunk_marginal_score"] = _shrunk(m_sum, m_n, prior_marginal_score)
        else:
            d["shrunk_marginal_score"] = None
        d["essential_rate"] = _rate(m_counts["essential"], m_n)
        d["redundant_rate"] = _rate(m_counts["redundant"], m_n)
        d["tokens_est"] = _tokens(d["injected_chars"])
        d["tokens_per_used_hit"] = (
            round(d["tokens_est"] / d["used"], 1) if d["used"] and d["cost_events"] else None
        )
        d["tokens_per_essential_hit"] = (
            round(d["tokens_est"] / m_counts["essential"], 1)
            if m_counts["essential"] and d["cost_events"] else None
        )
        fresh_judged = sum(d["fresh"].values())
        d["fresh_judged"] = fresh_judged
        d["used_rate_fresh"] = _rate(d["fresh"]["used"], fresh_judged)

    for d in per_slug.values():
        finalize_slug(d)

    for sd in by_source.values():
        judged = sd["judged"]
        sd["used_rate"] = _rate(sd["used"], judged)
        sd["shrunk_used_rate"] = _shrunk(sd["used"], judged, prior_used_rate) if judged else None
        m_n = sd["marginal_judged"]
        sd["marginal_score"] = _marginal_score(sd["marginal"]) if m_n else None
        if m_n:
            m_sum = sum(MARGINAL_WEIGHTS[k] * v for k, v in sd["marginal"].items())
            sd["shrunk_marginal_score"] = _shrunk(m_sum, m_n, prior_marginal_score)
        else:
            sd["shrunk_marginal_score"] = None
        sd["essential_rate"] = _rate(sd["marginal"]["essential"], m_n)
        sd["redundant_rate"] = _rate(sd["marginal"]["redundant"], m_n)
        sd["tokens_est"] = _tokens(sd["injected_chars"])
        sd["tokens_per_used_hit"] = (
            round(sd["tokens_est"] / sd["used"], 1) if sd["used"] and sd["cost_events"] else None
        )

    fresh_judged = sum(fresh_utility[o] for o in OUTCOMES)
    fresh_utility["judged"] = fresh_judged
    fresh_utility["used_rate"] = _rate(fresh_utility["used"], fresh_judged)
    fresh_utility["marginal_score"] = (
        _marginal_score(fresh_utility["marginal"]) if fresh_utility["marginal_judged"] else None
    )
    fresh_utility["essential_rate"] = _rate(
        fresh_utility["marginal"]["essential"], fresh_utility["marginal_judged"]
    )
    fresh_utility["knowable_without_recall"] = {
        "true": fresh_utility["knowable_true"],
        "false": fresh_utility["knowable_false"],
        "true_rate": _rate(
            fresh_utility["knowable_true"], fresh_utility["knowable_true"] + fresh_utility["knowable_false"]
        ),
    }

    tokens_est = _tokens(injected_chars)
    utility = {
        "used_rate": _rate(outcome_totals["used"], judged_total),
        "misleading_rate": _rate(outcome_totals["misleading"], judged_total),
        "marginal": dict(marginal_totals),
        "marginal_judged": marginal_judged,
        "marginal_score": raw_prior_marginal,
        "essential_rate": _rate(marginal_totals["essential"], marginal_judged),
        "redundant_rate": _rate(marginal_totals["redundant"], marginal_judged),
        "knowable_without_recall": {
            "true": knowable_true,
            "false": knowable_false,
            "true_rate": _rate(knowable_true, knowable_total),
        },
        "prior_used_rate": prior_used_rate,
        "prior_marginal_score": round(prior_marginal_score, 4),
        "prior_strength": UTILITY_PRIOR_STRENGTH,
        "fresh": fresh_utility,
        "cost": {
            "journal_file": str(state_dir / "recall-injections.jsonl"),
            "matched_events": cost_events,
            "injected_chars": injected_chars,
            "tokens_est": tokens_est,
            "chars_per_token": CHARS_PER_TOKEN,
            "tokens_per_used_hit": (
                round(tokens_est / outcome_totals["used"], 1)
                if outcome_totals["used"] and cost_events else None
            ),
            "tokens_per_essential_hit": (
                round(tokens_est / marginal_totals["essential"], 1)
                if marginal_totals["essential"] and cost_events else None
            ),
        },
    }

    def slug_sort_key(kv):
        d = kv[1]
        fresh_weight = d["fresh"]["ignored"] + d["fresh"]["misleading"] * 2
        all_weight = d["ignored"] + d["misleading"] * 2
        return (fresh_weight, all_weight, d["recalled"])

    report = {
        "file": str(path),
        "recall_events": recall_events,
        "total_hits": total_hits,
        "semantic_hits": semantic_hits,
        "judgements": judgements,
        "judgements_fresh": freshness_totals["fresh"]["judgements"],
        "judgements_stale": freshness_totals["stale"]["judgements"],
        "judgements_unknown": freshness_totals["unknown"]["judgements"],
        "judgements_freshness": freshness_totals,
        "marginal": dict(marginal_totals),
        "marginal_judged": marginal_judged,
        "utility": utility,
        "zero_hit_count": len(zero_hit_queries),
        "zero_hit_total": zero_hit_total,
        "zero_hit_trivial": zero_hit_trivial,
        "bad_lines": bad_lines,
        "skipped_eval": skipped_eval,
        "by_source": {k: v for k, v in by_source.items()},
        "triggers": dict(triggers),
        "judgements_by_source": {k: dict(v) for k, v in judgements_by_source.items()},
        "slugs": {
            slug: {
                "kind": d["kind"],
                "recalled": d["recalled"],
                "semantic_recalled": d["semantic_recalled"],
                "judged": d["judged"],
                "used": d["used"],
                "ignored": d["ignored"],
                "misleading": d["misleading"],
                "used_rate": d["used_rate"],
                "shrunk_used_rate": d["shrunk_used_rate"],
                "fresh_judged": d["fresh_judged"],
                "used_rate_fresh": d["used_rate_fresh"],
                "marginal": d["marginal"],
                "marginal_judged": d["marginal_judged"],
                "marginal_score": d["marginal_score"],
                "shrunk_marginal_score": d["shrunk_marginal_score"],
                "essential_rate": d["essential_rate"],
                "redundant_rate": d["redundant_rate"],
                "knowable_true": d["knowable_true"],
                "knowable_false": d["knowable_false"],
                "injected_chars": d["injected_chars"],
                "cost_events": d["cost_events"],
                "tokens_est": d["tokens_est"],
                "tokens_per_used_hit": d["tokens_per_used_hit"],
                "tokens_per_essential_hit": d["tokens_per_essential_hit"],
                "fresh": d["fresh"],
                "stale": d["stale"],
                "unknown": d["unknown"],
                "last_ts": d["last_ts"],
                "suggestions": d["suggestions"].most_common(5),
                "fresh_suggestions": d["fresh_suggestions"].most_common(5),
                "stale_suggestions": d["stale_suggestions"].most_common(5),
                "unknown_suggestions": d["unknown_suggestions"].most_common(5),
                "misleading_evidence": d["evidence"][-3:],
            }
            for slug, d in sorted(per_slug.items(), key=slug_sort_key, reverse=True)
        },
        "zero_hit_queries": zero_hit_queries[-30:],
    }
    if opts["json"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    fresh_n = freshness_totals["fresh"]["judgements"]
    stale_n = freshness_totals["stale"]["judgements"]
    unknown_n = freshness_totals["unknown"]["judgements"]
    zero_hit_note = f"zero-hit prompts={len(zero_hit_queries)}"
    if zero_hit_total != len(zero_hit_queries):
        zero_hit_note += f" (of {zero_hit_total}; trivial filtered={zero_hit_trivial})"
    print(f"Recall feedback report: {path}")
    print(
        f"recall events={recall_events}, recalled entries={total_hits}, "
        f"semantic entries={semantic_hits}, judgements={judgements} "
        f"(fresh={fresh_n}, stale={stale_n}, unknown={unknown_n}), "
        f"{zero_hit_note}" + (f", unreadable lines={bad_lines}" if bad_lines else "")
        + (f", skipped eval records={skipped_eval}" if skipped_eval else "")
    )
    if by_source:
        parts = []
        for src, d in sorted(by_source.items()):
            parts.append(
                f"{src}: events={d['events']} hits={d['hits']}"
                + (f" semantic={d['semantic_hits']}" if d.get("semantic_hits") else "")
                + f" zero_hit={d['zero_hit']}"
                + (f" shadow={d['shadow']}" if d.get("shadow") else "")
            )
        print("by source: " + "; ".join(parts))
    if triggers:
        print("triggers: " + ", ".join(f"{k}={v}" for k, v in sorted(triggers.items())))

    if judgements:
        cost = utility["cost"]
        print("")
        print(
            f"Utility proxy: judged={judged_total} used={outcome_totals['used']} ignored={outcome_totals['ignored']} "
            f"misleading={outcome_totals['misleading']} used_rate={_pct(utility['used_rate'])}"
        )
        if marginal_judged:
            m_parts = " ".join(f"{k}={marginal_totals[k]}" for k in MARGINAL_VALUES if marginal_totals[k])
            print(
                f"  marginal (n={marginal_judged}, weights essential=+1 helpful=+0.5 redundant=0 harmful=-1): "
                f"{m_parts} -> score={utility['marginal_score']:.2f} "
                f"essential_rate={_pct(utility['essential_rate'])}"
            )
        else:
            print("  marginal: not assessed yet (run scripts/recall_reassess.py on historical sessions)")
        if knowable_total:
            print(
                f"  knowable_without_recall: true={knowable_true} false={knowable_false} "
                f"({_pct(utility['knowable_without_recall']['true_rate'])} already knowable)"
            )
        fu = fresh_utility
        fu_note = (
            f"  fresh only: judged={fu['judged']} used_rate={_pct(fu.get('used_rate'))}"
            + (
                f" marginal_score={fu['marginal_score']:.2f} essential_rate={_pct(fu.get('essential_rate'))}"
                if fu.get("marginal_score") is not None else ""
            )
        )
        print(fu_note)
        print(
            f"  cost: matched injections={cost['matched_events']} injected_chars={cost['injected_chars']} "
            f"(~{cost['tokens_est']} tok); tokens/used="
            + (str(cost["tokens_per_used_hit"]) if cost["tokens_per_used_hit"] is not None else "n/a")
            + (f" tokens/essential={cost['tokens_per_essential_hit']}"
               if cost["tokens_per_essential_hit"] is not None else "")
        )
        src_parts = []
        for src, d in sorted(by_source.items()):
            if not d.get("judged") and not d.get("cost_events"):
                continue
            part = (
                f"{src}: judged={d['judged']} used={d['used']} ignored={d['ignored']} "
                f"misleading={d['misleading']} used_rate={_pct(d.get('used_rate'))} "
                f"shrunk={_pct(d.get('shrunk_used_rate'))}"
            )
            if d.get("marginal_score") is not None:
                part += (
                    f" marginal_score={d['marginal_score']:.2f} essential={_pct(d.get('essential_rate'))}"
                )
            if d.get("tokens_per_used_hit") is not None:
                part += f" tokens/used={d['tokens_per_used_hit']}"
            src_parts.append(part)
        if src_parts:
            print("  by source: " + " | ".join(src_parts))

    if report["slugs"]:
        print("\nPer memory/skill (sorted by fresh ignored/misleading weight; freshness = used/ignored/misleading):")
        for slug, d in list(report["slugs"].items())[:50]:
            outcomes = f"used={d['used']} ignored={d['ignored']} misleading={d['misleading']}"
            semantic = f" semantic={d['semantic_recalled']}" if d["semantic_recalled"] else ""
            fresh_parts = []
            for label in FRESHNESS:
                x = d[label]
                if x["used"] or x["ignored"] or x["misleading"]:
                    fresh_parts.append(f"{label}={x['used']}/{x['ignored']}/{x['misleading']}")
            freshness = f" [{' '.join(fresh_parts)}]" if fresh_parts else ""
            print(f"- {slug} [{d['kind'] or '?'}]: recalled={d['recalled']}{semantic} "
                  f"{outcomes}{freshness} last={d['last_ts']}")
            extra = []
            if d.get("used_rate") is not None:
                extra.append(f"used_rate={_pct(d['used_rate'])} shrunk={_pct(d['shrunk_used_rate'])}")
            if d.get("fresh_judged"):
                extra.append(f"fresh_used_rate={_pct(d['used_rate_fresh'])}")
            if d.get("marginal_judged"):
                m = d["marginal"]
                extra.append(
                    f"marginal=essential:{m['essential']}/helpful:{m['helpful']}/"
                    f"redundant:{m['redundant']}/harmful:{m['harmful']}"
                )
                if d.get("marginal_score") is not None:
                    extra.append(f"marginal_score={d['marginal_score']:.2f} shrunk={d['shrunk_marginal_score']:.2f}")
                if d.get("essential_rate") is not None:
                    extra.append(f"essential_rate={_pct(d['essential_rate'])}")
            if d.get("tokens_per_used_hit") is not None:
                extra.append(f"tokens/used={d['tokens_per_used_hit']}")
            if extra:
                print("    " + ", ".join(extra))
            for suggestion, n in d["fresh_suggestions"]:
                suffix = f" (x{n})" if n > 1 else ""
                print(f"    suggestion: {suggestion}{suffix}")
            for suggestion, n in d["unknown_suggestions"]:
                suffix = f" (x{n})" if n > 1 else ""
                print(f"    suggestion (unverified): {suggestion}{suffix}")
            for ev in d["misleading_evidence"]:
                print(f"    misleading evidence: {ev}")
    else:
        print("\nNo recalled entries logged yet.")

    if zero_hit_queries:
        print("\nRecent zero-hit prompts (meaningful queries only; nothing recalled):")
        seen = set()
        shown = 0
        for q in reversed(zero_hit_queries):
            key = " ".join(q["query"].lower().split())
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
