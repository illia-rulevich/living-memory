"""Audit layer: memory hygiene, MEMORY.md curation, extractor JSON parsing."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from recall_text import tokenize_doc

from .config import *
from .store import *
from .recall import *

# --------------------------------------------------------------------------
# memory audit (used by /living-memory:dream)

def _parse_date(value) -> datetime | None:
    s = str(value or "").strip().strip("'\"")
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d")
    except Exception:
        return None


def _feedback_stats(state_dir: Path) -> dict[str, dict]:
    """Aggregate recall-feedback.jsonl into per-slug recall/judgement counts.

    Judgements are deduplicated by (session, source, query, kind, slug); when the same
    entry was judged several times (e.g. a reassessment), the latest record wins.
    """
    stats: dict[str, dict] = {}
    fp = Path(state_dir) / RECALL_FEEDBACK_FILENAME
    if not fp.exists():
        return stats
    try:
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return stats
    latest: dict[tuple, tuple[int, dict]] = {}
    for idx, line in enumerate(lines):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("event") == "recall" and not rec.get("shadow"):
            for h in rec.get("hits") or []:
                if isinstance(h, dict):
                    slug = str(h.get("slug") or "").strip().lower()
                    if slug:
                        d = stats.setdefault(slug, {"recalled": 0, "used": 0, "ignored": 0, "misleading": 0})
                        d["recalled"] += 1
        elif rec.get("event") == "judgement":
            slug = str(rec.get("slug") or "").strip().lower()
            outcome = str(rec.get("outcome") or "").strip().lower()
            if not slug or outcome not in RECALL_OUTCOMES:
                continue
            key = (
                str(rec.get("session") or ""), str(rec.get("source") or "prompt"),
                str(rec.get("query") or ""), str(rec.get("kind") or "memory").strip().lower(), slug,
            )
            prev = latest.get(key)
            if prev is None or idx > prev[0]:
                latest[key] = (idx, rec)
    for _idx, rec in latest.values():
        slug = str(rec.get("slug") or "").strip().lower()
        outcome = str(rec.get("outcome") or "").strip().lower()
        if slug and outcome in RECALL_OUTCOMES:
            d = stats.setdefault(slug, {"recalled": 0, "used": 0, "ignored": 0, "misleading": 0})
            d[outcome] += 1
    return stats


def audit_memory(memory_dir: Path, state_dir: Path | None = None, global_dir: Path | None = None,
                 review_days: int = 90) -> dict:
    """Hygiene report for /dream: expired/stale notes, never-used recalls, near-duplicates, broken links."""
    entries = read_memory_entries(memory_dir)
    seen = {e["slug"] for e in entries}
    gdir = Path(global_dir) if global_dir is not None else global_memory_dir()
    if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
        for ge in read_memory_entries(gdir):
            if ge["slug"] not in seen:
                ge["scope"] = "global"
                entries.append(ge)
    today = datetime.now()
    expired: list[dict] = []
    stale: list[dict] = []
    for e in entries:
        exp = _parse_date(e.get("expires"))
        if exp and exp < today:
            expired.append({"slug": e["slug"], "expires": exp.strftime("%Y-%m-%d")})
            continue
        ver = _parse_date(e.get("verified"))
        if ver and (today - ver).days > review_days:
            stale.append({"slug": e["slug"], "verified": ver.strftime("%Y-%m-%d"),
                          "days": (today - ver).days})

    tokens: dict[str, set[str]] = {}
    for e in entries:
        toks = set(tokenize_doc((e.get("description") or "") + "\n" + (e.get("body") or "")))
        if len(toks) >= 8:
            tokens[e["slug"]] = toks
    near_dups: list[dict] = []
    slugs_sorted = sorted(tokens)
    for i, a in enumerate(slugs_sorted):
        ta = tokens[a]
        for b in slugs_sorted[i + 1:]:
            tb = tokens[b]
            inter = len(ta & tb)
            if inter < 6:
                continue
            jac = inter / len(ta | tb)
            if jac >= 0.5:
                near_dups.append({"a": a, "b": b, "jaccard": round(jac, 3)})
    near_dups.sort(key=lambda d: d["jaccard"], reverse=True)

    all_slugs = {e["slug"] for e in entries}
    broken: list[dict] = []
    for e in entries:
        for link in extract_links(e.get("body") or ""):
            if link not in all_slugs:
                broken.append({"slug": e["slug"], "link": link})

    idx_path = Path(memory_dir) / "MEMORY.md"
    idx_lines = 0
    if idx_path.exists():
        try:
            idx_lines = sum(1 for ln in idx_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
        except Exception:
            idx_lines = 0

    stats = _feedback_stats(state_dir) if state_dir is not None else {}
    unused: list[dict] = []
    for e in entries:
        st = stats.get(e["slug"].lower())
        if not st:
            continue
        if st["recalled"] >= 3 and st["used"] == 0:
            unused.append({"slug": e["slug"], "recalled": st["recalled"],
                           "ignored": st["ignored"], "misleading": st["misleading"]})
    unused.sort(key=lambda d: (-d["ignored"] - 2 * d["misleading"], -d["recalled"]))
    return {
        "total": len(entries),
        "index_lines": idx_lines,
        "expired": expired,
        "stale": stale,
        "unused": unused,
        "near_duplicates": near_dups[:12],
        "broken_links": broken,
    }


def format_audit(report: dict) -> str:
    lines = [f"Memory audit: {report['total']} notes (MEMORY.md lines: {report.get('index_lines', 0)})"]
    if report.get("index_lines", 0) > 200:
        lines.append("MEMORY.md is longer than ~200 lines: Claude Code only injects the first ~200 at session start."
                     " Curate it into a hot list (important/recent notes; the rest stays reachable via recall/search).")
    if report["expired"]:
        lines.append("Expired (expires: date passed — re-verify or delete):")
        for it in report["expired"]:
            lines.append(f"  - {it['slug']} (expired {it['expires']})")
    if report["stale"]:
        lines.append("Stale (verified: older than review window — re-verify):")
        for it in report["stale"]:
            lines.append(f"  - {it['slug']} (verified {it['verified']}, {it['days']} days ago)")
    if report["unused"]:
        lines.append("Recalled repeatedly but never used (tighten description or merge/remove):")
        for it in report["unused"]:
            lines.append(f"  - {it['slug']}: recalled={it['recalled']} ignored={it['ignored']} misleading={it['misleading']}")
    if report["near_duplicates"]:
        lines.append("Near-duplicates (consider merging; update MEMORY.md and [[links]]):")
        for it in report["near_duplicates"]:
            lines.append(f"  - {it['a']} <-> {it['b']} (jaccard {it['jaccard']})")
    if report["broken_links"]:
        lines.append("Broken [[links]] (target memory does not exist):")
        for it in report["broken_links"]:
            lines.append(f"  - {it['slug']} -> [[{it['link']}]]")
    if len(lines) == 1:
        lines.append("Nothing to flag.")
    return "\n".join(lines)


INDEX_LINK_RE = re.compile(r"^\s*[-*]\s*\[([^\]]+)\]\(([^)#]+\.md)\)\s*(?:[—–-]{1,2}\s*)?(.*)$")


def _index_line_for(e: dict, existing: dict[str, str]) -> str:
    if e["slug"] in existing:
        return existing[e["slug"]]
    name = str(e.get("name") or e["slug"])
    title = name if name != e["slug"] else e["slug"].replace("-", " ")
    desc = " ".join(str(e.get("description") or "").split())[:140]
    return f"- [{title[:80]}]({e['slug']}.md) — {desc}"


def curate_index(memory_dir: Path, state_dir: Path | None = None, top_n: int = 150,
                 dry_run: bool = False) -> dict:
    """Rebuild MEMORY.md as a usage-ranked hot list of at most top_n notes.

    Claude Code injects MEMORY.md at session start but caps it at ~200 lines, so this
    keeps the most useful/recent notes in it and moves the full list to the dotfile
    `.index-full.md` (not loaded natively and skipped by the memory reader).
    Existing index lines are preserved verbatim; non-index lines (headings, prose,
    links to files outside the memory dir) stay in place at the top. Ranking key:
    pinned (`pin_index: true` or `ref-*` slug) first, then
    used*3 + recalled - ignored*2 - misleading*4, then file mtime.
    """
    entries = read_memory_entries(memory_dir)
    by_slug = {e["slug"]: e for e in entries}
    stats = _feedback_stats(state_dir) if state_dir is not None else {}
    idx_path = Path(memory_dir) / "MEMORY.md"
    old_text = idx_path.read_text(encoding="utf-8", errors="replace") if idx_path.exists() else ""
    existing: dict[str, str] = {}
    keep: list[str] = []
    for ln in old_text.splitlines():
        m = INDEX_LINK_RE.match(ln)
        if m:
            target = m.group(2).strip()
            slug = target[:-3] if target.endswith(".md") else target
            if slug in by_slug:
                existing.setdefault(slug, ln)
                continue
        keep.append(ln)
    while keep and not keep[-1].strip():
        keep.pop()
    before_lines = sum(1 for ln in old_text.splitlines() if ln.strip())

    def score(e: dict) -> tuple:
        slug = e["slug"]
        st = stats.get(slug.lower()) or {}
        val = (int(st.get("used", 0)) * 3 + int(st.get("recalled", 0))
               - int(st.get("ignored", 0)) * 2 - int(st.get("misleading", 0)) * 4)
        pinned = bool(e.get("pin_index")) or slug.lower().startswith("ref-")
        return (1 if pinned else 0, val, int(e.get("mtime_ns") or 0))

    ranked = sorted(entries, key=score, reverse=True)
    top_n = max(0, int(top_n))
    hot = ranked[:top_n]
    overflow = ranked[top_n:]
    hot_lines = [_index_line_for(e, existing) for e in hot]
    overflow_lines = [_index_line_for(e, existing) for e in overflow]

    new_lines = (list(keep) + [""] if keep else []) + hot_lines
    new_text = ("\n".join(new_lines).rstrip() + "\n") if new_lines else ""
    full_lines = (list(keep) + [""] if keep else []) + hot_lines + overflow_lines
    full_text = ("\n".join(full_lines).rstrip() + "\n") if full_lines else ""

    changed = new_text != old_text
    if not dry_run:
        idx_path.write_text(new_text, encoding="utf-8", newline="\n")
        (Path(memory_dir) / ".index-full.md").write_text(full_text, encoding="utf-8", newline="\n")
    return {
        "total_entries": len(entries),
        "top_n": top_n,
        "hot": [e["slug"] for e in hot],
        "overflow": [e["slug"] for e in overflow],
        "index_lines_before": before_lines,
        "index_lines_after": len(hot_lines),
        "changed": changed,
        "dry_run": dry_run,
        "top_scores": [
            {"slug": e["slug"], "used": int((stats.get(e["slug"].lower()) or {}).get("used", 0)),
             "recalled": int((stats.get(e["slug"].lower()) or {}).get("recalled", 0)),
             "ignored": int((stats.get(e["slug"].lower()) or {}).get("ignored", 0)),
             "misleading": int((stats.get(e["slug"].lower()) or {}).get("misleading", 0))}
            for e in hot[:20]
        ],
    }


def format_curate(report: dict) -> str:
    lines = [
        f"MEMORY.md curation: entries={report['total_entries']} top_n={report['top_n']} "
        f"hot={len(report['hot'])} overflow={len(report['overflow'])} "
        f"lines {report['index_lines_before']} -> {report['index_lines_after']}"
        + (" (dry run)" if report["dry_run"] else "")
    ]
    if report["hot"]:
        lines.append("Hot list (usage-ranked, pinned first):")
        for it in report["top_scores"][:15]:
            lines.append(
                f"  - {it['slug']}: used={it['used']} recalled={it['recalled']} "
                f"ignored={it['ignored']} misleading={it['misleading']}"
            )
    if report["overflow"]:
        lines.append(f"Moved to .index-full.md (still searchable via recall): {', '.join(report['overflow'][:20])}"
                     + (" ..." if len(report["overflow"]) > 20 else ""))
    return "\n".join(lines)


def extract_json(text: str) -> dict | None:
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None

