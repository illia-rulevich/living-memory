#!/usr/bin/env python3
"""Search past Claude Code and OmO agent sessions by keywords/phrases.

Sources:
  * Claude Code: ~/.claude/projects/<project-slug>/**/*.jsonl
  * OmO/opencode agent sessions: ~/.omo/agent/sessions/<--project-slug-->/*.jsonl
  * optional legacy ~/.claude/transcripts/*.jsonl (tool logs, --legacy)

By default only the current project's sessions are scanned; pass --all-projects
to search every project. Default matching is AND across terms; quote phrases
with double quotes; pass --any for OR semantics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

TERM_RE = re.compile(r'"([^"]+)"|(\S+)')


def parse_terms(query: str) -> list[str]:
    terms: list[str] = []
    for m in TERM_RE.finditer(query):
        raw = (m.group(1) or m.group(2) or "").strip().lower()
        if raw:
            terms.append(raw)
    return terms


def slugify(path: str | Path) -> str:
    # Same rule as Claude Code's project directory name: every non-alphanumeric char -> "-"
    return re.sub(r"[^A-Za-z0-9]", "-", str(Path(path).resolve()))


def make_snippet(text: str, terms: list[str], context: int) -> str:
    lower = text.lower()
    positions = [lower.find(t) for t in terms if lower.find(t) >= 0]
    pos = min(positions) if positions else 0
    longest = max((len(t) for t in terms), default=0)
    start = max(0, pos - context)
    end = min(len(text), pos + context + longest)
    if start > 0:
        sp = text.find(" ", start, min(start + 60, len(text)))
        if sp != -1:
            start = sp + 1
    if end < len(text):
        sp = text.rfind(" ", start, end)
        if sp > start + context * 0.6:
            end = sp
    snippet = " ".join(text[start:end].split())
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return prefix + snippet + suffix


def blocks_text(content, include_tools: bool) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for b in content:
        if not isinstance(b, dict):
            continue
        typ = b.get("type")
        if typ == "text":
            parts.append(str(b.get("text") or ""))
        elif typ == "thinking":
            continue
        elif include_tools and typ in ("tool_use", "toolCall"):
            name = b.get("name") or b.get("toolName") or ""
            inp = b.get("input") if "input" in b else b.get("args")
            try:
                dump = json.dumps(inp, ensure_ascii=False)
            except Exception:
                dump = str(inp)
            parts.append(f"[tool {name}] {dump[:4000]}")
        elif include_tools and typ == "tool_result":
            inner = b.get("content")
            if isinstance(inner, str):
                parts.append(inner[:4000])
            elif isinstance(inner, list):
                parts.append(blocks_text(inner, False)[:4000])
    return "\n".join(p for p in parts if p.strip())


def is_noise_text(text: str) -> bool:
    t = text.lstrip()
    return t.startswith((
        "<local-command", "<command-name>", "<system-reminder>", "<ide_opened_file>",
        "<environment_context>", "<omo-senpi-task>",
    ))


def iter_events(obj: dict, source: str, include_tools: bool):
    """Yield (role, text, timestamp) for searchable messages in one JSONL record."""
    if source == "cc":
        if obj.get("isSidechain") or obj.get("isMeta"):
            return
        typ = obj.get("type")
        if typ not in ("user", "assistant"):
            return
        msg = obj.get("message") or {}
        if not isinstance(msg, dict):
            return
        role = str(msg.get("role") or typ)
        text = blocks_text(msg.get("content"), include_tools)
        if not text.strip() or is_noise_text(text):
            return
        ts = str(obj.get("timestamp") or msg.get("timestamp") or "")
        yield role, text, ts

    elif source == "omo":
        if obj.get("type") != "message":
            return
        msg = obj.get("message") or {}
        if not isinstance(msg, dict):
            return
        role = str(msg.get("role") or "")
        if role not in ("user", "assistant"):
            return
        text = blocks_text(msg.get("content"), include_tools)
        if not text.strip() or is_noise_text(text):
            return
        ts = str(obj.get("timestamp") or "")
        yield role, text, ts

    elif source == "legacy":
        typ = obj.get("type")
        parts = []
        if include_tools:
            for k in ("tool_input", "tool_output"):
                if k in obj:
                    try:
                        parts.append(json.dumps(obj[k], ensure_ascii=False))
                    except Exception:
                        parts.append(str(obj[k]))
        else:
            return
        text = "\n".join(parts)
        if not text.strip():
            return
        ts = str(obj.get("timestamp") or "")
        yield str(typ or "tool"), text, ts


def session_meta(obj: dict, source: str, meta: dict) -> None:
    if source == "cc":
        if obj.get("sessionId") and not meta.get("session_id"):
            meta["session_id"] = str(obj["sessionId"])
        if obj.get("cwd") and not meta.get("cwd"):
            meta["cwd"] = str(obj["cwd"])
        if obj.get("gitBranch") and not meta.get("branch"):
            meta["branch"] = str(obj["gitBranch"])
    elif source == "omo":
        if obj.get("type") == "session":
            if obj.get("id") and not meta.get("session_id"):
                meta["session_id"] = str(obj["id"])
            if obj.get("cwd") and not meta.get("cwd"):
                meta["cwd"] = str(obj["cwd"])
            if obj.get("timestamp") and not meta.get("started"):
                meta["started"] = str(obj["timestamp"])
        if obj.get("type") == "model_change" and obj.get("modelId") and not meta.get("model"):
            meta["model"] = str(obj["modelId"])


def matches(text_lower: str, terms: list[str], any_mode: bool) -> bool:
    if any_mode:
        return any(t in text_lower for t in terms)
    return all(t in text_lower for t in terms)


def search_file(path: Path, source: str, terms: list[str], any_mode: bool,
                include_tools: bool, max_hits: int) -> dict | None:
    meta: dict = {
        "path": str(path),
        "source": source,
        "session_id": "",
        "hits": [],
        "times": [],
    }
    seen = set()
    # Session metadata (cwd, branch, session id) usually lives in early
    # bookkeeping records that do not match the query themselves.
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as hf:
            for i, hline in enumerate(hf):
                if i >= 30:
                    break
                try:
                    hobj = json.loads(hline)
                except Exception:
                    continue
                if isinstance(hobj, dict):
                    session_meta(hobj, source, meta)
    except Exception:
        pass
    if not meta.get("session_id"):
        meta["session_id"] = path.stem
    try:
        f = open(path, "r", encoding="utf-8", errors="replace")
    except Exception:
        return None
    with f:
        for line in f:
            line_l = line.lower()
            if not matches(line_l, terms, any_mode):
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            session_meta(obj, source, meta)
            for role, text, ts in iter_events(obj, source, include_tools):
                tl = text.lower()
                if not matches(tl, terms, any_mode):
                    continue
                key = hashlib.md5((role + "\x00" + text).encode("utf-8", errors="replace")).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                score = sum(tl.count(t) for t in terms) + (1 if role == "user" else 0)
                meta["hits"].append({
                    "role": role,
                    "timestamp": ts,
                    "text": text,
                    "score": score,
                })
                if ts:
                    meta["times"].append(ts)
                if len(meta["hits"]) >= max_hits:
                    break
            if len(meta["hits"]) >= max_hits:
                break
    if not meta["hits"]:
        return None
    return meta


def collect_files(args, cwd: Path) -> list[tuple[Path, str]]:
    slug = slugify(cwd)
    files: list[tuple[Path, str]] = []

    if not args.omo_only:
        base = Path.home() / ".claude" / "projects"
        root = base if args.all_projects else base / slug
        if root.exists():
            files += [(p, "cc") for p in root.rglob("*.jsonl") if "memory" not in p.parts]
        if args.legacy:
            legacy = Path.home() / ".claude" / "transcripts"
            if legacy.exists():
                files += [(p, "legacy") for p in legacy.glob("*.jsonl")]

    if not args.cc_only:
        base = Path.home() / ".omo" / "agent" / "sessions"
        root = base if args.all_projects else base / f"--{slug}--"
        if root.exists():
            files += [(p, "omo") for p in root.rglob("*.jsonl")]

    # newest files first (paths with timestamps/session ids sort reasonably by mtime)
    files.sort(key=lambda x: x[0].stat().st_mtime if x[0].exists() else 0, reverse=True)
    return files


def fmt_time(ts: str) -> str:
    if not ts:
        return "?"
    return ts.replace("T", " ")[:16]


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="+", help='keywords/phrases, e.g. \'кэш отчета "IntervalMinutePoints"\'')
    ap.add_argument("--cwd", default=os.getcwd(), help="project dir used to pick the project's sessions (default: cwd)")
    ap.add_argument("--all-projects", action="store_true", help="search sessions of every project")
    ap.add_argument("--cc-only", action="store_true")
    ap.add_argument("--omo-only", action="store_true")
    ap.add_argument("--legacy", action="store_true", help="also scan ~/.claude/transcripts/*.jsonl")
    ap.add_argument("--include-tools", action="store_true", help="also search tool_use/tool_result text")
    ap.add_argument("--any", action="store_true", help="OR semantics instead of AND")
    ap.add_argument("--sessions", type=int, default=15, help="max sessions to print (default 15)")
    ap.add_argument("--per-session", type=int, default=3, help="max hits shown per session (default 3)")
    ap.add_argument("--context", type=int, default=220, help="snippet chars around match (default 220)")
    ap.add_argument("--max-hits", type=int, default=200, help="internal cap per session")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = ap.parse_args(argv[1:])

    query = " ".join(args.query)
    terms = parse_terms(query)
    if not terms:
        print("empty query", file=sys.stderr)
        return 2

    cwd = Path(args.cwd).resolve()
    files = collect_files(args, cwd)
    t0 = time.time()
    results = []
    total_bytes = 0
    for path, source in files:
        try:
            total_bytes += path.stat().st_size
        except Exception:
            pass
        r = search_file(path, source, terms, args.any, args.include_tools, args.max_hits)
        if r:
            results.append(r)

    results.sort(key=lambda r: max(r["times"]) if r["times"] else "", reverse=True)
    shown = results[: args.sessions]
    elapsed = time.time() - t0

    if args.json:
        out = []
        for r in shown:
            hits = sorted(r["hits"], key=lambda h: (h["score"], h["timestamp"]), reverse=True)[: args.per_session]
            hits.sort(key=lambda h: h["timestamp"])
            out.append({
                "source": r["source"],
                "session_id": r["session_id"],
                "cwd": r.get("cwd"),
                "branch": r.get("branch"),
                "path": r["path"],
                "hits": [
                    {"role": h["role"], "timestamp": h["timestamp"],
                     "snippet": make_snippet(h["text"], terms, args.context)}
                    for h in hits
                ],
            })
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    total_hits = sum(len(r["hits"]) for r in results)
    print(
        f"Found {total_hits} matching messages in {len(results)} session(s) "
        f"(scanned {len(files)} files, {total_bytes / 1e6:.1f} MB in {elapsed:.1f}s)\n"
    )
    for idx, r in enumerate(shown, 1):
        hits = sorted(r["hits"], key=lambda h: (h["score"], h["timestamp"]), reverse=True)[: args.per_session]
        hits.sort(key=lambda h: h["timestamp"])
        times = sorted(t for t in r["times"] if t)
        date_range = f"{fmt_time(times[0])} .. {fmt_time(times[-1])}" if times else "?"
        model = f" model={r.get('model')}" if r.get("model") else ""
        print(
            f"[{idx}] {r['source']} session={r['session_id']} branch={r.get('branch', '?')}"
            f" dates={date_range} hits={len(r['hits'])}{model}"
        )
        print(f"    cwd={r.get('cwd', '?')}")
        print(f"    file={r['path']}")
        for h in hits:
            print(f"    • {fmt_time(h['timestamp'])} {h['role']}: {make_snippet(h['text'], terms, args.context)}")
        print()
    if len(results) > len(shown):
        print(f"... and {len(results) - len(shown)} more session(s); use --sessions N to show more.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
