#!/usr/bin/env python3
"""Process unprocessed Claude Code session transcripts for the current project.

`/living-memory:dream` calls this so a manual end-of-day dream also digests
sessions whose SessionEnd extractor never ran (or a resumed session that grew
since its last extraction). It uses the same background extractor logic as
SessionEnd (`reflect_bg.py`) and keeps a per-project ledger
(`.living-memory-state/reflected_sessions.json`) keyed by transcript path +
size + mtime.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from memory_core import (
    Ctx,
    analyze_transcript,
    is_session_processed,
    mark_session_processed,
    slugify_project,
)

SCRIPTS_DIR = Path(__file__).resolve().parent


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Extract memories from unprocessed project sessions")
    ap.add_argument("--cwd", default=os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    ap.add_argument("--since-hours", type=float, default=24.0,
                    help="only consider transcripts modified in the last N hours (default 24; 0 = no limit)")
    ap.add_argument("--all", action="store_true", help="ignore --since-hours and consider all transcripts")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--include-current", action="store_true",
                    help="also process the currently running session (skipped by default)")
    args = ap.parse_args(argv[1:])

    cwd = Path(args.cwd).resolve()
    base_ctx = Ctx(cwd=cwd)
    proj_dir = base_ctx.proj_dir
    if not proj_dir.exists():
        print(f"no session directory for project: {proj_dir}")
        return 0

    current_sid = os.environ.get("CLAUDE_CODE_SESSION_ID", "")
    now = time.time()
    cutoff = now - args.since_hours * 3600 if (args.since_hours and not args.all) else 0

    candidates = []
    for path in sorted(proj_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.stem == current_sid and not args.include_current:
            continue
        try:
            st = path.stat()
        except Exception:
            continue
        if cutoff and st.st_mtime < cutoff:
            continue
        ctx = Ctx(transcript_path=str(path), cwd=str(cwd), session_id=path.stem)
        if is_session_processed(ctx):
            continue
        stats, digest = analyze_transcript(path)
        candidates.append((path, stats, len(digest)))
        if len(candidates) >= args.limit:
            break

    if not candidates:
        print("No unprocessed sessions found for this project.")
        return 0

    print(f"Unprocessed sessions: {len(candidates)}")
    processed = 0
    for path, stats, digest_len in candidates:
        label = f"{path.stem} ({stats['assistant_turns']} turns, {stats['tool_uses']} tools, {digest_len} chars)"
        if stats["assistant_turns"] < 2 or digest_len < 300:
            print(f"  skip (too small): {label}")
            if not args.dry_run:
                ctx = Ctx(transcript_path=str(path), cwd=str(cwd), session_id=path.stem)
                mark_session_processed(ctx, "skipped", "session too small")
            continue
        if args.dry_run:
            print(f"  would process: {label}")
            continue
        env = dict(os.environ)
        env.pop("CLAUDECODE", None)
        cmd = [sys.executable, str(SCRIPTS_DIR / "reflect_bg.py"), path.stem, str(path), str(cwd)]
        print(f"  processing: {label} ...", flush=True)
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        proc = subprocess.run(cmd, capture_output=True, env=env, timeout=300, **kwargs)
        if proc.returncode == 0:
            processed += 1
            print("    done")
        else:
            err = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
            print(f"    FAILED rc={proc.returncode}: {err[:300]}")
    if not args.dry_run:
        print(f"Processed {processed}/{len(candidates)} session(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
