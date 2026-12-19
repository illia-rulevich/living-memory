#!/usr/bin/env python3
"""PreCompact hook: extract durable facts before Claude Code compacts the transcript.

Compaction shrinks the context the model sees but also makes the transcript
much larger; extracting right before it keeps facts from the early part of a
long session that the SessionEnd digest (bounded first+tail) could miss.
Runs the same detached extractor as SessionEnd; no-op when extraction is off or
the transcript has not grown since the last pre-compact extraction.
"""
import json
import sys

from memory_core import Ctx, analyze_transcript, spawn_extractor


def read_event() -> dict:
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def main() -> int:
    event = read_event()
    try:
        ctx = Ctx(event)
        cfg = ctx.config
        if not cfg.get("extract_enabled", True):
            return 0
        if not ctx.transcript_path or not ctx.transcript_path.exists():
            return 0
        try:
            size = ctx.transcript_path.stat().st_size
        except OSError:
            return 0
        state = ctx.load_state()
        if int(state.get("precompact_extract_size", -1)) == size:
            return 0
        stats, digest = analyze_transcript(ctx.transcript_path)
        if stats["assistant_turns"] < 2 or len(digest.strip()) < 300:
            return 0

        state["precompact_extract_size"] = size
        state["precompact_trigger"] = str(event.get("trigger") or "")
        ctx.save_state(state)
        ctx.log(f"pre_compact: spawning extractor trigger={event.get('trigger')} stats={stats}")
        spawn_extractor(ctx)
    except Exception as exc:
        try:
            Ctx(event).log(f"pre_compact error: {exc!r}")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
