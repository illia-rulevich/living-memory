#!/usr/bin/env python3
"""SessionEnd hook: spawn a detached background extraction of durable facts."""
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

        state = ctx.load_state()
        if state.get("extract_spawned"):
            return 0

        stats, digest = analyze_transcript(ctx.transcript_path)
        if stats["assistant_turns"] < 2 or len(digest.strip()) < 300:
            return 0

        state["extract_spawned"] = True
        ctx.save_state(state)
        ctx.log(f"session_end: spawning extractor model={cfg.get('extract_model')} stats={stats}")
        spawn_extractor(ctx)
    except Exception as exc:
        try:
            Ctx(event).log(f"session_end error: {exc!r}")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
