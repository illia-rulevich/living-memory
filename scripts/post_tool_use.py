#!/usr/bin/env python3
"""PostToolUse hook: count substantial tool calls, auto-commit memory writes, optional periodic save nudge."""
import json
import sys
from pathlib import Path

from memory_core import Ctx, git_commit


def read_event() -> dict:
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def path_is_under(path_str: str, root: Path) -> bool:
    try:
        p = Path(path_str).resolve()
        r = root.resolve()
        return p == r or r in p.parents
    except Exception:
        return False


def main() -> int:
    event = read_event()
    try:
        ctx = Ctx(event)
        ctx.ensure_memory()
        state = ctx.load_state()
        state["tool_calls"] = int(state.get("tool_calls", 0)) + 1

        tool_name = str(event.get("tool_name") or "")
        tool_input = event.get("tool_input") or {}
        if not isinstance(tool_input, dict):
            tool_input = {}
        fp = str(tool_input.get("file_path") or tool_input.get("path") or "")

        memory_touched = False
        global_touched = False
        if fp and tool_name in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
            if path_is_under(fp, ctx.memory_dir) and fp.lower().endswith(".md"):
                state["memory_writes"] = int(state.get("memory_writes", 0)) + 1
                state["last_memory_write"] = fp
                memory_touched = True
            elif path_is_under(fp, ctx.global_memory_dir) and fp.lower().endswith(".md"):
                state["memory_writes"] = int(state.get("memory_writes", 0)) + 1
                state["last_memory_write"] = fp
                global_touched = True
            for sd in ctx.skills_dirs():
                if path_is_under(fp, sd):
                    state["skill_writes"] = int(state.get("skill_writes", 0)) + 1
                    state["last_skill_write"] = fp
                    break

        if memory_touched:
            git_commit(ctx.memory_dir, f"memory: update {Path(fp).name}")
        if global_touched:
            git_commit(ctx.global_memory_dir, f"memory: update {Path(fp).name}")

        nudge_text = ""
        cfg = ctx.config
        first = int(cfg.get("first_nudge_after", 15))
        every = int(cfg.get("nudge_every", 25))
        max_nudges = int(cfg.get("max_nudges", 0))
        nudges = int(state.get("nudges", 0))
        next_nudge = int(state.get("next_nudge_at", first))
        if state["tool_calls"] >= next_nudge and nudges < max_nudges:
            nudges += 1
            state["nudges"] = nudges
            state["next_nudge_at"] = next_nudge + every
            nudge_text = (
                "Memory check (living-memory): before saving, apply a strict gate: save only a verified, "
                "non-obvious durable fact, user correction/preference, or repeatable procedure that is not "
                "already in the repo, docs, or existing memory and would change future behavior. Plans, "
                "session summaries, code-readable details, and ephemeral state do not qualify. "
                "If nothing clearly passes, ignore this reminder."
            )

        ctx.save_state(state)
        if nudge_text:
            out = {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": nudge_text,
                }
            }
            sys.stdout.write(json.dumps(out, ensure_ascii=True))
    except Exception as exc:
        log_hook_error(event, "post_tool_use", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
