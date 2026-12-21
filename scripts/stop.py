#!/usr/bin/env python3
"""Stop hook: ask for a reflection at the end of a substantive iteration that saved nothing.

An "iteration" is measured from the baseline snapshot stored in state (`reflected_baseline`):
the first iteration starts from zero stats, after a reflection the baseline moves forward, and
each later user review/correction round can trigger another reflection (up to
`max_stop_reflections` per session). If the agent already wrote memory/skills in the iteration,
the reflection is not needed and the baseline advances past it.

Trigger conditions:
  * stop_reflect_enabled is true in config
  * stop_hook_active is false (not inside a forced continuation)
  * reflections_count < max_stop_reflections
  * delta assistant turns >= stop_min_assistant_turns
  * substantive: delta tool_uses >= stop_min_tool_uses OR delta user_prompts >= stop_min_user_prompts
  * no memory/skill writes since the baseline
  * AND a "review signal": the delta spans a review round (delta user_prompts >=
    stop_review_prompt_min, i.e. the user came back after seeing an earlier result)
    or a new user prompt contains correction/preference wording.

A substantive single-prompt implementation round is not interrupted: with
stop_pending_reminder it stores `pending_reflection` in state and UserPromptSubmit
delivers a soft non-blocking reminder on the next user prompt (the review round).
If the user never comes back, SessionEnd extraction still covers the session.
"""
import json
import re
import sys
from datetime import datetime

from memory_core import Ctx, analyze_transcript

STAT_KEYS = ("assistant_turns", "tool_uses", "user_prompts", "memory_writes", "skill_writes")

# User wording that usually signals a correction, preference or standing rule
# (a review round worth reflecting on even when it contains a single prompt).
CORRECTION_RE = re.compile(
    r"(?i)(не так|неправильно|не надо|не нужно|не используй|не используйте|не делай|не делайте|"
    r"на самом деле|исправь|исправьте|поправь|поправьте|переделай|верни|убери|зачем ты|почему ты|"
    r"больше не|впредь|на будущее|запомни|учти|учитывай|всегда|никогда|"
    r"у нас принято|у нас в проекте|я предпочитаю|мне удобнее|мой стиль|"
    r"\bwrong\b|don't use|do not use|instead of|\bremember\b|\balways\b|\bnever\b)"
)


def read_event() -> dict:
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def delta_stats(stats: dict, baseline: dict) -> dict:
    return {k: max(0, int(stats.get(k, 0)) - int(baseline.get(k, 0))) for k in STAT_KEYS}


def last_user_prompts(digest: str, count: int) -> list[str]:
    """Return the last `count` user-message texts from an analyze_transcript digest."""
    if count <= 0:
        return []
    segments: list[str] = []
    current: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if current == "User" and buf:
            segments.append("\n".join(buf).strip())

    for line in str(digest or "").splitlines():
        if line.startswith("### "):
            flush()
            current = line[4:].strip()
            buf = []
        else:
            buf.append(line)
    flush()
    return [s for s in segments if s][-count:]


def review_signal(delta_prompts: int, prompts: list[str], cfg: dict) -> str:
    """Return 'review', 'correction' or '' — why this iteration deserves a reflection."""
    if delta_prompts >= max(1, int(cfg.get("stop_review_prompt_min", 2))):
        return "review"
    if any(CORRECTION_RE.search(p or "") for p in prompts):
        return "correction"
    return ""


def main() -> int:
    event = read_event()
    try:
        ctx = Ctx(event)

        # If we are here because our own reflection request forced another turn,
        # move the baseline past that reflection turn and allow the stop.
        if event.get("stop_hook_active"):
            state = ctx.load_state()
            if int(state.get("reflections_count", 0)) > 0:
                stats, _ = analyze_transcript(ctx.transcript_path)
                state["reflected_baseline"] = stats
                ctx.save_state(state)
            return 0

        cfg = ctx.config
        if not cfg.get("stop_reflect_enabled", True):
            return 0

        state = ctx.load_state()
        reflections = int(state.get("reflections_count", 0))
        max_reflections = int(cfg.get("max_stop_reflections", 5))
        if reflections >= max_reflections:
            return 0

        stats, digest = analyze_transcript(ctx.transcript_path)
        baseline = state.get("reflected_baseline") or {}
        d = delta_stats(stats, baseline)

        min_turns = int(cfg.get("stop_min_assistant_turns", 4))
        min_tools = int(cfg.get("stop_min_tool_uses", 8))
        min_prompts = int(cfg.get("stop_min_user_prompts", 3))

        wrote = d["memory_writes"] > 0 or d["skill_writes"] > 0
        if wrote:
            # The agent already persisted something in this iteration; advance the
            # checkpoint so later iterations are judged on their own delta.
            state["reflected_baseline"] = stats
            state.pop("pending_reflection", None)
            ctx.save_state(state)
            ctx.log(f"stop: iteration had memory/skill writes, baseline advanced: delta={d}")
            return 0

        prompts = last_user_prompts(digest, d["user_prompts"])
        review = review_signal(d["user_prompts"], prompts, cfg)
        substantive = d["assistant_turns"] >= min_turns and (
            d["tool_uses"] >= min_tools
            or d["user_prompts"] >= min_prompts
            or review == "correction"
        )
        if not substantive:
            return 0
        if not review and cfg.get("stop_pending_reminder", True):
            # Single-prompt implementation round: don't block the stop. Mark it
            # pending; UserPromptSubmit will softly remind on the next prompt.
            state["pending_reflection"] = {
                "stats": dict(stats),
                "at": datetime.now().isoformat(timespec="seconds"),
            }
            ctx.save_state(state)
            ctx.log(f"stop: iteration left pending reflection (no review signal yet): delta={d}")
            return 0

        baseline_stats = dict(stats)
        state.pop("pending_reflection", None)
        state["reflections_count"] = reflections + 1
        state["reflected_baseline"] = baseline_stats
        state["last_reflection_at"] = datetime.now().isoformat(timespec="seconds")
        ctx.save_state(state)
        ctx.log(f"stop reflection requested (#{reflections + 1}, {review or 'pending-disabled'}): "
                f"delta={d} total={stats}")

        reason = (
            "Before finishing: quickly reflect on this iteration. Did you learn a durable project fact, "
            "a user preference or correction, or a repeatable verified procedure? If yes, save it now — "
            "write a memory file (one fact per .md) and update MEMORY.md, and/or create/update a project "
            "SKILL.md under .claude/skills. Do not save ephemeral state or secrets. If the code is already "
            "in the repo/committed or nothing durable was learned, reply with one short sentence and finish "
            "without edits."
        )
        sys.stdout.write(json.dumps({"decision": "block", "reason": reason}, ensure_ascii=True))
    except Exception as exc:
        try:
            Ctx(event).log(f"stop error: {exc!r}")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
