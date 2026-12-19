#!/usr/bin/env python3
"""SessionStart hook: inject standing feedback rules, protocol reminder and pending skill candidates."""
import json
import sys

from memory_core import Ctx, candidate_skills, clip, feedback_block, reset_recall_state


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
        ctx.ensure_memory()
        cfg = ctx.config
        reset_recall_state(ctx, str(event.get("source") or "startup"))

        fb = feedback_block(ctx.memory_dir, int(cfg.get("feedback_max_chars", 8000)),
                           int(cfg.get("feedback_excerpt_chars", 400)))

        try:
            from semantic_recall import prewarm_async
            prewarm_async(ctx.memory_dir, cfg, ctx.state_dir)
        except Exception:
            pass

        candidates = candidate_skills(ctx.memory_dir)
        candidate_section = ""
        if candidates:
            lines = []
            for c in candidates[:10]:
                lines.append(f"- {c['slug']}: {clip(c['description'], 220)} (file: {c['path']})")
            candidate_section = (
                "Skill candidates extracted from earlier sessions await review. "
                "When convenient (or on /living-memory:dream), promote good ones to a project SKILL.md "
                "and delete rejected candidates:\n" + "\n".join(lines)
            )

        skills_dirs = ctx.skills_dirs()
        skills_hint = ", ".join(str(d) for d in skills_dirs) if skills_dirs else str(ctx.project_root / ".claude" / "skills")
        protocol = (
            "Memory protocol (living-memory):\n"
            f"- Project memory dir: {ctx.memory_dir} (one fact per .md file + MEMORY.md index; native memory rules apply).\n"
            f"- Global memory dir (facts true in any project: user style/preferences, machine/GPU, shell/tool quirks; global notes appear as [project·global] in recall): {ctx.global_memory_dir}\n"
            "- Read the living-memory skill before writing memory: note template, routing rules (fact vs feedback vs skill vs global), good description examples, frontmatter options (paths:, triggers:, failure_codes:, verified:, expires:).\n"
            "- Save durable project facts, decisions, user corrections and verified procedures proactively; update an existing note instead of creating a duplicate; never save ephemeral state or secrets.\n"
            "- User rules/preferences -> type `feedback` with **Why:** and **How to apply:** lines.\n"
            f"- Repeatable verified procedures -> project skill SKILL.md under {skills_hint} with a description that says when to use it; update existing skills instead of duplicating.\n"
            "- Recalled excerpts are truncated: when a recall shows `Full note: <path>` and the note matters, open the full file before relying on it.\n"
            "- If recall stayed silent and you need project knowledge, search memory yourself: `/living-memory:recall <query>` (or `memory_core.py search \"<query>\"`).\n"
            "- Commands: /living-memory:reflect (consolidate session), /living-memory:dream (dedupe/consolidate memory + audit skills), /living-memory:recall <query>, /living-memory:search-sessions <query>."
        )

        cap = int(cfg.get("session_start_max_chars", 9000))
        sections = [s for s in (fb, candidate_section, protocol) if s]
        context = "\n\n".join(sections)
        if len(context) > cap:
            sections_no_cand = [s for s in (fb, protocol) if s]
            alt = "\n\n".join(sections_no_cand)
            if len(alt) <= cap:
                context = alt
            else:
                budget_for_fb = max(0, cap - len(protocol) - 2)
                if fb and budget_for_fb > 0:
                    context = fb[:budget_for_fb].rstrip() + "\n\n" + protocol
                else:
                    context = alt[:cap].rstrip()
        out = {
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": context,
            }
        }
        sys.stdout.write(json.dumps(out, ensure_ascii=True))
    except Exception as exc:
        try:
            Ctx(event).log(f"session_start error: {exc!r}")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
