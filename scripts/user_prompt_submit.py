#!/usr/bin/env python3
"""UserPromptSubmit hook: recall relevant memories/skills for the current prompt."""
import json
import sys

from memory_core import (
    Ctx,
    clip,
    format_recall,
    format_recall_notice,
    load_recall_state,
    log_recall_event,
    recall_mark_seen,
    recall_seen_recent,
    recall_state_enabled,
    save_recall_state,
    search_memory,
    search_skills,
)


def read_event() -> dict:
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def main() -> int:
    event = read_event()
    try:
        prompt = str(event.get("prompt") or "").strip()
        if not prompt or prompt.startswith(("/", "<command-message>", "<command-name>")):
            return 0
        ctx = Ctx(event)
        ctx.ensure_memory()
        cfg = ctx.config
        limit = int(cfg.get("recall_limit", 2))
        skill_limit = int(cfg.get("recall_skill_limit", 1))
        max_chars = int(cfg.get("recall_max_chars", 1600))
        excerpt_chars = int(cfg.get("recall_excerpt_chars", 350))
        state_enabled = recall_state_enabled(ctx)
        state = None
        if state_enabled:
            state = load_recall_state(ctx)
            state["turn"] = int(state.get("turn", 0)) + 1
            state["last_prompt"] = clip(prompt, 300)

        # Fetch a few extra candidates so dedup of already-shown entries can backfill.
        memories = search_memory(
            prompt, ctx.memory_dir, limit=limit + 4, cfg=cfg, state_dir=ctx.state_dir,
        )
        if state is not None:
            memories = [
                m for m in memories
                if not recall_seen_recent(state, "memory", m["slug"], int(m.get("mtime_ns") or 0), cfg)
            ]
        memories = memories[:max(0, limit)]

        # Optional semantic layer: a confident semantic top-1 outranks the
        # lexical list (it may replace the weakest lexical slot); when it is
        # already in the lexical list the lexical order is kept.
        try:
            from semantic_recall import semantic_candidates
            max_add = max(0, int(cfg.get("recall_semantic_max_add", 1)))
            if max_add > 0:
                scores: dict = {}
                cands = semantic_candidates(prompt, ctx.memory_dir, cfg, ctx.state_dir,
                                            top_k=5, scores_out=scores)
                seen = {m["slug"] for m in memories}
                top = None
                for c in cands:
                    slug = c.get("slug")
                    if not slug:
                        continue
                    if state is not None and recall_seen_recent(
                        state, "memory", slug, int(c.get("mtime_ns") or 0), cfg
                    ):
                        continue
                    top = c
                    break
                if top is not None and top["slug"] not in seen:
                    memories = ([top] + memories[:max(0, limit - 1)])[:limit]
                # Drop lexical hits that are semantically far from the query:
                # off-domain prompts that merely share generic tokens otherwise
                # inject plausible-looking noise.
                gate_cos = float(cfg.get("recall_semantic_gate_cos", 0.45))
                if scores and gate_cos > 0:
                    memories = [m for m in memories
                                if scores.get(m.get("slug"), 0.0) >= gate_cos]
        except Exception as exc:
            ctx.log(f"user_prompt_submit semantic error: {exc!r}")

        skills = search_skills(
            prompt, ctx.project_root, limit=skill_limit + 2, cfg=cfg, state_dir=ctx.state_dir,
        )
        if state is not None:
            skills = [
                s for s in skills
                if not recall_seen_recent(state, "skill", s["slug"], 0, cfg)
            ]
        skills = skills[:max(0, skill_limit)]

        included: list[tuple[str, dict]] = []
        recall = format_recall(
            memories, skills, max_chars=max_chars, query=prompt, included=included,
            excerpt_chars=excerpt_chars, include_paths=True,
        )
        if state is not None:
            for kind, entry in included:
                recall_mark_seen(state, kind, entry, "prompt")
            save_recall_state(ctx, state)
        pending_reminder = ""
        if cfg.get("stop_pending_reminder", True):
            session_state = ctx.load_state()
            if session_state.get("pending_reflection"):
                session_state.pop("pending_reflection", None)
                ctx.save_state(session_state)
                pending_reminder = (
                    "Previous iteration note (living-memory): the last work round saved no memory updates. "
                    "Before saving, apply a strict gate: save only a verified, non-obvious durable fact, "
                    "user correction/preference, or repeatable procedure that is not already in the repo, docs, "
                    "or existing memory and would change future behavior. Plans, session summaries, "
                    "code-readable details, and ephemeral state do not qualify. If nothing clearly passes, "
                    "continue the user's request without mentioning this and do not edit memory."
                )
        context = "\n\n".join(x for x in (recall, pending_reminder) if x)
        if cfg.get("recall_feedback_enabled", True) and ctx.transcript_path:
            try:
                log_recall_event(
                    ctx, prompt, included, source="prompt", trigger="prompt",
                    rendered_text=context if recall else None,
                    turn=int(state.get("turn", 0)) if isinstance(state, dict) else None,
                )
            except Exception as exc:
                ctx.log(f"user_prompt_submit feedback log error: {exc!r}")
        if not context:
            return 0
        out = {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": context,
            }
        }
        notice = format_recall_notice(included)
        if notice:
            out["systemMessage"] = notice
        sys.stdout.write(json.dumps(out, ensure_ascii=True))
    except Exception as exc:
        log_hook_error(event, "user_prompt_submit", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
