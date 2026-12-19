---
description: Consolidate the current session into project memory and project skills
---

Reflect on this session and persist what is durable, following the living-memory protocol.

1. Review the conversation: find durable project facts, user preferences/corrections (`feedback`), and repeatable verified procedures.
2. Route each item: project facts -> project memory dir; facts true across every project (user style, machine, gateways) -> global memory dir `~/.claude/living-memory/global/`; procedures -> project skill. Memory lives in the native memory dir for this project (shown in the SessionStart living-memory block, normally `~/.claude/projects/<slug>/memory/`). Read `MEMORY.md` and related files first; search with `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/memory_core.py" search "<terms>"`. Create one `.md` file per new fact with YAML frontmatter (`name`, `description`, `metadata.type: user|feedback|project|reference`) and add/update its line in `MEMORY.md`. Update an existing file instead of creating a duplicate. For `feedback`, include `**Why:**` and `**How to apply:**`.
3. Project skills live in `<project>/.claude/skills/<slug>/SKILL.md`. If the session produced a repeatable, verified procedure with a clear trigger, create a new skill or update the existing one. Frontmatter must have `name` and `description` stating **when** to use it. Update instead of duplicating; do not invent steps that were not verified.
4. Never save ephemeral task state, secrets, or facts obvious from code/docs.
5. Finish with a short report: what was added/updated/left unchanged.
