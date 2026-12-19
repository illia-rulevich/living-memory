---
description: Search past Claude Code and OmO sessions for keywords or phrases
argument-hint: <keywords or "phrase"> [--all-projects] [--any] [--include-tools]
---

Search past conversations (Claude Code `~/.claude/projects/...` and OmO `~/.omo/agent/sessions/...`) and report relevant fragments with session id and date.

Run the helper:

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/scripts/search_sessions.py" $ARGUMENTS
```

Then summarize the most relevant hits (session id, date, role, short quote) for the current task. If nothing useful is found, say so; if the user likely meant another project's sessions, suggest `--all-projects`.
