---
name: living-memory
description: How to use the living-memory system for this machine: when and where to save durable facts, user feedback and project skills, how to consolidate memory (/living-memory:reflect, /living-memory:dream, /living-memory:recall), and how the automatic prompt/action recall and reflection hooks work. Use when deciding whether/where to save memory or a repeatable procedure as a project skill, or when tuning recall triggers.
---

# living-memory

The plugin keeps a persistent, self-evolving memory for each project and makes project skills emerge over time.

## Where things live

- **Memory**: native Claude Code auto-memory directory of the project
  (`~/.claude/projects/<project-slug>/memory/`). One fact per `.md` file with YAML frontmatter
  (`name`, `description`, `metadata.type` in `user|feedback|project|reference`), and `MEMORY.md` as the index.
  It is a git repo; memory writes are auto-committed by the `PostToolUse` hook.
- **Memory frontmatter options**:
  - `paths:` (list of project-relative globs or inline `[a/**, b.cs]`) — deterministic action recall triggers
    for that memory when the agent reads/edits a matching file. Keep globs narrow (one service/folder);
    docs (`.md/.txt/.rst`) and excluded dirs never trigger. Validate with
    `python scripts/memory_core.py triggers` (counts real files; reports `STALE`/`DIRS` globs).
  - `auto_recall: false` — never inject this memory via prompt/action recall (still available via `/recall`);
    use for profiles, meta-notes and other catch-all files that would otherwise add noise.
  - `failure_recall: false` — exclude this memory from failure recall only (useful for meta notes that
    mention compiler codes/exceptions as examples); optional `failure_codes:` / `failure_triggers:` lists
    make a recipe note match explicit error codes or tool/file keywords.
- **Project skills**: `SKILL.md` under `<project>/.claude/skills/<slug>/`
  (on tNavigator this includes the original OmO skills and the 4 project skills migrated into it).
  Frontmatter needs `name` and `description`; the description must say **when** to use the skill.
- **Skill candidates** extracted automatically from finished sessions: `memory/.candidates/skills/`.
  They are not active skills — review them and promote good ones to `<skills>/<slug>/SKILL.md`, delete rejected ones.
- **Config**: `~/.claude/skills/living-memory/config.json` (project override: `<project>/.claude/living-memory.json`).
  Groups: extraction (`extract_enabled`, `extract_model`), nudges/Stop, prompt recall (`recall_*`),
  action recall (`action_recall_*`), budgets (`feedback_max_chars`, `session_start_max_chars`),
  recall feedback (`recall_feedback_enabled`, `recall_feedback_max_events`).
  `LIVING_MEMORY_MODEL` env var overrides the model; `LIVING_MEMORY_STATE_DIR` overrides the state directory.
- **State/cache**: `<project-state-dir>` (normally `~/.claude/projects/<project-slug>/.living-memory-state/`),
  containing the BM25F indices (`recall-index-mem-v2.pkl`, `recall-index-skills-v2.pkl`),
  `recall-triggers-v1.json`, per-session recall state (`recall-state-<session>.json`), and
  `recall-feedback.jsonl`. Index caches rebuild automatically when the memory/skills corpus fingerprint changes.
- **Recall feedback log**: `<project-state-dir>/recall-feedback.jsonl`. `UserPromptSubmit` appends a
  `recall` record with `source: prompt`; `PostToolBatch` appends `source: action` records with
  `trigger: path|failure`, `tool` and `action_query` (`shadow: true` when only simulated); empty `hits`
  means zero hits. The `SessionEnd` assessor appends `judgement` records (`used|ignored|misleading`,
  `evidence`, `suggestion`) with the same `source`/`trigger`, judging action hits by whether they helped
  the next steps. The main agent never reports recall to chat — this log is consumed by
  `/living-memory:dream` via `scripts/recall_feedback_report.py` or on request.

## When to save

- A durable fact about the project, architecture, environment, or workflow **worth remembering in a future session** → save a memory file immediately; do not wait for the user to ask.
- A rule/preference/correction from the user → a `feedback` memory file with `**Why:**` and `**How to apply:**`.
- A repeatable, non-obvious procedure you just verified (commands, pitfalls, sequence of steps) → create or update a project skill `SKILL.md`; update an existing skill instead of duplicating.
- Never save: ephemeral state/task progress, secrets/credentials, or facts already obvious from code/docs.
- For architecture-map memories (`ref-*`), add `paths:` globs for the files/folders they cover so action recall can surface them when the agent touches that code.

## Commands

- `/living-memory:reflect` — consolidate the current session: write missed facts, update existing memory, create/update skills.
- `/living-memory:dream` — process unprocessed session transcripts (`dream_sessions.py`, last 24h by default, ledger in `.living-memory-state/reflected_sessions.json`), deduplicate/merge memory files, update `MEMORY.md`, review automatic recall feedback (`recall_feedback_report.py`), review skill candidates, audit existing skills and path triggers (`memory_core.py triggers`).
- `/living-memory:recall <query>` — search memory and skills for a query.
- `/living-memory:search-sessions <query>` — search past Claude Code and OmO sessions (JSONL transcripts) with snippets, dates and session ids; supports quoted phrases, `--all-projects`, `--any`, `--include-tools`.

## Automation

- `SessionStart`: injects standing `feedback` memories, pending skill candidates, and this protocol under
  `session_start_max_chars`; resets prompt/action recall dedup state on `startup|clear|compact` and preserves
  it on `resume|fork`.
- `UserPromptSubmit`: BM25F lexical retrieval over non-feedback memories and project skills
  (title/description/body field weights, Russian step-1 stemming, bounded prefix-family expansion, exact
  technical identifier boosts, evidence gate, relative top-k cutoff, densest-window excerpts). Query cleanup
  strips IDE attachment/image paths and slash-command XML wrappers; pure numeric/date tokens are not
  identifiers and dotted expressions (`x.Level`) only pass the gate on a strong full/long identifier
  (`recall_head_idf_min`, `recall_head_frac_min`, `recall_body_rare_idf_min`, `recall_skill_head_*`).
  Applies `recall_max_chars`, deduplicates already-shown entries within `recall_dedup_turns`, and logs the
  actual injected hits (including zero-hit prompts) to `recall-feedback.jsonl`.
  With `recall_threshold_scale` (default true) the absolute IDF and score thresholds are scaled by
  `idf_max(N) / ref` (memory ref 4.0 ≈ 81 notes, skills ref 2.4 ≈ 16 skills), so selectivity stays
  roughly constant as the memory corpus grows or shrinks; set it to false to use raw threshold values.
  Validate threshold changes offline with `python3 tools/memory_recall_eval.py --memory-dir <dir> --queries <jsonl>`.
- `PostToolBatch` (`action_recall.py`): selective, throttled action recall — silent unless one of two
  deterministic lanes hits:
  1. **path trigger** — `Read|Write|Edit|MultiEdit|NotebookEdit` on a project file matching a memory's
     `paths:` glob (most specific pattern wins; subagents, excluded dirs and docs are ignored);
  2. **failure recall** — precision-first classification of a failed `Bash|PowerShell` call: structural
     `is_error`/tool error flag or a failure marker on the first response lines (`Exit code N`, `Traceback`,
     compiler/build error, `curl: (N)`, `ParserError`, named exception with `:`); a piped `tail -N` that hides
     the header is still detected when the output has ≥2 Python traceback frames and a final
     `*Error`/`*Exception` line. Response is scanned head+tail, markers buried in successful stdout and
     harness denials are ignored. The ranked note must match a specific error code/exception or a rare
     path/script/entity from the command/error; notes declaring matching `failure_codes:`/`failure_triggers:`
     win over generic entity matches. Commands touching plugin/memory internals and notes with
     `failure_recall: false` are skipped (otherwise silence).
  At most one memory per batch (`action_recall_limit`, default 1), skills off by default
  (`action_recall_skill_limit: 0`), hard budget `action_recall_max_chars` (800), shared dedup with prompt
  recall, cooldown within a turn, per-turn/session caps and session character budget. Modes:
  `action_recall_mode: on|shadow|off` (`shadow` logs would-be hits without injecting).
- `PostToolUse`: counts substantive tool calls, auto-commits memory writes, periodically nudges to save learnings.
- `Stop`: per substantive iteration that saved nothing (baseline is advanced after each reflection, so review/correction rounds can reflect again; capped by `max_stop_reflections`, default 5), blocks stop once to request a short reflection.
- `SessionEnd`: runs a detached cheap model (`extract_model`, default `haiku`) over the full transcript to add durable facts and skill candidates, and in the same call assesses usefulness of recalled entries (`used|ignored|misleading` + evidence + suggestion) into `recall-feedback.jsonl`; every processed transcript is recorded in the per-project ledger so manual `/dream` does not redo it.
- There is no idle/scheduled dream: extraction happens on each SessionEnd and `/dream` handles unprocessed sessions on demand.
