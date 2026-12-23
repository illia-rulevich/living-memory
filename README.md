# living-memory

A self-evolving project memory plugin for Claude Code: persistent memory files with BM25F recall,
automatic hook-driven injection (prompt recall, path/failure action recall), reflection nudges,
and background extraction of durable facts and skill candidates at session end.

## What it does

- **Memory** lives in the project's native auto-memory directory (`~/.claude/projects/<slug>/memory/`,
  one fact per `.md` file + `MEMORY.md` index, auto-committed to git), plus an optional global layer
  (`~/.claude/living-memory/global/`) for facts true across every project (user style, machine, gateways).
- **Prompt recall** (`UserPromptSubmit`) retrieves relevant memories and project skills for each prompt
  and injects compact excerpts under a character budget.
- **Action recall** (`PostToolBatch`) fires deterministically on memory `paths:` globs (file read/edit)
  or classified shell failures, at most one note per batch.
- **Reflection** (`Stop`) blocks at most once per session at the first substantive Stop (or on
  strong correction/preference wording) with a strict admission gate so the main agent writes
  memories on the warm cache with full context; `PostToolUse` only tracks tool calls and
  auto-commits memory writes by default (`max_nudges: 0` disables save nudges).
- **PreCompact / SessionEnd** run a cheap headless model over the transcript to extract new memories
  (strict admission gate, at most `extract_max_memories`, default 2),
  skill candidates (reviewed manually), and usefulness judgements for every recall that was injected.
  Extracted `feedback` rules need a verbatim quote from a user message as evidence and are saved as
  reviewable `.candidates/feedback/` proposals (never active standing rules until reviewed);
  transcript secrets are redacted before the model call, `thinking` blocks are excluded, existing-note
  corrections are saved as reviewable `.candidates/memory-updates/` proposals, and a per-session lock
  prevents duplicate extractor runs. Set `extract_enabled: false` to disable automatic extraction entirely.
  Recall/semantic caches are JSON (no pickle).
- **Audit** (`memory_core.py audit`, used by `/dream`): expired/stale notes (`expires:`/`verified:`),
  recalled-but-never-used notes, near-duplicates, broken `[[links]]`.
- **Recall utility**: SessionEnd judgements include counterfactual `marginal`
  (`essential|helpful|redundant|harmful`) and `knowable_without_recall` fields;
  `recall_feedback_report.py` reports shrinkage-smoothed used/marginal rates and injected-token cost,
  and `recall_reassess.py` backfills those fields over historical sessions in the background.
- **Doctor** (`memory_core.py doctor [--json]`): paths, config drift vs defaults, fastembed/model/daemon
  status, memory/injection/feedback/session counters, and recent hook errors from `events.jsonl`.

## Install

Local development (auto-loads as `living-memory@skills-dir` next session):

```bash
ln -s "$(pwd)" ~/.claude/skills/living-memory
```

Or per session: `claude --plugin-dir /path/to/living-memory`.

## Commands

- `/living-memory:reflect` — consolidate the current session into memory and skills.
- `/living-memory:dream` — digest unprocessed sessions, dedupe memory, review recall feedback and skill candidates.
- `/living-memory:recall <query>` — search memory and skills.
- `/living-memory:search-sessions <query>` — search past Claude Code and OmO session transcripts.

## Configuration

Defaults in `config.json`; per-project overrides in `<project>/.claude/living-memory.json`.
Recall IDF/score thresholds scale with corpus size (`recall_threshold_scale`, default on) so the
defaults calibrated on ~80 notes behave consistently on smaller and larger memories.
Optional semantic recall (`recall_semantic_mode: auto`, `recall_semantic_min_cos: 0.52`) activates when
`pip install fastembed` is available in the Python that runs the hooks: a multilingual embedding model
(default `Qwen/Qwen3-Embedding-0.6B-Q`, query instruction prefix applied automatically) is combined
with lexical BM25F hits. Lexical hits keep their order (exact/identifier matches stay first) but are
gated out when their cosine is below `recall_semantic_gate_cos` (0.45); free slots are filled from
semantic candidates (at most `recall_semantic_max_add`, default 2). When lexical already supplied a
hit, a semantic fill must reach `recall_semantic_fill_cos` (default `min_cos + recall_semantic_fill_margin`
= 0.58; explicit `recall_semantic_fill_cos` overrides); with no lexical hit `min_cos` is enough.
Queries are cleaned of IDE attachment paths/command wrappers before embedding. Notes without a
cached vector cannot be gated and keep their slot; otherwise the plugin stays
lexical and stdlib-only. The model is cached in `~/.claude/living-memory/models`
(`LIVING_MEMORY_MODEL_DIR`), note vectors in the project state dir (incremental, keyed by
description+body content hash so frontmatter/triggers edits do not force re-embedding; built in the
background on cold start; a 2000-note cold build takes minutes and the model is ~1.1 GB). To avoid reloading the model in every fresh hook process, queries use a
local long-lived daemon (`embed_daemon.py`, 127.0.0.1, shared machine-wide in
`~/.claude/living-memory/daemon` — one loaded model serves every project, override with
`LIVING_MEMORY_DAEMON_DIR`; idle exit after `recall_semantic_daemon_idle_seconds` = 3600 s); it is
started at SessionStart or lazily on the first semantic prompt, and a hook falls back to direct
in-process embedding if the daemon is unavailable. Set `recall_semantic_daemon: false` or
`LIVING_MEMORY_EMBED_DAEMON=0` to disable it.
An HTTP backend (`recall_semantic_backend: http`, e.g. the `opencode-go` preset) embeds through an
OpenAI-compatible `/embeddings` endpoint; a failed call records a cooldown marker
(`recall_semantic_http_fail_cooldown_seconds`, default 300 s) so later prompts skip the dead
endpoint. With `recall_semantic_fallback_backend: local` (and fastembed + a populated model cache)
recall falls back to local vectors and its own cosine thresholds
(`recall_semantic_fallback_min_cos` 0.52 / `recall_semantic_fallback_gate_cos` 0.45 /
`recall_semantic_fallback_fill_cos` 0 = min_cos + margin) instead of dropping to lexical-only.

## Code layout

`scripts/memory_core.py` is the public facade imported by hooks, tools and tests; the implementation
lives in `scripts/lm_core/`:

- `config.py` — defaults, markers, file names, plugin paths
- `store.py` — config context (`Ctx`), frontmatter, note files, `MEMORY.md` index, git commit
- `recall.py` — BM25F index build/load, evidence gate, ranking, excerpts, recall formatting
- `feedback.py` — recall feedback log, standing-feedback block, per-session recall state
- `session.py` — transcript digest, recall-event parsing/judgements, session ledger, extractor spawn
- `audit.py` — memory hygiene audit, `MEMORY.md` curation, extractor JSON parsing

Dependencies go one way (`config` <- `store` <- `recall` <- `feedback` <- `session`, `audit` on top);
hook scripts (`scripts/*.py`) stay thin entry points around the facade.

## Tests

```bash
python3 -m pytest                      # unit + hook integration + simulated e2e (no network)
LIVING_MEMORY_LIVE_E2E=1 python3 -m pytest tests/test_live_e2e.py -v   # real Claude Code + plugin
python3 tools/memory_recall_eval.py --memory-dir <dir> --queries <jsonl>  # offline recall quality
python3 tools/recall_retro.py --memory-dir <dir> [--transcripts <files/dirs/globs>]  # missed-recall audit over past sessions
python3 tools/backfill_triggers.py --memory-dir <dir> [--apply] [--missing-only] [--workers N]  # bilingual RU/EN triggers for existing notes (dry-run by default)
python3 tools/agent_e2e_eval.py [--only name1,name2] [--repeat N]      # LLM-in-the-loop behavioural e2e (real claude runs, costs tokens)
python3 tools/agent_memory_bench.py [--json] [--write-baseline]        # public regression benchmark (benchmarks/agent-memory/)
```

`recall_retro.py` replays prompt recall on past Claude Code / OmO transcripts, reads what the agent
explored next (files read/edited, shell/search commands) and reports overlaps with un-recalled
memory notes weighted by term rarity and note focus (broad overview notes are down-weighted) — a
retrospective "memory already had it but didn't fire" audit for tuning descriptions and triggers.

`agent_e2e_eval.py` runs real `claude -p --plugin-dir` sessions in isolated temp projects (temp
`CLAUDE_CONFIG_DIR`, isolated global memory dir) and checks observable agent behaviour across 21
scenarios: well-formed project/global memory, feedback with Why/How, skill with a when-to-use
description, updating an existing note instead of duplicating, fixing a stale fact, multi-turn user
correction (`--resume`), prompt recall changing the answer, global memory recall, `triggers:` alias
recall, standing feedback following, PostToolBatch path- and failure-triggered action recall, real
SessionEnd extraction and its `used`/`ignored`/`misleading` judgements (each probed with a dedicated
scenario), a stale-command "misleading" flow that fixes the memory, and proactive behaviour: a rule
mentioned in passing is saved as feedback without the user asking, a procedure shown in passing
becomes a skill candidate at SessionEnd, and the Stop hook's reflection nudge is verified live
(blocks once, agent answers "nothing durable" or saves, baseline advances, no loop). `--plugin-dir <other>` runs
the suite against another plugin variant (A/B of instruction versions); `--repeat N` measures
flakiness; `--json` gives machine output.

The test-suite uses pytest and runs every hook script as a subprocess with synthetic Claude Code
hook payloads in an isolated tmp project; the LLM extractor is replaced by a fake `claude` executable.
Live e2e runs real `claude --plugin-dir` sessions inside a temporary `CLAUDE_CONFIG_DIR`.
