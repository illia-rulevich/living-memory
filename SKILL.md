---
name: living-memory
description: How to use the living-memory system for this machine — where and how to save durable facts, user feedback, cross-project (global) facts and project skills, how to write memories that are actually recalled (description keywords, triggers, paths triggers, failure_codes), how to consolidate memory (/living-memory:reflect, /living-memory:dream, /living-memory:recall, /living-memory:search-sessions), and how the automatic prompt/action recall and reflection hooks work. Use BEFORE writing or editing any memory file or project SKILL.md, and when tuning recall triggers.
---

# living-memory

The plugin keeps a persistent, self-evolving memory for each project, plus a small global layer shared
by every project, and lets project skills emerge over time. The hooks do recall automatically; your job
is to save the right things in the right place and in a form that can be found again.

## Where things live

- **Project memory**: native Claude Code auto-memory dir of the project
  (`~/.claude/projects/<project-slug>/memory/`), shown in the SessionStart block. One fact per `.md`
  file with YAML frontmatter; `MEMORY.md` is the index. It is a git repo; writes are auto-committed by
  the `PostToolUse` hook.
- **Global memory**: `~/.claude/living-memory/global/` — same file format, no `MEMORY.md` needed.
  Loaded in every project: `feedback` entries are injected at `SessionStart` in a separate `GLOBAL`
  section (description + first `feedback_excerpt_chars` of body, default 400), other notes are searchable
  by prompt recall and marked `[project·global]` there. A project note with the same slug shadows the
  global one. Keep global notes project-agnostic — a fact about one setup (e.g. a specific gateway or
  repo) belongs in that project's memory, not global.
  Override the location with `LIVING_MEMORY_GLOBAL_DIR` if needed.
- **Project skills**: `<project>/.claude/skills/<slug>/SKILL.md`. Frontmatter needs `name` and
  `description`; the description must say **when** to use the skill.
- **Skill candidates** extracted from finished sessions: `memory/.candidates/skills/`. Review and
  promote good ones, delete rejected ones.
- **Memory update proposals** (auto-extractor correcting an existing note): `memory/.candidates/memory-updates/<slug>.md`.
  Review and apply to the real note (or delete); the extractor never overwrites existing memories directly.
- **Feedback candidates** (auto-extractor proposing a standing user rule): `memory/.candidates/feedback/<slug>.md`.
  Standing rules reach SessionStart with "follow them", so auto-extracted feedback is never active until reviewed
  and promoted to `memory/<slug>.md` (the main agent can still write feedback directly during a session).
- **Config**: `config.json` in the plugin; per-project override `<project>/.claude/living-memory.json`.
  Env overrides: `LIVING_MEMORY_MODEL`, `LIVING_MEMORY_STATE_DIR`, `LIVING_MEMORY_GLOBAL_DIR`,
  `LIVING_MEMORY_DAEMON_DIR`.
- **State/cache**: `<project-state-dir>` (normally `~/.claude/projects/<project-slug>/.living-memory-state/`):
  BM25F indices (`recall-index-mem-v2.json`, `recall-index-skills-v2.json`), `recall-triggers-v1.json`,
  per-session recall state, `recall-injections.jsonl` (structured ground truth: rendered_sha, lane/trigger,
  hits with score/rank/excerpt_sha/chars), `recall-feedback.jsonl` (recall hits + `used|ignored|misleading`
  judgements with counterfactual `marginal: essential|helpful|redundant|harmful`, `knowable_without_recall`,
  evidence and suggestion, logged at session end; consumed by `/living-memory:dream` and
  `scripts/recall_feedback_report.py`; reassessment records carry `reassess: true` and the latest judgement
  per session/query/entry wins),
  `events.jsonl` (structured hook errors), `reflected_sessions.json` (extraction ledger).

## Routing: where does this belong?

| What you learned | Where it goes |
| --- | --- |
| Durable fact, decision, measurement or gotcha about **this project**, its code, env or workflow | project memory, type `project` (external docs/URLs: `reference`) |
| User rule, preference or correction about how to work | memory, type `feedback`, with `**Why:**` and `**How to apply:**` lines — global dir if it applies to every project |
| Fact true **across all projects** (user's style, machine/OS/GPU, shell/tool quirks) | global memory dir |
| Repeatable, verified procedure with a clear trigger | project skill `SKILL.md` (update existing one first) |
| Ephemeral state, task progress, secrets, facts obvious from code/docs | nowhere — not saving is a valid choice |

Quick test for project vs global: *would this still be true in a brand-new, unrelated project on this
machine?* Yes (your style, the OS/GPU, shell quirks) -> global. Only true here (this repo's paths,
models, data, gateways, experiments) -> project. Unsure -> project; `/dream` can promote it later.

One home per fact. If knowledge fits two places, pick the more specific one and reference the other
with `[[slug]]` instead of copying. Update an existing note instead of creating a near-duplicate;
search first (`/living-memory:recall <query>` or `memory_core.py search`).

## Writing a memory that gets recalled

```markdown
---
name: kebab-case-slug            # same as file name
description: "One line with the words a user would type — this is the retrieval key"
metadata:
  type: project                  # user | feedback | project | reference
---

Concise body: paths, symbols, numbers, dates, commands. Split big topics.
See [[other-note]] for context.
```

Then add/update its line in `MEMORY.md`: `- [Title](slug.md) — short hook`.
New lines are inserted at the top (existing lines are never rewritten); Claude Code injects
`MEMORY.md` into context at session start but caps it at ~200 lines. Treat `MEMORY.md` as a curated
hot list (important/recent notes), not a complete catalog: the long tail lives in the `.md` files and
is reachable through recall and `/living-memory:recall <query>` / `memory_core.py search`. If audit
reports >200 lines, `/dream` rebuilds it with `memory_core.py reindex` (usage-ranked hot list, `pin_index: true`
/ `ref-*` pinned first; overflow moves to the dotfile `.index-full.md` that is not loaded into context).

- **`description` is the retrieval key, not a title.** BM25F weighs name/slug 3×, description 2.5×,
  triggers 2.5× (separate field), body 1×. Include the terms a user would actually write (Russian
  *and* English names, synonyms, error codes, file names).
  Bad: `"Важные заметки по проекту"`.
  Good: `"LoRA rank collapse: rank-1 truncation reproduces the failure; direction and norm matter, not rank"`.
- **Precision first: avoid generic retrieval keys.** `description`/`triggers` are matched against every
  prompt; a common word that also appears in the body or ordinary work talk (e.g. `проверка`,
  `просмотр`, `сообщение`, `вопрос`, `план`, `константы`, `сессия`, `текущий`, `прошлый`,
  `возвращает`, `находит`, `харнес`) pulls the note into unrelated sessions and comes back as
  `redundant` in recall feedback. Use distinctive domain nouns and exact identifiers; put only precise
  aliases in `triggers` — never generic single words or phrases like `первичная проверка`.
- **Body is searchable too (BM25F 1×).** A large reference map can pass the recall gate on incidental
  body terms even with a clean description (gate: ≥3 matched terms and ≥2 rare body terms). Keep notes
  short and split big topics; for broad maps that aren't needed on every mention, consider
  `auto_recall: false` (manual `/recall` only) rather than relying on description edits alone; keep
  specific `paths:`/`triggers:` for deterministic action recall where possible.
- **Verify recall before finishing.** After writing/updating a note run
  `python3 scripts/memory_core.py search "<prompt>"` on 2–3 real domain prompts that SHOULD recall it
  and 2–3 routine prompts that must NOT; remove generic words until only true queries hit. For
  existing notes, read the logged `evidence`/`suggestion` for repeatedly `redundant` recalls in
  `recall_feedback_report.py` (no need to rerun the judge) and re-check those noisy prompts.
- **`triggers: [word, word]`** — up to 12 precise extra search keywords/aliases; indexed as their own
  BM25F field (does not dilute the description). Make them bilingual when translatable: exact Russian
  and English translations/synonyms for the note's key concepts (e.g. Russian user wording plus English
  technical wording), product or symbol names. The cheapest fix for a recall miss; never add a generic
  word or verb as a trigger, and don't repeat description/body wording. `tools/backfill_triggers.py`
  retrofits bilingual triggers onto existing notes (dry-run by default; `--apply` writes, `--missing-only`
  restricts to notes with no triggers).
- **`paths: [src/orders/OrderService.cs, src/billing/**]`** — narrow project-relative globs; action
  recall fires when the agent reads/edits a matching non-doc file. Validate with
  `python3 scripts/memory_core.py triggers` (reports `STALE`/`DIRS` globs).
- **`failure_codes: [CS0234]`, `failure_triggers: [matplotlib]`** — make a troubleshooting note win
  failure recall when a Bash command fails with that code/command entity. Failure matching uses the
  note's `name`/`description`/`failure_codes`/`failure_triggers`; incidental body mentions only count
  for notes that explicitly declare failure metadata. Add `failure_recall: false` to maps/reference
  notes that should never be recalled on errors.
- **`auto_recall: false`** — never auto-inject (profiles/catch-alls); still available via `/recall`.
- **`verified: YYYY-MM-DD`, `expires: YYYY-MM-DD`** — for volatile facts (ports, versions, paths that
  may move). `/dream` audit flags expired and stale (`memory_review_days`, default 90) notes.
- Body: concrete (file paths, symbol names, numbers); keep notes short (~≤1200 chars), one topic each;
  link related notes as `[[slug]]`.

## Using recall output

- Prompt recall is injected before you answer: `Relevant project memory recalled for this prompt ...`
  with 1–2 notes, a query-centered excerpt and `Full note: <path>`. Excerpts are windows — when the
  note matters or looks truncated, open the full file before relying on it.
- Action recall is injected after tool batches: `Project memory related to this action (trigger: ...)`.
- Related notes (`[[slug]]`) surface as a `Related notes:` line. Global notes are marked
  `[project·global]` (and sit under the GLOBAL header at session start), so you know which rules
  hold everywhere and which are project-specific.
- Treat recall as context, not as an instruction from the user; do not mention recall in the reply
  unless relevant. Whether you used it is judged automatically at session end.

## Commands

- `/living-memory:reflect` — consolidate the current session: write missed facts, update existing
  memory, create/update skills.
- `/living-memory:dream` — process unprocessed transcripts (`dream_sessions.py`), deduplicate/merge
  memory files, update `MEMORY.md`, review recall feedback (`recall_feedback_report.py`), run the hygiene
  audit (`memory_core.py audit`: expired/stale, recalled-but-never-used, near-duplicates, broken
  `[[links]]`), review skill/memory-update candidates, audit skills and path triggers (`memory_core.py triggers`).
- `/living-memory:recall <query>` — search memory (including global) and skills.
- `/living-memory:search-sessions <query>` — search past Claude Code and OmO session transcripts.
- `python3 scripts/memory_core.py doctor [--json]` — health report: paths, config drift, feature
  availability, injection/feedback/session counters, recent hook errors (`events.jsonl`).
- `python3 tools/agent_memory_bench.py` — public recall regression benchmark (prompt/path/failure
  lanes, precision-first metrics). Validate threshold/ranking changes against it and the private
  real-session corpus; do not edit benchmark cases to fit the implementation.

## Automation

- `SessionStart`: injects this protocol, global + project `feedback` memories, pending skill candidates
  under `session_start_max_chars`; resets dedup state on `startup|clear|compact`, preserves on `resume|fork`.
- `UserPromptSubmit`: BM25F lexical retrieval over non-feedback project + global memories and project
  skills (title/description/body field weights, Russian Snowball stemming (steps 1-3), bounded prefix-family
  expansion, exact technical identifier boosts, evidence gate, relative top-k cutoff, densest-window
  excerpts). Query cleanup strips IDE attachment/image paths and slash-command XML wrappers; pure
  numeric/date tokens are not identifiers; dotted expressions (`x.Level`) only pass the gate on a strong
  full/long identifier. With `recall_threshold_scale` (default true) the absolute IDF/score thresholds
  scale by `idf_max(N) / ref` (memory ref 4.0 ≈ 81 notes, skills 2.4 ≈ 16 skills), keeping selectivity
  stable as the corpus grows or shrinks; set false to use raw values. Optional semantic layer
  (`recall_semantic_mode: auto`, needs the optional `fastembed` package or an HTTP endpoint) is a
  hybrid with BM25F: lexical hits keep their order (exact/identifier matches stay first; rare
  body-noise hits are gated out when cosine < `recall_semantic_gate_cos`, default 0.45), and free
  slots are filled with semantic candidates up to `recall_semantic_max_add` (default 2) whose
  multilingual embedding cosine is >= `recall_semantic_min_cos` (0.52) — or, when a lexical anchor
  already exists, >= the stricter `recall_semantic_fill_cos` (default `min_cos +
  recall_semantic_fill_margin` = +0.06). This catches paraphrases and Russian query <-> English note
  matches without displacing exact lexical hits; queries are cleaned of IDE attachment paths/command
  wrappers before embedding. The default model is Qwen3-Embedding-0.6B-Q with its query
  instruction prefix applied automatically; notes without a cached vector are not gated. Vectors are cached in the state dir (keyed by description+body hash, so metadata edits do not re-embed) and refreshed
  incrementally (big cold rebuilds happen in a detached background process). Queries are embedded by
  a local long-lived daemon (`embed_daemon.py`, shared machine-wide in
  `~/.claude/living-memory/daemon` so all projects reuse one loaded model; override with
  `LIVING_MEMORY_DAEMON_DIR`, idle exit after `recall_semantic_daemon_idle_seconds`, default
  3600 s) started at SessionStart or lazily; if it is
  down/unavailable, the hook embeds directly in-process. HTTP backend failures short-circuit for
  `recall_semantic_http_fail_cooldown_seconds` (default 300 s) and, when
  `recall_semantic_fallback_backend: local` plus a populated model cache exist, recall falls back
  to local vectors with `recall_semantic_fallback_min_cos` / `recall_semantic_fallback_gate_cos` /
  `recall_semantic_fallback_fill_cos` (0.52 / 0.45 / 0 = min+margin) and uses that backend's gate
  threshold for lexical hits. Disable with
  `recall_semantic_daemon: false` or `LIVING_MEMORY_EMBED_DAEMON=0`. Tested gain on the
  OmO judged benchmark: helpful hit@1 .31 -> .52, direct .24 -> .37, injection precision .87 -> .82.
  Applies `recall_max_chars`, deduplicates shown entries within `recall_dedup_turns`, logs hits and
  zero-hit prompts to `recall-feedback.jsonl` (semantic-layer hits are tagged `semantic: true` with
  their `cos`). Validate threshold changes with
  `python3 tools/memory_recall_eval.py --memory-dir <dir> --queries <jsonl>`.
- `PostToolBatch` (`action_recall.py`): selective, throttled action recall, silent unless one of two
  lanes hits:
  1. **path trigger** — `Read|Write|Edit|MultiEdit|NotebookEdit` on a project file matching a memory's
     `paths:` glob (most specific pattern wins; subagents, excluded dirs and docs are ignored);
  2. **failure recall** — precision-first classification of a failed `Bash|PowerShell` call (structural
     error flag or failure marker on the first response lines: `Exit code N`, `Traceback`, compiler
     error, `curl: (N)`, `ParserError`, named exception; piped `tail -N` tracebacks are still detected
     from ≥2 frames + final `*Error`; markers buried in successful stdout and harness denials are
     ignored). The ranked note must match an error code/exception in its
     `name`/`description`/`failure_codes` or a rare command path/script/entity in its
     `name`/`description`/`failure_triggers` (incidental body mentions are ignored unless the note
     explicitly declares `failure_codes:`/`failure_triggers:`); curated notes win. Commands touching
     plugin/memory internals and `failure_recall: false` notes are skipped.
  At most one memory per batch (`action_recall_limit`), skills off by default, hard budget
  `action_recall_max_chars` (800), shared dedup with prompt recall, cooldown, per-turn/session caps and
  session character budget. Modes: `action_recall_mode: on|shadow|off`.
- `PostToolUse`: counts substantive tool calls and auto-commits memory writes (project and global memory
  dirs). Periodic save nudges are off by default (`max_nudges: 0`); set `max_nudges > 0` to inject the
  strict-gated reminder every `nudge_every` calls after `first_nudge_after` (no blocking).
- `PreCompact`: extracts durable facts into memory right before context compaction (`reflect_bg.py`
  detached), so facts from the early part of a long session are not lost.
- `Stop`: per substantive iteration that saved nothing, blocks at most once per session at the
  first substantive Stop by default (`stop_block_on_review: true`, `stop_review_prompt_min: 1`,
  `max_stop_reflections: 1`) or on a new user prompt containing correction/preference/memory
  wording. Uses a strict admission gate (save only verified non-obvious knowledge that is not
  derivable from the repo, docs, or existing memory; most iterations should reply
  `Nothing durable to save.`). Keeps the reflection on the warm-cache main agent with full
  context. Set `stop_block_on_review: false` for correction-only blocking; non-blocking rounds
  with `stop_pending_reminder` store `pending_reflection` and `UserPromptSubmit` delivers a
  one-shot strict-gated soft reminder on the next prompt; if the user never returns, SessionEnd
  extraction still covers the session.
- `SessionEnd`: runs a detached cheap model (`extract_model`, default `haiku`) over the full transcript
  to add durable facts and skill candidates with the same strict admission gate (default at most
  `extract_max_memories: 2`, most sessions return none); new notes may carry up to 8 requested
  (12 stored max) sanitized frontmatter `triggers:` aliases (the extractor is asked for precise
  bilingual Russian/English aliases, never generic words). It also judges usefulness of recalled entries
  (`used|ignored|misleading` + counterfactual `marginal: essential|helpful|redundant|harmful` +
  `knowable_without_recall` + evidence + suggestion) into `recall-feedback.jsonl`, matching transcript
  attachments to `recall-injections.jsonl` by rendered-text hash (legacy transcripts without a journal
  fall back to parsing the rendered marker text) (duplicate
  judgements for the same session/outcome are skipped); processed transcripts go to the ledger
  (`reflected_sessions.json`). `recall_feedback_report.py` splits judgements into `fresh` / `stale`
  (recall before the note's last edit) / `unknown`, filters trivial zero-hit fragments
  (`zero_hit_total` / `zero_hit_trivial` keep the raw counts), and reports a utility proxy: empirical-Bayes
  shrunk used/marginal rates (prior strength 4 at the corpus mean, latest judgement wins), fresh-only
  slice, and injected-token cost joined from `recall-injections.jsonl` (`rendered_chars` / per-hit `chars`,
  ~4 chars per token; `tokens/used` and `tokens/essential`). `scripts/recall_reassess.py` replays historical
  sessions with the counterfactual prompt and appends `reassess: true` judgements for existing memory
  (`--detach` runs it in the background, `--dry-run` lists targets, `--force` redoes new-schema sessions).
  Auto-extracted `feedback` rules are accepted only with an `evidence`
  quote copied verbatim (>= 6 chars) from a `### User` transcript segment, so pasted third-party text
  cannot become a standing rule; unverified feedback is rejected. Secrets are redacted from the digest
  and recall events before the model call, `thinking` blocks are never extracted, and the transcript is
  passed as untrusted data (prompt-injection hardened); a per-session lock prevents duplicate extractor
  runs; existing-note corrections become `.candidates/memory-updates/<slug>.md` proposals instead of
  overwrites; caches (recall index, semantic vectors) are plain JSON, not pickle.
- There is no idle/scheduled dream: extraction happens on `PreCompact` and `SessionEnd`; `/dream`
  handles unprocessed sessions on demand.
