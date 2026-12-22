---
description: Consolidate memory files, review skill candidates, audit project skills, and digest unprocessed sessions
argument-hint: [--all] [--since-hours N]
---

Run a memory consolidation pass ("dream") for this project.

0. First digest unprocessed Claude Code sessions (SessionEnd extractor may have missed some; the current running session is skipped by default). Run:

   ```bash
   python3 "${CLAUDE_PLUGIN_ROOT}/scripts/dream_sessions.py" $ARGUMENTS
   ```

   By default it checks sessions modified in the last 24 hours and skips transcripts already present in the per-project ledger; pass `--all` to consider every unprocessed session. It extracts facts into memory and skill candidates via the configured cheap model. Report what it processed.
1. List all memory files (helper: `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/memory_core.py" list`) in the project memory dir (shown in the SessionStart living-memory block, normally `~/.claude/projects/<slug>/memory/`).
2. Deduplicate and merge overlapping memories; fix stale or contradicted facts; tighten descriptions; add `[[links]]` between related files; keep `MEMORY.md` in sync (one line per file: `- [Title](file.md) — hook`). Delete an obsolete memory file and its index line if it is clearly superseded (do not delete user rules without asking). Also check global memory (`~/.claude/living-memory/global/`, cross-project facts) and promote facts that are true across all projects.
   Run the hygiene audit first and use its output:
   ```bash
   python3 "${CLAUDE_PLUGIN_ROOT}/scripts/memory_core.py" audit
   ```
   Re-verify or delete expired/stale notes (or refresh `verified:`), merge near-duplicates, fix broken `[[links]]`, and tighten description/triggers of notes recalled repeatedly but never used. For architecture-map memories, check `paths:` triggers matched the current tree:
   ```bash
   python3 "${CLAUDE_PLUGIN_ROOT}/scripts/memory_core.py" triggers
   ```
   Fix or remove `STALE` globs; fix `DIRS` globs that match only directories (append `/**` or list files); use `auto_recall: false` only for catch-all/meta memories that should not be auto-injected, and `failure_recall: false` for notes whose error-code examples should not drive failure recall.
   If `audit` reports MEMORY.md longer than ~200 lines (Claude Code injects only the first ~200), rebuild it as a usage-ranked hot list (pinned `ref-*`/`pin_index: true` first, then used/recalled vs ignored/misleading, then recency; overflow goes to the dotfile `.index-full.md`, still reachable via recall):
   ```bash
   python3 "${CLAUDE_PLUGIN_ROOT}/scripts/memory_core.py" reindex --dry-run
   python3 "${CLAUDE_PLUGIN_ROOT}/scripts/memory_core.py" reindex
   ```
   Review the dry run first; set `pin_index: true` on notes that must always stay in the hot list.
3. Review automatic recall feedback (logs of what recall injected and how the assistant used it). Run:

   ```bash
   python3 "${CLAUDE_PLUGIN_ROOT}/scripts/recall_feedback_report.py"
   ```

   The JSONL source is `<project-state-dir>/recall-feedback.jsonl` (recall events with hits including zero-hit prompts, plus usefulness judgements `used|ignored|misleading` from the SessionEnd assessor). Events and judgements carry `source: prompt|action`; action events also have `trigger: path|failure`, `tool`, `action_query`, and shadow-mode hits have `shadow: true`. Each hit carries `semantic: true|false`; semantic-layer hits also have `cos` (legacy hits without the field were BM25). The report breaks down counts by source/trigger and semantic hits. Judgements are also split into `fresh` / `stale` / `unknown` by comparing the recall timestamp with the note's current mtime: a `stale` judgement was made on a recall from before the note was last edited, so prioritize `fresh` ignored/misleading entries and treat stale ones as history. When present, judgements carry counterfactual `marginal` (`essential|helpful|redundant|harmful` — what would change if the entry had not been injected) and `knowable_without_recall` (fact already available in the transcript/repo). The report's `Utility proxy` section shows used-rate and marginal score (essential=+1, helpful=+0.5, redundant=0, harmful=-1), empirical-Bayes shrunk rates (prior strength 4 at the corpus mean; latest judgement per session/query/entry wins), the fresh-only slice, and injected-token cost joined from `recall-injections.jsonl` (`tokens/used`, `tokens/essential`). If `marginal: not assessed yet` appears, backfill historical sessions in the background with `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/recall_reassess.py" --detach` (it appends `reassess: true` judgements; `--dry-run` lists targets). Zero-hit output filters out fragments the query analyzer cannot match (fewer than 2 content terms and no meaningful identifier; counts stay in `zero_hit_total` / `zero_hit_trivial`). Act on it:
   - repeatedly `ignored` entries → tighten the description/trigger keywords (or demote/remove if clearly obsolete and not a user rule);
   - `misleading` or `marginal: harmful` entries → fix the stale/wrong fact or its description; use the evidence quote;
   - `marginal: redundant` or `knowable_without_recall: true` entries with no `essential` hits → candidate to narrow/merge; prioritize keeping notes with `essential`/`helpful` judgements; for repeatedly `redundant` notes do not rerun the assessor — read the logged `evidence`/`suggestion`, rewrite the description/triggers/body, and verify with `memory_core.py search "<noisy prompt>"` plus a true-domain prompt (or set `auto_recall: false` for over-broad reference maps);
   - non-empty `suggestion` values → apply when they are safe and concrete;
   - action `path` hits that were ignored repeatedly → narrow/remove `paths:` globs; action `failure` hits ignored/misleading → check the error-code gate or description keywords; shadow events show what would be injected if enabled;
   - zero-hit prompts → check whether an existing memory/skill just lacks keywords (improve its description) or a durable fact is missing (add it); ignore one-off task-specific prompts.
   Do not delete `feedback`/user-rule memories or memories with `used` judgements without asking. If you tune recall logic in `memory_core.py` (tokenization, scoring, thresholds), validate against `tools/memory_recall_eval.py` when present.
4. Review skill candidates in `<memory>/.candidates/skills/`: for each, promote it to `<project>/.claude/skills/<slug>/SKILL.md` if it is a correct, repeatable procedure with a good "when to use" description, otherwise delete the candidate.
   Also review memory update proposals in `<memory>/.candidates/memory-updates/<slug>.md`: compare with the existing note, apply the proposed description/body (and update `MEMORY.md` if the description changed) if correct, otherwise delete the proposal.
   Review feedback candidates in `<memory>/.candidates/feedback/<slug>.md`: promote to `<memory>/<slug>.md` (type `feedback`, add a `MEMORY.md` line) only if the evidence quote really is a user rule/preference, otherwise delete.
5. Audit existing project skills (`python3 "${CLAUDE_PLUGIN_ROOT}/scripts/memory_core.py" skills`): fix outdated paths/facts, merge duplicates, improve descriptions so they are discoverable, remove clearly dead skills only after confirming they are outdated.
6. Run `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/memory_core.py" doctor` to check health (recent hook errors in `events.jsonl`, config drift, zero-hit rate, outcome counts) and mention anything actionable.
7. Report concisely what changed, including recall-feedback changes and any unresolved zero-hit topics.
