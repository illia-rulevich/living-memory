# Agent-memory recall benchmark (Phase 0)

A small, public, implementation-neutral benchmark for **recall from project/agent memory**:
given a curated corpus of memory notes and a prompt (or an agent action — file touch or failed
command), which notes should be recalled, and when should the system stay silent?

It is a **regression and calibration gate**, not a leaderboard. The private real-session corpus
(OmO sessions, not committed for privacy) remains the real-world validation set; this dataset makes
changes reproducible in CI and gives numbers that can be compared across memory adapters.

## What is measured

The benchmark is precision-first, because injecting a wrong note costs context and can mislead the
agent, while silence is often correct:

- `hit@1`, `hit@2`, `MRR` — ranking quality on positive cases (expected notes non-empty)
- `injected_precision` — micro precision over the notes actually returned; **silence is not counted**,
  so a system that abstains often can score high here — always read it with the two metrics below
- `decision_accuracy` — share of cases where the whole decision is right: positive → top-1 note in
  `expected`, negative → nothing returned
- `F1` — harmonic mean of `injected_precision` and positive-case recall (`hit@2`)
- `zero_hit_rate` — positive cases where nothing relevant was returned (false silence)
- `neg_fp_rate` — negative cases (`expected: []`) where anything was returned (false positive)

Cases are split into lanes:

- **prompt** — user prompt text → expected notes. Includes lexical/identifier queries, Russian and
  English prompts over mixed-language notes, paraphrases / cross-lingual queries, multi-note queries,
  filler prompts and hard negatives (shared topic words, slightly different question, missing code,
  wrong module name, etc.).
- **path** — a file read/edit tool event → notes with matching `paths:` globs; covers specificity
  (exact file over `dir/**`), uncovered files, docs, excluded directories.
- **failure** — a failed shell command + stderr/stdout → troubleshooting note; covers compiler errors,
  Python tracebacks, piped `tail`, and negatives (errors buried in successful output, harness
  denials, other exception classes).

## Layout

- `corpus.jsonl` — 57 neutral memory records:
  `{"id", "type", "title", "description", "body", "paths"?, "failure_codes"?}`
- `cases_prompt.jsonl` — 105 prompt cases:
  `{"id", "lane": "prompt", "query", "expected": [...], "tags": [...]}`
- `cases_action.jsonl` — 18 path cases + 10 failure cases:
  - path: `{"id", "lane": "path", "tool", "file", "expected", "tags"}`
  - failure: `{"id", "lane": "failure", "command", "tool_response", "is_error", "expected", "tags"}`
- `baseline.json` — measured metrics from the current plugin adapter; `tests/test_benchmark.py`
  fails CI if a metric regresses beyond tolerance. Update it intentionally with
  `python3 tools/agent_memory_bench.py --write-baseline` after an improvement.

Records are plain data, not plugin frontmatter. The adapter converts them into the system's native
store (for this plugin: markdown notes with frontmatter). Cases only reference note ids and observable
inputs/outputs; they never inspect scoring internals, stopword lists, regexes or config keys.

## Runner / adapters

`python3 tools/agent_memory_bench.py [--json] [--label NAME] [--semantic]`

`--semantic` makes the plugin adapter mirror the prompt hook's optional semantic add-on
(`search_memory` → if slots are free, `semantic_candidates` with `recall_semantic_max_add=1`,
cosine >= `recall_semantic_min_cos` default 0.55; in-process embedding, no daemon). It needs a Python with `fastembed` installed and
a cached/loadable model; run with `--write-baseline` to write `baseline-semantic.json` separately
so the lexical CI baseline stays untouched.

An adapter implements three methods:

```python
prepare(corpus)                 # ingest records
recall_prompt(query) -> [note_id, ...]          # ordered, may be empty
recall_action(case) -> [note_id, ...]           # path or failure case
```

The bundled `plugin` adapter calls the plugin's public `search_memory` for prompt cases and runs the
real `scripts/action_recall.py` hook process (fresh session/state per case) for action cases, in an
isolated temp project with default config and an empty global-memory directory. Other memory systems
can be compared by writing an adapter (e.g. a plain BM25/embedding baseline or Mem0) — the dataset
and metrics stay the same.

## Baselines (2026-12-21, plugin adapter)

| lane | pos/neg | hit@1 | hit@2 | MRR | prec_inj | dec_acc | F1 | zero_hit | neg_fp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prompt | 73/32 | 0.466 | 0.479 | 0.473 | 0.750 | 0.600 | 0.585 | 0.520 | 0.094 |
| path | 13/5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| failure | 5/5 | 1.000 | 1.000 | 1.000 | 0.833 | 0.900 | 0.909 | 0.000 | 0.200 |
| all | 91/42 | 0.571 | 0.582 | 0.577 | 0.806 | 0.677 | 0.676 | 0.418 | 0.095 |

With `--semantic` (fastembed multilingual MiniLM, prompt lane; path/failure unchanged):

| lane | hit@1 | hit@2 | MRR | prec_inj | dec_acc | F1 | zero_hit | neg_fp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prompt | 0.548 | 0.562 | 0.555 | 0.724 | 0.648 | 0.633 | 0.438 | 0.125 |
| all | 0.637 | 0.648 | 0.643 | 0.779 | 0.714 | 0.708 | 0.352 | 0.119 |

On the private blind OmO suites (2120 notes) at 0.55: helpful hit@1 .305 → .430 (dec_acc .344 → .463,
F1 .459 → .593, neg_fp 0), strict direct hit@1 .220 → .321, hit@2 .294 → .468, F1 .362 → .483,
neg_fp .118 → .216. The cosine threshold sweep showed 0.50 maximizes raw hit but pushes direct
neg_fp to .333; 0.55 is the balance (weighted toward precision). Semantic is a coverage tool, not a
free precision win.

## Caveats

- The corpus is synthetic and small (~57 notes). It is meant to catch behavioural regressions and
  exercise the agent-specific lanes, not to prove real-world usefulness.
- Semantic recall (`fastembed`) is optional and not installed in CI, so paraphrases and Russian-only
  queries against English notes are expected misses in the lexical baseline. Running the same cases
  with semantic recall enabled is a separate local evaluation.
- This benchmark measures recall only. Extraction/reflection quality, skill emergence and whether a
  recalled note changes the agent's decision are covered by `tools/agent_e2e_eval.py` (real Claude,
  manual) and by production recall-feedback judgements, not here.
- Labels were written from the note text and question semantics before running the adapter; the
  first run already exposes real false positives (e.g. a JWT question recalling auth notes, a
  `ModuleNotFoundError: requests` recalling the `voxdata` note) — don't "fix" cases to match the
  implementation.
