"""Unit tests for scripts/memory_core.py (frontmatter, store, index/ranking, state, transcript)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import memory_core as mc

BASE_CFG = dict(mc.DEFAULT_CONFIG, recall_index_cache=False)


def rank_cfg(**over):
    cfg = dict(BASE_CFG)
    cfg.update(over)
    return cfg


# ---------------------------------------------------------------------------
# project slug

def test_slugify_project_matches_claude_code_rule(tmp_path):
    # Claude Code replaces every non-alphanumeric character (dots/underscores included).
    assert mc.slugify_project("/home/pc/Yunona-brain") == "-home-pc-Yunona-brain"
    assert mc.slugify_project("/home/pc/foo.bar_baz") == "-home-pc-foo-bar-baz"


# ---------------------------------------------------------------------------
# frontmatter

def test_parse_frontmatter_basic_and_nested_metadata():
    text = (
        "---\n"
        "name: my-note\n"
        'description: "Quoted: with colon"\n'
        "metadata:\n"
        "  type: feedback\n"
        "  originSessionId: abc-123\n"
        "---\n\n"
        "Body line\n"
    )
    fm, body = mc.parse_frontmatter(text)
    assert fm["name"] == "my-note"
    assert fm["description"] == "Quoted: with colon"
    assert fm["metadata"]["type"] == "feedback"
    assert body.strip() == "Body line"
    assert mc.memory_type(fm) == "feedback"


def test_parse_frontmatter_lists_and_paths():
    text = (
        "---\n"
        "name: ref-note\n"
        "paths: [src/**, lib/a.py]\n"
        "triggers:\n"
        "  - boost\n"
        "  - " + "'quoted trigger'" + "\n"
        "failure_recall: false\n"
        "---\n"
        "Body\n"
    )
    fm, _ = mc.parse_frontmatter(text)
    assert fm["paths"] == ["src/**", "lib/a.py"]
    assert fm["triggers"] == ["boost", "quoted trigger"]
    assert fm["failure_recall"] == "false"


def test_parse_frontmatter_malformed_quoted_scalar_does_not_raise():
    # Unescaped backslashes inside a double-quoted YAML scalar (e.g. Windows paths)
    text = '---\nname: win\ndescription: "path E:\\WSL\\ext4.vhdx here"\n---\nBody\n'
    fm, body = mc.parse_frontmatter(text)
    assert fm["description"].startswith("path E:")
    assert body.strip() == "Body"


def test_parse_frontmatter_no_frontmatter():
    fm, body = mc.parse_frontmatter("just text\nmore")
    assert fm == {}
    assert body == "just text\nmore"


def test_read_memory_entries_skips_index_dotfiles_and_survives_bad_files(env):
    env.add_memory("good-note", "Good description", "Good body")
    (env.memory_dir / ".hidden.md").write_text("---\nname: h\n---\n", encoding="utf-8")
    (env.memory_dir / "broken.md").write_text('---\nname: broken\ndescription: "bad \\q escape"\nmetadata:\n  type: project\n---\nBody\n', encoding="utf-8")
    entries = mc.read_memory_entries(env.memory_dir)
    slugs = {e["slug"]: e for e in entries}
    assert "good-note" in slugs and "broken" in slugs
    assert ".hidden" not in slugs
    assert slugs["good-note"]["type"] == "project"


def test_read_memory_entries_flags(env):
    env.add_memory(
        "flagged-note", "Flagged", "Body",
        extra_fm="auto_recall: false\nfailure_recall: false\nfailure_codes: [CS0234]\n",
    )
    e = mc.read_memory_entries(env.memory_dir)[0]
    assert e["auto_recall"] is False
    assert e["failure_recall"] is False
    assert e["failure_codes"] == ["CS0234"]


# ---------------------------------------------------------------------------
# memory store

def test_write_memory_creates_file_and_index(env):
    p = mc.write_memory(env.memory_dir, "New Fact", "project", "One line summary", "Body text")
    assert p is not None and p.name == "new-fact.md"
    text = p.read_text(encoding="utf-8")
    assert "name: new-fact" in text and "type: project" in text
    assert "Body text" in text
    index = (env.memory_dir / "MEMORY.md").read_text(encoding="utf-8")
    assert "(new-fact.md)" in index and "One line summary" in index


def test_write_memory_rejects_bad_slug_duplicate_and_secret(env):
    assert mc.write_memory(env.memory_dir, "ab", "project", "desc", "body") is None
    assert mc.write_memory(env.memory_dir, "ok-slug", "project", "api_key=sk-abcdefghijklmnop1234", "x") is None
    assert mc.write_memory(env.memory_dir, "ok-slug", "project", "desc", "x") is not None
    assert mc.write_memory(env.memory_dir, "ok-slug", "project", "other", "y") is None


def test_write_memory_truncates_long_body(env):
    p = mc.write_memory(env.memory_dir, "long-note", "reference", "d", "a" * 200, max_body_chars=50)
    body = p.read_text(encoding="utf-8").split("---\n", 2)[2].strip()
    assert len(body) <= 54 and body.endswith("...")


def test_git_commit_initializes_repo_and_is_noop_when_clean(env):
    env.add_memory("first-note", "d", "b")
    assert mc.git_commit(env.memory_dir, "memory: first") is True
    assert (env.memory_dir / ".git").exists()
    assert mc.git_commit(env.memory_dir, "memory: no changes") is False
    env.add_memory("second-note", "d", "b")
    assert mc.git_commit(env.memory_dir, "memory: second") is True


def test_contains_secret():
    assert mc.contains_secret("token: ghp_" + "a" * 30)
    assert not mc.contains_secret("ordinary text about tokens")


# ---------------------------------------------------------------------------
# ranking

@pytest.fixture
def small_corpus(env):
    env.add_memory(
        "lora-rank-collapse",
        "LoRA rank collapse — rank-1 truncation reproduces the failure; direction and norm matter",
        "Diagnostics: the adapter uses ~1.3 of 16 directions. Lowering LoRA rank does not fix it.",
    )
    env.add_memory(
        "gpu-busy-check",
        "Check nvidia-smi before running GPU jobs",
        "The GPU is often busy; verify with nvidia-smi before launching training.",
    )
    env.add_memory(
        "telemetry-export",
        "Telemetry export writes parquet files nightly",
        "Nightly telemetry export writes parquet snapshots to /var/telemetry.",
    )
    env.add_memory(
        "style-tone", "Use informal Russian colleague tone", "Talk like a colleague.",
        mtype="feedback",
    )
    env.add_memory(
        "profile-catchall", "Profile catch-all notes about everything Norway related",
        "Norway fjords and lora rank trivia.", extra_fm="auto_recall: false\n",
    )
    return env


def test_rank_finds_memory_in_small_corpus_with_threshold_scaling(small_corpus):
    cfg = rank_cfg()
    res = mc.rank_memory_entries("почему lora rank collapse", small_corpus.memory_dir, cfg=cfg,
                                 limit=3, state_dir=small_corpus.memory_dir)
    slugs = [m["slug"] for m in res]
    assert slugs and slugs[0] == "lora-rank-collapse"


def test_rank_default_raw_thresholds_miss_small_corpus(small_corpus):
    # Without scaling the absolute defaults (floor 10.0 / idf 4.0) are unreachable at N=3.
    cfg = rank_cfg(recall_threshold_scale=False)
    res = mc.rank_memory_entries("почему lora rank collapse", small_corpus.memory_dir, cfg=cfg,
                                 limit=3, state_dir=small_corpus.memory_dir)
    assert res == []


def test_rank_identifier_query_matches(small_corpus):
    res = mc.rank_memory_entries("nvidia-smi", small_corpus.memory_dir, cfg=rank_cfg(),
                                 limit=3, state_dir=small_corpus.memory_dir)
    assert [m["slug"] for m in res] == ["gpu-busy-check"]


def test_rank_excludes_feedback_and_auto_recall_false(small_corpus):
    for q in ("informal Russian colleague tone", "Norway fjords profile catch-all"):
        res = mc.rank_memory_entries(q, small_corpus.memory_dir, cfg=rank_cfg(),
                                     limit=3, state_dir=small_corpus.memory_dir)
        assert res == []


def test_rank_irrelevant_query_is_silent(small_corpus):
    res = mc.rank_memory_entries("привет, как дела, посмотри проект", small_corpus.memory_dir,
                                 cfg=rank_cfg(), limit=3, state_dir=small_corpus.memory_dir)
    assert res == []


def test_keep_ratio_filters_weaker_candidates(env):
    env.add_memory("alpha-bravo-charlie-delta", "alpha bravo charlie delta pipeline",
                   "alpha bravo charlie delta diagnostics in detail.")
    env.add_memory("alpha-bravo-extra", "alpha bravo export script",
                   "alpha bravo mentioned once in body.")
    env.add_memory("filler-one", "Unrelated weather notes", "Rain and wind expected tomorrow.")
    env.add_memory("filler-two", "Unrelated grocery list", "Milk, bread and apples.")
    floors = dict(recall_threshold_scale=False, recall_min_score=1.0,
                  recall_head_idf_min=0.0, recall_body_rare_idf_min=0.0)
    loose = mc.rank_memory_entries("alpha bravo charlie delta", env.memory_dir,
                                   cfg=rank_cfg(recall_keep_ratio=0.0, **floors), limit=5,
                                   state_dir=env.memory_dir)
    strict = mc.rank_memory_entries("alpha bravo charlie delta", env.memory_dir,
                                    cfg=rank_cfg(recall_keep_ratio=0.6, **floors), limit=5,
                                    state_dir=env.memory_dir)
    assert len(loose) == 2
    assert len(strict) == 1 and strict[0]["slug"] == "alpha-bravo-charlie-delta"


def test_format_recall_budget_and_included(env):
    mem = {
        "slug": "a", "name": "a", "type": "project", "description": "D" * 80,
        "body": "Some long body text " * 40, "path": Path("/tmp/a.md"),
    }
    included: list = []
    out = mc.format_recall([mem], [], max_chars=220, query="body", included=included, excerpt_chars=120)
    assert out.startswith(mc.RECALL_MARKER)
    assert len(out) <= 220
    assert included and included[0][0] == "memory"
    assert mc.format_recall([], [], max_chars=200) == ""


def test_feedback_block_includes_feedback_only(env):
    env.add_memory("style-tone", "Use informal Russian colleague tone", "Be direct and informal.", mtype="feedback")
    env.add_memory("regular-note", "A project note", "Body")
    block = mc.feedback_block(env.memory_dir, 4000)
    assert "informal Russian colleague tone" in block
    assert "A project note" not in block
    assert mc.feedback_block(env.memory_dir, 60).startswith("Standing user feedback")


# ---------------------------------------------------------------------------
# recall state / dedup

def test_recall_state_dedup_and_reset(env):
    import contextlib
    from types import SimpleNamespace

    ctx = mc.Ctx(env.event(), session_id=env.session_id)
    state = mc.load_recall_state(ctx)
    entry = {"slug": "x-note", "mtime_ns": 123}
    mc.recall_mark_seen(state, "memory", entry, "prompt")
    assert mc.recall_seen_recent(state, "memory", "x-note", 123, BASE_CFG, action=True)
    # changed file may be recalled again
    assert not mc.recall_seen_recent(state, "memory", "x-note", 456, BASE_CFG)
    mc.save_recall_state(ctx, state)
    mc.reset_recall_state(ctx, "resume")
    assert mc.load_recall_state(ctx)["seen"]  # resume keeps dedup
    mc.reset_recall_state(ctx, "startup")
    assert not mc.load_recall_state(ctx)["seen"]  # startup clears it


# ---------------------------------------------------------------------------
# transcripts / feedback

def test_analyze_transcript_counts_and_digest(env):
    env.write_transcript([
        {"type": "user", "isMeta": True, "message": {"content": "meta"}},
        {"type": "user", "message": {"content": "сделай lora"}},
        {"type": "assistant", "isSidechain": True, "message": {"content": [{"type": "text", "text": "sidechain"}]}},
        mc_user := {"type": "user", "message": {"content": "продолжай"}},
        {"type": "assistant", "message": {"content": [
            {"type": "text", "text": "Запускаю диагностику lora rank collapse."},
            {"type": "tool_use", "name": "Write", "input": {"file_path": str(env.memory_dir / "x.md")}},
            {"type": "tool_use", "name": "Bash", "input": {"command": "nvidia-smi"}},
        ]}},
        {"type": "assistant", "message": {"content": [
            {"type": "text", "text": "Второй ответ."},
            {"type": "tool_use", "name": "Edit", "input": {"file_path": str(env.project / ".claude/skills/foo/SKILL.md")}},
        ]}},
    ])
    stats, digest = mc.analyze_transcript(env.transcript)
    assert stats["user_prompts"] == 2
    assert stats["assistant_turns"] == 2
    assert stats["tool_uses"] == 3
    assert stats["memory_writes"] == 1
    assert stats["skill_writes"] == 1
    assert "User" in digest and "diagnostics" in digest.lower() or "диагностику" in digest
    assert "sidechain" not in digest


def test_extract_recall_events_and_apply_feedback(env):
    recall_text = (
        "Relevant project memory recalled for this prompt (use if useful, do not mention unless relevant):\n"
        "- [project] lora-rank-collapse: LoRA rank collapse\n"
        "  excerpt about rank"
    )
    env.write_transcript([
        {"type": "user", "message": {"content": "почему lora rank collapse"}},
        {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [recall_text]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Смотрю заметку про rank collapse."}]}},
        {"type": "user", "message": {"content": "дальше"}},
    ])
    events = mc.extract_recall_events(env.transcript, max_events=10)
    assert len(events) == 1
    ev = events[0]
    assert ev["source"] == "prompt"
    assert ev["query"] == "почему lora rank collapse"
    assert ev["recalled"][0]["ref"] == "lora-rank-collapse"
    assert "rank collapse" in ev["followup"]

    ctx = mc.Ctx(env.event(), session_id=env.session_id)
    data = {"recall_feedback": [
        {"event": 1, "kind": "memory", "ref": "lora-rank-collapse", "outcome": "used",
         "evidence": "цитирует заметку", "suggestion": ""},
        {"event": 1, "kind": "memory", "ref": "not-recalled", "outcome": "used"},
        {"event": 9, "kind": "memory", "ref": "lora-rank-collapse", "outcome": "ignored"},
    ]}
    res = mc.apply_recall_feedback(ctx, data, events)
    assert res["logged"] == 1 and res["rejected"] == 2
    recs = env.feedback_records()
    assert recs[-1]["event"] == "judgement"
    assert recs[-1]["outcome"] == "used" and recs[-1]["slug"] == "lora-rank-collapse"


def test_extract_json_variants():
    assert mc.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert mc.extract_json('prefix {"b": [1, 2]} suffix') == {"b": [1, 2]}
    assert mc.extract_json("no json here") is None
    assert mc.extract_json("") is None


def test_session_ledger_roundtrip(env):
    ctx = mc.Ctx(env.event(), session_id=env.session_id)
    assert not mc.is_session_processed(ctx)
    mc.mark_session_processed(ctx, "ok", "summary")
    assert mc.is_session_processed(ctx)
    # transcript grows -> must be treated as unprocessed again
    env.append_transcript({"type": "user", "message": {"content": "more"}})
    assert not mc.is_session_processed(ctx)
