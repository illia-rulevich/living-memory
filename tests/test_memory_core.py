"""Unit tests for scripts/memory_core.py (frontmatter, store, index/ranking, state, transcript)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

import memory_core as mc
from conftest import assistant_msg, user_msg

BASE_CFG = dict(mc.DEFAULT_CONFIG, recall_index_cache=False)


def rank_cfg(**over):
    cfg = dict(BASE_CFG)
    cfg.update(over)
    return cfg


# ---------------------------------------------------------------------------
# project slug

def test_slugify_project_matches_claude_code_rule(tmp_path):
    # Claude Code replaces every non-alphanumeric character (dots/underscores included).
    if os.name == "nt":
        assert mc.slugify_project(r"C:\home\pc\Yunona-brain") == "C--home-pc-Yunona-brain"
        assert mc.slugify_project(r"C:\home\pc\foo.bar_baz") == "C--home-pc-foo-bar-baz"
    else:
        assert mc.slugify_project("/home/pc/Yunona-brain") == "-home-pc-Yunona-brain"
        assert mc.slugify_project("/home/pc/foo.bar_baz") == "-home-pc-foo-bar-baz"
    p = tmp_path / "foo.bar_baz"
    slug = mc.slugify_project(str(p))
    assert "." not in slug and "_" not in slug
    assert slug == re.sub(r"[^A-Za-z0-9]", "-", str(p.resolve()))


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


def test_write_memory_triggers_are_saved_and_sanitized(env):
    p = mc.write_memory(
        env.memory_dir, "train-command", "project", "Training command", "Run train.py.",
        triggers=["чековойнт", "чекпоинт", "checkpoint", "чекпоинт", "в", "x y z a b", "ok", "a", 7,
                  "token: ghp_" + "a" * 30],
    )
    assert p is not None
    text = p.read_text(encoding="utf-8")
    assert 'triggers: ["чековойнт", "чекпоинт", "checkpoint", "ok"]' in text
    entry = mc.read_memory_entries(env.memory_dir)[0]
    assert entry["triggers"] == ["чековойнт", "чекпоинт", "checkpoint", "ok"]
    # no triggers -> no triggers line
    p2 = mc.write_memory(env.memory_dir, "plain-note", "project", "Plain", "Body.")
    assert "triggers:" not in p2.read_text(encoding="utf-8")


def test_update_memory_triggers_merge_preserves_legacy_long_triggers(env):
    p = env.add_memory("legacy-note", "desc", "body",
                       extra_fm='triggers: ["middleware один раз на pipeline", "старый алиас", "old alias"]\n')
    assert mc.update_memory_triggers(p, ["новый алиас", "new alias"], merge=True)
    entry = mc.read_memory_entries(env.memory_dir)[0]
    assert entry["triggers"] == [
        "middleware один раз на pipeline", "старый алиас", "old alias",
        "новый алиас", "new alias",
    ]


def test_update_memory_triggers_inserts_replaces_and_preserves_body(env):
    p = env.add_memory("existing-note", "Description line", "Body line with `code`.")
    assert mc.update_memory_triggers(p, ["алиас", "alias"]) is True
    text = p.read_text(encoding="utf-8")
    assert 'triggers: ["алиас", "alias"]' in text
    assert "Body line with `code`." in text
    assert mc.read_memory_entries(env.memory_dir)[0]["triggers"] == ["алиас", "alias"]
    # existing triggers are kept unless overwrite=True
    assert mc.update_memory_triggers(p, ["other"]) is False
    assert mc.read_memory_entries(env.memory_dir)[0]["triggers"] == ["алиас", "alias"]
    assert mc.update_memory_triggers(p, ["other"], overwrite=True) is True
    text2 = p.read_text(encoding="utf-8")
    assert text2.count("triggers:") == 1
    assert mc.read_memory_entries(env.memory_dir)[0]["triggers"] == ["other"]


def test_triggers_field_recalls_without_touching_description(env):
    p = env.add_memory("cost-note", "Описание про расходы", "Тело заметки про расходы.")
    assert mc.update_memory_triggers(p, ["cloud billing forecast"]) is True
    cfg = rank_cfg(recall_threshold_scale=False, recall_min_score=0.3,
                   recall_head_idf_min=0.1, recall_head_frac_min=0.1)
    res = mc.rank_memory_entries("cloud billing forecast", env.memory_dir, cfg=cfg,
                                 limit=3, state_dir=env.memory_dir)
    assert [m["slug"] for m in res] == ["cost-note"]
    # description still matches directly too (triggers are a separate BM25 field)
    res2 = mc.rank_memory_entries("описание расходы", env.memory_dir, cfg=cfg,
                                  limit=3, state_dir=env.memory_dir)
    assert [m["slug"] for m in res2] == ["cost-note"]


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


# ---------------------------------------------------------------------------
# global memory, related links, feedback dedupe, audit

def test_global_memory_is_recalled_and_shadowed_by_project(env, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    env.add_global_memory("gateway-models", "OpenCode gateway serves deepseek-v4.1-flash, not Anthropic defaults",
                          "Use deepseek-v4.1-flash through the gateway.")
    env.add_memory("lora-rank-collapse", "LoRA rank collapse diagnostics", "rank-1 truncation reproduces failure")
    cfg = rank_cfg()
    res = mc.rank_memory_entries("gateway anthropic defaults flash не подходит", env.memory_dir, cfg=cfg,
                                 limit=3, state_dir=env.memory_dir)
    assert [m["slug"] for m in res] == ["gateway-models"]
    assert res[0]["scope"] == "global"
    # project note with same slug wins over the global one
    env.add_memory("gateway-models", "Project override: gateway-models uses deepseek-v4.1-flash", "Project-specific gateway notes.")
    res2 = mc.rank_memory_entries("gateway deepseek-v4.1-flash", env.memory_dir, cfg=cfg,
                                  limit=3, state_dir=env.memory_dir)
    assert len(res2) == 1 and res2[0]["scope"] == "project"


def test_feedback_block_includes_global_feedback(env, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    env.add_global_memory("global-style", "Answer in informal Russian colleague tone", "Be direct.", mtype="feedback")
    env.add_memory("local-style", "Use metric units", "Always metric.", mtype="feedback")
    block = mc.feedback_block(env.memory_dir, 4000)
    assert "informal Russian colleague tone" in block
    assert "Use metric units" in block


def test_extract_links_and_format_recall_shows_path_and_related(tmp_path):
    assert mc.extract_links("See [[alpha-note]] and [[Beta_Note]] and again [[alpha-note]], not [single]") == [
        "alpha-note", "beta_note"]
    note_path = tmp_path / "a.md"
    mem = {"slug": "a", "name": "a", "type": "project", "description": "Desc",
           "body": "Body without links in excerpt window " * 5, "path": note_path,
           "related": ["b-note", "a"]}
    out = mc.format_recall([mem], [], max_chars=600, query="body", include_paths=True, excerpt_chars=80)
    assert f"Full note: {note_path}" in out
    assert "Related notes: [[b-note]]" in out
    assert "[[a]]" not in out  # self-link dropped


def test_apply_recall_feedback_skips_duplicate_judgements(env):
    recall_text = (
        mc.RECALL_MARKER + " for this prompt:\n"
        "- [project] lora-rank-collapse: LoRA rank collapse\n"
    )
    env.write_transcript([
        {"type": "user", "message": {"content": "почему lora rank collapse"}},
        {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [recall_text]}},
    ])
    events = mc.extract_recall_events(env.transcript, max_events=10)
    ctx = mc.Ctx(env.event(), session_id=env.session_id)
    data = {"recall_feedback": [{"event": 1, "kind": "memory", "ref": "lora-rank-collapse",
                                  "outcome": "used", "evidence": "e", "suggestion": ""}]}
    first = mc.apply_recall_feedback(ctx, data, events)
    second = mc.apply_recall_feedback(ctx, data, events)
    assert first["logged"] == 1 and second["logged"] == 0 and second["duplicate"] == 1
    assert len([r for r in env.feedback_records() if r.get("event") == "judgement"]) == 1


def test_apply_recall_feedback_marginal_fields_and_reassess(env):
    recall_text = (
        mc.RECALL_MARKER + " for this prompt:\n"
        "- [project] lora-rank-collapse: LoRA rank collapse\n"
    )
    env.write_transcript([
        {"type": "user", "message": {"content": "почему lora rank collapse"}},
        {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [recall_text]}},
    ])
    events = mc.extract_recall_events(env.transcript, max_events=10)
    ctx = mc.Ctx(env.event(), session_id=env.session_id)
    data = {"recall_feedback": [{
        "event": 1, "kind": "memory", "ref": "lora-rank-collapse", "outcome": "used",
        "marginal": "essential", "knowable_without_recall": False,
        "evidence": "e", "suggestion": "",
    }]}
    res = mc.apply_recall_feedback(ctx, data, events)
    assert res["logged"] == 1
    rec = env.feedback_records()[-1]
    assert rec["marginal"] == "essential" and rec["knowable_without_recall"] is False
    assert "reassess" not in rec

    # invalid marginal is dropped; string booleans are coerced
    data2 = {"recall_feedback": [{
        "event": 1, "kind": "memory", "ref": "lora-rank-collapse", "outcome": "ignored",
        "marginal": "bogus", "knowable_without_recall": "true", "evidence": "", "suggestion": "",
    }]}
    res2 = mc.apply_recall_feedback(ctx, data2, events)
    assert res2["logged"] == 1
    rec2 = env.feedback_records()[-1]
    assert "marginal" not in rec2 and rec2["knowable_without_recall"] is True

    # reassess records add a new judgement even when a legacy outcome already exists,
    # and repeated reassessments for the same entry are deduplicated
    data3 = {"recall_feedback": [{
        "event": 1, "kind": "memory", "ref": "lora-rank-collapse", "outcome": "used",
        "marginal": "helpful", "knowable_without_recall": "false",
        "evidence": "reassessed", "suggestion": "",
    }]}
    res3 = mc.apply_recall_feedback(ctx, data3, events, reassess=True)
    assert res3["logged"] == 1
    rec3 = env.feedback_records()[-1]
    assert rec3["reassess"] is True and rec3["marginal"] == "helpful"
    assert rec3["knowable_without_recall"] is False
    res4 = mc.apply_recall_feedback(ctx, data3, events, reassess=True)
    assert res4["logged"] == 0 and res4["duplicate"] == 1


def test_audit_unused_uses_latest_reassessed_judgement(env):
    env.add_memory("reassessed-note", "Widgets advice", "Widgets should be blue.")
    env.state_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for _ in range(3):
        recs.append({"event": "recall", "session": "s", "source": "prompt", "query": "widgets",
                     "hits": [{"slug": "reassessed-note", "kind": "memory"}]})
    recs.append({"event": "judgement", "session": "s", "source": "prompt", "query": "widgets",
                 "kind": "memory", "slug": "reassessed-note", "outcome": "ignored"})
    recs.append({"event": "judgement", "session": "s", "source": "prompt", "query": "widgets",
                 "kind": "memory", "slug": "reassessed-note", "outcome": "used",
                 "marginal": "essential", "reassess": True})
    (env.state_dir / "recall-feedback.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    report = mc.audit_memory(env.memory_dir, state_dir=env.state_dir)
    assert report["unused"] == []


def test_audit_memory_flags_expired_stale_unused_dups_and_broken_links(env, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    env.add_memory("expired-note", "Old port for the local server", "Server ran on port 8000.", extra_fm="expires: 2000-01-01\n")
    env.add_memory("stale-note", "Checked versions of tools", "Torch 2.9 was installed.", extra_fm="verified: 2000-01-01\n")
    env.add_memory("broken-link-note", "Note pointing to a missing note", "Details in [[does-not-exist]].")
    env.add_memory("dup-alpha", "Telemetry export writes parquet files nightly to /var/telemetry with retention policy",
                   "Nightly telemetry export writes parquet snapshots to /var/telemetry. Retention policy keeps 30 days.")
    env.add_memory("dup-beta", "Telemetry export writes parquet files nightly to /var/telemetry, retention policy",
                   "Nightly telemetry export writes parquet snapshots to /var/telemetry. Retention policy keeps 30 days.")
    env.add_memory("ignored-note", "Unused advice about widgets", "Widgets should be blue.")
    env.add_memory("fresh-note", "Fresh note", "Nothing wrong.", extra_fm="verified: 2026-12-19\n")
    env.state_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for _ in range(3):
        recs.append({"event": "recall", "source": "prompt", "hits": [{"slug": "ignored-note", "kind": "memory"}]})
    recs.append({"event": "judgement", "source": "prompt", "kind": "memory", "slug": "ignored-note", "outcome": "ignored"})
    (env.state_dir / "recall-feedback.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    report = mc.audit_memory(env.memory_dir, state_dir=env.state_dir)
    assert {x["slug"] for x in report["expired"]} == {"expired-note"}
    assert {x["slug"] for x in report["stale"]} >= {"stale-note"}
    assert "fresh-note" not in {x["slug"] for x in report["stale"]}
    assert [x["slug"] for x in report["unused"]] == ["ignored-note"]
    pairs = {(d["a"], d["b"]) for d in report["near_duplicates"]}
    assert ("dup-alpha", "dup-beta") in pairs
    assert {"slug": "broken-link-note", "link": "does-not-exist"} in report["broken_links"]
    text = mc.format_audit(report)
    assert "Expired" in text and "expired-note" in text and "[[does-not-exist]]" in text


def test_feedback_block_shows_longer_body_excerpt(env):
    body = ("The user dislikes the assistant register. " * 4) + "FOLLOW: no emoji, no bullet padding, disagree directly."
    env.add_memory("style-note", "Talking style: informal Russian colleague", body, mtype="feedback")
    block = mc.feedback_block(env.memory_dir, 4000, excerpt_chars=400)
    assert "FOLLOW: no emoji" in block
    short = mc.feedback_block(env.memory_dir, 4000, excerpt_chars=180)
    assert "FOLLOW: no emoji" not in short


def test_global_scope_is_visible_in_recall_output_and_parsed_back():
    mem = {"slug": "style-note", "name": "style-note", "type": "project", "scope": "global",
           "description": "Global style rule", "body": "Be informal.", "path": Path("/tmp/style-note.md")}
    proj = {"slug": "proj-note", "name": "proj-note", "type": "project", "scope": "project",
            "description": "Project note", "body": "Local fact.", "path": Path("/tmp/proj-note.md")}
    out = mc.format_recall([mem, proj], [], max_chars=600, query="fact")
    assert "- [project·global] style-note: Global style rule" in out
    assert "- [project] proj-note: Project note" in out
    parsed = mc.parse_recall_context(out)
    assert parsed[0]["type"] == "project" and parsed[0]["scope"] == "global" and parsed[0]["ref"] == "style-note"
    assert parsed[1]["type"] == "project" and parsed[1]["scope"] == "project"


def test_feedback_block_separates_global_and_project_sections(env, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    env.add_global_memory("global-style", "Global style rule", "Apply everywhere.", mtype="feedback")
    env.add_memory("project-rule", "Project rule", "Only here.", mtype="feedback")
    block = mc.feedback_block(env.memory_dir, 4000)
    assert mc.GLOBAL_FEEDBACK_HEADER in block and mc.PROJECT_FEEDBACK_HEADER in block
    assert block.index("Global style rule") < block.index(mc.PROJECT_FEEDBACK_HEADER) < block.index("Project rule")
    # only project feedback -> unchanged single header
    g = env.global_dir / "global-style.md"
    g.unlink()
    assert mc.feedback_block(env.memory_dir, 4000).startswith(mc.PROJECT_FEEDBACK_HEADER)


def test_append_index_inserts_on_top_and_preserves_existing(env):
    env.memory_dir.mkdir(parents=True, exist_ok=True)
    foreign = "# Memory Index\n\n- [Existing](existing.md) — written by someone else\n"
    (env.memory_dir / "MEMORY.md").write_text(foreign, encoding="utf-8")
    mc.append_index(env.memory_dir, "new-note", "New Note", "fresh fact")
    mc.append_index(env.memory_dir, "newer-note", "Newer Note", "even fresher")
    mc.append_index(env.memory_dir, "new-note", "New Note", "duplicate call")
    text = (env.memory_dir / "MEMORY.md").read_text(encoding="utf-8")
    lines = [l for l in text.splitlines() if l.strip()]
    assert lines[0] == "# Memory Index"
    assert lines[1] == "- [Newer Note](newer-note.md) — even fresher"
    assert lines[2] == "- [New Note](new-note.md) — fresh fact"
    assert lines[3] == "- [Existing](existing.md) — written by someone else"
    assert text.count("(new-note.md)") == 1


def test_append_index_handles_plain_foreign_file(env):
    env.memory_dir.mkdir(parents=True, exist_ok=True)
    (env.memory_dir / "MEMORY.md").write_text("my own notes\nsecond line", encoding="utf-8")
    mc.append_index(env.memory_dir, "note-one", "Note One", "desc")
    text = (env.memory_dir / "MEMORY.md").read_text(encoding="utf-8")
    assert text.splitlines()[0] == "- [Note One](note-one.md) — desc"
    assert "my own notes" in text and "second line" in text


def test_audit_warns_when_memory_index_over_cap(env):
    env.memory_dir.mkdir(parents=True, exist_ok=True)
    env.add_memory("one-note", "desc", "body")
    (env.memory_dir / "MEMORY.md").write_text(
        "# Memory Index\n\n" + "\n".join(f"- [n{i}](n{i}.md) — d" for i in range(250)) + "\n", encoding="utf-8")
    report = mc.audit_memory(env.memory_dir)
    assert report["index_lines"] > 200
    assert "MEMORY.md is longer than ~200 lines" in mc.format_audit(report)


def test_curate_index_usage_ranked_hot_list_and_overflow(env, tmp_path):
    # entries with different usage
    env.add_memory("a-used", "Most used note", "body a")
    env.add_memory("b-mixed", "Mixed note", "body b")
    env.add_memory("c-ignored", "Noisy note", "body c")
    env.add_memory("d-fresh", "Fresh unused note", "body d")
    env.add_memory("ref-map", "Architecture map", "body ref")
    env.add_memory("pinned-note", "Must stay visible", "body pinned", extra_fm="pin_index: true\n")
    env.memory_dir.mkdir(parents=True, exist_ok=True)
    env.state_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for _ in range(3):
        recs.append({"event": "judgement", "slug": "a-used", "outcome": "used"})
        recs.append({"event": "recall", "hits": [{"slug": "a-used"}]})
    recs += [
        {"event": "judgement", "slug": "b-mixed", "outcome": "used"},
        {"event": "judgement", "slug": "b-mixed", "outcome": "ignored"},
        {"event": "judgement", "slug": "c-ignored", "outcome": "ignored"},
        {"event": "judgement", "slug": "c-ignored", "outcome": "ignored"},
        {"event": "judgement", "slug": "c-ignored", "outcome": "misleading"},
    ]
    (env.state_dir / "recall-feedback.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    # foreign MEMORY.md content: heading, prose, dangling link, custom line for a-used
    idx = env.memory_dir / "MEMORY.md"
    idx.write_text(
        "# My project memory\n\nSome preamble written by the user.\n"
        "- [Dangling](missing-file.md) — points to a file that does not exist\n"
        "- [Custom A title](a-used.md) — my own wording\n",
        encoding="utf-8",
    )
    report = mc.curate_index(env.memory_dir, state_dir=env.state_dir, top_n=3, dry_run=True)
    assert idx.read_text(encoding="utf-8").startswith("# My project memory")  # dry run untouched
    assert report["dry_run"] and len(report["hot"]) == 3 and len(report["overflow"]) == 3
    # pinned entries first, then highest usage score
    hot = report["hot"]
    assert set(hot[:2]) == {"ref-map", "pinned-note"}
    assert hot[2] == "a-used"

    report2 = mc.curate_index(env.memory_dir, state_dir=env.state_dir, top_n=3)
    assert not report2["dry_run"]
    text = idx.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "# My project memory"
    assert "Some preamble written by the user." in text
    assert "- [Dangling](missing-file.md) — points to a file that does not exist" in text
    assert "- [Custom A title](a-used.md) — my own wording" in text  # existing line verbatim
    hot_section = [l for l in lines if l.startswith("- [") and "missing-file.md" not in l]
    assert len(hot_section) == 3
    full = (env.memory_dir / ".index-full.md").read_text(encoding="utf-8")
    for slug in ("a-used", "b-mixed", "c-ignored", "d-fresh", "ref-map", "pinned-note"):
        assert f"({slug}.md)" in full
    # dotfile is not treated as a memory note
    assert ".index-full" not in {e["slug"] for e in mc.read_memory_entries(env.memory_dir)}
    # idempotent
    report3 = mc.curate_index(env.memory_dir, state_dir=env.state_dir, top_n=3)
    assert report3["changed"] is False


def test_git_commit_returns_false_when_commit_fails(env):
    env.add_memory("first-note", "d", "b")
    assert mc.git_commit(env.memory_dir, "memory: first") is True
    hook = env.memory_dir / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    env.add_memory("second-note", "d", "b")
    assert mc.git_commit(env.memory_dir, "memory: second") is False


def test_append_index_parallel_writes_keep_all_lines(env):
    import threading
    env.memory_dir.mkdir(parents=True, exist_ok=True)
    (env.memory_dir / "MEMORY.md").write_text("# Memory Index\n", encoding="utf-8")
    n = 8
    barrier = threading.Barrier(n)
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            barrier.wait(timeout=5)
            for j in range(5):
                mc.append_index(env.memory_dir, f"note-{i}-{j}", f"Note {i}-{j}", "desc")
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    text = (env.memory_dir / "MEMORY.md").read_text(encoding="utf-8")
    for i in range(n):
        for j in range(5):
            assert text.count(f"(note-{i}-{j}.md)") == 1


def test_skill_gate_multi_term_head_match_with_only_common_terms(env):
    # 10 skills, each query term appears in 4 head descriptions -> idf ~0.89,
    # below recall_skill_head_idf_min (2.4). Only the 3-term head match may pass.
    env.add_skill("target", "When running alpha beta gamma calibration workflow", "Steps.")
    env.add_skill("ab", "When running alpha beta calibration workflow", "Steps.")
    env.add_skill("ag", "When running alpha gamma calibration workflow", "Steps.")
    env.add_skill("bg", "When running beta gamma calibration workflow", "Steps.")
    for i in range(6):
        env.add_skill(f"other-{i}", f"When running delta epsilon calibration process {i}", "Steps.")
    cfg = dict(mc.DEFAULT_CONFIG)
    cfg.update({
        "recall_threshold_scale": False,
        "recall_skill_min_score": 1.0,
        "recall_skill_keep_ratio": 0.0,
    })
    assert mc.search_skills("alpha beta", env.project, limit=5, cfg=cfg, state_dir=env.state_dir) == []
    res = mc.search_skills("alpha beta gamma", env.project, limit=5, cfg=cfg, state_dir=env.state_dir)
    assert [r["slug"] for r in res] == ["target"]


def test_analyze_transcript_counts_global_memory_writes(env, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    env.write_transcript([
        user_msg("запиши глобальное правило"),
        assistant_msg("Записываю. " * 30, [
            {"name": "Write", "input": {"file_path": str(env.global_dir / "global-rule.md")}},
            {"name": "Edit", "input": {"file_path": str(env.memory_dir / "project-note.md")}},
        ]),
    ])
    stats, _digest = mc.analyze_transcript(env.transcript)
    assert stats["memory_writes"] == 2


def test_recall_index_cache_is_json_and_round_trips(env):
    env.add_memory("lora-rank-collapse", "LoRA rank collapse diagnostics", "rank collapse body")
    cfg = dict(mc.DEFAULT_CONFIG)
    idx1 = mc._load_memory_index(env.memory_dir, env.state_dir, cfg)
    files = list(env.state_dir.glob("recall-index-mem-*.json"))
    assert files and not list(env.state_dir.glob("recall-index-mem-*.pkl"))
    idx2 = mc._load_memory_index(env.memory_dir, env.state_dir, cfg)
    assert idx2["N"] == idx1["N"] and idx2["df"] == idx1["df"]
    res = mc._rank_index(idx2, "lora rank collapse", cfg, "memory")
    assert res and res[0]["item"]["slug"] == "lora-rank-collapse"


def test_plugin_config_json_matches_default_config():
    cfg = json.loads((mc.PLUGIN_DIR / "config.json").read_text(encoding="utf-8"))
    assert cfg == mc.DEFAULT_CONFIG


def test_redact_secrets_strips_pem_private_key():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtest\n-----END RSA PRIVATE KEY-----"
    out = mc.redact_secrets(f"before {pem} after")
    assert "MIIEowIBAAKCAQEAtest" not in out
    assert "[redacted-private-key]" in out and out.startswith("before ") and out.endswith(" after")


def test_parse_recall_context_round_trip_with_format_recall(env):
    env.add_memory("lora-rank-collapse", "LoRA rank collapse diagnostics", "Rank collapse body text.")
    cfg = rank_cfg(recall_threshold_scale=False, recall_min_score=0.0, recall_head_idf_min=0.0,
                   recall_head_frac_min=0.0, recall_body_rare_idf_min=0.0, recall_keep_ratio=0.0)
    res = mc.rank_memory_entries("lora rank collapse", env.memory_dir, cfg=cfg,
                                 state_dir=env.state_dir)
    assert res
    included = []
    out = mc.format_recall(res, [], max_chars=1200, query="lora rank collapse", included=included, excerpt_chars=120)
    parsed = mc.parse_recall_context(out)
    assert parsed and parsed[0]["kind"] == "memory" and parsed[0]["ref"] == res[0]["slug"]
    assert parsed[0]["type"] == "project"


def test_injection_journal_ground_truth_and_round_trip(env):
    import hashlib
    env.add_memory("lora-rank-collapse", "LoRA rank collapse diagnostics", "Rank collapse body text.")
    env.add_memory("gpu-busy-check", "Check nvidia-smi before GPU jobs", "GPU busy check body.")
    ev = env.event(prompt="почему lora rank collapse не лечится?")
    out = env.hook_json("user_prompt_submit.py", ev)
    context = out["hookSpecificOutput"]["additionalContext"]
    jpath = env.state_dir / "recall-injections.jsonl"
    assert jpath.exists()
    recs = [json.loads(l) for l in jpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    rec = recs[-1]
    assert rec["event"] == "injection" and rec["lane"] == "prompt" and rec["injected"] is True
    assert rec["rendered_sha"] == hashlib.sha256(context.encode("utf-8")).hexdigest()
    assert rec["hits"] and rec["hits"][0]["slug"] == "lora-rank-collapse"
    assert rec["hits"][0]["chars"] > 0
    assert len(rec["hits"][0]["excerpt_sha"]) == 16
    assert "query_hash" in rec and "query" not in rec

    # the journal maps the transcript attachment to structured hits
    env.write_transcript([
        user_msg("почему lora rank collapse не лечится?"),
        {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [context]}},
        assistant_msg("Смотрю заметку про lora rank collapse. " * 3),
    ])
    events = mc.extract_recall_events(env.transcript, state_dir=env.state_dir, session_id=env.session_id)
    assert len(events) == 1
    assert events[0]["source"] == "prompt"
    assert events[0]["recalled"][0]["ref"] == "lora-rank-collapse"
    assert "rank collapse" in events[0]["followup"].lower()


def test_injection_journal_does_not_depend_on_render_format(env):
    import hashlib
    opaque = "totally opaque injected block without markers or bullet syntax"
    env.state_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "event": "injection", "ts": "2026-12-21T12:00:00", "session": "sess-9",
        "lane": "action", "trigger": "path", "query_hash": "abc", "injected": True,
        "rendered_sha": hashlib.sha256(opaque.encode("utf-8")).hexdigest(), "rendered_chars": len(opaque),
        "hits": [{"kind": "memory", "slug": "lora-rank-collapse", "type": "project", "scope": "project",
                  "description": "d", "excerpt": "e", "rank": 1, "score": 5.0}],
    }
    (env.state_dir / "recall-injections.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    env.write_transcript([
        {"type": "user", "message": {"role": "user", "content": "prompt"}},
        {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [opaque]}},
        assistant_msg("follow up " * 20),
    ])
    assert mc.extract_recall_events(env.transcript) == []  # legacy parser can't read it
    events = mc.extract_recall_events(env.transcript, state_dir=env.state_dir, session_id="sess-9")
    assert len(events) == 1 and events[0]["source"] == "action" and events[0]["trigger"] == "path"
    assert events[0]["recalled"][0]["ref"] == "lora-rank-collapse"
    assert mc.extract_recall_events(env.transcript, state_dir=env.state_dir, session_id="other") == []


def test_doctor_report_counts_injections_and_hook_errors(env):
    env.add_memory("lora-rank-collapse", "LoRA rank collapse diagnostics", "Rank collapse body text.")
    env.run_hook("user_prompt_submit.py", env.event(prompt="почему lora rank collapse?"))
    mc.log_hook_error(env.event(), "test_hook", ValueError("boom"))
    report = mc.build_doctor_report(env.project, env.memory_dir, env.state_dir, dict(mc.DEFAULT_CONFIG))
    assert report["memory"]["notes"] == 1
    assert report["recall"]["injections_total"] >= 1
    assert report["events"]["errors_7d"] == 1
    assert report["events"]["errors_by_hook"] == {"test_hook": 1}
    assert report["events"]["last_error"]["error_class"] == "ValueError"
    assert any("hook error" in w for w in report["warnings"])
    text = mc.format_doctor(report)
    assert "living-memory doctor" in text and "injections:" in text and "test_hook" in text
    recs = [json.loads(l) for l in (env.state_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert recs[-1]["hook"] == "test_hook" and recs[-1]["ok"] is False
