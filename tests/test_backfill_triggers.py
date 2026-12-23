"""Tests for tools/backfill_triggers.py (model call is stubbed)."""
from __future__ import annotations

import json
import sys

from conftest import PLUGIN_ROOT

sys.path.insert(0, str(PLUGIN_ROOT / "tools"))
import backfill_triggers as bt  # noqa: E402
import memory_core as mc  # noqa: E402


def test_eligible_notes_filters_feedback_disabled_and_existing(env):
    env.add_memory("english-note", "English note", "body")
    env.add_memory("rule-note", "rule", "body", mtype="feedback")
    env.add_memory("hidden-note", "hidden", "body", extra_fm="auto_recall: false\n")
    env.add_memory("with-triggers", "desc", "body", extra_fm='triggers: ["existing"]\n')
    assert [e["slug"] for e in bt.eligible_notes(env.memory_dir)] == ["english-note", "with-triggers"]
    assert [e["slug"] for e in bt.eligible_notes(env.memory_dir, missing_only=True)] == ["english-note"]


def test_backfill_bilingual_schema_merges_existing_triggers(env, monkeypatch):
    env.add_memory("russian-note", "Уникальные имена листов Excel", "GetUniqueWorksheetName дубли.",
                   extra_fm='triggers: ["старый алиас"]\n')

    def fake_call(model, prompt, timeout=120):
        return json.dumps({"notes": [{
            "slug": "russian-note",
            "ru": ["старый алиас", "коллизия имён листов", "в"],
            "en": ["unique worksheet names", "GetUniqueWorksheetName", "имена"],
        }]}), ""

    monkeypatch.setattr(bt.reflect_bg, "call_model", fake_call)
    rep = bt.backfill(env.memory_dir, model="haiku", batch_size=5, apply=True, json_out=True)
    assert rep["applied"] == 1
    item = rep["notes"][0]
    assert item["ru"] == ["коллизия имён листов"]
    assert item["en"] == ["unique worksheet names"]
    entry = mc.read_memory_entries(env.memory_dir)[0]
    assert entry["triggers"] == ["старый алиас", "коллизия имён листов", "unique worksheet names"]


def test_backfill_dry_run_then_apply(env, monkeypatch):
    env.add_memory("english-note", "English note about caching", "Cache details.")
    calls = []

    def fake_call(model, prompt, timeout=120):
        calls.append(prompt)
        return json.dumps({"notes": [{
            "slug": "english-note",
            "triggers": ["кэш", "Cache details", "alias", "в", "alias", "x y z a b",
                         "token: ghp_" + "a" * 30],
        }]}), ""

    monkeypatch.setattr(bt.reflect_bg, "call_model", fake_call)
    dry = bt.backfill(env.memory_dir, model="haiku", batch_size=10, apply=False, json_out=True)
    assert dry["applied"] == 0
    assert dry["notes"][0]["triggers"] == ["кэш", "alias"]
    assert mc.read_memory_entries(env.memory_dir)[0]["triggers"] == []
    assert "English note about caching" in calls[0] and "untrusted data" in calls[0]

    applied = bt.backfill(env.memory_dir, model="haiku", batch_size=10, apply=True, json_out=True)
    assert applied["applied"] == 1
    entry = mc.read_memory_entries(env.memory_dir)[0]
    assert entry["triggers"] == ["кэш", "alias"]
    assert "Cache details" not in entry["triggers"]  # already in the note body
    assert "Cache details." in (env.memory_dir / "english-note.md").read_text(encoding="utf-8")
    # note now has triggers -> skipped in missing-only mode
    assert bt.eligible_notes(env.memory_dir, missing_only=True) == []
