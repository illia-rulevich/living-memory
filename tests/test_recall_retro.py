"""Tests for tools/recall_retro.py — missed-recall retrospective audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from conftest import PLUGIN_ROOT

sys.path.insert(0, str(PLUGIN_ROOT / "tools"))
import recall_retro as rr  # noqa: E402
import memory_core as mc  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def claude_transcript(path: Path, tool_file: Path) -> None:
    _write_jsonl(path, [
        {"type": "user", "timestamp": "2026-12-19T10:00:00Z",
         "message": {"role": "user", "content": "как собрать датасет?"}},
        {"type": "assistant", "timestamp": "2026-12-19T10:00:01Z", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": tool_file.as_posix()}},
        ]}},
        {"type": "user", "timestamp": "2026-12-19T10:00:02Z", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "file contents"},
        ]}},
        {"type": "user", "timestamp": "2026-12-19T10:00:03Z", "message": {"role": "user",
         "content": "This session is being continued from a previous conversation that ran out of context."}},
        {"type": "user", "timestamp": "2026-12-19T10:00:04Z", "isMeta": True,
         "message": {"role": "user", "content": "meta note about synthesis"}},
        {"type": "user", "timestamp": "2026-12-19T10:00:05Z",
         "message": {"role": "user", "content": "а теперь про lora rank collapse"}},
        {"type": "assistant", "timestamp": "2026-12-19T10:00:06Z", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t2", "name": "Bash",
             "input": {"command": "ls /home/pc/proj/scripts/build_manifest.py"}},
        ]}},
    ])


def omo_transcript(path: Path) -> None:
    _write_jsonl(path, [
        {"type": "message", "timestamp": 1795000000000, "inputSource": "interactive",
         "message": {"role": "user", "content": [{"type": "text", "text": "проверь сборку датасета и манифест"}]}},
        {"type": "message", "timestamp": 1795000001000,
         "message": {"role": "assistant", "content": [
             {"type": "toolCall", "id": "c1", "name": "eval", "arguments": {
                 "language": "js", "summary": "Inspect dataset manifest",
                 "code": "const fs = require('fs'); console.log(fs.readdirSync('/home/pc/proj')); "
                         "// synth_clean_train.jsonl and build_manifest.py"}},
             {"type": "toolCall", "id": "c2", "name": "todo", "arguments": {"op": "init"}},
         ]}},
    ])


def _setup(env, tmp_path):
    env.add_memory(
        "dataset-manifest-note",
        "Dataset manifest build: synth_clean_train.jsonl comes from build_manifest.py",
        "synth_clean_train.jsonl is assembled by scripts/build_manifest.py; verified against verdicts.",
    )
    env.add_memory(
        "lora-rank-collapse",
        "LoRA rank collapse: rank-1 truncation reproduces the failure",
        "The adapter uses ~1.3 of 16 directions; lowering rank does not fix it.",
    )
    env.add_memory(
        "feedback-rule", "Always keep the manifest sorted", "Sorted output matters.", mtype="feedback",
    )
    env.add_memory(
        "disabled-note", "Hidden note about synth_clean_train.jsonl", "Manifest details here.",
        extra_fm="auto_recall: false\n",
    )
    return env


def test_parse_transcripts_formats_and_skips(env, tmp_path):
    ct = tmp_path / "claude.jsonl"
    ot = tmp_path / "omo.jsonl"
    tool_file_posix = Path("/home/pc/proj/synth_clean_train.jsonl").as_posix()
    claude_transcript(ct, Path("/home/pc/proj/synth_clean_train.jsonl"))
    omo_transcript(ot)
    fmt, turns = rr.parse_transcript(ct)
    assert fmt == "claude"
    assert [t["prompt"] for t in turns] == ["как собрать датасет?", "а теперь про lora rank collapse"]
    assert [c["kind"] for c in turns[0]["calls"]] == ["file"]
    assert turns[0]["calls"][0]["paths"] == [str(tool_file_posix)]
    assert [c["kind"] for c in turns[1]["calls"]] == ["shell"]
    fmt2, turns2 = rr.parse_transcript(ot)
    assert fmt2 == "omo"
    assert len(turns2) == 1 and turns2[0]["prompt"].startswith("проверь сборку")
    kinds = [c["kind"] for c in turns2[0]["calls"]]
    assert kinds == ["shell"]  # todo is skipped


def test_audit_flags_missed_memory_on_claude_transcript(env, tmp_path):
    _setup(env, tmp_path)
    ct = tmp_path / "claude.jsonl"
    claude_transcript(ct, Path("/home/pc/proj/synth_clean_train.jsonl"))
    report = rr.audit(env.memory_dir, [ct], cfg=dict(mc.DEFAULT_CONFIG), limit=2, min_score=3.0)
    cands = report["candidates"]
    assert cands and all(c["memory"] == "dataset-manifest-note" for c in cands)
    c = next(x for x in cands if x["prompt"] == "как собрать датасет?")
    assert c["recalled"] == []
    assert any(e.startswith("path:") for e in c["evidence"])
    assert c["ts"] == "2026-12-19T10:00:00Z"
    # recalled memory (2nd prompt recalls lora note) and feedback/disabled notes are excluded
    assert all(x["memory"] not in {"lora-rank-collapse", "feedback-rule", "disabled-note"} for x in cands)
    assert report["stats"]["prompts"] == 2
    assert report["stats"]["prompts_recalled"] >= 1


def test_audit_flags_missed_memory_on_omo_transcript(env, tmp_path):
    _setup(env, tmp_path)
    ot = tmp_path / "omo.jsonl"
    omo_transcript(ot)
    report = rr.audit(env.memory_dir, [ot], cfg=dict(mc.DEFAULT_CONFIG), limit=2, min_score=3.0)
    slugs = {c["memory"] for c in report["candidates"]}
    assert "dataset-manifest-note" in slugs
    top = report["candidates"][0]
    assert top["memory"] == "dataset-manifest-note"
    assert "build_manifest.py" in " ".join(top["shared_terms"]) or top["evidence"]


def test_audit_recalled_memory_not_reported_as_missed(env, tmp_path):
    env.add_memory("lora-rank-collapse", "LoRA rank collapse: rank-1 truncation reproduces the failure",
                   "The adapter uses ~1.3 of 16 directions.")
    _write_jsonl(tmp_path / "t.jsonl", [
        {"type": "user", "timestamp": "2026-12-19T10:00:00Z",
         "message": {"role": "user", "content": "почему lora rank collapse не лечится"}},
        {"type": "assistant", "timestamp": "2026-12-19T10:00:01Z", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "t1", "name": "Read",
             "input": {"file_path": str(env.project / "lora_rank_diag.py")}},
        ]}},
    ])
    report = rr.audit(env.memory_dir, [tmp_path / "t.jsonl"], cfg=dict(mc.DEFAULT_CONFIG),
                      limit=2, min_score=1.0)
    assert report["stats"]["prompts_recalled"] == 1
    assert report["candidates"] == []
    assert report["stats"]["rederived_despite_recall"] >= 0


def test_cli_json_and_text(env, tmp_path, capsys):
    _setup(env, tmp_path)
    ot = tmp_path / "omo.jsonl"
    omo_transcript(ot)
    rc = rr.main(["recall_retro.py", "--memory-dir", str(env.memory_dir),
                  "--transcripts", str(tmp_path), "--json", "--min-score", "3.0"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stats"]["transcripts"] >= 1
    assert any(c["memory"] == "dataset-manifest-note" for c in out["candidates"])
    rc = rr.main(["recall_retro.py", "--memory-dir", str(env.memory_dir),
                  "--transcripts", str(tmp_path), "--min-score", "3.0"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "Retro recall audit" in text
    assert "dataset-manifest-note" in text
