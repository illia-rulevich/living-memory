"""Live end-to-end tests: real Claude Code process + this plugin.

Skipped unless LIVING_MEMORY_LIVE_E2E=1 is set (each run makes a real model call
through the user's configured gateway). Everything is isolated in a temp
CLAUDE_CONFIG_DIR, so ~/.claude is not touched.

  LIVING_MEMORY_LIVE_E2E=1 python3 -m pytest tests/test_live_e2e.py -v
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from conftest import PLUGIN_ROOT

import memory_core as mc

pytestmark = pytest.mark.live

LIVE = os.environ.get("LIVING_MEMORY_LIVE_E2E") == "1"
CLAUDE = shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")


def _slug(path: Path) -> str:
    return mc.slugify_project(str(path))


@pytest.mark.skipif(not Path(CLAUDE).exists(), reason="claude CLI not found")
def test_manifest_validates():
    p = subprocess.run([CLAUDE, "plugin", "validate", str(PLUGIN_ROOT)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "hooks: SessionStart" in p.stdout
    assert "commands: living-memory:recall" in p.stdout


@pytest.mark.skipif(not LIVE, reason="set LIVING_MEMORY_LIVE_E2E=1 to run live Claude Code e2e")
@pytest.mark.skipif(not Path(CLAUDE).exists(), reason="claude CLI not found")
def test_live_hooks_fire_in_real_claude_session(tmp_path):
    real_settings = Path.home() / ".claude" / "settings.json"
    if not real_settings.exists():
        pytest.skip("no ~/.claude/settings.json to reuse gateway settings")
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    shutil.copy2(real_settings, cfg_dir / "settings.json")
    proj = tmp_path / "proj"
    proj.mkdir()
    proj_slug = _slug(proj)
    mem_dir = cfg_dir / "projects" / proj_slug / "memory"
    mem_dir.mkdir(parents=True)
    (mem_dir / "lora-rank-collapse.md").write_text(
        "---\nname: lora-rank-collapse\ndescription: \"LoRA rank collapse — rank-1 truncation reproduces the failure\"\n"
        "metadata:\n  type: project\n---\n\nLowering LoRA rank does not fix it; direction and norm matter.\n",
        encoding="utf-8",
    )
    (mem_dir / "style-tone.md").write_text(
        "---\nname: style-tone\ndescription: \"Use informal Russian colleague tone\"\n"
        "metadata:\n  type: feedback\n---\n\nBe direct.\n", encoding="utf-8")
    (mem_dir / "MEMORY.md").write_text(
        "# Memory Index\n\n- [LoRA rank collapse](lora-rank-collapse.md) — rank collapse\n"
        "- [style](style-tone.md) — tone\n", encoding="utf-8")

    env = dict(os.environ)
    env["CLAUDE_CONFIG_DIR"] = str(cfg_dir)
    env["LIVING_MEMORY_EXTRACT_ENABLED"] = "0"  # keep the smoke run from spawning a background extractor
    env.pop("CLAUDE_PROJECT_DIR", None)
    p = subprocess.run(
        [CLAUDE, "--plugin-dir", str(PLUGIN_ROOT), "-p", "почему lora rank collapse не лечится?",
         "--output-format", "json"],
        capture_output=True, text=True, encoding="utf-8", cwd=str(proj), env=env, timeout=240,
    )
    assert p.returncode == 0, p.stderr[-1000:]
    # last line is the JSON result (gateway warnings may precede it)
    result = None
    for line in reversed(p.stdout.splitlines()):
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict) and "result" in obj:
            result = obj
            break
    assert result is not None, p.stdout[-1000:]
    sid = result["session_id"]

    transcript = cfg_dir / "projects" / proj_slug / f"{sid}.jsonl"
    assert transcript.exists()
    text = transcript.read_text(encoding="utf-8", errors="replace")
    assert "Memory protocol (living-memory)" in text          # SessionStart hook ran
    assert "informal Russian colleague tone" in text           # standing feedback injected
    assert "Relevant project memory recalled for this prompt" in text  # UserPromptSubmit recall injected

    fb = cfg_dir / "projects" / proj_slug / ".living-memory-state" / "recall-feedback.jsonl"
    assert fb.exists()
    recs = [json.loads(l) for l in fb.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert any(r.get("event") == "recall" and r.get("hits") and r["hits"][0]["slug"] == "lora-rank-collapse"
               for r in recs)
