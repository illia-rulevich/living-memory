"""Shared fixtures for the living-memory test-suite.

Layout under test (mirrors the real Claude Code layout but fully isolated in tmp):
  <root>/proj                       project cwd (has .claude/ -> project root)
  <root>/claude_projects/<slug>/    "~/.claude/projects/<slug>" equivalent
      <session>.jsonl               transcript
      memory/*.md                   project memory
      .living-memory-state/         state, indices, recall-feedback.jsonl
  <root>/home                       isolated HOME (no real claude CLI in ~/.local/bin)
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = PLUGIN_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def user_msg(text: str) -> dict:
    return {"type": "user", "message": {"role": "user", "content": text}}


def assistant_msg(text: str = "", tools: list[dict] | None = None) -> dict:
    content: list[dict] = []
    if text:
        content.append({"type": "text", "text": text})
    for t in tools or []:
        content.append({"type": "tool_use", "name": t["name"], "input": t.get("input") or {}, "id": t.get("id", "toolu_x")})
    return {"type": "assistant", "message": {"role": "assistant", "content": content}}


def tool_result_msg(content: str, is_error: bool = False) -> dict:
    return {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_x", "content": content, "is_error": is_error}]}}


class Env:
    def __init__(self, root: Path):
        self.root = root
        self.home = root / "home"
        self.home.mkdir(parents=True, exist_ok=True)
        self.project = root / "proj"
        self.project.mkdir()
        (self.project / ".claude").mkdir()
        # Hook subprocesses must not pick up the machine's config.local.json
        # (e.g. a live HTTP embedding backend): pin semantic recall off.
        (self.project / ".claude" / "living-memory.json").write_text(
            json.dumps({"recall_semantic_mode": "off"}), encoding="utf-8")
        self.proj_dir = root / "claude_projects" / "-tmp-proj"
        self.proj_dir.mkdir(parents=True)
        self.memory_dir = self.proj_dir / "memory"
        self.state_dir = self.proj_dir / ".living-memory-state"
        self.global_dir = root / "global-memory"
        self.session_id = "test-session-1"
        self.transcript = self.proj_dir / f"{self.session_id}.jsonl"
        self.transcript.write_text("", encoding="utf-8")

    # -- events / process plumbing -------------------------------------------
    def event(self, **kw) -> dict:
        base = {
            "session_id": self.session_id,
            "transcript_path": str(self.transcript),
            "cwd": str(self.project),
        }
        base.update(kw)
        return base

    def env(self, extra: dict | None = None) -> dict:
        e = dict(os.environ)
        e["HOME"] = str(self.home)
        e["USERPROFILE"] = str(self.home)
        e["PYTHONUTF8"] = "1"
        e["LIVING_MEMORY_GLOBAL_DIR"] = str(self.global_dir)
        for k in ("LIVING_MEMORY_STATE_DIR", "LIVING_MEMORY_MODEL", "LIVING_MEMORY_EXTRACT_ENABLED",
                  "LIVING_MEMORY_DAEMON_DIR", "CLAUDE_PROJECT_DIR"):
            e.pop(k, None)
        if extra:
            e.update(extra)
        return e

    def run_hook(self, script: str, event: dict | None, extra_env: dict | None = None,
                 timeout: int = 30) -> subprocess.CompletedProcess:
        payload = json.dumps(event, ensure_ascii=False) if event is not None else ""
        return subprocess.run(
            [sys.executable, str(SCRIPTS / script)],
            input=payload, capture_output=True, text=True, encoding="utf-8",
            env=self.env(extra_env), timeout=timeout, cwd=str(self.project),
        )

    def hook_json(self, script: str, event: dict, extra_env: dict | None = None) -> dict:
        p = self.run_hook(script, event, extra_env=extra_env)
        assert p.returncode == 0, f"{script} failed rc={p.returncode}: {p.stderr}"
        out = p.stdout.strip()
        return json.loads(out) if out else {}

    # -- memory / projects ---------------------------------------------------
    def add_memory(self, slug: str, description: str, body: str, mtype: str = "project",
                   extra_fm: str = "") -> Path:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        idx = self.memory_dir / "MEMORY.md"
        if not idx.exists():
            idx.write_text("# Memory Index\n\n", encoding="utf-8")
        extra = extra_fm if (not extra_fm or extra_fm.endswith("\n")) else extra_fm + "\n"
        text = (
            "---\n"
            f"name: {slug}\n"
            f"description: {json.dumps(description, ensure_ascii=False)}\n"
            "metadata:\n"
            f"  type: {mtype}\n"
            f"{extra}"
            "---\n\n"
            f"{body.strip()}\n"
        )
        path = self.memory_dir / f"{slug}.md"
        path.write_text(text, encoding="utf-8")
        with open(idx, "a", encoding="utf-8") as f:
            f.write(f"- [{slug}]({slug}.md) — {description}\n")
        return path

    def add_global_memory(self, slug: str, description: str, body: str, mtype: str = "project",
                          extra_fm: str = "") -> Path:
        self.global_dir.mkdir(parents=True, exist_ok=True)
        extra = extra_fm if (not extra_fm or extra_fm.endswith("\n")) else extra_fm + "\n"
        text = (
            "---\n"
            f"name: {slug}\n"
            f"description: {json.dumps(description, ensure_ascii=False)}\n"
            "metadata:\n"
            f"  type: {mtype}\n"
            f"{extra}"
            "---\n\n"
            f"{body.strip()}\n"
        )
        path = self.global_dir / f"{slug}.md"
        path.write_text(text, encoding="utf-8")
        return path

    def add_skill(self, slug: str, description: str, body: str = "Steps.", fm_extra: str = "") -> Path:
        d = self.project / ".claude" / "skills" / slug
        d.mkdir(parents=True, exist_ok=True)
        extra = fm_extra if (not fm_extra or fm_extra.endswith("\n")) else fm_extra + "\n"
        p = d / "SKILL.md"
        p.write_text(
            "---\n"
            f"name: {slug}\n"
            f"description: {json.dumps(description, ensure_ascii=False)}\n"
            f"{extra}"
            "---\n\n"
            f"# {slug}\n\n{body}\n",
            encoding="utf-8",
        )
        return p

    def project_config(self, data: dict) -> Path:
        p = self.project / ".claude" / "living-memory.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        merged = {}
        if p.exists():
            try:
                merged = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                merged = {}
        if isinstance(merged, dict):
            merged.update(data)
        else:
            merged = dict(data)
        p.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
        return p

    def write_transcript(self, entries: list[dict]) -> None:
        with open(self.transcript, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def append_transcript(self, *entries: dict) -> None:
        with open(self.transcript, "a", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def feedback_records(self) -> list[dict]:
        p = self.state_dir / "recall-feedback.jsonl"
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    def recall_state(self) -> dict:
        p = self.state_dir / f"recall-state-{self.session_id}.json"
        if not p.exists():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _isolate_global_dir(tmp_path, monkeypatch):
    # Never let in-process tests see the real ~/.claude/living-memory/global.
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(tmp_path / "global-memory-default"))
    # Point the shared daemon dir at tmp so a live machine daemon can never
    # answer in-process test queries with real vectors (defeats fastembed fakes).
    # Daemon tests opt back in explicitly via LIVING_MEMORY_EMBED_DAEMON=1.
    monkeypatch.setenv("LIVING_MEMORY_DAEMON_DIR", str(tmp_path / "daemon"))


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    _stop_test_daemons(e)


def _stop_test_daemons(e: Env) -> None:
    """Stop detached embedding daemons spawned by hooks for one test env.

    Hooks under test can spawn a detached daemon; its status file lives in the
    isolated tmp HOME (shared daemon dir). Kill it before the tmp dir disappears,
    otherwise orphans outlive pytest holding ~1.3 GB RAM each. The daemon writes
    its PID before loading the model, so poll briefly for workers that were just
    spawned.
    """
    dirs = [e.home / ".claude" / "living-memory" / "daemon", e.state_dir]
    deadline = time.time() + 5.0
    while time.time() < deadline:
        status_files = [sp for d in dirs if d.exists() for sp in d.glob("embed-daemon-*.json")]
        if status_files:
            break
        locks = [lp for d in dirs if d.exists() for lp in d.glob("embed-daemon-*.lock")]
        if not locks:  # nothing was spawned
            break
        time.sleep(0.05)
    for d in dirs:
        for sp in d.glob("embed-daemon-*.json") if d.exists() else []:
            try:
                pid = int(json.loads(sp.read_text(encoding="utf-8")).get("pid") or 0)
            except Exception:
                continue
            if pid > 0:
                try:
                    os.kill(pid, signal.SIGTERM)
                except Exception:
                    pass


@pytest.fixture
def fake_claude(tmp_path):
    """An executable `claude` stub on PATH that returns a configured JSON result."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    result_file = tmp_path / "fake_result.txt"
    log_file = tmp_path / "fake_claude_calls.log"
    script = bin_dir / "claude"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys, json\n"
        "prompt = sys.stdin.read()\n"
        f"open({str(log_file)!r}, 'a', encoding='utf-8').write(prompt + '\\n<<<CALL>>>\\n')\n"
        f"try:\n    payload = open({str(result_file)!r}, encoding='utf-8').read()\n"
        "except FileNotFoundError:\n    payload = '{}'\n"
        "print(json.dumps({'type': 'result', 'result': payload}))\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    if os.name == "nt":
        # Windows shutil.which() resolves executables through PATHEXT, not shebangs.
        (bin_dir / "claude.cmd").write_text(
            f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8"
        )

    def set_result(obj) -> None:
        payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
        result_file.write_text(payload, encoding="utf-8")

    def env_extra() -> dict:
        return {"PATH": str(bin_dir) + os.pathsep + os.environ.get("PATH", "")}

    return SimpleNamespace(bin_dir=bin_dir, result_file=result_file, log_file=log_file,
                           set_result=set_result, env_extra=env_extra, calls=log_file)


def wait_for(predicate, timeout: float = 15.0, interval: float = 0.1) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()
