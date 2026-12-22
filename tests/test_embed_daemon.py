"""Tests for the persistent embedding daemon (embed_daemon.py + semantic_recall client)."""
from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from conftest import SCRIPTS, wait_for

sys.path.insert(0, str(SCRIPTS))
import memory_core as mc  # noqa: E402
import semantic_recall as sr  # noqa: E402

FAKE_FASTEMBED = (
    "import numpy as np\n"
    "class TextEmbedding:\n"
    "    def __init__(self, model_name=None, cache_dir=None): pass\n"
    "    def embed(self, texts, batch_size=32):\n"
    "        for t in texts:\n"
    "            low = str(t).lower()\n"
    "            if 'hiddenword' in low: v = [1.0, 0.0, 0.0]\n"
    "            elif 'beta' in low: v = [0.0, 1.0, 0.0]\n"
    "            else: v = [0.0, 0.0, 1.0]\n"
    "            yield np.asarray(v, dtype=np.float32)\n"
)


def _fake_env(tmp_path):
    np = pytest.importorskip("numpy")
    fake_lib = tmp_path / "fake_lib"
    fake_lib.mkdir()
    (fake_lib / "fastembed.py").write_text(FAKE_FASTEMBED, encoding="utf-8")
    models = tmp_path / "models"
    models.mkdir()
    (models / "dummy.txt").write_text("cached", encoding="utf-8")
    np_site = os.path.dirname(os.path.dirname(np.__file__))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(fake_lib), np_site])
    env["LIVING_MEMORY_MODEL_DIR"] = str(models)
    env.pop("LIVING_MEMORY_EMBED_DAEMON", None)
    return env, fake_lib, models


def _http(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=5)
    try:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def test_daemon_serves_embeddings_and_exits_when_idle(tmp_path):
    env, _fake_lib, _models = _fake_env(tmp_path)
    state = tmp_path / "state"
    model = "fake-model"
    status_path = sr.daemon_status_path(state, model)
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPTS / "embed_daemon.py"),
         "--state-dir", str(state), "--model", model, "--idle-seconds", "1"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        assert wait_for(lambda: status_path.exists() and json.loads(status_path.read_text(encoding="utf-8")).get("port"), timeout=15), (state / "embed-daemon.log").read_text(errors="replace")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        port = status["port"]
        assert status["pid"] == proc.pid and status["model"] == model

        code, health = _http(port, "GET", "/health")
        assert code == 200 and health["ok"] and health["model"] == model and health["pid"] == proc.pid

        code, body = _http(port, "POST", "/embed", {"texts": ["hiddenword text", "beta"], "model": model})
        assert code == 200 and body["model"] == model
        assert body["vectors"][0] == [1.0, 0.0, 0.0]
        assert body["vectors"][1] == [0.0, 1.0, 0.0]

        code, _ = _http(port, "POST", "/embed", {"texts": ["x"], "model": "other-model"})
        assert code == 409
        code, _ = _http(port, "POST", "/embed", {"texts": [], "model": model})
        assert code == 400
        code, _ = _http(port, "POST", "/embed", {"texts": ["x"], "model": model})
        assert code == 200

        # idle timeout: exits without any further requests and removes its status file
        assert proc.wait(timeout=15) == 0
        assert not status_path.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def _enable_in_process_fake_fastembed(monkeypatch):
    import types
    fake_mod = types.ModuleType("fastembed")

    class _T:
        def __init__(self, model_name=None, cache_dir=None):
            pass

    fake_mod.TextEmbedding = _T
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)
    monkeypatch.setattr(sr, "_MODEL", None)
    monkeypatch.setattr(sr, "_MODEL_NAME", "")


def test_ensure_daemon_spawns_and_daemon_embed_uses_it(tmp_path, monkeypatch):
    env, _fake_lib, models = _fake_env(tmp_path)
    state = tmp_path / "state"
    daemon_state = tmp_path / "daemon"
    for k, v in env.items():
        if k in ("PYTHONPATH", "LIVING_MEMORY_MODEL_DIR"):
            monkeypatch.setenv(k, v)
    monkeypatch.setenv("LIVING_MEMORY_DAEMON_DIR", str(daemon_state))
    _enable_in_process_fake_fastembed(monkeypatch)

    model = "fake-model"
    cfg = dict(mc.DEFAULT_CONFIG)
    cfg.update({
        "recall_semantic_model": model,
        "recall_semantic_daemon": True,
        "recall_semantic_daemon_idle_seconds": 2,
        "recall_semantic_daemon_timeout": 2.0,
    })
    status_path = sr.daemon_status_path(daemon_state, model)
    daemon_pid = None
    try:
        assert sr.daemon_embed(["beta"], cfg, state) is None  # not started yet
        assert sr.ensure_daemon(cfg, state) is True
        assert wait_for(status_path.exists, timeout=15)
        daemon_pid = json.loads(status_path.read_text(encoding="utf-8"))["pid"]
        assert wait_for(lambda: sr.ensure_daemon(cfg, state) is True, timeout=10)
        # status/lock live in the shared daemon dir, not the project state dir
        assert not list(state.glob("embed-daemon-*.json"))

        vecs = sr.daemon_embed(["hiddenword"], cfg, state)
        assert vecs is not None and len(vecs) == 1
        assert float(vecs[0][0]) == pytest.approx(1.0)
        assert float(vecs[0][1]) == pytest.approx(0.0)

        # wrong model name is rejected by the daemon and falls back to None
        bad_cfg = dict(cfg, recall_semantic_model="other-model")
        assert sr.daemon_embed(["beta"], bad_cfg, state) is None

        # daemon exits by itself after the short idle timeout
        assert wait_for(lambda: not status_path.exists(), timeout=15)
    finally:
        if daemon_pid and sr._pid_alive(daemon_pid):
            try:
                os.kill(daemon_pid, signal.SIGTERM)
            except Exception:
                pass


def test_shared_daemon_dir_is_reused_by_other_projects(tmp_path, monkeypatch):
    env, _fake_lib, models = _fake_env(tmp_path)
    shared = tmp_path / "shared-daemon"
    for k, v in env.items():
        if k in ("PYTHONPATH", "LIVING_MEMORY_MODEL_DIR"):
            monkeypatch.setenv(k, v)
    monkeypatch.setenv("LIVING_MEMORY_DAEMON_DIR", str(shared))
    _enable_in_process_fake_fastembed(monkeypatch)

    model = "fake-model"
    cfg = dict(mc.DEFAULT_CONFIG)
    cfg.update({
        "recall_semantic_model": model,
        "recall_semantic_daemon": True,
        "recall_semantic_daemon_idle_seconds": 2,
        "recall_semantic_daemon_timeout": 2.0,
    })
    proj_a = tmp_path / "project-a-state"
    proj_b = tmp_path / "project-b-state"
    status_path = sr.daemon_status_path(shared, model)
    daemon_pid = None
    try:
        assert sr.ensure_daemon(cfg, proj_a) is True
        assert wait_for(lambda: sr.ensure_daemon(cfg, proj_a) is True, timeout=15)
        daemon_pid = json.loads(status_path.read_text(encoding="utf-8"))["pid"]

        # a second project finds and reuses the same daemon (no second process)
        assert sr.ensure_daemon(cfg, proj_b) is True
        assert json.loads(status_path.read_text(encoding="utf-8"))["pid"] == daemon_pid
        vecs = sr.daemon_embed(["hiddenword"], cfg, proj_b)
        assert vecs is not None and float(vecs[0][0]) == pytest.approx(1.0)

        assert wait_for(lambda: not status_path.exists(), timeout=15)
    finally:
        if daemon_pid and sr._pid_alive(daemon_pid):
            try:
                os.kill(daemon_pid, signal.SIGTERM)
            except Exception:
                pass
