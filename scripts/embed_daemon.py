#!/usr/bin/env python3
"""Long-lived local embedding daemon for the semantic recall layer.

Hooks run in a fresh Python process on every prompt, so loading fastembed and
the ONNX model per prompt costs seconds. This daemon loads the model once and
serves query embeddings over a local HTTP endpoint on 127.0.0.1; the hook still
falls back to a direct in-process embed if the daemon is unavailable.

The daemon is spawned detached by semantic_recall.ensure_daemon(), writes its
port/PID to <state_dir>/embed-daemon-<model-tag>.json after the model is ready,
and exits after `--idle-seconds` without requests.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic_recall as sr  # noqa: E402


def _log(state_dir: Path, message: str) -> None:
    try:
        path = Path(state_dir) / "embed-daemon.log"
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"[{stamp}] pid={os.getpid()} {message}\n")
    except Exception:
        pass


def _write_status(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


class _EmbedServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, handler, *, model_name: str, model, idle_seconds: int,
                 state_dir: Path):
        super().__init__(addr, handler)
        self.model_name = model_name
        self.model = model
        self.idle_seconds = max(0, int(idle_seconds))
        self.state_dir = Path(state_dir)
        self.lock = threading.Lock()
        self.last_request = time.monotonic()
        self.timeout = 1.0


class _Handler(BaseHTTPRequestHandler):
    server_version = "living-memory-embed/1.0"

    def log_message(self, format, *args):  # noqa: A002 - silence http.server logging
        pass

    def _send(self, code: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception:
            pass

    def _touch(self) -> None:
        self.server.last_request = time.monotonic()

    def do_GET(self):  # noqa: N802 - http.server API
        if self.path == "/health":
            self._touch()
            self._send(200, {
                "ok": True,
                "model": self.server.model_name,
                "pid": os.getpid(),
                "dim": int(getattr(self.server.model, "embedding_size", 0) or 0),
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802 - http.server API
        if self.path != "/embed":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 5_000_000:
                self._send(400, {"error": "bad content length"})
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            texts = payload.get("texts")
            if (not isinstance(texts, list) or not texts
                    or not all(isinstance(t, str) for t in texts)):
                self._send(400, {"error": "texts must be a non-empty list of strings"})
                return
            model_name = str(payload.get("model") or self.server.model_name)
            if model_name != self.server.model_name:
                self._send(409, {"error": "model mismatch", "model": self.server.model_name})
                return
            with self.server.lock:
                vecs = sr._embed(self.server.model, texts)
            self._touch()
            self._send(200, {
                "model": self.server.model_name,
                "vectors": [[float(x) for x in v] for v in vecs],
            })
        except Exception as exc:
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="living-memory semantic embedding daemon")
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--model", default=sr.DEFAULT_MODEL)
    ap.add_argument("--idle-seconds", type=int, default=3600)
    args = ap.parse_args(argv)

    state_dir = Path(args.state_dir)
    model_name = str(args.model).strip() or sr.DEFAULT_MODEL
    status_path = sr.daemon_status_path(state_dir, model_name)
    lock_path = sr.daemon_lock_path(state_dir, model_name)
    cfg = {"recall_semantic_mode": "auto", "recall_semantic_model": model_name}

    _log(state_dir, f"starting model={model_name} idle={args.idle_seconds}s")
    # Register the PID before the (slow) model load so a supervising process can
    # always find and stop a starting daemon. port=0 means "not ready yet"; clients
    # ignore status entries without a valid port.
    _write_status(status_path, {
        "pid": os.getpid(),
        "port": 0,
        "model": model_name,
        "started": time.time(),
        "version": 1,
    })
    model = sr._load_model(cfg)
    if model is None:
        _log(state_dir, "model load failed")
        try:
            lock_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            status_path.unlink(missing_ok=True)
        except Exception:
            pass
        return 1

    try:
        server = _EmbedServer(
            ("127.0.0.1", 0), _Handler,
            model_name=model_name, model=model,
            idle_seconds=args.idle_seconds, state_dir=state_dir,
        )
    except Exception as exc:
        _log(state_dir, f"server start failed: {type(exc).__name__}: {exc}")
        try:
            lock_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            status_path.unlink(missing_ok=True)
        except Exception:
            pass
        return 1
    port = int(server.server_address[1])
    _write_status(status_path, {
        "pid": os.getpid(),
        "port": port,
        "model": model_name,
        "started": time.time(),
        "version": 1,
    })
    try:
        lock_path.unlink(missing_ok=True)
    except Exception:
        pass
    _log(state_dir, f"listening on 127.0.0.1:{port}")

    try:
        while True:
            server.handle_request()
            if server.idle_seconds > 0 and time.monotonic() - server.last_request > server.idle_seconds:
                _log(state_dir, "idle timeout, exiting")
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            server.server_close()
        except Exception:
            pass
        try:
            current = json.loads(status_path.read_text(encoding="utf-8"))
            if current.get("pid") == os.getpid():
                status_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            lock_path.unlink(missing_ok=True)
        except Exception:
            pass
        _log(state_dir, "stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
