#!/usr/bin/env python3
"""Optional multilingual semantic recall layer (fastembed + numpy, or HTTP).

When enabled (`recall_semantic_mode: auto`), prompt recall combines lexical
BM25F hits with semantic candidates: lexical hits keep their order but are
gated out when their cosine is below `recall_semantic_gate_cos`, and free
slots are filled from notes whose cosine is above `recall_semantic_min_cos`
(or the stricter `recall_semantic_fill_cos` when a lexical hit already exists),
up to `recall_semantic_max_add`. This catches paraphrases and Russian query <->
English note matches that lexical BM25 misses. Every failure falls back to
lexical-only: no exception ever escapes into the hooks.

Backends:
- `local` (default): fastembed ONNX model via `_load_model` / daemon.
- `http`: OpenAI-compatible `/embeddings` endpoint. The built-in preset is
  OpenCode Go (`recall_semantic_http_preset: opencode-go`): base URL
  `https://opencode.ai/inference/go/openai/v1`, models
  `text-embedding-3-small` / `qwen3-embedding-8b` / `gemini-embedding-2`.
  Requires `Authorization: Bearer <key>`, `x-opencode-session: <uuid>` and a
  non-generic `User-Agent` (Cloudflare rejects Python's default UA with 403).
  Key resolution order: `recall_semantic_api_key` config -> env
  (`OPENCODE_API_KEY` / `LIVING_MEMORY_SEMANTIC_API_KEY`) -> opencode DB
  credential (`integration_id='opencode-go'`, JSON field `key`) -> auth.json.
  For a generic endpoint set `recall_semantic_base_url` explicitly; the
  session header is only sent for the opencode-go preset (or when
  `recall_semantic_http_session_header: true`).

Vectors for memory notes are cached in the project state dir and updated
incrementally (only new/changed files are embedded). The embedding model cache
lives in ~/.claude/living-memory/models (override LIVING_MEMORY_MODEL_DIR).

Resilience: a failed HTTP embedding call records a cooldown marker in the
state dir (`recall_semantic_http_fail_cooldown_seconds`, default 300) so later
prompts skip the dead endpoint instead of waiting for timeouts; when
`recall_semantic_fallback_backend: local` is set (and fastembed plus its model
cache are present) recall transparently falls back to local vectors built with
`recall_semantic_fallback_model` and its own cosine thresholds
(`recall_semantic_fallback_min_cos` / `recall_semantic_fallback_gate_cos`).
`semantic_candidates(..., meta=...)` reports the active backend/model/gate_cos
so callers use the right cosine scale when gating lexical hits.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import socket
import os
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import memory_core as mc

from lm_core.proc import popen_detached, worker_cmd

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B-Q"
QWEN_QUERY_PREFIX = (
    "Instruct: Given a user prompt, retrieve relevant memory notes that answer it or help with the task.\nQuery:"
)
_MODEL = None
_MODEL_NAME = ""

# --- HTTP backend (OpenCode Go preset) -----------------------------------
GO_EMBEDDING_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
GO_EMBEDDING_MODELS = ("text-embedding-3-small", "qwen3-embedding-8b", "gemini-embedding-2")
_HTTP_UA = "living-memory-semantic-recall/1.0 (python; windows)"
_HTTP_SESSION_ID = str(uuid.uuid4())
_HTTP_KEY_CACHE: dict[str, str] = {}


def _normalize_vec(vec) -> list[float]:
    """L2-normalize an embedding vector in pure Python (HTTP works without numpy)."""
    vals = [float(x) for x in vec]
    norm = sum(x * x for x in vals) ** 0.5
    if norm > 0:
        vals = [x / norm for x in vals]
    return vals


def _cosine(vec, qvec) -> float:
    """Dot product of two unit vectors (numpy fast path, pure-Python fallback)."""
    try:
        import numpy as np
        return float(np.dot(vec, qvec))
    except Exception:
        return float(sum(float(a) * float(b) for a, b in zip(vec, qvec)))


def http_backend_enabled(cfg: dict) -> bool:
    backend = str(cfg.get("recall_semantic_backend") or "").strip().lower()
    if backend in ("http", "remote", "openai", "opencode-go", "go"):
        return True
    if backend == "local":
        # Explicit local wins even if a preset/base_url lingers in old configs;
        # an explicit preset still implies HTTP (bench --semantic-preset path).
        preset = str(cfg.get("recall_semantic_http_preset") or "").strip().lower()
        return preset in ("opencode-go", "go")
    preset = str(cfg.get("recall_semantic_http_preset") or "").strip().lower()
    if preset in ("opencode-go", "go"):
        return True
    return bool(cfg.get("recall_semantic_base_url"))


def _http_preset(cfg: dict) -> str:
    preset = str(cfg.get("recall_semantic_http_preset") or "").strip().lower()
    if preset:
        return preset
    base = str(cfg.get("recall_semantic_base_url") or "")
    if "opencode.ai/inference/go" in base:
        return "opencode-go"
    return ""


def _http_base_url(cfg: dict) -> str:
    base = str(cfg.get("recall_semantic_base_url") or "").strip()
    if not base and _http_preset(cfg) in ("opencode-go", "go"):
        base = GO_EMBEDDING_BASE_URL
    return base.rstrip("/")


def _opencode_go_key() -> str:
    """Active OpenCode Go API key from the local opencode DB (never printed)."""
    if "opencode-go" in _HTTP_KEY_CACHE:
        return _HTTP_KEY_CACHE["opencode-go"]
    value = ""
    db = Path.home() / ".local" / "share" / "opencode" / "opencode.db"
    if db.exists():
        try:
            conn = sqlite3.connect(str(db))
            row = conn.execute(
                "select value from credential where integration_id='opencode-go' "
                "and coalesce(active,0)=1 order by time_updated desc limit 1"
            ).fetchone()
            if row and row[0]:
                obj = json.loads(str(row[0]))
                if isinstance(obj, dict) and obj.get("key"):
                    value = str(obj["key"])
        except Exception:
            value = ""
    if not value:
        auth = Path.home() / ".local" / "share" / "opencode" / "auth.json"
        try:
            if auth.exists():
                data = json.loads(auth.read_text(encoding="utf-8"))
                entry = data.get("opencode-go") if isinstance(data, dict) else None
                if isinstance(entry, dict) and entry.get("key"):
                    value = str(entry["key"])
        except Exception:
            pass
    _HTTP_KEY_CACHE["opencode-go"] = value
    return value


def _http_api_key(cfg: dict) -> str:
    configured = str(cfg.get("recall_semantic_api_key") or "").strip()
    if configured:
        return configured
    for env_name in ("LIVING_MEMORY_SEMANTIC_API_KEY", "OPENCODE_API_KEY",
                     "OPENCODE_GO_API_KEY"):
        env_value = os.environ.get(env_name)
        if env_value and env_value.strip():
            return env_value.strip()
    if _http_preset(cfg) in ("opencode-go", "go"):
        return _opencode_go_key()
    return ""


def _http_headers(cfg: dict, api_key: str) -> dict:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": _HTTP_UA,
    }
    want_session = (
        _http_preset(cfg) in ("opencode-go", "go")
        or bool(cfg.get("recall_semantic_http_session_header"))
    )
    if want_session:
        headers["x-opencode-session"] = _HTTP_SESSION_ID
    return headers


def _ipv4_first_create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT,
                                  source_address=None):
    """socket.create_connection that tries IPv4 before IPv6.

    Hosts behind dual-stack CDNs advertise AAAA records even when the local
    network blackholes IPv6 (typical WSL/Docker); the default address order
    then stalls each request for the connect timeout before falling back.
    """
    host, port = address
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    infos.sort(key=lambda i: 0 if i[0] == socket.AF_INET else 1)
    last_exc = None
    for family, socktype, proto, _, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            last_exc = exc
            try:
                sock.close()
            except OSError:
                pass
    if last_exc is not None:
        raise last_exc
    raise OSError(f"getaddrinfo returned no addresses for {host!r}")


class _IPv4FirstHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, **kwargs):
        super().__init__(host, **kwargs)
        self._create_connection = _ipv4_first_create_connection


class _IPv4FirstHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_IPv4FirstHTTPSConnection, req, context=self._context)


_HTTP_OPENER = urllib.request.build_opener(_IPv4FirstHTTPSHandler())


def _http_embed(cfg: dict, model_name: str, texts: list[str],
                state_dir: Path | None = None) -> list | None:
    """Embed texts via an OpenAI-compatible HTTP endpoint. None on any failure."""
    if not texts:
        return []
    base_url = _http_base_url(cfg)
    api_key = _http_api_key(cfg)
    if not base_url or not api_key:
        return None
    if state_dir is not None and http_in_cooldown(cfg, state_dir, model_name):
        return None
    try:
        timeout = float(cfg.get("recall_semantic_http_timeout", 30.0))
    except Exception:
        timeout = 30.0
    try:
        chunk = max(1, int(cfg.get("recall_semantic_http_batch", 32)))
    except Exception:
        chunk = 32
    out: list = []
    for start in range(0, len(texts), chunk):
        part = [str(t) for t in texts[start:start + chunk]]
        body = json.dumps(
            {"model": model_name, "input": part}, ensure_ascii=False
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/embeddings", data=body, method="POST",
            headers=_http_headers(cfg, api_key),
        )
        try:
            with _HTTP_OPENER.open(req, timeout=max(1.0, timeout)) as resp:
                payload = json.loads(resp.read().decode("utf-8", "replace"))
        except Exception:
            _mark_http_failure(state_dir, model_name)
            return None
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != len(part):
            _mark_http_failure(state_dir, model_name)
            return None
        data.sort(key=lambda d: d.get("index", 0) if isinstance(d, dict) else 0)
        for item in data:
            vec = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(vec, list) or not vec:
                _mark_http_failure(state_dir, model_name)
                return None
            out.append(_normalize_vec(vec))
    if len(out) != len(texts):
        return None
    _clear_http_failure(state_dir, model_name)
    return out


def query_input(query: str, cfg: dict, model_name: str | None = None) -> str:
    """Apply an optional query-side instruction prefix (required by Qwen3-Embedding)."""
    text = str(query or "")
    prefix = str(cfg.get("recall_semantic_query_prefix") or "")
    name = str(model_name or cfg.get("recall_semantic_model") or DEFAULT_MODEL).lower()
    if not prefix and "qwen3-embedding" in name:
        prefix = QWEN_QUERY_PREFIX
    return f"{prefix}{text}" if prefix else text


def semantic_enabled(cfg: dict) -> bool:
    mode = str(cfg.get("recall_semantic_mode", "auto")).strip().lower()
    return mode not in ("", "off", "0", "false", "no", "disabled")


def _model_dir() -> Path:
    env = os.environ.get("LIVING_MEMORY_MODEL_DIR")
    if env:
        return Path(env)
    return Path.home() / ".claude" / "living-memory" / "models"


def _load_model(cfg: dict):
    global _MODEL, _MODEL_NAME
    if not semantic_enabled(cfg):
        return None
    name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
    if _MODEL is not None and _MODEL_NAME == name:
        return _MODEL
    try:
        from fastembed import TextEmbedding
    except Exception:
        return None
    try:
        cache_dir = _model_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        _MODEL = TextEmbedding(model_name=name, cache_dir=str(cache_dir))
        _MODEL_NAME = name
        return _MODEL
    except Exception:
        return None


def _embed(model, texts: list[str]) -> list:
    import numpy as np
    vecs = []
    for v in model.embed(texts, batch_size=32):
        a = np.asarray(v, dtype=np.float32)
        n = float((a * a).sum()) ** 0.5
        if n > 0:
            a = a / n
        vecs.append(a)
    return vecs


def daemon_enabled(cfg: dict) -> bool:
    env = os.environ.get("LIVING_MEMORY_EMBED_DAEMON")
    if env is not None and str(env).strip().lower() in ("0", "off", "false", "no", "disabled"):
        return False
    return bool(cfg.get("recall_semantic_daemon", True))


def _model_tag(model_name: str) -> str:
    return hashlib.sha1(str(model_name).encode("utf-8")).hexdigest()[:8]


def _http_fail_path(state_dir: Path, model_name: str) -> Path:
    return Path(state_dir) / f"embed-http-fail-{_model_tag(model_name)}.json"


def http_in_cooldown(cfg: dict, state_dir: Path, model_name: str) -> bool:
    """True while recent HTTP embedding failures suppress further attempts."""
    try:
        cooldown = float(cfg.get("recall_semantic_http_fail_cooldown_seconds", 300.0) or 0.0)
    except Exception:
        cooldown = 300.0
    if cooldown <= 0 or state_dir is None:
        return False
    try:
        data = json.loads(_http_fail_path(state_dir, model_name).read_text(encoding="utf-8"))
        failed_at = float(data.get("ts") if isinstance(data, dict) else 0.0)
        return failed_at > 0 and (time.time() - failed_at) < cooldown
    except Exception:
        return False


def _mark_http_failure(state_dir: Path | None, model_name: str) -> None:
    if state_dir is None:
        return
    try:
        p = _http_fail_path(state_dir, model_name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"ts": time.time()}), encoding="utf-8")
        os.replace(tmp, p)
    except Exception:
        pass


def _clear_http_failure(state_dir: Path | None, model_name: str) -> None:
    if state_dir is None:
        return
    try:
        _http_fail_path(state_dir, model_name).unlink(missing_ok=True)
    except Exception:
        pass


def daemon_status_path(state_dir: Path, model_name: str) -> Path:
    return Path(state_dir) / f"embed-daemon-{_model_tag(model_name)}.json"


def daemon_lock_path(state_dir: Path, model_name: str) -> Path:
    return Path(state_dir) / f"embed-daemon-{_model_tag(model_name)}.lock"


def _model_cache_present() -> bool:
    """True when the fastembed cache already has content (fresh-run / test gate)."""
    try:
        d = _model_dir()
        return d.is_dir() and any(d.iterdir())
    except Exception:
        return False


def _fastembed_available() -> bool:
    try:
        if "fastembed" in sys.modules:
            return sys.modules["fastembed"] is not None
        import importlib.util
        return importlib.util.find_spec("fastembed") is not None
    except Exception:
        return False


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                code = ctypes.c_ulong(0)
                ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
                return bool(ok) and int(code.value) == 259  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _read_daemon_status(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            pid = int(data.get("pid") or 0)
            port = int(data.get("port") or 0)
            if pid > 0 and 0 < port < 65536:
                return data
    except Exception:
        pass
    return None


def _http_json(port: int, method: str, path: str, body: dict | None, timeout: float):
    conn = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=float(timeout))
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
            headers["Content-Length"] = str(len(data))
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read(5_000_000)
        if resp.status != 200:
            return None
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _daemon_alive(port: int, model_name: str, timeout: float = 0.5) -> bool:
    data = _http_json(port, "GET", "/health", None, timeout)
    return bool(isinstance(data, dict) and data.get("ok")
                and data.get("model") == model_name)


def daemon_embed(texts: list[str], cfg: dict, state_dir: Path,
                 timeout: float | None = None) -> list | None:
    """Embed texts via the local daemon. Returns None when it is unavailable."""
    if not texts or not daemon_enabled(cfg):
        return None
    model_name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
    status = _read_daemon_status(daemon_status_path(mc.daemon_dir(), model_name))
    if not status or not _pid_alive(int(status["pid"])):
        return None
    if timeout is None:
        try:
            timeout = float(cfg.get("recall_semantic_daemon_timeout", 2.0))
        except Exception:
            timeout = 2.0
    timeout = max(0.2, float(timeout))
    resp = _http_json(int(status["port"]), "POST", "/embed",
                      {"texts": [str(t) for t in texts], "model": model_name},
                      timeout)
    if not isinstance(resp, dict) or resp.get("model") != model_name:
        return None
    vecs = resp.get("vectors")
    if not isinstance(vecs, list) or len(vecs) != len(texts):
        return None
    try:
        import numpy as np
        out = []
        for v in vecs:
            a = np.asarray(v, dtype=np.float32)
            n = float((a * a).sum()) ** 0.5
            if n > 0:
                a = a / n
            out.append(a)
        return out
    except Exception:
        return None


def ensure_daemon(cfg: dict, state_dir: Path) -> bool:
    """Return True if a healthy daemon serves this model; spawn one detached otherwise.

    The daemon lives in the shared daemon dir (see lm_core.config.daemon_dir), not in
    the per-project state_dir, so every project reuses the single loaded model.
    """
    if not semantic_enabled(cfg) or not daemon_enabled(cfg):
        return False
    if not _model_cache_present() or not _fastembed_available():
        return False
    model_name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
    state_dir = mc.daemon_dir()
    status_path = daemon_status_path(state_dir, model_name)
    status = _read_daemon_status(status_path)
    if status:
        if _pid_alive(int(status["pid"])) and _daemon_alive(int(status["port"]), model_name):
            return True
        try:
            status_path.unlink(missing_ok=True)
        except Exception:
            pass
    lock = daemon_lock_path(state_dir, model_name)
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        if lock.exists():
            try:
                if time.time() - lock.stat().st_mtime < 60:
                    return False
            except OSError:
                pass
            lock.unlink(missing_ok=True)
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except Exception:
        return False
    try:
        env = dict(os.environ)
        env.pop("CLAUDECODE", None)
        try:
            idle = int(cfg.get("recall_semantic_daemon_idle_seconds", 3600))
        except Exception:
            idle = 3600
        popen_detached(
            worker_cmd(
                Path(__file__).resolve().parent / "embed_daemon.py",
                "--state-dir", state_dir, "--model", model_name,
                "--idle-seconds", idle,
            ),
            env=env,
        )
        return True
    except Exception:
        try:
            lock.unlink(missing_ok=True)
        except Exception:
            pass
        return False


def _cache_path(memory_dir: Path, state_dir: Path, model_name: str) -> Path:
    tag = hashlib.sha1(model_name.encode("utf-8")).hexdigest()[:8]
    return Path(state_dir) / f"embed-cache-{tag}.json"


def _load_cache(path: Path, model_name: str) -> dict:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("model") == model_name and isinstance(data.get("items"), dict):
                try:
                    import numpy as np
                except Exception:
                    np = None
                if np is not None:
                    for rec in data["items"].values():
                        if isinstance(rec, dict) and isinstance(rec.get("vec"), list):
                            rec["vec"] = np.asarray(rec["vec"], dtype=np.float32)
                return data
    except Exception:
        pass
    return {"version": 1, "model": model_name, "items": {}}


def _save_cache(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(data)
        serial_items = {}
        for key, rec in (data.get("items") or {}).items():
            if isinstance(rec, dict):
                rec2 = dict(rec)
                vec = rec2.get("vec")
                if hasattr(vec, "tolist"):
                    rec2["vec"] = vec.tolist()
                serial_items[key] = rec2
        payload["items"] = serial_items
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _candidate_entries(memory_dir: Path) -> list[dict]:
    """Same corpus as the BM25 memory index: project + global, no feedback / auto_recall:false."""
    entries = mc.read_memory_entries(memory_dir)
    seen = {e["slug"] for e in entries}
    try:
        gdir = mc.global_memory_dir()
        if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
            for ge in mc.read_memory_entries(gdir):
                if ge["slug"] not in seen:
                    ge["scope"] = "global"
                    entries.append(ge)
    except Exception:
        pass
    return [e for e in entries if e.get("type") != "feedback" and e.get("auto_recall", True)]


def _doc_text(entry: dict, max_chars: int) -> str:
    desc = str(entry.get("description") or "")
    body = str(entry.get("body") or "")
    return f"{desc}\n{body}".strip()[:max_chars]


def _doc_sha(entry: dict, max_chars: int) -> str:
    return hashlib.sha1(_doc_text(entry, max_chars).encode("utf-8", errors="replace")).hexdigest()


def _entry_to_recall(entry: dict, cos: float) -> dict:
    body = str(entry.get("body") or "")
    return {
        "slug": entry["slug"],
        "name": entry.get("name", entry["slug"]),
        "description": entry.get("description", ""),
        "type": entry.get("type", "project"),
        "scope": entry.get("scope", "project"),
        "path": entry.get("path"),
        "mtime": entry.get("mtime", 0),
        "mtime_ns": int(entry.get("mtime_ns") or 0),
        "paths": list(entry.get("paths") or []),
        "triggers": list(entry.get("triggers") or []),
        "failure_recall": bool(entry.get("failure_recall", True)),
        "failure_codes": list(entry.get("failure_codes") or []),
        "failure_triggers": list(entry.get("failure_triggers") or []),
        "_score": round(float(cos) * 10.0, 2),
        "_matched": 0,
        "_head_matched": 0,
        "_identifiers": False,
        "_semantic": True,
        "_cos": round(float(cos), 4),
        "body": body,
        "related": mc.extract_links(body),
    }


def _missing_and_entries(memory_dir: Path, cfg: dict, state_dir: Path, model_name: str):
    entries = _candidate_entries(Path(memory_dir))
    cpath = _cache_path(Path(memory_dir), Path(state_dir), model_name)
    cache = _load_cache(cpath, model_name)
    items: dict = cache["items"]
    keys: list[str] = []
    to_embed: list[tuple[str, dict]] = []
    max_chars = int(cfg.get("recall_semantic_doc_chars", 900))
    for e in entries:
        key = str(Path(e["path"]).resolve())
        keys.append(key)
        rec = items.get(key)
        text_sha = _doc_sha(e, max_chars)
        # Content hash is authoritative: frontmatter/metadata edits (triggers,
        # paths) change mtime/size but not the embedded description+body text.
        if isinstance(rec, dict) and rec.get("vec") is not None:
            if rec.get("text_sha") == text_sha:
                continue
            if not rec.get("text_sha") and rec.get("mtime_ns") == e.get("mtime_ns") and rec.get("size") == e.get("size"):
                continue
        to_embed.append((key, e))
    return entries, cpath, cache, items, keys, to_embed


def _build_vectors(memory_dir: Path, cfg: dict, state_dir: Path) -> int:
    """Embed new/changed candidate notes and persist the cache. Returns count embedded."""
    if not semantic_enabled(cfg):
        return 0
    model_name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
    max_chars = int(cfg.get("recall_semantic_doc_chars", 900))
    entries, cpath, cache, items, keys, to_embed = _missing_and_entries(
        Path(memory_dir), cfg, Path(state_dir), model_name)
    if not to_embed:
        return 0
    texts = [_doc_text(e, max_chars) for _, e in to_embed]
    vecs = None
    if http_backend_enabled(cfg):
        vecs = _http_embed(cfg, model_name, texts, state_dir=Path(state_dir))
        if vecs is not None and len(vecs) != len(texts):
            vecs = None
    # A sync rebuild in a hook can reuse the warm daemon; the detached builder
    # (LIVING_MEMORY_BG=1) embeds directly so it never blocks daemon queries.
    if vecs is None and daemon_enabled(cfg) and os.environ.get("LIVING_MEMORY_BG") != "1":
        try:
            build_timeout = float(cfg.get("recall_semantic_daemon_build_timeout", 60.0))
        except Exception:
            build_timeout = 60.0
        vecs = daemon_embed(texts, cfg, Path(state_dir), timeout=build_timeout)
        if vecs is not None and len(vecs) != len(texts):
            vecs = None
    if vecs is None:
        model = _load_model(cfg) if not http_backend_enabled(cfg) else None
        if model is None:
            return 0
        vecs = _embed(model, texts)
    if vecs is None:
        return 0
    for (key, e), vec in zip(to_embed, vecs):
        items[key] = {
            "mtime_ns": e.get("mtime_ns"),
            "size": e.get("size"),
            "text_sha": _doc_sha(e, max_chars),
            "vec": vec,
        }
    live = set(keys)
    for k in list(items.keys()):
        if k not in live:
            items.pop(k, None)
    cache["items"] = items
    _save_cache(cpath, cache)
    return len(to_embed)


def _lock_path(state_dir: Path) -> Path:
    return Path(state_dir) / "embed-build.lock"


def _spawn_bg(memory_dir: Path, cfg: dict, state_dir: Path) -> bool:
    """Spawn a detached builder for a big cold cache; returns True when spawned."""
    lock = _lock_path(state_dir)
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        if lock.exists():
            try:
                if time.time() - lock.stat().st_mtime < 900:
                    return False
            except OSError:
                pass
            lock.unlink(missing_ok=True)
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except Exception:
        return False
    try:
        env = dict(os.environ)
        env.pop("CLAUDECODE", None)
        env["LIVING_MEMORY_BG"] = "1"
        keys = {k: cfg.get(k) for k in (
            "recall_semantic_mode", "recall_semantic_model", "recall_semantic_min_cos",
            "recall_semantic_gate_cos", "recall_semantic_doc_chars",
            "recall_semantic_backend", "recall_semantic_http_preset",
            "recall_semantic_base_url", "recall_semantic_api_key",
            "recall_semantic_http_timeout", "recall_semantic_http_batch",
            "recall_semantic_http_session_header", "recall_semantic_query_prefix")}
        popen_detached(
            worker_cmd(
                Path(__file__).resolve().parent / "embed_bg.py",
                memory_dir, state_dir, json.dumps(keys),
            ),
            env=env,
        )
        return True
    except Exception:
        try:
            lock.unlink(missing_ok=True)
        except Exception:
            pass
        return False


def prewarm_async(memory_dir: Path, cfg: dict, state_dir: Path) -> bool:
    """Called from SessionStart: start the daemon and a background vector build when cold."""
    if not semantic_enabled(cfg):
        return False
    try:
        model_name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
        if http_backend_enabled(cfg):
            # HTTP preset: no local daemon/model cache; background-build a cold cache.
            _, _, _, _, _, to_embed = _missing_and_entries(Path(memory_dir), cfg, Path(state_dir), model_name)
            sync_max = int(cfg.get("recall_semantic_sync_max_embed", 25))
            if len(to_embed) > sync_max:
                return _spawn_bg(Path(memory_dir), cfg, Path(state_dir))
            return False
        if daemon_enabled(cfg) and _model_cache_present():
            ensure_daemon(cfg, Path(state_dir))
        _, _, _, _, _, to_embed = _missing_and_entries(Path(memory_dir), cfg, Path(state_dir), model_name)
        sync_max = int(cfg.get("recall_semantic_sync_max_embed", 25))
        if len(to_embed) > sync_max and _model_cache_present() and _fastembed_available():
            return _spawn_bg(Path(memory_dir), cfg, Path(state_dir))
    except Exception:
        return False
    return False


def local_fallback_cfg(cfg: dict) -> dict | None:
    """Config for the local fastembed fallback, or None when disabled/unready.

    The fallback never triggers a model download inside a hook: it is only used
    when fastembed is importable and the model cache already has content.
    """
    backend = str(cfg.get("recall_semantic_fallback_backend") or "").strip().lower()
    if backend not in ("local", "fastembed"):
        return None
    if not (_model_cache_present() and _fastembed_available()):
        return None
    fb = dict(cfg)
    fb["recall_semantic_backend"] = "local"
    fb["recall_semantic_http_preset"] = ""
    fb["recall_semantic_base_url"] = ""
    fb["recall_semantic_api_key"] = ""
    fb["recall_semantic_model"] = str(cfg.get("recall_semantic_fallback_model") or DEFAULT_MODEL)
    fb["recall_semantic_min_cos"] = float(cfg.get("recall_semantic_fallback_min_cos", 0.52))
    fb["recall_semantic_gate_cos"] = float(cfg.get("recall_semantic_fallback_gate_cos", 0.45))
    fb["recall_semantic_fill_cos"] = float(cfg.get("recall_semantic_fallback_fill_cos") or 0.0)
    fb["recall_semantic_query_prefix"] = str(cfg.get("recall_semantic_fallback_query_prefix") or "")
    return fb


def _effective_fill_cos(cfg: dict, min_cos: float) -> float:
    explicit = cfg.get("recall_semantic_fill_cos")
    try:
        explicit_f = float(explicit) if explicit is not None else 0.0
    except Exception:
        explicit_f = 0.0
    if explicit_f > 0:
        return explicit_f
    try:
        margin = float(cfg.get("recall_semantic_fill_margin", 0.06))
    except Exception:
        margin = 0.06
    return min_cos + margin


def _set_semantic_meta(meta: dict | None, backend: str, model: str, cfg: dict) -> None:
    if meta is None:
        return
    try:
        min_cos = float(cfg.get("recall_semantic_min_cos", 0.52))
    except Exception:
        min_cos = 0.52
    try:
        gate_cos = float(cfg.get("recall_semantic_gate_cos", 0.45))
    except Exception:
        gate_cos = 0.45
    meta["backend"] = backend
    meta["model"] = model
    meta["min_cos"] = min_cos
    meta["gate_cos"] = gate_cos
    meta["fill_cos"] = _effective_fill_cos(cfg, min_cos)


def _semantic_candidates_core(query: str, memory_dir: Path, cfg: dict, state_dir: Path,
                              top_k: int, scores_out: dict | None) -> list[dict] | None:
    """Score cached note vectors for one backend call.

    Returns None when the HTTP backend failed (caller may try a fallback),
    otherwise the ranked candidate list (possibly empty).
    """
    try:
        from recall_text import clean_query_text
        clean_query = clean_query_text(str(query)[:2000]).strip()
    except Exception:
        clean_query = str(query)[:2000].strip()
    if not clean_query:
        return []
    model_name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
    min_cos = float(cfg.get("recall_semantic_min_cos", 0.50))
    entries, cpath, cache, items, keys, to_embed = _missing_and_entries(
        Path(memory_dir), cfg, Path(state_dir), model_name)
    if not entries:
        return []
    is_http = http_backend_enabled(cfg)
    if to_embed:
        sync_max = int(cfg.get("recall_semantic_sync_max_embed", 25))
        if len(to_embed) > sync_max and os.environ.get("LIVING_MEMORY_BG") != "1":
            # Big cold/invalidated cache: build in the background, lexical-only for now
            # (HTTP and local alike; the prompt hook must never block on hundreds of
            # embeddings).
            _spawn_bg(Path(memory_dir), cfg, Path(state_dir))
            return []
        _build_vectors(Path(memory_dir), cfg, Path(state_dir))
        cache = _load_cache(cpath, model_name)
        items = cache["items"]
    qtext = query_input(clean_query, cfg, model_name)
    qvec = None
    if is_http:
        vecs = _http_embed(cfg, model_name, [qtext], state_dir=Path(state_dir))
        if not vecs:
            return None
        qvec = vecs[0]
    else:
        if daemon_enabled(cfg):
            vecs = daemon_embed([qtext], cfg, Path(state_dir))
            if vecs:
                qvec = vecs[0]
            else:
                # Start the daemon detached for the next prompts; this call falls
                # back to direct in-process embedding.
                ensure_daemon(cfg, Path(state_dir))
        if qvec is None:
            model = _load_model(cfg)
            if model is None:
                return []
            qvec = _embed(model, [qtext])[0]
            if daemon_enabled(cfg):
                ensure_daemon(cfg, Path(state_dir))
    scored: list[tuple[float, dict]] = []
    seen_slugs: set[str] = set()
    for key, e in zip(keys, entries):
        if e["slug"] in seen_slugs:
            continue
        rec = items.get(key)
        if not rec or rec.get("vec") is None:
            continue
        vec = rec["vec"]
        if len(vec) != len(qvec):
            continue
        cos = _cosine(vec, qvec)
        if scores_out is not None:
            scores_out[e["slug"]] = cos
        if cos >= min_cos:
            seen_slugs.add(e["slug"])
            scored.append((cos, e))
    scored.sort(key=lambda x: (-x[0], x[1]["slug"]))
    return [_entry_to_recall(e, cos) for cos, e in scored[:max(1, int(top_k))]]


def semantic_candidates(query: str, memory_dir: Path, cfg: dict, state_dir: Path,
                        top_k: int = 5, scores_out: dict | None = None,
                        meta: dict | None = None) -> list[dict]:
    """Return memory entries whose embedding cosine with `query` >= recall_semantic_min_cos.

    If `scores_out` is a dict it is filled with slug -> cosine for every cached
    note, so callers can gate lexical hits with the same query embedding. If
    `meta` is a dict it receives `backend` ("http" | "local" | "local-fallback"),
    `model` and the effective cosine thresholds (`min_cos`, `gate_cos`,
    `fill_cos`) for that backend/model (the local fallback uses its own scale).

    When the HTTP backend fails (or is cooling down after a recent failure) and
    `recall_semantic_fallback_backend: local` is configured, the call falls back
    to local fastembed vectors/cache; any failure still returns [].
    """
    if not query or not str(query).strip() or not semantic_enabled(cfg):
        return []
    is_http = http_backend_enabled(cfg)
    if meta is not None:
        _set_semantic_meta(meta, "http" if is_http else "local",
                           str(cfg.get("recall_semantic_model") or DEFAULT_MODEL), cfg)
    try:
        res = _semantic_candidates_core(query, memory_dir, cfg, state_dir, top_k, scores_out)
    except Exception:
        res = None if is_http else []
    if res is not None:
        return res
    fb = local_fallback_cfg(cfg)
    if fb is None:
        return []
    try:
        res2 = _semantic_candidates_core(query, memory_dir, fb, state_dir, top_k, scores_out)
    except Exception:
        res2 = []
    _set_semantic_meta(meta, "local-fallback", str(fb.get("recall_semantic_model") or DEFAULT_MODEL), fb)
    return res2 or []


def hybrid_select_memories(memories: list[dict], cands: list[dict], scores: dict,
                           cfg: dict, meta: dict | None = None, limit: int | None = None) -> list[dict]:
    """Combine BM25 lexical hits with semantic candidates.

    - Lexical order is authoritative for exact/identifier matches: semantic
      candidates never displace surviving lexical hits.
    - Lexical hits whose cached vector is semantically far (cos < gate_cos) are
      dropped; notes without a cached vector stay.
    - Free slots are filled from semantic candidates (sorted by cosine), capped
      by `recall_semantic_max_add`.  When lexical already supplied a hit, a
      semantic fill must reach the stricter `fill_cos`; with no lexical anchor
      `min_cos` is enough.
    """
    limit = int(limit if limit is not None else cfg.get("recall_limit", 2))
    max_add = max(0, int(cfg.get("recall_semantic_max_add", 2)))
    if limit <= 0:
        return []
    if max_add <= 0:
        return list(memories)[:limit]
    meta = meta or {}
    gate_cos = float(meta.get("gate_cos", cfg.get("recall_semantic_gate_cos", 0.45)))
    min_cos = float(meta.get("min_cos", cfg.get("recall_semantic_min_cos", 0.52)))
    fill_cos = float(meta.get("fill_cos", _effective_fill_cos(cfg, min_cos)))
    out: list[dict] = []
    seen: set[str] = set()
    for m in memories:
        slug = str(m.get("slug") or "")
        if not slug or slug in seen:
            continue
        if scores and gate_cos > 0 and slug in scores and float(scores[slug]) < gate_cos:
            continue
        out.append(m)
        seen.add(slug)
        if len(out) >= limit:
            break
    had_lexical = bool(out)
    threshold = fill_cos if had_lexical else min_cos
    added = 0
    for c in cands or []:
        if len(out) >= limit or added >= max_add:
            break
        slug = str(c.get("slug") or "")
        if not slug or slug in seen:
            continue
        try:
            cos = float(c.get("_cos")) if c.get("_cos") is not None else float((scores or {}).get(slug, 0.0))
        except Exception:
            cos = 0.0
        if cos < threshold:
            continue
        out.append(c)
        seen.add(slug)
        added += 1
    return out[:limit]
