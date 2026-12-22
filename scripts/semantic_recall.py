#!/usr/bin/env python3
"""Optional multilingual semantic recall layer (fastembed + numpy).

When enabled (`recall_semantic_mode: auto` and `fastembed` importable), prompt
recall can add one extra memory whose cosine similarity to the query is above
`recall_semantic_min_cos` — this catches paraphrases and Russian query <-> English
note matches that lexical BM25 misses. Every failure falls back to lexical-only:
no exception ever escapes into the hooks.

Vectors for memory notes are cached in the project state dir and updated
incrementally (only new/changed files are embedded). The embedding model cache
lives in ~/.claude/living-memory/models (override LIVING_MEMORY_MODEL_DIR).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import memory_core as mc

DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B-Q"
QWEN_QUERY_PREFIX = (
    "Instruct: Given a user prompt, retrieve relevant memory notes that answer it or help with the task.\nQuery:"
)
_MODEL = None
_MODEL_NAME = ""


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
        kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL, env=env, close_fds=True)
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parent / "embed_daemon.py"),
             "--state-dir", str(state_dir), "--model", model_name,
             "--idle-seconds", str(idle)],
            **kwargs,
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
    for e in entries:
        key = str(Path(e["path"]).resolve())
        keys.append(key)
        rec = items.get(key)
        if not (isinstance(rec, dict) and rec.get("mtime_ns") == e.get("mtime_ns")
                and rec.get("size") == e.get("size") and rec.get("vec") is not None):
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
    # A sync rebuild in a hook can reuse the warm daemon; the detached builder
    # (LIVING_MEMORY_BG=1) embeds directly so it never blocks daemon queries.
    if daemon_enabled(cfg) and os.environ.get("LIVING_MEMORY_BG") != "1":
        try:
            build_timeout = float(cfg.get("recall_semantic_daemon_build_timeout", 60.0))
        except Exception:
            build_timeout = 60.0
        vecs = daemon_embed(texts, cfg, Path(state_dir), timeout=build_timeout)
        if vecs is not None and len(vecs) != len(texts):
            vecs = None
    if vecs is None:
        model = _load_model(cfg)
        if model is None:
            return 0
        vecs = _embed(model, texts)
    for (key, e), vec in zip(to_embed, vecs):
        items[key] = {"mtime_ns": e.get("mtime_ns"), "size": e.get("size"), "vec": vec}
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
            "recall_semantic_doc_chars")}
        kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL, env=env, close_fds=True)
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parent / "embed_bg.py"),
             str(memory_dir), str(state_dir), json.dumps(keys)],
            **kwargs,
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
        if daemon_enabled(cfg) and _model_cache_present():
            ensure_daemon(cfg, Path(state_dir))
        _, _, _, _, _, to_embed = _missing_and_entries(Path(memory_dir), cfg, Path(state_dir), model_name)
        sync_max = int(cfg.get("recall_semantic_sync_max_embed", 25))
        if len(to_embed) > sync_max and _model_cache_present() and _fastembed_available():
            return _spawn_bg(Path(memory_dir), cfg, Path(state_dir))
    except Exception:
        return False
    return False


def semantic_candidates(query: str, memory_dir: Path, cfg: dict, state_dir: Path,
                        top_k: int = 5, scores_out: dict | None = None) -> list[dict]:
    """Return memory entries whose embedding cosine with `query` >= recall_semantic_min_cos.

    If `scores_out` is a dict it is filled with slug -> cosine for every cached
    note, so callers can gate lexical hits with the same query embedding.
    """
    if not query or not str(query).strip() or not semantic_enabled(cfg):
        return []
    try:
        import numpy as np
    except Exception:
        return []
    try:
        model_name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
        min_cos = float(cfg.get("recall_semantic_min_cos", 0.50))
        entries, cpath, cache, items, keys, to_embed = _missing_and_entries(
            Path(memory_dir), cfg, Path(state_dir), model_name)
        if not entries:
            return []
        if to_embed:
            sync_max = int(cfg.get("recall_semantic_sync_max_embed", 25))
            if len(to_embed) > sync_max and os.environ.get("LIVING_MEMORY_BG") != "1":
                # Big cold/invalidated cache: build in the background, lexical-only for now.
                _spawn_bg(Path(memory_dir), cfg, Path(state_dir))
                return []
            _build_vectors(Path(memory_dir), cfg, Path(state_dir))
            cache = _load_cache(cpath, model_name)
            items = cache["items"]
        qtext = query_input(str(query)[:2000], cfg, model_name)
        qvec = None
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
            if getattr(vec, "shape", (0,))[0] != qvec.shape[0]:
                continue
            cos = float(np.dot(vec, qvec))
            if scores_out is not None:
                scores_out[e["slug"]] = cos
            if cos >= min_cos:
                seen_slugs.add(e["slug"])
                scored.append((cos, e))
        scored.sort(key=lambda x: (-x[0], x[1]["slug"]))
        return [_entry_to_recall(e, cos) for cos, e in scored[:max(1, int(top_k))]]
    except Exception:
        return []
