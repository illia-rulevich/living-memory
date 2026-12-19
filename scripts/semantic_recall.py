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
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import memory_core as mc

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_MODEL = None
_MODEL_NAME = ""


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


def _cache_path(memory_dir: Path, state_dir: Path, model_name: str) -> Path:
    tag = hashlib.sha1(model_name.encode("utf-8")).hexdigest()[:8]
    return Path(state_dir) / f"embed-cache-{tag}.pkl"


def _load_cache(path: Path, model_name: str) -> dict:
    try:
        if path.exists():
            with open(path, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict) and data.get("model") == model_name and isinstance(data.get("items"), dict):
                return data
    except Exception:
        pass
    return {"version": 1, "model": model_name, "items": {}}


def _save_cache(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(data, f, protocol=4)
        os.replace(tmp, path)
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
    model = _load_model(cfg)
    if model is None:
        return 0
    model_name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
    max_chars = int(cfg.get("recall_semantic_doc_chars", 900))
    entries, cpath, cache, items, keys, to_embed = _missing_and_entries(
        Path(memory_dir), cfg, Path(state_dir), model_name)
    if to_embed:
        vecs = _embed(model, [_doc_text(e, max_chars) for _, e in to_embed])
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
    """Called from SessionStart: start a background vector build when the cache is cold."""
    if not semantic_enabled(cfg):
        return False
    try:
        model = _load_model(cfg)
        if model is None:
            return False
        model_name = str(cfg.get("recall_semantic_model") or DEFAULT_MODEL)
        _, _, _, _, _, to_embed = _missing_and_entries(Path(memory_dir), cfg, Path(state_dir), model_name)
        sync_max = int(cfg.get("recall_semantic_sync_max_embed", 25))
        if len(to_embed) > sync_max:
            return _spawn_bg(Path(memory_dir), cfg, Path(state_dir))
    except Exception:
        return False
    return False


def semantic_candidates(query: str, memory_dir: Path, cfg: dict, state_dir: Path,
                        top_k: int = 5) -> list[dict]:
    """Return memory entries whose embedding cosine with `query` >= recall_semantic_min_cos."""
    if not query or not str(query).strip():
        return []
    model = _load_model(cfg)
    if model is None:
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
        qvec = _embed(model, [str(query)[:2000]])[0]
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
            if cos >= min_cos:
                seen_slugs.add(e["slug"])
                scored.append((cos, e))
        scored.sort(key=lambda x: (-x[0], x[1]["slug"]))
        return [_entry_to_recall(e, cos) for cos, e in scored[:max(1, int(top_k))]]
    except Exception:
        return []
