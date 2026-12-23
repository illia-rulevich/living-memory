"""Tests for the optional semantic recall layer (fakes stand in for fastembed/HTTP)."""
from __future__ import annotations

import json
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import PLUGIN_ROOT, SCRIPTS

sys.path.insert(0, str(SCRIPTS))
import memory_core as mc  # noqa: E402
import semantic_recall as sr  # noqa: E402


class FakeTextEmbedding:
    calls: list[str] = []

    def __init__(self, model_name=None, cache_dir=None):
        self.model_name = model_name
        self.cache_dir = cache_dir

    def embed(self, texts, batch_size=32):
        import numpy as np
        for t in texts:
            low = str(t).lower()
            FakeTextEmbedding.calls.append(str(t))
            if "hiddenword" in low or "загадк" in low:
                v = [1.0, 0.0, 0.0]
            elif "beta" in low:
                v = [0.0, 1.0, 0.0]
            else:
                v = [0.0, 0.0, 1.0]
            yield np.asarray(v, dtype=np.float32)


def _fake_fastembed(monkeypatch):
    pytest.importorskip("numpy")
    mod = types.ModuleType("fastembed")
    mod.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", mod)
    monkeypatch.setattr(sr, "_MODEL", None)
    monkeypatch.setattr(sr, "_MODEL_NAME", "")
    FakeTextEmbedding.calls = []


def _cfg(**over):
    cfg = dict(mc.DEFAULT_CONFIG)
    # Local-path tests must exercise the fastembed fake, not the machine's
    # HTTP default (DEFAULT_CONFIG now points at the Go preset) and never a
    # live daemon. Daemon/HTTP tests opt in explicitly.
    cfg.update({"recall_semantic_mode": "auto", "recall_semantic_min_cos": 0.5,
                "recall_semantic_gate_cos": 0.45,
                "recall_semantic_backend": "local",
                "recall_semantic_http_preset": "",
                "recall_semantic_model": "Qwen/Qwen3-Embedding-0.6B-Q",
                "recall_semantic_daemon": False})
    cfg.update(over)
    return cfg


def _local_project_config(env):
    """Pin a subprocess hook run to the local fake-fastembed backend."""
    env.project_config({
        "recall_semantic_mode": "auto",
        "recall_semantic_backend": "local",
        "recall_semantic_http_preset": "",
        "recall_semantic_model": "Qwen/Qwen3-Embedding-0.6B-Q",
        "recall_semantic_min_cos": 0.52,
        "recall_semantic_gate_cos": 0.45,
        "recall_semantic_daemon": False,
    })


def test_semantic_candidates_filter_rank_and_cache(env, monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    monkeypatch.setenv("LIVING_MEMORY_MODEL_DIR", str(tmp_path / "models"))
    env.add_memory("hidden-note", "Описание без ключевых слов",
                   "The vault phrase is hiddenword-77. See [[other-note]].")
    env.add_memory("beta-note", "beta facts", "beta body")
    env.add_memory("feedback-note", "hiddenword feedback rule", "body", mtype="feedback")
    env.add_memory("disabled-note", "hiddenword disabled note", "body", extra_fm="auto_recall: false\n")
    env.add_global_memory("global-hidden", "hiddenword global", "global hiddenword body")
    cfg = _cfg()

    res = sr.semantic_candidates("расскажи загадку", env.memory_dir, cfg, env.state_dir)
    slugs = [r["slug"] for r in res]
    assert set(slugs) == {"hidden-note", "global-hidden"}
    assert "feedback-note" not in slugs and "disabled-note" not in slugs and "beta-note" not in slugs
    hn = next(r for r in res if r["slug"] == "hidden-note")
    assert hn["_semantic"] is True and hn["_score"] == 10.0 and hn["_cos"] == 1.0
    assert hn["related"] == ["other-note"] and "hiddenword-77" in hn["body"]
    gh = next(r for r in res if r["slug"] == "global-hidden")
    assert gh["scope"] == "global"

    # first call embedded 3 candidate docs + 1 query
    assert len(FakeTextEmbedding.calls) == 4
    # second identical call: only the query is embedded again (docs come from cache)
    sr.semantic_candidates("расскажи загадку", env.memory_dir, cfg, env.state_dir)
    assert len(FakeTextEmbedding.calls) == 5
    # editing one note re-embeds only that note (+ query)
    env.add_memory("hidden-note", "Описание без ключевых слов",
                   "The vault phrase is hiddenword-88, updated body.")
    sr.semantic_candidates("расскажи загадку", env.memory_dir, cfg, env.state_dir)
    assert len(FakeTextEmbedding.calls) == 7
    assert list(env.state_dir.glob("embed-cache-*.json"))


def test_semantic_threshold_and_missing_dependency(env, monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    monkeypatch.setenv("LIVING_MEMORY_MODEL_DIR", str(tmp_path / "models"))
    env.add_memory("hidden-note", "Vault", "hiddenword inside")
    assert [r["slug"] for r in sr.semantic_candidates("beta query", env.memory_dir, _cfg(), env.state_dir)] == []
    assert sr.semantic_candidates("beta query", env.memory_dir, _cfg(recall_semantic_min_cos=1.1), env.state_dir) == []
    # mode off -> no model usage
    FakeTextEmbedding.calls = []
    assert sr.semantic_candidates("загадка", env.memory_dir, _cfg(recall_semantic_mode="off"), env.state_dir) == []
    assert FakeTextEmbedding.calls == []
    # fastembed missing -> silent [] fallback
    monkeypatch.setitem(sys.modules, "fastembed", None)
    monkeypatch.setattr(sr, "_MODEL", None)
    assert sr.semantic_candidates("загадка", env.memory_dir, _cfg(), env.state_dir) == []


def test_user_prompt_submit_adds_one_semantic_memory(env, monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    fake_lib = tmp_path / "fake_lib"
    fake_lib.mkdir()
    (fake_lib / "fastembed.py").write_text(
        "import numpy as np\n"
        "class TextEmbedding:\n"
        "    def __init__(self, model_name=None, cache_dir=None): pass\n"
        "    def embed(self, texts, batch_size=32):\n"
        "        for t in texts:\n"
        "            low = str(t).lower()\n"
        "            if 'hiddenword' in low or 'загадк' in low: v = [1.0, 0.0, 0.0]\n"
        "            elif 'beta' in low: v = [0.0, 1.0, 0.0]\n"
        "            else: v = [0.0, 0.0, 1.0]\n"
        "            yield np.asarray(v, dtype=np.float32)\n",
        encoding="utf-8",
    )
    env.add_memory("hidden-note", "Vault phrase", "The vault phrase is hiddenword-77.")
    _local_project_config(env)
    import numpy as _np
    np_site = os.path.dirname(os.path.dirname(_np.__file__))
    extra = {"PYTHONPATH": os.pathsep.join([str(fake_lib), np_site])}
    out = env.hook_json("user_prompt_submit.py", env.event(prompt="Расскажи загадку"), extra_env=extra)
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "hidden-note" in ctx
    rec = env.feedback_records()[-1]
    assert rec["hits"] and rec["hits"][0]["slug"] == "hidden-note"
    assert list(env.state_dir.glob("embed-cache-*.json"))
    # repeated identical prompt is deduped by recall state
    again = env.hook_json("user_prompt_submit.py", env.event(prompt="Расскажи загадку"), extra_env=extra)
    assert again == {}


def test_semantic_vectors_survive_metadata_only_note_edit(env, monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    monkeypatch.setenv("LIVING_MEMORY_MODEL_DIR", str(tmp_path / "models"))
    p = env.add_memory("hidden-note", "Vault", "hiddenword inside")
    cfg = _cfg()
    assert [r["slug"] for r in sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir)] == ["hidden-note"]
    # Metadata-only frontmatter edit changes mtime/size, not description/body text.
    text = p.read_text(encoding="utf-8")
    p.write_text(text.replace("metadata:\n", 'triggers: ["новый алиас"]\nmetadata:\n'), encoding="utf-8")
    FakeTextEmbedding.calls = []
    assert [r["slug"] for r in sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir)] == ["hidden-note"]
    assert len(FakeTextEmbedding.calls) == 1  # only the query, note was not re-embedded
    # Body edit invalidates the cached vector (note + query re-embedded).
    p.write_text(p.read_text(encoding="utf-8") + "\nchanged body", encoding="utf-8")
    FakeTextEmbedding.calls = []
    sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir)
    assert len(FakeTextEmbedding.calls) >= 2


def test_semantic_big_cold_cache_spawns_background_build(env, monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    monkeypatch.setenv("LIVING_MEMORY_MODEL_DIR", str(tmp_path / "models"))
    env.add_memory("hidden-note", "Vault", "hiddenword inside")
    env.add_memory("beta-note", "beta facts", "beta body")
    spawned = []
    monkeypatch.setattr(sr, "_spawn_bg", lambda *a, **k: spawned.append(a) or True)
    cfg = _cfg(recall_semantic_sync_max_embed=0)
    FakeTextEmbedding.calls = []
    assert sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir) == []
    assert len(spawned) == 1
    assert FakeTextEmbedding.calls == []  # hook did not block on cold embedding
    # the background builder embeds synchronously, after which semantic recall works
    assert sr._build_vectors(env.memory_dir, cfg, env.state_dir) == 2
    FakeTextEmbedding.calls = []
    res = sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir)
    assert [r["slug"] for r in res] == ["hidden-note"]
    assert len(FakeTextEmbedding.calls) == 1  # only the query


class _FakeEmbeddingHandler(BaseHTTPRequestHandler):
    """Local OpenAI-compatible /embeddings fake; records requests for asserts."""

    seen: list[dict] = []
    fail: bool = False

    def log_message(self, format, *args):  # noqa: A002
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        type(self).seen.append({
            "path": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "body": payload,
        })
        if type(self).fail:
            data = b'{"error":{"message":"boom"}}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        inputs = payload.get("input") or []
        data = []
        for i, text in enumerate(inputs):
            low = str(text).lower()
            if "hiddenword" in low or "загадк" in low:
                vec = [1.0, 0.0, 0.0]
            elif "beta" in low:
                vec = [0.0, 1.0, 0.0]
            else:
                vec = [0.0, 0.0, 1.0]
            data.append({"index": i, "embedding": vec})
        raw = json.dumps({"data": data, "model": payload.get("model")}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture
def fake_embed_server():
    _FakeEmbeddingHandler.seen = []
    _FakeEmbeddingHandler.fail = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeEmbeddingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        yield f"http://127.0.0.1:{port}/v1", _FakeEmbeddingHandler
    finally:
        server.shutdown()
        server.server_close()


def _http_cfg(base_url: str, **over):
    cfg = _cfg(
        recall_semantic_backend="http",
        recall_semantic_model="gemini-embedding-2",
        recall_semantic_base_url=base_url,
        recall_semantic_api_key="test-key-123",
    )
    cfg.update(over)
    return cfg


def test_http_backend_preset_headers_and_candidates(env, monkeypatch, fake_embed_server):
    base_url, handler = fake_embed_server
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    monkeypatch.setenv("LIVING_MEMORY_MODEL_DIR", str(env.root / "models"))
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("LIVING_MEMORY_SEMANTIC_API_KEY", raising=False)
    env.add_memory("hidden-note", "Описание без ключевых слов", "The vault phrase is hiddenword-77.")
    env.add_memory("beta-note", "beta facts", "beta body")
    cfg = _http_cfg(base_url, recall_semantic_http_preset="opencode-go")

    assert sr.http_backend_enabled(cfg) is True
    assert sr._http_preset(cfg) == "opencode-go"
    assert sr._http_base_url(cfg) == base_url
    res = sr.semantic_candidates("расскажи загадку", env.memory_dir, cfg, env.state_dir)
    assert [r["slug"] for r in res] == ["hidden-note"]
    assert handler.seen, "expected at least one HTTP embedding request"
    first = handler.seen[0]
    assert first["path"] == "/v1/embeddings"
    assert first["headers"].get("authorization") == "Bearer test-key-123"
    assert first["headers"].get("x-opencode-session"), "Go preset must send session header"
    assert "python" not in (first["headers"].get("user-agent") or "").lower() or \
        first["headers"]["user-agent"] != "Python-urllib/3.x"
    assert first["body"]["model"] == "gemini-embedding-2"
    # candidates go through the HTTP path (docs batch + query); cache file exists
    assert list(env.state_dir.glob("embed-cache-*.json"))


def test_http_backend_generic_no_session_unless_enabled(env, monkeypatch, fake_embed_server):
    base_url, handler = fake_embed_server
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    env.add_memory("hidden-note", "Vault", "hiddenword inside")
    cfg = _http_cfg(base_url)  # generic: no preset, no session header
    assert sr.http_backend_enabled(cfg) is True
    res = sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir)
    assert [r["slug"] for r in res] == ["hidden-note"]
    assert handler.seen
    assert "x-opencode-session" not in handler.seen[0]["headers"]
    # explicit opt-in adds it
    handler.seen = []
    cfg2 = _http_cfg(base_url, recall_semantic_http_session_header=True)
    sr.semantic_candidates("загадка", env.memory_dir, cfg2, env.state_dir)
    assert handler.seen and handler.seen[-1]["headers"].get("x-opencode-session")


def test_http_backend_failure_falls_back_silently(env, monkeypatch, fake_embed_server):
    base_url, handler = fake_embed_server
    handler.fail = True
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    env.add_memory("hidden-note", "Vault", "hiddenword inside")
    cfg = _http_cfg(base_url)
    assert sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir) == []
    assert sr._build_vectors(env.memory_dir, cfg, env.state_dir) == 0


def test_http_failure_uses_local_fallback_and_cooldown(env, monkeypatch, fake_embed_server, tmp_path):
    _fake_fastembed(monkeypatch)
    base_url, handler = fake_embed_server
    handler.fail = True
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "cached-model.bin").write_text("x", encoding="utf-8")
    monkeypatch.setenv("LIVING_MEMORY_MODEL_DIR", str(model_dir))
    env.add_memory("hidden-note", "Vault", "hiddenword inside")
    cfg = _http_cfg(
        base_url,
        recall_semantic_fallback_backend="local",
        recall_semantic_fallback_model="Qwen/Qwen3-Embedding-0.6B-Q",
        recall_semantic_fallback_min_cos=0.5,
        recall_semantic_fallback_gate_cos=0.45,
    )
    scores: dict = {}
    meta: dict = {}
    res = sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir,
                                 scores_out=scores, meta=meta)
    assert [r["slug"] for r in res] == ["hidden-note"]
    assert meta["backend"] == "local-fallback"
    assert meta["model"] == "Qwen/Qwen3-Embedding-0.6B-Q"
    assert meta["gate_cos"] == 0.45 and scores["hidden-note"] == 1.0
    assert list(env.state_dir.glob("embed-cache-*.json"))
    assert list(env.state_dir.glob("embed-http-fail-*.json"))
    seen_after_first = len(handler.seen)
    assert seen_after_first == 1, "failed HTTP attempt should mark cooldown"
    # During cooldown HTTP is skipped entirely and the local fallback is used.
    res2 = sr.semantic_candidates("загадка", env.memory_dir, cfg, env.state_dir)
    assert [r["slug"] for r in res2] == ["hidden-note"]
    assert len(handler.seen) == seen_after_first
    # Cooldown disabled -> HTTP is retried; a successful call clears the marker.
    handler.fail = False
    cfg2 = dict(cfg, recall_semantic_http_fail_cooldown_seconds=0)
    res3 = sr.semantic_candidates("загадка", env.memory_dir, cfg2, env.state_dir)
    assert [r["slug"] for r in res3] == ["hidden-note"]
    assert len(handler.seen) > seen_after_first
    assert not list(env.state_dir.glob("embed-http-fail-*.json"))


def test_http_backend_disabled_by_local_and_mode_off(env, monkeypatch, fake_embed_server):
    base_url, handler = fake_embed_server
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    env.add_memory("hidden-note", "Vault", "hiddenword inside")
    assert sr.http_backend_enabled(_cfg(recall_semantic_backend="local")) is False
    assert sr.http_backend_enabled(_http_cfg(base_url)) is True
    handler.seen = []
    off = _http_cfg(base_url, recall_semantic_mode="off")
    assert sr.semantic_candidates("загадка", env.memory_dir, off, env.state_dir) == []
    assert handler.seen == []


def test_qwen_query_prefix_only_for_qwen_models():
    qwen = {"recall_semantic_model": "Qwen/Qwen3-Embedding-0.6B-Q"}
    mini = {"recall_semantic_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}
    assert sr.query_input("hello", qwen).startswith("Instruct:")
    assert sr.query_input("hello", qwen).endswith("\nQuery:hello")
    assert sr.query_input("hello", mini) == "hello"
    assert sr.query_input("hello", dict(qwen, recall_semantic_query_prefix="X:")).startswith("X:hello")


def test_hybrid_select_memories_gates_fills_and_preserves_lexical_order():
    cfg = {"recall_limit": 2, "recall_semantic_max_add": 2}
    meta = {"min_cos": 0.5, "gate_cos": 0.45, "fill_cos": 0.56}
    lex = [{"slug": "lex1"}, {"slug": "lex2"}]
    cands = [
        {"slug": "s1", "_cos": 0.90},
        {"slug": "s2", "_cos": 0.60},
        {"slug": "s3", "_cos": 0.55},
    ]
    # lex2 fails the semantic gate; lex1 stays first; free slot is filled by s1.
    scores = {"lex1": 0.70, "lex2": 0.40, "s1": 0.90, "s2": 0.60, "s3": 0.55}
    out = sr.hybrid_select_memories(lex, cands, scores, cfg, meta=meta, limit=2)
    assert [m["slug"] for m in out] == ["lex1", "s1"]

    # With a lexical anchor, a semantic fill must reach fill_cos.
    meta_strict = dict(meta, fill_cos=0.95)
    out2 = sr.hybrid_select_memories(lex, cands, scores, cfg, meta=meta_strict, limit=2)
    assert [m["slug"] for m in out2] == ["lex1"]

    # No lexical anchor: min_cos is enough, up to max_add semantic notes.
    scores_none = {"s1": 0.90, "s2": 0.60, "s3": 0.55}
    out3 = sr.hybrid_select_memories([], cands, scores_none, cfg, meta=meta, limit=2)
    assert [m["slug"] for m in out3] == ["s1", "s2"]
    cfg_one = dict(cfg, recall_semantic_max_add=1)
    out4 = sr.hybrid_select_memories([], cands, scores_none, cfg_one, meta=meta, limit=2)
    assert [m["slug"] for m in out4] == ["s1"]

    # Notes without a cached vector cannot be gated and keep their slot.
    lex_uncached = [{"slug": "new-note"}, {"slug": "lex2"}]
    out5 = sr.hybrid_select_memories(lex_uncached, cands, {"lex2": 0.1, "s1": 0.9},
                                     cfg, meta=meta, limit=2)
    assert [m["slug"] for m in out5] == ["new-note", "s1"]


def test_semantic_candidates_cleans_attachment_paths_from_query(env, monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch)
    monkeypatch.setenv("LIVING_MEMORY_GLOBAL_DIR", str(env.global_dir))
    monkeypatch.setenv("LIVING_MEMORY_MODEL_DIR", str(tmp_path / "models"))
    env.add_memory("hidden-note", "Описание", "The vault phrase is hiddenword-77.")
    sr.semantic_candidates(
        "@C:/Users/user/AppData/Local/JetBrains/AIR/prompt-attachments/AIR_Screenshot_2026.png\n\nзагадка",
        env.memory_dir, _cfg(), env.state_dir,
    )
    queries = [c for c in FakeTextEmbedding.calls if "загадк" in c.lower()]
    assert queries, FakeTextEmbedding.calls
    assert all("AIR_Screenshot" not in c and "prompt-attachments" not in c for c in queries)


def test_user_prompt_submit_semantic_keeps_lexical_first_and_fills_second(env, tmp_path):
    pytest.importorskip("numpy")
    fake_lib = tmp_path / "fake_lib"
    fake_lib.mkdir()
    (fake_lib / "fastembed.py").write_text(
        "import numpy as np\n"
        "class TextEmbedding:\n"
        "    def __init__(self, model_name=None, cache_dir=None): pass\n"
        "    def embed(self, texts, batch_size=32):\n"
        "        for t in texts:\n"
        "            low = str(t).lower()\n"
        "            if 'magnet' in low or 'querymarker' in low: v = [1.0, 0.0, 0.0]\n"
        "            elif 'alpha flag' in low: v = [0.8, 0.6, 0.0]\n"
        "            else: v = [0.0, 0.0, 1.0]\n"
        "            yield np.asarray(v, dtype=np.float32)\n",
        encoding="utf-8",
    )
    env.add_memory("lexical-a", "QZ123 config flag", "Alpha flag details.")
    env.add_memory("semantic-b", "Vault phrase", "The magnet phrase is hidden here.")
    _local_project_config(env)
    import numpy as _np
    np_site = os.path.dirname(os.path.dirname(_np.__file__))
    extra = {"PYTHONPATH": os.pathsep.join([str(fake_lib), np_site])}
    out = env.hook_json("user_prompt_submit.py", env.event(prompt="QZ123 querymarker"), extra_env=extra)
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "semantic-b" in ctx and "lexical-a" in ctx
    # Exact lexical hit keeps top-1; high-confidence semantic fills the second slot.
    assert ctx.index("lexical-a") < ctx.index("semantic-b")


def test_user_prompt_submit_semantic_gate_drops_far_lexical_hit(env, tmp_path):
    pytest.importorskip("numpy")
    fake_lib = tmp_path / "fake_lib"
    fake_lib.mkdir()
    (fake_lib / "fastembed.py").write_text(
        "import numpy as np\n"
        "class TextEmbedding:\n"
        "    def __init__(self, model_name=None, cache_dir=None): pass\n"
        "    def embed(self, texts, batch_size=32):\n"
        "        for t in texts:\n"
        "            low = str(t).lower()\n"
        "            if 'magnet' in low or 'querymarker' in low: v = [1.0, 0.0, 0.0]\n"
        "            else: v = [0.0, 0.0, 1.0]\n"
        "            yield np.asarray(v, dtype=np.float32)\n",
        encoding="utf-8",
    )
    env.add_memory("lexical-a", "QZ123 config flag", "Flag details.")
    env.add_memory("semantic-c", "Vault phrase", "The magnet phrase lives here.")
    _local_project_config(env)
    import numpy as _np
    np_site = os.path.dirname(os.path.dirname(_np.__file__))
    extra = {"PYTHONPATH": os.pathsep.join([str(fake_lib), np_site])}
    out = env.hook_json("user_prompt_submit.py", env.event(prompt="QZ123 querymarker"), extra_env=extra)
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "semantic-c" in ctx
    assert "lexical-a" not in ctx  # cosine 0 < recall_semantic_gate_cos
