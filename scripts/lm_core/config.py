"""Configuration defaults, markers and shared constants for living-memory."""
from __future__ import annotations

import os
import re
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = PLUGIN_DIR / "config.json"
# Machine-local override (gitignored): lets this PC run e.g. the OpenCode Go
# HTTP embedding preset while the committed defaults stay local fastembed.
CONFIG_LOCAL_PATH = PLUGIN_DIR / "config.local.json"


def daemon_dir() -> Path:
    """State dir of the shared embedding daemon (status/lock/log files).

    One daemon per machine and model serves every Claude project so parallel
    sessions do not each load a copy of the embedding model (~1+ GB RAM).
    Per-project vector caches stay in each project's state dir.
    Override with LIVING_MEMORY_DAEMON_DIR.
    """
    env = os.environ.get("LIVING_MEMORY_DAEMON_DIR")
    if env and env.strip():
        return Path(env.strip())
    return Path.home() / ".claude" / "living-memory" / "daemon"

DEFAULT_CONFIG = {
    "extract_enabled": True,
    "extract_model": "haiku",
    "extract_max_memories": 2,
    "first_nudge_after": 15,
    "nudge_every": 25,
    "max_nudges": 0,
    "stop_reflect_enabled": True,
    "max_stop_reflections": 1,
    "stop_min_assistant_turns": 6,
    "stop_min_tool_uses": 12,
    "stop_min_user_prompts": 3,
    "stop_review_prompt_min": 1,
    "stop_block_on_review": True,
    "stop_pending_reminder": True,
    # prompt recall (BM25F + evidence gate)
    "recall_limit": 2,
    "recall_max_chars": 1800,
    "recall_excerpt_chars": 350,
    "recall_min_score": 8.0,
    "recall_keep_ratio": 0.6,
    "recall_skill_limit": 1,
    "recall_skill_min_score": 9.0,
    "recall_skill_keep_ratio": 0.6,
    "recall_max_query_terms": 16,
    "recall_ref_prior": 1.10,
    "recall_head_idf_min": 4.0,
    "recall_head_frac_min": 0.30,
    "recall_skill_head_idf_min": 2.4,
    "recall_skill_head_frac_min": 0.45,
    "recall_body_rare_idf_min": 3.7,
    "recall_dedup_turns": 20,
    "recall_index_cache": True,
    "recall_threshold_scale": True,
    "recall_semantic_mode": "auto",
    "recall_semantic_model": "Qwen/Qwen3-Embedding-0.6B-Q",
    "recall_semantic_backend": "local",  # local (fastembed) | http (OpenAI-compatible /embeddings)
    "recall_semantic_http_preset": "",  # opencode-go enables Go preset (base URL + session header + local key)
    "recall_semantic_base_url": "",
    "recall_semantic_api_key": "",
    "recall_semantic_http_timeout": 30.0,
    "recall_semantic_http_batch": 32,
    "recall_semantic_http_session_header": False,
    "recall_semantic_min_cos": 0.52,
    "recall_semantic_gate_cos": 0.45,
    # When lexical already has a surviving hit, only higher-confidence semantic
    # candidates may fill remaining slots. 0 means min_cos + fill_margin.
    "recall_semantic_fill_cos": 0.0,
    "recall_semantic_fill_margin": 0.06,
    # HTTP -> local fallback (e.g. remote embeddings unreachable/rate-limited).
    "recall_semantic_fallback_backend": "",  # "" | local (fastembed + daemon)
    "recall_semantic_fallback_model": "Qwen/Qwen3-Embedding-0.6B-Q",
    "recall_semantic_fallback_min_cos": 0.52,
    "recall_semantic_fallback_gate_cos": 0.45,
    "recall_semantic_fallback_fill_cos": 0.0,
    "recall_semantic_http_fail_cooldown_seconds": 300.0,
    "recall_semantic_max_add": 2,
    "recall_semantic_doc_chars": 900,
    "recall_semantic_sync_max_embed": 25,
    "recall_semantic_daemon": True,
    "recall_semantic_daemon_idle_seconds": 3600,
    "recall_semantic_daemon_timeout": 2.0,
    "recall_semantic_daemon_build_timeout": 60.0,
    "memory_review_days": 90,
    "memory_index_top_n": 150,
    "feedback_excerpt_chars": 400,
    "recall_feedback_enabled": True,
    "recall_feedback_max_events": 25,
    # action-triggered recall (PostToolBatch)
    "action_recall_mode": "on",  # on | shadow | off
    "action_recall_read_triggers": True,
    "action_recall_failure_recall": True,
    "action_recall_limit": 1,
    "action_recall_skill_limit": 0,
    "action_recall_max_chars": 800,
    "action_recall_excerpt_chars": 280,
    "action_recall_min_score": 8.0,
    "action_recall_keep_ratio": 0.75,
    "action_recall_cooldown_seconds": 60,
    "action_recall_max_per_turn": 2,
    "action_recall_max_per_session": 12,
    "action_recall_session_chars": 6000,
    "action_recall_max_fuzzy_doc_bytes": 20000,
    # session start / feedback
    "feedback_max_chars": 8500,
    "session_start_max_chars": 9500,
}

RECALL_MARKER = "Relevant project memory recalled"
ACTION_RECALL_MARKER = "Project memory related to this action"
RECALL_FEEDBACK_FILENAME = "recall-feedback.jsonl"
RECALL_INJECTIONS_FILENAME = "recall-injections.jsonl"
EVENTS_FILENAME = "events.jsonl"
RECALL_TRIGGERS_FILENAME = "recall-triggers-v1.json"
RECALL_STATE_PREFIX = "recall-state-"
RECALL_INDEX_VERSION = "bm25f-v8"
RECALL_OUTCOMES = {"used", "ignored", "misleading"}
RECALL_MARGINAL_VALUES = {"essential", "helpful", "redundant", "harmful"}

MEMORY_TYPES = {"user", "feedback", "project", "reference"}

SECRET_PATTERNS = [
    re.compile(r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{6,}"),
    re.compile(r"://[^/\s:@]+:[^/\s@]+@"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{20,}"),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
]


