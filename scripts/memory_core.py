#!/usr/bin/env python3
"""Shared core for the living-memory plugin.

Memory store: the native Claude Code auto-memory directory of the current
project (sibling `memory/` of the session transcript). One fact = one
markdown file with YAML frontmatter; MEMORY.md is the index.

Project skills live in <project>/.claude/skills or <project>/.agents/skills.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from recall_text import (
    identifier_keys,
    is_identifier,
    normalize as recall_normalize,
    sanitize_context_text,
    stem_ru,
    strip_provenance,
    tokenize_doc,
    tokenize_query,
)

PLUGIN_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PLUGIN_DIR / "config.json"

DEFAULT_CONFIG = {
    "extract_enabled": True,
    "extract_model": "haiku",
    "first_nudge_after": 15,
    "nudge_every": 25,
    "max_nudges": 8,
    "stop_reflect_enabled": True,
    "max_stop_reflections": 5,
    "stop_min_assistant_turns": 6,
    "stop_min_tool_uses": 12,
    "stop_min_user_prompts": 3,
    # prompt recall (BM25F + evidence gate)
    "recall_limit": 2,
    "recall_max_chars": 1600,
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
    "recall_semantic_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "recall_semantic_min_cos": 0.50,
    "recall_semantic_max_add": 1,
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
    "feedback_max_chars": 8000,
    "session_start_max_chars": 9000,
    "extract_context_max_chars": 9500,
}

RECALL_MARKER = "Relevant project memory recalled"
ACTION_RECALL_MARKER = "Project memory related to this action"
RECALL_FEEDBACK_FILENAME = "recall-feedback.jsonl"
RECALL_INDEX_FILENAME = "recall-index-v2.pkl"
RECALL_TRIGGERS_FILENAME = "recall-triggers-v1.json"
RECALL_STATE_PREFIX = "recall-state-"
RECALL_INDEX_VERSION = "bm25f-v7"
RECALL_OUTCOMES = {"used", "ignored", "misleading"}

MEMORY_TYPES = {"user", "feedback", "project", "reference"}

SECRET_PATTERNS = [
    re.compile(r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{6,}"),
    re.compile(r"://[^/\s:@]+:[^/\s@]+@"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{20,}"),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
]


# --------------------------------------------------------------------------
# config / context

def load_config(project_root: Path | None = None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    try:
        if CONFIG_PATH.exists():
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cfg.update(data)
        if project_root:
            proj_cfg = Path(project_root) / ".claude" / "living-memory.json"
            if proj_cfg.exists():
                data = json.loads(proj_cfg.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    cfg.update(data)
    except Exception:
        pass
    if os.environ.get("LIVING_MEMORY_MODEL"):
        cfg["extract_model"] = os.environ["LIVING_MEMORY_MODEL"]
    if os.environ.get("LIVING_MEMORY_EXTRACT_ENABLED"):
        val = os.environ["LIVING_MEMORY_EXTRACT_ENABLED"].strip().lower()
        cfg["extract_enabled"] = val not in ("0", "false", "no", "off")
    return cfg


def slugify_project(cwd: str) -> str:
    # Claude Code maps every non-alphanumeric character of the project path to "-"
    # (dots and underscores included), not just path separators.
    p = str(Path(cwd).resolve())
    return re.sub(r"[^A-Za-z0-9]", "-", p)


def find_project_root(cwd: str | Path) -> Path:
    p = Path(cwd).resolve()
    home = Path.home().resolve()
    for cand in [p, *p.parents]:
        # The user's home dir has ~/.claude (plugins/config) — never treat it as a project root
        # unless cwd itself is home.
        if cand == home and p != home:
            break
        if (
            (cand / ".git").exists()
            or (cand / "AGENTS.md").exists()
            or (cand / "CLAUDE.md").exists()
            or (cand / ".claude").exists()
        ):
            return cand
    return p


def global_memory_dir() -> Path:
    """Cross-project memory directory (facts true for every project: user style, machine, gateways)."""
    env = os.environ.get("LIVING_MEMORY_GLOBAL_DIR")
    if env:
        return Path(env)
    return Path.home() / ".claude" / "living-memory" / "global"


LINK_RE = re.compile(r"\[\[([A-Za-z0-9][A-Za-z0-9_.\-]{0,80})\]\]")


def extract_links(text: str) -> list[str]:
    """Return unique [[slug]] targets in order of appearance."""
    out: list[str] = []
    seen: set[str] = set()
    for m in LINK_RE.finditer(str(text or "")):
        slug = m.group(1).strip().lower()
        if slug and slug not in seen:
            seen.add(slug)
            out.append(slug)
    return out[:12]


class Ctx:
    """Resolved paths for one hook invocation / session."""

    def __init__(self, event: dict | None = None, transcript_path: str | None = None,
                 cwd: str | None = None, session_id: str | None = None):
        event = event or {}
        transcript_path = transcript_path or event.get("transcript_path")
        cwd = cwd or event.get("cwd") or os.getcwd()
        session_id = session_id or event.get("session_id") or "default"
        if transcript_path:
            proj_dir = Path(transcript_path).resolve().parent
        else:
            proj_dir = Path.home() / ".claude" / "projects" / slugify_project(cwd)
        self.session_id = str(session_id)
        self.transcript_path = Path(transcript_path) if transcript_path else None
        self.proj_dir = proj_dir
        self.memory_dir = proj_dir / "memory"
        self.global_memory_dir = global_memory_dir()
        env_state = os.environ.get("LIVING_MEMORY_STATE_DIR")
        self.state_dir = Path(env_state) if env_state else proj_dir / ".living-memory-state"
        self.project_root = find_project_root(cwd)
        self.cwd = cwd
        self.config = load_config(self.project_root)

    def ensure_memory(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        index = self.memory_dir / "MEMORY.md"
        if not index.exists():
            index.write_text("# Memory Index\n\n", encoding="utf-8", newline="\n")

    def state_path(self) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", self.session_id) or "default"
        return self.state_dir / f"{safe}.json"

    def load_state(self) -> dict:
        p = self.state_path()
        try:
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    def save_state(self, state: dict) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            p = self.state_path()
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8", newline="\n")
            os.replace(tmp, p)
        except Exception:
            pass

    def log(self, message: str) -> None:
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with open(self.state_dir / "living-memory.log", "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")
        except Exception:
            pass

    def skills_dirs(self) -> list[Path]:
        """Primary skills dir: .claude/skills when present, else .agents/skills."""
        for name in (".claude", ".agents"):
            d = self.project_root / name / "skills"
            if d.exists():
                return [d]
        return []


# --------------------------------------------------------------------------
# frontmatter / memory files

def yaml_scalar(value: str) -> str:
    s = " ".join(str(value).split())
    if (
        s == ""
        or ": " in s
        or " #" in s
        or s[0] in "-?:,[]{}#&*!|>'\"%@`"
        or s.lower() in ("true", "false", "null", "yes", "no")
    ):
        return json.dumps(s, ensure_ascii=False)
    return s


def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text

    fm: dict = {}
    cur_key = None
    i = 1
    while i < end:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if m:
            key, val = m.group(1), m.group(2).strip()
            if val in ("|", "|-", ">", ">-", "|+", ">+"):
                folded = val.startswith(">")
                block = []
                i += 1
                while i < end and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                    block.append(lines[i].strip() if not folded else lines[i].strip())
                    i += 1
                if folded:
                    fm[key] = " ".join(x for x in block if x).strip()
                else:
                    fm[key] = "\n".join(block).strip()
                cur_key = None
                continue
            if val == "":
                # nested map or block list expected
                i += 1
                # look at next meaningful indented line to distinguish list vs map
                probe = i
                while probe < end and not lines[probe].strip():
                    probe += 1
                if probe < end and lines[probe].startswith((" ", "\t")) and lines[probe].strip().startswith("-"):
                    items = []
                    while i < end and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                        s = lines[i].strip()
                        if s.startswith("-"):
                            item = s[1:].strip().strip("'\"")
                            if item:
                                items.append(item)
                        elif s:
                            break
                        i += 1
                    fm[key] = items
                else:
                    sub = {}
                    while i < end and lines[i].startswith((" ", "\t")):
                        sm = re.match(r"^\s+([A-Za-z0-9_-]+):\s*(.*)$", lines[i])
                        if sm:
                            sub[sm.group(1)] = sm.group(2).strip().strip("'\"")
                        i += 1
                    fm[key] = sub
                cur_key = None
                continue
            if val.startswith("[") and val.endswith("]"):
                try:
                    fm[key] = json.loads(val)
                except Exception:
                    inner = val[1:-1].strip()
                    fm[key] = [
                        x.strip().strip("'\"")
                        for x in inner.split(",")
                        if x.strip()
                    ] if inner else []
                cur_key = None
                i += 1
                continue
            if val.startswith('"') and val.endswith('"'):
                try:
                    fm[key] = json.loads(val)
                except Exception:
                    # Malformed quoted scalar (e.g. unescaped backslashes): keep raw text
                    # instead of failing the whole file.
                    fm[key] = val[1:-1]
            else:
                fm[key] = val.strip("'\"")
            cur_key = key
            i += 1
            continue
        # continuation line for plain scalar
        if cur_key and (line.startswith((" ", "\t"))):
            fm[cur_key] = (str(fm.get(cur_key, "")) + " " + line.strip()).strip()
        i += 1
    body = "\n".join(lines[end + 1:]).lstrip("\n")
    return fm, body


def memory_type(fm: dict) -> str:
    md = fm.get("metadata")
    if isinstance(md, dict):
        t = md.get("type")
        if t:
            return str(t)
    t = fm.get("type")
    return str(t) if t else "note"


def read_memory_entries(memory_dir: Path) -> list[dict]:
    entries = []
    if not memory_dir.exists():
        return entries
    for path in sorted(memory_dir.glob("*.md")):
        if path.name == "MEMORY.md" or path.name.startswith("."):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        try:
            fm, body = parse_frontmatter(text)
        except Exception:
            fm, body = {}, text
        try:
            st = path.stat()
        except OSError:
            continue
        paths = fm.get("paths") or []
        triggers = fm.get("triggers") or []
        if isinstance(paths, str):
            paths = [paths]
        if isinstance(triggers, str):
            triggers = [triggers]
        auto_recall = fm.get("auto_recall", True)
        if isinstance(auto_recall, str):
            auto_recall = auto_recall.strip().lower() not in ("false", "no", "0", "off")
        failure_recall = fm.get("failure_recall", True)
        if isinstance(failure_recall, str):
            failure_recall = failure_recall.strip().lower() not in ("false", "no", "0", "off")
        pin_index = fm.get("pin_index", False)
        if isinstance(pin_index, str):
            pin_index = pin_index.strip().lower() in ("true", "yes", "1", "on")
        failure_codes = fm.get("failure_codes") or []
        failure_triggers = fm.get("failure_triggers") or []
        if isinstance(failure_codes, str):
            failure_codes = [failure_codes]
        if isinstance(failure_triggers, str):
            failure_triggers = [failure_triggers]
        entries.append({
            "slug": path.stem,
            "name": str(fm.get("name") or path.stem),
            "description": str(fm.get("description") or ""),
            "type": memory_type(fm),
            "body": body.strip(),
            "path": path,
            "mtime": st.st_mtime,
            "mtime_ns": st.st_mtime_ns,
            "size": st.st_size,
            "paths": [str(x) for x in paths if str(x).strip()],
            "triggers": [str(x) for x in triggers if str(x).strip()],
            "auto_recall": bool(auto_recall),
            "failure_recall": bool(failure_recall),
            "failure_codes": [str(x) for x in failure_codes if str(x).strip()],
            "failure_triggers": [str(x) for x in failure_triggers if str(x).strip()],
            "expires": str(fm.get("expires") or "").strip(),
            "verified": str(fm.get("verified") or "").strip(),
            "pin_index": bool(pin_index),
        })
    return entries


def candidate_skills(memory_dir: Path) -> list[dict]:
    d = memory_dir / ".candidates" / "skills"
    out = []
    if not d.exists():
        return out
    for path in sorted(d.glob("*.md")):
        if path.name.startswith("."):
            continue
        try:
            fm, body = parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        out.append({
            "slug": path.stem,
            "name": str(fm.get("name") or path.stem),
            "description": str(fm.get("description") or ""),
            "path": path,
            "body": body,
        })
    return out


def contains_secret(text: str) -> bool:
    return any(p.search(text) for p in SECRET_PATTERNS)


def write_memory(memory_dir: Path, slug: str, mtype: str, description: str,
                 body: str, title: str | None = None,
                 max_body_chars: int | None = 6000,
                 skip_secret_check: bool = False,
                 add_to_index: bool = True) -> Path | None:
    slug = re.sub(r"[^a-z0-9-]+", "-", slug.lower().replace("_", "-").replace(" ", "-")).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)[:64]
    if len(slug) < 3:
        return None
    if mtype not in MEMORY_TYPES:
        mtype = "reference"
    description = " ".join(str(description).split())[:240]
    body = str(body).strip()
    if not description or not body:
        return None
    if max_body_chars and len(body) > max_body_chars:
        body = body[:max_body_chars].rstrip() + "\n..."
    if not skip_secret_check and contains_secret("\n".join([slug, description, body])):
        return None
    memory_dir.mkdir(parents=True, exist_ok=True)
    path = memory_dir / f"{slug}.md"
    if path.exists():
        return None
    content = (
        "---\n"
        f"name: {slug}\n"
        f"description: {yaml_scalar(description)}\n"
        "metadata:\n"
        f"  type: {mtype}\n"
        "---\n\n"
        f"{body.rstrip()}\n"
    )
    path.write_text(content, encoding="utf-8", newline="\n")
    if add_to_index:
        append_index(memory_dir, slug, title or slug.replace("-", " "), description)
    return path


def _acquire_index_lock(lock_path: Path, timeout: float = 2.0) -> bool:
    """Best-effort cross-platform lock file (O_EXCL) with stale-lock cleanup."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, str(os.getpid()).encode("ascii"))
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > 30:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        except OSError:
            return False


def _append_index_locked(memory_dir: Path, slug: str, title: str, description: str) -> None:
    index = memory_dir / "MEMORY.md"
    if not index.exists():
        index.write_text("# Memory Index\n\n", encoding="utf-8", newline="\n")
    text = index.read_text(encoding="utf-8", errors="replace")
    if f"({slug}.md)" in text:
        return
    title = " ".join(str(title).split())[:80] or slug
    line = f"- [{title}]({slug}.md) — {description}"
    lines = text.splitlines()
    pos = 0
    while pos < len(lines) and not lines[pos].strip():
        pos += 1
    if pos < len(lines) and lines[pos].lstrip().startswith("#"):
        pos += 1
        if pos < len(lines) and not lines[pos].strip():
            pos += 1
    new_lines = lines[:pos] + [line] + lines[pos:]
    tmp = index.with_name(f".MEMORY.md.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text("\n".join(new_lines) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, index)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def append_index(memory_dir: Path, slug: str, title: str, description: str) -> None:
    """Insert a new index line at the top of MEMORY.md, never rewriting existing lines.

    Claude Code injects MEMORY.md into context at session start but caps it (~200
    lines), so the newest entries must sit at the top to stay visible. Existing
    content (possibly written by the native auto-memory or by other tools) is kept
    verbatim; a slug that is already linked is a no-op. Parallel sessions can run
    SessionEnd extraction at the same time, so the read-modify-write is guarded by
    a lock file in the state dir and the result is written atomically.
    """
    memory_dir.mkdir(parents=True, exist_ok=True)
    lock_path = _default_state_dir_for_memory(memory_dir) / "memory-index.lock"
    locked = _acquire_index_lock(lock_path)
    try:
        _append_index_locked(memory_dir, slug, title, description)
    finally:
        if locked:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass


def git_commit(memory_dir: Path, message: str) -> bool:
    git = shutil.which("git")
    if not git or not memory_dir.exists():
        return False
    try:
        if not (memory_dir / ".git").exists():
            init = subprocess.run([git, "-C", str(memory_dir), "init", "-q"], capture_output=True, timeout=10)
            if init.returncode != 0:
                return False
        add = subprocess.run([git, "-C", str(memory_dir), "add", "-A"], capture_output=True, timeout=10)
        if add.returncode != 0:
            return False
        diff = subprocess.run([git, "-C", str(memory_dir), "diff", "--cached", "--quiet"], capture_output=True, timeout=10)
        if diff.returncode == 0:
            return False
        if diff.returncode != 1:
            return False
        commit = subprocess.run(
            [git, "-C", str(memory_dir), "-c", "user.name=living-memory",
             "-c", "user.email=living-memory@local", "commit", "-q", "-m", message],
            capture_output=True, timeout=15,
        )
        return commit.returncode == 0
    except Exception:
        return False


# --------------------------------------------------------------------------
# search / recall (BM25F + evidence gate + disk cache)

WORD_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-./]*|[А-Яа-яЁё]{3,}")

BM25_K1 = 1.5
BM25_FIELD_B = {"title": 0.4, "desc": 0.4, "body": 0.4}
BM25_FIELD_W = {"title": 3.0, "desc": 2.5, "body": 1.0}
RECALL_INDEX_MEM_FILENAME = "recall-index-mem-v2.pkl"
RECALL_INDEX_SKILLS_FILENAME = "recall-index-skills-v2.pkl"


def tokenize(text: str) -> list[str]:
    """Backward-compatible helper used by older tools; returns stems."""
    return tokenize_doc(text)


def _default_state_dir_for_memory(memory_dir: Path) -> Path:
    env = os.environ.get("LIVING_MEMORY_STATE_DIR")
    if env:
        return Path(env)
    return Path(memory_dir).resolve().parent / ".living-memory-state"


def _default_state_dir_for_project(project_root: Path) -> Path:
    env = os.environ.get("LIVING_MEMORY_STATE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".claude" / "projects" / slugify_project(str(project_root)) / ".living-memory-state"


def _memory_corpus_fingerprint(memory_dir: Path) -> str:
    parts = []
    dirs = [(Path(memory_dir), "")]
    try:
        gdir = global_memory_dir()
        if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
            dirs.append((gdir, "g:"))
    except Exception:
        pass
    for d, prefix in dirs:
        try:
            for p in sorted(d.glob("*.md")):
                if p.name == "MEMORY.md" or p.name.startswith("."):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                parts.append(f"{prefix}{p.name}:{st.st_mtime_ns}:{st.st_size}")
        except Exception:
            pass
    return hashlib.sha1(("|".join(parts)).encode("utf-8", errors="replace")).hexdigest()


def _skill_files(project_root: Path) -> list[tuple[str, Path]]:
    seen_real: set[str] = set()
    seen_slugs: set[str] = set()
    out: list[tuple[str, Path]] = []
    for d in (Path(project_root) / ".claude" / "skills", Path(project_root) / ".agents" / "skills"):
        if not d.exists():
            continue
        try:
            children = sorted(d.iterdir())
        except Exception:
            continue
        for child in children:
            sk = child / "SKILL.md"
            if not sk.exists():
                continue
            slug = child.name
            if slug in seen_slugs:
                continue
            try:
                real = str(sk.resolve()).lower()
            except Exception:
                continue
            if real in seen_real:
                continue
            seen_real.add(real)
            seen_slugs.add(slug)
            out.append((slug, sk))
    return out


def _skills_corpus_fingerprint(project_root: Path) -> str:
    parts = []
    for slug, sk in _skill_files(project_root):
        try:
            st = sk.stat()
            parts.append(f"{slug}:{st.st_mtime_ns}:{st.st_size}")
        except Exception:
            continue
    return hashlib.sha1(("|".join(parts)).encode("utf-8", errors="replace")).hexdigest()


def _build_bm25_index(specs: list[dict]) -> dict:
    items: list[dict] = []
    postings: dict[str, list[int]] = {}
    total_lens: dict[str, int] = {}
    for idx, spec in enumerate(specs):
        fields: dict[str, dict[str, int]] = {}
        lens: dict[str, int] = {}
        for fname, text in spec.get("fields", {}).items():
            toks = tokenize_doc(text)
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            fields[fname] = counts
            lens[fname] = len(toks)
            total_lens[fname] = total_lens.get(fname, 0) + len(toks)
        all_terms: set[str] = set()
        for counts in fields.values():
            all_terms.update(counts)
        for t in all_terms:
            postings.setdefault(t, []).append(idx)
        meta = dict(spec.get("meta", {}))
        meta["fields"] = fields
        meta["lens"] = lens
        items.append(meta)
    n = len(items)
    df = {t: len(ids) for t, ids in postings.items()}
    avg = {}
    for fname in ("title", "desc", "body"):
        avg[fname] = (total_lens.get(fname, 0) / n) if n else 1.0
        if avg[fname] <= 0:
            avg[fname] = 1.0
    return {
        "items": items,
        "postings": postings,
        "df": df,
        "vocab": sorted(df),
        "avg": avg,
        "N": n,
    }


def _memory_title_text(entry: dict) -> str:
    slug = str(entry.get("slug") or "")
    name = str(entry.get("name") or "")
    parts: list[str] = []
    if name and name != slug:
        parts.append(name)
    for seg in re.split(r"[-_./\s]+", slug):
        if seg and not seg.isdigit() and seg.lower() not in ("fact", "ref", "md"):
            parts.append(seg)
    if not parts:
        parts = [name or slug]
    return " ".join(parts)


def _build_memory_index(memory_dir: Path) -> dict:
    entries = read_memory_entries(memory_dir)
    seen_slugs = {e["slug"] for e in entries}
    try:
        gdir = global_memory_dir()
        if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
            for ge in read_memory_entries(gdir):
                if ge["slug"] in seen_slugs:
                    continue  # project memory wins on slug collision
                ge["scope"] = "global"
                entries.append(ge)
    except Exception:
        pass
    specs: list[dict] = []
    triggers: list[dict] = []
    for e in entries:
        auto = bool(e.get("auto_recall", True))
        triggers.append({
            "slug": e["slug"],
            "name": e["name"],
            "description": e["description"],
            "type": e["type"],
            "paths": list(e.get("paths") or []),
            "triggers": list(e.get("triggers") or []),
            "auto_recall": auto,
            "mtime_ns": int(e.get("mtime_ns") or 0),
            "path": str(e.get("path") or ""),
        })
        if e["type"] == "feedback" or not auto:
            continue
        desc_text = strip_provenance(e.get("description", ""))
        extra = " ".join(list(e.get("paths") or []) + list(e.get("triggers") or []))
        if extra:
            desc_text = desc_text + " " + extra
        specs.append({
            "meta": {
                "slug": e["slug"],
                "name": e["name"],
                "description": e["description"],
                "type": e["type"],
                "scope": e.get("scope", "project"),
                "path": str(e["path"]),
                "mtime": e["mtime"],
                "mtime_ns": int(e.get("mtime_ns") or 0),
                "paths": list(e.get("paths") or []),
                "triggers": list(e.get("triggers") or []),
                "failure_recall": bool(e.get("failure_recall", True)),
                "failure_codes": list(e.get("failure_codes") or []),
                "failure_triggers": list(e.get("failure_triggers") or []),
            },
            "fields": {
                "title": _memory_title_text(e),
                "desc": desc_text,
                "body": strip_provenance(e.get("body", "")),
            },
        })
    idx = _build_bm25_index(specs)
    idx["triggers"] = triggers
    return idx


def _build_skills_index(project_root: Path) -> dict:
    specs: list[dict] = []
    for s in list_skills(project_root):
        if s.get("auto_recall") is False:
            continue
        desc_text = strip_provenance(s.get("description", ""))
        extra = " ".join(list(s.get("paths") or []) + list(s.get("triggers") or []))
        if extra:
            desc_text = desc_text + " " + extra
        specs.append({
            "meta": {
                "slug": s["slug"],
                "name": s["name"],
                "description": s["description"],
                "type": "skill",
                "path": str(s.get("path") or ""),
            },
            "fields": {
                "title": f"{s['name']} {s['slug']}",
                "desc": desc_text,
            },
        })
    return _build_bm25_index(specs)


def _read_pickle(path: Path) -> dict | None:
    try:
        if not path.exists():
            return None
        with open(path, "rb") as f:
            data = pickle.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _save_memory_index(memory_dir: Path, state_dir: Path, idx: dict, fp: str) -> None:
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        payload = {"version": RECALL_INDEX_VERSION, "fingerprint": fp, **idx}
        _atomic_write_bytes(state_dir / RECALL_INDEX_MEM_FILENAME, pickle.dumps(payload, protocol=4))
        triggers = {
            "version": 1,
            "fingerprint": fp,
            "items": idx.get("triggers", []),
        }
        _atomic_write_bytes(
            state_dir / RECALL_TRIGGERS_FILENAME,
            json.dumps(triggers, ensure_ascii=False).encode("utf-8"),
        )
    except Exception:
        pass


def _load_memory_index(memory_dir: Path, state_dir: Path | None, cfg: dict) -> dict:
    state_dir = Path(state_dir) if state_dir else _default_state_dir_for_memory(memory_dir)
    fp = _memory_corpus_fingerprint(memory_dir)
    cache_path = state_dir / RECALL_INDEX_MEM_FILENAME
    if cfg.get("recall_index_cache", True):
        cached = _read_pickle(cache_path)
        if cached and cached.get("version") == RECALL_INDEX_VERSION and cached.get("fingerprint") == fp:
            return cached
    idx = _build_memory_index(memory_dir)
    if cfg.get("recall_index_cache", True):
        _save_memory_index(memory_dir, state_dir, idx, fp)
    return idx


def _load_skills_index(project_root: Path, state_dir: Path | None, cfg: dict) -> dict:
    state_dir = Path(state_dir) if state_dir else _default_state_dir_for_project(project_root)
    fp = _skills_corpus_fingerprint(project_root)
    cache_path = state_dir / RECALL_INDEX_SKILLS_FILENAME
    if cfg.get("recall_index_cache", True):
        cached = _read_pickle(cache_path)
        if cached and cached.get("version") == RECALL_INDEX_VERSION and cached.get("fingerprint") == fp:
            return cached
    idx = _build_skills_index(project_root)
    if cfg.get("recall_index_cache", True):
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            payload = {"version": RECALL_INDEX_VERSION, "fingerprint": fp, **idx}
            _atomic_write_bytes(state_dir / RECALL_INDEX_SKILLS_FILENAME, pickle.dumps(payload, protocol=4))
        except Exception:
            pass
    return idx


def _family_for_term(term: str, vocab: list[str], vocab_set: set[str], expand: bool) -> dict[str, float]:
    family: dict[str, float] = {}
    if term in vocab_set:
        family[term] = 1.0
    if not expand or len(term) < 4:
        return family
    if len(term) >= 5:
        lo = bisect.bisect_left(vocab, term)
        for v in vocab[lo:]:
            if not v.startswith(term):
                break
            extra = len(v) - len(term)
            if 0 < extra <= 5:
                family[v] = 0.85
    if len(term) >= 6:
        for k in range(max(5, len(term) - 2), len(term)):
            prefix = term[:k]
            if prefix in vocab_set:
                family.setdefault(prefix, 0.85)
    return family


def _rank_index(index: dict, query: str, cfg: dict, kind: str) -> list[dict]:
    """Score and select entries from a BM25F index; returns entries with score metadata."""
    if not index or not index.get("items"):
        return []
    try:
        terms, identifiers = tokenize_query(query)
    except Exception:
        return []
    if not terms and not identifiers:
        return []
    vocab = index.get("vocab") or []
    vocab_set = set(vocab)
    df_map = index.get("df") or {}
    postings = index.get("postings") or {}
    n_docs = int(index.get("N") or 0)
    avg = index.get("avg") or {}
    if not n_docs:
        return []

    id_keys_flat = {k for grp in identifiers for k in grp}
    prepared = []
    for term, weight in terms:
        expand = term not in id_keys_flat
        family = _family_for_term(term, vocab, vocab_set, expand)
        if not family:
            continue
        docs_union: set[int] = set()
        for v in family:
            docs_union.update(postings.get(v) or [])
        if not docs_union:
            continue
        df_f = len(docs_union)
        idf = math.log(1.0 + (n_docs - df_f + 0.5) / (df_f + 0.5))
        prepared.append({
            "term": term,
            "weight": float(weight),
            "family": family,
            "idf": idf,
            "docs": docs_union,
        })
    max_terms = int(cfg.get("recall_max_query_terms", 16))
    prepared.sort(key=lambda x: x["idf"], reverse=True)
    prepared = prepared[:max(1, max_terms)]
    if not prepared:
        return []

    id_groups = []
    for keys in identifiers:
        group = []
        for pos, key in enumerate(keys):
            k2 = recall_normalize(key)
            if k2 in df_map:
                dfi = int(df_map[k2])
                idf_id = min(
                    math.log(1.0 + (n_docs - dfi + 0.5) / (dfi + 0.5)),
                    6.0,
                )
                # Only exact/strong identifiers satisfy the gate: a dotted
                # expression such as "x.Level" must not pass on "level".
                strong_key = (
                    (pos == 0 and (len(k2) >= 3 or bool(re.search("[а-яё]", k2))))
                    or len(k2) >= 8
                    or any(ch.isdigit() for ch in k2)
                    or "_" in k2
                    or "/" in k2
                    or "\\" in k2
                )
                group.append((k2, idf_id, strong_key))
        if group:
            id_groups.append(group)

    is_skill = kind == "skill"
    floor = float(cfg.get(
        "recall_skill_min_score" if is_skill else "recall_min_score",
        9.0 if is_skill else 10.0,
    ))
    keep_ratio = float(cfg.get(
        "recall_skill_keep_ratio" if is_skill else "recall_keep_ratio",
        0.6 if is_skill else 0.6,
    ))
    head_idf_min = float(cfg.get("recall_head_idf_min", 4.0))
    head_frac_min = float(cfg.get("recall_head_frac_min", 0.30))
    skill_head_idf_min = float(cfg.get("recall_skill_head_idf_min", 2.4))
    skill_head_frac_min = float(cfg.get("recall_skill_head_frac_min", 0.45))
    body_rare_idf_min = float(cfg.get("recall_body_rare_idf_min", 3.7))
    ref_prior = float(cfg.get("recall_ref_prior", 1.10))
    if cfg.get("recall_threshold_scale", True):
        # IDF and score thresholds are absolute numbers, but IDF grows with the
        # corpus size (N): at small N nothing can reach a threshold calibrated on
        # a larger corpus, and at large N the same threshold admits noise.
        # Scale them by idf_max(N) relative to the size the defaults were
        # calibrated at (memory: ~81 notes, idf_max 4.0; skills: ~16, 2.4).
        idf_max = math.log(1.0 + (n_docs - 0.5) / 1.5) if n_docs > 1 else 0.0
        ref_idf = skill_head_idf_min if is_skill else 4.0
        if ref_idf > 0:
            scale = max(idf_max, 0.25) / ref_idf
            floor *= scale
            head_idf_min *= scale
            skill_head_idf_min *= scale
            body_rare_idf_min *= scale
    total_q_idf = sum(pt["idf"] for pt in prepared) or 1.0

    candidates: list[dict] = []
    for idx, item in enumerate(index["items"]):
        fields = item.get("fields") or {}
        lens = item.get("lens") or {}
        score = 0.0
        matched = 0
        head_rare = 0
        body_rare = 0
        head_matched = 0
        head_idf_sum = 0.0
        max_head_idf = 0.0
        for pt in prepared:
            pseudo = 0.0
            head_hit = False
            for v, qual in pt["family"].items():
                for fname, w_f in BM25_FIELD_W.items():
                    counts = fields.get(fname)
                    if not counts:
                        continue
                    tf = counts.get(v, 0)
                    if not tf:
                        continue
                    len_f = lens.get(fname, 0) or 1
                    avg_f = avg.get(fname, 1.0) or 1.0
                    b_f = BM25_FIELD_B[fname]
                    norm = 1.0 - b_f + b_f * (len_f / avg_f)
                    pseudo += w_f * qual * (tf / norm)
                    if fname in ("title", "desc"):
                        head_hit = True
            if pseudo > 0:
                sat = (BM25_K1 + 1.0) * pseudo / (BM25_K1 + pseudo)
                score += pt["weight"] * pt["idf"] * sat
                matched += 1
                if head_hit:
                    head_matched += 1
                    head_idf_sum += pt["idf"]
                    if pt["idf"] >= head_idf_min:
                        head_rare += 1
                    if pt["idf"] > max_head_idf:
                        max_head_idf = pt["idf"]
                elif pt["idf"] >= body_rare_idf_min:
                    body_rare += 1
        id_matched = False
        for group in id_groups:
            best = 0.0
            for key, idf_id, strong_key in group:
                in_head = False
                in_body = False
                for fname in ("title", "desc"):
                    counts = fields.get(fname) or {}
                    if counts.get(key, 0):
                        in_head = True
                        break
                if not in_head:
                    counts = fields.get("body") or {}
                    if counts.get(key, 0):
                        in_body = True
                if in_head:
                    best = max(best, 2.0 * idf_id)
                    if strong_key:
                        id_matched = True
                elif in_body:
                    best = max(best, 1.2 * idf_id)
                    if strong_key:
                        id_matched = True
            score += best
        if score <= 0:
            continue
        if kind == "memory" and str(item.get("slug") or "").startswith("ref-"):
            score *= ref_prior
        head_frac = head_idf_sum / total_q_idf if total_q_idf > 0 else 0.0
        if is_skill:
            gate = (
                id_matched
                or (
                    head_matched >= 2
                    and head_frac >= skill_head_frac_min
                    and max_head_idf >= skill_head_idf_min
                )
                # Multi-term head match is valid even when no single term is
                # rare enough (e.g. "build lint" query with only common terms).
                or (
                    head_matched >= 3
                    and head_frac >= skill_head_frac_min
                )
            )
        else:
            gate = (
                id_matched
                or head_rare >= 1
                or (head_matched >= 2 and head_frac >= head_frac_min)
                or (matched >= 3 and body_rare >= 2 and score >= 2.0 * floor)
            )
        if not gate or score < floor:
            continue
        candidates.append({
            "item": item,
            "score": score,
            "matched": matched,
            "head_matched": head_matched,
            "max_head_idf": max_head_idf,
            "id_matched": id_matched,
        })

    if not candidates:
        return []
    candidates.sort(key=lambda c: (c["score"], c["item"].get("mtime") or 0), reverse=True)
    top_score = candidates[0]["score"]
    cutoff = max(floor, keep_ratio * top_score)
    selected = [c for c in candidates if c["score"] >= cutoff]
    return selected


def _materialize_entry(c: dict, kind: str) -> dict:
    item = c["item"]
    entry = {
        "slug": item.get("slug", ""),
        "name": item.get("name", item.get("slug", "")),
        "description": item.get("description", ""),
        "type": item.get("type", "skill" if kind == "skill" else "project"),
        "scope": item.get("scope", "project"),
        "path": Path(item["path"]) if item.get("path") else None,
        "mtime": item.get("mtime", 0),
        "mtime_ns": item.get("mtime_ns", 0),
        "paths": list(item.get("paths") or []),
        "triggers": list(item.get("triggers") or []),
        "failure_recall": bool(item.get("failure_recall", True)),
        "failure_codes": list(item.get("failure_codes") or []),
        "failure_triggers": list(item.get("failure_triggers") or []),
        "_score": round(float(c["score"]), 4),
        "_matched": c["matched"],
        "_head_matched": c["head_matched"],
        "_identifiers": bool(c["id_matched"]),
        "body": "",
        "related": [],
    }
    if entry["path"]:
        try:
            text = entry["path"].read_text(encoding="utf-8", errors="replace")
            _fm, body = parse_frontmatter(text)
            entry["body"] = body.strip()
            entry["related"] = extract_links(body)
        except Exception:
            pass
    return entry


def rank_memory_entries(query: str, memory_dir: Path, cfg: dict | None = None,
                        limit: int = 4, min_score: float | None = None,
                        keep_ratio: float | None = None,
                        state_dir: Path | None = None) -> list[dict]:
    cfg = dict(cfg or load_config())
    if min_score is not None:
        cfg["recall_min_score"] = min_score
    if keep_ratio is not None:
        cfg["recall_keep_ratio"] = keep_ratio
    try:
        idx = _load_memory_index(memory_dir, state_dir, cfg)
        selected = _rank_index(idx, query, cfg, "memory")
        return [_materialize_entry(c, "memory") for c in selected[:max(0, int(limit))]]
    except Exception:
        return []


def search_memory(query: str, memory_dir: Path, limit: int = 4,
                  cfg: dict | None = None, state_dir: Path | None = None) -> list[dict]:
    return rank_memory_entries(query, memory_dir, cfg=cfg, limit=limit, state_dir=state_dir)


def list_skills(project_root: Path) -> list[dict]:
    out = []
    for slug, sk in _skill_files(project_root):
        try:
            fm, body = parse_frontmatter(sk.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        paths = fm.get("paths") or []
        triggers = fm.get("triggers") or []
        if isinstance(paths, str):
            paths = [paths]
        if isinstance(triggers, str):
            triggers = [triggers]
        auto_recall = fm.get("auto_recall", True)
        if isinstance(auto_recall, str):
            auto_recall = auto_recall.strip().lower() not in ("false", "no", "0", "off")
        out.append({
            "slug": slug,
            "name": str(fm.get("name") or slug),
            "description": str(fm.get("description") or ""),
            "body": body,
            "path": sk,
            "paths": [str(x) for x in paths if str(x).strip()],
            "triggers": [str(x) for x in triggers if str(x).strip()],
            "auto_recall": bool(auto_recall),
        })
    return out


def rank_skill_entries(query: str, project_root: Path, cfg: dict | None = None,
                       limit: int = 2, min_score: float | None = None,
                       keep_ratio: float | None = None,
                       state_dir: Path | None = None) -> list[dict]:
    cfg = dict(cfg or load_config())
    if min_score is not None:
        cfg["recall_skill_min_score"] = min_score
    if keep_ratio is not None:
        cfg["recall_skill_keep_ratio"] = keep_ratio
    try:
        idx = _load_skills_index(project_root, state_dir, cfg)
        selected = _rank_index(idx, query, cfg, "skill")
        return [_materialize_entry(c, "skill") for c in selected[:max(0, int(limit))]]
    except Exception:
        return []


def search_skills(query: str, project_root: Path, limit: int = 2,
                  cfg: dict | None = None, state_dir: Path | None = None) -> list[dict]:
    return rank_skill_entries(query, project_root, cfg=cfg, limit=limit, state_dir=state_dir)


def clip(text: str, limit: int) -> str:
    text = text.strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[:limit - 1].rstrip() + "…"


def query_excerpt(body: str, query: str, limit: int = 650) -> str:
    """Pick the densest body window around query terms/identifiers (fallback: head)."""
    body = strip_provenance(body or "").strip()
    if not body:
        return ""
    if len(body) <= limit or not str(query).strip():
        return clip(body, limit)
    try:
        terms, identifiers = tokenize_query(query)
    except Exception:
        return clip(body, limit)
    keys: list[str] = []
    for term, _w in terms:
        if len(term) >= 3 and term not in keys:
            keys.append(term)
    for grp in identifiers:
        for key in grp:
            if len(key) >= 3 and key not in keys:
                keys.append(key)
    if not keys:
        return clip(body, limit)
    low = body.lower()
    occurrences: list[int] = []
    for key in keys:
        start = 0
        while len(occurrences) < 200:
            pos = low.find(key, start)
            if pos == -1:
                break
            occurrences.append(pos)
            start = pos + max(1, len(key))
    if not occurrences:
        return clip(body, limit)
    occurrences.sort()
    best_start = 0
    best_rank = (-1, -1)
    for pos in occurrences[:80]:
        start = max(0, pos - limit // 3)
        if start > 0:
            sp = body.find(" ", start, start + 80)
            if sp != -1:
                start = sp + 1
        end = min(len(body), start + limit)
        window = low[start:end]
        distinct = 0
        hits = 0
        for key in keys:
            c = window.count(key)
            if c:
                distinct += 1
                hits += min(c, 3)
        rank = (distinct, hits)
        if rank > best_rank:
            best_rank = rank
            best_start = start
    start = best_start
    end = min(len(body), start + limit)
    if end < len(body):
        sp = body.rfind(" ", start, end)
        if sp > start + int(limit * 0.6):
            end = sp
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(body) else ""
    return prefix + body[start:end].strip() + suffix


def format_recall(memories: list[dict], skills: list[dict], max_chars: int = 2400,
                  query: str = "", included: list[tuple[str, dict]] | None = None,
                  excerpt_chars: int = 650, header: str | None = None,
                  include_paths: bool = False, skills_header: str | None = None) -> str:
    """Format selected memories/skills under a strict character budget.

    Legacy defaults (excerpt 650, prompt marker) stay compatible with the eval
    and the SessionEnd transcript parser; hooks pass smaller excerpt chars.
    """
    if not memories and not skills:
        return ""
    header = header or (
        "Relevant project memory recalled for this prompt "
        "(use if useful, do not mention unless relevant):"
    )
    mem_parts: list[str] = []
    used = len(header)
    for m in memories:
        budget = max_chars - used - (1 if mem_parts else 0)
        if budget <= 20:
            break
        label = f"{m['type']}·global" if m.get("scope") == "global" else m["type"]
        prefix = f"- [{label}] {m['name']}: {m['description']}"
        path_line = ""
        if include_paths and m.get("path"):
            path_line = f"Full note: {m['path']}"
        related_slugs = [str(s) for s in (m.get("related") or []) if s and str(s) != str(m.get("slug") or "")]
        related_line = ""
        if related_slugs:
            related_line = "Related notes: " + ", ".join(f"[[{s}]]" for s in related_slugs[:6])
        excerpt = query_excerpt(m.get("body", ""), query, excerpt_chars)
        extra_lines = [ln for ln in (path_line, related_line) if ln]
        if excerpt:
            full = prefix + f"\n  {excerpt}" + "".join(f"\n  {ln}" for ln in extra_lines)
        elif extra_lines:
            full = prefix + "".join(f"\n  {ln}" for ln in extra_lines)
        else:
            full = prefix
        if len(full) <= budget:
            block = full
        else:
            # Fit into the budget: keep description (possibly clipped), trim excerpt, then
            # optional lines (related is droppable, path is kept whenever possible).
            def _cost(line: str) -> int:
                return (1 + len(line)) if line else 0
            if related_line and budget - _cost(related_line) < min(140, len(prefix)):
                related_line = ""
            path_cost = _cost(path_line) + _cost(related_line)
            if path_cost and budget - path_cost < min(140, len(prefix)):
                related_line = ""
                path_line = ""
                path_cost = 0
            prefix_budget = budget - path_cost
            if prefix_budget < 80:
                # Very tight budget: clip the whole prefix rather than dropping all context.
                block = clip(prefix, max(40, budget))
            else:
                if len(prefix) > prefix_budget - 40:
                    prefix = clip(prefix, max(40, prefix_budget - 40))
                excerpt_budget = prefix_budget - len(prefix) - 2
                block = prefix
                if excerpt_budget >= 40 and excerpt:
                    block += f"\n  {clip(excerpt, excerpt_budget)}"
                for ln in (path_line, related_line):
                    if ln and len(block) + 1 + len(ln) <= budget:
                        block += f"\n  {ln}"
        if len(block) > budget:
            block = clip(block, budget)
        mem_parts.append(block)
        used += len(block) + (1 if len(mem_parts) > 1 else 0)
        # Recompute used precisely from joined length to avoid drift.
        used = len(header) + sum(len(x) + 1 for x in mem_parts) - 1
        if included is not None:
            included.append(("memory", m))

    parts = ([header] + mem_parts) if mem_parts else []
    if not parts:
        used = 0

    if skills:
        skill_header = skills_header or "Related project skills (available via the Skill tool):"
        skill_lines: list[str] = []
        skill_used = len(skill_header)
        for s in skills:
            line = f"- {s['name']}: {clip(s.get('description', ''), 300)}"
            extra_line = len(line) + 1
            extra_block = 1 + skill_used + extra_line  # newline before skills header
            if used + extra_block > max_chars:
                break
            skill_lines.append(line)
            skill_used += extra_line
            if included is not None:
                included.append(("skill", s))
        if skill_lines:
            parts.append(skill_header + "\n" + "\n".join(skill_lines))
    return "\n".join(parts)


def format_recall_notice(included: list[tuple[str, dict]], *, prefix: str = "") -> str:
    """Compact user-visible debug line for hook systemMessage: kind: slug (score)."""
    parts: list[str] = []
    for kind, entry in included:
        label = "skill" if kind == "skill" else "memory"
        try:
            score = float(entry.get("_score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        slug = entry.get("slug", "")
        if score <= 0 and entry.get("trigger_pattern"):
            parts.append(f"{label}: {slug} [path]")
        else:
            parts.append(f"{label}: {slug} ({score:.1f})")
    if not parts:
        return ""
    return prefix + "; ".join(parts)


# --------------------------------------------------------------------------
# recall feedback (hit log + usefulness judgements)

def recall_feedback_path(ctx: "Ctx") -> Path:
    return ctx.state_dir / RECALL_FEEDBACK_FILENAME


def append_recall_feedback(ctx: "Ctx", record: dict) -> None:
    ctx.state_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "session": ctx.session_id,
    }
    rec.update(record)
    with open(recall_feedback_path(ctx), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def log_recall_event(ctx: "Ctx", prompt: str, included: list[tuple[str, dict]],
                     *, source: str = "prompt", trigger: str | None = None,
                     tool: str | None = None, action_query: str | None = None,
                     elapsed_ms: float | None = None, shadow: bool = False) -> None:
    """Log which memories/skills were actually injected (empty hits included)."""
    hits = []
    for rank, (kind, entry) in enumerate(included, start=1):
        if not isinstance(entry, dict):
            continue
        slug = entry.get("slug") or entry.get("name") or ""
        name = entry.get("name") or slug
        try:
            score_val = round(float(entry.get("_score") or 0), 3)
        except Exception:
            score_val = 0.0
        hits.append({
            "kind": kind,
            "slug": str(slug),
            "name": str(name),
            "type": str(entry.get("type") or ("skill" if kind == "skill" else "")),
            "scope": str(entry.get("scope") or "project"),
            "score": score_val,
            "rank": rank,
            "matched": int(entry.get("_matched") or 0),
        })
    rec = {
        "event": "recall",
        "source": source,
        "trigger": trigger or source,
        "query": clip(prompt, 600),
        "hits": hits,
        "top_score": hits[0]["score"] if hits else 0.0,
    }
    if tool:
        rec["tool"] = str(tool)[:80]
    if action_query:
        rec["action_query"] = sanitize_context_text(action_query, 300)
    if elapsed_ms is not None:
        rec["elapsed_ms"] = round(float(elapsed_ms), 1)
    if shadow:
        rec["shadow"] = True
    append_recall_feedback(ctx, rec)


PROJECT_FEEDBACK_HEADER = (
    "Standing user feedback/preferences saved in memory "
    "(follow them unless the user's current instruction conflicts):"
)
GLOBAL_FEEDBACK_HEADER = (
    "Standing GLOBAL user feedback/preferences (apply in every project; "
    "project-specific notes below may refine them):"
)


def _feedback_entries(memory_dir: Path, global_dir: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Return (global_feedback, project_feedback) entries, project slugs shadow global ones."""
    project = [e for e in read_memory_entries(memory_dir) if e["type"] == "feedback"]
    seen = {e["slug"] for e in project}
    gdir = Path(global_dir) if global_dir is not None else global_memory_dir()
    glob: list[dict] = []
    try:
        if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
            glob = [e for e in read_memory_entries(gdir) if e["type"] == "feedback" and e["slug"] not in seen]
    except Exception:
        glob = []
    glob.sort(key=lambda e: e["mtime"])
    project.sort(key=lambda e: e["mtime"])
    return glob, project


def _feedback_desc_block(e: dict, excerpt_chars: int) -> dict:
    desc = " ".join(str(e.get("description") or "").split())
    if not desc:
        desc = e["slug"]
    desc_line = f"- {desc}"
    body = strip_provenance(e.get("body") or "")
    if desc and body.lower().startswith(desc.lower()):
        body = body[len(desc):].strip()
    extra = clip(" ".join(body.split()), max(0, int(excerpt_chars)))
    if extra and extra.lower() in desc_line.lower():
        extra = ""
    return {"desc": desc_line, "extra": ("  " + extra) if extra else ""}


def feedback_block(memory_dir: Path, max_chars: int = 8000, excerpt_chars: int = 400,
                   global_dir: Path | None = None) -> str:
    """Compact standing-feedback block: global rules first, then project ones.

    Descriptions come first and bodies are added only if the budget allows.
    """
    glob, project = _feedback_entries(memory_dir, global_dir)
    if not glob and not project:
        return ""
    sections: list[tuple[str, list[dict]]] = []
    if glob:
        sections.append((GLOBAL_FEEDBACK_HEADER, [_feedback_desc_block(e, excerpt_chars) for e in glob]))
    if project:
        sections.append((PROJECT_FEEDBACK_HEADER, [_feedback_desc_block(e, excerpt_chars) for e in project]))

    # Descriptions-only fallback when even the headers + descriptions overflow the budget.
    desc_cost = sum(len(h) + 1 + sum(1 + len(b["desc"]) for b in blocks) for h, blocks in sections)
    if desc_cost > max_chars:
        lines: list[str] = []
        used = 0
        for header, blocks in sections:
            if lines:
                lines.append("")
                used += 1
            lines.append(header)
            used += len(header)
            for b in blocks:
                add = 1 + len(b["desc"])
                if used + add > max_chars:
                    break
                lines.append(b["desc"])
                used += add
        return "\n".join(lines).rstrip()

    full_cost = sum(len(h) + 1 + sum(1 + len(b["desc"]) + (1 + len(b["extra"]) if b["extra"] else 0) for b in blocks)
                    for h, blocks in sections)
    if full_cost <= max_chars:
        lines = []
        for header, blocks in sections:
            if lines:
                lines.append("")
            lines.append(header)
            for b in blocks:
                lines.append(b["desc"])
                if b["extra"]:
                    lines.append(b["extra"])
        return "\n".join(lines)

    # Partial: descriptions plus as many body excerpts as the remaining budget allows.
    budget_extra = max_chars - desc_cost
    lines = []
    for header, blocks in sections:
        if lines:
            lines.append("")
        lines.append(header)
        for b in blocks:
            lines.append(b["desc"])
            if b["extra"]:
                add = 1 + len(b["extra"])
                if add <= budget_extra:
                    lines.append(b["extra"])
                    budget_extra -= add
    return "\n".join(lines)


# --------------------------------------------------------------------------
# per-session recall state (dedup, compaction reset, action caps)

def _safe_session_id(session_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(session_id or "default"))
    return safe[:120] or "default"


def recall_state_path(ctx: "Ctx") -> Path:
    return ctx.state_dir / f"{RECALL_STATE_PREFIX}{_safe_session_id(ctx.session_id)}.json"


def load_recall_state(ctx: "Ctx") -> dict:
    p = recall_state_path(ctx)
    try:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_recall_state(ctx: "Ctx", state: dict) -> None:
    try:
        ctx.state_dir.mkdir(parents=True, exist_ok=True)
        p = recall_state_path(ctx)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        os.replace(tmp, p)
    except Exception:
        pass


def reset_recall_state(ctx: "Ctx", source: str) -> None:
    """SessionStart(source=...) lifecycle: reset on startup/clear/compact, preserve on resume/fork."""
    if source not in ("startup", "clear", "compact"):
        return
    p = recall_state_path(ctx)
    if not p.exists() and source != "compact":
        return
    state = load_recall_state(ctx)
    state["seen"] = {}
    state["seen_skills"] = {}
    state["action"] = {}
    state["action_sigs"] = {}
    if source == "compact":
        state["turn"] = int(state.get("turn", 0))
        state["generation"] = int(state.get("generation", 0)) + 1
    save_recall_state(ctx, state)


def recall_state_enabled(ctx: "Ctx") -> bool:
    # Hooks always receive a transcript path; eval/tooling invocations may not.
    return bool(ctx.transcript_path)


def recall_seen_recent(state: dict | None, kind: str, slug: str, mtime_ns: int,
                       cfg: dict, *, action: bool = False) -> bool:
    if not isinstance(state, dict):
        return False
    bucket = state.get("seen" if kind == "memory" else "seen_skills") or {}
    rec = bucket.get(str(slug or "").lower())
    if not isinstance(rec, dict):
        return False
    # A changed memory file may be recalled once more.
    if kind == "memory" and mtime_ns and int(rec.get("mtime_ns") or 0) and mtime_ns > int(rec.get("mtime_ns") or 0):
        return False
    if action:
        return True
    now_turn = int(state.get("turn", 0))
    seen_turn = int(rec.get("turn", -999))
    return (now_turn - seen_turn) < int(cfg.get("recall_dedup_turns", 20))


def recall_mark_seen(state: dict, kind: str, entry: dict, source: str) -> None:
    if not isinstance(state, dict):
        return
    bucket_key = "seen" if kind == "memory" else "seen_skills"
    bucket = state.setdefault(bucket_key, {})
    slug = str(entry.get("slug") or entry.get("name") or "").lower()
    if not slug:
        return
    bucket[slug] = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "turn": int(state.get("turn", 0)),
        "source": source,
        "mtime_ns": int(entry.get("mtime_ns") or 0),
    }
    if len(bucket) > 200:
        # bound state size, drop oldest insertion entries
        for k in list(bucket.keys())[:-200]:
            bucket.pop(k, None)


# --------------------------------------------------------------------------
# transcript analysis

def analyze_transcript(path: Path | None) -> tuple[dict, str]:
    stats = {
        "assistant_turns": 0,
        "tool_uses": 0,
        "user_prompts": 0,
        "memory_writes": 0,
        "skill_writes": 0,
    }
    segments: list[tuple[str, str]] = []
    if not path or not Path(path).exists():
        return stats, ""
    try:
        f = open(path, "r", encoding="utf-8", errors="replace")
    except Exception:
        return stats, ""
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict) or obj.get("isSidechain"):
                continue
            typ = obj.get("type")
            msg = obj.get("message") or {}
            content = msg.get("content") if isinstance(msg, dict) else None

            if typ == "user":
                if obj.get("isMeta"):
                    continue
                texts = []
                if isinstance(content, str):
                    texts = [content]
                elif isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "text":
                            texts.append(str(b.get("text") or ""))
                text = "\n".join(texts).strip()
                if not text:
                    continue
                if text.startswith(("<local-command", "<command-name>", "<system-reminder>", "<ide_opened_file>")):
                    continue
                stats["user_prompts"] += 1
                segments.append(("User", clip(text, 3000)))

            elif typ == "assistant":
                blocks = []
                if isinstance(content, str):
                    blocks = [{"type": "text", "text": content}]
                elif isinstance(content, list):
                    blocks = content
                texts, tools = [], []
                for b in blocks:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "text":
                        texts.append(str(b.get("text") or ""))
                    elif b.get("type") == "tool_use":
                        stats["tool_uses"] += 1
                        name = str(b.get("name") or "")
                        inp = b.get("input") or {}
                        if not isinstance(inp, dict):
                            inp = {}
                        fp = str(inp.get("file_path") or inp.get("path") or "")
                        cmd = str(inp.get("command") or "").replace("\n", " ")[:160]
                        if name in ("Write", "Edit", "MultiEdit", "NotebookEdit") and fp:
                            p = fp.replace("\\", "/").lower()
                            if "/memory/" in p:
                                stats["memory_writes"] += 1
                            if "/skills/" in p:
                                stats["skill_writes"] += 1
                        brief = f"{name}({fp or cmd})" if (fp or cmd) else name
                        tools.append(clip(brief, 200))
                atext = "\n".join(t for t in texts if t.strip()).strip()
                if atext or tools:
                    stats["assistant_turns"] += 1
                if atext:
                    segments.append(("Assistant", clip(atext, 2500)))
                if tools:
                    segments.append(("Tools used", clip(", ".join(tools[:30]), 1500)))

    cap = 60000
    parts = [f"### {kind}\n{text}\n" for kind, text in segments]
    digest = "\n".join(parts)
    if len(digest) > cap:
        first = parts[0] if parts else ""
        tail: list[str] = []
        size = len(first)
        for p in reversed(parts[1:]):
            if size + len(p) > cap:
                break
            tail.append(p)
            size += len(p)
        digest = first + "\n...[earlier conversation truncated]...\n" + "".join(reversed(tail))
    return stats, digest


# --------------------------------------------------------------------------
# recall events from transcript (for usefulness assessment)

def _user_prompt_text(obj: dict) -> str:
    msg = obj.get("message") or {}
    content = msg.get("content") if isinstance(msg, dict) else None
    texts = []
    if isinstance(content, str):
        texts = [content]
    elif isinstance(content, list):
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                texts.append(str(b.get("text") or ""))
    text = "\n".join(texts).strip()
    if not text or text.startswith(("<local-command", "<command-name>", "<system-reminder>", "<ide_opened_file>")):
        return ""
    return text


def parse_recall_context(text: str) -> list[dict]:
    """Parse entries out of a prompt/action recall attachment text."""
    entries: list[dict] = []
    section: str | None = None
    cur: dict | None = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if RECALL_MARKER in line or ACTION_RECALL_MARKER in line:
            section = "memory"
            cur = None
            continue
        if line.startswith("Related project skills"):
            section = "skill"
            cur = None
            continue
        if section == "memory":
            if line.strip().startswith("Full note:"):
                continue
            m = re.match(r"^- \[([^\]]+)\] (.+?): (.*)$", line)
            label = m.group(1).strip() if m else ""
            mtype, _, mscope = label.partition("·")
            if m and mtype in MEMORY_TYPES:
                cur = {
                    "kind": "memory",
                    "type": mtype,
                    "scope": mscope.strip() or "project",
                    "ref": m.group(2).strip(),
                    "description": m.group(3).strip(),
                    "excerpt": "",
                }
                entries.append(cur)
                continue
            if cur is not None and line.strip():
                cur["excerpt"] = (cur["excerpt"] + " " + line.strip()).strip()
            continue
        if section == "skill":
            m = re.match(r"^- (.+?): (.*)$", line)
            if m:
                cur = {
                    "kind": "skill",
                    "type": "skill",
                    "ref": m.group(1).strip(),
                    "description": m.group(2).strip(),
                    "excerpt": "",
                }
                entries.append(cur)
    for e in entries:
        e["description"] = clip(e["description"], 350)
        e["excerpt"] = clip(e["excerpt"], 350)
    return entries


def extract_recall_events(path: Path | None, max_events: int | None = None) -> list[dict]:
    """Collect automatic recall injections from a transcript with the assistant's follow-up actions."""
    events: list[dict] = []
    if not path or not Path(path).exists():
        return events
    current_prompt = ""
    active: dict | None = None
    followup_parts: list[str] = []
    try:
        f = open(path, "r", encoding="utf-8", errors="replace")
    except Exception:
        return events
    with f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict) or obj.get("isSidechain"):
                continue
            typ = obj.get("type")
            if typ == "user":
                if obj.get("isMeta"):
                    continue
                text = _user_prompt_text(obj)
                if not text:
                    continue
                current_prompt = clip(text, 600)
                active = None
                followup_parts = []
                continue
            if typ == "attachment":
                att = obj.get("attachment") or {}
                if not isinstance(att, dict) or att.get("type") != "hook_additional_context":
                    continue
                content = att.get("content")
                pieces = content if isinstance(content, list) else [content]
                for piece in pieces:
                    s = str(piece or "")
                    is_action = ACTION_RECALL_MARKER in s and RECALL_MARKER not in s
                    if RECALL_MARKER not in s and not is_action:
                        continue
                    recalled = parse_recall_context(s)
                    if not recalled:
                        continue
                    trigger = ""
                    if is_action:
                        tm = re.search(r"trigger:\s*([^;)\n]+)", s)
                        if tm:
                            trigger = clip(tm.group(1), 160)
                    ev = {
                        "query": current_prompt,
                        "source": "action" if is_action else "prompt",
                        "trigger": trigger,
                        "recalled": recalled,
                        "followup": "",
                    }
                    events.append(ev)
                    active = ev
                    followup_parts = []
                continue
            if typ == "assistant":
                msg = obj.get("message") or {}
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, str):
                    blocks = [{"type": "text", "text": content}]
                elif isinstance(content, list):
                    blocks = content
                else:
                    blocks = []
                collected = []
                for b in blocks:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "thinking":
                        t = str(b.get("thinking") or "").strip()
                        if t:
                            collected.append("Thinking: " + clip(t, 700))
                    elif b.get("type") == "text":
                        t = str(b.get("text") or "").strip()
                        if t:
                            collected.append("Assistant: " + clip(t, 800))
                    elif b.get("type") == "tool_use":
                        name = str(b.get("name") or "")
                        inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                        detail = str(
                            inp.get("file_path") or inp.get("path") or inp.get("command") or ""
                        ).replace("\n", " ")
                        collected.append(f"Tool: {name}({clip(detail, 160)})")
                if collected and active is not None:
                    followup_parts.extend(collected)
                    active["followup"] = clip(" | ".join(followup_parts), 1500)
    if max_events and len(events) > max_events:
        events = events[-max_events:]
    return events


def format_recall_events(events: list[dict]) -> str:
    out = []
    for i, ev in enumerate(events, start=1):
        recalled = []
        for r in ev.get("recalled") or []:
            if not isinstance(r, dict):
                continue
            recalled.append({
                "kind": r.get("kind", "memory"),
                "ref": r.get("ref", ""),
                "type": r.get("type", ""),
                "description": clip(str(r.get("description") or ""), 300),
                "excerpt": clip(str(r.get("excerpt") or ""), 300),
            })
        out.append({
            "event": i,
            "source": ev.get("source") or "prompt",
            "trigger": ev.get("trigger") or "",
            "query": clip(str(ev.get("query") or ""), 600),
            "recalled": recalled,
            "assistant_followup": clip(str(ev.get("followup") or ""), 1200),
        })
    return json.dumps(out, ensure_ascii=False, indent=2)


def apply_recall_feedback(ctx: "Ctx", data: dict, events: list[dict], dry_run: bool = False) -> dict:
    result = {"logged": 0, "rejected": 0}
    items = data.get("recall_feedback") if isinstance(data.get("recall_feedback"), list) else []
    if not events or not items:
        return result
    index: dict[int, tuple[dict, set[tuple[str, str]]]] = {}
    existing: set[tuple] = set()
    try:
        fp = recall_feedback_path(ctx)
        if fp.exists():
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    old = json.loads(line)
                except Exception:
                    continue
                if isinstance(old, dict) and old.get("event") == "judgement" and old.get("session") == ctx.session_id:
                    existing.add((
                        str(old.get("source") or "prompt"), str(old.get("query") or ""),
                        str(old.get("kind") or "").lower(), str(old.get("slug") or "").lower(),
                        str(old.get("outcome") or "").lower(),
                    ))
    except Exception:
        existing = set()
    for i, ev in enumerate(events, start=1):
        refs = set()
        for r in ev.get("recalled") or []:
            if isinstance(r, dict):
                refs.add((str(r.get("kind") or "").lower(), str(r.get("ref") or "").strip().lower()))
        index[i] = (ev, refs)
    for item in items[:100]:
        if not isinstance(item, dict):
            result["rejected"] += 1
            continue
        try:
            ev_idx = int(item.get("event"))
        except Exception:
            result["rejected"] += 1
            continue
        if ev_idx not in index:
            result["rejected"] += 1
            continue
        ev, refs = index[ev_idx]
        kind = str(item.get("kind") or "memory").strip().lower()
        if kind not in ("memory", "skill"):
            result["rejected"] += 1
            continue
        ref = str(item.get("ref") or "").strip()
        if (kind, ref.lower()) not in refs:
            result["rejected"] += 1
            continue
        ref_norm = ref
        for r in ev.get("recalled") or []:
            if isinstance(r, dict) and str(r.get("kind") or "").lower() == kind and str(r.get("ref") or "").strip().lower() == ref.lower():
                ref_norm = str(r.get("ref") or ref)
                break
        outcome = str(item.get("outcome") or "").strip().lower()
        if outcome not in RECALL_OUTCOMES:
            result["rejected"] += 1
            continue
        rec = {
            "event": "judgement",
            "source": ev.get("source") or "prompt",
            "trigger": ev.get("trigger") or "",
            "query": clip(str(ev.get("query") or ""), 600),
            "kind": kind,
            "slug": ref_norm,
            "outcome": outcome,
            "evidence": clip(str(item.get("evidence") or ""), 400),
            "suggestion": clip(str(item.get("suggestion") or ""), 300),
        }
        key = (rec["source"], rec["query"], kind, ref_norm.lower(), outcome)
        if key in existing:
            result["duplicate"] = int(result.get("duplicate", 0)) + 1
            continue
        if dry_run:
            existing.add(key)
            result["logged"] += 1
            continue
        try:
            append_recall_feedback(ctx, rec)
            existing.add(key)
            result["logged"] += 1
        except Exception:
            result["rejected"] += 1
    return result


def ledger_file(ctx: Ctx) -> Path:
    return ctx.state_dir / "reflected_sessions.json"


def load_session_ledger(ctx: Ctx) -> dict:
    p = ledger_file(ctx)
    try:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def save_session_ledger(ctx: Ctx, data: dict) -> None:
    try:
        ctx.state_dir.mkdir(parents=True, exist_ok=True)
        p = ledger_file(ctx)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        os.replace(tmp, p)
    except Exception:
        pass


def mark_session_processed(ctx: Ctx, status: str, summary: str = "") -> None:
    """Record that this transcript was processed (ok) or deliberately skipped as too small."""
    if not ctx.transcript_path or not Path(ctx.transcript_path).exists():
        return
    try:
        st = Path(ctx.transcript_path).stat()
    except Exception:
        return
    data = load_session_ledger(ctx)
    data[str(Path(ctx.transcript_path).resolve())] = {
        "processed_at": datetime.now().isoformat(timespec="seconds"),
        "size": st.st_size,
        "mtime": st.st_mtime,
        "status": status,
        "summary": summary[:500],
    }
    save_session_ledger(ctx, data)


def is_session_processed(ctx: Ctx) -> bool:
    """True if the transcript has a processed/skipped ledger entry matching its current size and mtime."""
    if not ctx.transcript_path or not Path(ctx.transcript_path).exists():
        return False
    try:
        st = Path(ctx.transcript_path).stat()
    except Exception:
        return False
    entry = load_session_ledger(ctx).get(str(Path(ctx.transcript_path).resolve()))
    if not isinstance(entry, dict):
        return False
    return (
        entry.get("status") in ("ok", "skipped")
        and int(entry.get("size", -1)) == st.st_size
        and abs(float(entry.get("mtime", -1)) - st.st_mtime) < 1e-6
    )


def spawn_extractor(ctx: Ctx) -> bool:
    """Spawn the detached reflect_bg.py extractor for this session's transcript."""
    if not ctx.transcript_path or not Path(ctx.transcript_path).exists():
        return False
    env = dict(os.environ)
    env.pop("CLAUDECODE", None)
    env["LIVING_MEMORY_BG"] = "1"
    python_exe = sys.executable
    if os.name == "nt":
        # Prefer pythonw.exe so the background extractor has no console object at all.
        pyw = Path(sys.executable).with_name("pythonw.exe")
        if pyw.exists():
            python_exe = str(pyw)
    cmd = [
        python_exe,
        str(Path(__file__).resolve().parent / "reflect_bg.py"),
        ctx.session_id,
        str(ctx.transcript_path),
        str(ctx.cwd),
    ]
    kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                  stderr=subprocess.DEVNULL, env=env, close_fds=True)
    if os.name == "nt":
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_NO_WINDOW = 0x08000000
        kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        kwargs["startupinfo"] = si
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(cmd, **kwargs)
    return True


# --------------------------------------------------------------------------
# memory audit (used by /living-memory:dream)

def _parse_date(value) -> datetime | None:
    s = str(value or "").strip().strip("'\"")
    if not s:
        return None
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d")
    except Exception:
        return None


def _feedback_stats(state_dir: Path) -> dict[str, dict]:
    """Aggregate recall-feedback.jsonl into per-slug recall/judgement counts."""
    stats: dict[str, dict] = {}
    fp = Path(state_dir) / RECALL_FEEDBACK_FILENAME
    if not fp.exists():
        return stats
    try:
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return stats
    for line in lines:
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("event") == "recall" and not rec.get("shadow"):
            for h in rec.get("hits") or []:
                if isinstance(h, dict):
                    slug = str(h.get("slug") or "").strip().lower()
                    if slug:
                        d = stats.setdefault(slug, {"recalled": 0, "used": 0, "ignored": 0, "misleading": 0})
                        d["recalled"] += 1
        elif rec.get("event") == "judgement":
            slug = str(rec.get("slug") or "").strip().lower()
            outcome = str(rec.get("outcome") or "").strip().lower()
            if slug and outcome in RECALL_OUTCOMES:
                d = stats.setdefault(slug, {"recalled": 0, "used": 0, "ignored": 0, "misleading": 0})
                d[outcome] += 1
    return stats


def audit_memory(memory_dir: Path, state_dir: Path | None = None, global_dir: Path | None = None,
                 review_days: int = 90) -> dict:
    """Hygiene report for /dream: expired/stale notes, never-used recalls, near-duplicates, broken links."""
    entries = read_memory_entries(memory_dir)
    seen = {e["slug"] for e in entries}
    gdir = Path(global_dir) if global_dir is not None else global_memory_dir()
    if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
        for ge in read_memory_entries(gdir):
            if ge["slug"] not in seen:
                ge["scope"] = "global"
                entries.append(ge)
    today = datetime.now()
    expired: list[dict] = []
    stale: list[dict] = []
    for e in entries:
        exp = _parse_date(e.get("expires"))
        if exp and exp < today:
            expired.append({"slug": e["slug"], "expires": exp.strftime("%Y-%m-%d")})
            continue
        ver = _parse_date(e.get("verified"))
        if ver and (today - ver).days > review_days:
            stale.append({"slug": e["slug"], "verified": ver.strftime("%Y-%m-%d"),
                          "days": (today - ver).days})

    tokens: dict[str, set[str]] = {}
    for e in entries:
        toks = set(tokenize_doc((e.get("description") or "") + "\n" + (e.get("body") or "")))
        if len(toks) >= 8:
            tokens[e["slug"]] = toks
    near_dups: list[dict] = []
    slugs_sorted = sorted(tokens)
    for i, a in enumerate(slugs_sorted):
        ta = tokens[a]
        for b in slugs_sorted[i + 1:]:
            tb = tokens[b]
            inter = len(ta & tb)
            if inter < 6:
                continue
            jac = inter / len(ta | tb)
            if jac >= 0.5:
                near_dups.append({"a": a, "b": b, "jaccard": round(jac, 3)})
    near_dups.sort(key=lambda d: d["jaccard"], reverse=True)

    all_slugs = {e["slug"] for e in entries}
    broken: list[dict] = []
    for e in entries:
        for link in extract_links(e.get("body") or ""):
            if link not in all_slugs:
                broken.append({"slug": e["slug"], "link": link})

    idx_path = Path(memory_dir) / "MEMORY.md"
    idx_lines = 0
    if idx_path.exists():
        try:
            idx_lines = sum(1 for ln in idx_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
        except Exception:
            idx_lines = 0

    stats = _feedback_stats(state_dir) if state_dir is not None else {}
    unused: list[dict] = []
    for e in entries:
        st = stats.get(e["slug"].lower())
        if not st:
            continue
        if st["recalled"] >= 3 and st["used"] == 0:
            unused.append({"slug": e["slug"], "recalled": st["recalled"],
                           "ignored": st["ignored"], "misleading": st["misleading"]})
    unused.sort(key=lambda d: (-d["ignored"] - 2 * d["misleading"], -d["recalled"]))
    return {
        "total": len(entries),
        "index_lines": idx_lines,
        "expired": expired,
        "stale": stale,
        "unused": unused,
        "near_duplicates": near_dups[:12],
        "broken_links": broken,
    }


def format_audit(report: dict) -> str:
    lines = [f"Memory audit: {report['total']} notes (MEMORY.md lines: {report.get('index_lines', 0)})"]
    if report.get("index_lines", 0) > 200:
        lines.append("MEMORY.md is longer than ~200 lines: Claude Code only injects the first ~200 at session start."
                     " Curate it into a hot list (important/recent notes; the rest stays reachable via recall/search).")
    if report["expired"]:
        lines.append("Expired (expires: date passed — re-verify or delete):")
        for it in report["expired"]:
            lines.append(f"  - {it['slug']} (expired {it['expires']})")
    if report["stale"]:
        lines.append("Stale (verified: older than review window — re-verify):")
        for it in report["stale"]:
            lines.append(f"  - {it['slug']} (verified {it['verified']}, {it['days']} days ago)")
    if report["unused"]:
        lines.append("Recalled repeatedly but never used (tighten description or merge/remove):")
        for it in report["unused"]:
            lines.append(f"  - {it['slug']}: recalled={it['recalled']} ignored={it['ignored']} misleading={it['misleading']}")
    if report["near_duplicates"]:
        lines.append("Near-duplicates (consider merging; update MEMORY.md and [[links]]):")
        for it in report["near_duplicates"]:
            lines.append(f"  - {it['a']} <-> {it['b']} (jaccard {it['jaccard']})")
    if report["broken_links"]:
        lines.append("Broken [[links]] (target memory does not exist):")
        for it in report["broken_links"]:
            lines.append(f"  - {it['slug']} -> [[{it['link']}]]")
    if len(lines) == 1:
        lines.append("Nothing to flag.")
    return "\n".join(lines)


INDEX_LINK_RE = re.compile(r"^\s*[-*]\s*\[([^\]]+)\]\(([^)#]+\.md)\)\s*(?:[—–-]{1,2}\s*)?(.*)$")


def _index_line_for(e: dict, existing: dict[str, str]) -> str:
    if e["slug"] in existing:
        return existing[e["slug"]]
    name = str(e.get("name") or e["slug"])
    title = name if name != e["slug"] else e["slug"].replace("-", " ")
    desc = " ".join(str(e.get("description") or "").split())[:140]
    return f"- [{title[:80]}]({e['slug']}.md) — {desc}"


def curate_index(memory_dir: Path, state_dir: Path | None = None, top_n: int = 150,
                 dry_run: bool = False) -> dict:
    """Rebuild MEMORY.md as a usage-ranked hot list of at most top_n notes.

    Claude Code injects MEMORY.md at session start but caps it at ~200 lines, so this
    keeps the most useful/recent notes in it and moves the full list to the dotfile
    `.index-full.md` (not loaded natively and skipped by the memory reader).
    Existing index lines are preserved verbatim; non-index lines (headings, prose,
    links to files outside the memory dir) stay in place at the top. Ranking key:
    pinned (`pin_index: true` or `ref-*` slug) first, then
    used*3 + recalled - ignored*2 - misleading*4, then file mtime.
    """
    entries = read_memory_entries(memory_dir)
    by_slug = {e["slug"]: e for e in entries}
    stats = _feedback_stats(state_dir) if state_dir is not None else {}
    idx_path = Path(memory_dir) / "MEMORY.md"
    old_text = idx_path.read_text(encoding="utf-8", errors="replace") if idx_path.exists() else ""
    existing: dict[str, str] = {}
    keep: list[str] = []
    for ln in old_text.splitlines():
        m = INDEX_LINK_RE.match(ln)
        if m:
            target = m.group(2).strip()
            slug = target[:-3] if target.endswith(".md") else target
            if slug in by_slug:
                existing.setdefault(slug, ln)
                continue
        keep.append(ln)
    while keep and not keep[-1].strip():
        keep.pop()
    before_lines = sum(1 for ln in old_text.splitlines() if ln.strip())

    def score(e: dict) -> tuple:
        slug = e["slug"]
        st = stats.get(slug.lower()) or {}
        val = (int(st.get("used", 0)) * 3 + int(st.get("recalled", 0))
               - int(st.get("ignored", 0)) * 2 - int(st.get("misleading", 0)) * 4)
        pinned = bool(e.get("pin_index")) or slug.lower().startswith("ref-")
        return (1 if pinned else 0, val, int(e.get("mtime_ns") or 0))

    ranked = sorted(entries, key=score, reverse=True)
    top_n = max(0, int(top_n))
    hot = ranked[:top_n]
    overflow = ranked[top_n:]
    hot_lines = [_index_line_for(e, existing) for e in hot]
    overflow_lines = [_index_line_for(e, existing) for e in overflow]

    new_lines = (list(keep) + [""] if keep else []) + hot_lines
    new_text = ("\n".join(new_lines).rstrip() + "\n") if new_lines else ""
    full_lines = (list(keep) + [""] if keep else []) + hot_lines + overflow_lines
    full_text = ("\n".join(full_lines).rstrip() + "\n") if full_lines else ""

    changed = new_text != old_text
    if not dry_run:
        idx_path.write_text(new_text, encoding="utf-8", newline="\n")
        (Path(memory_dir) / ".index-full.md").write_text(full_text, encoding="utf-8", newline="\n")
    return {
        "total_entries": len(entries),
        "top_n": top_n,
        "hot": [e["slug"] for e in hot],
        "overflow": [e["slug"] for e in overflow],
        "index_lines_before": before_lines,
        "index_lines_after": len(hot_lines),
        "changed": changed,
        "dry_run": dry_run,
        "top_scores": [
            {"slug": e["slug"], "used": int((stats.get(e["slug"].lower()) or {}).get("used", 0)),
             "recalled": int((stats.get(e["slug"].lower()) or {}).get("recalled", 0)),
             "ignored": int((stats.get(e["slug"].lower()) or {}).get("ignored", 0)),
             "misleading": int((stats.get(e["slug"].lower()) or {}).get("misleading", 0))}
            for e in hot[:20]
        ],
    }


def format_curate(report: dict) -> str:
    lines = [
        f"MEMORY.md curation: entries={report['total_entries']} top_n={report['top_n']} "
        f"hot={len(report['hot'])} overflow={len(report['overflow'])} "
        f"lines {report['index_lines_before']} -> {report['index_lines_after']}"
        + (" (dry run)" if report["dry_run"] else "")
    ]
    if report["hot"]:
        lines.append("Hot list (usage-ranked, pinned first):")
        for it in report["top_scores"][:15]:
            lines.append(
                f"  - {it['slug']}: used={it['used']} recalled={it['recalled']} "
                f"ignored={it['ignored']} misleading={it['misleading']}"
            )
    if report["overflow"]:
        lines.append(f"Moved to .index-full.md (still searchable via recall): {', '.join(report['overflow'][:20])}"
                     + (" ..." if len(report["overflow"]) > 20 else ""))
    return "\n".join(lines)


def extract_json(text: str) -> dict | None:
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


# --------------------------------------------------------------------------
# CLI for manual use (`python memory_core.py search "query"`)

def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if len(argv) < 2:
        print("usage: memory_core.py search <query> | list | skills | triggers | audit [--json] | reindex [--top N] [--dry-run] [--json]", file=sys.stderr)
        return 2
    cmd = argv[1]
    cwd = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    # Find current project's memory dir via CLAUDE_CODE_SESSION_ID if transcript known
    proj_dir = None
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID")
    if sid:
        cand = Path.home() / ".claude" / "projects" / slugify_project(cwd) / f"{sid}.jsonl"
        if cand.exists():
            proj_dir = cand.parent
    if proj_dir is None:
        proj_dir = Path.home() / ".claude" / "projects" / slugify_project(cwd)
    memory_dir = proj_dir / "memory"
    root = find_project_root(cwd)
    state_dir = proj_dir / ".living-memory-state"
    env_state = os.environ.get("LIVING_MEMORY_STATE_DIR")
    if env_state:
        state_dir = Path(env_state)

    if cmd == "search":
        query = " ".join(argv[2:])
        if not query.strip():
            print("usage: memory_core.py search <query>", file=sys.stderr)
            return 2
        cfg = load_config(root)
        mems = search_memory(query, memory_dir, limit=6, cfg=cfg)
        if len(mems) < 6:
            try:
                from semantic_recall import semantic_candidates
                seen = {m["slug"] for m in mems}
                for c in semantic_candidates(query, memory_dir, cfg, state_dir, top_k=5):
                    if c["slug"] not in seen:
                        mems.append(c)
                        seen.add(c["slug"])
                    if len(mems) >= 6:
                        break
            except Exception:
                pass
        skills = search_skills(query, root, limit=4, cfg=cfg)
        print(format_recall(mems, skills, max_chars=6000, query=query) or "No matching memories or skills.")
        return 0
    if cmd == "list":
        for e in read_memory_entries(memory_dir):
            print(f"[{e['type']}] {e['slug']} — {e['description']}")
        gdir = global_memory_dir()
        if gdir.exists() and gdir.resolve() != memory_dir.resolve():
            for e in read_memory_entries(gdir):
                print(f"[{e['type']}·global] {e['slug']} — {e['description']}")
        return 0
    if cmd == "reindex":
        top_n = int(load_config(root).get("memory_index_top_n", 150))
        rest = argv[2:]
        if "--top" in rest:
            try:
                top_n = int(rest[rest.index("--top") + 1])
            except Exception:
                print("usage: memory_core.py reindex [--top N] [--dry-run] [--json]", file=sys.stderr)
                return 2
        report = curate_index(memory_dir, state_dir=state_dir, top_n=top_n, dry_run="--dry-run" in rest)
        if "--json" in rest:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_curate(report))
        return 0
    if cmd == "audit":
        report = audit_memory(memory_dir, state_dir=state_dir,
                              review_days=int(load_config(root).get("memory_review_days", 90)))
        if "--json" in argv[2:]:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_audit(report))
        return 0
    if cmd == "skills":
        for s in list_skills(root):
            print(f"- {s['name']} ({s['path']}) — {clip(s['description'], 160)}")
        return 0
    if cmd == "triggers":
        any_trigger = False
        stale = 0
        for e in read_memory_entries(memory_dir):
            paths = e.get("paths") or []
            if not paths:
                continue
            any_trigger = True
            disabled = e.get("auto_recall") is False
            for pat in paths:
                try:
                    matches = list(root.glob(pat))
                    files = []
                    for m in matches:
                        if not m.is_file():
                            continue
                        rel = str(m.relative_to(root)).replace("\\", "/")
                        segs = rel.lower().split("/")
                        if any(seg in {".git", "bin", "obj", "node_modules", "dist", "build"} for seg in segs):
                            continue
                        if rel.lower().endswith((".md", ".mdx", ".txt", ".rst")):
                            continue
                        files.append(rel)
                    dirs = [m for m in matches if m.is_dir()]
                    count = len(files)
                    sample = files[0] if files else ""
                    if count:
                        status = "DISABLED" if disabled else "OK"
                    elif dirs:
                        status = "DIRS"
                        sample = f"{len(dirs)} dirs only; add /** to match files"
                    else:
                        status = "DISABLED" if disabled else "STALE"
                except Exception as exc:
                    status = "ERROR"
                    count = 0
                    sample = f"error: {exc}"
                if status == "STALE":
                    stale += 1
                print(f"[{status}] {e['slug']}: {pat}" + (f" -> {count} file(s), e.g. {sample}" if sample and status in ("OK", "DIRS") else (f" ({sample})" if sample else "")))
        if not any_trigger:
            print("No path triggers defined (add `paths:` to memory frontmatter for action recall).")
        elif stale:
            print(f"{stale} stale path trigger(s) matched nothing under {root}.")
        return 0
    print(f"unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
