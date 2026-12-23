"""Memory store layer: context/config, frontmatter, note files, MEMORY.md, git."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .config import *
from .proc import hidden_kwargs

# --------------------------------------------------------------------------
# config / context

def load_config(project_root: Path | None = None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    try:
        # Order: committed defaults -> plugin config.json -> machine-local
        # config.local.json (gitignored) -> per-project override.
        for cfg_path in (CONFIG_PATH, CONFIG_LOCAL_PATH):
            if cfg_path.exists():
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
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


MAX_MEMORY_TRIGGERS = 12


def clean_memory_triggers(triggers) -> list[str]:
    """Sanitize optional `triggers:` aliases (precise cross-language search keys)."""
    if isinstance(triggers, str):
        triggers = [triggers]
    if not isinstance(triggers, (list, tuple)):
        return []
    try:
        from recall_text import STOPWORDS as _stopwords
    except Exception:
        _stopwords = set()
    out: list[str] = []
    seen: set[str] = set()
    for raw in triggers:
        if not isinstance(raw, str):
            continue
        val = " ".join(raw.split()).strip()
        if not (2 <= len(val) <= 48) or len(val.split()) > 4:
            continue
        low = val.lower()
        if low in _stopwords or low in seen or contains_secret(val):
            continue
        seen.add(low)
        out.append(val)
        if len(out) >= MAX_MEMORY_TRIGGERS:
            break
    return out


_clean_memory_triggers = clean_memory_triggers


def update_memory_triggers(path: Path, triggers, overwrite: bool = False,
                           merge: bool = False) -> bool:
    """Write sanitized `triggers:` into an existing note's frontmatter.

    By default an existing non-empty triggers field is kept (returns False).
    With merge=True new unique triggers are appended to existing ones; with
    overwrite=True the field is replaced. Preserves the rest of the frontmatter
    and body; atomic replace.
    """
    cleaned = clean_memory_triggers(triggers)
    if not cleaned:
        return False
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return False
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return False
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return False
    fm, _body = parse_frontmatter(text)
    raw_existing = fm.get("triggers") if fm.get("triggers") else []
    if isinstance(raw_existing, str):
        raw_existing = [raw_existing]
    # Preserve legacy triggers verbatim (older notes may have >4-word aliases
    # that the stricter new-trigger sanitizer would drop); only dedupe/cap.
    existing: list[str] = []
    seen_existing: set[str] = set()
    for raw in raw_existing:
        if not isinstance(raw, str):
            continue
        val = " ".join(raw.split()).strip()
        if not val or val.lower() in seen_existing:
            continue
        seen_existing.add(val.lower())
        existing.append(val)
        if len(existing) >= MAX_MEMORY_TRIGGERS:
            break
    if existing:
        if overwrite:
            final_triggers = cleaned
        elif merge:
            merged = list(existing)
            seen = {x.lower() for x in merged}
            for t in cleaned:
                if t.lower() not in seen and len(merged) < MAX_MEMORY_TRIGGERS:
                    merged.append(t)
                    seen.add(t.lower())
            final_triggers = merged
            if final_triggers == existing:
                return False
        else:
            return False
    else:
        final_triggers = cleaned
    # Drop any existing triggers line/block from the frontmatter.
    kept: list[str] = []
    i = 1
    insert_at = 1
    while i < end:
        line = lines[i]
        if re.match(r"^triggers:\s*", line):
            i += 1
            while i < end and (lines[i].startswith((" ", "\t")) or lines[i].strip().startswith("-")):
                i += 1
            continue
        kept.append(line)
        if re.match(r"^(description|name):", line):
            insert_at = len(kept)
        i += 1
    triggers_line = f"triggers: {json.dumps(final_triggers, ensure_ascii=False)}"
    new_lines = ["---"] + kept[:insert_at] + [triggers_line] + kept[insert_at:] + lines[end:]
    tmp = Path(path).with_name(f".{Path(path).name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text("\n".join(new_lines) + ("\n" if text.endswith("\n") else ""),
                       encoding="utf-8", newline="\n")
        os.replace(tmp, Path(path))
        return True
    except OSError:
        return False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def write_memory(memory_dir: Path, slug: str, mtype: str, description: str,
                 body: str, title: str | None = None,
                 max_body_chars: int | None = 6000,
                 skip_secret_check: bool = False,
                 add_to_index: bool = True,
                 triggers: list[str] | None = None) -> Path | None:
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
    cleaned_triggers = clean_memory_triggers(triggers)
    if not skip_secret_check and contains_secret("\n".join([slug, description, body] + cleaned_triggers)):
        return None
    memory_dir.mkdir(parents=True, exist_ok=True)
    path = memory_dir / f"{slug}.md"
    if path.exists():
        return None
    triggers_line = ""
    if cleaned_triggers:
        triggers_line = f"triggers: {json.dumps(cleaned_triggers, ensure_ascii=False)}\n"
    content = (
        "---\n"
        f"name: {slug}\n"
        f"description: {yaml_scalar(description)}\n"
        + triggers_line
        + "metadata:\n"
        f"  type: {mtype}\n"
        "---\n\n"
        f"{body.rstrip()}\n"
    )
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8", newline="\n")
        if path.exists():
            return None
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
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
    # CREATE_NO_WINDOW: git is a console app; spawned from a detached worker
    # without this flag it pops a console window for every single command.
    hide = hidden_kwargs()
    try:
        if not (memory_dir / ".git").exists():
            init = subprocess.run([git, "-C", str(memory_dir), "init", "-q"], capture_output=True, timeout=10, **hide)
            if init.returncode != 0:
                return False
        add = subprocess.run([git, "-C", str(memory_dir), "add", "-A"], capture_output=True, timeout=10, **hide)
        if add.returncode != 0:
            return False
        diff = subprocess.run([git, "-C", str(memory_dir), "diff", "--cached", "--quiet"], capture_output=True, timeout=10, **hide)
        if diff.returncode == 0:
            return False
        if diff.returncode != 1:
            return False
        commit = subprocess.run(
            [git, "-C", str(memory_dir), "-c", "user.name=living-memory",
             "-c", "user.email=living-memory@local", "commit", "-q", "-m", message],
            capture_output=True, timeout=15, **hide,
        )
        return commit.returncode == 0
    except Exception:
        return False


def _default_state_dir_for_memory(memory_dir: Path) -> Path:
    env = os.environ.get("LIVING_MEMORY_STATE_DIR")
    if env:
        return Path(env)
    return Path(memory_dir).resolve().parent / ".living-memory-state"

# --------------------------------------------------------------------------
# structured hook events / error log (doctor health)

def events_log_path(ctx: "Ctx") -> Path:
    return ctx.state_dir / EVENTS_FILENAME


def append_hook_event(ctx: "Ctx", hook: str, ok: bool, *, error_class: str = "",
                      message: str = "", ms: float | None = None, **extra) -> None:
    try:
        ctx.state_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "session": ctx.session_id,
            "hook": str(hook),
            "ok": bool(ok),
        }
        if ms is not None:
            rec["ms"] = round(float(ms), 1)
        if error_class:
            rec["error_class"] = str(error_class)[:80]
        if message:
            rec["message"] = str(message)[:400]
        rec.update(extra)
        p = events_log_path(ctx)
        try:
            if p.exists() and p.stat().st_size > 2_000_000:
                os.replace(p, p.with_name(p.name + ".1"))
        except OSError:
            pass
        with open(p, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def log_hook_error(event: dict, hook: str, exc: BaseException) -> None:
    """Record a hook failure both in the human log and events.jsonl (never raises)."""
    try:
        ctx = Ctx(event)
        ctx.log(f"{hook} error: {exc!r}")
        append_hook_event(ctx, hook, False, error_class=type(exc).__name__, message=str(exc)[:400])
    except Exception:
        pass
