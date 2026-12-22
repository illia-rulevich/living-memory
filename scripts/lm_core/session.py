"""Session layer: transcript digest, recall events/judgements, session ledger, extractor spawn."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from recall_text import redact_secrets

from .config import *
from .store import *
from .store import _acquire_index_lock
from .recall import clip
from .feedback import append_recall_feedback, load_injection_journal, recall_feedback_path

# --------------------------------------------------------------------------
# transcript analysis

def _is_memory_path(normalized_path: str) -> bool:
    """True for project memory files and the global living-memory directory."""
    p = normalized_path.replace("\\", "/").lower()
    if "/memory/" in p:
        return True
    if "/living-memory/global/" in p:
        return True
    try:
        gdir = str(global_memory_dir()).replace("\\", "/").lower().rstrip("/") + "/"
        if gdir != "/" and p.startswith(gdir):
            return True
    except Exception:
        pass
    return False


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
                segments.append(("User", clip(redact_secrets(text), 3000)))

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
                            if _is_memory_path(p):
                                stats["memory_writes"] += 1
                            if "/skills/" in p:
                                stats["skill_writes"] += 1
                        brief = f"{name}({fp or cmd})" if (fp or cmd) else name
                        tools.append(clip(redact_secrets(brief), 200))
                atext = "\n".join(t for t in texts if t.strip()).strip()
                if atext or tools:
                    stats["assistant_turns"] += 1
                if atext:
                    segments.append(("Assistant", clip(redact_secrets(atext), 2500)))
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
    return stats, redact_secrets(digest)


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


def extract_recall_events(path: Path | None, max_events: int | None = None,
                          state_dir: Path | None = None, session_id: str | None = None) -> list[dict]:
    """Collect recall injections with the assistant's follow-up actions.

    Prefers the structured injection journal (matched by rendered text hash); falls
    back to parsing the rendered marker text for legacy transcripts without journal.
    """
    events: list[dict] = []
    if not path or not Path(path).exists():
        return events
    journal = load_injection_journal(state_dir, session_id)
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
                current_prompt = clip(redact_secrets(text), 600)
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
                    journal_rec = journal.get(hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest())
                    if journal_rec is not None:
                        recalled = [
                            {
                                "kind": h.get("kind", "memory"),
                                "type": h.get("type", ""),
                                "scope": h.get("scope", "project"),
                                "ref": h.get("slug", ""),
                                "description": h.get("description", ""),
                                "excerpt": h.get("excerpt", ""),
                            }
                            for h in (journal_rec.get("hits") or []) if isinstance(h, dict)
                        ]
                        if not recalled:
                            continue
                        ev = {
                            "query": current_prompt,
                            "source": journal_rec.get("lane") or "prompt",
                            "trigger": journal_rec.get("trigger") or "",
                            "recalled": recalled,
                            "followup": "",
                        }
                        events.append(ev)
                        active = ev
                        followup_parts = []
                        continue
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
                    if b.get("type") == "text":
                        t = str(b.get("text") or "").strip()
                        if t:
                            collected.append("Assistant: " + clip(redact_secrets(t), 800))
                    elif b.get("type") == "tool_use":
                        name = str(b.get("name") or "")
                        inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                        detail = str(
                            inp.get("file_path") or inp.get("path") or inp.get("command") or ""
                        ).replace("\n", " ")
                        collected.append(f"Tool: {name}({clip(redact_secrets(detail), 160)})")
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


def _coerce_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("true", "yes", "y", "1"):
            return True
        if s in ("false", "no", "n", "0"):
            return False
        return None
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return None


def apply_recall_feedback(ctx: "Ctx", data: dict, events: list[dict], dry_run: bool = False,
                          reassess: bool = False) -> dict:
    """Append recall judgements; `reassess=True` supersedes legacy records for the same entries."""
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
                    if reassess and not old.get("reassess"):
                        continue
                    key = (
                        str(old.get("source") or "prompt"), str(old.get("query") or ""),
                        str(old.get("kind") or "").lower(), str(old.get("slug") or "").lower(),
                    )
                    if not reassess:
                        key = key + (str(old.get("outcome") or "").lower(),)
                    existing.add(key)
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
        marginal = str(item.get("marginal") or "").strip().lower()
        if marginal and marginal not in RECALL_MARGINAL_VALUES:
            marginal = ""
        knowable = _coerce_bool(item.get("knowable_without_recall"))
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
        if marginal:
            rec["marginal"] = marginal
        if knowable is not None:
            rec["knowable_without_recall"] = knowable
        if reassess:
            rec["reassess"] = True
        key = (rec["source"], rec["query"], kind, ref_norm.lower())
        if not reassess:
            key = key + (outcome,)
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
        # Short temp name: project state paths can be close to Windows' 260-char limit.
        tmp = ctx.state_dir / f".ledger.{os.getpid()}.tmp"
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
    lock_path = ctx.state_dir / "session-ledger.lock"
    locked = _acquire_index_lock(lock_path)
    try:
        data = load_session_ledger(ctx)
        data[str(Path(ctx.transcript_path).resolve())] = {
            "processed_at": datetime.now().isoformat(timespec="seconds"),
            "size": st.st_size,
            "mtime": st.st_mtime,
            "status": status,
            "summary": summary[:500],
        }
        save_session_ledger(ctx, data)
    finally:
        if locked:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass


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
        str(Path(__file__).resolve().parents[1] / "reflect_bg.py"),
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

