"""Recall feedback logs, standing feedback block and per-session recall state."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

from recall_text import sanitize_context_text, strip_provenance

from .config import *
from .store import *
from .recall import clip

# --------------------------------------------------------------------------
# recall feedback (hit log + usefulness judgements)

def recall_feedback_path(ctx: "Ctx") -> Path:
    return ctx.state_dir / RECALL_FEEDBACK_FILENAME


def recall_injections_path(ctx: "Ctx") -> Path:
    return ctx.state_dir / RECALL_INJECTIONS_FILENAME


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8", errors="replace")).hexdigest()


def append_recall_feedback(ctx: "Ctx", record: dict) -> None:
    ctx.state_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "session": ctx.session_id,
    }
    rec.update(record)
    with open(recall_feedback_path(ctx), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_injection_journal(ctx: "Ctx", record: dict) -> None:
    """Append one structured injection record (ground truth for later usefulness judgement)."""
    ctx.state_dir.mkdir(parents=True, exist_ok=True)
    rec = {"event": "injection", "ts": datetime.now().isoformat(timespec="seconds"),
           "session": ctx.session_id}
    rec.update(record)
    with open(recall_injections_path(ctx), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def log_recall_event(ctx: "Ctx", prompt: str, included: list[tuple[str, dict]],
                     *, source: str = "prompt", trigger: str | None = None,
                     tool: str | None = None, action_query: str | None = None,
                     elapsed_ms: float | None = None, shadow: bool = False,
                     rendered_text: str | None = None, turn: int | None = None) -> None:
    """Log injected hits (recall-feedback.jsonl) and structured injection journal."""
    hits = []
    journal_hits = []
    for rank, (kind, entry) in enumerate(included, start=1):
        if not isinstance(entry, dict):
            continue
        slug = entry.get("slug") or entry.get("name") or ""
        name = entry.get("name") or slug
        try:
            score_val = round(float(entry.get("_score") or 0), 3)
        except Exception:
            score_val = 0.0
        hit = {
            "kind": kind,
            "slug": str(slug),
            "name": str(name),
            "type": str(entry.get("type") or ("skill" if kind == "skill" else "")),
            "scope": str(entry.get("scope") or "project"),
            "score": score_val,
            "rank": rank,
            "matched": int(entry.get("_matched") or 0),
            "semantic": bool(entry.get("_semantic")),
        }
        if hit["semantic"] and entry.get("_cos") is not None:
            try:
                hit["cos"] = round(float(entry.get("_cos")), 4)
            except (TypeError, ValueError):
                pass
        hits.append(hit)
        excerpt = str(entry.get("_rendered_excerpt") or "")
        jhit = dict(hit)
        jhit["description"] = clip(" ".join(str(entry.get("description") or "").split()), 240)
        jhit["excerpt"] = clip(excerpt, 300)
        jhit["excerpt_sha"] = _sha256_text(excerpt)[:16]
        jhit["chars"] = int(entry.get("_rendered_chars") or 0)
        journal_hits.append(jhit)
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

    jrec = {
        "lane": source,
        "trigger": trigger or source,
        "query_hash": _sha256_text(" ".join(str(prompt or "").lower().split()))[:16],
        "hits": journal_hits,
        "rendered_sha": _sha256_text(rendered_text) if rendered_text else None,
        "rendered_chars": len(rendered_text) if rendered_text else 0,
        "injected": bool(rendered_text) and not shadow,
    }
    if turn is not None:
        jrec["turn"] = int(turn)
    if tool:
        jrec["tool"] = str(tool)[:80]
    if elapsed_ms is not None:
        jrec["elapsed_ms"] = round(float(elapsed_ms), 1)
    if shadow:
        jrec["shadow"] = True
    append_injection_journal(ctx, jrec)


def load_injection_journal(state_dir: Path | None, session_id: str | None = None) -> dict[str, dict]:
    """Map rendered_sha -> injection record for one session (structured recall ground truth)."""
    out: dict[str, dict] = {}
    if not state_dir:
        return out
    p = Path(state_dir) / RECALL_INJECTIONS_FILENAME
    try:
        if not p.exists():
            return out
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict) or rec.get("event") != "injection":
                continue
            if session_id and str(rec.get("session") or "") != str(session_id):
                continue
            sha = rec.get("rendered_sha")
            if not sha or not rec.get("injected", True):
                continue
            out[str(sha)] = rec
    except Exception:
        pass
    return out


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

