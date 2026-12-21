#!/usr/bin/env python3
"""PostToolBatch hook: selective, throttled memory recall triggered by agent actions.

Two deterministic lanes only (silence by default):
  1. path triggers: frontmatter `paths:` globs in memory files matching files
     touched by Read/Write/Edit/MultiEdit/NotebookEdit in the batch;
  2. failure recall: failed Bash/PowerShell calls, querying the BM25 index with
     the command + compact error signature.

Hard limits: one memory per batch (plus optional skill pointer), shared
per-session dedup with prompt recall, cooldown within a turn, per-turn and
per-session caps, hard character budget, no subagent injection.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from memory_core import (
    log_hook_error,
    ACTION_RECALL_MARKER,
    Ctx,
    RECALL_TRIGGERS_FILENAME,
    _load_memory_index,
    _memory_corpus_fingerprint,
    clip,
    extract_links,
    format_recall,
    format_recall_notice,
    load_recall_state,
    log_recall_event,
    parse_frontmatter,
    rank_memory_entries,
    rank_skill_entries,
    recall_mark_seen,
    recall_seen_recent,
    recall_state_enabled,
    save_recall_state,
)
from recall_text import identifier_keys, is_identifier, sanitize_context_text

FILE_TOOLS = {"Read", "Write", "Edit", "MultiEdit", "NotebookEdit"}
SHELL_TOOLS = {"Bash", "PowerShell"}
EXCLUDED_DIRS = {".git", "bin", "obj", "node_modules", "dist", "build"}

FAILURE_LINE_PATTERNS = [
    re.compile(r"\bExit code\s*[:=]?\s*[1-9]\d*\b", re.IGNORECASE),
    re.compile(r"\berror\s+(?:CS|MSB|NU|NETSDK|TS|E)\d{2,6}\b"),
    re.compile(r"\bBUILD FAILED\b|\bBuild FAILED\b"),
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"\b(?:Unhandled exception|FATAL|Fatal error|ERROR:)\b"),
    re.compile(r"\b(?:PostgresException|Npgsql\.PostgresException|MongoDB\.Driver\.\w+Exception)\b"),
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)\s*:"),
    re.compile(r"\b(?:SqlState|SQLSTATE)\s*[:=]\s*[0-9A-Z]{5}\b", re.IGNORECASE),
    re.compile(r"\bWinError\s+\d+\b"),
    re.compile(r"\bcurl:\s*\(\d+\)", re.IGNORECASE),
    re.compile(r"\b(?:ParserError|FullyQualifiedErrorId|CategoryInfo)\b"),
    re.compile(r"\bsyntax error near unexpected token\b"),
]

LEADING_FAILURE_PATTERNS = [
    re.compile(r"^Exit code\s*[:=]?\s*[1-9]\d*\b", re.IGNORECASE),
    re.compile(r"^Traceback \(most recent call last\)"),
    re.compile(r"^curl:\s*\(\d+\)", re.IGNORECASE),
    re.compile(r"^(?:BUILD FAILED|Build FAILED)\b"),
    re.compile(r"^(?:Unhandled exception|FATAL|Fatal error|ERROR:)\b"),
    re.compile(r"^error\s+(?:CS|MSB|NU|NETSDK|TS|E)\d{2,6}\b"),
    re.compile(r"^[^\n]*?\(\d+,\d+\):\s*error\s+[A-Z]+\d+"),
    re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)\s*:"),
    re.compile(r"^syntax error near unexpected token\b"),
    re.compile(r"^.*\bParserError\b"),
]

COMPILER_CODE_RE = re.compile(r"\b(?:CS|MSB|NU|NETSDK|TS|E)\d{2,6}\b")
TRACEBACK_FRAME_RE = re.compile(r'^\s*File "[^"]+", line \d+, in .+')
TRACEBACK_FINAL_EXC_RE = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):\s*\S')
SQLSTATE_RE = re.compile(r"\b(?:SqlState|SQLSTATE)\s*[:=]\s*([0-9A-Z]{5})\b|\b(2[3-8]|3[DF]|4[02]|[57][0-9])[0-9A-Z]{3}\b")
EXCEPTION_NAME_RE = re.compile(r"\b[A-Z][A-Za-z0-9_]+(?:Error|Exception)\b|\b[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)\s*:")
GENERIC_EXCEPTION_NAMES = {
    "exception", "error", "postgresexception", "npgsql.postgresexception", "mongoexception",
    "modulenotfounderror", "importerror",
}

HARNESS_DENIAL_RE = re.compile(
    r"Permission for this action was denied|"
    r"auto[- ]mode classifier|"
    r"cannot determine the safety of|"
    r"Stage 2 classifier error|"
    r"temporarily unavailable \(timed out\), so auto mode|"
    r"User rejected|request interrupted by user|"
    r"operation was aborted",
    re.IGNORECASE,
)

META_COMMAND_RE = re.compile(
    r"living-memory|recall-feedback|memory_recall_eval\.py|recall_history_replay\.py|"
    r"migrate_omo_memory\.py|lm-history-replay|lm-action\d*|"
    r"\.claude[\\/]+projects[\\/][^\s\"']+[\\/]+memory\b",
    re.IGNORECASE,
)

META_FAILURE_SLUGS = {
    "living-memory-plugin",
    "self-observations",
    "self-aware-lessons",
}

SCAN_HEAD_CHARS = 16000
SCAN_TAIL_CHARS = 16000
RESPONSE_MAX_CHARS = 60000


def read_event() -> dict:
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def _response_text(resp) -> str:
    """Extract bounded head+tail text from a serialized tool_response structure."""
    parts: list[str] = []
    seen = 0

    def visit(obj, depth: int = 0) -> None:
        nonlocal seen
        if seen > 200000 or depth > 8:
            return
        if obj is None:
            return
        if isinstance(obj, str):
            s = obj
            parts.append(s)
            seen += len(s)
            return
        if isinstance(obj, (int, float, bool)):
            return
        if isinstance(obj, dict):
            # Prefer known text-bearing keys; fall back to values.
            for key in ("text", "content", "error", "stderr", "stdout", "output", "message", "result"):
                if key in obj:
                    visit(obj[key], depth + 1)
            if not any(k in obj for k in ("text", "content", "error", "stderr", "stdout", "output", "message", "result")):
                for v in obj.values():
                    visit(v, depth + 1)
            return
        if isinstance(obj, list):
            for item in obj:
                visit(item, depth + 1)

    visit(resp)
    text = "\n".join(parts)
    if len(text) > RESPONSE_MAX_CHARS:
        half = RESPONSE_MAX_CHARS // 2
        text = text[:half] + "\n...\n" + text[-half:]
    return text


def _response_is_error(resp):
    """Best-effort structural error flag from a serialized tool_response."""
    flags: list[bool] = []

    def visit(obj, depth: int = 0) -> None:
        if depth > 6 or obj is None:
            return
        if isinstance(obj, dict):
            for key in ("is_error", "isError", "error"):
                if key in obj:
                    val = obj[key]
                    if isinstance(val, bool):
                        flags.append(val)
                    elif isinstance(val, str) and val.strip():
                        flags.append(True)
            for key in ("exit_code", "exitCode", "returncode", "return_code"):
                if key in obj and isinstance(obj[key], (int, float)) and not isinstance(obj[key], bool):
                    flags.append(int(obj[key]) != 0)
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    visit(v, depth + 1)
        elif isinstance(obj, list):
            for v in obj:
                visit(v, depth + 1)

    visit(resp)
    return True if any(flags) else (False if flags else None)


def _normalize_rel_path(raw: str, cwd: str, project_root: Path) -> str | None:
    if not raw:
        return None
    p = Path(str(raw))
    try:
        if not p.is_absolute():
            base = Path(cwd or project_root)
            p = (base / p)
        p = p.resolve()
        root = project_root.resolve()
        rel = p.relative_to(root)
    except Exception:
        return None
    s = str(rel).replace("\\", "/").strip("/")
    if not s or s.startswith("../") or "/../" in s:
        return None
    return s


def _is_excluded_file(rel: str, abs_path: Path | None, ctx: Ctx) -> bool:
    low = rel.lower()
    segs = low.split("/")
    if any(seg in EXCLUDED_DIRS for seg in segs):
        return True
    if low.endswith((".md", ".mdx", ".txt", ".rst")):
        return True
    if abs_path is not None:
        try:
            ap = abs_path.resolve()
            for protected in (ctx.memory_dir, ctx.state_dir, ctx.project_root / ".claude" / "skills",
                              ctx.project_root / ".agents" / "skills"):
                try:
                    ap.relative_to(protected.resolve())
                    return True
                except Exception:
                    pass
            # plugin directory itself
            try:
                ap.relative_to(Path(__file__).resolve().parent.parent)
                return True
            except Exception:
                pass
        except Exception:
            pass
    return False


def _glob_regex(pattern: str) -> re.Pattern | None:
    p = str(pattern or "").replace("\\", "/").strip()
    if not p or p.startswith("/") or re.match(r"^[A-Za-z]:", p) or ".." in p.split("/"):
        return None
    res = ["^"]
    i = 0
    while i < len(p):
        c = p[i]
        if c == "*":
            if i + 1 < len(p) and p[i + 1] == "*":
                if i + 2 < len(p) and p[i + 2] == "/":
                    res.append("(?:.*/)?")
                    i += 3
                else:
                    res.append(".*")
                    i += 2
            else:
                res.append("[^/]*")
                i += 1
        elif c == "?":
            res.append("[^/]")
            i += 1
        else:
            res.append(re.escape(c))
            i += 1
    res.append("$")
    try:
        return re.compile("".join(res), re.IGNORECASE)
    except Exception:
        return None


def _pattern_specificity(pattern: str) -> int:
    p = str(pattern or "")
    literal = re.sub(r"[*?]", "", p)
    return len(literal) + (20 if "**" not in p else 0)


def _pattern_rank(pattern: str) -> tuple[int, int, int, int]:
    """Specificity tuple: literal chars, static prefix depth/chars, length."""
    p = str(pattern or "")
    static = p.split("*", 1)[0].split("?", 1)[0]
    return (_pattern_specificity(p), static.count("/"), len(static), len(p))


def _load_triggers(ctx: Ctx, cfg: dict) -> list[dict]:
    state_dir = ctx.state_dir
    fp = _memory_corpus_fingerprint(ctx.memory_dir)
    trig_path = state_dir / RECALL_TRIGGERS_FILENAME
    try:
        if trig_path.exists():
            data = json.loads(trig_path.read_text(encoding="utf-8"))
            if (
                isinstance(data, dict)
                and data.get("version") == 1
                and data.get("fingerprint") == fp
                and isinstance(data.get("items"), list)
            ):
                return data["items"]
    except Exception:
        pass
    # Cache is missing/stale (usually first prompt warms it): rebuild lazily.
    try:
        idx = _load_memory_index(ctx.memory_dir, state_dir, cfg)
        return idx.get("triggers") or []
    except Exception:
        return []


def _path_trigger_matches(rel_path: str, triggers: list[dict]) -> list[tuple[dict, str, tuple[int, int, int, int]]]:
    matches: list[tuple[dict, str, tuple[int, int, int, int]]] = []
    seen_slugs: set[str] = set()
    for item in triggers:
        if not isinstance(item, dict) or item.get("auto_recall") is False:
            continue
        if item.get("type") == "feedback":
            continue
        slug = str(item.get("slug") or "")
        best_for_item = None
        for pattern in item.get("paths") or []:
            rx = _glob_regex(pattern)
            if rx is None or not rx.match(rel_path):
                continue
            rank = _pattern_rank(pattern)
            if best_for_item is None or rank > best_for_item[1]:
                best_for_item = (str(pattern), rank)
        if best_for_item is not None and slug not in seen_slugs:
            seen_slugs.add(slug)
            matches.append((item, best_for_item[0], best_for_item[1]))
    matches.sort(key=lambda x: x[2], reverse=True)
    return matches


def _path_trigger(rel_path: str, triggers: list[dict]) -> tuple[dict, str] | None:
    matches = _path_trigger_matches(rel_path, triggers)
    if not matches:
        return None
    item, pattern, _rank = matches[0]
    return item, pattern

def _scan_slices(text: str) -> list[tuple[str, int]]:
    if len(text) <= SCAN_HEAD_CHARS + SCAN_TAIL_CHARS:
        return [(text, 0)]
    return [
        (text[:SCAN_HEAD_CHARS], 0),
        (text[-SCAN_TAIL_CHARS:], len(text) - SCAN_TAIL_CHARS),
    ]


def _is_meta_command(cmd: str) -> bool:
    return bool(META_COMMAND_RE.search(str(cmd or "")))


def _is_harness_denial(text: str) -> bool:
    return bool(HARNESS_DENIAL_RE.search(str(text or "")[:6000]))


def _line_marker(line: str) -> str | None:
    for rx in FAILURE_LINE_PATTERNS:
        m = rx.search(line)
        if m:
            return m.group(0).strip()
    return None


def _leading_marker(line: str) -> str | None:
    s = str(line or "").strip()
    if not s:
        return None
    for rx in LEADING_FAILURE_PATTERNS:
        m = rx.match(s)
        if m:
            return m.group(0).strip()
    return None


def _extract_failure_codes(text: str) -> list[str]:
    text = str(text or "")
    out: list[str] = []
    seen: set[str] = set()

    def add(code: str) -> None:
        code = str(code or "").strip().strip("`'\".,;:()[]{}")
        if not code or len(code) < 3:
            return
        low = code.lower()
        if low in GENERIC_EXCEPTION_NAMES or low in seen:
            return
        seen.add(low)
        out.append(code)

    for m in COMPILER_CODE_RE.finditer(text):
        add(m.group(0))
    for m in EXCEPTION_NAME_RE.finditer(text):
        add(m.group(0).rstrip(":").strip())
    for m in SQLSTATE_RE.finditer(text):
        add(m.group(1) or m.group(0))
    for m in re.finditer(r"\bWinError\s+(\d+)\b", text):
        add("WinError " + m.group(1))
    for m in re.finditer(r"\bcurl:\s*\((\d+)\)", text, re.IGNORECASE):
        add("curl(" + m.group(1) + ")")
    return out


def _strip_heredoc_bodies(s: str) -> str:
    lines = s.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        m = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?", line)
        if m:
            delim = m.group(1)
            i += 1
            while i < len(lines) and lines[i].strip() != delim:
                i += 1
        i += 1
    return "\n".join(out)


def _clean_command(cmd: str) -> str:
    s = _strip_heredoc_bodies(str(cmd or ""))
    env_re = re.compile(
        r"(?m)(?:^|[;&|]\s*)(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*\s*=\s*"
        r"(?:'[^']*'|\"(?:\\.|[^\"])*\"|[^\s;&|]+)\s*(?:;|&&|\|\|)?\s*"
    )
    for _ in range(4):
        s2 = env_re.sub(" ", s)
        if s2 == s:
            break
        s = s2
    s = re.sub(r"\[[^\[\]]{200,}\]", " ", s)
    return " ".join(s.split())


def _command_script_paths(clean_cmd: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    rx = re.compile(
        r"(?:[A-Za-z0-9_.\-]+(?:[/\\][A-Za-z0-9_.\-]+)+\.(?:py|csproj|slnx|sln|ps1|sh|js|ts|json|ya?ml|cs|md))\b"
        r"|\b[A-Za-z0-9_.\-]+\.(?:py|csproj|slnx|sln|ps1|sh)\b"
    )
    for m in rx.finditer(clean_cmd):
        p = m.group(0).replace("\\", "/").lstrip("./")
        low = p.lower()
        if len(p) >= 4 and low not in seen:
            seen.add(low)
            out.append(p)
    return out[:6]


def _failure_entities(clean_cmd: str, error_sig: str, error_line: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    generic_files = {
        "program.cs", "main.cs", "startup.cs", "app.cs", "index.js", "index.ts",
        "package.json", "readme.md", "test.cs", "tests.cs", "globalusings.cs",
        "agents.md", "claude.md", ".gitignore", "gitignore",
    }
    generic_ids = {
        "clientapi", "adminapi", "taskinspector", "signalprocessor", "supportdb",
        "monitoring", "filldata", "datatranslation", "unitdevicestorage", "apibase",
        "debuger", "licenseapi", "migrator", "scheduler", "signalreprocessor",
        "dereference", "traceback", "exception", "build", "failed", "failure",
        "system", "service", "services", "windows", "microsoft", "powershell",
    }

    def add(raw: str, path_like: bool = False) -> None:
        val = str(raw or "").strip().strip("`'\".,;:()[]{}<>").replace("\\", "/")
        if len(val) < 4:
            return
        low = val.lower()
        if low in seen or low in generic_ids:
            return
        if low in generic_files:
            return
        if low.endswith((".csproj", ".sln", ".slnx")):
            return
        if re.fullmatch(r"[A-Z]{1,5}\d{2,6}", val):
            return
        seen.add(low)
        out.append(low)

    ext_rx = re.compile(
        r"(?:[A-Za-z0-9_.\-]+(?:[/\\][A-Za-z0-9_.\-]+)*\.(?:py|csproj|slnx|sln|ps1|sh|js|ts|json|ya?ml|cs|md))\b"
    )
    text = " ".join([str(clean_cmd or ""), str(error_sig or ""), str(error_line or "")])
    for m in ext_rx.finditer(text):
        val = m.group(0).replace("\\", "/").lstrip("./")
        add(val, path_like=True)
        if "/" in val:
            add(val.rsplit("/", 1)[-1], path_like=True)
    # Module name is the distinguishing entity for missing-module errors
    # (ModuleNotFoundError: No module named 'requests' must not match a 'voxdata' note).
    for m in re.finditer(r"No module named\s+['\"]?([A-Za-z0-9_][A-Za-z0-9_.-]*)", text):
        mod = m.group(1).rstrip(".")
        add(mod)
        if "." in mod:
            add(mod.split(".", 1)[0])
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9_]{7,}\b", str(clean_cmd or "")):
        add(m.group(0))
    return out[:24]


def _entry_has_failure_code(entry: dict, codes: list[str]) -> bool:
    if not codes:
        return False
    head = " ".join([
        str(entry.get("name") or ""),
        str(entry.get("description") or ""),
        " ".join(str(x) for x in (entry.get("failure_codes") or [])),
    ]).lower()
    if any(c.lower() in head for c in codes):
        return True
    body = str(entry.get("body") or "")
    err_ctx = re.compile(r"error|exception|fail|traceback|sqlstate|winerror|ошиб|код ошиб", re.IGNORECASE)
    for line in body.splitlines():
        if not err_ctx.search(line):
            continue
        low = line.lower()
        if any(c.lower() in low for c in codes):
            return True
    return False


def _entry_has_failure_entity(entry: dict, entities: list[str]) -> bool:
    if not entities:
        return False
    text = " ".join([
        str(entry.get("name") or ""),
        str(entry.get("description") or ""),
        " ".join(str(x) for x in (entry.get("failure_triggers") or [])),
        str(entry.get("body") or ""),
    ]).replace("\\", "/").lower()
    return any(e in text for e in entities)


def _failure_info(cmd: str, response_text: str, is_error=None) -> dict | None:
    """Classify a shell failure and return query/signature/diagnostics."""
    text = response_text or ""
    if not text.strip():
        return None
    if _is_meta_command(cmd):
        return None
    if _is_harness_denial(text):
        return None
    stripped = text.lstrip()
    if stripped.startswith("<persisted-output>") and not bool(is_error):
        return None

    lines_orig = text.splitlines()
    nonempty = [ln for ln in lines_orig if ln.strip()]
    marker_line = ""
    leading_match = ""
    marker_match = ""
    for ln in nonempty[:3]:
        lm = _leading_marker(ln)
        if lm:
            leading_match = lm
            marker_line = ln
            break

    if leading_match:
        confidence = "hard"
        marker_match = leading_match
    elif bool(is_error):
        for sl, _off in _scan_slices(text):
            for ln in sl.splitlines():
                mm = _line_marker(ln)
                if mm:
                    marker_match = mm
                    marker_line = ln
                    break
            if marker_match:
                break
        if not marker_match:
            return None
        confidence = "hard"
    else:
        # Piped tail -N can hide the Traceback header and Exit code while the
        # pipeline exit code is 0; accept only a clear truncated Python
        # traceback (>=2 frame lines and a final *Error/*Exception line).
        for sl, _off in _scan_slices(text):
            sl_lines = [ln for ln in sl.splitlines() if ln.strip()]
            frames = sum(1 for ln in sl_lines if TRACEBACK_FRAME_RE.match(ln))
            if frames < 2 or not sl_lines:
                continue
            final_line = sl_lines[-1]
            if TRACEBACK_FINAL_EXC_RE.match(final_line):
                marker_match = _line_marker(final_line) or final_line.strip()
                marker_line = final_line
                break
        if not marker_match:
            return None
        confidence = "hard"

    marker = marker_match or (_line_marker(marker_line) or "")
    err_line = clip(sanitize_context_text(marker_line.strip(), 220), 220)
    candidates_for_codes = [err_line]
    markers: list[str] = []
    if marker:
        markers.append(marker)
    for sl, _off in _scan_slices(text):
        for ln in sl.splitlines():
            if len(markers) >= 3:
                break
            mm = _line_marker(ln)
            if mm and all(mm.lower().rstrip(":") != v.lower().rstrip(":") for v in markers):
                markers.append(mm)
        if len(markers) >= 3:
            break
    codes = _extract_failure_codes("\n".join([err_line] + markers + candidates_for_codes))
    parts: list[str] = []

    def add_part(part: str) -> None:
        part = str(part or "").strip(" ;")
        if not part:
            return
        norm = part.lower().rstrip(":")
        for existing in parts:
            exn = existing.lower().rstrip(":")
            if norm == exn or norm in exn or exn in norm:
                return
        parts.append(part)

    for m in markers:
        add_part(m)
    for c in codes:
        add_part(c)
    if err_line:
        add_part(err_line)
    err_sig = "; ".join(parts)
    if not err_sig:
        return None
    err_sig = clip(sanitize_context_text(err_sig, 240), 240)

    clean_cmd = _clean_command(cmd)
    script_paths = _command_script_paths(clean_cmd)
    entities = _failure_entities(clean_cmd, err_sig, err_line)
    missing_module = ""
    mm_mod = re.search(r"No module named\s+['\"]?([A-Za-z0-9_][A-Za-z0-9_.-]*)", text)
    if mm_mod:
        missing_module = mm_mod.group(1).rstrip(".").lower()
        mod_root = missing_module.split(".", 1)[0]
        if mod_root and mod_root not in entities:
            entities.append(mod_root)
    query_parts = [clip(sanitize_context_text(clean_cmd, 400), 400)]
    if script_paths:
        query_parts.append(" ".join(script_paths))
    if missing_module:
        query_parts.append(missing_module)
    query_parts.append(err_sig)
    query = clip(sanitize_context_text(" ".join(x for x in query_parts if x), 700), 700)
    marker_offset = text.find(marker_line[:60]) if marker_line else -1
    return {
        "confidence": confidence,
        "is_error": is_error,
        "marker": marker,
        "marker_line": err_line,
        "marker_offset": marker_offset,
        "error_signature": err_sig,
        "query": query,
        "clean_command": clean_cmd,
        "script_paths": script_paths,
        "entities": entities,
        "codes": codes,
        "missing_module": missing_module,
        "full_signature": query,
    }


def _detect_failure(cmd: str, response_text: str, is_error=None) -> tuple[str, str] | None:
    """Backward-compatible wrapper: return (query_signature, error_signature)."""
    info = _failure_info(cmd, response_text, is_error=is_error)
    if not info:
        return None
    return info["query"], info["error_signature"]


def _failure_match_ok(entry: dict, error_sig: str, command: str = "",
                      error_line: str = "", info: dict | None = None) -> bool:
    """Failure hit gate: explicit/meta flag, exact code fast-path, rare-entity fallback."""
    slug = str(entry.get("slug") or "")
    if slug in META_FAILURE_SLUGS or entry.get("failure_recall") is False:
        return False
    err_text = " ".join([str(error_sig or ""), str(error_line or "")])
    # Missing-module errors are identified by the missing module name, not by
    # the generic exception class or by unrelated files in the command line.
    mod_name = str((info or {}).get("missing_module") or "")
    if not mod_name:
        mm = re.search(r"No module named\s+['\"]?([A-Za-z0-9_][A-Za-z0-9_.-]*)", err_text)
        if mm:
            mod_name = mm.group(1)
    if mod_name:
        mod_root = mod_name.split(".", 1)[0].lower()
        text = " ".join([
            str(entry.get("name") or ""),
            str(entry.get("description") or ""),
            " ".join(str(x) for x in (entry.get("failure_triggers") or [])),
            str(entry.get("body") or ""),
        ]).replace("\\", "/").lower()
        return mod_root in text
    codes = _extract_failure_codes(err_text)
    if codes and _entry_has_failure_code(entry, codes):
        return True
    if info is not None:
        entities = list(info.get("entities") or [])
    else:
        entities = _failure_entities(_clean_command(command), error_sig, error_line)
    if _entry_has_failure_entity(entry, entities):
        return True
    explicit_codes = [str(x) for x in (entry.get("failure_codes") or []) if str(x).strip()]
    if explicit_codes and codes:
        hay = err_text.lower()
        if any(c.lower() in hay for c in explicit_codes):
            return True
    return False


def _sort_failure_entries(entries: list[dict], error_sig: str,
                          error_line: str, info: dict | None) -> list[dict]:
    """Prefer notes that explicitly declare the failure code over generic entity matches."""
    codes = _extract_failure_codes(" ".join([str(error_sig or ""), str(error_line or "")]))
    if not codes or not entries:
        return entries
    code_lows = {c.lower() for c in codes}
    command = str((info or {}).get("command") or "").lower()

    def rank(entry: dict) -> tuple[int, int, float]:
        explicit = any(
            str(c).lower() in code_lows
            for c in (entry.get("failure_codes") or [])
        ) or any(
            str(t).lower() in command
            for t in (entry.get("failure_triggers") or [])
        )
        body_code = _entry_has_failure_code(entry, codes)
        return (
            0 if explicit else 1,
            0 if body_code else 1,
            -float(entry.get("_score") or 0.0),
        )

    return sorted(entries, key=rank)


def _entry_from_trigger(item: dict, rel_path: str) -> dict:
    entry = {
        "slug": item.get("slug", ""),
        "name": item.get("name", item.get("slug", "")),
        "description": item.get("description", ""),
        "type": item.get("type", "project"),
        "path": Path(item["path"]) if item.get("path") else None,
        "mtime": 0,
        "mtime_ns": int(item.get("mtime_ns") or 0),
        "paths": list(item.get("paths") or []),
        "triggers": list(item.get("triggers") or []),
        "_score": 0.0,
        "_matched": 0,
        "_identifiers": False,
        "body": "",
        "related": [],
        "scope": item.get("scope", "project"),
        "trigger_pattern": rel_path,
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


def _turn_counters(state: dict, turn: int) -> dict:
    act = state.get("action") if isinstance(state.get("action"), dict) else {}
    state["action"] = act
    if int(act.get("turn_key", -1)) != int(turn):
        act["turn_key"] = int(turn)
        act["turn_count"] = 0
    return act


def _action_allowed(state: dict, turn: int, cfg: dict, out_chars: int, now_ts: float) -> bool:
    act = _turn_counters(state, turn)
    cooldown = float(cfg.get("action_recall_cooldown_seconds", 60))
    if int(act.get("last_turn", -1)) == int(turn):
        last_ts = float(act.get("last_ts") or 0)
        if cooldown > 0 and last_ts and (now_ts - last_ts) < cooldown:
            return False
    max_turn = int(cfg.get("action_recall_max_per_turn", 2))
    if int(act.get("turn_count") or 0) >= max_turn:
        return False
    max_session = int(cfg.get("action_recall_max_per_session", 8))
    if int(act.get("session_count") or 0) >= max_session:
        return False
    max_chars = int(cfg.get("action_recall_session_chars", 4000))
    if int(act.get("session_chars") or 0) + out_chars > max_chars:
        return False
    return True


def _commit_action(state: dict, turn: int, out_chars: int, now_ts: float, included, shadow: bool) -> None:
    act = _turn_counters(state, turn)
    act["turn_count"] = int(act.get("turn_count") or 0) + 1
    act["session_count"] = int(act.get("session_count") or 0) + 1
    act["session_chars"] = int(act.get("session_chars") or 0) + int(out_chars)
    act["last_ts"] = now_ts
    act["last_turn"] = int(turn)
    if shadow:
        act["shadow_count"] = int(act.get("shadow_count") or 0) + 1
    for kind, entry in included:
        recall_mark_seen(state, kind, entry, "action")


def _failure_priority(info: dict) -> tuple[int, int, int]:
    return (
        1 if info.get("confidence") == "hard" else 0,
        len(info.get("codes") or []),
        len(str(info.get("error_signature") or "")),
    )


def main() -> int:
    event = read_event()
    ctx = None
    try:
        t0 = time.perf_counter()
        if event.get("agent_id") or event.get("agent_type"):
            return 0
        ctx = Ctx(event)
        cfg = ctx.config
        mode = str(cfg.get("action_recall_mode", "on")).strip().lower()
        if mode in ("off", "0", "false", "no", "disabled"):
            return 0
        if not recall_state_enabled(ctx):
            return 0
        calls = event.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            return 0

        cwd = str(event.get("cwd") or ctx.cwd or ctx.project_root)
        project_root = ctx.project_root
        triggers: list[dict] | None = None
        path_candidate: tuple[dict, str, str, str, tuple[int, int, int, int]] | None = None  # item, pattern, rel, tool, rank
        failure_candidate: dict | None = None  # info dict

        read_triggers_enabled = bool(cfg.get("action_recall_read_triggers", True))
        failure_enabled = bool(cfg.get("action_recall_failure_recall", True))

        for call in calls:
            if not isinstance(call, dict):
                continue
            tool = str(call.get("tool_name") or "")
            inp = call.get("tool_input") if isinstance(call.get("tool_input"), dict) else {}
            if tool in SHELL_TOOLS and failure_enabled:
                resp = call.get("tool_response")
                resp_text = _response_text(resp)
                cmd = str(inp.get("command") or "")
                is_err = call.get("is_error")
                if is_err is None:
                    is_err = _response_is_error(resp)
                info = _failure_info(cmd, resp_text, is_error=is_err)
                if info:
                    cand = {**info, "tool": tool, "command": cmd}
                    if failure_candidate is None or _failure_priority(cand) > _failure_priority(failure_candidate):
                        failure_candidate = cand
                continue
            if tool not in FILE_TOOLS or not read_triggers_enabled:
                continue
            raw_path = inp.get("file_path") or inp.get("path") or inp.get("notebook_path") or ""
            rel = _normalize_rel_path(str(raw_path), cwd, project_root)
            if not rel:
                continue
            abs_path = None
            try:
                abs_path = (project_root / rel).resolve()
            except Exception:
                pass
            if _is_excluded_file(rel, abs_path, ctx):
                continue
            if triggers is None:
                triggers = _load_triggers(ctx, cfg)
            matches = _path_trigger_matches(rel, triggers)
            if matches:
                match_item, match_pattern, match_rank = matches[0]
                if path_candidate is None or match_rank > path_candidate[4]:
                    path_candidate = (match_item, match_pattern, rel, tool, match_rank)

        selected: list[dict] = []
        trigger_kind = ""
        trigger_reason = ""
        action_query = ""
        tool_name = ""
        if failure_candidate is not None and (
            failure_candidate.get("confidence") == "hard" or path_candidate is None
        ):
            trigger_kind = "failure"
            tool_name = failure_candidate["tool"]
            action_query = failure_candidate["query"]
            trigger_reason = "failed command " + clip(
                failure_candidate.get("marker") or failure_candidate["error_signature"], 160
            )
        elif path_candidate is not None:
            item, pattern, rel, path_tool, _spec = path_candidate
            trigger_kind = "path"
            action_query = " ".join([
                Path(rel).name,
                Path(rel).stem,
                str(item.get("name") or ""),
            ])
            tool_name = path_tool
            selected = [_entry_from_trigger(item, rel)]
            trigger_reason = f"path match {clip(pattern, 120)}"

        if trigger_kind == "failure":
            mem = rank_memory_entries(
                action_query, ctx.memory_dir, cfg=cfg, limit=16,
                min_score=float(cfg.get("action_recall_min_score", 8.0)),
                keep_ratio=0.0,
                state_dir=ctx.state_dir,
            )
            err_sig = failure_candidate.get("error_signature", "") if failure_candidate else ""
            err_line = str(failure_candidate.get("marker_line") or "") if failure_candidate else ""
            selected = [
                m for m in mem
                if not m.get("error") and _failure_match_ok(
                    m, err_sig,
                    command=str(failure_candidate.get("command") or "") if failure_candidate else "",
                    error_line=err_line,
                    info=failure_candidate,
                )
            ]
            # Prefer notes that explicitly declare the failure code over generic
            # entity matches (e.g. ConnectionRefusedError -> rider fallback note).
            selected = _sort_failure_entries(selected, err_sig, err_line, failure_candidate)
        if not selected and trigger_kind != "path":
            return 0

        state = load_recall_state(ctx)
        turn = int(state.get("turn", 0))
        now_ts = time.time()

        # Dedup/novelty and failure signature dedup.
        filtered: list[dict] = []
        for entry in selected:
            slug = str(entry.get("slug") or "")
            mtime_ns = int(entry.get("mtime_ns") or 0)
            if recall_seen_recent(state, "memory", slug, mtime_ns, cfg, action=True):
                continue
            filtered.append(entry)
        selected = filtered
        if trigger_kind == "failure" and selected:
            sig_key = hashlib.sha1(action_query.lower().encode("utf-8", errors="replace")).hexdigest()[:16]
            sigs = state.get("action_sigs") if isinstance(state.get("action_sigs"), dict) else {}
            state["action_sigs"] = sigs
            if sig_key in sigs:
                return 0
        else:
            sig_key = ""

        if not selected:
            return 0
        limit = max(1, int(cfg.get("action_recall_limit", 1)))
        selected = selected[:limit]

        skill_limit = max(0, int(cfg.get("action_recall_skill_limit", 0)))
        skills: list[dict] = []
        if skill_limit and action_query:
            cand = rank_skill_entries(
                action_query, ctx.project_root, cfg=cfg, limit=skill_limit + 2,
                state_dir=ctx.state_dir,
            )
            skills = [
                s for s in cand
                if not recall_seen_recent(state, "skill", s["slug"], 0, cfg, action=True)
            ][:skill_limit]

        max_chars = int(cfg.get("action_recall_max_chars", 800))
        excerpt_chars = int(cfg.get("action_recall_excerpt_chars", 280))
        header = (
            f"{ACTION_RECALL_MARKER} (trigger: {trigger_reason}; "
            "context only, apply only if relevant):"
        )
        included: list[tuple[str, dict]] = []
        recall = format_recall(
            selected, skills, max_chars=max_chars, query=action_query,
            included=included, excerpt_chars=excerpt_chars, header=header,
            include_paths=True,
        )
        if not recall or not included:
            return 0
        if not _action_allowed(state, turn, cfg, len(recall), now_ts):
            return 0

        shadow = mode == "shadow"
        if trigger_kind == "failure":
            sigs[sig_key] = now_ts
            # bound signature history
            if len(sigs) > 100:
                for k in list(sigs.keys())[:-100]:
                    sigs.pop(k, None)
        _commit_action(state, turn, len(recall), now_ts, included, shadow)
        save_recall_state(ctx, state)

        if cfg.get("recall_feedback_enabled", True) and ctx.transcript_path:
            try:
                log_recall_event(
                    ctx, str(state.get("last_prompt") or ""), included,
                    source="action", trigger=trigger_kind, tool=tool_name,
                    action_query=action_query, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    shadow=shadow, rendered_text=recall if not shadow else None, turn=turn,
                )
            except Exception as exc:
                ctx.log(f"action_recall feedback log error: {exc!r}")
        if shadow:
            return 0
        out = {
            "hookSpecificOutput": {
                "hookEventName": "PostToolBatch",
                "additionalContext": recall,
            }
        }
        notice = format_recall_notice(included, prefix=f"action ({trigger_kind}): ")
        if notice:
            out["systemMessage"] = notice
        sys.stdout.write(json.dumps(out, ensure_ascii=True))
    except Exception as exc:
        log_hook_error(event, "action_recall", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
