"""Doctor / health report: paths, config drift, feature availability and counters."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from .config import *
from .store import *
from .recall import list_skills


def _read_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    try:
        if not path.exists():
            return out
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    except Exception:
        pass
    return out


def _parse_ts(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value or "")[:19])
    except Exception:
        return None


def _recent(records: list[dict], days: int = 7) -> list[dict]:
    cutoff = datetime.now() - timedelta(days=days)
    return [r for r in records if (_parse_ts(r.get("ts")) or datetime.min) >= cutoff]


def config_drift() -> dict:
    drift: dict = {"missing_in_config": [], "extra_in_config": [], "changed": {}}
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
    except Exception:
        cfg = {}
    for key in sorted(set(DEFAULT_CONFIG) | set(cfg)):
        if key not in cfg:
            drift["missing_in_config"].append(key)
        elif key not in DEFAULT_CONFIG:
            drift["extra_in_config"].append(key)
        elif cfg[key] != DEFAULT_CONFIG[key]:
            drift["changed"][key] = {"config": cfg[key], "default": DEFAULT_CONFIG[key]}
    return drift


def build_doctor_report(project_root: Path, memory_dir: Path, state_dir: Path,
                        cfg: dict | None = None) -> dict:
    cfg = dict(cfg or load_config(project_root))
    memory_dir = Path(memory_dir)
    state_dir = Path(state_dir)
    notes = read_memory_entries(memory_dir)
    by_type: dict[str, int] = {}
    for e in notes:
        by_type[e.get("type", "?")] = by_type.get(e.get("type", "?"), 0) + 1
    try:
        gdir = global_memory_dir()
        global_notes = len(read_memory_entries(gdir)) if gdir.exists() and gdir.resolve() != memory_dir.resolve() else 0
    except Exception:
        gdir = None
        global_notes = 0
    try:
        skills = len(list_skills(project_root))
    except Exception:
        skills = 0
    cand_root = memory_dir / ".candidates"
    candidates = {}
    for name in ("skills", "memory-updates", "feedback"):
        d = cand_root / name
        candidates[name] = len(list(d.glob("*.md"))) if d.exists() else 0

    injections = _read_jsonl(state_dir / RECALL_INJECTIONS_FILENAME)
    fb = _read_jsonl(state_dir / RECALL_FEEDBACK_FILENAME)
    recalls = [r for r in fb if r.get("event") == "recall"]
    judgements = [r for r in fb if r.get("event") == "judgement"]
    outcomes: dict[str, int] = {}
    for j in judgements:
        out = str(j.get("outcome") or "?")
        outcomes[out] = outcomes.get(out, 0) + 1
    zero_hits = [r for r in injections if not (r.get("hits") or [])]
    lanes: dict[str, int] = {}
    triggers: dict[str, int] = {}
    for r in injections:
        lane = str(r.get("lane") or "?")
        lanes[lane] = lanes.get(lane, 0) + 1
        trig = str(r.get("trigger") or lane)
        triggers[trig] = triggers.get(trig, 0) + 1

    ledger = {}
    try:
        lp = state_dir / "reflected_sessions.json"
        if lp.exists():
            ledger = json.loads(lp.read_text(encoding="utf-8"))
    except Exception:
        ledger = {}
    ledger_status: dict[str, int] = {}
    for v in (ledger.values() if isinstance(ledger, dict) else []):
        st = str((v or {}).get("status") or "?") if isinstance(v, dict) else "?"
        ledger_status[st] = ledger_status.get(st, 0) + 1

    events = _read_jsonl(state_dir / EVENTS_FILENAME)
    recent_events = _recent(events, 7)
    err_7d = [e for e in recent_events if not e.get("ok")]
    errors_by_hook: dict[str, int] = {}
    for e in err_7d:
        h = str(e.get("hook") or "?")
        errors_by_hook[h] = errors_by_hook.get(h, 0) + 1
    last_error = None
    for e in reversed(events):
        if not e.get("ok"):
            last_error = {k: e.get(k) for k in ("ts", "hook", "error_class", "message")}
            break

    model_dir = Path(os.environ.get("LIVING_MEMORY_MODEL_DIR") or (Path.home() / ".claude" / "living-memory" / "models"))
    try:
        fastembed_ok = importlib.util.find_spec("fastembed") is not None
    except Exception:
        fastembed_ok = False
    model_cached = bool(model_dir.is_dir() and any(model_dir.iterdir()))
    daemon_status = None
    ddir = daemon_dir()
    for d in (ddir, state_dir):  # shared daemon dir first, then legacy per-project location
        found = False
        for sp in sorted(d.glob("embed-daemon-*.json")) if d.exists() else []:
            try:
                daemon_status = json.loads(sp.read_text(encoding="utf-8"))
                found = True
                break
            except Exception:
                pass
        if found:
            break

    state_bytes = 0
    state_files = 0
    if state_dir.exists():
        for p in state_dir.rglob("*"):
            if p.is_file():
                state_files += 1
                try:
                    state_bytes += p.stat().st_size
                except OSError:
                    pass

    warnings: list[str] = []
    drift = config_drift()
    if drift["changed"] or drift["missing_in_config"] or drift["extra_in_config"]:
        warnings.append(f"config drift vs DEFAULT_CONFIG: {sorted(drift['changed']) + drift['missing_in_config'] + drift['extra_in_config']}")
    if err_7d:
        warnings.append(f"{len(err_7d)} hook error(s) in the last 7 days: {errors_by_hook}")
    try:
        from semantic_recall import http_backend_enabled as _http_enabled
        http_semantic = bool(_http_enabled(cfg))
    except Exception:
        http_semantic = False
    if http_semantic:
        pass  # HTTP embedding backend: fastembed/model cache not required
    elif not fastembed_ok:
        warnings.append("fastembed not importable in this python: semantic recall is inactive")
    elif not model_cached:
        warnings.append("fastembed installed but model cache is empty: semantic recall will download on first use")

    return {
        "python": {"version": sys.version.split()[0], "executable": sys.executable},
        "plugin_dir": str(PLUGIN_DIR),
        "config_path": str(CONFIG_PATH),
        "config_drift": drift,
        "paths": {
            "project_root": str(project_root),
            "memory_dir": str(memory_dir),
            "state_dir": str(state_dir),
            "global_memory_dir": str(gdir) if gdir else None,
        },
        "memory": {"notes": len(notes), "by_type": by_type, "global_notes": global_notes,
                   "skills": skills, "candidates": candidates},
        "recall": {
            "injections_total": len(injections),
            "injections_7d": len(_recent(injections, 7)),
            "zero_hit": len(zero_hits),
            "zero_hit_rate": round(len(zero_hits) / len(injections), 3) if injections else 0.0,
            "lanes": lanes,
            "triggers": triggers,
            "feedback_recalls": len(recalls),
            "judgements": len(judgements),
            "outcomes": outcomes,
        },
        "sessions": {"ledger_entries": len(ledger) if isinstance(ledger, dict) else 0,
                     "statuses": ledger_status},
        "events": {"total": len(events), "errors_7d": len(err_7d), "errors_by_hook": errors_by_hook,
                   "last_error": last_error},
        "state": {"files": state_files, "bytes": state_bytes},
        "semantic": {"fastembed": fastembed_ok, "model_dir": str(model_dir), "model_cached": model_cached,
                     "daemon_status": daemon_status},
        "warnings": warnings,
    }


def format_doctor(report: dict) -> str:
    lines: list[str] = ["living-memory doctor"]
    py = report.get("python", {})
    lines.append(f"python: {py.get('version')} ({py.get('executable')})")
    lines.append(f"plugin: {report.get('plugin_dir')}")
    paths = report.get("paths", {})
    lines.append(f"project: {paths.get('project_root')}")
    lines.append(f"memory:  {paths.get('memory_dir')}")
    lines.append(f"state:   {paths.get('state_dir')} ({report.get('state', {}).get('files', 0)} files, "
                 f"{report.get('state', {}).get('bytes', 0)} bytes)")
    lines.append(f"global:  {paths.get('global_memory_dir')}")
    mem = report.get("memory", {})
    lines.append(f"notes: {mem.get('notes', 0)} {mem.get('by_type', {})}; global {mem.get('global_notes', 0)}; "
                 f"skills {mem.get('skills', 0)}; candidates {mem.get('candidates', {})}")
    rc = report.get("recall", {})
    lines.append(f"injections: {rc.get('injections_total', 0)} total, {rc.get('injections_7d', 0)} last 7d, "
                 f"zero-hit {rc.get('zero_hit', 0)} ({rc.get('zero_hit_rate', 0.0):.0%}); "
                 f"lanes {rc.get('lanes', {})}; triggers {rc.get('triggers', {})}")
    lines.append(f"feedback: {rc.get('feedback_recalls', 0)} recalls, {rc.get('judgements', 0)} judgements "
                 f"{rc.get('outcomes', {})}")
    se = report.get("sessions", {})
    lines.append(f"sessions: {se.get('ledger_entries', 0)} ledger entries {se.get('statuses', {})}")
    ev = report.get("events", {})
    lines.append(f"events: {ev.get('total', 0)} total, {ev.get('errors_7d', 0)} errors in 7d {ev.get('errors_by_hook', {})}")
    if ev.get("last_error"):
        le = ev["last_error"]
        lines.append(f"last error: {le.get('ts')} {le.get('hook')}: {le.get('error_class')} {le.get('message')}")
    sem = report.get("semantic", {})
    lines.append(f"semantic: fastembed={sem.get('fastembed')} cached={sem.get('model_cached')} "
                 f"daemon={'yes' if sem.get('daemon_status') else 'no'}")
    warnings = report.get("warnings") or []
    if warnings:
        lines.append("warnings:")
        lines.extend(f"  - {w}" for w in warnings)
    else:
        lines.append("warnings: none")
    return "\n".join(lines)
