#!/usr/bin/env python3
"""Re-assess historical recall events with the counterfactual assessor (background-friendly).

Reads `<project-state-dir>/recall-feedback.jsonl`, finds sessions with recall hits that
were judged with the legacy schema (or were never judged), replays each session
transcript (recall injections + assistant follow-up) and asks the configured cheap model
for the extended judgement: outcome (used|ignored|misleading), marginal
(essential|helpful|redundant|harmful), knowable_without_recall, evidence, suggestion.

Results are appended as `reassess: true` judgement records; reports and audit use the
latest judgement per (session, source, query, kind, slug), so reassessments supersede
legacy records without rewriting the log.

Usage:
  recall_reassess.py [--cwd PATH] [--state-dir PATH] [--session ID ...] [--force]
                     [--limit N] [--dry-run] [--detach] [--include-current]
                     [--model NAME] [--sleep SEC] [--timeout SEC]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from memory_core import (
    Ctx,
    analyze_transcript,
    apply_recall_feedback,
    clip,
    extract_json,
    extract_recall_events,
)
from reflect_bg import build_reassess_prompt, call_model


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Re-assess historical recall judgements")
    ap.add_argument("--cwd", default=os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    ap.add_argument("--state-dir", default="", help="override state dir (transcripts are its parent)")
    ap.add_argument("--session", action="append", default=[], help="session id (repeatable/comma-separated)")
    ap.add_argument("--force", action="store_true", help="reassess even sessions already judged with the new schema")
    ap.add_argument("--limit", type=int, default=0, help="maximum sessions to process (0 = all)")
    ap.add_argument("--dry-run", action="store_true", help="list target sessions/prompts without calling the model")
    ap.add_argument("--detach", action="store_true", help="spawn the reassessment in a detached background process")
    ap.add_argument("--include-current", action="store_true", help="also process the currently running session")
    ap.add_argument("--model", default="", help="model override (default: config extract_model)")
    ap.add_argument("--sleep", type=float, default=0.5, help="pause between model calls, seconds")
    ap.add_argument("--timeout", type=float, default=240.0, help="per-session model timeout, seconds")
    return ap.parse_args(argv)


def _log(state_dir: Path, message: str) -> str:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        with open(state_dir / "recall-reassess.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
    return line


def _acquire_lock(state_dir: Path) -> Path | None:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock = state_dir / "recall-reassess.lock"
    for _ in range(2):
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, str(os.getpid()).encode("ascii"))
            finally:
                os.close(fd)
            return lock
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 1800:
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            return None
        except OSError:
            return None
    return None


def load_feedback_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return rows
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def select_sessions(rows: list[dict], *, force: bool = False,
                    explicit: list[str] | None = None,
                    skip_sessions: set[str] | None = None) -> list[str]:
    skip = set(skip_sessions or ())
    explicit_ids: list[str] = []
    for item in explicit or []:
        for part in str(item).split(","):
            sid = part.strip()
            if sid and sid != "eval-session" and sid not in explicit_ids:
                explicit_ids.append(sid)
    if explicit_ids:
        return explicit_ids
    hit_sessions: set[str] = set()
    reassessed: set[str] = set()
    has_marginal: set[str] = set()
    has_legacy: set[str] = set()
    for rec in rows:
        sess = str(rec.get("session") or "")
        if not sess or sess == "eval-session" or sess in skip:
            continue
        if rec.get("event") == "recall" and not rec.get("shadow") and rec.get("hits"):
            hit_sessions.add(sess)
        elif rec.get("event") == "judgement":
            if rec.get("reassess"):
                reassessed.add(sess)
            if rec.get("marginal"):
                has_marginal.add(sess)
            else:
                has_legacy.add(sess)
    out: list[str] = []
    for sess in sorted(hit_sessions):
        if not force:
            if sess in reassessed:
                continue
            if sess in has_marginal and sess not in has_legacy:
                continue
        out.append(sess)
    return out


def spawn_detached(args: argparse.Namespace, cwd: Path, state_dir: Path, model: str) -> int:
    python_exe = sys.executable
    if os.name == "nt":
        pyw = Path(sys.executable).with_name("pythonw.exe")
        if pyw.exists():
            python_exe = str(pyw)
    cmd = [
        python_exe, str(Path(__file__).resolve()),
        "--cwd", str(cwd), "--state-dir", str(state_dir),
        "--model", model, "--sleep", str(args.sleep), "--timeout", str(args.timeout),
    ]
    if args.force:
        cmd.append("--force")
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if args.dry_run:
        cmd.append("--dry-run")
    if args.include_current:
        cmd.append("--include-current")
    for sid in args.session or []:
        cmd += ["--session", str(sid)]
    env = dict(os.environ)
    env.pop("CLAUDECODE", None)
    env["LIVING_MEMORY_BG"] = "1"
    env["LIVING_MEMORY_REASSESS_CHILD"] = "1"
    kwargs: dict = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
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
    proc = subprocess.Popen(cmd, **kwargs)
    print(
        f"Started background recall reassessment (pid={proc.pid}); "
        f"log: {state_dir / 'recall-reassess.log'}"
    )
    return 0


def run(args: argparse.Namespace, cwd: Path, state_dir: Path, proj_dir: Path,
        model: str) -> int:
    fb_path = state_dir / "recall-feedback.jsonl"
    if not fb_path.exists():
        print(f"No recall feedback to reassess: {fb_path}")
        return 0
    rows = load_feedback_rows(fb_path)
    skip: set[str] = set()
    current_sid = os.environ.get("CLAUDE_CODE_SESSION_ID", "")
    if current_sid and not args.include_current:
        skip.add(current_sid)
    sessions = select_sessions(rows, force=args.force, explicit=args.session, skip_sessions=skip)
    if args.limit and args.limit > 0:
        sessions = sessions[:args.limit]

    def log(message: str) -> None:
        print(_log(state_dir, message), flush=True)

    summary: dict = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "state_dir": str(state_dir),
        "model": model,
        "dry_run": bool(args.dry_run),
        "sessions": len(sessions),
        "processed": 0,
        "logged": 0,
        "rejected": 0,
        "failed": [],
        "skipped_missing_transcript": [],
        "skipped_small": [],
        "skipped_no_events": [],
        "per_session": [],
    }
    log(f"reassessment start: state_dir={state_dir} sessions={len(sessions)} model={model} dry_run={args.dry_run}")
    for sess in sessions:
        tr = proj_dir / f"{sess}.jsonl"
        if not tr.exists():
            summary["skipped_missing_transcript"].append(sess)
            log(f"skip session={sess}: transcript not found ({tr})")
            continue
        ctx = Ctx(transcript_path=str(tr), cwd=str(cwd), session_id=sess)
        ctx.state_dir = state_dir
        stats, digest = analyze_transcript(tr)
        if stats["assistant_turns"] < 2 or len(digest.strip()) < 300:
            summary["skipped_small"].append(sess)
            log(f"skip session={sess}: too small (turns={stats['assistant_turns']} digest_chars={len(digest.strip())})")
            continue
        events = extract_recall_events(
            tr,
            max_events=int(ctx.config.get("recall_feedback_max_events", 25)),
            state_dir=state_dir, session_id=sess,
        )
        if not events:
            summary["skipped_no_events"].append(sess)
            log(f"skip session={sess}: no recall events extracted")
            continue
        n_recalled = sum(len(e.get("recalled") or []) for e in events)
        if args.dry_run:
            log(f"dry-run session={sess} events={len(events)} recalled={n_recalled}")
            summary["per_session"].append({
                "session": sess, "events": len(events), "recalled": n_recalled, "dry_run": True,
            })
            continue
        prompt = build_reassess_prompt(ctx, digest, events)
        text, err = call_model(model, prompt, timeout=float(args.timeout))
        if text is None:
            summary["failed"].append(sess)
            log(f"FAILED session={sess}: {err}")
            continue
        parsed = extract_json(text)
        items = parsed.get("recall_feedback") if isinstance(parsed, dict) else None
        if not isinstance(items, list):
            summary["failed"].append(sess)
            log(f"FAILED session={sess}: bad JSON (raw={clip(text, 300)!r})")
            continue
        res = apply_recall_feedback(ctx, {"recall_feedback": items}, events, reassess=True)
        logged = int(res.get("logged", 0))
        rejected = int(res.get("rejected", 0))
        summary["processed"] += 1
        summary["logged"] += logged
        summary["rejected"] += rejected
        summary["per_session"].append({
            "session": sess, "events": len(events), "recalled": n_recalled,
            "logged": logged, "rejected": rejected,
            "duplicate": int(res.get("duplicate", 0)),
        })
        log(
            f"session={sess} events={len(events)} recalled={n_recalled} "
            f"logged={logged} rejected={rejected} duplicate={res.get('duplicate', 0)}"
        )
        if args.sleep and args.sleep > 0:
            time.sleep(float(args.sleep))
    summary["finished"] = datetime.now().isoformat(timespec="seconds")
    try:
        tmp = state_dir / f".reassess-summary.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        os.replace(tmp, state_dir / "recall-reassess-summary.json")
    except Exception:
        pass
    log(
        f"done: processed={summary['processed']} logged={summary['logged']} rejected={summary['rejected']} "
        f"failed={len(summary['failed'])} skipped_missing={len(summary['skipped_missing_transcript'])} "
        f"skipped_small={len(summary['skipped_small'])} skipped_no_events={len(summary['skipped_no_events'])}"
    )
    return 0


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = parse_args(argv[1:])
    cwd = Path(args.cwd or os.getcwd()).resolve()
    base_ctx = Ctx(cwd=str(cwd))
    if args.state_dir:
        state_dir = Path(args.state_dir).resolve()
        proj_dir = state_dir.parent
    else:
        state_dir = base_ctx.state_dir
        proj_dir = base_ctx.proj_dir
    model = str(args.model or base_ctx.config.get("extract_model", "haiku"))
    if args.detach and not os.environ.get("LIVING_MEMORY_REASSESS_CHILD"):
        return spawn_detached(args, cwd, state_dir, model)
    lock = _acquire_lock(state_dir)
    if lock is None:
        print(f"Recall reassessment already running for {state_dir}")
        return 0
    try:
        return run(args, cwd, state_dir, proj_dir, model)
    except Exception as exc:
        _log(state_dir, f"fatal error: {exc!r}\n{traceback.format_exc()}")
        return 1
    finally:
        try:
            lock.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
