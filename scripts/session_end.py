#!/usr/bin/env python3
"""SessionEnd hook: spawn a detached background extraction of durable facts."""
import json
import os
import subprocess
import sys
from pathlib import Path

from memory_core import Ctx, analyze_transcript

SCRIPTS_DIR = Path(__file__).resolve().parent


def read_event() -> dict:
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def main() -> int:
    event = read_event()
    try:
        ctx = Ctx(event)
        cfg = ctx.config
        if not cfg.get("extract_enabled", True):
            return 0
        if not ctx.transcript_path or not ctx.transcript_path.exists():
            return 0

        state = ctx.load_state()
        if state.get("extract_spawned"):
            return 0

        stats, digest = analyze_transcript(ctx.transcript_path)
        if stats["assistant_turns"] < 2 or len(digest.strip()) < 300:
            return 0

        state["extract_spawned"] = True
        ctx.save_state(state)
        ctx.log(f"session_end: spawning extractor model={cfg.get('extract_model')} stats={stats}")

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
            str(SCRIPTS_DIR / "reflect_bg.py"),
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
    except Exception as exc:
        try:
            Ctx(event).log(f"session_end error: {exc!r}")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
