"""Hidden subprocess launch helpers.

On Windows a console child spawned from a process without a console
(pythonw.exe, DETACHED_PROCESS) gets a brand-new visible console window that
flashes for the lifetime of the child. Two rules avoid that everywhere:

1. Every child spawn passes CREATE_NO_WINDOW + SW_HIDE (`hidden_kwargs`).
2. Detached background workers are started with the console python.exe and
   CREATE_NO_WINDOW (not pythonw/DETACHED_PROCESS): the worker gets a hidden
   console that its own children (git, claude, cmd, ...) inherit, so even a
   grandchild spawned without flags cannot open a window.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000


def hidden_kwargs(*, new_process_group: bool = False) -> dict:
    """subprocess kwargs that suppress any console window on Windows."""
    if os.name != "nt":
        return {}
    flags = CREATE_NO_WINDOW
    if new_process_group:
        flags |= CREATE_NEW_PROCESS_GROUP
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 0  # SW_HIDE
    return {"creationflags": flags, "startupinfo": si}


def _console_python() -> str:
    """python.exe rather than pythonw.exe so a detached worker owns a hidden console."""
    exe = sys.executable
    if os.name == "nt":
        p = Path(exe)
        if p.name.lower() == "pythonw.exe":
            sibling = p.with_name("python.exe")
            if sibling.exists():
                return str(sibling)
    return exe


def worker_cmd(script: Path, *args) -> list[str]:
    """Command line for a background worker script (see module docstring)."""
    return [_console_python(), str(script), *[str(a) for a in args]]


def popen_detached(cmd: list[str], *, env: dict | None = None, **overrides):
    """Start a long-lived background worker with no visible console."""
    kwargs = dict(
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    if env is not None:
        kwargs["env"] = env
    kwargs.update(hidden_kwargs(new_process_group=True))
    if os.name != "nt":
        kwargs["start_new_session"] = True
    kwargs.update(overrides)
    return subprocess.Popen(cmd, **kwargs)
