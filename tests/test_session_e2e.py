"""End-to-end session simulation driven by the real hooks/hooks.json wiring.

Runs the exact commands Claude Code would run (with ${CLAUDE_PLUGIN_ROOT} resolved),
feeds realistic hook payloads, and maintains a transcript the way Claude Code does.
Only the LLM extractor is stubbed (fake `claude` executable on PATH).
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import PLUGIN_ROOT, assistant_msg, user_msg, wait_for

HOOKS = json.loads((PLUGIN_ROOT / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]


def hook_command(event_name: str) -> list[str]:
    entries = HOOKS[event_name]
    cmd = entries[0]["hooks"][0]["command"]
    root = str(PLUGIN_ROOT).replace("\\", "/") if os.name == "nt" else str(PLUGIN_ROOT)
    resolved = cmd.replace("${CLAUDE_PLUGIN_ROOT}", root)
    parts = shlex.split(resolved, posix=os.name != "nt")
    if os.name == "nt":
        parts = [p.strip('"') for p in parts]
    if parts and parts[0] in ("python3", "python"):
        parts[0] = sys.executable
    return parts


class Session:
    def __init__(self, env, fake_claude):
        self.env = env
        self.fake = fake_claude
        self.transcript_entries: list[dict] = []
        self.env.write_transcript(self.transcript_entries)

    def call_hook(self, event_name: str, **fields) -> dict:
        event = self.env.event(hook_event_name=event_name, **fields)
        p = subprocess.run(
            hook_command(event_name), input=json.dumps(event, ensure_ascii=False),
            capture_output=True, text=True, encoding="utf-8", cwd=str(self.env.project), timeout=30,
            env=self.env.env(self.fake.env_extra()),
        )
        assert p.returncode == 0, f"{event_name} failed: {p.stderr}"
        out = p.stdout.strip()
        return json.loads(out) if out else {}

    def append(self, *entries: dict) -> None:
        self.transcript_entries.extend(entries)
        self.env.write_transcript(self.transcript_entries)

    def user_prompt(self, text: str) -> str:
        self.append(user_msg(text))
        out = self.call_hook("UserPromptSubmit", prompt=text)
        ctx = ""
        if out.get("hookSpecificOutput"):
            ctx = out["hookSpecificOutput"].get("additionalContext", "")
            if ctx:
                self.append({"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [ctx]}})
        return ctx

    def tool_batch(self, calls: list[dict]) -> str:
        out = self.call_hook("PostToolBatch", tool_calls=calls)
        ctx = ""
        if out.get("hookSpecificOutput"):
            ctx = out["hookSpecificOutput"].get("additionalContext", "")
            if ctx:
                self.append({"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [ctx]}})
        return ctx


def test_full_session_flow(env, fake_claude):
    # --- project setup -----------------------------------------------------
    env.add_memory(
        "orders-retry-note", "OrderService retries use exponential backoff (max 5 attempts)",
        "OrderService retry policy lives in src/orders/OrderService.cs. Attempts are capped at 5.",
        extra_fm="paths: [src/orders/OrderService.cs]",
    )
    env.add_memory(
        "build-cs0234", "Build error CS0234 — missing package reference in App.csproj",
        "When dotnet build fails with error CS0234: add the missing PackageReference to src/App.csproj.",
    )
    env.add_memory(
        "lora-rank-collapse", "LoRA rank collapse — rank-1 truncation reproduces the failure",
        "Diagnostics: the adapter uses ~1.3 of 16 directions; lowering rank does not fix it.",
    )
    env.add_memory("style-tone", "Use informal Russian colleague tone", "Be direct.", mtype="feedback")
    env.project_config({"action_recall_cooldown_seconds": 0, "action_recall_min_score": 1.0,
                        "stop_block_on_review": True})
    order_file = env.project / "src" / "orders" / "OrderService.cs"
    order_file.parent.mkdir(parents=True)
    order_file.write_text("class OrderService { /* retry */ }", encoding="utf-8")

    s = Session(env, fake_claude)

    # --- 1. session start --------------------------------------------------
    out = s.call_hook("SessionStart", source="startup")
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "Memory protocol (living-memory)" in ctx
    assert "informal Russian colleague tone" in ctx

    # --- 2. first prompt: prompt recall -------------------------------------
    ctx = s.user_prompt("почему lora rank collapse не лечится?")
    assert "lora-rank-collapse" in ctx

    # --- 3. agent reads OrderService.cs -> path-triggered action recall -----
    s.append(assistant_msg("Читаю сервис заказов.", [
        {"name": "Read", "input": {"file_path": str(order_file)}},
    ]))
    ctx = s.tool_batch([{"tool_name": "Read", "tool_input": {"file_path": str(order_file)},
                         "tool_response": "class OrderService { /* retry */ }"}])
    assert "orders-retry-note" in ctx

    # --- 4. second prompt: failing build -> failure recall ------------------
    ctx = s.user_prompt("собери проект, ошибка какая-то")
    assert "build-cs0234" in ctx or ctx == ""  # build note has no paths; prompt recall may or may not hit
    err = ("error CS0234: The type or namespace name 'Foo' does not exist in the namespace 'Bar' "
           "[src/App.csproj]")
    s.append(assistant_msg("Запускаю сборку.", [
        {"name": "Bash", "input": {"command": "dotnet build src/App.csproj"}},
    ]))
    ctx = s.tool_batch([{"tool_name": "Bash", "tool_input": {"command": "dotnet build src/App.csproj"},
                         "tool_response": {"stdout": "", "stderr": err}, "is_error": True}])
    assert "build-cs0234" in ctx

    # --- 5. more work so the Stop hook considers the iteration substantive --
    for i in range(4):
        s.append(assistant_msg(f"Шаг {i}: проверяю детали. " + "контекст " * 15, [
            {"name": "Bash", "input": {"command": f"echo check-{i}"}},
            {"name": "Read", "input": {"file_path": str(env.project / "src" / "main.py")}},
        ]))
    s.user_prompt("формализуй выводы")  # third user prompt -> transcript updated before Stop

    stop = s.call_hook("Stop", stop_hook_active=False)
    assert stop.get("decision") == "block"

    # --- 6. agent responds to stop by saving a memory, then stops again -----
    new_note = env.memory_dir / "session-learning.md"
    new_note.write_text("---\nname: session-learning\ndescription: Learned during session\n---\nBody.\n",
                        encoding="utf-8")
    s.append(assistant_msg("Сохраняю заметку.", [
        {"name": "Write", "input": {"file_path": str(new_note)}},
    ]))
    # PostToolUse hook commits memory writes (matcher includes Write)
    post = s.call_hook("PostToolUse", tool_name="Write", tool_input={"file_path": str(new_note)})
    assert post == {}
    git_log = subprocess.run(["git", "-C", str(env.memory_dir), "log", "--oneline"],
                             capture_output=True, text=True, encoding="utf-8").stdout
    assert "session-learning.md" in git_log
    stop2 = s.call_hook("Stop", stop_hook_active=False)
    assert stop2 == {}

    # --- 7. session end: extractor writes a new memory from the transcript --
    fake_claude.set_result({
        "memories": [{"slug": "auto-extracted", "title": "Auto extracted", "type": "project",
                      "description": "Extracted at session end", "body": "Fact from session end."}],
        "skills": [],
        "recall_feedback": [
            {"event": 1, "kind": "memory", "ref": "lora-rank-collapse", "outcome": "used",
             "evidence": "assistant worked on rank collapse", "suggestion": ""},
            {"event": 2, "kind": "memory", "ref": "orders-retry-note", "outcome": "ignored",
             "evidence": "", "suggestion": ""},
            {"event": 3, "kind": "memory", "ref": "build-cs0234", "outcome": "used",
             "evidence": "used CS0234 fix", "suggestion": ""},
        ],
    })
    out = s.call_hook("SessionEnd", reason="exit")
    assert out == {}
    ok = wait_for(lambda: (env.memory_dir / "auto-extracted.md").exists()
                  and (env.state_dir / "reflected_sessions.json").exists()
                  and '"status": "ok"' in (env.state_dir / "reflected_sessions.json").read_text(encoding="utf-8"),
                  timeout=20)
    assert ok, (env.state_dir / "living-memory.log").read_text(encoding="utf-8")

    # --- 8. check the feedback ledger captured all three recall sources -----
    recs = env.feedback_records()
    sources = [(r.get("event"), r.get("source"), r.get("trigger")) for r in recs if r.get("event") == "recall"]
    assert ("recall", "prompt", "prompt") in sources
    assert ("recall", "action", "path") in sources
    assert ("recall", "action", "failure") in sources
    judgements = [r for r in recs if r.get("event") == "judgement"]
    assert {j["slug"]: j["outcome"] for j in judgements} == {
        "lora-rank-collapse": "used", "orders-retry-note": "ignored", "build-cs0234": "used",
    }


def test_precompact_hook_in_session(env, fake_claude):
    env.add_memory("lora-rank-collapse", "LoRA rank collapse — rank-1 truncation reproduces the failure",
                   "Diagnostics about rank collapse.")
    fake_claude.set_result({
        "memories": [{"slug": "precompact-saved", "title": "Saved before compact", "type": "project",
                      "description": "Saved before compaction", "body": "Fact from before compaction."}],
        "skills": [], "recall_feedback": [],
    })
    s = Session(env, fake_claude)
    s.append(
        user_msg("длинная сессия про lora rank collapse"),
        assistant_msg("Разбираюсь в диагностике rank collapse. " * 8, [{"name": "Bash", "input": {"command": "ls"}}]),
        assistant_msg("Готовлю выводы по адаптеру. " * 8, [{"name": "Read", "input": {"file_path": "a.py"}}]),
    )
    out = s.call_hook("PreCompact", trigger="auto")
    assert out == {}
    assert wait_for(lambda: (env.memory_dir / "precompact-saved.md").exists(), timeout=20)
