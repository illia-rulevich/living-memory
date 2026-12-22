"""Integration tests: run the real hook scripts as subprocesses with synthetic hook events."""
from __future__ import annotations

import json
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import memory_core as mc
from conftest import PLUGIN_ROOT, SCRIPTS, assistant_msg, tool_result_msg, user_msg, wait_for

LORA_DESC = "LoRA rank collapse — rank-1 truncation reproduces the failure; direction and norm matter"
LORA_BODY = "Diagnostics: the adapter uses ~1.3 of 16 directions. Lowering LoRA rank does not fix it."


def seed_memories(env):
    env.add_memory("lora-rank-collapse", LORA_DESC, LORA_BODY)
    env.add_memory("gpu-busy-check", "Check nvidia-smi before running GPU jobs",
                   "The GPU is often busy; verify with nvidia-smi before launching training.")
    env.add_memory("telemetry-export", "Telemetry export writes parquet files nightly",
                   "Nightly telemetry export writes parquet snapshots to /var/telemetry.")
    env.add_memory("style-tone", "Use informal Russian colleague tone", "Talk like a colleague.", mtype="feedback")


def substantive_transcript(env, extra_assistant_writes: list[dict] | None = None):
    entries = []
    for i in range(6):
        if i < 3:
            entries.append(user_msg(f"prompt {i}: please continue with step {i}"))
        tools = [
            {"name": "Bash", "input": {"command": f"echo step{i}a"}},
            {"name": "Read", "input": {"file_path": str(env.project / "src" / "main.py")}},
        ]
        if i == 0 and extra_assistant_writes:
            tools += extra_assistant_writes
        entries.append(assistant_msg(f"Working on step {i}. " + ("lorem ipsum " * 20), tools))
    env.write_transcript(entries)


# ---------------------------------------------------------------------------
# SessionStart

def test_session_start_injects_protocol_feedback_and_candidates(env):
    seed_memories(env)
    cand_dir = env.memory_dir / ".candidates" / "skills"
    cand_dir.mkdir(parents=True)
    (cand_dir / "deploy-skill.md").write_text(
        "---\nname: deploy-skill\ndescription: When to deploy the service\n---\n\nSteps\n", encoding="utf-8")
    out = env.hook_json("session_start.py", env.event(source="startup", hook_event_name="SessionStart"))
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert out["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert "Memory protocol (living-memory)" in ctx
    assert "informal Russian colleague tone" in ctx          # feedback is standing context
    assert "LoRA rank collapse" not in ctx                  # regular memories are not injected here
    assert "deploy-skill" in ctx


def test_session_start_respects_budget(env):
    env.add_memory("big-feedback", "x" * 1900, "body", mtype="feedback")
    env.project_config({"feedback_max_chars": 400, "session_start_max_chars": 700})
    out = env.hook_json("session_start.py", env.event(source="startup"))
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert len(ctx) <= 700
    assert "Memory protocol (living-memory)" in ctx


# ---------------------------------------------------------------------------
# UserPromptSubmit

def test_user_prompt_submit_recalls_and_logs(env):
    seed_memories(env)
    out = env.hook_json("user_prompt_submit.py", env.event(prompt="почему lora rank collapse не лечится?"))
    assert out["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "lora-rank-collapse" in out["hookSpecificOutput"]["additionalContext"]
    assert "memory: lora-rank-collapse" in out.get("systemMessage", "")
    assert f"Full note: {env.memory_dir / 'lora-rank-collapse.md'}" in out["hookSpecificOutput"]["additionalContext"]
    recs = env.feedback_records()
    assert len(recs) == 1
    assert recs[0]["event"] == "recall" and recs[0]["source"] == "prompt"
    assert recs[0]["hits"][0]["slug"] == "lora-rank-collapse"


def test_user_prompt_submit_dedups_repeat_within_window(env):
    seed_memories(env)
    first = env.hook_json("user_prompt_submit.py", env.event(prompt="почему lora rank collapse не лечится?"))
    assert first
    second = env.hook_json("user_prompt_submit.py", env.event(prompt="почему lora rank collapse не лечится?"))
    assert second == {}  # already shown recently; hook stays silent
    recs = env.feedback_records()
    assert len(recs) == 2
    assert recs[1]["hits"] == []  # zero-hit prompt still logged
    state = env.recall_state()
    assert state["turn"] == 2


def test_user_prompt_submit_skips_slash_commands_and_silent_when_no_hit(env):
    seed_memories(env)
    assert env.run_hook("user_prompt_submit.py", env.event(prompt="/living-memory:dream")).stdout.strip() == ""
    assert env.feedback_records() == []
    out = env.hook_json("user_prompt_submit.py", env.event(prompt="привет, как дела?"))
    assert out == {}
    recs = env.feedback_records()
    assert len(recs) == 1 and recs[0]["hits"] == []


def test_user_prompt_submit_never_recalls_feedback_memory(env):
    env.add_memory("style-tone", "Use informal Russian colleague tone", "Talk like a colleague.", mtype="feedback")
    out = env.hook_json("user_prompt_submit.py", env.event(prompt="informal Russian colleague tone please"))
    assert out == {}


# ---------------------------------------------------------------------------
# PostToolUse

def test_post_tool_use_commits_memory_write_and_nudges(env):
    env.project_config({"first_nudge_after": 2, "nudge_every": 2, "max_nudges": 1})
    mem_file = env.memory_dir / "fresh-note.md"
    env.memory_dir.mkdir(parents=True, exist_ok=True)
    mem_file.write_text("---\nname: fresh-note\ndescription: d\n---\nbody\n", encoding="utf-8")
    out1 = env.hook_json("post_tool_use.py", env.event(tool_name="Write", tool_input={"file_path": str(mem_file)}))
    assert out1 == {}
    assert (env.memory_dir / ".git").exists()
    log = subprocess.run(["git", "-C", str(env.memory_dir), "log", "--oneline"], capture_output=True, text=True, encoding="utf-8").stdout
    assert "fresh-note.md" in log
    state = json.loads((env.state_dir / f"{env.session_id}.json").read_text(encoding="utf-8"))
    assert state["tool_calls"] == 1 and state["memory_writes"] == 1

    out2 = env.hook_json("post_tool_use.py", env.event(tool_name="Bash", tool_input={"command": "ls"}))
    assert "Memory check (living-memory)" in out2["hookSpecificOutput"]["additionalContext"]
    out3 = env.hook_json("post_tool_use.py", env.event(tool_name="Bash", tool_input={"command": "ls"}))
    assert out3 == {}  # max_nudges=1 reached


# ---------------------------------------------------------------------------
# PostToolBatch (action_recall.py)

def _path_trigger_env(env):
    env.add_memory("orders-service-note", "OrderService retry logic uses exponential backoff with max 5 attempts",
                   "Details about OrderService retry policy.", extra_fm="paths: [src/orders/OrderService.cs]")
    env.add_memory("billing-note", "Billing invoice totals round half-up before VAT",
                   "Details about invoice rounding in BillingCalculator.", extra_fm="paths: [src/billing/**]")
    f = env.project / "src" / "orders" / "OrderService.cs"
    f.parent.mkdir(parents=True)
    f.write_text("class OrderService {}", encoding="utf-8")
    return f


def _batch_event(env, tool_name, tool_input, tool_response=None, is_error=None):
    call = {"tool_name": tool_name, "tool_input": tool_input}
    if tool_response is not None:
        call["tool_response"] = tool_response
    if is_error is not None:
        call["is_error"] = is_error
    return env.event(hook_event_name="PostToolBatch", tool_calls=[call])


def test_action_recall_path_trigger_injects_and_logs(env):
    f = _path_trigger_env(env)
    out = env.hook_json("action_recall.py", _batch_event(env, "Read", {"file_path": str(f)}))
    assert out["hookSpecificOutput"]["hookEventName"] == "PostToolBatch"
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "Project memory related to this action" in ctx
    assert "orders-service-note" in ctx
    recs = env.feedback_records()
    assert recs[-1]["source"] == "action" and recs[-1]["trigger"] == "path"
    assert recs[-1]["tool"] == "Read"
    assert recs[-1]["hits"][0]["slug"] == "orders-service-note"


def test_action_recall_ignores_docs_and_dedups(env):
    f = _path_trigger_env(env)
    doc = env.project / "src" / "README.md"
    doc.write_text("# docs", encoding="utf-8")
    assert env.run_hook("action_recall.py", _batch_event(env, "Read", {"file_path": str(doc)})).stdout.strip() == ""
    assert env.feedback_records() == []
    first = env.hook_json("action_recall.py", _batch_event(env, "Read", {"file_path": str(f)}))
    assert first
    env.project_config({"action_recall_cooldown_seconds": 0})
    second = env.hook_json("action_recall.py", _batch_event(env, "Edit", {"file_path": str(f)}))
    assert second == {}  # already shown in this session


def test_action_recall_shadow_mode_logs_without_injecting(env):
    f = _path_trigger_env(env)
    env.project_config({"action_recall_mode": "shadow"})
    p = env.run_hook("action_recall.py", _batch_event(env, "Read", {"file_path": str(f)}))
    assert p.returncode == 0 and p.stdout.strip() == ""
    recs = env.feedback_records()
    assert len(recs) == 1 and recs[0].get("shadow") is True
    assert recs[0]["hits"][0]["slug"] == "orders-service-note"


def test_action_recall_failure_lane(env):
    env.add_memory("build-cs0234", "Build error CS0234 — missing package reference in App.csproj",
                   "When dotnet build fails with error CS0234: add the missing PackageReference to src/App.csproj.")
    env.project_config({"action_recall_min_score": 1.0})
    err = ("error CS0234: The type or namespace name 'Foo' does not exist in the namespace 'Bar' "
           "(are you missing an assembly reference?) [src/App.csproj]")
    out = env.hook_json("action_recall.py", _batch_event(
        env, "Bash", {"command": "dotnet build src/App.csproj"}, tool_response={"stdout": "", "stderr": err},
        is_error=True))
    assert "build-cs0234" in out["hookSpecificOutput"]["additionalContext"]
    recs = env.feedback_records()
    assert recs[-1]["source"] == "action" and recs[-1]["trigger"] == "failure"


def test_action_recall_failure_lane_ignores_harness_denial(env):
    env.add_memory("build-cs0234", "Build error CS0234 — missing package reference", "error CS0234 fix")
    ev = _batch_event(env, "Bash", {"command": "dotnet build"},
                      tool_response="Permission for this action was denied by the auto mode classifier\nExit code 1",
                      is_error=True)
    assert env.run_hook("action_recall.py", ev).stdout.strip() == ""


def test_action_recall_skips_subagent_events(env):
    f = _path_trigger_env(env)
    ev = _batch_event(env, "Read", {"file_path": str(f)})
    ev["agent_id"] = "sub-1"
    assert env.run_hook("action_recall.py", ev).stdout.strip() == ""


# ---------------------------------------------------------------------------
# Stop

def test_stop_blocks_when_substantive_without_writes(env):
    substantive_transcript(env)
    env.project_config({"stop_block_on_review": True})
    out = env.hook_json("stop.py", env.event(stop_hook_active=False))
    assert out["decision"] == "block"
    assert "admission gate" in out["reason"].lower()
    state = json.loads((env.state_dir / f"{env.session_id}.json").read_text(encoding="utf-8"))
    assert state["reflections_count"] == 1
    # same transcript -> no delta -> no second block
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)) == {}
    # stop_hook_active after our own block advances baseline and allows stop
    assert env.hook_json("stop.py", env.event(stop_hook_active=True)) == {}


def test_stop_allows_when_memory_written(env):
    substantive_transcript(env, extra_assistant_writes=[
        {"name": "Write", "input": {"file_path": str(env.memory_dir / "learned.md")}},
    ])
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)) == {}


def test_stop_ignores_trivial_session(env):
    env.write_transcript([user_msg("hi"), assistant_msg("hello")])
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)) == {}


def test_stop_disabled_by_config(env):
    substantive_transcript(env)
    env.project_config({"stop_reflect_enabled": False})
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)) == {}


# ---------------------------------------------------------------------------
# SessionEnd -> reflect_bg (fake claude CLI)

def _extraction_transcript(env):
    recall_text = (
        "Relevant project memory recalled for this prompt (use if useful, do not mention unless relevant):\n"
        "- [project] lora-rank-collapse: LoRA rank collapse\n"
        "  excerpt about rank"
    )
    entries = [
        user_msg("почему lora rank collapse не лечится? добавь заметку про новую диагностику"),
        {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [recall_text]}},
        assistant_msg("Смотрю заметку про lora rank collapse и запускаю диагностику. " * 6, [
            {"name": "Bash", "input": {"command": "python scripts/diag.py"}},
        ]),
        assistant_msg("Диагностика показала: DoRA не помогает, направление важнее ранга. " * 5, [
            {"name": "Read", "input": {"file_path": str(env.project / "src" / "main.py")}},
        ]),
        assistant_msg("Записал выводы. " * 10),
    ]
    env.write_transcript(entries)


def test_session_end_spawns_extractor_and_applies_results(env, fake_claude):
    env.add_memory("lora-rank-collapse", LORA_DESC, LORA_BODY)
    _extraction_transcript(env)
    fake_claude.set_result({
        "memories": [{
            "slug": "dora-does-not-fix", "title": "DoRA does not fix rank collapse",
            "type": "project", "description": "DoRA keeps effective rank ~1.2",
            "body": "DoRA with magnitude on its own lr keeps effective rank 1.19 -> 1.24.",
        }],
        "skills": [{
            "slug": "rank-diag-skill", "description": "When diagnosing LoRA rank collapse",
            "content": "---\nname: rank-diag-skill\ndescription: When diagnosing LoRA rank collapse\n---\n\n# Steps\n",
        }],
        "recall_feedback": [{
            "event": 1, "kind": "memory", "ref": "lora-rank-collapse", "outcome": "used",
            "evidence": "assistant says смотрю заметку про lora rank collapse", "suggestion": "",
        }],
    })
    p = env.run_hook("session_end.py", env.event(hook_event_name="SessionEnd", reason="exit"),
                     extra_env=fake_claude.env_extra())
    assert p.returncode == 0, p.stderr
    ok = wait_for(lambda: (env.memory_dir / "dora-does-not-fix.md").exists()
                  and "dora-does-not-fix" in (env.state_dir / "reflected_sessions.json").read_text(encoding="utf-8")
                  if (env.state_dir / "reflected_sessions.json").exists() else False, timeout=20)
    assert ok, (env.state_dir / "living-memory.log").read_text(encoding="utf-8") if (env.state_dir / "living-memory.log").exists() else "no log"
    assert (env.memory_dir / ".candidates" / "skills" / "rank-diag-skill.md").exists()
    assert "(dora-does-not-fix.md)" in (env.memory_dir / "MEMORY.md").read_text(encoding="utf-8")
    recs = env.feedback_records()
    assert any(r.get("event") == "judgement" and r.get("slug") == "lora-rank-collapse" and r.get("outcome") == "used"
               for r in recs)
    ledger = json.loads((env.state_dir / "reflected_sessions.json").read_text(encoding="utf-8"))
    entry = next(iter(ledger.values()))
    assert entry["status"] == "ok"
    prompt = fake_claude.log_file.read_text(encoding="utf-8")
    assert "memory extraction worker" in prompt
    assert "Recall usefulness assessment" in prompt
    # second SessionEnd for the same session must not spawn again
    env.run_hook("session_end.py", env.event(hook_event_name="SessionEnd", reason="exit"),
                 extra_env=fake_claude.env_extra())
    assert fake_claude.log_file.read_text(encoding="utf-8").count("<<<CALL>>>") == 1


def test_session_end_skips_when_extract_disabled(env, fake_claude):
    _extraction_transcript(env)
    env.project_config({"extract_enabled": False})
    fake_claude.set_result({"memories": [], "skills": []})
    env.run_hook("session_end.py", env.event(hook_event_name="SessionEnd"), extra_env=fake_claude.env_extra())
    assert not fake_claude.log_file.exists()


# ---------------------------------------------------------------------------
# CLI helpers: dream_sessions, recall_feedback_report, search_sessions

def test_dream_sessions_processes_unprocessed_and_skips_then(env, fake_claude):
    slug = mc.slugify_project(str(env.project))
    proj = env.home / ".claude" / "projects" / slug
    (proj / "memory").mkdir(parents=True)
    transcript = proj / "sess-42.jsonl"
    entries = [
        user_msg("настрой yunona пайплайн и проверь диагностику"),
        assistant_msg("Запускаю пайплайн. " * 12, [{"name": "Bash", "input": {"command": "ls"}}]),
        assistant_msg("Пайплайн работает, факты собраны. " * 10, [{"name": "Read", "input": {"file_path": "a.py"}}]),
        assistant_msg("Готово. " * 15),
    ]
    transcript.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
    fake_claude.set_result({
        "memories": [{"slug": "dream-fact", "title": "Dream fact", "type": "project",
                      "description": "Extracted during dream", "body": "Body of dream fact."}],
        "skills": [],
        "recall_feedback": [],
    })
    extra = dict(fake_claude.env_extra(), CLAUDE_PROJECT_DIR=str(env.project))
    extra.pop("CLAUDE_PROJECT_DIR")
    p = subprocess.run([sys.executable, str(SCRIPTS / "dream_sessions.py"), "--cwd", str(env.project), "--all"],
                       capture_output=True, text=True, encoding="utf-8", env=env.env(extra), timeout=60)
    assert p.returncode == 0, p.stderr
    assert "Processed 1/1" in p.stdout, p.stdout + p.stderr
    assert (proj / "memory" / "dream-fact.md").exists()
    p2 = subprocess.run([sys.executable, str(SCRIPTS / "dream_sessions.py"), "--cwd", str(env.project), "--all"],
                        capture_output=True, text=True, encoding="utf-8", env=env.env(extra), timeout=60)
    assert "No unprocessed sessions found" in p2.stdout


def test_recall_feedback_report(env):
    slug = mc.slugify_project(str(env.project))
    state_dir = env.home / ".claude" / "projects" / slug / ".living-memory-state"
    state_dir.mkdir(parents=True)
    recs = [
        {"ts": "2026-12-19T10:00:00", "session": "s1", "event": "recall", "source": "prompt", "trigger": "prompt",
         "query": "lora rank", "hits": [{"kind": "memory", "slug": "lora-note", "type": "project", "score": 12.0, "rank": 1}], "top_score": 12.0},
        {"ts": "2026-12-19T10:01:00", "session": "s1", "event": "recall", "source": "prompt", "trigger": "prompt",
         "query": "совсем другой вопрос про отсутствующую тему", "hits": [], "top_score": 0.0},
        {"ts": "2026-12-19T10:02:00", "session": "s1", "event": "judgement", "source": "prompt", "kind": "memory",
         "slug": "lora-note", "outcome": "misleading", "evidence": "стало неактуально", "suggestion": "обновить факт"},
    ]
    (state_dir / "recall-feedback.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    p = subprocess.run([sys.executable, str(SCRIPTS / "recall_feedback_report.py")],
                       capture_output=True, text=True, encoding="utf-8", env=env.env(), cwd=str(env.project), timeout=30)
    assert p.returncode == 0, p.stderr
    assert "recall events=2" in p.stdout
    assert "zero-hit prompts=1" in p.stdout
    assert "lora-note" in p.stdout and "misleading=1" in p.stdout
    assert "стало неактуально" in p.stdout
    assert "совсем другой вопрос" in p.stdout
    pj = subprocess.run([sys.executable, str(SCRIPTS / "recall_feedback_report.py"), "--json"],
                        capture_output=True, text=True, encoding="utf-8", env=env.env(), cwd=str(env.project), timeout=30)
    report = json.loads(pj.stdout)
    assert report["slugs"]["lora-note"]["misleading"] == 1


def test_recall_feedback_report_utility_and_reassess_dedupe(env):
    slug = mc.slugify_project(str(env.project))
    state_dir = env.home / ".claude" / "projects" / slug / ".living-memory-state"
    state_dir.mkdir(parents=True)
    note = env.add_memory("lora-note", "LoRA rank collapse diagnostics", "rank-1 truncation", mtype="project")
    old = env.add_memory("old-note", "Old widgets advice", "Widgets are blue.", mtype="project")
    # lora-note was edited before the recall (fresh); old-note after it (stale)
    os.utime(note, (1766000000, 1766000000))
    os.utime(old, (time.time(), time.time()))
    q1, q2 = "lora rank", "старые виджеты"
    h1 = hashlib.sha256(" ".join(q1.lower().split()).encode()).hexdigest()[:16]
    h2 = hashlib.sha256(" ".join(q2.lower().split()).encode()).hexdigest()[:16]
    fb_recs = [
        {"ts": "2026-12-19T10:00:00", "session": "s1", "event": "recall", "source": "prompt",
         "trigger": "prompt", "query": q1,
         "hits": [{"kind": "memory", "slug": "lora-note", "type": "project", "score": 12.0, "rank": 1}],
         "top_score": 12.0},
        # legacy judgement superseded by the reassessment below
        {"ts": "2026-12-19T10:01:00", "session": "s1", "event": "judgement", "source": "prompt",
         "query": q1, "kind": "memory", "slug": "lora-note", "outcome": "ignored",
         "evidence": "legacy", "suggestion": ""},
        {"ts": "2026-12-19T10:02:00", "session": "s1", "event": "judgement", "source": "prompt",
         "query": q1, "kind": "memory", "slug": "lora-note", "outcome": "used",
         "marginal": "essential", "knowable_without_recall": False, "evidence": "used it",
         "reassess": True},
        {"ts": "2026-12-19T11:00:00", "session": "s2", "event": "recall", "source": "prompt",
         "trigger": "prompt", "query": q2,
         "hits": [{"kind": "memory", "slug": "old-note", "type": "project", "score": 9.0, "rank": 1}],
         "top_score": 9.0},
        {"ts": "2026-12-19T11:01:00", "session": "s2", "event": "judgement", "source": "prompt",
         "query": q2, "kind": "memory", "slug": "old-note", "outcome": "ignored",
         "marginal": "redundant", "knowable_without_recall": True, "evidence": "already known",
         "suggestion": ""},
    ]
    (state_dir / "recall-feedback.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in fb_recs) + "\n", encoding="utf-8")
    inj_recs = [
        {"event": "injection", "ts": "2026-12-19T10:00:00", "session": "s1", "lane": "prompt",
         "trigger": "prompt", "query_hash": h1,
         "hits": [{"kind": "memory", "slug": "lora-note", "chars": 380}],
         "rendered_chars": 400, "injected": True},
        {"event": "injection", "ts": "2026-12-19T11:00:00", "session": "s2", "lane": "prompt",
         "trigger": "prompt", "query_hash": h2,
         "hits": [{"kind": "memory", "slug": "old-note", "chars": 180}],
         "rendered_chars": 200, "injected": True},
    ]
    (state_dir / "recall-injections.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in inj_recs) + "\n", encoding="utf-8")
    cmd = [sys.executable, str(SCRIPTS / "recall_feedback_report.py"),
           "--memory-dir", str(env.memory_dir)]
    pj = subprocess.run(cmd + ["--json"], capture_output=True, text=True, encoding="utf-8",
                        env=env.env(), cwd=str(env.project), timeout=30)
    assert pj.returncode == 0, pj.stderr
    report = json.loads(pj.stdout)
    assert report["judgements"] == 2
    assert report["judgements_fresh"] == 1 and report["judgements_stale"] == 1
    lora = report["slugs"]["lora-note"]
    assert lora["used"] == 1 and lora["ignored"] == 0
    assert lora["marginal"]["essential"] == 1 and lora["marginal_score"] == 1.0
    assert lora["essential_rate"] == 1.0
    assert 0.0 < lora["shrunk_used_rate"] < 1.0
    assert lora["injected_chars"] == 380 and lora["tokens_est"] == 95
    assert lora["tokens_per_used_hit"] == 95.0
    old = report["slugs"]["old-note"]
    assert old["ignored"] == 1 and old["marginal"]["redundant"] == 1 and old["knowable_true"] == 1
    assert old["marginal_score"] == 0.0 and old["essential_rate"] == 0.0
    util = report["utility"]
    assert util["marginal"] == {"essential": 1, "helpful": 0, "redundant": 1, "harmful": 0}
    assert util["marginal_judged"] == 2 and util["used_rate"] == 0.5
    assert util["fresh"]["judgements"] == 1 and util["fresh"]["used"] == 1
    assert util["cost"]["matched_events"] == 2
    assert util["cost"]["injected_chars"] == 600 and util["cost"]["tokens_est"] == 150
    assert util["cost"]["tokens_per_used_hit"] == 150.0
    assert report["by_source"]["prompt"]["judged"] == 2
    pt = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                        env=env.env(), cwd=str(env.project), timeout=30)
    assert pt.returncode == 0, pt.stderr
    assert "Utility proxy:" in pt.stdout and "marginal" in pt.stdout and "tokens/used=" in pt.stdout


def test_recall_reassess_backfills_counterfactual_fields(env, fake_claude):
    recall_text = (
        mc.RECALL_MARKER + " for this prompt:\n"
        "- [project] lora-rank-collapse: LoRA rank collapse\n"
        "  rank-1 truncation reproduces the failure"
    )
    env.write_transcript([
        user_msg("почему lora rank collapse не лечится?"),
        {"type": "attachment", "attachment": {"type": "hook_additional_context", "content": [recall_text]}},
        assistant_msg("Смотрю заметку про lora rank collapse и проверяю диагностику. " * 12,
                      [{"name": "Bash", "input": {"command": "python scripts/diag.py"}}]),
        assistant_msg("Направление важнее ранга, вывод подтверждён. " * 12),
    ])
    env.state_dir.mkdir(parents=True, exist_ok=True)
    fb_recs = [
        {"ts": "2026-12-19T10:00:00", "session": env.session_id, "event": "recall", "source": "prompt",
         "trigger": "prompt", "query": "почему lora rank collapse не лечится?",
         "hits": [{"kind": "memory", "slug": "lora-rank-collapse", "type": "project", "score": 12.0, "rank": 1}],
         "top_score": 12.0},
        {"ts": "2026-12-19T10:01:00", "session": env.session_id, "event": "judgement", "source": "prompt",
         "query": "почему lora rank collapse не лечится?", "kind": "memory", "slug": "lora-rank-collapse",
         "outcome": "used", "evidence": "legacy evidence", "suggestion": ""},
    ]
    (env.state_dir / "recall-feedback.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in fb_recs) + "\n", encoding="utf-8")
    fake_claude.set_result({
        "recall_feedback": [{
            "event": 1, "kind": "memory", "ref": "lora-rank-collapse", "outcome": "used",
            "marginal": "essential", "knowable_without_recall": False,
            "evidence": "assistant relied on the note", "suggestion": "",
        }]
    })
    cmd = [sys.executable, str(SCRIPTS / "recall_reassess.py"),
           "--cwd", str(env.project), "--state-dir", str(env.state_dir), "--sleep", "0"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       env=env.env(fake_claude.env_extra()), timeout=60)
    assert p.returncode == 0, p.stderr
    assert "session=" + env.session_id in p.stdout
    new = [r for r in env.feedback_records() if r.get("event") == "judgement" and r.get("reassess")]
    assert len(new) == 1
    assert new[0]["marginal"] == "essential" and new[0]["knowable_without_recall"] is False
    assert new[0]["outcome"] == "used"
    assert "marginal" in fake_claude.log_file.read_text(encoding="utf-8")
    pj = subprocess.run([sys.executable, str(SCRIPTS / "recall_feedback_report.py"), "--json",
                         "--state-dir", str(env.state_dir), "--memory-dir", str(env.memory_dir)],
                        capture_output=True, text=True, encoding="utf-8",
                        env=env.env(), cwd=str(env.project), timeout=30)
    assert pj.returncode == 0, pj.stderr
    report = json.loads(pj.stdout)
    assert report["judgements"] == 1
    assert report["slugs"]["lora-rank-collapse"]["marginal"]["essential"] == 1
    # second run: nothing left to reassess, no extra model call
    p2 = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                        env=env.env(fake_claude.env_extra()), timeout=60)
    assert p2.returncode == 0, p2.stderr
    assert fake_claude.log_file.read_text(encoding="utf-8").count("<<<CALL>>>") == 1


def test_search_sessions_finds_past_session(env):
    slug = mc.slugify_project(str(env.project))
    proj = env.home / ".claude" / "projects" / slug
    proj.mkdir(parents=True)
    rows = [
        {"type": "user", "message": {"role": "user", "content": "надо починить lora rank collapse в fish speech"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Разбираю диагностику rank collapse."}]}},
    ]
    (proj / "sess-a.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    p = subprocess.run([sys.executable, str(SCRIPTS / "search_sessions.py"), '"rank collapse"'],
                       capture_output=True, text=True, encoding="utf-8", env=env.env(), cwd=str(env.project), timeout=30)
    assert p.returncode == 0, p.stderr
    assert "sess-a" in p.stdout
    assert "rank collapse" in p.stdout


# ---------------------------------------------------------------------------
# global memory + PreCompact

def test_global_memory_flows_through_hooks(env):
    env.add_global_memory("global-style-note", "Use informal Russian colleague tone everywhere",
                          "Be direct and informal in every project.", mtype="feedback")
    env.add_global_memory("global-gateway-note", "OpenCode gateway serves deepseek-v4.1-flash, not Anthropic defaults",
                          "Use deepseek-v4.1-flash via the gateway.")
    seed_memories(env)

    out = env.hook_json("session_start.py", env.event(source="startup"))
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "informal Russian colleague tone everywhere" in ctx
    assert "GLOBAL user feedback" in ctx
    assert "Talk like a colleague" in ctx or "informal Russian colleague tone" in ctx
    assert "Global memory dir" in ctx

    out = env.hook_json("user_prompt_submit.py", env.event(
        prompt="gateway anthropic defaults flash не подходит"))
    prompt_ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "global-gateway-note" in prompt_ctx
    assert "[project·global] global-gateway-note" in prompt_ctx
    rec = env.feedback_records()[-1]
    assert rec["hits"][0]["slug"] == "global-gateway-note" and rec["hits"][0]["scope"] == "global"

    # writing a global memory file is committed by PostToolUse into the global dir git repo
    gfile = env.global_dir / "global-new-note.md"
    gfile.write_text("---\nname: global-new-note\ndescription: d\n---\nbody\n", encoding="utf-8")
    env.hook_json("post_tool_use.py", env.event(tool_name="Write", tool_input={"file_path": str(gfile)}))
    assert (env.global_dir / ".git").exists()
    log = subprocess.run(["git", "-C", str(env.global_dir), "log", "--oneline"], capture_output=True, text=True, encoding="utf-8").stdout
    assert "global-new-note.md" in log


def test_pre_compact_spawns_extractor_once_per_transcript_state(env, fake_claude):
    env.add_memory("lora-rank-collapse", LORA_DESC, LORA_BODY)
    _extraction_transcript(env)
    fake_claude.set_result({
        "memories": [{"slug": "precompact-fact", "title": "Precompact fact", "type": "project",
                      "description": "Extracted before compaction", "body": "Fact saved before compaction."}],
        "skills": [], "recall_feedback": [],
    })
    p = env.run_hook("pre_compact.py", env.event(hook_event_name="PreCompact", trigger="auto"),
                     extra_env=fake_claude.env_extra())
    assert p.returncode == 0 and p.stdout.strip() == ""
    ok = wait_for(lambda: (env.memory_dir / "precompact-fact.md").exists(), timeout=20)
    assert ok, (env.state_dir / "living-memory.log").read_text(encoding="utf-8")
    # the memory file is written before git_commit + ledger update; wait for the extractor to
    # release its per-session lock, otherwise the next spawn would be skipped as "already running"
    ledger = env.state_dir / "reflected_sessions.json"
    assert wait_for(lambda: ledger.exists() and not list(env.state_dir.glob("extract-*.lock")), timeout=20), \
        (env.state_dir / "living-memory.log").read_text(encoding="utf-8")
    assert fake_claude.log_file.read_text(encoding="utf-8").count("<<<CALL>>>") == 1
    state = env.recall_state()  # not the hook state file; read the generic state file instead
    hook_state = json.loads((env.state_dir / f"{env.session_id}.json").read_text(encoding="utf-8"))
    assert hook_state["precompact_extract_size"] == env.transcript.stat().st_size
    # same transcript again -> no second spawn
    env.run_hook("pre_compact.py", env.event(hook_event_name="PreCompact", trigger="manual"),
                 extra_env=fake_claude.env_extra())
    assert fake_claude.log_file.read_text(encoding="utf-8").count("<<<CALL>>>") == 1
    # transcript grew -> spawns again
    env.append_transcript(assistant_msg("Ещё немного работы. " * 10))
    env.run_hook("pre_compact.py", env.event(hook_event_name="PreCompact", trigger="auto"),
                 extra_env=fake_claude.env_extra())
    assert wait_for(lambda: fake_claude.log_file.read_text(encoding="utf-8").count("<<<CALL>>>") == 2, timeout=20)
    # ledger got the processed transcript recorded
    assert wait_for(lambda: (env.state_dir / "reflected_sessions.json").exists(), timeout=20)


def test_pre_compact_skips_when_extract_disabled(env, fake_claude):
    _extraction_transcript(env)
    env.project_config({"extract_enabled": False})
    fake_claude.set_result({"memories": [], "skills": []})
    env.run_hook("pre_compact.py", env.event(hook_event_name="PreCompact", trigger="auto"),
                 extra_env=fake_claude.env_extra())
    assert not fake_claude.log_file.exists()


def single_prompt_work_transcript(env, prompt: str = "implement the feature"):
    entries = [user_msg(prompt)]
    for i in range(6):
        entries.append(assistant_msg(f"Working on step {i}. " + ("lorem ipsum " * 20), [
            {"name": "Bash", "input": {"command": f"echo step{i}a"}},
            {"name": "Read", "input": {"file_path": str(env.project / "src" / "main.py")}},
        ]))
    env.write_transcript(entries)


def test_stop_single_prompt_round_sets_pending_instead_of_blocking(env):
    env.project_config({"stop_block_on_review": False})
    single_prompt_work_transcript(env)
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)) == {}
    state = json.loads((env.state_dir / f"{env.session_id}.json").read_text(encoding="utf-8"))
    assert state.get("pending_reflection")
    assert int(state.get("reflections_count", 0)) == 0
    # next user prompt receives a soft one-shot reminder (no Stop block, no loop)
    submit = env.hook_json("user_prompt_submit.py", env.event(prompt="ок, спасибо", hook_event_name="UserPromptSubmit"))
    ctx = submit["hookSpecificOutput"]["additionalContext"]
    assert "Previous iteration note" in ctx and "strict gate" in ctx and "do not edit memory" in ctx
    state2 = json.loads((env.state_dir / f"{env.session_id}.json").read_text(encoding="utf-8"))
    assert "pending_reflection" not in state2
    assert env.hook_json("user_prompt_submit.py", env.event(prompt="ок, спасибо", hook_event_name="UserPromptSubmit")) == {}


def _review_round_transcript(env):
    entries = [user_msg("implement the feature")]
    for i in range(3):
        entries.append(assistant_msg(f"Working {i}. " + ("lorem ipsum " * 20), [
            {"name": "Bash", "input": {"command": f"echo a{i}"}},
            {"name": "Read", "input": {"file_path": str(env.project / "src" / "main.py")}},
        ]))
    entries.append(user_msg("теперь добавь тесты для этой функции"))
    for i in range(3):
        entries.append(assistant_msg(f"Fixing {i}. " + ("dolor sit " * 20), [
            {"name": "Bash", "input": {"command": f"echo b{i}"}},
            {"name": "Read", "input": {"file_path": str(env.project / "src" / "main.py")}},
        ]))
    env.write_transcript(entries)


def test_stop_plain_review_round_defers_when_review_block_disabled(env):
    env.project_config({"stop_block_on_review": False})
    _review_round_transcript(env)
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)) == {}
    state = json.loads((env.state_dir / f"{env.session_id}.json").read_text(encoding="utf-8"))
    assert state.get("pending_reflection")
    assert int(state.get("reflections_count", 0)) == 0


def test_stop_review_round_blocks_by_default(env):
    _review_round_transcript(env)
    out = env.hook_json("stop.py", env.event(stop_hook_active=False))
    assert out.get("decision") == "block"
    assert "admission gate" in out["reason"].lower()
    assert "Nothing durable to save" in out["reason"]


def test_stop_one_reflection_per_session_by_default(env):
    env.project_config({"max_stop_reflections": 1})
    single_prompt_work_transcript(env)
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)).get("decision") == "block"
    assert env.hook_json("stop.py", env.event(stop_hook_active=True)) == {}
    # even after new work, the per-session cap prevents another block
    single_prompt_work_transcript(env, prompt="second task")
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)) == {}


def test_stop_single_prompt_with_correction_wording_blocks(env):
    single_prompt_work_transcript(env, prompt="Нет, так не делай: у нас принято использовать unittest")
    out = env.hook_json("stop.py", env.event(stop_hook_active=False))
    assert out.get("decision") == "block"


def test_stop_pending_disabled_falls_back_to_block(env):
    single_prompt_work_transcript(env)
    env.project_config({"stop_pending_reminder": False})
    out = env.hook_json("stop.py", env.event(stop_hook_active=False))
    assert out.get("decision") == "block"


def test_stop_allows_when_global_memory_written(env):
    substantive_transcript(env, extra_assistant_writes=[
        {"name": "Write", "input": {"file_path": str(env.global_dir / "global-rule.md")}},
    ])
    assert env.hook_json("stop.py", env.event(stop_hook_active=False)) == {}


def test_extractor_lock_prevents_duplicate_run_and_is_released(env, fake_claude):
    _extraction_transcript(env)
    fake_claude.set_result({
        "memories": [{"slug": "locked-fact", "title": "Locked fact", "type": "project",
                      "description": "Extracted under lock", "body": "Body."}],
        "skills": [], "recall_feedback": [],
    })
    env.state_dir.mkdir(parents=True, exist_ok=True)
    lock = env.state_dir / f"extract-{env.session_id}.lock"
    lock.write_text("12345", encoding="utf-8")
    extra = fake_claude.env_extra()
    cmd = [sys.executable, str(SCRIPTS / "reflect_bg.py"), env.session_id, str(env.transcript), str(env.project)]
    p = env.run_hook("reflect_bg.py", None, extra_env=extra) if False else subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", env=env.env(extra), timeout=30)
    assert p.returncode == 0, p.stderr
    assert not fake_claude.log_file.exists()
    assert not (env.memory_dir / "locked-fact.md").exists()
    lock.unlink()
    p2 = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env.env(extra), timeout=30)
    assert p2.returncode == 0, p2.stderr
    assert (env.memory_dir / "locked-fact.md").exists()
    assert not lock.exists()
