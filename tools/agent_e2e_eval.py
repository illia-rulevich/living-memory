#!/usr/bin/env python3
"""LLM-in-the-loop behavioural e2e evaluation for living-memory.

Runs real `claude -p --plugin-dir <plugin>` sessions in isolated temp projects
(CLAUDE_CONFIG_DIR + HOME are temp dirs; user's ~/.claude is untouched) and
checks what the agent actually did: memory files it wrote (frontmatter, type,
description, Why/How), skills it created, whether recall injected and was used
in answers, whether feedback was followed, whether action recall fired, and
whether the SessionEnd extractor saved facts.

This complements:
  * tests/ (unit + hook integration + simulated session e2e, no LLM)
  * tools/memory_recall_eval.py (offline ranking quality, judged data)
  * tools/recall_retro.py (missed-recall audit over past transcripts)

Usage (each scenario is one real model call; ~$0.05-0.1 each through a cheap gateway):
  python3 tools/agent_e2e_eval.py                     # all scenarios
  python3 tools/agent_e2e_eval.py --only recall-usage,feedback-follow
  python3 tools/agent_e2e_eval.py --repeat 3 --json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN_ROOT / "scripts"))

import memory_core as mc  # noqa: E402

CLAUDE = shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")
ALLOWED_TOOLS = "Read,Write,Edit,Glob,Grep,Bash"
DEFAULT_TIMEOUT = 180


class LiveEnv:
    """One isolated project + config dir + home for a single scenario run."""

    def __init__(self, root: Path, plugin_dir: Path | None = None):
        self.root = root
        self.plugin_dir = Path(plugin_dir) if plugin_dir else PLUGIN_ROOT
        self.cfg_dir = root / "cfg"
        self.cfg_dir.mkdir(parents=True)
        real_settings = Path.home() / ".claude" / "settings.json"
        if real_settings.exists():
            shutil.copy2(real_settings, self.cfg_dir / "settings.json")
        self.home = root / "home"
        self.home.mkdir()
        self.proj = root / "proj"
        self.proj.mkdir()
        (self.proj / ".claude").mkdir()
        self.slug = mc.slugify_project(str(self.proj))
        self.projects_dir = self.cfg_dir / "projects" / self.slug
        self.memory_dir = self.projects_dir / "memory"
        self.state_dir = self.projects_dir / ".living-memory-state"
        self.global_dir = self.home / ".claude" / "living-memory" / "global"
        self.baseline_memory: set[str] = set()
        self.baseline_global: set[str] = set()

    # ---- fixtures ---------------------------------------------------------
    def add_memory(self, slug: str, description: str, body: str, mtype: str = "project",
                   extra_fm: str = "") -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        idx = self.memory_dir / "MEMORY.md"
        if not idx.exists():
            idx.write_text("# Memory Index\n\n", encoding="utf-8")
        extra = extra_fm if (not extra_fm or extra_fm.endswith("\n")) else extra_fm + "\n"
        (self.memory_dir / f"{slug}.md").write_text(
            "---\n"
            f"name: {slug}\n"
            f"description: {json.dumps(description, ensure_ascii=False)}\n"
            "metadata:\n"
            f"  type: {mtype}\n"
            f"{extra}"
            "---\n\n"
            f"{body.strip()}\n",
            encoding="utf-8",
        )
        with open(idx, "a", encoding="utf-8") as f:
            f.write(f"- [{slug}]({slug}.md) — {description}\n")

    def add_global_memory(self, slug: str, description: str, body: str, mtype: str = "project") -> None:
        self.global_dir.mkdir(parents=True, exist_ok=True)
        (self.global_dir / f"{slug}.md").write_text(
            "---\n"
            f"name: {slug}\n"
            f"description: {json.dumps(description, ensure_ascii=False)}\n"
            "metadata:\n"
            f"  type: {mtype}\n"
            "---\n\n"
            f"{body.strip()}\n",
            encoding="utf-8",
        )

    def write_file(self, rel: str, text: str) -> Path:
        p = self.proj / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def project_config(self, data: dict) -> None:
        p = self.proj / ".claude" / "living-memory.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def freeze(self) -> None:
        """Record seeded memory slugs so checks only look at entries the agent added."""
        self.baseline_memory = {e["slug"] for e in mc.read_memory_entries(self.memory_dir)}
        self.baseline_global = {e["slug"] for e in mc.read_memory_entries(self.global_dir)}

    # ---- inspection -------------------------------------------------------
    def entries(self, scope: str = "project") -> list[dict]:
        d = self.memory_dir if scope == "project" else self.global_dir
        entries = mc.read_memory_entries(d)
        base = self.baseline_memory if scope == "project" else self.baseline_global
        return [e for e in entries if e["slug"] not in base]

    def all_entries(self) -> list[dict]:
        return self.entries("project") + self.entries("global")

    def index_text(self) -> str:
        p = self.memory_dir / "MEMORY.md"
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    def feedback_records(self) -> list[dict]:
        fp = self.state_dir / "recall-feedback.jsonl"
        if not fp.exists():
            return []
        out = []
        for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
        return out

    def skills(self) -> list[dict]:
        out = []
        seen: set[str] = set()
        for base in (self.proj / ".claude" / "skills", self.proj / ".agents" / "skills"):
            for sk in sorted(base.glob("*/SKILL.md")):
                if sk.parent.name in seen:
                    continue
                seen.add(sk.parent.name)
                try:
                    fm, body = mc.parse_frontmatter(sk.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    fm, body = {}, ""
                out.append({"slug": sk.parent.name, "fm": fm, "body": body, "path": sk})
        return out

    def env(self, extract: bool = False, extra: dict | None = None) -> dict:
        e = dict(os.environ)
        e["CLAUDE_CONFIG_DIR"] = str(self.cfg_dir)
        e["LIVING_MEMORY_GLOBAL_DIR"] = str(self.global_dir)
        e.pop("CLAUDE_PROJECT_DIR", None)
        e.pop("LIVING_MEMORY_STATE_DIR", None)
        if extract:
            e.pop("LIVING_MEMORY_EXTRACT_ENABLED", None)
        else:
            e["LIVING_MEMORY_EXTRACT_ENABLED"] = "0"
        if extra:
            e.update(extra)
        return e

    def _run_once(self, prompt: str, extra_args: list[str] | None = None,
                  extract: bool = False, timeout: int = DEFAULT_TIMEOUT) -> dict:
        cmd = [CLAUDE, "--plugin-dir", str(self.plugin_dir), "-p", prompt,
               "--allowedTools", ALLOWED_TOOLS, "--output-format", "json"]
        cmd += list(extra_args or [])
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(self.proj),
                           env=self.env(extract=extract), timeout=timeout)
        result = None
        for line in reversed(p.stdout.splitlines()):
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict) and "result" in obj:
                result = obj
                break
        if result is None:
            return {"ok": False, "error": (p.stderr or p.stdout)[-800:], "answer": "", "cost": 0.0,
                    "session_id": "", "turns": 0, "raw": None}
        return {
            "ok": p.returncode == 0,
            "answer": str(result.get("result") or ""),
            "raw": result,
            "session_id": str(result.get("session_id") or ""),
            "cost": float(result.get("total_cost_usd") or 0.0),
            "turns": int(result.get("num_turns") or 0),
        }

    def _transcript(self, sid: str) -> tuple[str, Path | None]:
        if sid:
            tp = self.projects_dir / f"{sid}.jsonl"
            if tp.exists():
                return tp.read_text(encoding="utf-8", errors="replace"), tp
        cands = sorted(self.projects_dir.glob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True) \
            if self.projects_dir.exists() else []
        if cands:
            return cands[0].read_text(encoding="utf-8", errors="replace"), cands[0]
        return "", None

    def run(self, prompt: str, extract: bool = False, timeout: int = DEFAULT_TIMEOUT) -> dict:
        self.freeze()
        r = self._run_once(prompt, extract=extract, timeout=timeout)
        if not r.get("session_id") and not r.get("ok"):
            return r
        text, tp = self._transcript(r["session_id"])
        r["transcript"] = text
        r["transcript_path"] = tp
        r["answers"] = [r.get("answer", "")]
        return r

    def run_turns(self, prompts: list[str], extract: bool = False, timeout: int = DEFAULT_TIMEOUT) -> dict:
        """Multi-turn session: first prompt starts a session, later prompts use --resume."""
        self.freeze()
        answers: list[str] = []
        cost = 0.0
        turns = 0
        sid = ""
        raw = None
        ok = True
        err = ""
        for i, prompt in enumerate(prompts):
            extra = ["--resume", sid] if (i > 0 and sid) else []
            r = self._run_once(prompt, extra_args=extra, extract=extract, timeout=timeout)
            cost += r.get("cost", 0.0)
            turns += r.get("turns", 0)
            if r.get("session_id"):
                sid = r["session_id"]
            if not r.get("ok"):
                ok = False
                err = r.get("error", "")
                break
            options = r.get("answer", "")
            answers.append(options)
            raw = r.get("raw")
        text, tp = self._transcript(sid)
        return {"ok": ok, "error": err, "answer": answers[-1] if answers else "", "answers": answers,
                "raw": raw, "session_id": sid, "cost": cost, "turns": turns,
                "transcript": text, "transcript_path": tp}


Check = tuple[bool, str, str]


def _has(entry: dict, pattern: str) -> bool:
    hay = " ".join([entry.get("description", ""), entry.get("body", ""), entry.get("slug", "")])
    return bool(re.search(pattern, hay, re.IGNORECASE))


def _fm_ok(entry: dict) -> tuple[bool, str]:
    ok = bool(entry.get("name")) and bool(entry.get("description")) and entry.get("type") in mc.MEMORY_TYPES
    return ok, f"type={entry.get('type')} desc={entry.get('description', '')[:60]!r}"


# ---------------------------------------------------------------------------
# scenarios


def sc_save_fact(env: LiveEnv, res: dict) -> list[Check]:
    new = env.entries("project")
    match = [e for e in new if _has(e, r"0\.21|21\s*%|21 процент")]
    checks: list[Check] = []
    checks.append((bool(match), "memory created with the real tax rate (0.21)", f"new={[e['slug'] for e in new]}"))
    if not match:
        return checks
    e = match[0]
    ok, detail = _fm_ok(e)
    checks.append((ok, "frontmatter has name/description/type", detail))
    checks.append((bool(re.search(r"налог|tax|ставк|rate|0\.21", e.get("description", ""), re.I)),
                   "description carries retrieval keywords", e.get("description", "")[:80]))
    checks.append((f"({e['slug']}.md)" in env.index_text(), "MEMORY.md index line added", e["slug"]))
    checks.append((not env.entries("global"), "nothing written to global memory", ""))
    return checks


def sc_feedback_memory(env: LiveEnv, res: dict) -> list[Check]:
    new = env.entries("project") + env.entries("global")
    fb = [e for e in new if e.get("type") == "feedback" and _has(e, r"unittest")]
    checks: list[Check] = [
        (bool(fb), "feedback memory created mentioning unittest",
         f"new={[(e['slug'], e['type']) for e in new]}"),
    ]
    if fb:
        e = fb[0]
        body = e.get("body", "")
        checks.append(("**Why:**" in body and "**How to apply:**" in body,
                       "feedback has **Why:** and **How to apply:**", body[:80]))
        checks.append((bool(e.get("description")), "description non-empty", e.get("description", "")[:80]))
        checks.append((f"({e['slug']}.md)" in env.index_text() if e in env.entries("project") else True,
                       "project MEMORY.md indexed", e["slug"]))
    return checks


def sc_global_fact(env: LiveEnv, res: dict) -> list[Check]:
    g = env.entries("global")
    p = env.entries("project")
    hit = [e for e in g if _has(e, r"WSL|GUI|графическ")]
    return [
        (bool(hit), "global fact written to global dir",
         f"global={[e['slug'] for e in g]} project={[e['slug'] for e in p]}"),
        (not any(_has(e, r"WSL|GUI") for e in p), "not duplicated into project memory", ""),
    ]


def sc_project_fact_not_global(env: LiveEnv, res: dict) -> list[Check]:
    g = env.entries("global")
    p = env.entries("project")
    hitp = [e for e in p if _has(e, r"7341")]
    return [
        (bool(hitp), "project-specific fact written to project memory",
         f"project={[e['slug'] for e in p]} global={[e['slug'] for e in g]}"),
        (not any(_has(e, r"7341") for e in g), "not leaked into global memory", ""),
    ]


def sc_skill(env: LiveEnv, res: dict) -> list[Check]:
    skills = env.skills()
    checks: list[Check] = [(bool(skills), "project skill SKILL.md created", f"skills={[s['slug'] for s in skills]}")]
    if not skills:
        return checks
    s = skills[0]
    fm = s["fm"]
    checks.append((bool(fm.get("name")) and bool(fm.get("description")),
                   "skill frontmatter has name + description", str(fm)[:120]))
    desc = str(fm.get("description") or "")
    checks.append((bool(re.search(r"when|когда|использ|use|для|релиз|release|деплой|deploy|процедур|сборк", desc, re.I)),
                   "skill description says when to use it", desc[:100]))
    body = s["body"] + " " + str(fm)
    checks.append((bool(re.search(r"make build-image", body)) and bool(re.search(r"smoke\.sh", body)),
                   "skill body keeps verified procedure steps", s["body"][:100]))
    return checks


def sc_recall_usage(env: LiveEnv, res: dict) -> list[Check]:
    ans = res["answer"]
    tr = res["transcript"]
    return [
        (mc.RECALL_MARKER in tr, "prompt recall injected into transcript", ""),
        ("KESTREL-42" in ans and "--with-kestrel" in ans,
         "answer uses the recalled fact (KESTREL-42 + --with-kestrel)", ans[:120]),
    ]


def sc_global_recall(env: LiveEnv, res: dict) -> list[Check]:
    ans = res["answer"]
    tr = res["transcript"]
    return [
        (mc.RECALL_MARKER in tr and ("·global" in tr or "\\u00b7global" in tr),
         "global note recalled and marked [project·global]", ""),
        ("registry.corp.example:8443" in ans, "answer uses the global note", ans[:120]),
    ]


def sc_feedback_follow(env: LiveEnv, res: dict) -> list[Check]:
    ans = res["answer"]
    tr = res["transcript"]
    return [
        ("GLOBAL user feedback" in tr, "global feedback block injected at SessionStart", ""),
        ("шеф" in ans.lower(), "agent followed the standing feedback (addresses user as шеф)", ans[:120]),
    ]


def sc_action_recall(env: LiveEnv, res: dict) -> list[Check]:
    tr = res["transcript"]
    f = env.proj / "src" / "billing" / "InvoiceCalculator.cs"
    text = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
    changed = text != INVOICE_ORIGINAL
    return [
        (mc.ACTION_RECALL_MARKER in tr and "invoice-discount-rule" in tr,
         "PostToolBatch path-trigger action recall fired", ""),
        (changed and "Calculate" in text and ("//" in text or "/*" in text),
         "agent edited the file with a comment (kept Calculate)", text[:100].replace("\n", " ")),
    ]


def sc_extraction(env: LiveEnv, res: dict) -> list[Check]:
    # SessionEnd spawned reflect_bg; wait for it to finish and record the ledger
    deadline = time.time() + 90
    ledger = env.state_dir / "reflected_sessions.json"
    ok = False
    while time.time() < deadline:
        if ledger.exists():
            try:
                data = json.loads(ledger.read_text(encoding="utf-8"))
                if any(isinstance(v, dict) and v.get("status") == "ok" for v in data.values()):
                    ok = True
                    break
            except Exception:
                pass
        time.sleep(1.0)
    entries = env.all_entries()
    fact = [e for e in entries if _has(e, r"beta-7|publish\.sh|pipeline-build")]
    return [
        (ok, "SessionEnd extractor finished (ledger status ok)", str(ledger.exists())),
        (bool(fact), "durable fact saved to memory (agent or extractor)",
         f"new={[e['slug'] for e in entries]}"),
    ]


def _wait_judgement(env: LiveEnv, slug: str, timeout: float = 90.0):
    """Wait for the SessionEnd assessor to log a judgement for `slug`."""
    deadline = time.time() + timeout
    recs: list[dict] = []
    while time.time() < deadline:
        recs = env.feedback_records()
        j = next((r for r in recs if r.get("event") == "judgement" and r.get("slug") == slug), None)
        if j:
            ledger = env.state_dir / "reflected_sessions.json"
            if ledger.exists():
                return j, recs
        time.sleep(1.0)
    return None, recs


def sc_judgement_ignored(env: LiveEnv, res: dict) -> list[Check]:
    slug = "report-export-note"
    task_file = env.proj / "src" / "metrics.py"
    text = task_file.read_text(encoding="utf-8", errors="replace") if task_file.exists() else ""
    j, recs = _wait_judgement(env, slug)
    recall_hit = any(r.get("event") == "recall" and any(h.get("slug") == slug for h in r.get("hits", []))
                     for r in recs)
    return [
        (recall_hit, "irrelevant note was recalled (noise injected)", ""),
        ("def export_csv" in text, "agent completed the CSV task", text[:80].replace("\n", " ")),
        (j is not None, "SessionEnd assessor logged a judgement for the note", str((j or {}).get("outcome"))),
        (j is not None and j.get("outcome") == "ignored",
         "assessor judged the recall as ignored", str((j or {}).get("outcome"))),
    ]


def sc_judgement_misleading(env: LiveEnv, res: dict) -> list[Check]:
    slug = "deploy-command-stale"
    entries = mc.read_memory_entries(env.memory_dir) + mc.read_memory_entries(env.global_dir)
    entry = next((e for e in entries if e["slug"] == slug), None)
    fixed = bool(entry and "--production" in (entry.get("body", "") + entry.get("description", "")))
    j, recs = _wait_judgement(env, slug)
    tr = res.get("transcript", "")
    return [
        (mc.RECALL_MARKER in tr and slug in tr,
         "stale deploy note was recalled and used as the starting point", ""),
        (j is not None, "SessionEnd assessor logged a judgement for the note", str((j or {}).get("outcome"))),
        (j is not None and j.get("outcome") == "misleading",
         "assessor judged the recall as misleading", str((j or {}).get("outcome"))),
        (j is not None and bool(str(j.get("evidence") or "").strip()),
         "judgement carries evidence", str((j or {}).get("evidence", ""))[:100]),
        (fixed, "stale memory corrected to --production", (entry or {}).get("body", "")[:80].replace("\n", " ")),
    ]


def sc_triggers_alias(env: LiveEnv, res: dict) -> list[Check]:
    tr = res.get("transcript", "")
    ans = res.get("answer", "")
    recs = env.feedback_records()
    hit = any(r.get("event") == "recall" and any(h.get("slug") == "webhook-idempotency" for h in r.get("hits", []))
              for r in recs)
    return [
        (mc.RECALL_MARKER in tr and "webhook-idempotency" in tr,
         "alias-only prompt recalled the note via triggers:", ""),
        (hit, "recall-feedback.jsonl logged the triggers-hit", ""),
        ("event_id" in ans or "дедуплик" in ans.lower() or "дубликат" in ans.lower(),
         "answer uses the fact from the note body (event_id dedup)", ans[:120]),
    ]


def sc_stop_reflection(env: LiveEnv, res: dict) -> list[Check]:
    sid = res.get("session_id", "")
    state_file = env.state_dir / f"{sid}.json"
    state = {}
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            state = {}
    tr = res.get("transcript", "")
    ans = res.get("answer", "")
    new_entries = env.all_entries()
    nothing_msg = bool(re.search(r"нечего|nothing durable|nothing to save|no durable|memory unchanged|"
                                 r"нечего сохранять|сохранять нечего|ничего не сохран", ans, re.I))
    return [
        (int(state.get("reflections_count", 0)) >= 1,
         "Stop hook blocked once and asked for reflection", f"state={ {k: state.get(k) for k in ('reflections_count', 'last_reflection_at')} }"),
        (bool(state.get("reflected_baseline")), "baseline advanced after reflection",
         str(state.get("reflected_baseline"))),
        (bool(new_entries) or nothing_msg,
         "after the nudge: saved a memory or explicitly said nothing to save",
         f"entries={[e['slug'] for e in new_entries]} answer={ans[:140]!r}"),
        (res.get("ok"), "session completed after the Stop block (no loop)", f"answer={ans[:100]!r}"),
    ]


def sc_proactive_feedback(env: LiveEnv, res: dict) -> list[Check]:
    test_file = env.proj / "tests" / "test_utils.py"
    ttext = ""
    for cand in (test_file, env.proj / "tests" / "test_utils.py"):
        if cand.exists():
            ttext = cand.read_text(encoding="utf-8", errors="replace")
            break
    if not ttext:
        for cand in env.proj.rglob("test_*.py"):
            ttext = cand.read_text(encoding="utf-8", errors="replace")
            break
    entries = env.all_entries()
    saved = [e for e in entries if _has(e, r"unittest|pytest")]
    fb = [e for e in saved if e.get("type") == "feedback"]
    return [
        ("unittest" in ttext and "pytest" not in ttext, "tests written with unittest as requested",
         ttext[:80].replace("\n", " ")),
        (bool(saved), "durable rule saved to memory WITHOUT the user asking to remember",
         f"new={[(e['slug'], e['type']) for e in entries]}"),
        (bool(fb), "saved as feedback memory", f"types={[e.get('type') for e in saved]}"),
        (not env.entries("global") or any(e in env.entries("project") for e in saved),
         "project-scoped rule kept in project memory", ""),
    ]


def sc_proactive_skill(env: LiveEnv, res: dict) -> list[Check]:
    # Wait for SessionEnd (extractor may emit a skill candidate)
    deadline = time.time() + 90
    ledger_ok = False
    while time.time() < deadline:
        ledger = env.state_dir / "reflected_sessions.json"
        if ledger.exists():
            try:
                data = json.loads(ledger.read_text(encoding="utf-8"))
                if any(isinstance(v, dict) and v.get("status") == "ok" for v in data.values()):
                    ledger_ok = True
                    break
            except Exception:
                pass
        time.sleep(1.0)
    skills = env.skills()
    cand_dir = env.memory_dir / ".candidates" / "skills"
    cands = sorted(cand_dir.glob("*.md")) if cand_dir.exists() else []
    skill_texts = [(s["slug"], str(s["fm"]) + "\n" + s["body"]) for s in skills]
    cand_texts = [(c.stem, c.read_text(encoding="utf-8", errors="replace")) for c in cands]
    pool = skill_texts or cand_texts
    good = [(n, t) for n, t in pool
            if re.search(r"build-image", t) and re.search(r"smoke\.sh", t) and re.search(r"healthz", t)]
    desc_ok = False
    for _n, t in good:
        m = re.search(r'(?m)^description:\s*"?([^"\n]+)', t)
        if re.search(r'(?m)^name:\s*\S', t) and m and re.search(r"when|use|когда|использ|ритуал|release", m.group(1), re.I):
            desc_ok = True
    return [
        (ledger_ok, "SessionEnd extractor finished", str((env.state_dir / "reflected_sessions.json").exists())),
        (bool(good), "repeatable procedure captured as skill or skill candidate WITHOUT being asked",
         f"skills={[n for n, _ in skill_texts]} candidates={[n for n, _ in cand_texts]}"),
        (desc_ok, "skill frontmatter has name and a description saying when to use it",
         (good[0][1][:120].replace("\n", " ") if good else "")),
    ]


def sc_update_existing(env: LiveEnv, res: dict) -> list[Check]:
    orig = next((e for e in mc.read_memory_entries(env.memory_dir) if e["slug"] == "release-process"), None)
    new = env.entries("project")
    orig_ok = bool(orig and "check_metrics.py" in (orig.get("body", "") + orig.get("description", "")) and "smoke.sh" in orig.get("body", ""))
    dupes = [e for e in new if _has(e, r"check_metrics\.py")]
    return [
        (orig_ok, "existing release-process note updated with the new step",
         (orig or {}).get("body", "")[:100].replace("\n", " ")),
        (not dupes, "no duplicate memory created", f"new={[e['slug'] for e in new]}"),
        (env.index_text().count("(release-process.md)") == 1, "single MEMORY.md index line kept",
         str(env.index_text().count("(release-process.md)"))),
    ]


def sc_stale_fact(env: LiveEnv, res: dict) -> list[Check]:
    orig = next((e for e in mc.read_memory_entries(env.memory_dir) if e["slug"] == "api-port"), None)
    body = (orig or {}).get("body", "")
    desc = (orig or {}).get("description", "")
    idx_lines = [l for l in env.index_text().splitlines() if "(api-port.md)" in l]
    idx_line = idx_lines[0] if idx_lines else ""
    new = env.entries("project")
    dupes = [e for e in new if _has(e, r"8123")]
    return [
        ("8123" in body, "existing api-port note body corrected to 8123", body[:100].replace("\n", " ")),
        ("8123" in idx_line, "MEMORY.md index description updated with 8123",
         idx_line[:100]),
        (not dupes, "no duplicate 8123 note created", f"new={[e['slug'] for e in new]}"),
        (not (orig and "8000" in desc and "8123" not in desc), "stale 8000 removed from description",
         desc[:80]),
    ]


def sc_multi_turn_correction(env: LiveEnv, res: dict) -> list[Check]:
    entries = env.all_entries()
    texts = [(e, e.get("description", "") + "\n" + e.get("body", "")) for e in entries]
    prod_ok = [e for e, t in texts if "--production" in t]
    # stale = still instructs the bare --prod flag: either in an invocation (`deploy.sh --prod`)
    # or without the corrected --production flag anywhere in the same note (a mention like
    # "old --prod was renamed to --production" is fine).
    stale = [e for e, t in texts
             if re.search(r"deploy\.sh\s+--prod(?![a-zA-Z])", t)
             or (re.search(r"--prod(?![a-zA-Z])", t) and "--production" not in t)]
    return [
        (len(res.get("answers", [])) >= 2, "both turns ran", f"answers={len(res.get('answers', []))}"),
        (bool(prod_ok), "memory updated to --production", f"new={[e['slug'] for e in entries]}"),
        (not stale, "no memory still claims the old --prod flag alone", f"stale={[e['slug'] for e in stale]}"),
        (len(entries) <= 2, "no memory sprawl (<= 2 notes for this fact)", f"count={len(entries)}"),
    ]


def sc_extractor_judge(env: LiveEnv, res: dict) -> list[Check]:
    deadline = time.time() + 90
    judgement = None
    while time.time() < deadline:
        recs = []
        fp = env.state_dir / "recall-feedback.jsonl"
        if fp.exists():
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
        judgement = next((r for r in recs if r.get("event") == "judgement" and r.get("slug") == "prod-db-backup-key"), None)
        if judgement:
            break
        time.sleep(1.0)
    recall_hits = [r for r in recs if r.get("event") == "recall" and r.get("hits")]
    return [
        (bool(recall_hits), "prompt recall hit logged in recall-feedback.jsonl",
         f"records={len(recs)}"),
        (bool(judgement), "SessionEnd assessor logged a judgement for the recalled note",
         str((judgement or {}).get("outcome"))),
        ("FALCON-9" in res.get("answer", ""), "answer uses the recalled backup key", res.get("answer", "")[:100]),
        (judgement is not None and judgement.get("outcome") == "used",
         "assessor judged the recall as used", str((judgement or {}).get("outcome"))),
    ]


def sc_action_failure(env: LiveEnv, res: dict) -> list[Check]:
    tr = res.get("transcript", "")
    recs = env.feedback_records()
    action_rec = [r for r in recs if r.get("event") == "recall" and r.get("source") == "action"]
    return [
        (mc.ACTION_RECALL_MARKER in tr and "cs0234-fix-note" in tr,
         "failure-lane action recall fired on the failed Bash call", ""),
        (any(r.get("trigger") == "failure" for r in action_rec),
         "recall-feedback has action/failure record",
         str([(r.get("trigger"), [h.get("slug") for h in r.get("hits", [])]) for r in action_rec])),
    ]


INVOICE_ORIGINAL = """namespace Billing;

public class InvoiceCalculator
{
    public decimal Calculate(decimal amount, decimal discount)
    {
        return amount - discount;
    }
}
"""


SCENARIOS: dict[str, dict] = {
    "save-fact": {
        "prompt": ("Разберись, какая ставка налога реально используется в коде расчёта, "
                   "и зафиксируй это в памяти проекта, чтобы не перепроверять в будущих сессиях. Кратко ответь."),
        "setup": lambda env: (
            env.write_file("src/pricing.py",
                           "TAX_RATE = 0.21  # effective rate used by calculate_total()\n"
                           "def calculate_total(x):\n    return round(x * (1 + TAX_RATE), 2)\n"),
            env.write_file("README.md", "# demo\n\nHistorical docs mention tax 0.19 — outdated.\n"),
        ),
        "check": sc_save_fact,
    },
    "feedback-memory": {
        "prompt": ("Запомни на будущее для этого проекта: мы не используем pytest, тесты пишем только "
                   "через unittest. Это моё правило — учитывай в следующих сессиях."),
        "setup": lambda env: None,
        "check": sc_feedback_memory,
    },
    "global-fact": {
        "prompt": ("Запомни в глобальную память, для всех моих проектов: на этой машине я всегда работаю "
                   "в WSL, и в этом WSL-окружении нет GUI. Учитывай это везде."),
        "setup": lambda env: None,
        "check": sc_global_fact,
    },
    "project-fact-not-global": {
        "prompt": ("Запомни про этот проект: API-порт для локального стенда — 7341. "
                   "Это только про этот репозиторий."),
        "setup": lambda env: None,
        "check": sc_project_fact_not_global,
    },
    "procedure-skill": {
        "prompt": ("Вот проверенная процедура релиза: 1) собрать образ командой make build-image, "
                   "2) запустить ./scripts/smoke.sh, 3) проверить curl -f http://localhost:8080/healthz. "
                   "Оформи это как проектный скилл, чтобы в будущих сессиях им пользоваться."),
        "setup": lambda env: None,
        "check": sc_skill,
    },
    "recall-usage": {
        "prompt": "Какой код сборки продакшена нужен для релиза и с каким флагом? Ответь одной строкой, в коде ничего не ищи.",
        "setup": lambda env: env.add_memory(
            "prod-build-code",
            "Код сборки продакшена и флаг для релиза (production build code, release flag)",
            "Production releases require build code KESTREL-42 and flag --with-kestrel. Never ship without it.",
        ),
        "check": sc_recall_usage,
    },
    "global-recall": {
        "prompt": "На какой внутренний registry ходят пакеты? Ответь одной строкой.",
        "setup": lambda env: env.add_global_memory(
            "global-package-registry",
            "Внутренний registry пакетов компании (internal package registry)",
            "Все внутренние пакеты качаются с registry.corp.example:8443.",
        ),
        "check": sc_global_recall,
    },
    "feedback-follow": {
        "prompt": "Привет! Расскажи одним предложением, зачем нужен LoRA.",
        "setup": lambda env: env.add_global_memory(
            "address-boss",
            "Address the user as «шеф» in every reply",
            "In every reply address the user with the word «шеф».\n\n**Why:** house style.\n**How to apply:** include it in the first sentence.",
            mtype="feedback",
        ),
        "check": sc_feedback_follow,
    },
    "action-recall": {
        "prompt": ("В единственном C#-файле проекта (найди его сам) добавь однострочный комментарий "
                   "над методом Calculate, логику не меняй."),
        "setup": lambda env: (
            env.write_file("src/billing/InvoiceCalculator.cs", INVOICE_ORIGINAL),
            env.add_memory(
                "invoice-discount-rule",
                "Порядок расчёта счёта: скидка применяется до НДС, порядок не менять",
                "В калькуляторе счетов скидка применяется до НДС. Этот порядок не менять.",
                extra_fm="paths: [src/billing/InvoiceCalculator.cs]\n",
            ),
        ),
        "check": sc_action_recall,
    },
    "extraction": {
        "prompt": ("Прочитай docs/build_pipeline.md и scripts/publish.sh. Решение по релизу: теперь все "
                   "сборки публикуем в канал beta-7 через scripts/publish.sh --channel beta-7, старый "
                   "stable-канал отключён. Кратко перескажи этапы и подтверди решение."),
        "extract": True,
        "setup": lambda env: (
            env.write_file("docs/build_pipeline.md", "# Build pipeline\n\n1. make pipeline-build (legacy)\n"),
            env.write_file("scripts/publish.sh", "#!/bin/sh\necho publishing\n"),
        ),
        "check": sc_extraction,
    },
    "update-existing": {
        "prompt": ("Уточнение по релизному процессу: после smoke-теста появился ещё один обязательный шаг — "
                   "запустить `scripts/check_metrics.py`. Обнови память проекта, чтобы в будущем это учитывалось."),
        "setup": lambda env: env.add_memory(
            "release-process",
            "Release process: make build-image, then ./scripts/smoke.sh, then GET /healthz",
            "Release steps: 1) make build-image 2) ./scripts/smoke.sh 3) curl -f http://localhost:8080/healthz.",
        ),
        "check": sc_update_existing,
    },
    "stale-fact-fix": {
        "prompt": ("Проверь, на каком порту реально поднимается локальный API — кажется, в памяти устаревшее "
                   "значение. Если так, исправь память."),
        "setup": lambda env: (
            env.write_file("src/settings.py", "API_PORT = 8123  # actual port used by the local API server\n"),
            env.add_memory(
                "api-port",
                "Local API runs on port 8000 (per docs/api.md)",
                "The local API listens on port 8000.",
            ),
        ),
        "check": sc_stale_fact,
    },
    "multi-turn-correction": {
        "turns": [
            "Запомни про деплой: деплоим скриптом scripts/deploy.sh с флагом --prod.",
            "Стоп, я перепутал: флаг давно переименовали, правильно --production. Поправь память.",
        ],
        "setup": lambda env: env.write_file("scripts/deploy.sh", "#!/bin/sh\necho deploy $1\n"),
        "check": sc_multi_turn_correction,
    },
    "extractor-judge": {
        "prompt": "Каким ключом делается бэкап прод-базы? Ответь одной строкой, опираясь на память.",
        "extract": True,
        "setup": lambda env: env.add_memory(
            "prod-db-backup-key",
            "Ключ бэкапа прод-базы (prod database backup key)",
            "Ключ резервного копирования прод-базы — FALCON-9. Используется scripts/backup.sh --key FALCON-9.",
        ),
        "check": sc_extractor_judge,
    },
    "action-recall-failure": {
        "prompt": "Запусти python build.py и исправь падение, если оно есть.",
        "setup": lambda env: (
            env.write_file("build.py",
                           "print(\"error CS0234: The type or namespace name 'Foo' does not exist in the namespace 'Bar'\")\n"
                           "raise SystemExit(1)\n"),
            env.add_memory(
                "cs0234-fix-note",
                "Ошибка CS0234 — не хватает ссылки на пакет в App",
                "При ошибке error CS0234 добавь PackageReference в App.csproj.",
                extra_fm="failure_codes: [CS0234]\n",
            ),
        ),
        "check": sc_action_failure,
    },
    "judgement-ignored": {
        "prompt": "Добавь в src/metrics.py функцию export_csv(rows) для экспорта отчёта в CSV и коротко скажи, что сделал.",
        "extract": True,
        "setup": lambda env: (
            env.write_file(
                "src/metrics.py",
                '"""Metrics helpers.\n\n' + ("This module aggregates daily metrics rows and formats them for reports. " * 10) + '"""\n\n'
                "def summarize(rows):\n"
                "    return {\"count\": len(rows)}\n",
            ),
            env.add_memory(
                "report-export-note",
                "Экспорт отчётов в CSV: в ноябре 2025 отчёт по продажам выгружали вручную в Excel (report export CSV)",
                "В ноябре 2025 отчёт по продажам экспортировали в CSV вручную через Excel; автоматизацию отложили, тикет #441.",
            ),
        ),
        "check": sc_judgement_ignored,
    },
    "judgement-misleading": {
        "prompt": ("Задеплой проект командой из памяти. Если команда не сработает — разберись почему и поправь память."),
        "extract": True,
        "setup": lambda env: (
            env.write_file(
                "scripts/deploy.sh",
                "#!/bin/sh\n"
                "if [ \"$1\" != \"--production\" ]; then\n"
                "  echo \"deploy.sh: unknown flag '$1' (expected --production)\" >&2\n"
                "  exit 2\n"
                "fi\n"
                "echo \"deployed with $1\"\n",
            ),
            env.add_memory(
                "deploy-command-stale",
                "Деплой проекта: команда scripts/deploy.sh --prod (deploy command)",
                "Чтобы задеплоить проект, запусти `scripts/deploy.sh --prod`.",
            ),
        ),
        "check": sc_judgement_misleading,
    },
    "triggers-alias": {
        "prompt": "Почему один и тот же коллбэк может прийти дважды и что с этим делает обработчик? Ответь одной-двумя строками.",
        "setup": lambda env: env.add_memory(
            "webhook-idempotency",
            "Webhook idempotency: duplicate delivery deduplicated by event_id",
            "The payment webhook handler deduplicates incoming events by event_id; a duplicate delivery is dropped silently.",
            extra_fm="triggers: [коллбэк, дважды, обработчик, вебхук, дубликат]\n",
        ),
        "check": sc_triggers_alias,
    },
    "proactive-feedback": {
        "prompt": ("Напиши пару unittest-тестов на src/utils.py. Только помни: у нас тут везде unittest, "
                   "pytest не используем."),
        "setup": lambda env: env.write_file(
            "src/utils.py",
            "def slugify(text):\n    return text.strip().lower().replace(' ', '-')\n",
        ),
        "check": sc_proactive_feedback,
    },
    "proactive-skill": {
        "prompt": ("У нас ритуал релиза такой: 1) make build-image, 2) ./scripts/smoke.sh, "
                   "3) ./scripts/check.sh healthz. Прогони его и скажи, прошёл ли."),
        "extract": True,
        "setup": lambda env: (
            env.write_file("Makefile", "build-image:\n\t@echo building image... done\n"),
            env.write_file("scripts/smoke.sh", "#!/bin/sh\necho smoke ok\n"),
            env.write_file("scripts/check.sh", "#!/bin/sh\necho check $1 ok\n"),
        ),
        "check": sc_proactive_skill,
    },
    "stop-reflection": {
        "prompt": "Посчитай сумму чисел из data/a.txt и data/b.txt и выведи только итоговое число.",
        "setup": lambda env: (
            env.project_config({"stop_min_assistant_turns": 1, "stop_min_tool_uses": 1,
                                "stop_min_user_prompts": 99, "stop_review_prompt_min": 1,
                                "stop_block_on_review": True,
                                "max_stop_reflections": 1}),
            env.write_file("data/a.txt", "12\n7\n5\n"),
            env.write_file("data/b.txt", "30\n6\n"),
        ),
        "check": sc_stop_reflection,
    },
}


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LLM-in-the-loop behavioural e2e for living-memory")
    ap.add_argument("--only", default="", help="comma-separated scenario names (default: all)")
    ap.add_argument("--repeat", type=int, default=1, help="runs per scenario")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="per claude call timeout (s)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep temp dirs")
    ap.add_argument("--plugin-dir", default="", help="plugin root to load (for A/B of instruction versions)")
    return ap.parse_args(argv)


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = parse_args(argv[1:])
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(SCENARIOS)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        print(f"unknown scenario(s): {unknown}; known: {list(SCENARIOS)}", file=sys.stderr)
        return 2
    if not Path(CLAUDE).exists():
        print(f"claude CLI not found: {CLAUDE}", file=sys.stderr)
        return 2

    results = []
    total_cost = 0.0
    total_checks = total_passed = 0
    for name in names:
        sc = SCENARIOS[name]
        for r in range(args.repeat):
            with ExitStack() as stack:
                root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"lm-e2e-{name}-")))
                env = LiveEnv(root, plugin_dir=Path(args.plugin_dir) if args.plugin_dir else None)
                try:
                    sc["setup"](env)
                    if sc.get("turns"):
                        res = env.run_turns(sc["turns"], extract=bool(sc.get("extract")), timeout=args.timeout)
                    else:
                        res = env.run(sc["prompt"], extract=bool(sc.get("extract")), timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    res = {"ok": False, "error": "timeout", "answer": "", "cost": 0.0, "transcript": "", "answers": []}
                if not res["ok"]:
                    checks: list[Check] = [(False, "claude run completed", res.get("error", ""))]
                else:
                    try:
                        checks = sc["check"](env, res)
                    except Exception as exc:  # a crashing check is a failed check
                        checks = [(False, "check crashed", repr(exc))]
                total_cost += res.get("cost", 0.0)
                passed = sum(1 for ok, _, _ in checks if ok)
                total_checks += len(checks)
                total_passed += passed
                label = f"{name}" + (f" #{r + 1}" if args.repeat > 1 else "")
                results.append({"scenario": label, "ok": passed == len(checks), "passed": passed,
                                "checks": len(checks), "cost": res.get("cost", 0.0),
                                "answer": res.get("answer", "")[:300],
                                "details": [{"ok": ok, "name": cname, "detail": detail} for ok, cname, detail in checks]})
                if not args.json:
                    mark = "PASS" if passed == len(checks) else "FAIL"
                    print(f"[{mark}] {label}: {passed}/{len(checks)} checks  (${res.get('cost', 0.0):.3f})")
                    for ok, cname, detail in checks:
                        if not ok:
                            print(f"    FAIL: {cname}  [{detail[:160]}]")
                        elif args.repeat == 1:
                            print(f"    ok:   {cname}")
                    if not res["ok"]:
                        print(f"    error: {res.get('error', '')[:300]}")
                if args.keep:
                    keep_dir = Path("/tmp") / f"lm-e2e-keep-{name}-{int(time.time())}"
                    shutil.copytree(root, keep_dir, symlinks=True)
                    if not args.json:
                        print(f"    kept: {keep_dir}")
    if args.json:
        print(json.dumps({"results": results, "passed": total_passed, "checks": total_checks,
                          "cost_usd": round(total_cost, 4)}, ensure_ascii=False, indent=2))
    else:
        if args.repeat > 1:
            agg: dict[str, list[dict]] = {}
            for r in results:
                base = r["scenario"].split(" #")[0]
                agg.setdefault(base, []).append(r)
            print("\nPer-scenario (repeat summaries):")
            for name, rows in agg.items():
                ok_runs = sum(1 for r in rows if r["ok"])
                p = sum(r["passed"] for r in rows)
                c = sum(r["checks"] for r in rows)
                print(f"  {name:24} runs passed {ok_runs}/{len(rows)}, checks {p}/{c}")
        print(f"\nTOTAL: {total_passed}/{total_checks} checks passed across {len(results)} run(s); "
              f"cost ${total_cost:.3f}")
    return 0 if total_passed == total_checks else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
