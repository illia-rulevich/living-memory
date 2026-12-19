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

    def __init__(self, root: Path):
        self.root = root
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

    def skills(self) -> list[dict]:
        out = []
        for sk in sorted((self.proj / ".claude" / "skills").glob("*/SKILL.md")):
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

    def run(self, prompt: str, extract: bool = False, timeout: int = DEFAULT_TIMEOUT) -> dict:
        self.freeze()
        cmd = [CLAUDE, "--plugin-dir", str(PLUGIN_ROOT), "-p", prompt,
               "--allowedTools", ALLOWED_TOOLS, "--output-format", "json"]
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
            return {"ok": False, "error": (p.stderr or p.stdout)[-800:], "answer": "", "cost": 0.0}
        sid = result.get("session_id", "")
        transcript = self.projects_dir / f"{sid}.jsonl"
        return {
            "ok": p.returncode == 0,
            "answer": str(result.get("result") or ""),
            "raw": result,
            "session_id": sid,
            "cost": float(result.get("total_cost_usd") or 0.0),
            "turns": int(result.get("num_turns") or 0),
            "transcript": transcript.read_text(encoding="utf-8", errors="replace") if transcript.exists() else "",
            "transcript_path": transcript,
        }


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
}


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LLM-in-the-loop behavioural e2e for living-memory")
    ap.add_argument("--only", default="", help="comma-separated scenario names (default: all)")
    ap.add_argument("--repeat", type=int, default=1, help="runs per scenario")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="per claude call timeout (s)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep temp dirs")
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
                env = LiveEnv(root)
                try:
                    sc["setup"](env)
                    res = env.run(sc["prompt"], extract=bool(sc.get("extract")), timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    res = {"ok": False, "error": "timeout", "answer": "", "cost": 0.0, "transcript": ""}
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
        print(f"\nTOTAL: {total_passed}/{total_checks} checks passed across {len(results)} run(s); "
              f"cost ${total_cost:.3f}")
    return 0 if total_passed == total_checks else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
