#!/usr/bin/env python3
"""Retrospective recall audit: find prompts where the agent re-explored knowledge that
memory already holds but did not recall.

For every user prompt in the given transcripts it replays prompt recall offline with
the current memory + config, reads what the agent did next (Read/Edit/Write/Bash/Grep/
Glob in Claude Code transcripts; read/edit/write/eval/search/task in OmO transcripts)
and scores overlaps between exploration targets (file paths, identifiers, query terms,
weighted by inverse document frequency in the memory corpus) and un-recalled memory
notes. High-overlap pairs are reported as missed-recall candidates for curation.

Caveat: memory is the *current* directory, not a snapshot from session time, so a note
extracted after the session may be flagged retroactively.

Examples:
  python3 tools/recall_retro.py --memory-dir ~/.claude/projects/<slug>/memory
  python3 tools/recall_retro.py --memory-dir D --transcripts ~/.omo/agent/sessions/*/*.jsonl
  python3 tools/recall_retro.py --memory-dir D --json --min-score 5
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import memory_core as mc  # noqa: E402
from recall_text import STOPWORDS, tokenize_doc  # noqa: E402

# ---------------------------------------------------------------------------
# exploration extraction

EXPLORATION_KINDS = {
    "file": {"read", "Read", "edit", "Edit", "write", "Write", "multi_edit", "MultiEdit",
             "notebookedit", "NotebookEdit", "create_file"},
    "search": {"grep", "Grep", "glob", "Glob", "search", "codebase_search"},
    "shell": {"bash", "Bash", "shell", "PowerShell", "powershell", "eval", "exec", "run"},
    "web": {"web_search", "WebSearch", "webfetch", "WebFetch"},
    "task": {"task", "Task", "Agent"},
}
SKIP_TOOLS = {
    "todo", "memory", "ask_user_question", "AskUserQuestion", "create_goal", "update_goal",
    "kill_bash", "bash_output", "task_output", "task_send", "tool_search", "lsp_diagnostics",
    "default.onboarding_session_history", "update_plan", "TodoWrite", "Skill",
}

GENERIC_BASENAMES = {
    "main.py", "app.py", "index.py", "index.js", "index.ts", "index.tsx", "package.json",
    "readme.md", "readme.txt", "config.json", "settings.json", "pyproject.toml",
    "requirements.txt", "license", "license.md", ".gitignore", "memory.md", "skill.md",
    "__init__.py", "setup.py", "utils.py", "helpers.py", "test.py", "tests.py", "test_main.py",
    "tsconfig.json", "makefile", "dockerfile", "output.txt", "log.txt",
}

PATH_RE = re.compile(
    r"(?:~|\.{1,2})?/?(?:[A-Za-z0-9_@.+~\-]+/)+[A-Za-z0-9_@.+~\-]*"
    r"|\b[A-Za-z0-9_@~\-]+\.(?:py|pyc|cs|csproj|sln|slnx|js|ts|tsx|jsx|json|jsonl|jsonc|md|txt|"
    r"yaml|yml|toml|cfg|conf|ini|sh|ps1|bat|html|css|sql|xml|csv|tsv|wav|mp3|log|safetensors|"
    r"pt|pth|npy|npz|pkl|onnx|ckpt|bin|lock)\b",
    re.IGNORECASE,
)
EXT_SPLIT_RE = re.compile(r"[\\/]")


def _is_skipped_path(p: str) -> bool:
    low = p.replace("\\", "/").lower()
    if any(seg in low.split("/") for seg in (".git", "node_modules", "__pycache__", ".venv")):
        return True
    if any(x in low for x in ("/.claude/", "/.omo/memory/", "/living-memory/", "/.claude\\")):
        return True
    if low.startswith(("/tmp/", "/dev/", "/proc/", "/sys/")):
        return True
    return False


def extract_paths(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for m in PATH_RE.finditer(str(text or "")):
        p = m.group(0).replace("\\", "/").strip(".,;:()[]{}'\"`")
        if not p or _is_skipped_path(p):
            continue
        norm = p.rstrip("/")
        if "/" not in norm and "." not in norm:
            continue
        if norm.lower() in seen:
            continue
        seen.add(norm.lower())
        out.append(norm)
    return out[:24]


def extract_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for t in tokenize_doc(str(text or "")[:6000]):
        t = t.strip().lower()
        if len(t) < 3 or t.isdigit() or t in STOPWORDS:
            continue
        terms.add(t)
    return terms


def tool_call_to_exploration(name: str, inp) -> dict | None:
    """Classify one tool call as exploration; returns {kind,label,text,paths,terms} or None."""
    if not isinstance(name, str) or not name:
        return None
    inp = inp if isinstance(inp, dict) else {}
    kind = ""
    for k, names in EXPLORATION_KINDS.items():
        if name in names:
            kind = k
            break
    if not kind:
        if name in SKIP_TOOLS:
            return None
        return None
    label = name
    text_extra = ""
    paths: list[str] = []
    if kind == "file":
        raw = str(inp.get("path") or inp.get("file_path") or inp.get("notebook_path") or "")
        if not raw and isinstance(inp.get("edits"), list):
            raw = str((inp["edits"][0] or {}).get("path") or "")
        if raw:
            paths = extract_paths(raw)
            label = f"{name}({raw.replace(chr(92), '/').rsplit('/', 1)[-1][:40]})"
            text_extra = raw
    elif kind == "search":
        pat = str(inp.get("pattern") or inp.get("query") or "")
        pth = str(inp.get("path") or inp.get("path_glob") or "")
        label = f"{name}({pat[:40]})"
        text_extra = f"{pat} {pth}"
        if pth:
            paths = extract_paths(pth)
    elif kind == "shell":
        cmd = str(inp.get("command") or inp.get("code") or "")
        summary = str(inp.get("summary") or inp.get("description") or "")
        label = f"{name}: {(summary or cmd)[:60].replace(chr(10), ' ')}"
        text_extra = cmd + "\n" + summary
        paths = extract_paths(cmd)
    elif kind == "web":
        q = str(inp.get("query") or inp.get("url") or "")
        label = f"{name}({q[:50]})"
        text_extra = q
    elif kind == "task":
        q = str(inp.get("prompt") or inp.get("description") or "")
        label = f"{name}({str(inp.get('description') or '')[:40]})"
        text_extra = q[:1500]
    terms = extract_terms(text_extra + "\n" + " ".join(paths))
    return {"kind": kind, "tool": name, "label": label, "paths": paths, "terms": terms}


# ---------------------------------------------------------------------------
# transcript parsing

def _is_skippable_prompt(text: str) -> bool:
    t = text.strip()
    if len(t) < 8:
        return True
    if t.startswith(("<", "/", "!")):
        return True
    if t.startswith(("http://", "https://", "This session is being continued from")):
        return True
    return False


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                texts.append(str(b.get("text") or ""))
        return "\n".join(x for x in texts if x.strip())
    return ""


def parse_transcript(path: Path) -> tuple[str, list[dict]]:
    """Return (format, turns); turn = {prompt, ts, calls: [exploration dict]}."""
    fmt = "unknown"
    turns: list[dict] = []
    cur: dict | None = None
    try:
        fh = path.open("r", encoding="utf-8", errors="replace")
    except Exception:
        return fmt, turns
    with fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            typ = obj.get("type")
            # ---- OmO (opencode-style) ----
            if typ == "message":
                fmt = "omo"
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                role = msg.get("role")
                content = msg.get("content")
                if role == "user":
                    if obj.get("inputSource") not in (None, "interactive", "user"):
                        continue
                    text = _content_text(content).strip()
                    if not text or _is_skippable_prompt(text):
                        cur = None
                        continue
                    ts = obj.get("timestamp")
                    if isinstance(ts, (int, float)):
                        ts = datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%dT%H:%M:%S")
                    cur = {"prompt": text, "ts": str(ts or ""), "calls": []}
                    turns.append(cur)
                elif role == "assistant" and cur is not None and isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "toolCall":
                            ex = tool_call_to_exploration(str(b.get("name") or ""), b.get("arguments"))
                            if ex:
                                cur["calls"].append(ex)
                continue
            # ---- Claude Code ----
            if typ in ("user", "assistant") and isinstance(obj.get("message"), dict):
                fmt = "claude"
                if obj.get("isSidechain") or obj.get("isMeta"):
                    continue
                msg = obj["message"]
                content = msg.get("content")
                if typ == "user":
                    if obj.get("isCompactSummary"):
                        continue
                    if isinstance(content, list) and any(
                        isinstance(b, dict) and b.get("type") == "tool_result" for b in content
                    ):
                        continue  # tool result, not a human prompt
                    text = _content_text(content).strip()
                    if not text or _is_skippable_prompt(text):
                        cur = None
                        continue
                    cur = {"prompt": text, "ts": str(obj.get("timestamp") or ""), "calls": []}
                    turns.append(cur)
                else:
                    if cur is None:
                        continue
                    blocks = content if isinstance(content, list) else []
                    for b in blocks:
                        if isinstance(b, dict) and b.get("type") == "tool_use":
                            ex = tool_call_to_exploration(str(b.get("name") or ""), b.get("input"))
                            if ex:
                                cur["calls"].append(ex)
    return fmt, turns


def expand_transcript_paths(specs: list[str], memory_dir: Path) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    candidates = specs or [str(memory_dir.resolve().parent / "*.jsonl")]
    for spec in candidates:
        s = Path(spec).expanduser()
        if s.is_dir():
            found = sorted(s.glob("*.jsonl")) + sorted(p for p in s.glob("*/*.jsonl"))
        elif any(ch in str(spec) for ch in "*?["):
            found = sorted(Path("/").glob(str(s).lstrip("/"))) if s.is_absolute() else sorted(Path.cwd().glob(str(s)))
        elif s.exists():
            found = [s]
        else:
            found = []
        for p in found:
            p = p.resolve()
            key = str(p)
            if key not in seen:
                seen.add(key)
                paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# audit

class MemoryProfiler:
    """Rare-term + file-name overlap matcher between explorations and memory notes."""

    def __init__(self, entries: list[dict]):
        self.records: list[dict] = []
        self.tokens: list[set[str]] = []
        self.df: dict[str, int] = {}
        self.postings: dict[str, list[int]] = {}
        for i, e in enumerate(entries):
            rec = {
                "slug": e["slug"], "description": e.get("description", ""),
                "body": e.get("body", ""), "paths": list(e.get("paths") or []),
                "type": e.get("type", "project"), "auto_recall": e.get("auto_recall", True),
                "path": str(e.get("path") or ""),
            }
            self.records.append(rec)
            raw = "\n".join([rec["description"], rec["body"], " ".join(rec["paths"])])
            toks = set()
            for t in tokenize_doc(raw):
                if "/" in t or "\\" in t or t.isdigit() or len(t) < 3 or t in STOPWORDS:
                    continue
                toks.add(t)
            self.tokens.append(toks)
            for t in toks:
                self.df[t] = self.df.get(t, 0) + 1
                self.postings.setdefault(t, []).append(i)
        self.n = len(entries)
        # Terms living in more than this many notes are corpus boilerplate
        # (project paths, "home", "output", "model"...): never evidence on their own.
        self.max_df = max(3, min(40, int(self.n * 0.03)))
        # Rare tokens per note: broad overview notes own hundreds of them, focused notes a few.
        self.rare_tokens: list[set[str]] = [
            {t for t in toks if 0 < self.df.get(t, 0) <= self.max_df} for toks in self.tokens
        ]

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        if df <= 0 or self.n <= 0:
            return 0.0
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def _path_variants(self, p: str) -> list[str]:
        """Specific, tokenizable file-name variants of an explored path."""
        norm = p.replace("\\", "/").rstrip("/")
        base = norm.rsplit("/", 1)[-1].lower()
        if "." not in base:
            return []  # directory or extensionless path: too generic
        stem = base.rsplit(".", 1)[0]
        if len(stem) < 4 or base in GENERIC_BASENAMES or stem in GENERIC_BASENAMES:
            return []
        return [base, stem]

    def _variant_tokens(self, v: str) -> list[str]:
        out = []
        for t in tokenize_doc(v):
            if "/" not in t and len(t) >= 4 and not t.isdigit() and t not in STOPWORDS:
                out.append(t)
        return out[:4]

    def match_exploration(self, ex: dict) -> list[tuple[int, dict[str, float], dict[str, float]]]:
        """Return [(mem_idx, {term: idf}, {path_variant: score})] evidence for one exploration."""
        ex_terms = {t for t in (ex.get("terms") or set())
                    if "/" not in t and "\\" not in t and len(t) >= 3 and not t.isdigit()
                    and t not in STOPWORDS}
        term_hits: dict[int, dict[str, float]] = {}
        for t in ex_terms:
            df = self.df.get(t, 0)
            if df <= 0 or df > self.max_df:
                continue
            w = self.idf(t)
            for mi in self.postings.get(t, []):
                term_hits.setdefault(mi, {})[t] = w
        path_hits: dict[int, dict[str, float]] = {}
        for pth in (ex.get("paths") or [])[:16]:
            for v in self._path_variants(pth):
                v_toks = self._variant_tokens(v)
                if not v_toks:
                    continue
                cand_counts: dict[int, list[tuple[float, str]]] = {}
                for vt in v_toks:
                    df = self.df.get(vt, 0)
                    if df <= 0 or df > max(self.max_df * 4, 80):
                        continue
                    w = self.idf(vt)
                    for mi in self.postings.get(vt, []):
                        cand_counts.setdefault(mi, []).append((w, vt))
                for mi, hits in cand_counts.items():
                    best_w, best_t = max(hits)
                    if len(hits) >= 2 or (best_t == v_toks[0] and len(best_t) >= 8):
                        path_hits.setdefault(mi, {})[v] = min(8.0, best_w + 1.0)
        out = []
        for mi in set(term_hits) | set(path_hits):
            out.append((mi, term_hits.get(mi, {}), path_hits.get(mi, {})))
        return out


def _combine_evidence(terms: dict[str, float], paths: dict[str, float]) -> float:
    """Score a turn's evidence for one memory: needs >=2 rare terms or a file match."""
    t_sorted = sorted(terms.items(), key=lambda kv: -kv[1])
    path_sorted = sorted(paths.items(), key=lambda kv: -kv[1])
    term_score = sum(w for _, w in t_sorted[:8])
    if len(t_sorted) == 1:
        term_score *= 0.35          # one shared word alone is weak
    elif len(t_sorted) == 0:
        term_score = 0.0
    path_score = sum(w for _, w in path_sorted[:3])
    return term_score + path_score


def audit(memory_dir: Path, transcript_paths: list[Path], cfg: dict | None = None,
          limit: int = 2, min_score: float = 5.0, per_turn: int = 3) -> dict:
    cfg = dict(cfg or mc.load_config())
    cfg["recall_index_cache"] = False
    idx = mc._load_memory_index(memory_dir, memory_dir, cfg)
    entries = mc.read_memory_entries(memory_dir)
    # include global memories (shadowed by project slugs) so scope mirrors prompt recall
    try:
        gdir = mc.global_memory_dir()
        if gdir.exists() and gdir.resolve() != memory_dir.resolve():
            seen = {e["slug"] for e in entries}
            for ge in mc.read_memory_entries(gdir):
                if ge["slug"] not in seen:
                    ge["scope"] = "global"
                    entries.append(ge)
    except Exception:
        pass
    profiler = MemoryProfiler(entries)
    records = profiler.records

    stats = {
        "transcripts": 0, "formats": {}, "prompts": 0, "prompts_recalled": 0,
        "prompts_zero_hit": 0, "explorations": 0, "explorations_by_kind": {},
        "missed_candidates": 0, "missed_prompts": 0, "missed_memories": 0,
        "rederived_despite_recall": 0,
    }
    candidates: list[dict] = []
    memory_hits: dict[str, int] = {}

    for tp in transcript_paths:
        fmt, turns = parse_transcript(tp)
        stats["transcripts"] += 1
        stats["formats"][fmt] = stats["formats"].get(fmt, 0) + 1
        for turn in turns:
            stats["prompts"] += 1
            prompt = turn["prompt"]
            ranked = mc._rank_index(idx, prompt[:1000], cfg, "memory")[:max(0, limit)]
            recalled = [str(c["item"].get("slug") or "") for c in ranked]
            recalled_set = set(recalled)
            if recalled:
                stats["prompts_recalled"] += 1
            else:
                stats["prompts_zero_hit"] += 1
            per_mem: dict[int, dict] = {}
            turn_terms: set[str] = set()
            for ex in turn["calls"]:
                stats["explorations"] += 1
                k = ex.get("kind") or "other"
                stats["explorations_by_kind"][k] = stats["explorations_by_kind"].get(k, 0) + 1
                turn_terms.update(t for t in (ex.get("terms") or set())
                                  if "/" not in t and "\\" not in t and len(t) >= 3 and not t.isdigit())
                for mi, terms, paths in profiler.match_exploration(ex):
                    rec = records[mi]
                    if rec["slug"] in recalled_set:
                        stats["rederived_despite_recall"] += 1
                        continue
                    if not rec["auto_recall"] or rec["type"] == "feedback":
                        continue  # deliberately not prompt-recalled (feedback is injected at start)
                    cur = per_mem.get(mi)
                    if cur is None:
                        cur = {"terms": {}, "paths": {}, "labels": [], "kinds": set()}
                        per_mem[mi] = cur
                    for t, w in terms.items():
                        if w > cur["terms"].get(t, 0.0):
                            cur["terms"][t] = w
                    for v, w in paths.items():
                        if w > cur["paths"].get(v, 0.0):
                            cur["paths"][v] = w
                    lbl = ex.get("label") or ex.get("tool") or ""
                    if lbl and lbl not in cur["labels"] and len(cur["labels"]) < 4:
                        cur["labels"].append(lbl)
                    cur["kinds"].add(ex.get("kind") or "")
            scored = []
            for mi, cur in per_mem.items():
                raw = _combine_evidence(cur["terms"], cur["paths"])
                if raw < 2.0:
                    continue
                rare_n = len(profiler.rare_tokens[mi])
                overlap = len(turn_terms & profiler.rare_tokens[mi]) if rare_n else 0
                coverage = overlap / rare_n if rare_n else 0.0
                # focused notes (high fraction of their rare tokens involved) beat broad
                # overview notes that merely mention everything.
                total = raw * math.sqrt(min(1.0, max(0.05, coverage)))
                if total >= min_score:
                    scored.append((mi, total, coverage))
            for mi, total, coverage in sorted(scored, key=lambda x: -x[1])[:per_turn]:
                cur = per_mem[mi]
                rec = records[mi]
                shared = [t for t, _ in sorted(cur["terms"].items(), key=lambda kv: -kv[1])[:5]]
                evidence = []
                if cur["paths"]:
                    evidence.append("path:" + ",".join(sorted(cur["paths"], key=lambda v: -cur["paths"][v])[:3]))
                if shared:
                    evidence.append("terms:" + ",".join(shared))
                candidates.append({
                    "session": tp.stem,
                    "transcript": str(tp),
                    "ts": turn.get("ts", ""),
                    "prompt": prompt[:400],
                    "recalled": recalled,
                    "memory": rec["slug"],
                    "score": round(total, 2),
                    "coverage": round(coverage, 3),
                    "evidence": evidence,
                    "explored": cur["labels"],
                    "kinds": sorted(cur["kinds"]),
                    "shared_terms": shared,
                })
                memory_hits[rec["slug"]] = memory_hits.get(rec["slug"], 0) + 1
    candidates.sort(key=lambda c: (-c["score"], c["memory"], c["ts"]))
    stats["missed_candidates"] = len(candidates)
    stats["missed_prompts"] = len({(c["transcript"], c["prompt"]) for c in candidates})
    stats["missed_memories"] = len(memory_hits)
    by_mem = sorted(
        ({"slug": slug, "count": cnt,
          "description": next((r["description"] for r in records if r["slug"] == slug), "")}
         for slug, cnt in memory_hits.items()),
        key=lambda d: (-d["count"], d["slug"]),
    )
    return {"stats": stats, "memories": by_mem, "candidates": candidates}


def format_report(report: dict, top: int = 25) -> str:
    s = report["stats"]
    lines = ["Retro recall audit"]
    lines.append(
        f"  transcripts={s['transcripts']} ({', '.join(f'{k}:{v}' for k, v in sorted(s['formats'].items()))})  "
        f"prompts={s['prompts']}  recall_fired={s['prompts_recalled']}  zero_hit={s['prompts_zero_hit']}"
    )
    if s["prompts"]:
        lines.append(f"  recall coverage: {s['prompts_recalled'] / s['prompts']:.1%}")
    kinds = ", ".join(f"{k}={v}" for k, v in sorted(s["explorations_by_kind"].items()))
    lines.append(f"  explorations={s['explorations']} ({kinds})")
    lines.append(
        f"  missed-recall candidates={s['missed_candidates']} across {s['missed_prompts']} prompt(s) "
        f"and {s['missed_memories']} memory note(s); matches already recalled and re-explored: "
        f"{s['rederived_despite_recall']}"
    )
    if report["memories"]:
        lines.append("\nMemories most often explored without being recalled:")
        for m in report["memories"][:15]:
            lines.append(f"  {m['count']:3}x {m['slug']} — {m['description'][:100]}")
    if report["candidates"]:
        lines.append(f"\nTop candidates (score | prompt | explored -> missed note):")
        for c in report["candidates"][:top]:
            rec = "none" if not c["recalled"] else ",".join(c["recalled"])
            lines.append(f"  [{c['score']:.1f}] {c['prompt'][:110].replace(chr(10), ' ')}")
            lines.append(f"        recalled: {rec}")
            lines.append(f"        explored: {'; '.join(c['explored'][:3])}")
            lines.append(f"        memory {c['memory']}: {c['evidence']}")
    else:
        lines.append("\nNo missed-recall candidates above threshold.")
    return "\n".join(lines)


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Retrospective recall audit")
    ap.add_argument("--memory-dir", required=True)
    ap.add_argument("--transcripts", nargs="*", default=[],
                    help="files, directories or globs (default: *.jsonl next to memory dir's parent)")
    ap.add_argument("--limit", type=int, default=2, help="recalled notes per prompt (recall_limit)")
    ap.add_argument("--min-score", type=float, default=5.0)
    ap.add_argument("--per-turn", type=int, default=3, help="max missed memories reported per prompt")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--config", default="")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--json", action="store_true")
    return ap.parse_args(argv)


def _coerce(value: str):
    try:
        return json.loads(value)
    except Exception:
        return value


def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = parse_args(argv[1:])
    memory_dir = Path(args.memory_dir).expanduser()
    if not memory_dir.is_dir():
        print(f"memory dir not found: {memory_dir}", file=sys.stderr)
        return 2
    transcripts = expand_transcript_paths(args.transcripts, memory_dir)
    if not transcripts:
        print(f"no transcripts found (specs={args.transcripts})", file=sys.stderr)
        return 2
    cfg = mc.load_config()
    cfg["recall_index_cache"] = False
    if args.config:
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            cfg.update(data)
    for item in args.set:
        if "=" in item:
            k, v = item.split("=", 1)
            cfg[k.strip()] = _coerce(v.strip())
    report = audit(memory_dir, transcripts, cfg=cfg, limit=args.limit, min_score=args.min_score,
                   per_turn=args.per_turn)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report(report, top=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
