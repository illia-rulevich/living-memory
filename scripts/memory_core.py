#!/usr/bin/env python3
"""Public facade for the living-memory core (implementation in scripts/lm_core/).

Memory store: the native Claude Code auto-memory directory of the current
project (sibling `memory/` of the session transcript). One fact = one
markdown file with YAML frontmatter; MEMORY.md is the index.

Project skills live in <project>/.claude/skills or <project>/.agents/skills.

Layers (imported by hooks, tools and tests through this module only):
  lm_core.config   defaults, markers, paths
  lm_core.store    config context, frontmatter, note files, MEMORY.md, git
  lm_core.recall   BM25F index, evidence gate, ranking, formatting
  lm_core.feedback recall feedback logs, standing feedback block, recall state
  lm_core.session  transcript digest, recall events/judgements, ledger
  lm_core.audit    memory hygiene audit, MEMORY.md curation
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from lm_core.config import *
from lm_core.store import *
from lm_core.recall import *
from lm_core.recall import (
    _load_memory_index,
    _materialize_entry,
    _memory_corpus_fingerprint,
    _rank_index,
)
from lm_core.feedback import *
from lm_core.session import *
from lm_core.audit import *
from lm_core.health import *
from lm_core.proc import *
from recall_text import redact_secrets


# --------------------------------------------------------------------------
# CLI for manual use (`python memory_core.py search "query"`)

def main(argv: list[str]) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if len(argv) < 2:
        print("usage: memory_core.py search <query> | list | skills | triggers | audit [--json] | doctor [--json] | reindex [--top N] [--dry-run] [--json]", file=sys.stderr)
        return 2
    cmd = argv[1]
    cwd = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    # Find current project's memory dir via CLAUDE_CODE_SESSION_ID if transcript known
    proj_dir = None
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID")
    if sid:
        cand = Path.home() / ".claude" / "projects" / slugify_project(cwd) / f"{sid}.jsonl"
        if cand.exists():
            proj_dir = cand.parent
    if proj_dir is None:
        proj_dir = Path.home() / ".claude" / "projects" / slugify_project(cwd)
    memory_dir = proj_dir / "memory"
    root = find_project_root(cwd)
    state_dir = proj_dir / ".living-memory-state"
    env_state = os.environ.get("LIVING_MEMORY_STATE_DIR")
    if env_state:
        state_dir = Path(env_state)

    if cmd == "search":
        query = " ".join(argv[2:])
        if not query.strip():
            print("usage: memory_core.py search <query>", file=sys.stderr)
            return 2
        cfg = load_config(root)
        mems = search_memory(query, memory_dir, limit=6, cfg=cfg)
        if len(mems) < 6:
            try:
                from semantic_recall import semantic_candidates
                seen = {m["slug"] for m in mems}
                for c in semantic_candidates(query, memory_dir, cfg, state_dir, top_k=5):
                    if c["slug"] not in seen:
                        mems.append(c)
                        seen.add(c["slug"])
                    if len(mems) >= 6:
                        break
            except Exception:
                pass
        skills = search_skills(query, root, limit=4, cfg=cfg)
        print(format_recall(mems, skills, max_chars=6000, query=query) or "No matching memories or skills.")
        return 0
    if cmd == "list":
        for e in read_memory_entries(memory_dir):
            print(f"[{e['type']}] {e['slug']} — {e['description']}")
        gdir = global_memory_dir()
        if gdir.exists() and gdir.resolve() != memory_dir.resolve():
            for e in read_memory_entries(gdir):
                print(f"[{e['type']}·global] {e['slug']} — {e['description']}")
        return 0
    if cmd == "reindex":
        top_n = int(load_config(root).get("memory_index_top_n", 150))
        rest = argv[2:]
        if "--top" in rest:
            try:
                top_n = int(rest[rest.index("--top") + 1])
            except Exception:
                print("usage: memory_core.py reindex [--top N] [--dry-run] [--json]", file=sys.stderr)
                return 2
        report = curate_index(memory_dir, state_dir=state_dir, top_n=top_n, dry_run="--dry-run" in rest)
        if "--json" in rest:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_curate(report))
        return 0
    if cmd == "doctor":
        report = build_doctor_report(root, memory_dir, state_dir, load_config(root))
        if "--json" in argv[2:]:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_doctor(report))
        return 0
    if cmd == "audit":
        report = audit_memory(memory_dir, state_dir=state_dir,
                              review_days=int(load_config(root).get("memory_review_days", 90)))
        if "--json" in argv[2:]:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_audit(report))
        return 0
    if cmd == "skills":
        for s in list_skills(root):
            print(f"- {s['name']} ({s['path']}) — {clip(s['description'], 160)}")
        return 0
    if cmd == "triggers":
        any_trigger = False
        stale = 0
        for e in read_memory_entries(memory_dir):
            paths = e.get("paths") or []
            if not paths:
                continue
            any_trigger = True
            disabled = e.get("auto_recall") is False
            for pat in paths:
                try:
                    matches = list(root.glob(pat))
                    files = []
                    for m in matches:
                        if not m.is_file():
                            continue
                        rel = str(m.relative_to(root)).replace("\\", "/")
                        segs = rel.lower().split("/")
                        if any(seg in {".git", "bin", "obj", "node_modules", "dist", "build"} for seg in segs):
                            continue
                        if rel.lower().endswith((".md", ".mdx", ".txt", ".rst")):
                            continue
                        files.append(rel)
                    dirs = [m for m in matches if m.is_dir()]
                    count = len(files)
                    sample = files[0] if files else ""
                    if count:
                        status = "DISABLED" if disabled else "OK"
                    elif dirs:
                        status = "DIRS"
                        sample = f"{len(dirs)} dirs only; add /** to match files"
                    else:
                        status = "DISABLED" if disabled else "STALE"
                except Exception as exc:
                    status = "ERROR"
                    count = 0
                    sample = f"error: {exc}"
                if status == "STALE":
                    stale += 1
                print(f"[{status}] {e['slug']}: {pat}" + (f" -> {count} file(s), e.g. {sample}" if sample and status in ("OK", "DIRS") else (f" ({sample})" if sample else "")))
        if not any_trigger:
            print("No path triggers defined (add `paths:` to memory frontmatter for action recall).")
        elif stale:
            print(f"{stale} stale path trigger(s) matched nothing under {root}.")
        return 0
    print(f"unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
