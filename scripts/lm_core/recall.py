"""Recall layer: BM25F index, evidence gate, ranking, excerpts and formatting."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
from pathlib import Path

from recall_text import (
    normalize as recall_normalize,
    strip_provenance,
    tokenize_doc,
    tokenize_query,
)

from .config import *
from .store import *
from .store import _default_state_dir_for_memory

# --------------------------------------------------------------------------
# search / recall (BM25F + evidence gate + disk cache)

WORD_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-./]*|[А-Яа-яЁё]{3,}")

BM25_K1 = 1.5
BM25_FIELD_B = {"title": 0.4, "desc": 0.4, "triggers": 0.4, "body": 0.4}
BM25_FIELD_W = {"title": 3.0, "desc": 2.5, "triggers": 2.5, "body": 1.0}
RECALL_INDEX_MEM_FILENAME = "recall-index-mem-v2.json"
RECALL_INDEX_SKILLS_FILENAME = "recall-index-skills-v2.json"


def tokenize(text: str) -> list[str]:
    """Backward-compatible helper used by older tools; returns stems."""
    return tokenize_doc(text)



def _default_state_dir_for_project(project_root: Path) -> Path:
    env = os.environ.get("LIVING_MEMORY_STATE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".claude" / "projects" / slugify_project(str(project_root)) / ".living-memory-state"


def _memory_corpus_fingerprint(memory_dir: Path) -> str:
    parts = []
    dirs = [(Path(memory_dir), "")]
    try:
        gdir = global_memory_dir()
        if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
            dirs.append((gdir, "g:"))
    except Exception:
        pass
    for d, prefix in dirs:
        try:
            for p in sorted(d.glob("*.md")):
                if p.name == "MEMORY.md" or p.name.startswith("."):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                parts.append(f"{prefix}{p.name}:{st.st_mtime_ns}:{st.st_size}")
        except Exception:
            pass
    return hashlib.sha1(("|".join(parts)).encode("utf-8", errors="replace")).hexdigest()


def _skill_files(project_root: Path) -> list[tuple[str, Path]]:
    seen_real: set[str] = set()
    seen_slugs: set[str] = set()
    out: list[tuple[str, Path]] = []
    for d in (Path(project_root) / ".claude" / "skills", Path(project_root) / ".agents" / "skills"):
        if not d.exists():
            continue
        try:
            children = sorted(d.iterdir())
        except Exception:
            continue
        for child in children:
            sk = child / "SKILL.md"
            if not sk.exists():
                continue
            slug = child.name
            if slug in seen_slugs:
                continue
            try:
                real = str(sk.resolve()).lower()
            except Exception:
                continue
            if real in seen_real:
                continue
            seen_real.add(real)
            seen_slugs.add(slug)
            out.append((slug, sk))
    return out


def _skills_corpus_fingerprint(project_root: Path) -> str:
    parts = []
    for slug, sk in _skill_files(project_root):
        try:
            st = sk.stat()
            parts.append(f"{slug}:{st.st_mtime_ns}:{st.st_size}")
        except Exception:
            continue
    return hashlib.sha1(("|".join(parts)).encode("utf-8", errors="replace")).hexdigest()


def _build_bm25_index(specs: list[dict]) -> dict:
    items: list[dict] = []
    postings: dict[str, list[int]] = {}
    total_lens: dict[str, int] = {}
    for idx, spec in enumerate(specs):
        fields: dict[str, dict[str, int]] = {}
        lens: dict[str, int] = {}
        for fname, text in spec.get("fields", {}).items():
            toks = tokenize_doc(text)
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            fields[fname] = counts
            lens[fname] = len(toks)
            total_lens[fname] = total_lens.get(fname, 0) + len(toks)
        all_terms: set[str] = set()
        for counts in fields.values():
            all_terms.update(counts)
        for t in all_terms:
            postings.setdefault(t, []).append(idx)
        meta = dict(spec.get("meta", {}))
        meta["fields"] = fields
        meta["lens"] = lens
        items.append(meta)
    n = len(items)
    df = {t: len(ids) for t, ids in postings.items()}
    avg = {}
    for fname in set(total_lens) | {"title", "desc", "body"}:
        avg[fname] = (total_lens.get(fname, 0) / n) if n else 1.0
        if avg[fname] <= 0:
            avg[fname] = 1.0
    return {
        "items": items,
        "postings": postings,
        "df": df,
        "vocab": sorted(df),
        "avg": avg,
        "N": n,
    }


def _memory_title_text(entry: dict) -> str:
    slug = str(entry.get("slug") or "")
    name = str(entry.get("name") or "")
    parts: list[str] = []
    if name and name != slug:
        parts.append(name)
    for seg in re.split(r"[-_./\s]+", slug):
        if seg and not seg.isdigit() and seg.lower() not in ("fact", "ref", "md"):
            parts.append(seg)
    if not parts:
        parts = [name or slug]
    return " ".join(parts)


def _build_memory_index(memory_dir: Path) -> dict:
    entries = read_memory_entries(memory_dir)
    seen_slugs = {e["slug"] for e in entries}
    try:
        gdir = global_memory_dir()
        if gdir.exists() and gdir.resolve() != Path(memory_dir).resolve():
            for ge in read_memory_entries(gdir):
                if ge["slug"] in seen_slugs:
                    continue  # project memory wins on slug collision
                ge["scope"] = "global"
                entries.append(ge)
    except Exception:
        pass
    specs: list[dict] = []
    triggers: list[dict] = []
    for e in entries:
        auto = bool(e.get("auto_recall", True))
        triggers.append({
            "slug": e["slug"],
            "name": e["name"],
            "description": e["description"],
            "type": e["type"],
            "paths": list(e.get("paths") or []),
            "triggers": list(e.get("triggers") or []),
            "auto_recall": auto,
            "mtime_ns": int(e.get("mtime_ns") or 0),
            "path": str(e.get("path") or ""),
        })
        if e["type"] == "feedback" or not auto:
            continue
        desc_text = strip_provenance(e.get("description", ""))
        extra = " ".join(list(e.get("paths") or []))
        if extra:
            desc_text = desc_text + " " + extra
        trig_text = " ".join(list(e.get("triggers") or []))
        fields = {
            "title": _memory_title_text(e),
            "desc": desc_text,
            "body": strip_provenance(e.get("body", "")),
        }
        if trig_text:
            fields["triggers"] = trig_text
        specs.append({
            "meta": {
                "slug": e["slug"],
                "name": e["name"],
                "description": e["description"],
                "type": e["type"],
                "scope": e.get("scope", "project"),
                "path": str(e["path"]),
                "mtime": e["mtime"],
                "mtime_ns": int(e.get("mtime_ns") or 0),
                "paths": list(e.get("paths") or []),
                "triggers": list(e.get("triggers") or []),
                "failure_recall": bool(e.get("failure_recall", True)),
                "failure_codes": list(e.get("failure_codes") or []),
                "failure_triggers": list(e.get("failure_triggers") or []),
            },
            "fields": fields,
        })
    idx = _build_bm25_index(specs)
    idx["triggers"] = triggers
    return idx


def _build_skills_index(project_root: Path) -> dict:
    specs: list[dict] = []
    for s in list_skills(project_root):
        if s.get("auto_recall") is False:
            continue
        desc_text = strip_provenance(s.get("description", ""))
        extra = " ".join(list(s.get("paths") or []))
        if extra:
            desc_text = desc_text + " " + extra
        trig_text = " ".join(list(s.get("triggers") or []))
        fields = {
            "title": f"{s['name']} {s['slug']}",
            "desc": desc_text,
        }
        if trig_text:
            fields["triggers"] = trig_text
        specs.append({
            "meta": {
                "slug": s["slug"],
                "name": s["name"],
                "description": s["description"],
                "type": "skill",
                "path": str(s.get("path") or ""),
            },
            "fields": fields,
        })
    return _build_bm25_index(specs)


def _read_json_cache(path: Path) -> dict | None:
    """Load a cache file as plain JSON (never pickle: state dirs may be shared/untrusted)."""
    try:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _save_memory_index(memory_dir: Path, state_dir: Path, idx: dict, fp: str) -> None:
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        payload = {"version": RECALL_INDEX_VERSION, "fingerprint": fp, **idx}
        _atomic_write_bytes(state_dir / RECALL_INDEX_MEM_FILENAME,
                            json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        triggers = {
            "version": 1,
            "fingerprint": fp,
            "items": idx.get("triggers", []),
        }
        _atomic_write_bytes(
            state_dir / RECALL_TRIGGERS_FILENAME,
            json.dumps(triggers, ensure_ascii=False).encode("utf-8"),
        )
    except Exception:
        pass


def _load_memory_index(memory_dir: Path, state_dir: Path | None, cfg: dict) -> dict:
    state_dir = Path(state_dir) if state_dir else _default_state_dir_for_memory(memory_dir)
    fp = _memory_corpus_fingerprint(memory_dir)
    cache_path = state_dir / RECALL_INDEX_MEM_FILENAME
    if cfg.get("recall_index_cache", True):
        cached = _read_json_cache(cache_path)
        if cached and cached.get("version") == RECALL_INDEX_VERSION and cached.get("fingerprint") == fp:
            return cached
    idx = _build_memory_index(memory_dir)
    if cfg.get("recall_index_cache", True):
        _save_memory_index(memory_dir, state_dir, idx, fp)
    return idx


def _load_skills_index(project_root: Path, state_dir: Path | None, cfg: dict) -> dict:
    state_dir = Path(state_dir) if state_dir else _default_state_dir_for_project(project_root)
    fp = _skills_corpus_fingerprint(project_root)
    cache_path = state_dir / RECALL_INDEX_SKILLS_FILENAME
    if cfg.get("recall_index_cache", True):
        cached = _read_json_cache(cache_path)
        if cached and cached.get("version") == RECALL_INDEX_VERSION and cached.get("fingerprint") == fp:
            return cached
    idx = _build_skills_index(project_root)
    if cfg.get("recall_index_cache", True):
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            payload = {"version": RECALL_INDEX_VERSION, "fingerprint": fp, **idx}
            _atomic_write_bytes(state_dir / RECALL_INDEX_SKILLS_FILENAME,
                                json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        except Exception:
            pass
    return idx


def _family_for_term(term: str, vocab: list[str], vocab_set: set[str], expand: bool) -> dict[str, float]:
    family: dict[str, float] = {}
    if term in vocab_set:
        family[term] = 1.0
    if not expand or len(term) < 4:
        return family
    if len(term) >= 5:
        lo = bisect.bisect_left(vocab, term)
        for v in vocab[lo:]:
            if not v.startswith(term):
                break
            extra = len(v) - len(term)
            if 0 < extra <= 5:
                family[v] = 0.85
    if len(term) >= 6:
        for k in range(max(5, len(term) - 2), len(term)):
            prefix = term[:k]
            if prefix in vocab_set:
                family.setdefault(prefix, 0.85)
    return family


def _rank_index(index: dict, query: str, cfg: dict, kind: str) -> list[dict]:
    """Score and select entries from a BM25F index; returns entries with score metadata."""
    if not index or not index.get("items"):
        return []
    try:
        terms, identifiers = tokenize_query(query)
    except Exception:
        return []
    if not terms and not identifiers:
        return []
    vocab = index.get("vocab") or []
    vocab_set = set(vocab)
    df_map = index.get("df") or {}
    postings = index.get("postings") or {}
    n_docs = int(index.get("N") or 0)
    avg = index.get("avg") or {}
    if not n_docs:
        return []

    id_keys_flat = {k for grp in identifiers for k in grp}
    prepared = []
    for term, weight in terms:
        expand = term not in id_keys_flat
        family = _family_for_term(term, vocab, vocab_set, expand)
        if not family:
            continue
        docs_union: set[int] = set()
        for v in family:
            docs_union.update(postings.get(v) or [])
        if not docs_union:
            continue
        df_f = len(docs_union)
        idf = math.log(1.0 + (n_docs - df_f + 0.5) / (df_f + 0.5))
        prepared.append({
            "term": term,
            "weight": float(weight),
            "family": family,
            "idf": idf,
            "docs": docs_union,
        })
    max_terms = int(cfg.get("recall_max_query_terms", 16))
    prepared.sort(key=lambda x: x["idf"], reverse=True)
    prepared = prepared[:max(1, max_terms)]
    if not prepared:
        return []

    id_groups = []
    for keys in identifiers:
        group = []
        for pos, key in enumerate(keys):
            k2 = recall_normalize(key)
            if k2 in df_map:
                dfi = int(df_map[k2])
                idf_id = min(
                    math.log(1.0 + (n_docs - dfi + 0.5) / (dfi + 0.5)),
                    6.0,
                )
                # Only exact/strong identifiers satisfy the gate: a dotted
                # expression such as "x.Level" must not pass on "level".
                strong_key = (
                    (pos == 0 and (len(k2) >= 3 or bool(re.search("[а-яё]", k2))))
                    or len(k2) >= 8
                    or any(ch.isdigit() for ch in k2)
                    or "_" in k2
                    or "/" in k2
                    or "\\" in k2
                )
                group.append((k2, idf_id, strong_key))
        if group:
            id_groups.append(group)

    is_skill = kind == "skill"
    floor = float(cfg.get(
        "recall_skill_min_score" if is_skill else "recall_min_score",
        9.0 if is_skill else 10.0,
    ))
    keep_ratio = float(cfg.get(
        "recall_skill_keep_ratio" if is_skill else "recall_keep_ratio",
        0.6 if is_skill else 0.6,
    ))
    head_idf_min = float(cfg.get("recall_head_idf_min", 4.0))
    head_frac_min = float(cfg.get("recall_head_frac_min", 0.30))
    skill_head_idf_min = float(cfg.get("recall_skill_head_idf_min", 2.4))
    skill_head_frac_min = float(cfg.get("recall_skill_head_frac_min", 0.45))
    body_rare_idf_min = float(cfg.get("recall_body_rare_idf_min", 3.7))
    ref_prior = float(cfg.get("recall_ref_prior", 1.10))
    if cfg.get("recall_threshold_scale", True):
        # IDF and score thresholds are absolute numbers, but IDF grows with the
        # corpus size (N): at small N nothing can reach a threshold calibrated on
        # a larger corpus, and at large N the same threshold admits noise.
        # Scale them by idf_max(N) relative to the size the defaults were
        # calibrated at (memory: ~81 notes, idf_max 4.0; skills: ~16, 2.4).
        idf_max = math.log(1.0 + (n_docs - 0.5) / 1.5) if n_docs > 1 else 0.0
        ref_idf = skill_head_idf_min if is_skill else 4.0
        if ref_idf > 0:
            scale = max(idf_max, 0.25) / ref_idf
            floor *= scale
            head_idf_min *= scale
            skill_head_idf_min *= scale
            body_rare_idf_min *= scale
    total_q_idf = sum(pt["idf"] for pt in prepared) or 1.0

    candidates: list[dict] = []
    for idx, item in enumerate(index["items"]):
        fields = item.get("fields") or {}
        lens = item.get("lens") or {}
        score = 0.0
        matched = 0
        head_rare = 0
        body_rare = 0
        head_matched = 0
        head_idf_sum = 0.0
        max_head_idf = 0.0
        for pt in prepared:
            pseudo = 0.0
            head_hit = False
            for v, qual in pt["family"].items():
                for fname, w_f in BM25_FIELD_W.items():
                    counts = fields.get(fname)
                    if not counts:
                        continue
                    tf = counts.get(v, 0)
                    if not tf:
                        continue
                    len_f = lens.get(fname, 0) or 1
                    avg_f = avg.get(fname, 1.0) or 1.0
                    b_f = BM25_FIELD_B[fname]
                    norm = 1.0 - b_f + b_f * (len_f / avg_f)
                    pseudo += w_f * qual * (tf / norm)
                    if fname in ("title", "desc", "triggers"):
                        head_hit = True
            if pseudo > 0:
                sat = (BM25_K1 + 1.0) * pseudo / (BM25_K1 + pseudo)
                score += pt["weight"] * pt["idf"] * sat
                matched += 1
                if head_hit:
                    head_matched += 1
                    head_idf_sum += pt["idf"]
                    if pt["idf"] >= head_idf_min:
                        head_rare += 1
                    if pt["idf"] > max_head_idf:
                        max_head_idf = pt["idf"]
                elif pt["idf"] >= body_rare_idf_min:
                    body_rare += 1
        id_matched = False
        for group in id_groups:
            best = 0.0
            for key, idf_id, strong_key in group:
                in_head = False
                in_body = False
                for fname in ("title", "desc", "triggers"):
                    counts = fields.get(fname) or {}
                    if counts.get(key, 0):
                        in_head = True
                        break
                if not in_head:
                    counts = fields.get("body") or {}
                    if counts.get(key, 0):
                        in_body = True
                if in_head:
                    best = max(best, 2.0 * idf_id)
                    if strong_key:
                        id_matched = True
                elif in_body:
                    best = max(best, 1.2 * idf_id)
                    if strong_key:
                        id_matched = True
            score += best
        if score <= 0:
            continue
        if kind == "memory" and str(item.get("slug") or "").startswith("ref-"):
            score *= ref_prior
        head_frac = head_idf_sum / total_q_idf if total_q_idf > 0 else 0.0
        if is_skill:
            gate = (
                id_matched
                or (
                    head_matched >= 2
                    and head_frac >= skill_head_frac_min
                    and max_head_idf >= skill_head_idf_min
                )
                # Multi-term head match is valid even when no single term is
                # rare enough (e.g. "build lint" query with only common terms).
                or (
                    head_matched >= 3
                    and head_frac >= skill_head_frac_min
                )
            )
        else:
            gate = (
                id_matched
                or head_rare >= 1
                or (head_matched >= 2 and head_frac >= head_frac_min)
                or (matched >= 3 and body_rare >= 2 and score >= 2.0 * floor)
            )
        if not gate or score < floor:
            continue
        candidates.append({
            "item": item,
            "score": score,
            "matched": matched,
            "head_matched": head_matched,
            "max_head_idf": max_head_idf,
            "id_matched": id_matched,
        })

    if not candidates:
        return []
    candidates.sort(key=lambda c: (c["score"], c["item"].get("mtime") or 0), reverse=True)
    top_score = candidates[0]["score"]
    cutoff = max(floor, keep_ratio * top_score)
    selected = [c for c in candidates if c["score"] >= cutoff]
    return selected


def _materialize_entry(c: dict, kind: str) -> dict:
    item = c["item"]
    entry = {
        "slug": item.get("slug", ""),
        "name": item.get("name", item.get("slug", "")),
        "description": item.get("description", ""),
        "type": item.get("type", "skill" if kind == "skill" else "project"),
        "scope": item.get("scope", "project"),
        "path": Path(item["path"]) if item.get("path") else None,
        "mtime": item.get("mtime", 0),
        "mtime_ns": item.get("mtime_ns", 0),
        "paths": list(item.get("paths") or []),
        "triggers": list(item.get("triggers") or []),
        "failure_recall": bool(item.get("failure_recall", True)),
        "failure_codes": list(item.get("failure_codes") or []),
        "failure_triggers": list(item.get("failure_triggers") or []),
        "_score": round(float(c["score"]), 4),
        "_matched": c["matched"],
        "_head_matched": c["head_matched"],
        "_identifiers": bool(c["id_matched"]),
        "body": "",
        "related": [],
    }
    if entry["path"]:
        try:
            text = entry["path"].read_text(encoding="utf-8", errors="replace")
            _fm, body = parse_frontmatter(text)
            entry["body"] = body.strip()
            entry["related"] = extract_links(body)
        except Exception:
            pass
    return entry


def rank_memory_entries(query: str, memory_dir: Path, cfg: dict | None = None,
                        limit: int = 4, min_score: float | None = None,
                        keep_ratio: float | None = None,
                        state_dir: Path | None = None) -> list[dict]:
    cfg = dict(cfg or load_config())
    if min_score is not None:
        cfg["recall_min_score"] = min_score
    if keep_ratio is not None:
        cfg["recall_keep_ratio"] = keep_ratio
    try:
        idx = _load_memory_index(memory_dir, state_dir, cfg)
        selected = _rank_index(idx, query, cfg, "memory")
        return [_materialize_entry(c, "memory") for c in selected[:max(0, int(limit))]]
    except Exception:
        return []


def search_memory(query: str, memory_dir: Path, limit: int = 4,
                  cfg: dict | None = None, state_dir: Path | None = None) -> list[dict]:
    return rank_memory_entries(query, memory_dir, cfg=cfg, limit=limit, state_dir=state_dir)


def list_skills(project_root: Path) -> list[dict]:
    out = []
    for slug, sk in _skill_files(project_root):
        try:
            fm, body = parse_frontmatter(sk.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        paths = fm.get("paths") or []
        triggers = fm.get("triggers") or []
        if isinstance(paths, str):
            paths = [paths]
        if isinstance(triggers, str):
            triggers = [triggers]
        auto_recall = fm.get("auto_recall", True)
        if isinstance(auto_recall, str):
            auto_recall = auto_recall.strip().lower() not in ("false", "no", "0", "off")
        out.append({
            "slug": slug,
            "name": str(fm.get("name") or slug),
            "description": str(fm.get("description") or ""),
            "body": body,
            "path": sk,
            "paths": [str(x) for x in paths if str(x).strip()],
            "triggers": [str(x) for x in triggers if str(x).strip()],
            "auto_recall": bool(auto_recall),
        })
    return out


def rank_skill_entries(query: str, project_root: Path, cfg: dict | None = None,
                       limit: int = 2, min_score: float | None = None,
                       keep_ratio: float | None = None,
                       state_dir: Path | None = None) -> list[dict]:
    cfg = dict(cfg or load_config())
    if min_score is not None:
        cfg["recall_skill_min_score"] = min_score
    if keep_ratio is not None:
        cfg["recall_skill_keep_ratio"] = keep_ratio
    try:
        idx = _load_skills_index(project_root, state_dir, cfg)
        selected = _rank_index(idx, query, cfg, "skill")
        return [_materialize_entry(c, "skill") for c in selected[:max(0, int(limit))]]
    except Exception:
        return []


def search_skills(query: str, project_root: Path, limit: int = 2,
                  cfg: dict | None = None, state_dir: Path | None = None) -> list[dict]:
    return rank_skill_entries(query, project_root, cfg=cfg, limit=limit, state_dir=state_dir)


def clip(text: str, limit: int) -> str:
    text = text.strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "…"
    return text[:limit - 1].rstrip() + "…"


def query_excerpt(body: str, query: str, limit: int = 650) -> str:
    """Pick the densest body window around query terms/identifiers (fallback: head)."""
    body = strip_provenance(body or "").strip()
    if not body:
        return ""
    if len(body) <= limit or not str(query).strip():
        return clip(body, limit)
    try:
        terms, identifiers = tokenize_query(query)
    except Exception:
        return clip(body, limit)
    keys: list[str] = []
    for term, _w in terms:
        if len(term) >= 3 and term not in keys:
            keys.append(term)
    for grp in identifiers:
        for key in grp:
            if len(key) >= 3 and key not in keys:
                keys.append(key)
    if not keys:
        return clip(body, limit)
    low = body.lower()
    occurrences: list[int] = []
    for key in keys:
        start = 0
        while len(occurrences) < 200:
            pos = low.find(key, start)
            if pos == -1:
                break
            occurrences.append(pos)
            start = pos + max(1, len(key))
    if not occurrences:
        return clip(body, limit)
    occurrences.sort()
    best_start = 0
    best_rank = (-1, -1)
    for pos in occurrences[:80]:
        start = max(0, pos - limit // 3)
        if start > 0:
            sp = body.find(" ", start, start + 80)
            if sp != -1:
                start = sp + 1
        end = min(len(body), start + limit)
        window = low[start:end]
        distinct = 0
        hits = 0
        for key in keys:
            c = window.count(key)
            if c:
                distinct += 1
                hits += min(c, 3)
        rank = (distinct, hits)
        if rank > best_rank:
            best_rank = rank
            best_start = start
    start = best_start
    end = min(len(body), start + limit)
    if end < len(body):
        sp = body.rfind(" ", start, end)
        if sp > start + int(limit * 0.6):
            end = sp
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(body) else ""
    return prefix + body[start:end].strip() + suffix


def format_recall(memories: list[dict], skills: list[dict], max_chars: int = 2400,
                  query: str = "", included: list[tuple[str, dict]] | None = None,
                  excerpt_chars: int = 650, header: str | None = None,
                  include_paths: bool = False, skills_header: str | None = None) -> str:
    """Format selected memories/skills under a strict character budget.

    Legacy defaults (excerpt 650, prompt marker) stay compatible with the eval
    and the SessionEnd transcript parser; hooks pass smaller excerpt chars.
    """
    if not memories and not skills:
        return ""
    header = header or (
        "Relevant project memory recalled for this prompt "
        "(use if useful, do not mention unless relevant):"
    )
    mem_parts: list[str] = []
    used = len(header)
    for m in memories:
        budget = max_chars - used - (1 if mem_parts else 0)
        if budget <= 20:
            break
        label = f"{m['type']}·global" if m.get("scope") == "global" else m["type"]
        prefix = f"- [{label}] {m['name']}: {m['description']}"
        path_line = ""
        if include_paths and m.get("path"):
            path_line = f"Full note: {m['path']}"
        related_slugs = [str(s) for s in (m.get("related") or []) if s and str(s) != str(m.get("slug") or "")]
        related_line = ""
        if related_slugs:
            related_line = "Related notes: " + ", ".join(f"[[{s}]]" for s in related_slugs[:6])
        excerpt = query_excerpt(m.get("body", ""), query, excerpt_chars)
        extra_lines = [ln for ln in (path_line, related_line) if ln]
        if excerpt:
            full = prefix + f"\n  {excerpt}" + "".join(f"\n  {ln}" for ln in extra_lines)
        elif extra_lines:
            full = prefix + "".join(f"\n  {ln}" for ln in extra_lines)
        else:
            full = prefix
        if len(full) <= budget:
            block = full
        else:
            # Fit into the budget: keep description (possibly clipped), trim excerpt, then
            # optional lines (related is droppable, path is kept whenever possible).
            def _cost(line: str) -> int:
                return (1 + len(line)) if line else 0
            if related_line and budget - _cost(related_line) < min(140, len(prefix)):
                related_line = ""
            path_cost = _cost(path_line) + _cost(related_line)
            if path_cost and budget - path_cost < min(140, len(prefix)):
                related_line = ""
                path_line = ""
                path_cost = 0
            prefix_budget = budget - path_cost
            if prefix_budget < 80:
                # Very tight budget: clip the whole prefix rather than dropping all context.
                block = clip(prefix, max(40, budget))
            else:
                if len(prefix) > prefix_budget - 40:
                    prefix = clip(prefix, max(40, prefix_budget - 40))
                excerpt_budget = prefix_budget - len(prefix) - 2
                block = prefix
                if excerpt_budget >= 40 and excerpt:
                    block += f"\n  {clip(excerpt, excerpt_budget)}"
                for ln in (path_line, related_line):
                    if ln and len(block) + 1 + len(ln) <= budget:
                        block += f"\n  {ln}"
        if len(block) > budget:
            block = clip(block, budget)
        mem_parts.append(block)
        used += len(block) + (1 if len(mem_parts) > 1 else 0)
        # Recompute used precisely from joined length to avoid drift.
        used = len(header) + sum(len(x) + 1 for x in mem_parts) - 1
        if included is not None:
            inc = dict(m)
            inc["_rendered_excerpt"] = clip(excerpt, max(0, int(excerpt_chars)))
            inc["_rendered_chars"] = len(block)
            included.append(("memory", inc))

    parts = ([header] + mem_parts) if mem_parts else []
    if not parts:
        used = 0

    if skills:
        skill_header = skills_header or "Related project skills (available via the Skill tool):"
        skill_lines: list[str] = []
        skill_used = len(skill_header)
        for s in skills:
            line = f"- {s['name']}: {clip(s.get('description', ''), 300)}"
            extra_line = len(line) + 1
            extra_block = 1 + skill_used + extra_line  # newline before skills header
            if used + extra_block > max_chars:
                break
            skill_lines.append(line)
            skill_used += extra_line
            if included is not None:
                inc = dict(s)
                inc["_rendered_excerpt"] = clip(s.get("description", ""), 300)
                inc["_rendered_chars"] = len(line)
                included.append(("skill", inc))
        if skill_lines:
            parts.append(skill_header + "\n" + "\n".join(skill_lines))
    return "\n".join(parts)


def format_recall_notice(included: list[tuple[str, dict]], *, prefix: str = "") -> str:
    """Compact user-visible debug line for hook systemMessage: kind: slug (score)."""
    parts: list[str] = []
    for kind, entry in included:
        label = "skill" if kind == "skill" else "memory"
        try:
            score = float(entry.get("_score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        slug = entry.get("slug", "")
        if score <= 0 and entry.get("trigger_pattern"):
            parts.append(f"{label}: {slug} [path]")
        else:
            parts.append(f"{label}: {slug} ({score:.1f})")
    if not parts:
        return ""
    return prefix + "; ".join(parts)

