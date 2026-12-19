#!/usr/bin/env python3
"""Detached background builder for the semantic embedding cache (spawned by semantic_recall)."""
import json
import sys
from pathlib import Path

from semantic_recall import _build_vectors, _lock_path


def main() -> int:
    try:
        memory_dir, state_dir, cfg_json = sys.argv[1], sys.argv[2], sys.argv[3]
        cfg = json.loads(cfg_json)
        _build_vectors(Path(memory_dir), cfg, Path(state_dir))
    except Exception:
        pass
    finally:
        try:
            _lock_path(Path(sys.argv[2])).unlink(missing_ok=True)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
