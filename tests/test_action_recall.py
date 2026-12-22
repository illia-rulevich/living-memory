"""Unit tests for scripts/action_recall.py helpers (path triggers, failure classification, limits)."""
from __future__ import annotations

from pathlib import Path

import pytest

import action_recall as ar
import memory_core as mc

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# path triggers

@pytest.mark.parametrize("pattern,rel,expected", [
    ("src/**/*.cs", "src/a.cs", True),
    ("src/**/*.cs", "src/deep/nested/a.cs", True),
    ("src/**/*.cs", "tests/a.cs", False),
    ("*.py", "a.py", True),
    ("*.py", "pkg/a.py", False),
    ("src/*.py", "src/a.py", True),
    ("src/*.py", "src/sub/a.py", False),
    ("src/OrderService.cs", "src/OrderService.cs", True),
    ("src/OrderService.cs", "src/orderservice.cs", True),  # case-insensitive
])
def test_glob_regex(pattern, rel, expected):
    rx = ar._glob_regex(pattern)
    assert rx is not None
    assert bool(rx.match(rel)) is expected


@pytest.mark.parametrize("bad", ["", "/etc/passwd", "../secret.py", "src/../x.py", "C:/Windows/x.cs"])
def test_glob_regex_rejects_absolute_and_parent(bad):
    assert ar._glob_regex(bad) is None


def test_path_trigger_most_specific_wins_and_skips_disabled():
    triggers = [
        {"slug": "broad-note", "type": "project", "paths": ["src/**"]},
        {"slug": "specific-note", "type": "project", "paths": ["src/orders/OrderService.cs"]},
        {"slug": "feedback-note", "type": "feedback", "paths": ["src/orders/OrderService.cs"]},
        {"slug": "no-auto", "type": "project", "paths": ["src/orders/OrderService.cs"], "auto_recall": False},
    ]
    matches = ar._path_trigger_matches("src/orders/OrderService.cs", triggers)
    assert [m[0]["slug"] for m in matches] == ["specific-note", "broad-note"]
    assert matches[0][1] == "src/orders/OrderService.cs"


def test_normalize_rel_path(env):
    root = env.project
    assert ar._normalize_rel_path(str(root / "src" / "a.py"), str(root), root) == "src/a.py"
    assert ar._normalize_rel_path("src/a.py", str(root), root) == "src/a.py"
    assert ar._normalize_rel_path("/etc/passwd", str(root), root) is None


def test_is_excluded_file(env):
    ctx = mc.Ctx(env.event(), session_id=env.session_id)
    root = env.project
    assert ar._is_excluded_file("src/main.py", (root / "src/main.py"), ctx) is False
    assert ar._is_excluded_file("src/README.md", (root / "src/README.md"), ctx) is True
    assert ar._is_excluded_file("src/node_modules/pkg/x.py", (root / "src/node_modules/pkg/x.py"), ctx) is True
    mem_file = env.memory_dir / "note.md".replace(".md", ".txt")
    assert ar._is_excluded_file("memory/note.txt", mem_file, ctx) is True
    assert ar._is_excluded_file("scripts/memory_core.py", PLUGIN_ROOT / "scripts" / "memory_core.py", ctx) is True


# ---------------------------------------------------------------------------
# failure classification

def test_failure_info_leading_exit_code_and_traceback():
    text = (
        "Exit code 1\n"
        "Traceback (most recent call last):\n"
        '  File "/home/x/scripts/train.py", line 12, in <module>\n'
        "    import foo\n"
        "ModuleNotFoundError: No module named 'foo'\n"
    )
    info = ar._failure_info("python scripts/train.py", text, is_error=True)
    assert info is not None
    assert info["confidence"] == "hard"
    assert "Exit code 1" in info["error_signature"]
    assert "ModuleNotFoundError" in info["error_signature"]
    assert "train.py" in info["entities"]


def test_failure_info_buried_error_in_successful_output_is_ignored():
    text = "Exit code 0\nAll good\nnote: some ERROR: text printed by a test fixture\n"
    assert ar._failure_info("pytest -q", text, is_error=False) is None


def test_failure_info_harness_denial_is_ignored():
    text = "Permission for this action was denied by the auto mode classifier.\nExit code 1"
    assert ar._failure_info("rm -rf /tmp/x", text, is_error=True) is None


def test_failure_info_meta_command_skipped():
    text = "Exit code 1\nTraceback (most recent call last):\nValueError: boom\n"
    assert ar._failure_info("cat ~/.claude/projects/foo/memory/note.md", text, is_error=True) is None
    assert ar._failure_info("python3 /home/x/living-memory/scripts/x.py", text, is_error=True) is None


def test_failure_info_piped_tail_traceback_without_exit_code():
    text = (
        '  File "/srv/app/job.py", line 10, in run\n'
        '  File "/srv/app/job.py", line 20, in step\n'
        "ConnectionRefusedError: [Errno 111] Connection refused\n"
    )
    info = ar._failure_info("python job.py | tail -3", text, is_error=False)
    assert info is not None
    assert "ConnectionRefusedError" in info["error_signature"]


def test_failure_info_compiler_code():
    text = "error CS0234: The type or namespace name 'Foo' does not exist in the namespace 'Bar'"
    info = ar._failure_info("dotnet build src/App.csproj", text, is_error=True)
    assert info is not None
    assert "CS0234" in info["codes"]


# ---------------------------------------------------------------------------
# failure match gate

def _entry(**kw):
    base = {
        "slug": "build-note", "name": "build-note",
        "description": "build failure CS0234 missing reference",
        "body": "If you see error CS0234: add the missing package reference.",
        "failure_recall": True, "failure_codes": [], "failure_triggers": [], "_score": 1.0,
    }
    base.update(kw)
    return base


def test_failure_match_ok_by_code_and_flags():
    err = "error CS0234: The type or namespace name 'Foo' does not exist"
    assert ar._failure_match_ok(_entry(), err) is True
    assert ar._failure_match_ok(_entry(failure_recall=False), err) is False
    assert ar._failure_match_ok(_entry(description="unrelated", body="unrelated", name="u"), err) is False


def test_failure_match_ok_by_explicit_triggers_and_entities():
    err = "ValueError: bad shape"
    cmd = "python fish-speech/data_mix/scripts/onset_data_check.py --run"
    note = _entry(slug="onset-note", name="onset-note", description="onset check script fails",
                  body="Run onset_data_check.py standalone to verify.", failure_codes=[],
                  failure_triggers=["onset_data_check.py"])
    assert ar._failure_match_ok(note, err, command=cmd) is True


def test_failure_match_ignores_incidental_body_mentions():
    err = "FileNotFoundError: missing input"
    cmd = "git show HEAD:src/DependencyInjection.cs && python patch.py"
    note = _entry(
        slug="notifications-map", name="notifications-map",
        description="Карта подсистемы уведомлений",
        body="В заметке упомянут src/DependencyInjection.cs и ошибка CS0246 как пример.",
        failure_codes=[], failure_triggers=[],
    )
    assert ar._failure_match_ok(note, err, command=cmd) is False
    err2 = "error CS0246: using directive missing"
    assert ar._failure_match_ok(note, err2, command=cmd) is False
    curated = _entry(
        slug="rider-fallback", name="rider-fallback",
        description="Rider MCP fallback",
        body="Find the live port via PowerShell Get-NetTCPConnection.",
        failure_codes=["ConnectionRefusedError"], failure_triggers=["tools/rider.py"],
    )
    assert ar._failure_match_ok(
        curated, "Exit code 1", command="powershell Get-NetTCPConnection"
    ) is True


# ---------------------------------------------------------------------------
# throttling / caps

def test_action_allowed_cooldown_and_caps():
    cfg = {"action_recall_cooldown_seconds": 60, "action_recall_max_per_turn": 2,
           "action_recall_max_per_session": 8, "action_recall_session_chars": 400}
    state: dict = {}
    assert ar._action_allowed(state, 1, cfg, 100, 1000.0)
    ar._commit_action(state, 1, 100, 1000.0, [], False)
    assert not ar._action_allowed(state, 1, cfg, 100, 1010.0)   # cooldown within turn
    assert ar._action_allowed(state, 2, cfg, 100, 1010.0)       # new turn resets cooldown
    ar._commit_action(state, 2, 100, 1010.0, [], False)
    ar._commit_action(state, 2, 100, 1020.0, [], False)
    assert not ar._action_allowed(state, 2, cfg, 100, 5000.0)   # max_per_turn reached (2)
    assert ar._action_allowed(state, 3, cfg, 100, 5000.0)       # session chars 300 + 100 = 400
    ar._commit_action(state, 3, 100, 5000.0, [], False)
    assert not ar._action_allowed(state, 4, cfg, 1, 9000.0)     # session_chars budget exceeded


def test_failure_match_for_missing_module_uses_module_name():
    note = {
        "slug": "voxdata-note", "name": "voxdata-note",
        "description": "ModuleNotFoundError: No module named 'voxdata' when starting train.py from the wrong directory",
        "body": "Error ModuleNotFoundError: No module named 'voxdata' - run from the repository root.",
        "failure_recall": True, "failure_codes": [], "failure_triggers": [], "_score": 1.0,
    }
    info_bad = ar._failure_info(
        "python scripts/train.py --config configs/lora.yaml",
        "Exit code 1\nTraceback (most recent call last):\n  File \"scripts/train.py\", line 5, in <module>\n    import requests\nModuleNotFoundError: No module named 'requests'\n",
        is_error=True,
    )
    assert info_bad and info_bad["missing_module"] == "requests"
    assert ar._failure_match_ok(note, info_bad["error_signature"], info=info_bad) is False
    info_ok = ar._failure_info(
        "python scripts/train.py --config configs/lora.yaml",
        "Exit code 1\nTraceback (most recent call last):\n  File \"scripts/train.py\", line 5, in <module>\n    import voxdata\nModuleNotFoundError: No module named 'voxdata'\n",
        is_error=True,
    )
    assert info_ok and info_ok["missing_module"] == "voxdata"
    assert ar._failure_match_ok(note, info_ok["error_signature"], info=info_ok) is True
