"""Synthetic tests for ``proc_utils.run_process_tree`` (no R, no data; unit gate).

The fake "R" command mimics ``conda run ... Rscript``: a shell (the direct
child, like ``conda``) starts a long-lived grandchild (like R) and waits for
it. Both write their PIDs to files so the test can check that nothing
survives. A fixture SIGKILLs any recorded PID left over, so a failing test
does not leak processes.
"""

from __future__ import annotations

import ast
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from .proc_utils import run_process_tree

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")

_TIMEOUT_S = 0.5
_GRACE_S = 0.2


def _gone(pid: int, within_s: float) -> bool:
    """True once *pid* no longer exists (an orphan is reaped by init quickly)."""
    deadline = time.monotonic() + within_s
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def _read_pid(path: Path) -> int:
    deadline = time.monotonic() + 5
    while not (path.exists() and path.read_text().strip()):
        assert time.monotonic() < deadline, f"fake R never wrote {path.name}"
        time.sleep(0.01)
    return int(path.read_text().strip())


@pytest.fixture
def pid_dir(tmp_path: Path) -> Iterator[Path]:
    """Directory for the fake processes' PID files; kills leftovers on teardown."""
    yield tmp_path
    for f in tmp_path.glob("*.pid"):
        try:
            pid = int(f.read_text().strip())
        except ValueError:
            continue
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _fake_r(pid_dir: Path, *, ignore_term: bool = False) -> list[str]:
    """``sh`` (stand-in for ``conda run``) running a ``sleep 300`` grandchild (R)."""
    trap = "trap '' TERM; " if ignore_term else ""
    script = (
        f"{trap}echo $$ > '{pid_dir / 'child.pid'}'; "
        f"sleep 300 & echo $! > '{pid_dir / 'grandchild.pid'}'; wait"
    )
    return ["sh", "-c", script]


def test_timeout_kills_whole_tree(pid_dir: Path) -> None:
    cmd = _fake_r(pid_dir)
    with pytest.raises(subprocess.TimeoutExpired) as exc:
        run_process_tree(cmd, timeout=_TIMEOUT_S, grace_s=_GRACE_S)
    assert exc.value.cmd == cmd
    assert exc.value.timeout == _TIMEOUT_S
    child, grandchild = _read_pid(pid_dir / "child.pid"), _read_pid(pid_dir / "grandchild.pid")
    assert _gone(child, 2), "direct child survived"
    assert _gone(grandchild, 2), "grandchild (the 'R' process) survived the timeout"


def test_timeout_escalates_to_sigkill(pid_dir: Path) -> None:
    """A tree that ignores SIGTERM is SIGKILLed after the grace period."""
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_process_tree(_fake_r(pid_dir, ignore_term=True), timeout=_TIMEOUT_S, grace_s=_GRACE_S)
    assert time.monotonic() - t0 < 3
    assert _gone(_read_pid(pid_dir / "child.pid"), 2)
    assert _gone(_read_pid(pid_dir / "grandchild.pid"), 2)


def test_interrupt_kills_whole_tree(pid_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """KeyboardInterrupt (or any exception) while waiting also kills the tree."""

    def interrupted(self: subprocess.Popen[str], *args: object, **kwargs: object) -> None:
        _read_pid(pid_dir / "grandchild.pid")  # the tree is up
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_process_tree(_fake_r(pid_dir), timeout=60, grace_s=_GRACE_S)
    monkeypatch.undo()
    assert _gone(_read_pid(pid_dir / "child.pid"), 2)
    assert _gone(_read_pid(pid_dir / "grandchild.pid"), 2)


def test_control_plain_subprocess_run_orphans_grandchild(pid_dir: Path) -> None:
    """Control: with plain ``subprocess.run`` the fake does orphan its grandchild."""
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(_fake_r(pid_dir), capture_output=True, text=True, timeout=_TIMEOUT_S)
    assert _gone(_read_pid(pid_dir / "child.pid"), 2)
    assert not _gone(_read_pid(pid_dir / "grandchild.pid"), 0.3)  # killed by the fixture


@pytest.mark.parametrize(
    "script",
    [
        "printf 'line 1\\nline 2\\n'; printf 'warn\\n' >&2",  # success
        "printf 'partial\\n'; printf 'Error in x: boom\\n' >&2; exit 3",  # R error exit
        "exit 0",  # no output
    ],
    ids=["ok", "nonzero", "silent"],
)
def test_completion_matches_subprocess_run(script: str) -> None:
    cmd = ["sh", "-c", script]
    expected = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    got = run_process_tree(cmd, timeout=10)
    assert isinstance(got, subprocess.CompletedProcess)
    assert (got.args, got.returncode, got.stdout, got.stderr) == (
        expected.args,
        expected.returncode,
        expected.stdout,
        expected.stderr,
    )


def test_child_runs_in_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    # R must not depend on the machine's time zone: the child gets TZ=UTC
    # whatever the parent has, and the rest of the environment is passed on.
    monkeypatch.setenv("TZ", "Europe/Zurich")
    monkeypatch.setenv("PRICU_PROC_UTILS_PROBE", "kept")
    got = run_process_tree(
        ["sh", "-c", 'printf "%s %s" "$TZ" "$PRICU_PROC_UTILS_PROBE"'], timeout=10
    )
    assert got.stdout == "UTC kept"


def test_missing_executable_raises_like_subprocess_run() -> None:
    with pytest.raises(FileNotFoundError):
        run_process_tree(["pricu-no-such-binary-xyz"], timeout=10)


# Harness modules that start R. An explicit list (not a glob) so that files a
# downstream build adds to tests/comparison/ are not checked here; modules a
# build deletes are skipped.
_R_CALLER_MODULES = (
    "conftest.py",
    "generate_all_refs.py",
    "test_grid_comparison.py",
    "test_ricu_dict_fixes.py",
)


def test_no_raw_subprocess_calls_for_r() -> None:
    """Every subprocess call in the R-calling harness modules goes through the
    helper, except the ``<conda> --version`` probes (no R child)."""
    offenders = []
    paths = [Path(__file__).parent / name for name in _R_CALLER_MODULES]
    for path in [p for p in paths if p.exists()]:
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
                and node.func.attr in {"run", "Popen", "call", "check_call", "check_output"}
            ):
                continue
            arg = node.args[0] if node.args else None
            is_version_probe = (
                isinstance(arg, ast.List)
                and isinstance(arg.elts[-1], ast.Constant)
                and arg.elts[-1].value == "--version"
            )
            if not is_version_probe:
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"use proc_utils.run_process_tree: {offenders}"
