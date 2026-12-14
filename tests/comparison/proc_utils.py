"""Run R (``conda run ... Rscript``) without leaving orphaned processes behind.

A timeout in ``subprocess.run`` kills only the direct child, which is ``conda``.
The ``Rscript`` process it started keeps running, orphaned.

:func:`run_process_tree` starts the command in a new session (its own process
group). On timeout, ``KeyboardInterrupt`` or any other exception it terminates
the whole group (SIGTERM, a grace period, then SIGKILL), reaps the child and
re-raises. Its return value and the raised :class:`subprocess.TimeoutExpired`
are those of ``subprocess.run(cmd, capture_output=True, text=True, timeout=...)``.
On Windows there are no process groups, so the helper kills only the direct child.

The command runs with ``TZ=UTC``. ricu builds the MIMIC-IV patient-level time
origin in the session's local time zone, while stay and admission origins and
pricu use UTC. Pinning R to UTC makes the reference independent of the machine.

The module has no pytest imports so ``generate_all_refs.py`` can use it too.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence

#: Seconds between SIGTERM and SIGKILL when the process group is terminated.
DEFAULT_GRACE_S = 5.0


def _group_alive(pgid: int) -> bool:
    if sys.platform == "win32":  # pragma: no cover - POSIX-only helper
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover - group exists but is not ours
        return True
    return True


def _signal_group(pgid: int, sig: int) -> None:
    if sys.platform == "win32":  # pragma: no cover - POSIX-only helper
        return
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def kill_process_tree(proc: subprocess.Popen[str], grace_s: float = DEFAULT_GRACE_S) -> None:
    """Terminate *proc* and every process in its group, then reap *proc*.

    *proc* must have been started with ``start_new_session=True`` so that its
    process group id equals its pid and contains all its descendants (unless
    one of them left the group itself). The group is signalled even when *proc*
    has already exited, as its children may still be running.
    """
    if sys.platform == "win32":  # pragma: no cover - no process groups
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        return
    pgid = proc.pid
    _signal_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while True:
        proc.poll()  # reap the leader so it stops counting as a group member
        if not _group_alive(pgid) or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    _signal_group(pgid, signal.SIGKILL)
    proc.wait()


def r_env() -> dict[str, str]:
    """The current environment with ``TZ=UTC`` (see the module docstring)."""
    return {**os.environ, "TZ": "UTC"}


def run_process_tree(
    cmd: Sequence[str],
    *,
    timeout: float | None,
    grace_s: float = DEFAULT_GRACE_S,
    extra_env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """``subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)``,
    but killing the command's whole process tree on timeout or interruption.
    *extra_env* is added to the environment of :func:`r_env`.

    Returns the :class:`subprocess.CompletedProcess` (any return code; no
    ``check``). Raises :class:`subprocess.TimeoutExpired`, carrying the output
    captured so far, after the process group has been terminated.
    """
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**r_env(), **(extra_env or {})},
        start_new_session=sys.platform != "win32",
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:
            # TimeoutExpired (with the partial output), KeyboardInterrupt, ...
            kill_process_tree(proc, grace_s)
            raise
        retcode = proc.poll()
        assert retcode is not None
    return subprocess.CompletedProcess(proc.args, retcode, stdout, stderr)
