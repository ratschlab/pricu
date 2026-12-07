"""Run R (``conda run ... Rscript``) without leaving orphaned processes behind.

``subprocess.run(cmd, timeout=...)`` kills only the direct child on timeout.
For ``conda run -n <env> Rscript ...`` that child is ``conda``; the R process
it started keeps running, orphaned, and can hold a lot of memory indefinitely.

:func:`run_process_tree` is a drop-in for ``subprocess.run(cmd,
capture_output=True, text=True, timeout=...)``: it starts the command in a new
session (its own process group) and, on timeout, ``KeyboardInterrupt`` or any
other exception, terminates the whole group (SIGTERM, a short grace period,
then SIGKILL) before reaping the child and re-raising. The return value and
the raised :class:`subprocess.TimeoutExpired` are those of ``subprocess.run``.

The command runs with ``TZ=UTC``. ricu builds the MIMIC-IV patient-level time
origin as a date in the session's local time zone (stay and admission origins
are UTC), so on a machine outside UTC the R reference would shift every patient
origin by the local offset; pricu works in UTC throughout. Pinning R to UTC makes
the reference independent of the machine.

On Windows there are no process groups to signal; the module imports and the
helper falls back to killing the direct child, as ``subprocess.run`` does.

Plain module (no pytest imports) so ``generate_all_refs.py`` can use it too.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence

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
) -> subprocess.CompletedProcess[str]:
    """``subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)``,
    but killing the command's whole process tree on timeout or interruption.

    Returns the :class:`subprocess.CompletedProcess` (any return code; no
    ``check``). Raises :class:`subprocess.TimeoutExpired`, carrying the output
    captured so far, after the process group has been terminated.
    """
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=r_env(),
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
