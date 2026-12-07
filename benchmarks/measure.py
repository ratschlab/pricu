"""Run any command in a fresh process and measure it.

Records wall time, user and system CPU time and peak RSS (``ru_maxrss`` from
``wait4``, in bytes) of the child. On macOS also the lifetime peak memory
footprint, which counts compressed memory (what ``/usr/bin/time -l`` prints).
Optional: a timeout, and with psutil a best-effort memory cap and RSS trace
(tree RSS sampled every 0.5 s). The last JSON object the command prints on
stdout is returned as ``result``.

Knows nothing about pricu, so it times R scripts the same way::

    python benchmarks/measure.py --timeout 3600 -- Rscript bench_load.R ...
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import importlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any

STATUSES = ("ok", "error", "timeout", "killed_memory", "killed")


def maxrss_bytes(ru_maxrss: int, platform: str = sys.platform) -> int:
    """``ru_maxrss`` in bytes: macOS reports bytes, Linux KiB."""
    return ru_maxrss if platform == "darwin" else ru_maxrss * 1024


def last_json_object(text: str) -> dict[str, Any] | None:
    """The last line of *text* that parses as a JSON object."""
    for line in reversed(text.strip().splitlines()):
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _tree_rss(pid: int) -> int:
    psutil = importlib.import_module("psutil")
    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return int(total)


RUSAGE_INFO_V4 = 4


class _RusageInfoV4(ctypes.Structure):
    # struct rusage_info_v4 in <sys/resource.h>: a 16-byte uuid, then 35 uint64
    # fields; ri_lifetime_max_phys_footprint is field 29 (index 28).
    _fields_ = (
        ("uuid", ctypes.c_uint8 * 16),
        ("before", ctypes.c_uint64 * 28),
        ("lifetime_max_phys_footprint", ctypes.c_uint64),
        ("after", ctypes.c_uint64 * 6),
    )


def _wait_exit(pid: int) -> bool:
    """Block until *pid* exits without reaping it; ``False`` if that is not possible."""
    if sys.platform == "darwin":
        import select

        kq = select.kqueue()
        ev = select.kevent(
            pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT, select.KQ_NOTE_EXIT
        )
        try:
            events = kq.control([ev], 1, None)
        except ProcessLookupError:
            return True  # exited before we registered (still unreaped)
        except OSError:
            return False
        finally:
            kq.close()
        if events and events[0].flags & select.KQ_EV_ERROR:
            return bool(events[0].data == errno.ESRCH)
        return bool(events)
    if hasattr(os, "waitid"):
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
        return True
    return False


def _footprint(pid: int) -> int | None:
    """Lifetime peak footprint of an exited, unreaped child (macOS)."""
    if sys.platform != "darwin":
        return None
    info = _RusageInfoV4()
    if ctypes.CDLL(None).proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        return None
    return int(info.lifetime_max_phys_footprint)


def _kill(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def measure(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    timeout: float | None = None,
    mem_limit_bytes: int | None = None,
    trace_interval: float | None = None,
    stderr: IO[Any] | None = None,
) -> dict[str, Any]:
    """Run *cmd* once and return its measurements (see the module docstring).

    ``status`` is ``ok``, ``error`` (non-zero exit, or the result has an
    ``error`` key), ``timeout``, ``killed_memory`` (over *mem_limit_bytes*) or
    ``killed`` (a signal from outside, e.g. the OOM killer). *stderr* defaults
    to the caller's stderr.
    """
    sampling = mem_limit_bytes is not None or trace_interval is not None
    if sampling:
        importlib.import_module("psutil")  # fail early if missing
    interval = trace_interval or 0.5
    trace: list[tuple[float, int]] = []
    peak_sampled = 0
    reason: list[str] = []

    with tempfile.TemporaryDirectory(prefix="pricu_measure_") as tmp:
        out_path = Path(tmp) / "stdout"
        footprint = None
        done = threading.Event()
        lock = threading.Lock()  # no kill once the child has exited (its pid may be reused)
        with open(out_path, "wb") as out:
            start = time.perf_counter()
            proc = subprocess.Popen(
                list(cmd), stdout=out, stderr=stderr, env=env, cwd=cwd, start_new_session=True
            )

            def watch() -> None:
                nonlocal peak_sampled
                while True:
                    elapsed = time.perf_counter() - start
                    over = None
                    if timeout is not None and elapsed > timeout:
                        over = "timeout"
                    elif sampling:
                        rss = _tree_rss(proc.pid)
                        peak_sampled = max(peak_sampled, rss)
                        if trace_interval is not None:
                            trace.append((round(elapsed, 2), rss))
                        if mem_limit_bytes is not None and rss > mem_limit_bytes:
                            over = "killed_memory"
                    with lock:
                        if done.is_set():
                            return
                        if over:
                            reason.append(over)
                            _kill(proc.pid)
                            return
                    left = timeout - elapsed if timeout is not None else interval
                    done.wait(max(0.01, min(interval, left)))

            watcher = threading.Thread(target=watch, daemon=True)
            if timeout is not None or sampling:
                watcher.start()
            try:
                exited = _wait_exit(proc.pid)
                if exited:
                    wall = time.perf_counter() - start
                    footprint = _footprint(proc.pid)
                with lock:
                    done.set()
                _, wait_status, ru = os.wait4(proc.pid, 0)
                if not exited:
                    wall = time.perf_counter() - start
            except BaseException:
                _kill(proc.pid)
                proc.wait()
                raise
            finally:
                done.set()
            if watcher.is_alive():
                watcher.join()
        proc.returncode = exit_code = os.waitstatus_to_exitcode(wait_status)
        stdout = out_path.read_text(errors="replace")

    result = last_json_object(stdout)
    if reason:
        status = reason[0]
    elif exit_code < 0:
        status = "killed"
    elif exit_code != 0 or (result is not None and "error" in result):
        status = "error"
    else:
        status = "ok"
    rec: dict[str, Any] = {
        "status": status,
        "exit_code": exit_code,
        "wall_s": round(wall, 4),
        "user_s": round(ru.ru_utime, 4),
        "sys_s": round(ru.ru_stime, 4),
        "peak_rss_bytes": maxrss_bytes(ru.ru_maxrss),
        "peak_footprint_bytes": footprint,
        "result": result,
        "limit": {"timeout_s": timeout, "mem_bytes": mem_limit_bytes},
    }
    if sampling:
        rec["peak_rss_sampled_bytes"] = peak_sampled
    if trace_interval is not None:
        rec["trace"] = trace
    return rec


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--timeout", type=float, help="seconds")
    ap.add_argument(
        "--mem-limit-gb", type=float, help="kill above this sampled tree RSS (needs psutil)"
    )
    ap.add_argument("--trace", type=float, metavar="S", help="sample RSS every S s (needs psutil)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command ...")
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("no command given")
    limit = int(args.mem_limit_gb * 1e9) if args.mem_limit_gb else None
    rec = measure(cmd, timeout=args.timeout, mem_limit_bytes=limit, trace_interval=args.trace)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
