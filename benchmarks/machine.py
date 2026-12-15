"""Record benchmark hardware, OS, storage, load and settings on macOS and Linux.

Collection needs no root access. Unavailable fields are ``None``. The record
uses the supplied ``id`` and omits host names, user names and absolute paths.
Parsers accept command output as text for fixture tests.
"""

from __future__ import annotations

import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

NETWORK_FS = {
    "nfs", "nfs4", "cifs", "smbfs", "smb3", "afpfs", "webdav", "9p", "lustre", "gpfs",
    "beegfs", "ceph", "glusterfs", "fuse.sshfs", "fuse.glusterfs", "fuse.ceph",
}  # fmt: skip
RAM_FS = {"tmpfs", "ramfs"}
NOISY_BUSY_FRACTION = 0.1
NOISY_MEM_FACTOR = 1.5


def _run(*cmd: str, timeout: float = 30) -> str | None:
    """stdout of *cmd* under the C locale, or ``None`` if it fails."""
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _int(s: str | None) -> int | None:
    try:
        return int(s) if s is not None else None
    except ValueError:
        return None


def _size_bytes(s: str) -> int | None:
    """Parse the leading size of an lscpu cache field to bytes, ignoring any instance count."""
    m = re.match(r"\s*([\d.]+)\s*([KMGT]?)i?B?\b", s)
    if not m:
        return None
    return int(float(m.group(1)) * 1024 ** " KMGT".index(m.group(2) or " "))


# --- Linux parsers -----------------------------------------------------------


def parse_lscpu(text: str) -> dict[str, Any]:
    """CPU facts from plain ``lscpu`` output."""
    kv: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if sep and key.strip() not in kv:
            kv[key.strip()] = val.strip()
    sockets = _int(kv.get("Socket(s)"))
    per_socket = _int(kv.get("Core(s) per socket"))
    per_core = _int(kv.get("Thread(s) per core"))
    mhz = kv.get("CPU max MHz")
    l3 = kv.get("L3 cache") or kv.get("L3")
    l3_total = None
    if l3:
        size = _size_bytes(l3)
        # util-linux < 2.34 prints a bare per-socket size (digits and K). Newer prints the total.
        one_instance = re.fullmatch(r"\d+K", l3.strip())
        l3_total = size * (sockets or 1) if one_instance and size else size
    return {
        "cpu_model": kv.get("Model name"),
        "sockets": sockets,
        "physical_cores": sockets * per_socket if sockets and per_socket else None,
        "logical_cpus": _int(kv.get("CPU(s)")),
        "threads_per_core": per_core,
        "max_mhz": round(float(mhz)) if mhz else None,
        "l3_cache_bytes": l3_total,
        "numa_nodes": _int(kv.get("NUMA node(s)")),
    }


def parse_meminfo(text: str) -> dict[str, int]:
    """``/proc/meminfo`` in bytes."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"(\w+):\s+(\d+)(?:\s+kB)?", line)
        if m:
            out[m.group(1)] = int(m.group(2)) * (1024 if line.rstrip().endswith("kB") else 1)
    return out


def parse_os_release(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        key, sep, val = line.partition("=")
        if sep:
            out[key.strip()] = val.strip().strip('"')
    return out


def parse_proc_stat(text: str, cpus: set[int] | None = None) -> tuple[int, int]:
    """``(busy, total)`` jiffies from ``/proc/stat``: the ``cpu`` line, or the sum over *cpus*."""
    busy = total = 0
    for line in text.splitlines():
        name, *rest = line.split() or [""]
        if cpus is None:
            wanted = name == "cpu"
        else:
            wanted = name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in cpus
        if wanted:
            fields = [int(x) for x in rest[:8]]
            idle = (
                fields[3] + fields[4]
            )  # Count idle and iowait as idle. User time includes guest time.
            busy, total = busy + sum(fields) - idle, total + sum(fields)
    return busy, total


def mount_for(path: str, proc_mounts: str) -> tuple[str, str, str] | None:
    """``(source, mount point, fs type)`` of the mount holding *path* (resolved)."""
    best: tuple[str, str, str] | None = None
    for line in proc_mounts.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        src, mnt, fstype = (
            re.sub(r"\\(\d{3})", lambda m: chr(int(m.group(1), 8)), p) for p in parts[:3]
        )
        inside = path == mnt or path.startswith(mnt.rstrip("/") + "/")
        if inside and (best is None or len(mnt) >= len(best[1])):
            best = (src, mnt, fstype)
    return best


def parse_lsblk(text: str) -> dict[str, Any]:
    """Model and SSD flag of the disk(s) under a device, from ``lsblk -s -n -P -o NAME,TYPE,MODEL,ROTA``."""
    disks = []
    for line in text.splitlines():
        kv = dict(re.findall(r'(\w+)="([^"]*)"', line))
        if kv.get("TYPE") == "disk":
            disks.append(kv)
    if not disks:
        return {"device_model": None, "ssd": None}
    models = sorted({d["MODEL"].strip() for d in disks if d.get("MODEL", "").strip()})
    rota = {d.get("ROTA", "").strip() for d in disks}
    return {
        "device_model": ", ".join(models) or None,
        "ssd": False if "1" in rota else True if rota == {"0"} else None,
    }


def parse_numactl_show(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        key, sep, val = line.partition(":")
        if sep and key.strip() in ("policy", "cpubind", "nodebind", "membind", "preferred"):
            out[key.strip()] = val.strip()
    return out


# --- macOS parsers -----------------------------------------------------------


def parse_vm_stat(text: str) -> dict[str, int]:
    """``vm_stat`` page counts as bytes, keyed by the lower-cased label."""
    m = re.search(r"page size of (\d+) bytes", text)
    page = int(m.group(1)) if m else 4096
    out = {}
    for line in text.splitlines():
        m = re.match(r'"?([^":]+)"?:\s+(\d+)\.?\s*$', line)
        if m:
            out[m.group(1).strip().lower()] = int(m.group(2)) * page
    return out


def mac_mem_used(vm: dict[str, int]) -> int | None:
    """Memory in use as Activity Monitor counts it: app + wired + compressed."""
    try:
        app = vm["anonymous pages"] - vm.get("pages purgeable", 0)
        return app + vm["pages wired down"] + vm["pages occupied by compressor"]
    except KeyError:
        return None


def parse_swapusage(text: str) -> int | None:
    """Swap in use, bytes, from ``sysctl -n vm.swapusage``."""
    m = re.search(r"used = ([\d.]+)([KMG])", text)
    return int(float(m.group(1)) * 1024 ** " KMG".index(m.group(2))) if m else None


def parse_top_idle(text: str) -> float | None:
    """Idle fraction from the last ``CPU usage`` line of ``top -l 2 -n 0 -s 1``."""
    found = re.findall(r"CPU usage:.*?([\d.]+)% idle", text)
    return float(found[-1]) / 100 if found else None


def parse_mount_macos(text: str, mount_point: str) -> tuple[str, bool] | None:
    """``(fs type, local)`` of *mount_point* from ``mount`` output."""
    for line in text.splitlines():
        m = re.match(r"(.+?) on (.+) \(([^)]*)\)$", line)
        if m and m.group(2) == mount_point:
            opts = [o.strip() for o in m.group(3).split(",")]
            return opts[0], "local" in opts
    return None


def parse_df(text: str) -> tuple[str, str] | None:
    """``(device, mount point)`` from ``df -P <path>``."""
    lines = text.strip().splitlines()
    if len(lines) < 2:
        return None
    parts = lines[-1].split()
    return parts[0], " ".join(parts[5:])


# --- collection --------------------------------------------------------------


def _sysctl(*names: str) -> dict[str, str]:
    out = {}
    for n in names:
        v = _run("sysctl", "-n", n)
        if v is not None:
            out[n] = v.strip()
    return out


def _hardware_macos() -> dict[str, Any]:
    s = _sysctl(
        "hw.model", "machdep.cpu.brand_string", "hw.packages", "hw.physicalcpu",
        "hw.logicalcpu", "hw.memsize", "hw.nperflevels", "hw.l3cachesize", "hw.cpufrequency_max",
    )  # fmt: skip
    levels = []
    for i in range(_int(s.get("hw.nperflevels")) or 0):
        p = _sysctl(*(f"hw.perflevel{i}.{k}" for k in ("name", "physicalcpu", "l2cachesize")))
        levels.append(
            {
                "name": p.get(f"hw.perflevel{i}.name"),
                "cores": _int(p.get(f"hw.perflevel{i}.physicalcpu")),
                "l2_cache_bytes": _int(p.get(f"hw.perflevel{i}.l2cachesize")),
            }
        )
    sp: dict[str, Any] = {}
    raw = _run("system_profiler", "SPHardwareDataType", "-json", timeout=60)
    if raw:
        try:
            sp = json.loads(raw)["SPHardwareDataType"][0]
        except (ValueError, KeyError, IndexError):
            sp = {}
    phys, logical = _int(s.get("hw.physicalcpu")), _int(s.get("hw.logicalcpu"))
    freq = _int(s.get("hw.cpufrequency_max"))
    return {
        "model": " ".join(x for x in (sp.get("machine_name"), s.get("hw.model")) if x) or None,
        "cpu_model": s.get("machdep.cpu.brand_string"),
        "sockets": _int(s.get("hw.packages")),
        "physical_cores": phys,
        "core_types": levels or None,
        "logical_cpus": logical,
        "smt": bool(phys and logical and logical > phys),
        "max_mhz": round(freq / 1e6) if freq else None,
        "l3_cache_bytes": _int(s.get("hw.l3cachesize")) or None,
        "numa_nodes": 1,
        "ram_bytes": _int(s.get("hw.memsize")),
        "firmware": sp.get("boot_rom_version"),
    }


def _hardware_linux() -> dict[str, Any]:
    cpu = parse_lscpu(_run("lscpu") or "")
    mem = parse_meminfo(_read("/proc/meminfo") or "")
    smt = _read("/sys/devices/system/cpu/smt/active")
    dmi = [_read(f"/sys/class/dmi/id/{k}") for k in ("sys_vendor", "product_name")]
    tpc = cpu.pop("threads_per_core")
    return {
        "model": " ".join(x for x in dmi if x) or None,
        **cpu,
        "logical_cpus": cpu["logical_cpus"] or os.cpu_count(),
        "smt": smt == "1" if smt is not None else (tpc > 1 if tpc else None),
        "ram_bytes": mem.get("MemTotal"),
        "firmware": _read("/sys/class/dmi/id/bios_version"),
    }


def hardware() -> dict[str, Any]:
    return _hardware_macos() if sys.platform == "darwin" else _hardware_linux()


def os_info() -> dict[str, Any]:
    if sys.platform == "darwin":
        name = (_run("sw_vers", "-productName") or "macOS").strip()
        version = (_run("sw_vers", "-productVersion") or "").strip() or None
        build = (_run("sw_vers", "-buildVersion") or "").strip() or None
    else:
        rel = parse_os_release(_read("/etc/os-release") or "")
        name, version, build = rel.get("NAME", "Linux"), rel.get("PRETTY_NAME"), None
    return {
        "name": name,
        "version": version,
        "build": build,
        "kernel": platform.release(),
        "arch": platform.machine(),
    }


def storage(path: Path) -> dict[str, Any]:
    """File system of *path*: type, network flag, device model, SSD flag, space."""
    real = os.path.realpath(path)
    # A data folder that a first run has yet to create lives on its nearest existing parent's file system.
    while not os.path.exists(real) and os.path.dirname(real) != real:
        real = os.path.dirname(real)
    info: dict[str, Any] = {"fs_type": None, "network": None, "device_model": None, "ssd": None}
    if sys.platform == "darwin":
        df = parse_df(_run("df", "-P", real) or "")
        if df:
            mnt = parse_mount_macos(_run("mount") or "", df[1])
            if mnt:
                info["fs_type"], local = mnt
                info["network"] = not local
            if df[0].startswith("/dev/"):
                info.update(_diskutil(df[0]))
    else:
        m = mount_for(real, _read("/proc/mounts") or "")
        if m:
            src, _, fstype = m
            info["fs_type"] = fstype
            info["network"] = fstype in NETWORK_FS or fstype.startswith("nfs")
            if src.startswith("/dev/"):
                lsblk = _run("lsblk", "-s", "-n", "-P", "-o", "NAME,TYPE,MODEL,ROTA", src)
                info.update(parse_lsblk(lsblk or ""))
    usage = shutil.disk_usage(real)
    info["total_bytes"], info["free_bytes"] = usage.total, usage.free
    return info


def _diskutil(device: str) -> dict[str, Any]:
    def plist(dev: str) -> dict[str, Any]:
        raw = _run("diskutil", "info", "-plist", dev)
        try:
            return plistlib.loads(raw.encode()) if raw else {}
        except plistlib.InvalidFileException:
            return {}

    vol = plist(device)
    stores = vol.get("APFSPhysicalStores") or []
    store = plist(stores[0]["APFSPhysicalStore"]) if stores else vol
    disk = plist(store["ParentWholeDisk"]) if store.get("ParentWholeDisk") else store
    return {
        "device_model": (disk.get("MediaName") or "").strip() or None,
        "ssd": vol.get("SolidState"),
    }


def check_storage(role: str, info: dict[str, Any]) -> None:
    """Refuse a RAM file system, warn on a network file system."""
    if info["fs_type"] in RAM_FS:
        raise SystemExit(f"{role} dir is on {info['fs_type']} (RAM); use a local disk")
    if info["network"]:
        warnings.warn(f"{role} dir is on a network file system ({info['fs_type']})", stacklevel=2)


def busy_cpus() -> tuple[float | None, int]:
    """Return ``(busy, n)``: CPUs busy over the next second among the *n* usable ones.

    On Linux, the affinity mask limits sampling to the run's CPUs, such as
    those on its NUMA node.
    """
    if sys.platform == "darwin":
        idle = parse_top_idle(_run("top", "-l", "2", "-n", "0", "-s", "1") or "")
        n = os.cpu_count() or 1
        return (round((1 - idle) * n, 2) if idle is not None else None), n
    cpus = os.sched_getaffinity(0)
    a = _read("/proc/stat")
    time.sleep(1)
    b = _read("/proc/stat")
    if not a or not b:
        return None, len(cpus)
    (busy0, tot0), (busy1, tot1) = parse_proc_stat(a, cpus), parse_proc_stat(b, cpus)
    return round((busy1 - busy0) / max(tot1 - tot0, 1) * len(cpus), 2), len(cpus)


def load_snapshot() -> dict[str, Any]:
    """Load average, busy and usable CPUs, memory in use and available, swap in use."""
    if sys.platform == "darwin":
        total = _int((_run("sysctl", "-n", "hw.memsize") or "").strip())
        used = mac_mem_used(parse_vm_stat(_run("vm_stat") or ""))
        avail = total - used if total is not None and used is not None else None
        swap = parse_swapusage(_run("sysctl", "-n", "vm.swapusage") or "")
    else:
        mem = parse_meminfo(_read("/proc/meminfo") or "")
        avail = mem.get("MemAvailable")
        used = mem["MemTotal"] - avail if "MemTotal" in mem and avail is not None else None
        swap = mem["SwapTotal"] - mem["SwapFree"] if "SwapTotal" in mem else None
    busy, ncpu = busy_cpus()
    return {
        "loadavg": [round(x, 2) for x in os.getloadavg()],
        "busy_cpus": busy,
        "usable_cpus": ncpu,
        "mem_used_bytes": used,
        "mem_available_bytes": avail,
        "swap_used_bytes": swap,
    }


def is_noisy(snap: dict[str, Any], peak_bytes: int | None) -> bool:
    """Other load above 10 % of the usable CPUs, or free memory below 1.5 x the peak."""
    busy, ncpu, avail = snap["busy_cpus"], snap["usable_cpus"], snap["mem_available_bytes"]
    if busy is not None and busy > NOISY_BUSY_FRACTION * ncpu:
        return True
    return bool(avail is not None and peak_bytes and avail < NOISY_MEM_FACTOR * peak_bytes)


def speed_settings() -> dict[str, Any]:
    """Settings outside pricu that change speed: thread env, governor, NUMA binding, power."""
    out: dict[str, Any] = {"polars_max_threads_env": os.environ.get("POLARS_MAX_THREADS")}
    if sys.platform == "darwin":
        m = re.search(r"lowpowermode\s+(\d)", _run("pmset", "-g") or "")
        out["low_power_mode"] = m.group(1) == "1" if m else None
        return out
    govs = set()
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"):
        g = _read(str(p))
        if g:
            govs.add(g)
    out["cpu_governor"] = ",".join(sorted(govs)) or None
    status = _read("/proc/self/status") or ""
    for key in ("Cpus_allowed_list", "Mems_allowed_list"):
        m = re.search(rf"^{key}:\s*(\S+)", status, re.M)
        out[key.lower()] = m.group(1) if m else None
    show = _run("numactl", "--show")
    out["numactl"] = parse_numactl_show(show) if show else None
    return out


_SOFTWARE_PROBE = r"""
import json, os, subprocess, sys
from importlib import metadata
def v(d):
    try:
        return metadata.version(d)
    except metadata.PackageNotFoundError:
        return None
import polars as pl, pricu
info = {"python": sys.version.split()[0], "polars": pl.__version__, "pyarrow": v("pyarrow"),
        "numpy": v("numpy"),
        "polars_dists": {d: v(d) for d in ("polars", "polars-lts-cpu", "polars-u64-idx",
                         "polars-runtime-32", "polars-runtime-64", "polars-runtime-compat") if v(d)}}
import importlib
from polars import _cpu_check
rt = getattr(_cpu_check, "get_runtime_repr", lambda: None)()
info["polars_runtime"] = rt
flags = getattr(_cpu_check, "_POLARS_FEATURE_FLAGS", None)  # polars < 1.34
if rt:
    try:
        mod = importlib.import_module("_polars_runtime_" + rt.removeprefix("rt"))
        flags = mod.BUILD_FEATURE_FLAGS
    except (ImportError, AttributeError):
        pass
info["polars_build_flags"] = flags
here = os.path.dirname(pricu.__file__)
def git(*a):
    try:
        r = subprocess.run(["git", "-C", here, *a], capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None
top = git("rev-parse", "--show-toplevel")
src = os.path.join(top, "src", "pricu") if top else ""
in_repo = os.path.isdir(src) and os.path.samefile(src, here)  # not a venv inside some repo
commit = os.environ.get("PRICU_BENCH_COMMIT") or (git("rev-parse", "HEAD") if in_repo else None)
dirty = git("status", "--porcelain", "--untracked-files=no") if in_repo else None
print(json.dumps({"deps": info, "pricu": {"version": pricu.__version__, "commit": commit,
                  "dirty": bool(dirty) if dirty is not None else None}}))
"""


def software(python: str) -> dict[str, Any]:
    """``{"deps": ..., "pricu": ...}`` as seen by the interpreter that runs the stages."""
    out = subprocess.run(
        [python, "-c", _SOFTWARE_PROBE], capture_output=True, text=True, check=True, timeout=120
    ).stdout
    result: dict[str, Any] = json.loads(out.strip().splitlines()[-1])
    return result
