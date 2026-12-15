"""benchmarks/: measurement, machine-record parsers, result schema, compare.

The Linux parsers run on fixture strings, so they are tested on any OS.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path.insert(0, str(BENCH))

import compare  # noqa: E402
import machine  # noqa: E402
import measure  # noqa: E402
import run  # noqa: E402
import stages  # noqa: E402

PY = sys.executable

# --- measure ---------------------------------------------------------------


def test_measure_ok_with_result() -> None:
    code = "b = bytearray(50_000_000); b[::4096] = b'x' * len(b[::4096]); print('{\"rows\": 3}')"
    m = measure.measure([PY, "-c", code])
    assert m["status"] == "ok" and m["exit_code"] == 0
    assert m["result"] == {"rows": 3}
    assert m["wall_s"] > 0 and m["user_s"] >= 0
    assert m["peak_rss_bytes"] > 50_000_000
    if sys.platform == "darwin":
        assert m["peak_footprint_bytes"] > 40_000_000
    else:
        assert m["peak_footprint_bytes"] is None


@pytest.mark.parametrize(
    ("code", "status", "exit_code"),
    [
        ("raise SystemExit(3)", "error", 3),
        ('print(\'{"error": "KeyError"}\')', "error", 0),
        ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", "killed", -9),
    ],
)
def test_measure_failures(code: str, status: str, exit_code: int) -> None:
    m = measure.measure([PY, "-c", code])
    assert (m["status"], m["exit_code"]) == (status, exit_code)


def test_measure_wall_time() -> None:
    m = measure.measure([PY, "-c", "import time; time.sleep(1)"])
    assert m["status"] == "ok" and 1.0 <= m["wall_s"] < 5


def test_measure_timeout() -> None:
    m = measure.measure([PY, "-c", "import time; time.sleep(30)"], timeout=0.5)
    assert m["status"] == "timeout"
    assert m["wall_s"] < 10
    assert m["limit"]["timeout_s"] == 0.5


def test_measure_mem_limit() -> None:
    pytest.importorskip("psutil")
    code = (
        "b = bytearray(400_000_000); b[::4096] = b'x' * len(b[::4096]); import time; time.sleep(30)"
    )
    m = measure.measure([PY, "-c", code], mem_limit_bytes=200_000_000, trace_interval=0.1)
    assert m["status"] == "killed_memory"
    assert m["peak_rss_sampled_bytes"] > 200_000_000 and m["trace"]


def test_maxrss_units() -> None:
    assert measure.maxrss_bytes(2048, "darwin") == 2048
    assert measure.maxrss_bytes(2048, "linux") == 2048 * 1024


def test_last_json_object() -> None:
    assert measure.last_json_object('noise\n{"a": 1}\n[1]\nmore') == {"a": 1}
    assert measure.last_json_object("no json") is None


# --- machine: Linux fixtures -----------------------------------------------

LSCPU_2404 = """\
Architecture:             x86_64
  CPU op-mode(s):         32-bit, 64-bit
CPU(s):                   40
  On-line CPU(s) list:    0-39
Vendor ID:                GenuineIntel
  Model name:             Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz
    CPU family:           6
    Thread(s) per core:   2
    Core(s) per socket:   10
    Socket(s):            2
    CPU(s) scaling MHz:   61%
    CPU max MHz:          3400.0000
    CPU min MHz:          1200.0000
Virtualization features:
  Virtualization:         VT-x
Caches (sum of all):
  L1d:                    640 KiB (20 instances)
  L2:                     5 MiB (20 instances)
  L3:                     50 MiB (2 instances)
NUMA:
  NUMA node(s):           2
  NUMA node0 CPU(s):      0-9,20-29
  NUMA node1 CPU(s):      10-19,30-39
"""

LSCPU_OLD = """\
CPU(s):              40
Thread(s) per core:  2
Core(s) per socket:  10
Socket(s):           2
NUMA node(s):        2
Model name:          Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz
CPU max MHz:         3400.0000
L3 cache:            25600K
"""


def test_parse_lscpu() -> None:
    cpu = machine.parse_lscpu(LSCPU_2404)
    assert cpu == {
        "cpu_model": "Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz",
        "sockets": 2,
        "physical_cores": 20,
        "logical_cpus": 40,
        "threads_per_core": 2,
        "max_mhz": 3400,
        "l3_cache_bytes": 50 * 2**20,
        "numa_nodes": 2,
    }
    assert machine.parse_lscpu(LSCPU_OLD)["l3_cache_bytes"] == 50 * 2**20
    assert machine.parse_lscpu("")["sockets"] is None


def test_parse_meminfo() -> None:
    mem = machine.parse_meminfo(
        "MemTotal:       527952780 kB\nMemAvailable:   436000000 kB\n"
        "SwapTotal:       8388604 kB\nSwapFree:        8000000 kB\nHugePages_Total:       0\n"
    )
    assert mem["MemTotal"] == 527952780 * 1024
    assert mem["SwapTotal"] - mem["SwapFree"] == 388604 * 1024
    assert mem["HugePages_Total"] == 0


def test_parse_os_release() -> None:
    rel = machine.parse_os_release(
        'NAME="Ubuntu"\nVERSION_ID="24.04"\nPRETTY_NAME="Ubuntu 24.04.5 LTS"\n'
    )
    assert rel["PRETTY_NAME"] == "Ubuntu 24.04.5 LTS" and rel["NAME"] == "Ubuntu"


def test_parse_proc_stat() -> None:
    a = "cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 60 0 30 400 10 0 0 0 0 0\ncpu1 40 0 20 400 40 0 0 0 0 0\nintr 5\n"
    assert machine.parse_proc_stat(a) == (150, 1000)
    assert machine.parse_proc_stat(a, {0}) == (90, 500)
    assert machine.parse_proc_stat(a, {0, 1}) == (150, 1000)
    assert machine.parse_proc_stat("cpu  200 0 100 1500 100 0 0 0 0 0\n") == (300, 1900)


PROC_MOUNTS = """\
sysfs /sys sysfs rw,nosuid 0 0
/dev/mapper/vg0-root / ext4 rw,relatime 0 0
tmpfs /tmp tmpfs rw,nosuid,nodev 0 0
nas01:/export/shared /shared nfs4 rw,relatime,vers=4.2 0 0
/dev/sdb1 /scratch xfs rw,relatime 0 0
/dev/sdc1 /mnt/my\\040data ext4 rw 0 0
"""


@pytest.mark.parametrize(
    ("path", "fstype", "src"),
    [
        ("/shared/u/data", "nfs4", "nas01:/export/shared"),
        ("/tmp/x", "tmpfs", "tmpfs"),
        ("/scratch/raw/mimic", "xfs", "/dev/sdb1"),
        ("/scratch", "xfs", "/dev/sdb1"),
        ("/scratchy/x", "ext4", "/dev/mapper/vg0-root"),
        ("/mnt/my data/f", "ext4", "/dev/sdc1"),
    ],
)
def test_mount_for(path: str, fstype: str, src: str) -> None:
    m = machine.mount_for(path, PROC_MOUNTS)
    assert m is not None and (m[0], m[2]) == (src, fstype)


def test_parse_lsblk() -> None:
    lvm = (
        'NAME="vg0-root" TYPE="lvm" MODEL="" ROTA="0"\n'
        'NAME="sda2" TYPE="part" MODEL="" ROTA="0"\n'
        'NAME="sda" TYPE="disk" MODEL="Samsung SSD 860  " ROTA="0"\n'
    )
    assert machine.parse_lsblk(lvm) == {"device_model": "Samsung SSD 860", "ssd": True}
    raid = (
        'NAME="md0" TYPE="raid1" MODEL="" ROTA="0"\n'
        'NAME="sda" TYPE="disk" MODEL="INTEL SSDSC2KB48" ROTA="0"\n'
        'NAME="sdb" TYPE="disk" MODEL="ST4000NM" ROTA="1"\n'
    )
    assert machine.parse_lsblk(raid) == {"device_model": "INTEL SSDSC2KB48, ST4000NM", "ssd": False}
    assert machine.parse_lsblk("") == {"device_model": None, "ssd": None}


def test_parse_numactl_show() -> None:
    text = "policy: bind\npreferred node: 0\nphyscpubind: 0 1 2\ncpubind: 0 \nnodebind: 0 \nmembind: 0 \n"
    assert machine.parse_numactl_show(text) == {
        "policy": "bind",
        "cpubind": "0",
        "nodebind": "0",
        "membind": "0",
    }


# --- machine: macOS fixtures -----------------------------------------------

VM_STAT = """\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                 12902872.
Pages active:                                1085239.
Pages wired down:                             313507.
Pages purgeable:                               40460.
"Translation faults":                    41825352368.
Anonymous pages:                             1068944.
Pages occupied by compressor:                  92203.
"""


def test_parse_vm_stat() -> None:
    vm = machine.parse_vm_stat(VM_STAT)
    assert vm["pages free"] == 12902872 * 16384
    assert vm["translation faults"] == 41825352368 * 16384
    used = machine.mac_mem_used(vm)
    assert used == (1068944 - 40460 + 313507 + 92203) * 16384
    assert machine.mac_mem_used({}) is None


def test_mac_small_parsers() -> None:
    swap = "total = 2048.00M  used = 1536.50M  free = 511.50M  (encrypted)"
    assert machine.parse_swapusage(swap) == int(1536.5 * 2**20)
    top = "CPU usage: 0.96% user, 4.23% sys, 94.80% idle \nCPU usage: 0.90% user, 1.31% sys, 97.77% idle \n"
    assert machine.parse_top_idle(top) == pytest.approx(0.9777)
    mount = (
        "/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)\n"
        "/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled, nobrowse)\n"
        "//u@nas/share on /Volumes/share (smbfs, nodev, nosuid, mounted by u)\n"
    )
    assert machine.parse_mount_macos(mount, "/System/Volumes/Data") == ("apfs", True)
    assert machine.parse_mount_macos(mount, "/Volumes/share") == ("smbfs", False)
    df = (
        "Filesystem   512-blocks       Used Available Capacity  Mounted on\n"
        "/dev/disk3s5 7805330720 7095325752 603535520    93%    /System/Volumes/Data\n"
    )
    assert machine.parse_df(df) == ("/dev/disk3s5", "/System/Volumes/Data")


# --- machine: checks and live collection -----------------------------------


def test_check_storage() -> None:
    base = {"device_model": None, "ssd": None}
    with pytest.raises(SystemExit, match="tmpfs"):
        machine.check_storage("data", {**base, "fs_type": "tmpfs", "network": False})
    with pytest.warns(UserWarning, match="network"):
        machine.check_storage("data", {**base, "fs_type": "nfs4", "network": True})
    machine.check_storage("data", {**base, "fs_type": "ext4", "network": False})


def test_is_noisy() -> None:
    quiet = {"busy_cpus": 0.5, "usable_cpus": 32, "mem_available_bytes": 100 * 10**9}
    assert not machine.is_noisy(quiet, 10 * 10**9)
    assert machine.is_noisy({**quiet, "busy_cpus": 4.0}, None)
    assert not machine.is_noisy({**quiet, "busy_cpus": 4.0, "usable_cpus": 64}, None)
    assert machine.is_noisy(quiet, 70 * 10**9)


def test_live_collection(tmp_path: Path) -> None:
    hw = machine.hardware()
    assert hw["logical_cpus"] and hw["ram_bytes"]
    assert machine.os_info()["kernel"]
    st = machine.storage(tmp_path)
    assert st["fs_type"] and st["free_bytes"] > 0
    # a data folder the first run has yet to create (download on a cache miss)
    assert machine.storage(tmp_path / "not" / "yet")["free_bytes"] > 0
    snap = machine.load_snapshot()
    assert len(snap["loadavg"]) == 3
    sw = machine.software(PY)
    assert sw["pricu"]["version"] and sw["deps"]["polars"]


# --- run: result schema without data ---------------------------------------

RUN_KEYS = {
    "source", "source_version", "stage", "workload", "threads", "n_workers", "repeat",
    "status", "exit_code", "wall_s", "user_s", "sys_s", "peak_rss_bytes",
    "peak_footprint_bytes", "limit", "rows", "cols", "detail", "load_before", "noisy",
}  # fmt: skip


def test_result_schema(tmp_path: Path) -> None:
    # No imported source: the stage fails, and the error run must still be a full record.
    out = tmp_path / "res.json"
    run.main(
        ["--id", "test-box", "--sources", "mimic", "--workloads", "load_hr", "--threads", "1",
         "--repeats", "1", "--data-dir", str(tmp_path), "--out", str(out), "--no-warm"]
    )  # fmt: skip
    text = out.read_text()
    assert str(tmp_path) not in text  # no paths in results
    res = json.loads(text)
    assert res["schema"] == run.SCHEMA
    assert set(res) >= {"created", "pricu", "deps", "machine", "settings", "workloads", "runs"}
    m = res["machine"]
    assert m["id"] == "test-box"
    assert set(m) == {"id", "hardware", "os", "storage", "load", "noisy"}
    assert set(m["load"]) == {"start", "end"}
    assert set(m["storage"]) == {"data"}
    (r,) = res["runs"]
    assert set(r) == RUN_KEYS
    assert r["status"] == "error" and r["detail"]["error"]
    assert set(r["detail"]) == {"workload", "error", "where"}
    (s,) = res["summary"]
    assert (s["n"], s["n_ok"], s["wall_s"]) == (1, 0, None)


def test_workloads_file() -> None:
    wl = stages.load_workloads()
    assert set(wl) == {"import", "load_hr", "load_leaf20", "load_sofa", "grid"}
    leaf20 = wl["load_leaf20"]["concepts"]
    assert len(set(leaf20)) == 20
    assert wl["grid"]["concepts"] == [*leaf20, "sofa"]


def test_link_raw_skips_import_outputs(tmp_path: Path) -> None:
    raw = tmp_path / "raw" / "mimic_demo" / "v1_4"
    raw.mkdir(parents=True)
    for name in ("ADMISSIONS.csv", "admissions.parquet", ".pricu_stream_x", ".pricu_source.json"):
        (raw / name).write_text("")
    (raw / "chartevents").mkdir()
    n, folder = stages.link_raw("mimic_demo", tmp_path / "raw", tmp_path / "scratch")
    assert folder == tmp_path / "scratch" / "mimic_demo" / "v1_4"
    linked = sorted(p.name for p in folder.iterdir() if p.is_symlink())
    assert (n, linked) == (1, ["ADMISSIONS.csv"])
    assert json.loads((folder / ".pricu_source.json").read_text())["state"] == "raw"


# --- compare ---------------------------------------------------------------


def _result(mid: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "machine": {"id": mid, "hardware": {"cpu_model": "cpu", "logical_cpus": 8,
                    "ram_bytes": 2**34}, "os": {"name": "Linux", "version": "x"}},
        "pricu": {"version": "0.1.0", "commit": "abcdef0123", "dirty": False},
        "deps": {"polars": "2.2.0"},
        "runs": runs,
    }  # fmt: skip


def _run(wall: float, rss: int, status: str = "ok", rows: int = 10) -> dict[str, Any]:
    return {"source": "mimic_demo", "stage": "load", "workload": "load_hr", "threads": 8,
            "n_workers": 1, "wall_s": wall, "peak_rss_bytes": rss, "status": status,
            "rows": rows, "noisy": False}  # fmt: skip


def test_summarize() -> None:
    (s,) = compare.summarize([_run(1, 100), _run(3, 300), _run(2, 200), _run(9, 900, "timeout")])
    assert s["n"] == 4 and s["n_ok"] == 3
    assert s["wall_s"] == {"median": 2, "min": 1, "max": 3}
    assert s["statuses"] == ["ok", "timeout"] and s["rows"] == 10


def test_compare_table() -> None:
    new = _result("box", [_run(1.0, 2 * 10**9)])
    base = _result("box", [_run(2.0, 4 * 10**9)])
    md = compare.compare(new, base)
    row = next(line for line in md.splitlines() if line.startswith("| mimic_demo"))
    assert "| 1.00 | 2.00 | 0.50 | 2.00 | 4.00 | 0.50 | same |" in row
    assert "different machines" not in md
    other = compare.compare(new, _result("other", [_run(2.0, 1, "timeout", rows=11)]))
    assert "different machines" in other
    assert "| timeout | - |" in other and "10 vs None" in other


# --- smoke on demo data (integration) --------------------------------------

_RAW = os.environ.get("PRICU_TEST_DATA")


@pytest.mark.integration
@pytest.mark.skipif(
    not (_RAW and (Path(_RAW) / "mimic_demo").is_dir()),
    reason="needs mimic_demo in PRICU_TEST_DATA",
)
def test_smoke_import_and_load(tmp_path: Path) -> None:
    assert _RAW is not None
    out = tmp_path / "res.json"
    run.main(
        ["--id", "smoke", "--sources", "mimic_demo", "--workloads", "import", "--threads", "2",
         "--repeats", "1", "--raw-dir", _RAW, "--scratch-dir", str(tmp_path), "--keep-import",
         "--out", str(out), "--no-warm"]
    )  # fmt: skip
    (r,) = json.loads(out.read_text())["runs"]
    assert r["status"] == "ok" and r["rows"] > 0 and r["detail"]["tables"] > 0
    (imported,) = tmp_path.glob("mimic_demo_*")
    cmd = [PY, str(BENCH / "stages.py"), "run", "load_hr", "--source", "mimic_demo",
           "--data-dir", str(imported)]  # fmt: skip
    m = measure.measure(cmd, env={**os.environ, "POLARS_MAX_THREADS": "2"})
    assert m["status"] == "ok" and m["result"]["rows"] > 0 and m["result"]["polars_threads"] == 2
