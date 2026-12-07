"""Compare two benchmark result files as a Markdown table.

    python benchmarks/compare.py NEW.json BASE.json

One row per (source and its version, workload, threads, n_workers) in either
file: median wall time and peak RSS of the successful runs and the ratio
new/base (below 1 is faster or smaller). A cell without a successful run shows
its status. Different machines, workload definitions or speed settings are
flagged in the header.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Iterable
from pathlib import Path
from typing import Any

KEY = ("source", "source_version", "stage", "workload", "threads", "n_workers")
SETTINGS = ("page_cache", "cpu_governor", "cpus_allowed_list", "mems_allowed_list", "numactl",
            "low_power_mode")  # fmt: skip


def summarize(runs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per cell: run count, statuses, and median/min/max of wall time and peak RSS over ok runs."""
    cells: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in runs:
        cells.setdefault(tuple(r.get(k) for k in KEY), []).append(r)
    out = []
    for key, rs in cells.items():
        ok = [r for r in rs if r["status"] == "ok"]
        row: dict[str, Any] = dict(zip(KEY, key, strict=True))
        row["n"] = len(rs)
        row["n_ok"] = len(ok)
        row["statuses"] = sorted({r["status"] for r in rs})
        row["noisy"] = any(r.get("noisy") for r in rs)
        for metric in ("wall_s", "peak_rss_bytes"):
            vals = [r[metric] for r in ok if r.get(metric) is not None]
            row[metric] = (
                {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}
                if vals
                else None
            )
        rows = {r.get("rows") for r in ok}
        row["rows"] = rows.pop() if len(rows) == 1 else None
        out.append(row)
    return out


def _fmt_s(x: float) -> str:
    return f"{x:.2f}" if x < 100 else f"{x:.0f}"


def _fmt_gb(x: float) -> str:
    return f"{x / 1e9:.2f}"


def _cell(row: dict[str, Any] | None, metric: str) -> tuple[str, float | None]:
    if row is None:
        return "-", None
    stat = row[metric]
    if stat is None:
        return "/".join(row["statuses"]), None
    v = stat["median"]
    return (_fmt_s(v) if metric == "wall_s" else _fmt_gb(v)), v


def _ratio(a: float | None, b: float | None) -> str:
    return f"{a / b:.2f}" if a is not None and b else "-"


def machine_line(res: dict[str, Any]) -> str:
    m, p = res["machine"], res["pricu"]
    hw, os_ = m["hardware"], m["os"]
    commit = (p.get("commit") or "")[:9] + ("-dirty" if p.get("dirty") else "")
    return (
        f"{m['id']}: {hw.get('cpu_model')}, {hw.get('logical_cpus')} CPUs, "
        f"{(hw.get('ram_bytes') or 0) / 2**30:.0f} GiB, {os_.get('name')} {os_.get('version')}; "
        f"pricu {p.get('version')} {commit}, polars {res['deps'].get('polars')}"
    )


def compare(new: dict[str, Any], base: dict[str, Any]) -> str:
    """Markdown comparison of two result files."""
    a = {tuple(r[k] for k in KEY): r for r in summarize(new["runs"])}
    b = {tuple(r[k] for k in KEY): r for r in summarize(base["runs"])}
    lines = [f"- new: {machine_line(new)}", f"- base: {machine_line(base)}"]
    if new["machine"]["id"] != base["machine"]["id"]:
        lines.append("- **different machines: ratios compare hardware as well as code**")
    if new.get("workloads") != base.get("workloads"):
        lines.append("- **workload definitions differ**")
    s_new, s_base = new.get("settings", {}), base.get("settings", {})
    for k in SETTINGS:
        if s_new.get(k) != s_base.get(k):
            lines.append(f"- **{k} differs**: {s_new.get(k)} vs {s_base.get(k)}")
    lines += [
        "",
        "| source | workload | threads | workers | wall s new | base | ratio "
        "| peak GB new | base | ratio | rows |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key in sorted(set(a) | set(b), key=lambda k: tuple(str(x) for x in k)):
        ra, rb = a.get(key), b.get(key)
        src, ver, _, wl, th, nw = key
        if ver:
            src = f"{src} {ver}"
        wa, wa_v = _cell(ra, "wall_s")
        wb, wb_v = _cell(rb, "wall_s")
        ma, ma_v = _cell(ra, "peak_rss_bytes")
        mb, mb_v = _cell(rb, "peak_rss_bytes")
        rows_a, rows_b = (r["rows"] if r else None for r in (ra, rb))
        if rows_a is None and rows_b is None:
            rows = "-"
        else:
            rows = "same" if rows_a == rows_b else f"{rows_a} vs {rows_b}"
        noisy = " (noisy)" if (ra and ra["noisy"]) or (rb and rb["noisy"]) else ""
        lines.append(
            f"| {src} | {wl}{noisy} | {th} | {nw} | {wa} | {wb} | {_ratio(wa_v, wb_v)} "
            f"| {ma} | {mb} | {_ratio(ma_v, mb_v)} | {rows} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("new", type=Path)
    ap.add_argument("base", type=Path)
    args = ap.parse_args(argv)
    print(compare(json.loads(args.new.read_text()), json.loads(args.base.read_text())))


if __name__ == "__main__":
    main()
