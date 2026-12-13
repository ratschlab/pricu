"""The comparison record of a lane run: what was compared, against which ricu.

One deterministic JSON file per pytest run (``PRICU_COMPARISON_RECORD``,
default ``<cache>/comparison_record.json``), written at the end of the
session. It lists per dataset:

- pricu: key, version, lane folder, its marker, the import marker's state and
  checks, the configuration digest, the bound raw inputs, and the reference,
  id-table and grid cache keys with whether each was a cache hit.
- R: what a probe found in the lane's R environment after the source's
  patches: R and ricu versions, package origin, ``PRICU_RICU_PATCHES``,
  ``RICU_CONFIG_PATH`` with the hashes of its JSON files, the user's R profile
  and the files sourced before the probe with their hashes, and the hash of
  every ricu function that differs from the installed package. The probe
  reads no data: every data path it gets is an empty folder.
- the configuration check: ricu's data-source configuration against pricu's,
  field by field. ``url`` and row counts are listed. Any other difference
  fails the run unless an entry of ``ricu_config_allow.json`` names its path.
- row-count and parsing warnings of R imports that ran in the session, as
  configured table names and counts.

Keys are sorted and no time is recorded, so two records compare with ``diff``.
Plain module (no pytest imports).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pricu.config.loader import (
    _normalize_src,
    _overlay_paths,
    _read_src_json,
    _resolve_versions,
    src_cfg_path,
)
from pricu.config.models import SourceConfig
from pricu.data.marker import config_digest, read_marker
from pricu.data.paths import src_cfg_dir
from tests.comparison.lane import adopted, note, write_json

RECORD_ENV = "PRICU_COMPARISON_RECORD"
READONLY_ENV = "PRICU_R_REFERENCES_READONLY"
SCHEMA = 1

_HERE = Path(__file__).parent
SCRIPTS_DIR = _HERE / "r_scripts"
PROBE_SCRIPT = SCRIPTS_DIR / "probe_ricu.R"
PROBE_PROFILE = SCRIPTS_DIR / "probe_profile.R"
ALLOW_FILE = _HERE / "ricu_config_allow.json"
_REPO = _HERE.parents[1]

# Version-scoped fields: they tell versions apart, so they are listed, not checked.
_LISTED_RE = re.compile(r"url|tables\.[^.]+\.num_rows")

# ricu's own warnings (warn_ricu), from the start of a line, after R's optional
# "Warning message:" or "<n>: " prefix. The listed values of a parsing problem
# are indented bullets, so a quoted value does not start such a line.
_PREFIX = r"^[ \t]*(?:Warning(?: message)?:[ \t]*)?(?:\d+:[ \t]*)?"
_ROW_WARNING_RE = re.compile(
    _PREFIX + r"expected\s+(\d+)\s+rows\s+but\s+got\s+(\d+)\s+rows\s+for\s+table\s+`([^`\s]+)`",
    re.MULTILINE,
)
_PARSE_WARNING_RE = re.compile(
    _PREFIX + r"Encountered\s+parsing\s+problems\s+for\s+file\s+(\S+):", re.MULTILINE
)


def parse_readonly(raw: str | None) -> bool:
    """Parse ``PRICU_R_REFERENCES_READONLY``: unset, empty or ``0`` -> False, ``1`` -> True."""
    if raw is None or raw.strip() in ("", "0"):
        return False
    if raw.strip() == "1":
        return True
    raise ValueError(f"{READONLY_ENV} must be 0 or 1, got {raw!r}")


def readonly() -> bool:
    """Whether missing or stale R references fail instead of being generated."""
    return parse_readonly(os.environ.get(READONLY_ENV))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Configuration check
# ---------------------------------------------------------------------------


def _canonical(value: Any) -> Any:
    """A JSON value as R round-trips it: one-element arrays as scalars, ``[]`` as ``{}``.

    R does not distinguish a scalar from a vector of length one, nor an empty
    list from an empty object, so these differences carry no meaning.
    """
    if isinstance(value, list):
        if len(value) == 1:
            return _canonical(value[0])
        if not value:
            return {}
        return [_canonical(v) for v in value]
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items()}
    return value


def _kind(value: Any) -> str:
    """JSON type of a value. Booleans are not numbers, though Python compares them as such."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int | float):
        return "number"
    return type(value).__name__


def _same(a: Any, b: Any) -> bool:
    if _kind(a) != _kind(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _diff(ricu: Any, pricu: Any, path: str, out: dict[str, str]) -> None:
    if isinstance(ricu, dict) and isinstance(pricu, dict):
        for key in sorted(ricu.keys() | pricu.keys()):
            sub = f"{path}.{key}" if path else key
            if key not in pricu:
                out[sub] = "ricu only"
            elif key not in ricu:
                out[sub] = "pricu only"
            else:
                _diff(ricu[key], pricu[key], sub, out)
    elif not _same(ricu, pricu):
        out[path] = "differs"


def config_differences(ricu: Mapping[str, Any], pricu: Mapping[str, Any]) -> dict[str, str]:
    """Paths where two data-source configurations differ, with the kind of difference."""
    out: dict[str, str] = {}
    _diff(
        _canonical(_normalize_src(dict(ricu))),
        _canonical(_normalize_src({k: v for k, v in pricu.items() if k != "version"})),
        "",
        out,
    )
    return out


def _at(raw: Any, path: str) -> Any:
    for part in path.split("."):
        if not isinstance(raw, dict) or part not in raw:
            return None
        raw = raw[part]
    return raw


def check_config(
    ricu: Mapping[str, Any] | None, pricu: Mapping[str, Any], allow: Mapping[str, str]
) -> dict[str, Any]:
    """Compare ricu's configuration of a dataset with pricu's, field by field.

    Args:
        ricu: The configuration ricu loaded, ``None`` if it has none.
        pricu: pricu's resolved configuration of the lane's version.
        allow: Accepted differences, by exact path, with the reason.

    Returns:
        ``listed`` (version-scoped fields: both values), ``allowed`` (path:
        reason), ``failed`` (path: kind), ``unused_allow`` and ``ok``.
    """
    if ricu is None:
        return {
            "ok": False,
            "failed": {"": "ricu has no configuration of this dataset"},
            "listed": {},
            "allowed": {},
            "unused_allow": sorted(allow),
        }
    found = config_differences(ricu, pricu)
    listed = {
        p: {"ricu": _at(ricu, p), "pricu": _at(pricu, p)} for p in found if _LISTED_RE.fullmatch(p)
    }
    rest = {p: kind for p, kind in found.items() if p not in listed}
    allowed = {p: allow[p] for p in rest if p in allow}
    failed = {p: kind for p, kind in rest.items() if p not in allow}
    return {
        "ok": not failed,
        "failed": failed,
        "listed": listed,
        "allowed": allowed,
        "unused_allow": sorted(p for p in allow if p not in rest),
    }


def load_allow(path: Path = ALLOW_FILE) -> dict[str, dict[str, str]]:
    """Accepted configuration differences per dataset: ``{family: {path: reason}}``."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


def pricu_raw_config(cfg: SourceConfig) -> dict[str, Any]:
    """pricu's resolved configuration of *cfg* as JSON (base file merged with its overlay)."""
    base = src_cfg_path(cfg.name)
    overlays = _overlay_paths(base)
    if not overlays:
        return _read_src_json(base)
    return _resolve_versions(base, overlays)[str(cfg.version)]


# ---------------------------------------------------------------------------
# R probe
# ---------------------------------------------------------------------------

Runner = Callable[[list[str], Mapping[str, str]], "subprocess.CompletedProcess[str]"]


def probe_env() -> dict[str, str]:
    """Environment additions for the probe: its R profile, chained to the user's own."""
    user = os.environ.get("R_PROFILE_USER")
    if not user:
        for candidate in (Path.cwd() / ".Rprofile", Path.home() / ".Rprofile"):
            if candidate.is_file():
                user = str(candidate)
                break
    return {"R_PROFILE_USER": str(PROBE_PROFILE), "PRICU_PROBE_USER_PROFILE": user or ""}


def _rel(path: str) -> str:
    """A path inside the repository relative to it, so records of two checkouts compare."""
    p = Path(path)
    try:
        return p.resolve().relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        return path


def _config_path_files(value: str | None) -> dict[str, dict[str, str]]:
    """SHA-256 of the JSON files in the folders of ``RICU_CONFIG_PATH``, which ricu reads.

    Other files are skipped, and links are neither followed nor read: they can
    lead to data.
    """
    out: dict[str, dict[str, str]] = {}
    for d in (value or "").split(","):
        if not d:
            continue
        folder = Path(d)
        found: dict[str, str] = {}
        if folder.is_dir():
            for parent, _dirs, names in os.walk(folder):  # does not enter linked folders
                for name in names:
                    p = Path(parent) / name
                    if not name.endswith(".json"):
                        continue
                    rel = p.relative_to(folder).as_posix()
                    if p.is_symlink():
                        found[rel] = "link, not read"
                    elif p.is_file():
                        found[rel] = sha256_file(p)
        out[d] = dict(sorted(found.items()))
    return out


def _file_entry(path: str) -> dict[str, Any]:
    p = Path(path)
    return {"path": _rel(path), "sha256": sha256_file(p) if p.is_file() else None}


def summarize_probe(
    raw: Mapping[str, Any], wrapper: str | None = None, user_profile: str | None = None
) -> tuple[dict[str, Any], Any]:
    """The R side of the record from a probe's output, and ricu's configuration.

    Function texts are reduced to their SHA-256. The source's wrapper, the
    user's R profile, the files sourced before the probe and the JSON files of
    ``RICU_CONFIG_PATH`` are hashed here.
    """
    env = raw.get("env") or {}
    sourced = [s for s in (raw.get("sourced") or []) if Path(s).resolve() != PROBE_SCRIPT.resolve()]
    r_side = {
        "r_version": raw.get("r_version"),
        "ricu_version": raw.get("ricu_version"),
        "origin": raw.get("origin") or {},
        "PRICU_RICU_PATCHES": env.get("PRICU_RICU_PATCHES"),
        "RICU_CONFIG_PATH": env.get("RICU_CONFIG_PATH"),
        "RICU_CONFIG_PATH_files": _config_path_files(env.get("RICU_CONFIG_PATH")),
        "wrapper": _file_entry(wrapper) if wrapper else None,
        "user_profile": _file_entry(user_profile) if user_profile else None,
        "sourced": [_file_entry(s) for s in sourced],
        "functions": {
            name: {"change": f.get("change"), "sha256": sha256_text(str(f.get("text", "")))}
            for name, f in sorted((raw.get("functions") or {}).items())
        },
    }
    config = raw.get("config") or {}
    if "error" in config:
        r_side["config_error"] = config["error"]
    return r_side, config.get("value")


def probe_data_dir(out_dir: Path, source_name: str) -> Path:
    """The empty folder that stands for every data path of a source's probe."""
    return out_dir / source_name / "no_data"


def _empty_data_dir(path: Path) -> None:
    if path.is_symlink():
        raise OSError(f"{path} is a link")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def run_probe(
    run: Runner, command: list[str], out_dir: Path, source_name: str
) -> tuple[dict[str, Any], Any]:
    """Run the R probe for one source and summarize what it found.

    The probe reads no data. Its data paths and ``RICU_DATA_PATH`` are an
    empty folder from the start, so neither the source's wrapper nor the
    probe can read a table. A wrapper that needs data before it hands over to
    the probe fails there. The probe then runs once more without it, and the
    record and the session summary say that the wrapper was not applied.

    Args:
        run: Runs a command with environment additions and returns its result.
        command: The ``Rscript`` command (with the source's override wrapper),
            built with :func:`probe_args`.
        out_dir: The probe's output folder (its third argument).
        source_name: The source.
    """
    out = out_dir / source_name / "ricu_probe.json"
    empty = probe_data_dir(out_dir, source_name)
    env = {**probe_env(), "RICU_DATA_PATH": str(empty)}
    # Rscript runs the source's wrapper, if any, in front of the probe script.
    scripts = [c for c in command if c.endswith(".R")]
    wrapper = scripts[0] if scripts and Path(scripts[0]) != PROBE_SCRIPT else None

    def _attempt(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        out.unlink(missing_ok=True)
        _empty_data_dir(empty)
        return run(cmd, env)

    try:
        result = _attempt(command)
        applied = True
        if wrapper and (result.returncode != 0 or not out.exists()):
            result = _attempt([c for c in command if c != wrapper])
            applied = False
    except subprocess.TimeoutExpired:
        return {"error": "the probe timed out"}, None
    if result.returncode != 0 or not out.exists():
        return {"error": f"the probe failed (exit status {result.returncode})"}, None
    r_side, config = summarize_probe(
        json.loads(out.read_text()), wrapper, env["PRICU_PROBE_USER_PROFILE"] or None
    )
    if r_side["wrapper"] is not None:
        r_side["wrapper"]["applied"] = applied
        if not applied:
            note(
                f"{source_name}: the override wrapper does not run without data, so the "
                "R probe ran without it"
            )
    return r_side, config


def probe_args(source_name: str, out_dir: Path) -> list[str]:
    """The probe's arguments, in the positions the override wrappers expect.

    The data root and the R import folder are the empty folder of
    :func:`probe_data_dir`.
    """
    empty = str(probe_data_dir(out_dir, source_name))
    return [empty, source_name, str(out_dir), "0", empty, "probe"]


# ---------------------------------------------------------------------------
# R import warnings
# ---------------------------------------------------------------------------


def import_warnings(text: str, cfg: SourceConfig) -> dict[str, list[Any]]:
    """Row-count and parsing warnings of ricu's import in an R process's output.

    Only ricu's own warning lines count, and only for configured tables of
    *cfg*: their names, the two row counts, and the tables whose files had
    parsing problems. Anything else is dropped, because R output can quote
    data.
    """
    rows = {
        (m.group(3), int(m.group(1)), int(m.group(2)))
        for m in _ROW_WARNING_RE.finditer(text)
        if m.group(3) in cfg.tables
    }
    names = {Path(m.group(1)).name for m in _PARSE_WARNING_RE.finditer(text)}
    tables = {
        name for name, tbl in cfg.tables.items() if any(Path(f).name in names for f in tbl.files)
    }
    return {
        "row_counts": [{"table": t, "expected": e, "got": g} for t, e, g in sorted(rows)],
        "parsing_problems": sorted(tables),
    }


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


def _pricu_commit() -> dict[str, Any]:
    from pricu import __version__

    out: dict[str, Any] = {"version": __version__, "commit": None, "dirty": None}
    try:
        head = subprocess.run(
            ["git", "-C", str(_REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if head.returncode == 0:
            out["commit"] = head.stdout.strip()
            status = subprocess.run(
                ["git", "-C", str(_REPO), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            out["dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return out


def _marker_view(marker: Mapping[str, Any] | None, *, tables: bool) -> dict[str, Any] | None:
    """A marker without its time (and without per-file inputs)."""
    if marker is None:
        return None
    out = {k: v for k, v in marker.items() if k != "updated"}
    if tables:
        out["tables"] = {
            t: {k: v for k, v in rec.items() if k != "inputs"}
            for t, rec in (marker.get("tables") or {}).items()
        }
    else:
        out.pop("tables", None)
    return out


@dataclass
class _Dataset:
    cfg: SourceConfig
    lane_dir: Path
    inputs_digest: str | None = None
    py_import_dir: Path | None = None
    cache: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    r: dict[str, Any] | None = None
    ricu_config: Any = None
    probed: bool = False
    warnings: dict[str, set[Any]] = field(
        default_factory=lambda: {"row_counts": set(), "parsing_problems": set()}
    )


@dataclass
class LaneRecord:
    """Collects the record of one pytest run. See the module docstring."""

    datasets: dict[str, _Dataset] = field(default_factory=dict)

    def dataset(self, cfg: SourceConfig, lane_dir: Path) -> _Dataset:
        if cfg.name not in self.datasets:
            self.datasets[cfg.name] = _Dataset(cfg, lane_dir)
        return self.datasets[cfg.name]

    def cache(
        self, cfg: SourceConfig, lane_dir: Path, kind: str, label: str, key: str, hit: bool
    ) -> None:
        """Note a cache lookup. A key counts as a hit only if every lookup of it was one."""
        entry = self.dataset(cfg, lane_dir).cache.setdefault(kind, {})
        prev = entry.get(label)
        entry[label] = {"key": key, "hit": hit and (prev is None or bool(prev["hit"]))}

    def r_output(self, cfg: SourceConfig, lane_dir: Path, text: str) -> None:
        found = import_warnings(text, cfg)
        ds = self.dataset(cfg, lane_dir)
        ds.warnings["row_counts"] |= {
            (w["table"], w["expected"], w["got"]) for w in found["row_counts"]
        }
        ds.warnings["parsing_problems"] |= set(found["parsing_problems"])

    def probe(
        self, cfg: SourceConfig, lane_dir: Path, run: Callable[[], tuple[dict[str, Any], Any]]
    ) -> None:
        """Run the R probe of a dataset once per session. A failed probe is run again."""
        ds = self.dataset(cfg, lane_dir)
        if not ds.probed or (ds.r is not None and "error" in ds.r):
            ds.probed = True
            ds.r, ds.ricu_config = run()

    def build(
        self,
        lane_root: str | None,
        cache_root: Path,
        allow: Mapping[str, Mapping[str, str]] | None = None,
    ) -> dict[str, Any]:
        """The record as a JSON-ready dictionary."""
        allow = load_allow() if allow is None else allow
        datasets: dict[str, Any] = {}
        r_side: dict[str, Any] = {}
        checks: dict[str, Any] = {}
        warnings: dict[str, Any] = {}
        adoptions = adopted(cache_root)
        for name, ds in sorted(self.datasets.items()):
            cfg = ds.cfg
            imported = None
            if ds.py_import_dir is not None:
                try:
                    imported = read_marker(src_cfg_dir(cfg, ds.py_import_dir), cfg)
                except ValueError:
                    imported = {"error": "unreadable marker"}
            try:
                lane_marker = read_marker(ds.lane_dir, cfg)
            except ValueError:
                lane_marker = {"error": "unreadable marker"}
            datasets[name] = {
                "family": cfg.name,
                "key": cfg.key,
                "version": cfg.version,
                "lane_dir": str(ds.lane_dir),
                "lane_marker": _marker_view(lane_marker, tables=False),
                "import_marker": _marker_view(imported, tables=True),
                "config_digest": config_digest(cfg),
                "inputs_digest": ds.inputs_digest,
                "cache_adopted": adoptions.get(name, False),
                "cache_keys": ds.cache,
            }
            if ds.probed:
                r_side[name] = ds.r
                if ds.r is not None and "error" in ds.r:
                    checks[name] = {"ok": False, "failed": {"": ds.r["error"]}}
                else:
                    checks[name] = check_config(
                        ds.ricu_config, pricu_raw_config(cfg), allow.get(name, {})
                    )
            if ds.warnings["row_counts"] or ds.warnings["parsing_problems"]:
                warnings[name] = {
                    "row_counts": [
                        {"table": t, "expected": e, "got": g}
                        for t, e, g in sorted(ds.warnings["row_counts"])
                    ],
                    "parsing_problems": sorted(ds.warnings["parsing_problems"]),
                }
        return {
            "schema": SCHEMA,
            "lane_root": lane_root,
            "cache_root": str(cache_root),
            "readonly": readonly(),
            "pricu": _pricu_commit(),
            "datasets": datasets,
            "r": r_side,
            "config_check": checks,
            "r_import_warnings": warnings,
            "ok": all(c.get("ok") for c in checks.values()),
        }


def record_path(cache_root: Path) -> Path:
    """Where the record goes: ``PRICU_COMPARISON_RECORD``, else into the cache root."""
    raw = os.environ.get(RECORD_ENV)
    return Path(raw) if raw else Path(cache_root) / "comparison_record.json"


def write_record(record: Mapping[str, Any], path: Path) -> None:
    """Write the record. A link at *path* is replaced, never written through."""
    write_json(path, record)


RECORD = LaneRecord()
"""The record of this process."""
