"""Callback registry: namespace, operator map, R-syntax preprocessor, and parser.

Assembles the ``_NAMESPACE`` dict by importing all callbacks from the
``general`` module and the per-source callback modules.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable
from datetime import timedelta

from pricu.data.callbacks.aumc import (
    aumc_bxs,
    aumc_death,
    aumc_death_icu,
    aumc_dur,
    aumc_rass,
    aumc_rate,
    aumc_rate_expand,
    aumc_rate_instantaneous,
    aumc_rate_kg,
    aumc_rate_units,
)
from pricu.data.callbacks.eicu import (
    eicu_adx,
    eicu_age,
    eicu_dex_inf,
    eicu_dex_med,
    eicu_duration,
    eicu_rate_kg,
    eicu_rate_units,
    eicu_rate_without_kg,
)
from pricu.data.callbacks.general import (
    CallbackFn,
    _floor_series,
    aggregate_fun,
    apply_map,
    as_numeric,
    binary_op,
    blood_cell_ratio,
    clip_upper,
    combine_callbacks,
    comp_na,
    convert_unit,
    dex_to_10,
    drop_zero_steps,
    drop_zeros,
    fahr_to_cels,
    fwd_concept,
    identity_callback,
    list_split,
    los_callback,
    percent_as_numeric,
    repeat_until_stop,
    repeat_with_last,
    set_val,
    set_val_nan,
    set_val_nan_nonzero,
    transform_fun,
    ts_to_win_tbl,
    urine_rate,
    vent_flag,
    with_assumed_weight,
)
from pricu.data.callbacks.hirid import (
    hirid_admission_type,
    hirid_death,
    hirid_death_icu,
    hirid_duration,
    hirid_rate,
    hirid_rate_kg,
    hirid_until_end,
    hirid_urine,
    hirid_vent,
)
from pricu.data.callbacks.miiv import (
    miiv_death_icu,
    miiv_icd_code_version_filter,
    miiv_rate_no_weight,
)
from pricu.data.callbacks.mimic import (
    distribute_amount,
    grp_mount_to_rate,
    mimic_age,
    mimic_cv_rate_no_weight,
    mimic_death_icu,
    mimic_dur_incv,
    mimic_dur_inmv,
    mimic_kg_rate,
    mimic_mv_rate_no_weight,
    mimic_rate_cv,
    mimic_rate_mv,
    mimic_sampling,
    mimv_rate,
)
from pricu.data.callbacks.sic import (
    sic_death,
    sic_dur,
    sic_rate_kg,
)

# ---------------------------------------------------------------------------
# R-compatibility helpers for the eval() namespace
# ---------------------------------------------------------------------------


def _r_c(*args: object, **kwargs: object) -> list | dict:
    """Emulate R's ``c()``.

    Return a list for positional arguments and a dict for named arguments, with
    the ``_bq_`` prefix stripped from keys. Mixed calls give a dict that keys the
    positional values by index.
    """
    # Strip _bq_ prefix from kwarg keys (backtick-quoted R identifiers)
    clean_kwargs: dict = {}
    for k, v in kwargs.items():
        cleaned_key: int | str = k
        if isinstance(k, str) and k.startswith("_bq_"):
            stripped = k[4:]
            try:
                cleaned_key = int(stripped)
            except (ValueError, TypeError):
                cleaned_key = stripped
        clean_kwargs[cleaned_key] = v

    if clean_kwargs and not args:
        return clean_kwargs
    if args and not clean_kwargs:
        return list(args)
    # Mixed: combine positional (indexed) + named
    result: dict = dict(enumerate(args))
    result.update(clean_kwargs)
    return result


# ---------------------------------------------------------------------------
# Operator mapping for R backtick-quoted operators
# ---------------------------------------------------------------------------

_OP_MAP: dict[str, Callable] = {
    "_op_mul": operator.mul,
    "_op_div": operator.truediv,
    "_op_add": operator.add,
    "_op_sub": operator.sub,
    "_op_eq": operator.eq,
    "_op_ne": operator.ne,
    "_op_le": operator.le,
    "_op_ge": operator.ge,
    "_op_lt": operator.lt,
    "_op_gt": operator.gt,
}


# ---------------------------------------------------------------------------
# eval() namespace for parse_callback
# ---------------------------------------------------------------------------

_NAMESPACE: dict[str, object] = {
    "__builtins__": {},
    # --- Series transforms ---
    "fahr_to_cels": fahr_to_cels,
    "as_numeric": as_numeric,
    "binary_op": binary_op,
    "set_val": set_val,
    "set_val_nan": set_val_nan,
    "set_val_nan_nonzero": set_val_nan_nonzero,
    "clip_upper": clip_upper,
    "drop_zeros": drop_zeros,
    "drop_zero_steps": drop_zero_steps,
    "percent_as_numeric": percent_as_numeric,
    "comp_na": comp_na,
    "identity_callback": identity_callback,
    "eicu_age": eicu_age,
    # --- Callback factories ---
    "transform_fun": transform_fun,
    "convert_unit": convert_unit,
    "apply_map": apply_map,
    "combine_callbacks": combine_callbacks,
    # --- Table-level callbacks ---
    "vent_flag": vent_flag,
    "repeat_until_stop": repeat_until_stop,
    "mimic_rate_mv": mimic_rate_mv,
    "mimic_dur_inmv": mimic_dur_inmv,
    "mimic_sampling": mimic_sampling,
    "distribute_amount": distribute_amount,
    "mimv_rate": mimv_rate,
    "dex_to_10": dex_to_10,
    "eicu_dex_med": eicu_dex_med,
    "eicu_dex_inf": eicu_dex_inf,
    "ts_to_win_tbl": ts_to_win_tbl,
    # --- eICU factories ---
    "eicu_rate_kg": eicu_rate_kg,
    "eicu_rate_without_kg": eicu_rate_without_kg,
    "eicu_rate_units": eicu_rate_units,
    "eicu_duration": eicu_duration,
    # --- MIMIC/MIIV callbacks ---
    "mimic_age": mimic_age,
    "mimic_rate_cv": mimic_rate_cv,
    "mimic_kg_rate": mimic_kg_rate,
    "mimic_dur_incv": mimic_dur_incv,
    "mimic_death_icu": mimic_death_icu,
    "mimic_cv_rate_no_weight": mimic_cv_rate_no_weight,
    "mimic_mv_rate_no_weight": mimic_mv_rate_no_weight,
    "miiv_rate_no_weight": miiv_rate_no_weight,
    "miiv_death_icu": miiv_death_icu,
    "grp_mount_to_rate": grp_mount_to_rate,
    # --- fun_itm ---
    "fwd_concept": fwd_concept,
    "repeat_with_last": repeat_with_last,
    "with_assumed_weight": with_assumed_weight,
    # --- ICD filter ---
    "miiv_icd_code_version_filter": miiv_icd_code_version_filter,
    # --- Blood cell ratio ---
    "blood_cell_ratio": blood_cell_ratio,
    # --- LOS / admission ---
    "los_callback": los_callback,
    "eicu_adx": eicu_adx,
    "urine_rate": urine_rate,
    # --- HiRID ---
    "hirid_death": hirid_death,
    "hirid_death_icu": hirid_death_icu,
    "hirid_admission_type": hirid_admission_type,
    "hirid_rate": hirid_rate,
    "hirid_rate_kg": hirid_rate_kg,
    "hirid_duration": hirid_duration,
    "hirid_until_end": hirid_until_end,
    "hirid_urine": hirid_urine,
    "hirid_vent": hirid_vent,
    # --- SIC ---
    "sic_death": sic_death,
    "sic_dur": sic_dur,
    "sic_rate_kg": sic_rate_kg,
    # --- AUMC ---
    "aumc_bxs": aumc_bxs,
    "aumc_death": aumc_death,
    "aumc_death_icu": aumc_death_icu,
    "aumc_dur": aumc_dur,
    "aumc_rass": aumc_rass,
    "aumc_rate": aumc_rate,
    "aumc_rate_expand": aumc_rate_expand,
    "aumc_rate_instantaneous": aumc_rate_instantaneous,
    "aumc_rate_kg": aumc_rate_kg,
    "aumc_rate_units": aumc_rate_units,
    # --- General ---
    "aggregate_fun": aggregate_fun,
    "floor": _floor_series,
    "list_split": list_split,
    # --- Operators ---
    **_OP_MAP,
    # --- R constants ---
    "TRUE": True,
    "FALSE": False,
    "NULL": None,
    "NA": None,
    "_nan": float("nan"),
    # --- R time helpers ---
    "hours": lambda n: timedelta(hours=float(n)),
    "mins": lambda n: timedelta(minutes=float(n)),
    "secs": lambda n: timedelta(seconds=float(n)),
    # --- R list() / c() ---
    "list": lambda *args: list(args),
    "_r_c": _r_c,
}


# ---------------------------------------------------------------------------
# Preprocessor  (R syntax → valid Python for eval)
# ---------------------------------------------------------------------------

# -- helpers for c() → dict/list conversion --


def _find_matching_paren(s: str, open_pos: int) -> int:
    """Return index of the closing ')' matching s[open_pos]=='('."""
    depth = 0
    i = open_pos
    n = len(s)
    in_sq = in_dq = in_bt = False
    while i < n:
        ch = s[i]
        if in_sq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_sq = False
        elif in_dq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_dq = False
        elif in_bt:
            if ch == "`":
                in_bt = False
        else:
            if ch == "'":
                in_sq = True
            elif ch == '"':
                in_dq = True
            elif ch == "`":
                in_bt = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    raise ValueError(f"Unmatched parenthesis at position {open_pos} in: {s!r}")


def _split_r_args(inner: str) -> list[str]:
    """Split a comma-separated arg list respecting nested parens and strings."""
    args: list[str] = []
    depth = 0
    current: list[str] = []
    i = 0
    n = len(inner)
    in_sq = in_dq = in_bt = False
    while i < n:
        ch = inner[i]
        if in_sq:
            if ch == "\\" and i + 1 < n:
                current.append(ch)
                i += 1
                current.append(inner[i])
            elif ch == "'":
                in_sq = False
                current.append(ch)
            else:
                current.append(ch)
        elif in_dq:
            if ch == "\\" and i + 1 < n:
                current.append(ch)
                i += 1
                current.append(inner[i])
            elif ch == '"':
                in_dq = False
                current.append(ch)
            else:
                current.append(ch)
        elif in_bt:
            if ch == "`":
                in_bt = False
            current.append(ch)
        else:
            if ch == "'":
                in_sq = True
                current.append(ch)
            elif ch == '"':
                in_dq = True
                current.append(ch)
            elif ch == "`":
                in_bt = True
                current.append(ch)
            elif ch == "(":
                depth += 1
                current.append(ch)
            elif ch == ")":
                depth -= 1
                current.append(ch)
            elif ch == "," and depth == 0:
                args.append("".join(current).strip())
                current = []
                i += 1
                continue
            else:
                current.append(ch)
        i += 1
    if current:
        args.append("".join(current).strip())
    return [a for a in args if a]


def _find_equals_pos(s: str) -> int | None:
    """Find the position of assignment '=' (not ==, !=, <=, >=) at depth 0."""
    in_sq = in_dq = in_bt = False
    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if in_sq:
            if ch == "\\" and i + 1 < len(s):
                i += 2
                continue
            if ch == "'":
                in_sq = False
        elif in_dq:
            if ch == "\\" and i + 1 < len(s):
                i += 2
                continue
            if ch == '"':
                in_dq = False
        elif in_bt:
            if ch == "`":
                in_bt = False
        else:
            if ch == "'":
                in_sq = True
            elif ch == '"':
                in_dq = True
            elif ch == "`":
                in_bt = True
            elif ch in ("(", "["):
                depth += 1
            elif ch in (")", "]"):
                depth -= 1
            elif ch == "=" and depth == 0:
                prev = s[i - 1] if i > 0 else ""
                nxt = s[i + 1] if i + 1 < len(s) else ""
                if prev not in ("!", "<", ">", "=") and nxt != "=":
                    return i
        i += 1
    return None


def _r_key_to_py_str(key: str) -> str:
    """Convert an R c() key to a quoted Python string suitable for a dict literal."""
    key = key.strip()
    if key.startswith("`") and key.endswith("`"):
        inner = key[1:-1].replace("'", "\\'")
        return f"'{inner}'"
    if (key.startswith("'") and key.endswith("'")) or (key.startswith('"') and key.endswith('"')):
        return key  # already a quoted string literal
    # Bare identifier or number → wrap as string
    return f"'{key}'"


def _convert_r_c_calls(s: str) -> str:
    """Convert R ``c()`` calls to Python literals.

    Positional calls become lists and named calls become dicts. Mixed or empty
    calls fall back to ``_r_c()``.
    """
    result: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        # Find standalone c( not preceded by word char or dot
        m = re.search(r"(?<![A-Za-z0-9_\.])c\(", s[i:])
        if not m:
            result.append(s[i:])
            break
        start = i + m.start()
        result.append(s[i:start])
        paren_pos = i + m.end() - 1  # index of '('
        try:
            end = _find_matching_paren(s, paren_pos)
        except ValueError:
            # Unmatched paren — leave remainder as-is
            result.append(s[start:])
            i = n
            break
        inner = s[paren_pos + 1 : end]
        args = _split_r_args(inner)
        named: list[tuple[str, str]] = []
        positional: list[str] = []
        for arg in args:
            eq_pos = _find_equals_pos(arg)
            if eq_pos is not None:
                k = arg[:eq_pos].strip()
                v = arg[eq_pos + 1 :].strip()
                named.append((k, v))
            else:
                positional.append(arg)
        if named and not positional:
            items = [f"{_r_key_to_py_str(k)}: {v}" for k, v in named]
            result.append("{" + ", ".join(items) + "}")
        elif positional and not named:
            result.append("[" + ", ".join(positional) + "]")
        else:
            # Mixed or empty — fall back to _r_c
            result.append(f"_r_c({inner})")
        i = end + 1
    return "".join(result)


def _preprocess(callback_str: str) -> str:
    """Translate R syntax quirks into valid Python for eval."""
    s = callback_str

    # 1. Package namespace operators: ricu:::fn → fn, pkg::fn → fn
    s = re.sub(r"\w+:::", "", s)
    s = re.sub(r"\w+::", "", s)

    # 2. Replace R backtick-quoted operators: `*` → _op_mul, etc.
    _backtick_ops = {
        "`*`": "_op_mul",
        "`/`": "_op_div",
        "`+`": "_op_add",
        "`-`": "_op_sub",
        "`==`": "_op_eq",
        "`!=`": "_op_ne",
        "`<=`": "_op_le",
        "`>=`": "_op_ge",
        "`<`": "_op_lt",
        "`>`": "_op_gt",
    }
    for r_op, py_name in _backtick_ops.items():
        s = s.replace(r_op, py_name)

    # 3. Convert c() after replacing operators and before translating as.*, 1L and NA.
    s = _convert_r_c_calls(s)

    # 4. Prefix backtick-quoted argument names outside c() with _bq_ to form identifiers.
    s = re.sub(r"`(\w+)`\s*=", r"_bq_\1=", s)

    # 5. as.numeric → as_numeric, as.logical → as_logical, etc.
    s = re.sub(r"\bas\.(\w+)", r"as_\1", s)

    # 6. Strip R integer suffix: 1L → 1
    s = re.sub(r"\b(\d+)L\b", r"\1", s)

    # 7. Replace standalone NA with None, leaving identifiers such as NA_character intact.
    s = re.sub(r"\bNA\b(?!_)", "None", s)

    # 8. NaN → _nan
    s = re.sub(r"\bNaN\b", "_nan", s)

    return s


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_callback(callback_str: str | None) -> CallbackFn | None:
    """Parse an R callback string into a Python callable.

    Returns ``None`` if the input is ``None``.
    Raises ``ValueError`` on parse failure.
    """
    if callback_str is None:
        return None

    expr = _preprocess(callback_str.strip())

    try:
        result = eval(expr, _NAMESPACE)  # noqa: S307
    except Exception as exc:
        raise ValueError(
            f"Failed to parse item callback: {callback_str!r} (preprocessed: {expr!r})"
        ) from exc

    if callable(result):
        cb: CallbackFn = result
        return cb

    raise ValueError(f"Callback expression did not evaluate to a callable: {callback_str!r}")
