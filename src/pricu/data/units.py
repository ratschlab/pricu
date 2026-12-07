"""Unit conversion for unit-aware concepts (R's ``unt_cncpt``).

R's ``load_concepts.unt_cncpt()`` (``concept-load.R``) calls ``align_units()``
before ``filter_bounds()``. Every row's value is converted from its
``unit_var`` to the concept's ``unit`` with the *units* package (udunits2),
grouped by unit string. When a unit cannot be converted, the value becomes
``NA``, and ``filter_bounds()`` then removes the row.

The *units* package uses the full udunits2 grammar. This module covers the
subset the concept dictionary needs:

- an expression ``numerator[/denominator...]`` of single unit terms;
- volume, mass and time terms (litre and gram with SI prefixes, ``cc``, and
  ``s``/``min``/``h``/``hr``/``hour``/``d``/``day``/``week`` with the
  spellings udunits accepts);
- a source's ``unit_mapping``, such as AUMC's ``uur`` (hour) and ``dag``
  (day). R installs these with ``units::install_unit()`` when the source is
  attached (``setup-attach.R``).

As in udunits, symbols are case sensitive: ``ml/Hr`` and ``ml/MIN`` are not
convertible. A unit outside this subset is treated as not convertible. This
differs from udunits only for spellings that udunits parses but this module
does not, for example ``ML/hr`` (megalitres) or ``ml hr-1``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping

import polars as pl

logger = logging.getLogger(__name__)

# Dimension exponents (length, mass, time). A volume is length^3.
_Dims = tuple[int, int, int]
UnitTerm = tuple[_Dims, float]
"""A parsed unit: (dimensions, factor to the SI base units m, kg and s)."""

_VOLUME: _Dims = (3, 0, 0)
_MASS: _Dims = (0, 1, 0)
_TIME: _Dims = (0, 0, 1)

_SI_PREFIXES: dict[str, float] = {
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,  # micro sign
    "μ": 1e-6,  # Greek small letter mu
    "m": 1e-3,
    "c": 1e-2,
    "d": 1e-1,
    "k": 1e3,
}
_LONG_PREFIXES: dict[str, float] = {
    "nano": 1e-9,
    "micro": 1e-6,
    "milli": 1e-3,
    "centi": 1e-2,
    "deci": 1e-1,
    "kilo": 1e3,
}


def _build_terms() -> dict[str, UnitTerm]:
    terms: dict[str, UnitTerm] = {}

    def add(
        names: Iterable[str], dims: _Dims, factor: float, prefixes: Mapping[str, float]
    ) -> None:
        for name in names:
            terms[name] = (dims, factor)
            for prefix, scale in prefixes.items():
                terms[prefix + name] = (dims, factor * scale)

    add(("l", "L"), _VOLUME, 1e-3, _SI_PREFIXES)
    add(("liter", "litre", "liters", "litres"), _VOLUME, 1e-3, _LONG_PREFIXES)
    terms["cc"] = (_VOLUME, 1e-6)
    add(("g",), _MASS, 1e-3, _SI_PREFIXES)
    add(("gram", "grams"), _MASS, 1e-3, _LONG_PREFIXES)
    for names, seconds in (
        (("s", "sec", "secs", "second", "seconds"), 1.0),
        (("ms",), 1e-3),
        (("min", "minute", "minutes"), 60.0),
        (("h", "hr", "hour", "hours"), 3600.0),
        (("d", "day", "days"), 86400.0),
        (("week", "weeks"), 604800.0),
    ):
        for name in names:
            terms[name] = (_TIME, seconds)
    return terms


_TERMS: dict[str, UnitTerm] = _build_terms()


def _parse_unit(unit: str, extra: Mapping[str, UnitTerm]) -> UnitTerm | None:
    parts = [part.strip() for part in unit.split("/")]
    if not parts or any(not part for part in parts):
        return None
    dims = [0, 0, 0]
    factor = 1.0
    for i, part in enumerate(parts):
        term = extra.get(part) or _TERMS.get(part)
        if term is None:
            return None
        term_dims, term_factor = term
        sign = 1 if i == 0 else -1
        dims = [d + sign * t for d, t in zip(dims, term_dims, strict=True)]
        factor = factor * term_factor if i == 0 else factor / term_factor
    return (dims[0], dims[1], dims[2]), factor


def parse_unit_mapping(mapping: Iterable[tuple[str, str]]) -> dict[str, UnitTerm]:
    """Build extra unit terms from a source's ``unit_mapping`` entries.

    Each entry is ``(symbol, definition)`` with a definition such as
    ``"1 hour"``. An entry that cannot be parsed is skipped, as R ignores a
    failing ``units::install_unit()`` call.
    """
    extra: dict[str, UnitTerm] = {}
    for symbol, definition in mapping:
        value, _, base = definition.strip().partition(" ")
        try:
            scale = float(value)
        except ValueError:
            continue
        parsed = _parse_unit(base, extra)
        if parsed is None:
            continue
        extra[symbol] = (parsed[0], parsed[1] * scale)
    return extra


def unit_conversion_factor(
    from_unit: str | None,
    to_unit: str,
    extra: Mapping[str, UnitTerm] | None = None,
) -> float | None:
    """Return the factor that converts a value in *from_unit* to *to_unit*.

    ``None`` means not convertible (unknown unit or different dimensions),
    where R's ``units::ud_are_convertible()`` returns ``FALSE``.
    """
    if from_unit is None:
        return None
    extra = extra or {}
    src = _parse_unit(from_unit, extra)
    dst = _parse_unit(to_unit, extra)
    if src is None or dst is None or src[0] != dst[0]:
        return None
    return src[1] / dst[1]


def align_units(
    df: pl.DataFrame,
    val_var: str,
    unit_var: str | None,
    target_unit: str,
    extra: Mapping[str, UnitTerm] | None = None,
) -> pl.DataFrame:
    """Convert *val_var* from the units in *unit_var* to *target_unit*.

    Port of R's ``align_units()`` followed by the ``NA`` removal of
    ``filter_bounds()`` (``concept-load.R``): rows with a missing value are
    dropped, each unit group is converted, and rows whose unit is missing or
    cannot be converted are dropped. *unit_var* is set to *target_unit*. A
    frame without a unit column has no convertible rows (R's ``rbind`` fills
    the missing ``unit_var`` with ``NA``).
    """
    df = df.filter(pl.col(val_var).is_not_null())
    if df.is_empty():
        return df
    if unit_var is None or unit_var not in df.columns:
        logger.info(
            "not all units could be converted to '%s': %d rows without a unit removed",
            target_unit,
            df.height,
        )
        return df.clear()

    units = pl.col(unit_var).cast(pl.String)
    observed = df.select(units.unique()).to_series().to_list()
    factors = {
        u: f for u in observed if (f := unit_conversion_factor(u, target_unit, extra)) is not None
    }
    factor = (
        units.replace_strict(
            list(factors), list(factors.values()), default=None, return_dtype=pl.Float64
        )
        if factors
        else pl.lit(None, dtype=pl.Float64)
    )
    df = df.with_columns(
        (pl.col(val_var).cast(pl.Float64, strict=False) * factor).alias(val_var),
        pl.lit(target_unit, dtype=pl.String).alias(unit_var),
        units.alias("__unit_before"),
    )

    dropped = df.filter(pl.col(val_var).is_null())
    if not dropped.is_empty():
        counts = dropped.group_by("__unit_before").len().sort("len", descending=True)
        detail = ", ".join(
            f"{unit if unit is not None else 'NA'} ({100.0 * n / df.height:.1f}%)"
            for unit, n in counts.iter_rows()
        )
        logger.info(
            "not all units could be converted to '%s' and NA values were introduced "
            "(rows removed): %s",
            target_unit,
            detail,
        )
    return df.filter(pl.col(val_var).is_not_null()).drop("__unit_before")
