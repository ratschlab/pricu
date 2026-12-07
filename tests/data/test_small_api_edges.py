"""Small API edge cases: logging setup, argument checks and adapter/env fallbacks."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import timedelta

import polars as pl
import pytest

from pricu import _log
from pricu.config.loader import load_src_cfg
from pricu.config.models import IdLevelConfig, SourceConfig
from pricu.core.tables import IdTable
from pricu.data.adapters import MimicAdapter, get_adapter
from pricu.data.cohort import clip_max_len, extract_ts
from pricu.data.env import SourceEnv


@pytest.fixture
def clean_pricu_logger() -> Iterator[logging.Logger]:
    logger = logging.getLogger("pricu")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield logger
    logger.handlers, logger.propagate = handlers, propagate
    # setLevel, not a plain assignment: it also clears the cached isEnabledFor results
    logger.setLevel(level)


def _isolate(logger: logging.Logger) -> None:
    # pytest attaches its capture handlers for the call phase, so reset inside the test
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False


class TestLogging:
    def test_setup_logging_is_idempotent(self, clean_pricu_logger: logging.Logger) -> None:
        _isolate(clean_pricu_logger)
        assert not _log._has_real_handler()
        _log.setup_logging(logging.WARNING)
        _log.setup_logging(logging.DEBUG)
        streams = [
            h
            for h in clean_pricu_logger.handlers
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.NullHandler)
        ]
        assert len(streams) == 1
        assert clean_pricu_logger.level == logging.DEBUG
        assert _log._has_real_handler()

    def test_output_prints_only_without_handler(
        self, clean_pricu_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _isolate(clean_pricu_logger)
        _log._output("hello")
        _log._output("quiet", verbose=False)
        assert capsys.readouterr().err == "hello\n"
        _log.setup_logging()
        _log._output("again")
        # shown once by the new handler, not printed a second time
        assert capsys.readouterr().err.count("again") == 1


class TestCohortArguments:
    def test_clip_max_len_rejects_unknown_reference(self) -> None:
        win = IdTable(
            pl.DataFrame({"id": [1], "start": [timedelta(0)], "end": [timedelta(hours=5)]}),
            id_vars=["id"],
        )
        with pytest.raises(ValueError, match="reference must be 'window' or 'data'"):
            clip_max_len(win, timedelta(hours=1), reference="other")  # type: ignore[arg-type]

    def test_extract_ts_needs_a_dynamic_concept(self) -> None:
        with pytest.raises(ValueError, match="at least one dynamic concept"):
            extract_ts([], env=None)  # type: ignore[arg-type]


def _toy_cfg() -> SourceConfig:
    return SourceConfig(
        name="toy",
        class_prefix=["toy", "mimic"],
        id_cfg={"patient": IdLevelConfig(id="pid", position=1)},
        tables={},
    )


class TestAdapters:
    def test_prefix_resolution_and_identity_hooks(self) -> None:
        cfg = _toy_cfg()
        adapter = get_adapter("toy", cfg)
        assert isinstance(adapter, MimicAdapter)
        assert adapter.src_cfg is cfg
        lf = pl.LazyFrame({"a": [1]})
        assert adapter.add_derived_ids(lf, "any", env=None) is lf  # type: ignore[arg-type]

    def test_falls_back_to_source_name(self) -> None:
        cfg = _toy_cfg().model_copy(update={"class_prefix": ["unknown"]})
        assert isinstance(get_adapter("mimic", cfg), MimicAdapter)

    def test_compute_origin_errors(self) -> None:
        adapter = MimicAdapter(_toy_cfg())
        with pytest.raises(ValueError, match="No id_cfg entry with id='sid'"):
            adapter.compute_origin(env=None, id_var="sid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="has no table"):
            adapter.compute_origin(env=None, id_var="pid")  # type: ignore[arg-type]


class TestSourceEnv:
    def test_id_cfg_and_private_attributes(self, tmp_path: object) -> None:
        env = SourceEnv(load_src_cfg("mimic_demo"), data_dir=tmp_path)  # type: ignore[arg-type]
        ids = env.id_cfg
        assert {v["id"] for v in ids.values()} >= {"subject_id", "hadm_id", "icustay_id"}
        with pytest.raises(AttributeError, match="has no attribute '_secret'"):
            env._secret  # noqa: B018
