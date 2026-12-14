"""``data_dir`` given as a str or an ``os.PathLike`` works like a ``Path``."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import polars as pl
import pytest

from pricu.config.models import ColSpec, ColumnConfig, IdLevelConfig, SourceConfig, TableConfig
from pricu.data.env import _registry, attach_src
from pricu.data.importer import import_src, import_table
from pricu.data.paths import as_path, imported_table_path, src_data_dir


class _PathLike:
    """An ``os.PathLike`` that is neither a str nor a ``Path``."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return str(self._path)


def _cfg() -> SourceConfig:
    return SourceConfig(
        name="test_src",
        id_cfg={"patient": IdLevelConfig(id="subject_id", position=1)},
        tables={
            "patients": TableConfig(
                table_name="patients",
                files=["patients.csv"],
                cols={
                    "subject_id": ColumnConfig(name="subject_id", spec=ColSpec.INTEGER),
                    "gender": ColumnConfig(name="gender", spec=ColSpec.CHARACTER),
                },
            ),
        },
    )


@pytest.fixture()
def raw_dir(tmp_path: Path) -> Path:
    (tmp_path / "test_src").mkdir()
    (tmp_path / "test_src" / "patients.csv").write_text("subject_id,gender\n1,M\n2,F\n")
    return tmp_path


@pytest.fixture(autouse=True)
def _clear_registry() -> Generator[None, None, None]:
    _registry.clear()
    yield
    _registry.clear()


@pytest.mark.parametrize("kind", [str, _PathLike])
def test_src_data_dir(tmp_path: Path, kind: type) -> None:
    assert src_data_dir("mimic", kind(tmp_path)) == tmp_path / "mimic"


def test_as_path(tmp_path: Path) -> None:
    assert as_path(None) is None
    assert as_path(str(tmp_path)) == tmp_path
    assert isinstance(as_path(_PathLike(tmp_path)), Path)


def test_default_data_dir_when_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PRICU_DATA_PATH", str(tmp_path))
    assert src_data_dir("mimic", None) == tmp_path / "mimic"


@pytest.mark.parametrize("kind", [str, _PathLike])
def test_import_src_then_attach_src(raw_dir: Path, kind: type) -> None:
    import_src(_cfg(), data_dir=kind(raw_dir), verbose=False)
    assert imported_table_path(raw_dir / "test_src", "patients").exists()

    env = attach_src(_cfg(), data_dir=kind(raw_dir))
    df = env["patients"].df
    assert isinstance(df, pl.DataFrame)
    assert df.height == 2


def test_import_table_str(raw_dir: Path) -> None:
    import_table("test_src", _cfg().tables["patients"], data_dir=str(raw_dir), verbose=False)
    assert imported_table_path(raw_dir / "test_src", "patients").exists()
