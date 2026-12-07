"""Unit tests of make_miivdemo_ricu_config.build on synthetic configurations (no R)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.comparison.make_miivdemo_ricu_config import build, main

_RICU_SOURCES: list[dict[str, Any]] = [
    {"name": "mimic", "tables": {}},
    {
        "name": "miiv",
        "class_prefix": ["miiv"],
        "url": "https://example.org/full",
        "tables": {
            "events": {
                "num_rows": 1000,
                "partitioning": {"col": "itemid", "breaks": [10]},
                "cols": {"value": {"name": "value"}, "origamount": {"name": "origamount"}},
            },
            "patients": {"num_rows": 10, "cols": {"id": {"name": "id"}}},
        },
    },
]
_RICU_DICT: dict[str, Any] = {
    "hr": {"sources": {"miiv": [{"ids": 1, "table": "events"}], "mimic": [{"ids": 2}]}},
    "age": {"sources": {"mimic": [{"ids": 3}]}},
    "sofa": {"concepts": ["hr"], "callback": "sofa_score"},
}
_PRICU_DEMO: list[dict[str, Any]] = [
    {
        "name": "miiv_demo",
        "url": "https://example.org/demo",
        "tables": {
            "events": {
                "num_rows": 20,
                "cols": {"value": {"name": "value"}, "ORIGAMOUNT": {"name": "ORIGAMOUNT"}},
            },
            "patients": {"num_rows": None, "cols": {"id": {"name": "id"}}},
        },
    }
]


def test_build_demo_source() -> None:
    sources, _, notes = build(_RICU_SOURCES, _RICU_DICT, _PRICU_DEMO)
    assert len(sources) == 1
    demo = sources[0]
    assert demo["name"] == "miiv_demo"
    assert demo["class_prefix"] == ["miiv_demo", "miiv"]
    assert demo["url"] == "https://example.org/demo"
    events = demo["tables"]["events"]
    assert "partitioning" not in events
    assert events["num_rows"] == 20
    # case-only column renames take the demo's key and raw name
    assert "origamount" not in events["cols"]
    assert events["cols"]["ORIGAMOUNT"] == {"name": "ORIGAMOUNT"}
    # a missing demo row count keeps ricu's
    assert demo["tables"]["patients"]["num_rows"] == 10
    assert any("unpartitioned" in n for n in notes)
    # the full source's entry is not modified
    assert _RICU_SOURCES[1]["name"] == "miiv"
    assert "partitioning" in _RICU_SOURCES[1]["tables"]["events"]


def test_build_dictionary_copies_miiv_items() -> None:
    _, extra, _ = build(_RICU_SOURCES, _RICU_DICT, _PRICU_DEMO)
    assert extra == {"hr": {"sources": {"miiv_demo": [{"ids": 1, "table": "events"}]}}}


def test_main_writes_config_dir(tmp_path: Path) -> None:
    ricu_dir = tmp_path / "ricu"
    ricu_dir.mkdir()
    (ricu_dir / "data-sources.json").write_text(json.dumps(_RICU_SOURCES))
    (ricu_dir / "concept-dict.json").write_text(json.dumps(_RICU_DICT))
    pricu_cfg = tmp_path / "miiv_demo.json"
    pricu_cfg.write_text(json.dumps(_PRICU_DEMO))
    out = tmp_path / "out"
    rc = main([str(out), "--ricu-config", str(ricu_dir), "--pricu-config", str(pricu_cfg)])
    assert rc == 0
    assert json.loads((out / "data-sources.json").read_text())[0]["name"] == "miiv_demo"
    assert set(json.loads((out / "concept-dict.json").read_text())) == {"hr"}
