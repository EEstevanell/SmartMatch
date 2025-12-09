from pathlib import Path

import pytest

from tm_retrieval.dataset import load_units


def test_load_units_from_csv(tmp_path: Path) -> None:
    data_file = tmp_path / "units.csv"
    data_file.write_text("source,target,domain\nHi,Hola,general\nBye,Adiós,general\n", encoding="utf-8")
    units = load_units(data_file, "source", "target", ["domain"])
    assert len(units) == 2
    assert units[0].source == "Hi"
    assert units[0].metadata["domain"] == "general"


def test_load_units_unsupported_extension(tmp_path: Path) -> None:
    data_file = tmp_path / "units.txt"
    data_file.write_text("invalid", encoding="utf-8")
    with pytest.raises(ValueError):
        load_units(data_file, "source", "target")
