from pathlib import Path

import pytest

from tm_retrieval.config import ConfigError, load_config


def test_load_config(tmp_path: Path) -> None:
    config_src = Path("configs/sample_experiment.yaml")
    result = load_config(config_src)
    assert result.dataset.path == Path("data/sample_tm.csv")
    assert result.levenshtein.top_k == 3
    assert result.semantic.model.model_name == "intfloat/e5-base"
    assert result.hybrid.sequence == ["levenshtein", "semantic"]
    assert result.pensieve is not None
    assert result.pensieve.tm_directory == Path("outputs/pensieve/sample_tm.pentm")
    assert result.pensieve.source_language.lower() == "en-us"


def test_missing_config_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "nope.yaml"
    with pytest.raises(ConfigError):
        load_config(missing_path)
