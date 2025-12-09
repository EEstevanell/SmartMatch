from pathlib import Path

import pytest

from tm_retrieval.config import ConfigError
from tm_retrieval.experiments.config import (
    ExperimentDefinition,
    RetrievalConfig,
    VectorStoreConfig,
)


def test_vector_store_name_is_sanitized_when_missing() -> None:
    data = {
        "name": "e5_transformer_cosine",
        "model": {"type": "transformer", "model_name": "intfloat/e5-base"},
        "data": {
            "translation_memories_path": "data/tmx/train",
            "test_data_path": "data/tmx/test",
            "output": "outputs/e5_transformer",
        },
    }
    experiment = ExperimentDefinition.from_dict(data)
    assert experiment.vector_store.collection_name == "E5TransformerCosine"
    assert experiment.data.max_test_units is None
    assert experiment.retrieval.top_k == 5
    assert experiment.retrieval.candidate_pool_size is None
    assert experiment.retrieval.reranker is None


def test_dataset_limit_is_respected_when_present() -> None:
    data = {
        "name": "limited_run",
        "model": {"type": "transformer", "model_name": "intfloat/e5-base"},
        "data": {
            "translation_memories_path": "data/tmx/train",
            "test_data_path": "data/tmx/test",
            "output": "outputs/e5_transformer",
            "max_test_units": 10,
        },
    }
    experiment = ExperimentDefinition.from_dict(data)
    assert experiment.data.max_test_units == 10


def test_dataset_limit_validation() -> None:
    data = {
        "name": "invalid_limit",
        "model": {"type": "transformer", "model_name": "intfloat/e5-base"},
        "data": {
            "translation_memories_path": "data/tmx/train",
            "test_data_path": "data/tmx/test",
            "output": "outputs/e5_transformer",
            "max_test_units": 0,
        },
    }
    with pytest.raises(ConfigError):
        ExperimentDefinition.from_dict(data)


def test_explicit_vector_store_name_is_preserved() -> None:
    config = VectorStoreConfig.from_dict(
        {"collection_name": "CustomCollection"},
        fallback_name="ignored",
    )
    assert config.collection_name == "CustomCollection"


def test_vector_store_extended_options() -> None:
    config = VectorStoreConfig.from_dict(
        {
            "vectorizer": "text2vec-transformers",
            "module_config": {"text2vec-transformers": {"vectorizeClassName": False}},
            "vector_index_type": "hnsw",
            "vector_index_config": {"distance": "cosine"},
            "inverted_index_config": {"bm25": {"b": 0.75}},
            "batch_size": 128,
        },
        fallback_name="example",
    )
    assert config.vectorizer == "text2vec-transformers"
    assert config.vector_index_type == "hnsw"
    assert config.vector_index_config == {"distance": "cosine"}
    assert config.module_config == {"text2vec-transformers": {"vectorizeClassName": False}}
    assert config.inverted_index_config == {"bm25": {"b": 0.75}}
    assert config.batch_size == 128


def test_vector_store_invalid_batch_size_raises() -> None:
    with pytest.raises(ConfigError):
        VectorStoreConfig.from_dict({"batch_size": 0}, fallback_name="invalid")


def test_model_batch_sizes_are_parsed() -> None:
    data = {
        "name": "batch_configured",
        "model": {
            "type": "transformer",
            "model_name": "intfloat/e5-base",
            "batch_size": 16,
            "query_batch_size": 2,
        },
        "data": {
            "translation_memories_path": "data/tmx/train",
            "test_data_path": "data/tmx/test",
            "output": "outputs/batch_configured",
        },
    }
    experiment = ExperimentDefinition.from_dict(data)
    assert experiment.model.batch_size == 16
    assert experiment.model.query_batch_size == 2


def test_retrieval_configuration_is_parsed() -> None:
    cfg = RetrievalConfig.from_dict(
        {
            "top_k": 7,
            "candidate_pool_size": 21,
            "fusion_weights": {"semantic": 0.6, "bm25": 0.4},
            "reranker": {"model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2", "batch_size": 8},
        }
    )
    assert cfg.top_k == 7
    assert cfg.candidate_pool_size == 21
    assert cfg.weight_for("semantic") == 0.6
    assert cfg.weight_for("bm25") == 0.4
    assert cfg.candidate_limit() == 21
    assert cfg.reranker is not None
    assert cfg.reranker.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert cfg.reranker.batch_size == 8


def test_retrieval_candidate_limit_defaults_scale_with_reranker() -> None:
    cfg_no_rerank = RetrievalConfig.from_dict({})
    assert cfg_no_rerank.top_k == 5
    assert cfg_no_rerank.candidate_limit() == 5  # top-k when no reranker

    cfg_with_rerank = RetrievalConfig.from_dict(
        {"top_k": 4, "reranker": {"model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2"}}
    )
    assert cfg_with_rerank.candidate_limit() == 12  # 3x top_k with reranker


def test_experiment_definition_includes_retrieval_block() -> None:
    data = {
        "name": "semantic_hybrid",
        "model": {"type": "sentence-embedding", "model_name": "intfloat/e5-base"},
        "data": {
            "translation_memories_path": "data/tmx/train",
            "test_data_path": "data/tmx/test",
            "output": "outputs/semantic_hybrid",
        },
        "matching_mode": "hybrid",
        "retrieval": {
            "top_k": 6,
            "candidate_pool_size": 18,
            "fusion_weights": {"semantic": 0.7, "bm25": 0.3},
            "reranker": {"model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
        },
    }
    experiment = ExperimentDefinition.from_dict(data)
    assert experiment.retrieval.top_k == 6
    assert experiment.retrieval.candidate_pool_size == 18
    assert experiment.retrieval.weight_for("semantic") == 0.7
    assert experiment.retrieval.reranker is not None


def test_retrieval_rejects_pool_smaller_than_topk() -> None:
    with pytest.raises(ConfigError):
        RetrievalConfig.from_dict({"top_k": 6, "candidate_pool_size": 5})


def test_retrieval_requires_topk_gt1_with_reranker() -> None:
    with pytest.raises(ConfigError):
        RetrievalConfig.from_dict({"top_k": 1, "reranker": {"model_name": "cross-encoder/ms-marco"}})


def test_experiment_definition_parses_pensieve_block() -> None:
    data = {
        "name": "pensieve_run",
        "model": {"type": "fuzzy", "model_name": "pensieve"},
        "data": {
            "translation_memories_path": "data/tmx/train",
            "test_data_path": "data/tmx/test",
            "output": "outputs/pensieve",
        },
        "pensieve": {
            "tm_directory": "outputs/pensieve/sample_tm.pentm",
            "source_language": "en-US",
            "target_language": "es-ES",
        },
    }
    experiment = ExperimentDefinition.from_dict(data)
    assert experiment.pensieve is not None
    assert experiment.pensieve.tm_directory == Path("outputs/pensieve/sample_tm.pentm")
