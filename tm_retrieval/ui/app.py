#!/usr/bin/env python3
"""Streamlit UI for winner voting across Translation Memory retrievers with live feedback."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import streamlit as st
import weaviate

from tm_retrieval.config import ConfigError
from tm_retrieval.dataset import TranslationUnit, load_tmx_units
from tm_retrieval.experiments import load_experiment_suite
from tm_retrieval.experiments.config import ExperimentDefinition, ExperimentRun, ModelType
from tm_retrieval.experiments.toolkit import StrategyToolkit
from tm_retrieval.retrievers.pensieve import PensieveRetriever, PensieveUnavailableError
from tm_retrieval.utils.device import resolve_device

LOGGER = logging.getLogger("tm_retrieval.streamlit")
DEFAULT_CONFIG = os.environ.get("UI_CONFIG", "configs/suite.yaml")
DEFAULT_SELECTION = ("labse_embeddings", "bm25_retrieval", "okapi_fuzzy")
FEEDBACK_PATH = Path(os.environ.get("UI_FEEDBACK_PATH", "data/feedback/streamlit_rankings.jsonl"))
TOP_K = 3
METADATA_CANDIDATES = ("domain",)
TRANSLATION_CACHE: Dict[str, List[TranslationUnit]] = {}

# -- session helpers -----------------------------------------------------


def _get_retriever_cache() -> Dict[Tuple[str, str], "BaseRetriever"]:
    cache = st.session_state.get("retriever_cache")
    if cache is None:
        cache = {}
        st.session_state["retriever_cache"] = cache
    return cache


def _reset_win_stats() -> None:
    st.session_state["win_counts"] = {}
    st.session_state["win_submissions"] = 0


def _clear_retrieval_state(reset_ranks: bool = False) -> None:
    for key in (
        "latest_results",
        "latest_query",
        "ranking_saved",
        "ranking_message",
        "winner_selection",
        "sampled_unit",
    ):
        st.session_state.pop(key, None)
    if reset_ranks:
        _reset_win_stats()


def _clear_model_caches() -> None:
    cache = _get_retriever_cache()
    cache.clear()
    toolkit = st.session_state.get("streamlit_toolkit")
    if toolkit is not None:
        rerankers = getattr(toolkit, "_rerankers", None)
        if isinstance(rerankers, dict):
            rerankers.clear()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def _sync_selection(app_ctx: AppContext) -> List[str]:
    """Render model picker and reset cached state when the trio changes."""
    selection = _render_model_picker(app_ctx)
    current_selection = tuple(selection)
    if st.session_state.get("active_models") != current_selection:
        st.session_state["active_models"] = current_selection
        _clear_retrieval_state(reset_ranks=True)
    return selection


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Streamlit winner-voting UI for TM retrievers.")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to the experiment suite YAML.",
    )
    args, _unknown = parser.parse_known_args()
    return args


ARGS = _parse_args()


@dataclass(slots=True)
class RetrievalResult:
    key: str
    label: str
    results: List[dict[str, object]]
    latency_ms: float | None
    error: str | None = None


@dataclass(slots=True)
class AppContext:
    experiments: Dict[str, ExperimentDefinition]
    toolkit: StrategyToolkit
    feedback_path: Path
    sidebar: st.delta_generator.DeltaGenerator
    default_selection: Tuple[str, ...]


class BaseRetriever:
    key: str
    label: str
    _top_k: int

    def retrieve(self, query: str) -> RetrievalResult:  # pragma: no cover - streamlit wiring
        raise NotImplementedError


class Bm25Retriever(BaseRetriever):
    def __init__(
        self,
        *,
        key: str,
        label: str,
        run: ExperimentRun,
        toolkit: StrategyToolkit,
        metadata_fields: Sequence[str],
    ) -> None:
        self.key = key
        self.label = label
        self._run = run
        self._toolkit = toolkit
        self._client = _build_weaviate_client(run.experiment.vector_store.url)
        self._metadata_fields = list(metadata_fields)
        self._top_k = max(1, min(TOP_K, run.retrieval.top_k))

    def retrieve(self, query: str) -> RetrievalResult:
        stripped = query.strip()
        if not stripped:
            return RetrievalResult(key=self.key, label=self.label, results=[], latency_ms=0.0)

        try:
            start = time.perf_counter()
            candidates = self._toolkit.query_bm25_topk(
                client=self._client,
                run=self._run,
                query_text=stripped,
                top_k=self._top_k,
                logger=LOGGER,
                return_properties=self._metadata_fields,
            )
            elapsed = (time.perf_counter() - start) * 1000.0
        except Exception as exc:  # pragma: no cover - interactive guard
            return RetrievalResult(
                key=self.key,
                label=self.label,
                results=[],
                latency_ms=None,
                error=f"BM25 query failed: {exc}",
            )

        formatted = [
            _format_candidate(candidate, self._metadata_fields, score_key="bm25_score")
            for candidate in candidates
        ]
        _normalize_scores_percent(formatted, raw_key="raw_score")
        return RetrievalResult(
            key=self.key,
            label=self.label,
            results=formatted,
            latency_ms=elapsed,
        )


class SemanticRetriever(BaseRetriever):
    def __init__(
        self,
        *,
        key: str,
        label: str,
        run: ExperimentRun,
        toolkit: StrategyToolkit,
        metadata_fields: Sequence[str],
        encode_query: Callable[[str], np.ndarray],
    ) -> None:
        self.key = key
        self.label = label
        self._run = run
        self._toolkit = toolkit
        self._client = _build_weaviate_client(run.experiment.vector_store.url)
        self._metadata_fields = list(metadata_fields)
        self._top_k = max(1, min(TOP_K, run.retrieval.top_k))
        self._query_prompt = run.experiment.model.query_prompt or "{text}"
        self._encode_query = encode_query

    def retrieve(self, query: str) -> RetrievalResult:
        stripped = query.strip()
        if not stripped:
            return RetrievalResult(key=self.key, label=self.label, results=[], latency_ms=0.0)
        prompted = self._query_prompt.format(text=stripped)
        try:
            start = time.perf_counter()
            vector = self._encode_query(prompted)
            candidates = self._toolkit.query_weaviate_candidates(
                client=self._client,
                run=self._run,
                query_vector=vector,
                limit=self._top_k,
                logger=LOGGER,
                return_properties=self._metadata_fields,
            )
            elapsed = (time.perf_counter() - start) * 1000.0
        except Exception as exc:  # pragma: no cover - interactive guard
            return RetrievalResult(
                key=self.key,
                label=self.label,
                results=[],
                latency_ms=None,
                error=f"Semantic query failed: {exc}",
            )

        formatted = [
            _format_candidate(candidate, self._metadata_fields, score_key="semantic_score")
            for candidate in candidates
        ]
        _normalize_scores_percent(formatted, raw_key="raw_score")
        return RetrievalResult(
            key=self.key,
            label=self.label,
            results=formatted,
            latency_ms=elapsed,
        )


class PensieveRetrieverAdapter(BaseRetriever):
    def __init__(self, *, key: str, label: str, experiment: ExperimentDefinition) -> None:
        pensieve_cfg = experiment.pensieve
        if pensieve_cfg is None:
            raise ConfigError(f"Experiment '{label}' is missing pensieve settings.")

        self.key = key
        self.label = label
        self._top_k = max(1, min(TOP_K, experiment.retrieval.top_k))
        try:
            self._retriever = PensieveRetriever(
                tm_directory=pensieve_cfg.tm_directory,
                source_language=pensieve_cfg.source_language,
                target_language=pensieve_cfg.target_language,
                threshold=pensieve_cfg.threshold,
                max_hits=pensieve_cfg.max_hits,
                okapi_home=pensieve_cfg.okapi_home,
                use_server=pensieve_cfg.use_server,
                server_url=pensieve_cfg.server_url,
            )
            self._retriever.index([])
        except PensieveUnavailableError as exc:
            raise ConfigError(str(exc)) from exc

    def retrieve(self, query: str) -> RetrievalResult:
        stripped = query.strip()
        if not stripped:
            return RetrievalResult(key=self.key, label=self.label, results=[], latency_ms=0.0)
        try:
            start = time.perf_counter()
            results = self._retriever.retrieve(stripped, self._top_k)
            elapsed = (time.perf_counter() - start) * 1000.0
        except Exception as exc:  # pragma: no cover - interactive guard
            return RetrievalResult(
                key=self.key,
                label=self.label,
                results=[],
                latency_ms=None,
                error=f"Pensieve retrieval failed: {exc}",
            )

        formatted = [
            {
                "source": item.unit.source,
                "target": item.unit.target,
                "raw_score": float(item.score),
                "score": float(item.score),
            }
            for item in results
        ]
        _normalize_scores_percent(formatted, raw_key="raw_score")
        return RetrievalResult(
            key=self.key,
            label=self.label,
            results=formatted,
            latency_ms=elapsed,
        )


def _apply_weaviate_override(
    experiments: Dict[str, ExperimentDefinition],
) -> Dict[str, ExperimentDefinition]:
    override_url = os.environ.get("WEAVIATE_URL")
    if not override_url:
        return experiments
    updated: Dict[str, ExperimentDefinition] = {}
    for name, experiment in experiments.items():
        if experiment.model.type is ModelType.FUZZY:
            updated[name] = experiment
            continue
        updated_vector_store = replace(experiment.vector_store, url=override_url)
        updated[name] = replace(experiment, vector_store=updated_vector_store)
    return updated


def _build_app_context(config_path: str) -> AppContext:
    suite = load_experiment_suite(config_path)
    experiments = _apply_weaviate_override({experiment.name: experiment for experiment in suite})
    if not experiments:
        raise ConfigError("Experiment configuration must define at least one experiment.")
    default_selection: List[str] = [name for name in DEFAULT_SELECTION if name in experiments]
    if len(default_selection) < min(3, len(experiments)):
        for name in sorted(experiments):
            if name not in default_selection:
                default_selection.append(name)
            if len(default_selection) >= min(3, len(experiments)):
                break
    if "streamlit_toolkit" not in st.session_state:
        st.session_state["streamlit_toolkit"] = StrategyToolkit()
    return AppContext(
        experiments=experiments,
        toolkit=st.session_state["streamlit_toolkit"],
        feedback_path=FEEDBACK_PATH,
        sidebar=st.sidebar.empty(),
        default_selection=tuple(default_selection[:3]),
    )


def _collect_weaviate_urls(
    experiments: Dict[str, ExperimentDefinition],
    selection: Sequence[str],
) -> Tuple[str, ...]:
    urls: List[str] = []
    for name in selection:
        experiment = experiments.get(name)
        if experiment is None:
            continue
        if experiment.model.type is ModelType.FUZZY:
            continue
        urls.append(experiment.vector_store.url)
    return tuple(sorted(set(urls)))


def _render_model_picker(app_ctx: AppContext) -> List[str]:
    names = sorted(app_ctx.experiments)
    if not names:
        return []
    st.sidebar.subheader("Model slots")
    selection: List[str] = []
    used: set[str] = set()
    for idx in range(3):
        available = [name for name in names if name not in used]
        if not available:
            available = names
        default_value = None
        if idx < len(app_ctx.default_selection):
            candidate = app_ctx.default_selection[idx]
            if candidate in available:
                default_value = candidate
        if default_value is None:
            default_value = available[0]
        index = available.index(default_value) if default_value in available else 0
        choice = st.sidebar.selectbox(
            f"Slot {idx + 1}",
            options=available,
            index=index,
            key=f"model_slot_{idx}",
        )
        selection.append(choice)
        used.add(choice)
    return selection


def _build_retriever(
    config_path: str,
    experiment: ExperimentDefinition,
    toolkit: StrategyToolkit,
    *,
    ui_progress: Callable[[int, int], None] | None = None,
    ui_log: Callable[[str], None] | None = None,
) -> BaseRetriever:
    run = ExperimentRun(
        experiment=experiment,
        seed=(experiment.seeds[0] if experiment.seeds else None),
    )
    label = experiment.name
    model_type = experiment.model.type

    cache = _get_retriever_cache()
    cache_key = (config_path, experiment.name)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    if model_type is ModelType.FUZZY and experiment.pensieve is not None:
        retriever = PensieveRetrieverAdapter(
            key=experiment.name,
            label=label,
            experiment=experiment,
        )
    elif model_type is ModelType.BM25:
        _assert_collection_ready(run, experiment)
        metadata_fields = _discover_metadata_fields(
            run.experiment.vector_store.url,
            run.collection_name,
        )
        retriever = Bm25Retriever(
            key=experiment.name,
            label=label,
            run=run,
            toolkit=toolkit,
            metadata_fields=metadata_fields,
        )
    elif model_type in {
        ModelType.SENTENCE_EMBEDDING,
        ModelType.TRANSFORMER,
        ModelType.SEQ2SEQ,
        ModelType.DECODER_ONLY,
    }:
        _assert_collection_ready(run, experiment)
        metadata_fields = _discover_metadata_fields(
            run.experiment.vector_store.url,
            run.collection_name,
        )
        _encode_documents, encode_query = _build_embedding_functions(toolkit, experiment)
        retriever = SemanticRetriever(
            key=experiment.name,
            label=label,
            run=run,
            toolkit=toolkit,
            metadata_fields=metadata_fields,
            encode_query=encode_query,
        )
    else:
        raise ConfigError(
            f"Experiment '{experiment.name}' with model.type='{model_type.value}' "
            "is not supported in the Streamlit UI."
        )

    cache[cache_key] = retriever
    return retriever


def _load_translation_units(experiment: ExperimentDefinition) -> List[TranslationUnit]:
    path = experiment.data.translation_memories_path
    cache_key = str(path.resolve())
    if cache_key in TRANSLATION_CACHE:
        return TRANSLATION_CACHE[cache_key]
    units = load_tmx_units(
        path,
        source_language=experiment.data.source_language,
        target_language=experiment.data.target_language,
    )
    if not units:
        raise ConfigError(f"No translation units found under {path}.")
    TRANSLATION_CACHE[cache_key] = units
    return units


def _load_test_units(experiment: ExperimentDefinition) -> List[TranslationUnit]:
    path = experiment.data.test_data_path or experiment.data.translation_memories_path
    cache_key = f"test::{Path(path).resolve()}"
    if cache_key in TRANSLATION_CACHE:
        return TRANSLATION_CACHE[cache_key]
    units = load_tmx_units(
        path,
        source_language=experiment.data.source_language,
        target_language=experiment.data.target_language,
    )
    TRANSLATION_CACHE[cache_key] = units
    return units


def _needs_seeding(client: weaviate.Client, class_name: str) -> bool:
    try:
        if not client.schema.exists(class_name):
            return True
        response = (
            client.query.aggregate(class_name)
            .with_meta_count()
            .do()
        )
        aggregate = (
            response.get("data", {})
            .get("Aggregate", {})
            .get(class_name, [])
            if isinstance(response, dict)
            else []
        )
        if not aggregate:
            return True
        count = aggregate[0].get("meta", {}).get("count", 0)
        return int(count) == 0
    except Exception:
        return True


def _validate_pensieve_assets(experiment: ExperimentDefinition) -> str:
    pensieve_cfg = experiment.pensieve
    if pensieve_cfg is None:
        raise ConfigError(f"Experiment '{experiment.name}' is missing pensieve settings.")

    if pensieve_cfg.use_server:
        if not pensieve_cfg.server_url:
            raise ConfigError(
                "Experiment "
                f"'{experiment.name}' requires pensieve.server_url when use_server is true."
            )
    elif not pensieve_cfg.tm_directory:
        raise ConfigError(f"Experiment '{experiment.name}' is missing pensieve.tm_directory.")
    tm_directory_value = pensieve_cfg.tm_directory or "."
    tm_directory = Path(tm_directory_value).expanduser()
    if not pensieve_cfg.use_server:
        if not tm_directory.exists():
            raise ConfigError(f"Pensieve TM directory not found: {tm_directory}")
        if not tm_directory.is_dir():
            raise ConfigError(f"Pensieve TM path must be a directory: {tm_directory}")
        if not any(tm_directory.iterdir()):
            raise ConfigError(
                f"Pensieve TM directory {tm_directory} is empty. Build the TM before seeding."
            )
    retriever = PensieveRetriever(
        tm_directory=tm_directory,
        source_language=pensieve_cfg.source_language,
        target_language=pensieve_cfg.target_language,
        threshold=pensieve_cfg.threshold,
        max_hits=pensieve_cfg.max_hits,
        okapi_home=pensieve_cfg.okapi_home,
        use_server=pensieve_cfg.use_server,
        server_url=pensieve_cfg.server_url,
    )
    retriever.index([])
    if pensieve_cfg.use_server:
        return "Pensieve server configuration validated"
    return f"Pensieve TM ready at {tm_directory}"
def _normalize_tm_dir(path: Path) -> tuple[Path, Path]:
    if path.suffix.lower() == ".pentm":
        base = path.with_suffix("")
        target = path
    else:
        base = path
        target = path.with_suffix(".pentm")
    return base, target


def _resolve_tikal(okapi_home: Path | None) -> str:
    candidates = ["tikal"]
    if okapi_home:
        candidates = [
            str(okapi_home / "tikal.sh"),
            str(okapi_home / "tikal.bat"),
            str(okapi_home / "tikal.cmd"),
            str(okapi_home / "tikal"),
        ] + candidates
    for candidate in candidates:
        if Path(candidate).exists() or candidate == "tikal":
            return candidate
    return "tikal"


def _write_tmx(units: Sequence[TranslationUnit], src_lang: str, trg_lang: str, path: Path) -> None:
    import xml.etree.ElementTree as ET  # local import to avoid startup cost

    root = ET.Element("tmx", version="1.4")
    header = ET.SubElement(
        root,
        "header",
        srclang=src_lang,
        adminlang="en-us",
        datatype="PlainText",
        creationtool="tm-retrieval",
        creationtoolversion="0.1.0",
    )
    header.set("segtype", "sentence")
    body = ET.SubElement(root, "body")
    for idx, unit in enumerate(units, start=1):
        tu = ET.SubElement(body, "tu", tuid=str(idx))
        tuv_src = ET.SubElement(tu, "tuv", attrib={"xml:lang": src_lang})
        seg_src = ET.SubElement(tuv_src, "seg")
        seg_src.text = unit.source

        tuv_trg = ET.SubElement(tu, "tuv", attrib={"xml:lang": trg_lang})
        seg_trg = ET.SubElement(tuv_trg, "seg")
        seg_trg.text = unit.target

    tree = ET.ElementTree(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _build_pensieve_tm(
    experiment: ExperimentDefinition,
    *,
    translation_units: Sequence[TranslationUnit],
    log_fn: Callable[[str], None] | None = None,
) -> Path:
    pensieve_cfg = experiment.pensieve
    if pensieve_cfg is None:
        raise ConfigError(f"Experiment '{experiment.name}' is missing pensieve settings.")

    tm_directory = Path(pensieve_cfg.tm_directory or "").expanduser()
    base_dir, target_dir = _normalize_tm_dir(tm_directory)
    okapi_home = Path(pensieve_cfg.okapi_home).expanduser() if pensieve_cfg.okapi_home else None
    if log_fn:
        log_fn(f"🧮 Building Pensieve TM with {len(translation_units)} units")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmx_path = Path(tmpdir) / "dataset.tmx"
        _write_tmx(
            translation_units,
            pensieve_cfg.source_language,
            pensieve_cfg.target_language,
            tmx_path,
        )
        tikal_bin = _resolve_tikal(okapi_home)
        cmd = [
            tikal_bin,
            "-imp",
            str(base_dir),
            str(tmx_path),
            "-sl",
            pensieve_cfg.source_language,
            "-tl",
            pensieve_cfg.target_language,
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:  # pragma: no cover - external dep
            raise ConfigError(f"Tikal binary not found: {tikal_bin}") from exc
        except subprocess.CalledProcessError as exc:  # pragma: no cover - external dep
            output = exc.stderr or exc.stdout or str(exc)
            raise ConfigError(f"Tikal import failed: {output}") from exc

    if not target_dir.exists():
        raise ConfigError(f"Expected Pensieve TM directory not created at {target_dir}")
    return target_dir


def _validate_or_build_pensieve(
    experiment: ExperimentDefinition,
    *,
    translation_units: Sequence[TranslationUnit],
    reset: bool,
    log_fn: Callable[[str], None] | None = None,
) -> str:
    pensieve_cfg = experiment.pensieve
    if pensieve_cfg is None:
        raise ConfigError(f"Experiment '{experiment.name}' is missing pensieve settings.")

    tm_directory = Path(pensieve_cfg.tm_directory or "").expanduser()
    need_build = reset or not tm_directory.exists() or not any(tm_directory.iterdir())

    if need_build and pensieve_cfg.use_server:
        raise ConfigError(
            "Experiment "
            f"'{experiment.name}' uses Pensieve server mode; cannot build local TM automatically."
        )

    if need_build:
        if log_fn:
            log_fn(f"🚧 Building Pensieve TM at {tm_directory}")
        _build_pensieve_tm(
            experiment,
            translation_units=translation_units,
            log_fn=log_fn,
        )

    retriever = PensieveRetriever(
        tm_directory=tm_directory,
        source_language=pensieve_cfg.source_language,
        target_language=pensieve_cfg.target_language,
        threshold=pensieve_cfg.threshold,
        max_hits=pensieve_cfg.max_hits,
        okapi_home=pensieve_cfg.okapi_home,
        use_server=pensieve_cfg.use_server,
        server_url=pensieve_cfg.server_url,
    )
    retriever.index([])
    if pensieve_cfg.use_server:
        return "Pensieve server configuration validated"
    return f"Pensieve TM ready at {tm_directory}"


def _assert_collection_ready(run: ExperimentRun, experiment: ExperimentDefinition) -> None:
    client = _build_weaviate_client(experiment.vector_store.url)
    if _needs_seeding(client, run.collection_name):
        raise ConfigError(
            f"Collection '{run.collection_name}' is missing or empty. "
            "Seed it from the 'Seeding' page before running retrieval."
        )


def _apply_batch_overrides(
    experiment: ExperimentDefinition,
    *,
    vector_batch_size: int | None,
    embedding_batch_size: int | None,
) -> ExperimentDefinition:
    updated = experiment
    if vector_batch_size:
        updated_vector = replace(experiment.vector_store, batch_size=int(vector_batch_size))
        updated = replace(updated, vector_store=updated_vector)
    if embedding_batch_size:
        updated_model = replace(updated.model, batch_size=int(embedding_batch_size))
        updated = replace(updated, model=updated_model)
    return updated


def _build_embedding_functions(
    toolkit: StrategyToolkit,
    experiment: ExperimentDefinition,
) -> tuple[Callable[[Sequence[str]], np.ndarray], Callable[[str], np.ndarray]]:
    model_cfg = experiment.model
    loader = (model_cfg.loader or "sentence-transformers").lower()
    model_type = model_cfg.type
    device = resolve_device(model_cfg.device, logger=LOGGER)
    normalize_embeddings = bool(model_cfg.normalize_embeddings)
    index_batch_size = model_cfg.batch_size or 64
    query_batch_size = model_cfg.query_batch_size or 1

    if loader == "laser":
        try:
            from laserembeddings import Laser
        except ImportError as exc:  # pragma: no cover - optional dependency guard
            raise ConfigError(
                "LASER loader selected but 'laserembeddings' is not installed."
            ) from exc

        laser = Laser()
        source_lang = toolkit.resolve_language_code(experiment.data.source_language, default="en")

        def _normalize(matrix: np.ndarray) -> np.ndarray:
            if not normalize_embeddings:
                return matrix
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return matrix / norms

        def encode_documents(texts: Sequence[str]) -> np.ndarray:
            if not texts:
                return np.empty((0, 1024), dtype=np.float32)
            embeddings = laser.embed_sentences(list(texts), lang=source_lang)
            return _normalize(np.asarray(embeddings, dtype=np.float32))

        def encode_query(text: str) -> np.ndarray:
            vector = encode_documents([text])
            return vector.reshape(-1)

        return encode_documents, encode_query

    if loader in {"openai", "fireworks"}:
        (
            encode_documents,
            encode_query,
            _encode_query_batch,
            _usage,
            _dim,
        ) = toolkit.build_remote_embedding_functions(
            model_cfg=model_cfg,
            index_batch_size=index_batch_size,
            query_batch_size=query_batch_size,
            normalize_embeddings=normalize_embeddings,
            logger=LOGGER,
        )
        return encode_documents, encode_query

    if loader in {"huggingface", "hf"} or model_type in {ModelType.SEQ2SEQ, ModelType.DECODER_ONLY}:
        return toolkit.build_hf_embedding_functions(
            model_cfg=model_cfg,
            model_type=model_type,
            device=device,
            index_batch_size=index_batch_size,
            query_batch_size=query_batch_size,
            normalize_embeddings=normalize_embeddings,
            logger=LOGGER,
        )

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_cfg.name, device=device)

    def encode_documents(texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, model.get_sentence_embedding_dimension()), dtype=np.float32)  # type: ignore[arg-type]
        return model.encode(
            list(texts),
            batch_size=index_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=False,
        )

    def encode_query(text: str) -> np.ndarray:
        vector = model.encode(
            [text],
            batch_size=query_batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=False,
        )
        return vector.reshape(-1)

    return encode_documents, encode_query


def _build_weaviate_client(url: str) -> weaviate.Client:
    try:
        return weaviate.Client(url=url)
    except Exception as exc:  # pragma: no cover - network guard
        raise ConfigError(f"Unable to connect to Weaviate at {url}: {exc}") from exc


def _normalize_scores_percent(
    candidates: Sequence[dict[str, object]],
    *,
    score_key: str = "score",
    raw_key: str = "raw_score",
    decimals: int = 1,
) -> None:
    for candidate in candidates:
        raw = candidate.get(raw_key, candidate.get(score_key, 0.0))
        if isinstance(raw, str):
            try:
                raw = float(raw)
            except ValueError:
                raw = 0.0
        if not isinstance(raw, (int, float, np.floating)):
            raw = 0.0
        candidate[raw_key] = float(raw)
        if 0.0 <= raw <= 1.0001:
            percent = raw * 100.0
        else:
            percent = raw
        candidate[score_key] = round(percent, decimals)


def _discover_metadata_fields(url: str, class_name: str) -> List[str]:
    client = _build_weaviate_client(url)
    try:
        schema = client.schema.get()
    except Exception:
        return []
    classes = schema.get("classes", []) if isinstance(schema, dict) else []
    for entry in classes:
        if entry.get("class") != class_name:
            continue
        available = {prop.get("name") for prop in entry.get("properties", []) if prop.get("name")}
        return [field for field in METADATA_CANDIDATES if field in available]
    return []


def _check_weaviate(urls: Sequence[str]) -> tuple[bool, str | None]:
    if not urls:
        return True, None
    def _probe(url: str) -> tuple[bool, str | None]:
        paths = ("/v1/.well-known/ready", "/.well-known/ready")
        errors: List[str] = []
        for path in paths:
            ready_url = url.rstrip("/") + path
            try:
                request = urllib.request.Request(ready_url, method="GET")
                with urllib.request.urlopen(request, timeout=3.0) as response:
                    if response.status == 200:
                        return True, None
                    errors.append(f"{ready_url} (HTTP {response.status})")
            except urllib.error.URLError as exc:
                errors.append(f"{ready_url} ({exc})")
        return False, "; ".join(errors)

    for url in urls:
        ok, details = _probe(url)
        if not ok:
            return False, details
    return True, None


def _ensure_weaviate_ready(urls: Sequence[str]) -> tuple[bool, str | None]:
    ready, reason = _check_weaviate(urls)
    if ready:
        return True, None
    hint = reason or (
        "Weaviate readiness probe failed. Start Weaviate manually "
        "(e.g., docker compose up -d weaviate) and retry."
    )
    return False, hint


def _format_candidate(
    candidate: dict[str, object],
    metadata_fields: Sequence[str],
    *,
    score_key: str,
) -> dict[str, object]:
    score_raw = candidate.get(score_key, 0.0)
    score = 0.0
    if isinstance(score_raw, (int, float)):
        score = float(score_raw)
    elif isinstance(score_raw, str):
        try:
            score = float(score_raw)
        except ValueError:
            score = 0.0
    return {
        "source": candidate.get("source", ""),
        "target": candidate.get("target", ""),
        "raw_score": score,
        "score": score,
    }


def _format_choice_label(result: RetrievalResult) -> str:
    hits = len(result.results)
    status = "no results" if hits == 0 else f"{hits} hits"
    latency = f"{result.latency_ms:.0f} ms" if result.latency_ms else "–"
    return f"{result.label} • {status} • {latency}"


def _render_result_grid(
    results: Dict[str, RetrievalResult],
    order: Sequence[str],
    *,
    winner_selection: str | None,
) -> None:
    columns = st.columns(len(order))
    for col, key in zip(columns, order, strict=False):
        result = results.get(key)
        if not result:
            continue
        with col:
            header_cols = st.columns([3, 1])
            header_cols[0].markdown(f"### {result.label}")
            is_selected = winner_selection == key
            if header_cols[1].button(
                "Pick" if not is_selected else "Picked",
                key=f"pick_winner_{key}",
                type="primary" if is_selected else "secondary",
                help="Mark this retriever as the winner for the current query.",
            ):
                st.session_state["winner_selection"] = key
                st.session_state["ranking_saved"] = False
                st.session_state.pop("ranking_message", None)
            meta_cols = st.columns(2)
            meta_cols[0].metric("Matches", len(result.results))
            latency_value = f"{result.latency_ms:.1f}" if result.latency_ms else "—"
            meta_cols[1].metric("Latency (ms)", latency_value)
            if result.error:
                st.error(result.error)
                continue
            if not result.results:
                st.info("No matches returned.")
                continue
            rows: List[dict[str, object]] = []
            for item in result.results:
                rows.append(
                    {
                        "Score (%)": item.get("score", ""),
                        "Source": item.get("source", ""),
                        "Target": item.get("target", ""),
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)


def _seed_experiment_interactive(
    *,
    app_ctx: AppContext,
    config_path: str,
    experiment: ExperimentDefinition,
    translation_units: Sequence[TranslationUnit] | None,
    vector_batch_size: int | None,
    embedding_batch_size: int | None,
    reset_collections: bool,
    progress_bar: st.delta_generator.DeltaGenerator,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[str, bool]:
    model_type = experiment.model.type
    if model_type is ModelType.FUZZY:
        progress_bar.progress(0.2, text=f"{experiment.name}: building Pensieve TM")
        units = list(translation_units or _load_translation_units(experiment))
        try:
            message = _validate_or_build_pensieve(
                experiment,
                translation_units=units,
                reset=reset_collections,
                log_fn=log_fn,
            )
        except Exception:
            progress_bar.progress(0.0, text=f"{experiment.name}: Pensieve build failed")
            raise
        progress_bar.progress(1.0, text=f"{experiment.name}: Pensieve ready")
        if log_fn:
            log_fn(f"✅ {experiment.name}: {message}")
        _get_retriever_cache().pop((config_path, experiment.name), None)
        return f"{experiment.name}: {message}", True

    updated_experiment = _apply_batch_overrides(
        experiment,
        vector_batch_size=vector_batch_size,
        embedding_batch_size=embedding_batch_size,
    )
    run = ExperimentRun(
        experiment=updated_experiment,
        seed=(updated_experiment.seeds[0] if updated_experiment.seeds else None),
    )
    if log_fn:
        log_fn(
            f"🔎 {experiment.name}: checking collection '{run.collection_name}' at "
            f"{updated_experiment.vector_store.url}"
        )
    client = _build_weaviate_client(updated_experiment.vector_store.url)
    needs_seed = reset_collections or _needs_seeding(client, run.collection_name)
    if not needs_seed:
        progress_bar.progress(1.0, text=f"{experiment.name}: already seeded")
        if log_fn:
            log_fn(f"✅ {experiment.name}: collection already populated; no action taken.")
        return f"{experiment.name}: already seeded, nothing to do.", False

    translation_units = list(translation_units or _load_translation_units(updated_experiment))
    total_units = len(translation_units)
    denom = max(total_units, 1)

    def _update_progress(done: int, total: int) -> None:
        total_count = max(total, denom)
        fraction = min(1.0, done / total_count) if total_count else 1.0
        progress_bar.progress(
            fraction,
            text=f"{experiment.name}: {done}/{total_count} queued",
        )

    if model_type is ModelType.BM25:
        progress_bar.progress(
            0.0,
            text=(
                f"{experiment.name}: seeding BM25 "
                f"(batch {updated_experiment.vector_store.batch_size})"
            ),
        )
        if log_fn:
            log_fn(
                f"🚚 {experiment.name}: seeding BM25 collection '{run.collection_name}' "
                f"with {total_units} units (batch {updated_experiment.vector_store.batch_size})"
            )
        app_ctx.toolkit.seed_bm25_collection(
            run,
            client,
            translation_units,
            LOGGER,
            reset=reset_collections or client.schema.exists(run.collection_name),
            progress_callback=_update_progress,
        )
        progress_bar.progress(
            1.0,
            text=f"{experiment.name}: seeded {total_units} translation units.",
        )
        if log_fn:
            log_fn(f"✅ {experiment.name}: BM25 seeding finished.")
        _get_retriever_cache().pop((config_path, experiment.name), None)
        return f"{experiment.name}: seeded {total_units} units to BM25.", True

    encode_documents, _ = _build_embedding_functions(app_ctx.toolkit, updated_experiment)
    doc_prompt = updated_experiment.model.document_prompt or "{text}"
    passages = [doc_prompt.format(text=unit.source.strip()) for unit in translation_units]
    progress_bar.progress(
        0.0,
        text=(
            f"{experiment.name}: encoding {len(passages)} units "
            f"(batch {updated_experiment.model.batch_size or 64})"
        ),
    )
    if log_fn:
        log_fn(
            f"🧮 {experiment.name}: encoding {len(passages)} units "
            f"(batch {updated_experiment.model.batch_size or 64})"
        )
    embeddings = encode_documents(passages)
    if embeddings.size == 0:
        raise ConfigError(f"Unable to encode translation units for experiment '{experiment.name}'.")
    if log_fn:
        log_fn(
            f"🚚 {experiment.name}: seeding vector collection '{run.collection_name}' "
            f"with {total_units} units (batch {updated_experiment.vector_store.batch_size})"
        )
    app_ctx.toolkit.seed_vector_store(
        run,
        translation_units,
        embeddings,
        LOGGER,
        reset=reset_collections or client.schema.exists(run.collection_name),
        progress_callback=_update_progress,
    )
    progress_bar.progress(
        1.0,
        text=f"{experiment.name}: seeded {total_units} translation units.",
    )
    if log_fn:
        log_fn(f"✅ {experiment.name}: vector seeding finished.")
    _get_retriever_cache().pop((config_path, experiment.name), None)
    return f"{experiment.name}: seeded {total_units} units to vector store.", True


def _render_seeding_panel(
    app_ctx: AppContext,
    config_path: str,
    defaults: Sequence[str],
) -> None:
    with st.expander("Seed or reset experiments", expanded=False):
        st.write(
            "Use this panel to seed Weaviate collections and override ingestion batch sizes "
            "before running retrieval."
        )
        names = sorted(app_ctx.experiments)
        default_selection = [name for name in defaults if name in names] or names[:3]
        overrides: Dict[str, dict[str, int | None]] = {}
        with st.form("seeding-form"):
            sample_size = st.number_input(
                "Sample size for seeding (0 = full dataset)",
                min_value=0,
                value=10000,
                help="Applies a shared random sample to all selected experiments.",
            )
            sample_seed = st.number_input(
                "Sampling seed",
                min_value=0,
                value=42,
                help="Deterministic seed for sampling when sample size > 0.",
            )
            selected = st.multiselect(
                "Experiments to seed",
                options=names,
                default=default_selection,
                help=(
                    "Only BM25 and semantic experiments are seeded; "
                    "Pensieve is skipped automatically."
                ),
            )
            reset_collections = st.checkbox(
                "Reset existing Weaviate collections before seeding",
                value=False,
                help="Drops and recreates classes when enabled.",
                key="seed_reset_toggle",
            )
            for name in selected:
                experiment = app_ctx.experiments[name]
                st.markdown(f"**{experiment.name}** ({experiment.model.type.value})")
                col1, col2 = st.columns(2)
                vector_batch = col1.number_input(
                    f"Weaviate batch size for {name}",
                    min_value=1,
                    value=int(experiment.vector_store.batch_size),
                    key=f"seed_vector_batch_{name}",
                    help="Batch size for Weaviate ingestion.",
                )
                embed_batch: int | None = None
                if experiment.model.type in {
                    ModelType.SENTENCE_EMBEDDING,
                    ModelType.TRANSFORMER,
                    ModelType.SEQ2SEQ,
                    ModelType.DECODER_ONLY,
                }:
                    embed_batch = col2.number_input(
                        f"Embedding batch size for {name}",
                        min_value=1,
                        value=int(experiment.model.batch_size or 64),
                        key=f"seed_embed_batch_{name}",
                        help="Batch size for embedding the source segments during seeding.",
                    )
                else:
                    col2.caption("Embedding batch size not used for this experiment.")
                overrides[name] = {
                    "vector_batch": int(vector_batch),
                    "embed_batch": int(embed_batch) if embed_batch is not None else None,
                }
                st.divider()
            seed_clicked = st.form_submit_button("Seed selected experiments", type="primary")

        progress_container = st.container()
        log_container = st.container()

        if seed_clicked:
            if not selected:
                log_container.warning("Choose at least one experiment to seed.")
                return
            seeded_any = False
            sample_cache: Dict[tuple[Path, int, int], List[TranslationUnit]] = {}
            for name in selected:
                experiment = app_ctx.experiments.get(name)
                if experiment is None:
                    log_container.error(f"Unknown experiment '{name}'.")
                    continue
                status_box = progress_container.container()
                status_box.markdown(f"🟡 {name}: starting...")
                progress_bar = status_box.progress(0.0, text=f"{name}: starting...")
                vector_batch = overrides.get(name, {}).get("vector_batch")
                embed_batch = overrides.get(name, {}).get("embed_batch")
                logs: List[str] = []

                def _log(message: str, _logs: List[str] = logs, _box=status_box) -> None:
                    _logs.append(message)
                    _box.markdown("\n".join(_logs))

                sampled_units: List[TranslationUnit] | None = None
                try:
                    if sample_size > 0:
                        key = (
                            experiment.data.translation_memories_path.resolve(),
                            int(sample_size),
                            int(sample_seed),
                        )
                        if key in sample_cache:
                            sampled_units = sample_cache[key]
                        else:
                            all_units = _load_translation_units(experiment)
                            if len(all_units) > sample_size:
                                rng = random.Random(int(sample_seed))
                                sampled_units = rng.sample(all_units, k=int(sample_size))
                            else:
                                sampled_units = list(all_units)
                            sample_cache[key] = sampled_units
                        _log(
                            f"📦 Using shared sample of {len(sampled_units)} units "
                            f"(seed {sample_seed})"
                        )
                except Exception as exc:  # pragma: no cover - defensive guard
                    _log(f"⚠️ Sampling failed, using full dataset: {exc}")
                    sampled_units = None

                try:
                    message, seeded = _seed_experiment_interactive(
                        app_ctx=app_ctx,
                        config_path=config_path,
                        experiment=experiment,
                        translation_units=sampled_units,
                        vector_batch_size=vector_batch,
                        embedding_batch_size=embed_batch,
                        reset_collections=reset_collections,
                        progress_bar=progress_bar,
                        log_fn=_log,
                    )
                    seeded_any = seeded_any or seeded
                    if seeded:
                        _log(f"✅ {message}")
                        log_container.success(message)
                    else:
                        _log(f"ℹ️ {message}")
                        log_container.info(message)
                except Exception as exc:  # pragma: no cover - interactive guard
                    progress_bar.progress(0.0, text=f"{name}: failed")
                    _log(f"❌ {name}: {exc}")
                    log_container.error(f"{name}: {exc}")
            if seeded_any:
                _clear_retrieval_state()


def _render_sidebar(
    app_ctx: AppContext,
    order: Sequence[str],
    label_map: Dict[str, str],
) -> None:
    counts = st.session_state.get("win_counts", {})
    total = st.session_state.get("win_submissions", 0)
    with app_ctx.sidebar.container():
        st.header("Winner tally")
        st.write(f"Wins for current trio: {total}")
        for key in order:
            label = label_map.get(key, key)
            data = counts.get(key, {})
            st.markdown(f"**{label}** — wins: {data.get('wins', 0)}")
            st.divider()


def _append_feedback(row: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    start = time.monotonic()
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.monotonic() - start > 10:
                raise TimeoutError(f"Unable to acquire feedback lock at {lock_path}") from None
            time.sleep(0.1)
    try:
        with path.open("a", encoding="utf-8") as handle:
            json.dump(row, handle, ensure_ascii=False)
            handle.write("\n")
    finally:
        try:
            os.remove(lock_path)
        except FileNotFoundError:
            pass


def _update_win_stats(winner: str) -> None:
    counts = st.session_state.setdefault("win_counts", {})
    model_counts = counts.setdefault(winner, {"wins": 0})
    model_counts["wins"] = model_counts.get("wins", 0) + 1
    st.session_state["win_submissions"] = st.session_state.get("win_submissions", 0) + 1


def _build_feedback_record(
    query: str,
    winner: str,
    results: Dict[str, RetrievalResult],
) -> dict[str, object]:
    return {
        "timestamp_iso": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "winner": winner,
        "model_results": {
            key: {
                "latency_ms": result.latency_ms,
                "results": [dict(item) for item in result.results],
            }
            for key, result in results.items()
        },
    }


def _render_feedback_charts(
    app_ctx: AppContext,
    highlight_models: Sequence[str],
    label_map: Dict[str, str],
) -> None:
    counts = st.session_state.get("win_counts", {})
    total = st.session_state.get("win_submissions", 0)
    if not counts or total == 0:
        st.info("No winner selections submitted for the current trio.")
        return

    models = list(highlight_models or counts.keys())
    wins = {label_map.get(model, model): counts.get(model, {}).get("wins", 0) for model in models}

    st.subheader("Winner counts (current selection)")
    st.caption(f"Submissions: {total}")
    st.bar_chart(wins, use_container_width=True)

    feedback_content = ""
    try:
        if app_ctx.feedback_path.exists():
            feedback_content = app_ctx.feedback_path.read_text(encoding="utf-8")
    except Exception:
        feedback_content = ""
    if feedback_content:
        st.download_button(
            "Download winner votes",
            data=feedback_content,
            file_name="winner_votes.jsonl",
            mime="application/json",
        )
    else:
        st.caption("No votes stored yet; run a retrieval and pick a winner to enable download.")


def _render_feedback_page(
    app_ctx: AppContext,
    selection: Sequence[str],
    label_map: Dict[str, str],
) -> None:
    _render_feedback_charts(app_ctx, selection, label_map)


def _prepare_retrievers(
    app_ctx: AppContext,
    selection: Sequence[str],
    *,
    config_path: str,
) -> Dict[str, BaseRetriever]:
    retrievers: Dict[str, BaseRetriever] = {}
    cache = _get_retriever_cache()
    for name in selection:
        experiment = app_ctx.experiments[name]
        cache_key = (config_path, experiment.name)
        cached = cache.get(cache_key)
        if cached is not None:
            retrievers[name] = cached
            continue
        with st.spinner(f"Preparing {experiment.name}..."):
            retrievers[name] = _build_retriever(config_path, experiment, app_ctx.toolkit)
    return retrievers


def _render_retrieval_page(
    app_ctx: AppContext,
    selection: Sequence[str],
    label_map: Dict[str, str],
) -> None:
    urls = _collect_weaviate_urls(app_ctx.experiments, selection)
    ready, reason = _ensure_weaviate_ready(urls)
    if not ready:
        guidance = (
            reason
            or "Refer to https://docs.weaviate.io/weaviate/quickstart/local for setup guidance."
        )
        st.error(f"Weaviate is not available.\n{guidance}")
        return

    controls_col, status_col = st.columns([1, 3])
    with controls_col:
        if st.button(
            "Unload models",
            help=(
                "Drop cached retrievers and free GPU/CPU memory. "
                "Reloads will happen on the next retrieval run."
            ),
        ):
            _clear_model_caches()
            _clear_retrieval_state(reset_ranks=False)
            st.success(
                "Cleared cached retrievers. Models will reload when you run retrieval again."
            )
            return
    cached_count = len(_get_retriever_cache())
    status_col.caption(f"Cached retrievers: {cached_count}")

    sample_cols = st.columns([1, 2, 2])
    sample_target_box = sample_cols[2].empty()
    if sample_cols[0].button("Random test sample"):
        if not selection:
            st.warning("Select at least one experiment to sample from.")
        else:
            experiment = app_ctx.experiments[selection[0]]
            units = _load_test_units(experiment)
            if not units:
                st.warning(f"No test units found at {experiment.data.test_data_path}.")
            else:
                unit = random.choice(units)
                st.session_state["query_input"] = unit.source
                st.session_state["sampled_unit"] = {"source": unit.source, "target": unit.target}
    sampled_unit = st.session_state.get("sampled_unit")
    if sampled_unit:
        sample_target_box.info(
            f"**Sample target**\n\n{sampled_unit.get('target', '')}",
            icon="📝",
        )

    query = st.text_area("Source sentence", key="query_input", height=120)
    run_clicked = st.button("Run retrieval", type="primary")

    if run_clicked:
        stripped = query.strip()
        if not stripped:
            st.warning("Enter a non-empty query before running retrieval.")
        else:
            results: Dict[str, RetrievalResult] = {}
            try:
                retrievers = _prepare_retrievers(app_ctx, selection, config_path=ARGS.config)
            except ConfigError as exc:
                st.error(str(exc))
                return
            with st.spinner("Running retrievers..."):
                for name in selection:
                    retriever = retrievers[name]
                    results[name] = retriever.retrieve(stripped)
            st.session_state["latest_query"] = stripped
            st.session_state["latest_results"] = results
            st.session_state.pop("winner_selection", None)
            st.session_state["ranking_saved"] = False
            st.session_state.pop("ranking_message", None)

    latest_results: Dict[str, RetrievalResult] = st.session_state.get("latest_results", {})
    latest_query: str | None = st.session_state.get("latest_query")

    if not latest_results:
        return

    st.subheader("Retriever outputs")
    winner_selection = st.session_state.get("winner_selection")
    _render_result_grid(latest_results, selection, winner_selection=winner_selection)
    st.subheader("Pick the winner")
    active = [latest_results[name] for name in selection if name in latest_results]
    ranked_models = [res for res in active if res.results]
    if not ranked_models:
        st.info("Voting is disabled because none of the models returned results for this query.")
        return

    clear_cols = st.columns([1, 4])
    if clear_cols[0].button("Clear selection"):
        st.session_state["winner_selection"] = None
        st.session_state["ranking_saved"] = False
        st.session_state.pop("ranking_message", None)
        st.session_state.pop("saved_winner_token", None)
        winner_selection = None

    preview = (
        label_map.get(winner_selection, winner_selection)
        if winner_selection
        else "No winner selected"
    )
    st.caption(f"Selection: {preview}")

    token = (winner_selection, latest_query)
    saved_token = st.session_state.get("saved_winner_token")
    if winner_selection and winner_selection in latest_results and saved_token != token:
        try:
            record = _build_feedback_record(latest_query or "", winner_selection, latest_results)
            _append_feedback(record, app_ctx.feedback_path)
            _update_win_stats(winner_selection)
            st.session_state["ranking_saved"] = True
            label = label_map.get(winner_selection, winner_selection)
            st.session_state["ranking_message"] = f"Winner saved: {label}"
            st.session_state["saved_winner_token"] = token
            app_ctx.sidebar = st.sidebar.empty()
            _render_sidebar(app_ctx, selection, label_map)
        except Exception as exc:  # pragma: no cover - interactive guard
            st.error(f"Unable to persist winner: {exc}")
    if st.session_state.get("ranking_saved"):
        st.success(st.session_state.get("ranking_message", "Winner saved."))


def main() -> None:
    st.set_page_config(page_title="SmartMatch Retrieval Voting", layout="wide")
    st.title("SmartMatch Retrieval Voting")
    st.caption(
        "Select any three experiments, run retrievals side-by-side, and record a single "
        "winner per query."
    )

    try:
        app_ctx = _build_app_context(ARGS.config)
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}")
        return

    page_choice = st.sidebar.radio(
        "Page",
        options=["Retrieval", "Seeding", "Feedback charts"],
        index=0,
        key="page_choice",
    )

    if page_choice == "Seeding":
        urls = _collect_weaviate_urls(app_ctx.experiments, app_ctx.experiments.keys())
        ready, reason = _ensure_weaviate_ready(urls)
        if not ready:
            guidance = (
                reason
                or "Refer to https://docs.weaviate.io/weaviate/quickstart/local for setup guidance."
            )
            st.error(f"Weaviate is not available.\n{guidance}")
            return
        _render_seeding_panel(app_ctx, ARGS.config, app_ctx.default_selection)
        return

    selection = _sync_selection(app_ctx)
    if not selection:
        st.warning("No experiments available in the selected config.")
        return

    label_map = {name: app_ctx.experiments[name].name for name in selection}
    app_ctx.sidebar = st.sidebar.empty()
    _render_sidebar(app_ctx, selection, label_map)

    if page_choice == "Feedback charts":
        _render_feedback_page(app_ctx, selection, label_map)
        return
    _render_retrieval_page(app_ctx, selection, label_map)


if __name__ == "__main__":
    main()
