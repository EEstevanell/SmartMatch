"""Experiment orchestration with deterministic seeding and logging."""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import torch
import weaviate
from transformers import set_seed as hf_set_seed

from tm_retrieval.config import ConfigError
from tm_retrieval.dataset import TranslationUnit, load_tmx_units
from tm_retrieval.utils.telemetry import build_monitor
from tm_retrieval.utils.weaviate_service import ensure_weaviate_service

from .config import (
    ExperimentRun,
    ExperimentSuite,
    MatchingMode,
    ModelType,
    RetrievalConfig,
    TelemetryRuntimeOptions,
)
from .core import CollectionStatus, ExperimentRunResult, RunContext, RunOutputs, StrategyRegistry
from .strategies import register_default_strategies
from .toolkit import StrategyToolkit


class _ColorFormatter(logging.Formatter):
    """ANSI color log formatter for console output."""

    _RESET = "\033[0m"
    _COLOR_MAP = {
        logging.DEBUG: "\033[36m",  # Cyan
        logging.INFO: "\033[32m",  # Green
        logging.WARNING: "\033[33m",  # Yellow
        logging.ERROR: "\033[31m",  # Red
        logging.CRITICAL: "\033[35m",  # Magenta
    }

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        color = self._COLOR_MAP.get(record.levelno)
        if not color:
            return message
        return f"{color}{message}{self._RESET}"


class ExperimentRunner:
    """Coordinates experiment execution end-to-end."""

    def __init__(self, logs_dir: Path | str = "logs") -> None:
        self._logs_dir = Path(logs_dir)
        self._toolkit = StrategyToolkit()
        self._registry = StrategyRegistry()
        register_default_strategies(self._registry, self._toolkit)

    def run_suite(
        self,
        suite: ExperimentSuite,
        *,
        overwrite: bool = True,
        telemetry_options: TelemetryRuntimeOptions | None = None,
    ) -> List[ExperimentRunResult]:
        results: List[ExperimentRunResult] = []
        for run in suite.expand_runs():
            logger = self._logger_for(run.experiment.name)
            self._apply_seed(run.seed, logger)
            predictions_path = self._predictions_path(run)
            if predictions_path.exists():
                logger.info("Existing predictions found at %s; overwriting.", predictions_path)
                try:
                    predictions_path.unlink()
                except OSError as exc:
                    raise ConfigError(
                        f"Unable to remove existing predictions at {predictions_path}: {exc}"
                    ) from exc
            elif predictions_path.parent and not predictions_path.parent.exists():
                predictions_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info("Starting run seed=%s", run.seed if run.seed is not None else "none")
            telemetry_cfg = run.telemetry.apply_overrides(telemetry_options)
            monitor = build_monitor(telemetry_cfg, logger=logger)
            monitor.start()
            try:
                require_translation_units = (
                    run.experiment.model.type is ModelType.FUZZY and run.experiment.pensieve is None
                )
                translation_units, test_units, collection_status = self._load_units(
                    run,
                    logger,
                    require_translation_units=require_translation_units,
                    telemetry_monitor=monitor,
                )
                outputs = self._dispatch(
                    run,
                    translation_units,
                    test_units,
                    collection_status,
                    logger,
                    run.retrieval,
                    telemetry_monitor=monitor,
                )
            finally:
                monitor.stop()

            total_queries = int(outputs.metrics.get("total_queries", 0))
            total_predictions = int(outputs.metrics.get("total_predictions_recorded", 0))
            outputs.metrics["telemetry"] = monitor.build_report(
                total_queries=total_queries,
                total_predictions=total_predictions,
            )
            self._write_predictions(predictions_path, outputs.rows, logger)
            metadata_path = self._write_run_metadata(predictions_path, outputs.metrics, logger)
            results.append(
                ExperimentRunResult(run=run, predictions_path=predictions_path, metadata_path=metadata_path)
            )
            logger.info("Completed run seed=%s", run.seed if run.seed is not None else "none")
        return results

    # -- internal helpers ---------------------------------------------------------------------

    def _logger_for(self, experiment_name: str) -> logging.Logger:
        logger = logging.getLogger(f"tm_retrieval.experiment.{experiment_name}")
        if logger.handlers:
            return logger

        self._logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._logs_dir / f"{experiment_name}.log"
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream = sys.stdout
        if getattr(stream, "isatty", lambda: False)():
            console_handler = logging.StreamHandler(stream)
            console_formatter = _ColorFormatter("%(asctime)s [%(levelname)s] %(message)s")
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)

        logger.setLevel(logging.INFO)
        logger.propagate = False
        return logger

    @staticmethod
    def _predictions_path(run: ExperimentRun) -> Path:
        output_dir = run.experiment.data.output_path
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = run.experiment.name
        if run.seed is not None:
            filename += f"_seed{run.seed}"
        return output_dir / f"{filename}.csv"

    @staticmethod
    def _apply_seed(seed: int | None, logger: logging.Logger) -> None:
        if seed is None:
            logger.info("No seed provided; proceeding with default randomness.")
            return

        os.environ["PYTHONHASHSEED"] = str(seed)
        random.seed(seed)
        np.random.seed(seed)

        if torch is not None:
            try:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
                        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
                        logger.debug("Set CUBLAS_WORKSPACE_CONFIG=:16:8 for deterministic CuBLAS ops.")
                if hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
                    torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
                torch.use_deterministic_algorithms(True)
            except (AttributeError, RuntimeError):
                logger.debug("Deterministic torch algorithms unavailable; skipping strict mode.")

        hf_set_seed(seed)
        logger.info("Applied deterministic seed=%s", seed)

    def _inspect_collection(self, run: ExperimentRun, logger: logging.Logger) -> CollectionStatus:
        """Return connection metadata about the target Weaviate collection."""

        vector_cfg = run.experiment.vector_store
        project_root_env = os.environ.get("TM_PROJECT_ROOT")
        project_root = Path(project_root_env) if project_root_env else Path.cwd()
        available = ensure_weaviate_service(vector_cfg.url, project_root=project_root, logger=logger)
        if not available:
            logger.debug("Weaviate at %s not confirmed available; attempting direct connection.", vector_cfg.url)
        try:
            client = weaviate.Client(url=vector_cfg.url)
        except Exception as exc:  # pragma: no cover - network guard
            logger.warning("Unable to connect to Weaviate at %s: %s", vector_cfg.url, exc)
            return CollectionStatus(client=None, exists=False, object_count=0)

        try:
            exists = client.schema.exists(run.collection_name)
        except Exception as exc:  # pragma: no cover - network guard
            logger.warning(
                "Failed to inspect schema for collection '%s': %s",
                run.collection_name,
                exc,
            )
            return CollectionStatus(client=client, exists=False, object_count=0)

        if not exists:
            return CollectionStatus(client=client, exists=False, object_count=0)

        count = 0
        try:
            aggregate = client.query.aggregate(run.collection_name).with_meta_count().do()
            count = self._extract_meta_count(aggregate, run.collection_name)
        except Exception as exc:  # pragma: no cover - network guard
            logger.debug(
                "Unable to fetch object count for collection '%s': %s",
                run.collection_name,
                exc,
            )
        return CollectionStatus(client=client, exists=True, object_count=count)

    @staticmethod
    def _extract_meta_count(payload: object, class_name: str) -> int:
        """Parse meta.count from a Weaviate aggregate response."""

        try:
            data = payload.get("data", {}) if isinstance(payload, dict) else {}
            aggregate = data.get("Aggregate", {})
            if not isinstance(aggregate, dict):
                return 0
            entries = aggregate.get(class_name, [])
            if not entries:
                return 0
            entry = entries[0]
            if not isinstance(entry, dict):
                return 0
            meta = entry.get("meta", {})
            if not isinstance(meta, dict):
                return 0
            count = meta.get("count", 0)
            return int(count)
        except Exception:
            return 0

    def _load_units(
        self,
        run: ExperimentRun,
        logger: logging.Logger,
        *,
        require_translation_units: bool = False,
        telemetry_monitor,
    ) -> Tuple[List[TranslationUnit], List[TranslationUnit], CollectionStatus]:
        if run.experiment.model.type is ModelType.FUZZY:
            status = CollectionStatus(client=None, exists=False, object_count=0)
        else:
            status = self._inspect_collection(run, logger)

        data_cfg = run.experiment.data
        with telemetry_monitor.track_phase("ingest"):
            try:
                test_units = load_tmx_units(
                    data_cfg.test_data_path,
                    source_language=data_cfg.source_language,
                    target_language=data_cfg.target_language,
                )
            except (FileNotFoundError, ValueError) as exc:
                raise ConfigError(f"Unable to load test data from {data_cfg.test_data_path}") from exc
            logger.info("Loaded %d test units.", len(test_units))

            limit = data_cfg.max_test_units
            if limit is not None and len(test_units) > limit:
                logger.info("Applying test unit limit: %d -> %d", len(test_units), limit)
                test_units = list(test_units[:limit])

            if not test_units:
                raise ConfigError("Test set is empty.")

            pensieve_only = (
                run.experiment.model.type is ModelType.FUZZY
                and run.experiment.matching_mode is MatchingMode.STANDARD
                and getattr(run.experiment, "pensieve", None) is not None
            )
            need_translation_units = (
                not pensieve_only and (require_translation_units or not status.exists or status.object_count == 0)
            )
            translation_units: List[TranslationUnit] = []
            if need_translation_units:
                try:
                    translation_units = load_tmx_units(
                        data_cfg.translation_memories_path,
                        source_language=data_cfg.source_language,
                        target_language=data_cfg.target_language,
                    )
                except (FileNotFoundError, ValueError) as exc:
                    raise ConfigError(
                        f"Unable to load translation memories from {data_cfg.translation_memories_path}"
                    ) from exc
                logger.info("Loaded %d translation units.", len(translation_units))
                if not translation_units:
                    raise ConfigError("Translation memory set is empty.")
            else:
                if pensieve_only:
                    logger.info("Pensieve strategy detected; skipping translation memory load.")
                else:
                    logger.info(
                        "Reusing existing Weaviate collection '%s' with %d objects; skipping translation memory load.",
                        run.collection_name,
                        status.object_count,
                    )

        return translation_units, test_units, status

    def _dispatch(
        self,
        run: ExperimentRun,
        translation_units: Sequence[TranslationUnit],
        test_units: Sequence[TranslationUnit],
        status: CollectionStatus,
        logger: logging.Logger,
        retrieval_cfg: RetrievalConfig,
        *,
        telemetry_monitor,
    ) -> RunOutputs:
        model_type = run.experiment.model.type
        matching_mode = run.experiment.matching_mode
        try:
            strategy = self._registry.get(model_type, matching_mode)
        except KeyError as exc:
            raise ConfigError(
                f"Unsupported experiment combination: model.type={model_type.value!r}, matching_mode={matching_mode.value!r}"
            ) from exc

        context = RunContext(
            run=run,
            translation_units=translation_units,
            test_units=test_units,
            collection_status=status,
            logger=logger,
            retrieval=retrieval_cfg,
            telemetry=telemetry_monitor,
        )
        return strategy.run(context)






    def _write_run_metadata(
        self,
        predictions_path: Path,
        metadata: Dict[str, object],
        logger: logging.Logger,
    ) -> Path:
        metadata_path = predictions_path.with_suffix(".metadata.json")
        try:
            with metadata_path.open("w", encoding="utf-8") as handle:
                json.dump(metadata, handle, indent=2, sort_keys=True)
        except Exception as exc:  # pragma: no cover - filesystem guard
            logger.warning("Unable to write metadata to %s: %s", metadata_path, exc)
        else:
            logger.info("Saved run metadata to %s", metadata_path)
        return metadata_path

    @staticmethod
    def _write_predictions(path: Path, rows: Iterable[dict[str, object]], logger: logging.Logger) -> None:
        rows_list = list(rows)
        if not rows_list:
            logger.warning("No prediction rows provided; skipping write to %s", path)
            return

        base_fieldnames = ["seed", "input_source", "reference_target", "matched_source", "matched_target", "score"]
        all_keys: Set[str] = set()
        for row in rows_list:
            all_keys.update(row.keys())
        ordered_base = [name for name in base_fieldnames if name in all_keys]
        extra_fields = sorted(all_keys - set(ordered_base))
        fieldnames = ordered_base + extra_fields

        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")  # ignore unexpected keys
            writer.writeheader()
            for row in rows_list:
                for key in fieldnames:
                    row.setdefault(key, "")
                writer.writerow(row)
        unique_queries = {
            (row.get("seed"), row.get("input_source"))
            for row in rows_list
        }
        logger.info(
            "Saved %d prediction rows across %d queries to %s",
            len(rows_list),
            len(unique_queries) or len(rows_list),
            path,
        )

    @staticmethod
    def _masked_mean(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        if attention_mask is None:
            return hidden_states.mean(dim=1)
        mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    @staticmethod
    def _normalize_numpy(matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms
