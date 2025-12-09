#!/usr/bin/env python3
"""Shared helpers for experiment smoke-test scripts."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tm_retrieval.config import ConfigError
from tm_retrieval.experiments import ExperimentRunResult, ExperimentRunner, load_experiment_suite
from tm_retrieval.utils.weaviate_service import ensure_weaviate_service

LOGGER = logging.getLogger("tm_retrieval.scripts.weaviate")


def _ensure_config_path(config_relative_path: str) -> Path:
    config_path = ROOT / config_relative_path
    if config_path.exists():
        return config_path
    raise SystemExit(f"[ERROR] Config not found: {config_path}")


def run_experiment(config_relative_path: str, *, overwrite: bool = False) -> List[ExperimentRunResult]:
    """Load the given experiment suite and execute it via ExperimentRunner."""
    config_path = _ensure_config_path(config_relative_path)
    try:
        suite = load_experiment_suite(config_path)
    except ConfigError as exc:
        raise SystemExit(f"[ERROR] Unable to load '{config_relative_path}': {exc}") from exc

    _ensure_weaviate_availability(suite.experiments)
    runner = ExperimentRunner()
    try:
        results = runner.run_suite(suite, overwrite=overwrite)
    except ConfigError as exc:
        raise SystemExit(f"[ERROR] Experiment run failed for '{config_relative_path}': {exc}") from exc
    return results


def _format_results(results: Iterable[ExperimentRunResult]) -> str:
    lines = ["Experiment completed:"]
    for result in results:
        seed = "none" if result.run.seed is None else str(result.run.seed)
        lines.append(f"- {result.run.experiment.name} (seed={seed}) -> {result.predictions_path}")
    return "\n".join(lines)


def run_experiment_cli(config_relative_path: str, *, description: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=description or f"Smoke test for {config_relative_path}")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing prediction CSVs if they exist.",
    )
    args = parser.parse_args()

    results = run_experiment(config_relative_path, overwrite=args.overwrite)
    print(_format_results(results))


def _ensure_weaviate_availability(experiments: Sequence) -> None:
    urls = {
        experiment.vector_store.url
        for experiment in experiments
        if getattr(experiment, "vector_store", None) is not None
    }
    for url in urls:
        if ensure_weaviate_service(url, project_root=ROOT, logger=LOGGER):
            continue
        raise SystemExit(
            f"[ERROR] Weaviate endpoint {url} is unreachable. "
            "Start the service manually or ensure docker compose is available."
        )
