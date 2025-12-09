#!/usr/bin/env python3
"""Utility to execute all experiment YAMLs sequentially.

Designed for batch execution (e.g., `sbatch -c all ...`) so that every retrieval
configuration is exercised with consistent orchestration.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable, Sequence

from tm_retrieval.config import ConfigError
from tm_retrieval.experiments import ExperimentRunner, load_experiment_suite


DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
DEFAULT_EXCLUDES = {"sample_experiment.yaml"}
LOGGER = logging.getLogger("tm_retrieval.run_all_experiments")


def _configure_logging() -> None:
    """Ensure the script emits timestamped info/error messages to the console."""

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        root.addHandler(handler)


def discover_configs(config_dir: Path, *, exclude: Iterable[str]) -> list[Path]:
    patterns = {name.lower() for name in exclude}
    return sorted(
        path for path in config_dir.glob("*.yaml") if path.name.lower() not in patterns
    )


def run_configs(paths: Sequence[Path], *, overwrite: bool) -> int:
    runner = ExperimentRunner()
    exit_code = 0
    LOGGER.info("Preparing to run %d experiment configuration(s).", len(paths))

    for path in paths:
        print(f"\n=== Running experiments defined in {path} ===", flush=True)
        LOGGER.info("Loading experiment suite from %s", path)
        try:
            suite = load_experiment_suite(path)
        except ConfigError as exc:
            LOGGER.error("Unable to load %s: %s", path, exc)
            print(f"[FAIL] Unable to load {path}: {exc}", file=sys.stderr)
            exit_code = 1
            continue

        try:
            results = runner.run_suite(suite, overwrite=overwrite)
        except ConfigError as exc:
            LOGGER.error("Experiment execution failed for %s: %s", path, exc)
            print(f"[FAIL] Experiment execution failed for {path}: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        except Exception as exc:  # pragma: no cover - guard for unexpected errors
            LOGGER.exception("Unexpected failure while executing experiments defined in %s", path)
            print(f"[FAIL] Unexpected error for {path}: {exc}", file=sys.stderr)
            exit_code = 1
            continue

        if not results:
            LOGGER.warning("No runs executed for %s", path)
            print(f"[WARN] No runs executed for {path}", file=sys.stderr)
            exit_code = 1
            continue

        LOGGER.info("Successfully completed %d run(s) defined in %s", len(results), path)
        for result in results:
            seed_repr = result.run.seed if result.run.seed is not None else "none"
            print(
                f"[OK] {result.run.experiment.name} (seed={seed_repr}) "
                f"-> {result.predictions_path} | metadata: {result.metadata_path}"
            )
    return exit_code


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "configs",
        nargs="*",
        help="YAML config paths to execute. Use 'all' (default) to run every config in the directory.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help=f"Directory containing experiment YAMLs (default: {DEFAULT_CONFIG_DIR})",
    )
    parser.add_argument(
        "--include-sample",
        action="store_true",
        help="Include sample experiments when running with 'all'.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Do not overwrite existing prediction outputs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    _configure_logging()

    if not args.configs or (len(args.configs) == 1 and args.configs[0].lower() == "all"):
        exclude = set()
        if not args.include_sample:
            exclude = set(DEFAULT_EXCLUDES)
        config_paths = discover_configs(args.config_dir, exclude=exclude)
    else:
        config_paths = [Path(item).resolve() for item in args.configs]

    if not config_paths:
        print("No experiment configurations were selected.", file=sys.stderr)
        return 1

    return run_configs(config_paths, overwrite=not args.no_overwrite)


if __name__ == "__main__":
    raise SystemExit(main())
