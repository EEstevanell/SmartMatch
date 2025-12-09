#!/usr/bin/env python3
"""Smoke test runner for configs/e5_multilingual.yaml (E5 embeddings)."""

from __future__ import annotations

from run_experiment_utils import run_experiment_cli


def main() -> None:
    run_experiment_cli("configs/e5_multilingual.yaml", description=__doc__)


if __name__ == "__main__":
    main()
