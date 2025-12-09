#!/usr/bin/env python3
"""Smoke test runner for configs/levenshtein.yaml (Levenshtein retrieval)."""

from __future__ import annotations

from run_experiment_utils import run_experiment_cli


def main() -> None:
    run_experiment_cli("configs/levenshtein.yaml", description=__doc__)


if __name__ == "__main__":
    main()
