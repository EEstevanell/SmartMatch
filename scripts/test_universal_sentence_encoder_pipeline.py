#!/usr/bin/env python3
"""Smoke test runner for configs/universal_sentence_encoder.yaml (USE embeddings)."""

from __future__ import annotations

from run_experiment_utils import run_experiment_cli


def main() -> None:
    run_experiment_cli("configs/universal_sentence_encoder.yaml", description=__doc__)


if __name__ == "__main__":
    main()
