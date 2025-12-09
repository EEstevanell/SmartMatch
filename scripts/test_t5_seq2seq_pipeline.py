#!/usr/bin/env python3
"""Smoke test runner for configs/t5_seq2seq.yaml (T5 encoder embeddings)."""

from __future__ import annotations

from run_experiment_utils import run_experiment_cli


def main() -> None:
    run_experiment_cli("configs/t5_seq2seq.yaml", description=__doc__)


if __name__ == "__main__":
    main()
