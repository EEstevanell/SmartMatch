#!/usr/bin/env python3
"""Report COMET, BERTScore, chrF, and METEOR metrics for TM predictions."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import typer

from tm_retrieval.metrics.data import load_top_matches
from tm_retrieval.metrics.devices import resolve_device
from tm_retrieval.metrics.scoring import score_bertscore, score_chrf, score_comet, score_meteor

app = typer.Typer(add_completion=False, help=__doc__)
logger = logging.getLogger(__name__)

PREDICTIONS_OPTION = typer.Option(
    ...,
    "--predictions",
    "-p",
    exists=True,
    file_okay=True,
    dir_okay=True,
    readable=True,
    help=(
        "CSV prediction files or directories of predictions produced by"
        " tm_retrieval/experiments/runner.py"
    ),
)
NAMES_OPTION = typer.Option(
    None,
    "--name",
    "-n",
    help="Optional run name(s); defaults to the CSV stem. Provide once or per prediction.",
)
DEVICE_OPTION = typer.Option(
    None,
    "--device",
    "-d",
    case_sensitive=False,
    help="Device for COMET/BERTScore (cpu, cuda, mps, or auto; auto prefers CUDA then Metal).",
)
BATCH_SIZE_OPTION = typer.Option(
    16,
    "--batch-size",
    "-b",
    min=1,
    help="Batch size for COMET (also used by chrF/METEOR).",
)
BERTSCORE_BATCH_OPTION = typer.Option(
    32,
    "--bertscore-batch-size",
    min=1,
    help="Batch size for BERTScore (default: 32).",
)


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def _collect_prediction_files(resources: Sequence[Path]) -> List[Path]:
    files: List[Path] = []
    for resource in resources:
        if resource.is_file():
            files.append(resource)
            continue
        if resource.is_dir():
            csv_files = sorted(resource.rglob("*.csv"))
            if not csv_files:
                logger.warning("No CSV files found under %s", resource)
                continue
            files.extend(csv_files)
            continue
        raise typer.BadParameter(f"{resource} is neither a file nor a directory.")

    if not files:
        raise typer.BadParameter("No CSV files discovered under the provided --predictions paths.")

    return files


def _resolve_names(prediction_paths: Sequence[Path], overrides: Optional[List[str]]) -> List[str]:
    if not overrides:
        return [path.stem for path in prediction_paths]

    if len(overrides) == 1 and len(prediction_paths) > 1:
        return [overrides[0]] * len(prediction_paths)

    if len(overrides) != len(prediction_paths):
        raise typer.BadParameter(
            "--name must be provided once or match the number of --predictions entries."
        )

    return list(overrides)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug or "run"


def _print_table(
    model_name: str,
    sample_count: int,
    metrics: Sequence[Tuple[str, Tuple[List[float], float]]],
) -> None:
    typer.echo(f"\n{model_name} — {sample_count} samples")
    header = f"{'Metric':<12} {'Average':>10}"
    typer.echo(header)
    typer.echo("-" * len(header))
    for metric_name, (_, average) in metrics:
        typer.echo(f"{metric_name:<12} {average:>10.4f}")


def _write_summary(
    model_name: str,
    sample_count: int,
    metrics: Sequence[Tuple[str, Tuple[List[float], float]]],
) -> Path:
    timestamp = datetime.now(timezone.utc)
    iso_timestamp = timestamp.isoformat().replace("+00:00", "Z")
    filename_stamp = timestamp.strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "name": model_name,
        "created_at": iso_timestamp,
        "num_samples": sample_count,
        "metrics": {
            metric_name: {
                "average": round(float(average), 6),
                "scores": [float(score) for score in scores],
            }
            for metric_name, (scores, average) in metrics
        },
    }

    output_dir = Path("outputs") / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{_slugify(model_name)}_{filename_stamp}.json"
    file_path.write_text(json.dumps(payload, indent=2))
    return file_path


def _normalize_device_option(device: Optional[str]) -> str:
    try:
        normalized, auto_selected = resolve_device(device)
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if auto_selected:
        logger.info("Auto-detected %s device for metrics", normalized.upper())

    return normalized


@app.command()
def main(
    predictions: List[Path] = PREDICTIONS_OPTION,
    names: Optional[List[str]] = NAMES_OPTION,
    device: Optional[str] = DEVICE_OPTION,
    batch_size: int = BATCH_SIZE_OPTION,
    bertscore_batch_size: int = BERTSCORE_BATCH_OPTION,
) -> None:
    """Evaluate one or more translation memory prediction files."""
    _configure_logging()

    prediction_files = _collect_prediction_files(predictions)
    resolved_names = _resolve_names(prediction_files, names)
    normalized_device = _normalize_device_option(device)

    for path, model_name in zip(prediction_files, resolved_names, strict=True):
        typer.echo(f"\nEvaluating {model_name} ({path})")
        samples = load_top_matches(path)
        if not samples:
            typer.echo(f"No valid rows found in {path}, skipping.", err=True)
            continue

        metric_results: List[Tuple[str, Tuple[List[float], float]]] = [
            (
                "COMET",
                score_comet(samples, device=normalized_device, batch_size=batch_size),
            ),
            (
                "BERTScore",
                score_bertscore(
                    samples, device=normalized_device, batch_size=bertscore_batch_size
                ),
            ),
            ("chrF", score_chrf(samples)),
            ("METEOR", score_meteor(samples)),
        ]

        _print_table(model_name, len(samples), metric_results)
        summary_path = _write_summary(model_name, len(samples), metric_results)
        typer.echo(f"Metrics summary saved to {summary_path}")


if __name__ == "__main__":
    app()
