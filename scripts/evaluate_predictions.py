#!/usr/bin/env python3
"""Evaluate TM prediction CSVs with Top-k metrics and streaming detail logs."""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import typer

from tm_retrieval.metrics.data import CandidatePool, MetricSample, load_candidate_pools
from tm_retrieval.metrics.devices import resolve_device
from tm_retrieval.metrics.scoring import (
    clear_model_cache,
    score_bertscore,
    score_chrf,
    score_comet,
    score_meteor,
)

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
    32,
    "--batch-size",
    "-b",
    min=1,
    help="Batch size for COMET (also used by other metrics except BERTScore).",
)
BERTSCORE_BATCH_OPTION = typer.Option(
    16,
    "--bertscore-batch-size",
    min=1,
    help="Batch size for BERTScore (default: 32).",
)
QUERY_BATCH_OPTION = typer.Option(
    20,
    "--query-batch-size",
    min=1,
    help=(
        "Number of queries to score per metric batch. "
        "Smaller values cap the per-metric workload (default: 20)."
    ),
)
METRICS_OPTION = typer.Option(
    None,
    "--metrics",
    help=(
        "Comma-separated subset of metrics to run "
        "(choices: comet, bertscore, chrf, meteor). Defaults to all."
    ),
)
CANDIDATE_LIMIT_OPTION = typer.Option(
    None,
    "--max-candidates",
    min=1,
    help="Maximum number of retrievals to evaluate per query (caps candidate depth to speed up).",
)
DETAILS_DIR_OPTION = typer.Option(
    None,
    "--details-dir",
    file_okay=False,
    dir_okay=True,
    help="Optional directory to write per-metric detailed CSVs (default: outputs/evaluations/details).",
)


MetricRunner = Callable[[Sequence[MetricSample]], Tuple[List[float], float]]

EVAL_RANKS = [1, 5, 10]
MAX_CANDIDATE_DEPTH = max(EVAL_RANKS)
DETAILS_ROOT = Path("outputs") / "evaluations" / "details"
SUMMARY_ROOT = Path("outputs") / "evaluations"
DETAIL_HEADER = [
    "query_id",
    "source_text",
    "reference_target",
    "tm_source",
    "tm_target",
    "rank",
    "score",
    "latency_ms",
]
CHECKPOINT_QUERIES = 1000


@dataclass(slots=True, frozen=True)
class MetricSpec:
    key: str
    label: str
    builder: Callable[[str, int], MetricRunner]


@dataclass(slots=True)
class MetricBreakdown:
    scores: List[float]
    average: float


@dataclass(slots=True)
class MetricResult:
    breakdowns: Dict[int, MetricBreakdown]
    computed_at: datetime


@dataclass(slots=True)
class EvaluationSummary:
    name: str
    path: Path
    sample_size: int
    metrics: Dict[str, MetricResult]
    oracle_ks: List[int]
    metric_keys: List[str]
    metric_labels: Dict[str, str]
    report_path: Path | None = None


AVAILABLE_METRICS: List[MetricSpec] = [
    MetricSpec(
        key="comet",
        label="COMET",
        builder=lambda device, batch_size: partial(
            score_comet, device=device, batch_size=batch_size, progress_bar=False
        ),
    ),
    MetricSpec(
        key="bertscore",
        label="BERTScore",
        builder=lambda device, batch_size: partial(score_bertscore, device=device, batch_size=batch_size),
    ),
    MetricSpec(
        key="chrf",
        label="chrF",
        builder=lambda _device, _batch_size: score_chrf,
    ),
    MetricSpec(
        key="meteor",
        label="METEOR",
        builder=lambda _device, _batch_size: score_meteor,
    ),
]
METRIC_REGISTRY: Dict[str, MetricSpec] = {spec.key: spec for spec in AVAILABLE_METRICS}
DEFAULT_METRIC_KEYS: List[str] = [spec.key for spec in AVAILABLE_METRICS]


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy_logger in (
        "pytorch_lightning",
        "pytorch_lightning.accelerators.cuda",
        "pytorch_lightning.utilities.rank_zero",
        "lightning_fabric",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def _details_directory(details_dir: Optional[Path]) -> Path:
    root = Path(details_dir) if details_dir is not None else DETAILS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    return root


def _summary_directory() -> Path:
    SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)
    return SUMMARY_ROOT


def _detail_file_path(run_name: str, metric_key: str, details_dir: Optional[Path]) -> Path:
    root = _details_directory(details_dir)
    return root / f"{_slugify(run_name)}_{metric_key}.csv"


def _summary_file_path(run_name: str) -> Path:
    return _summary_directory() / f"{_slugify(run_name)}_summary.json"


def _format_timespan(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "?"
    rounded = int(seconds + 0.5)
    minutes, remainder = divmod(rounded, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {remainder:02d}s"


def _rewrite_detail_file(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_HEADER)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in DETAIL_HEADER})


def _restore_metric_progress(
    detail_path: Path,
    samples: Sequence[MetricSample],
    spans: Sequence[Tuple[int, int]],
    ranks: Sequence[int],
) -> Tuple[MetricResult | None, int]:
    if not detail_path.exists():
        return None, 0
    try:
        handle = detail_path.open("r", encoding="utf-8", newline="")
    except OSError:
        logger.warning("Ignoring unreadable detail file %s", detail_path)
        return None, 0

    with handle:
        reader = csv.DictReader(handle)
        header = {field for field in (reader.fieldnames or []) if field}
        if not DETAIL_HEADER or not set(DETAIL_HEADER).issubset(header):
            logger.warning("Ignoring detail file %s with unexpected schema; restarting metric.", detail_path)
            return None, 0

        rank_scores: Dict[int, List[float]] = {rank: [] for rank in ranks}
        processed_queries = 0
        kept_rows: List[Dict[str, str]] = []
        truncated = False

        row_iter = iter(reader)
        for query_index, (start, length) in enumerate(spans):
            rows: List[Dict[str, str]] = []
            for _ in range(length):
                try:
                    row = next(row_iter)
                except StopIteration:
                    truncated = True
                    break
                rows.append(row)

            if truncated or len(rows) < length:
                truncated = True
                break

            expected_seed = samples[start].seed
            expected_source = samples[start].source
            first_row = rows[0]
            row_seed = first_row.get("query_id")
            row_source = (first_row.get("source_text") or "").strip()
            if row_seed != expected_seed or row_source != expected_source:
                logger.warning(
                    "Detail CSV %s is misaligned at query %d (seed %s); restarting metric.",
                    detail_path,
                    query_index,
                    expected_seed,
                )
                truncated = True
                break

            try:
                ranked_scores = [
                    (int(row.get("rank") or 0), float(row.get("score") or 0.0)) for row in rows
                ]
            except (TypeError, ValueError):
                truncated = True
                break

            for rank in ranks:
                subset = [score for candidate_rank, score in ranked_scores if 0 < candidate_rank <= rank]
                if not subset:
                    truncated = True
                    break
                rank_scores[rank].append(max(subset))
            if truncated:
                break

            kept_rows.extend(rows)
            processed_queries += 1

        leftover_rows = list(row_iter)
        if leftover_rows:
            truncated = True

    if truncated:
        if kept_rows:
            logger.warning("Truncating detail CSV %s to %d completed queries", detail_path, processed_queries)
            _rewrite_detail_file(detail_path, kept_rows)
        else:
            detail_path.unlink(missing_ok=True)
        if processed_queries == 0:
            return None, 0

    breakdowns = {
        rank: MetricBreakdown(scores=values, average=_mean(values)) for rank, values in rank_scores.items()
    }
    computed_at = datetime.fromtimestamp(detail_path.stat().st_mtime, tz=timezone.utc)
    return MetricResult(breakdowns=breakdowns, computed_at=computed_at), processed_queries


class _DetailWriter:
    header = DETAIL_HEADER

    def __init__(self, path: Path, metric_name: str):
        self.path = path
        self.metric_name = metric_name
        self._handle = None
        self._writer = None
        self._open()

    def _open(self) -> None:
        exists = self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8", newline="")
        self._writer = csv.writer(self._handle)
        if not exists:
            self._writer.writerow(self.header)

    def close(self) -> None:
        if self._handle:
            self._handle.flush()
            self._handle.close()
        self._handle = None
        self._writer = None

    def write_chunk(
        self,
        spans: Sequence[Tuple[int, int]],
        samples: Sequence[MetricSample],
        candidate_scores: Sequence[float],
        chunk_duration: float,
    ) -> None:
        if not self._writer:
            return
        avg_query_latency_ms = (chunk_duration / max(1, len(spans))) * 1000.0
        for window_start, window_len in spans:
            for candidate_rank in range(window_len):
                offset = window_start + candidate_rank
                sample = samples[offset]
                score = candidate_scores[offset]
                self._writer.writerow(
                    [
                        sample.seed,
                        sample.source,
                        sample.reference,
                        sample.tm_source,
                        sample.translation,
                        candidate_rank + 1,
                        round(score, 6),
                        round(avg_query_latency_ms, 6),
                    ]
                )
        if self._handle:
            self._handle.flush()

class _MetricProgressLogger:
    def __init__(self, run_name: str, metric_name: str, total_queries: int, start_offset: int):
        self.run_name = run_name
        self.metric_name = metric_name
        self.total_queries = total_queries
        self._start_time = time.perf_counter()
        self._baseline = start_offset
        self._offset = start_offset
        self._processed = start_offset
        self._window: deque[Tuple[int, float]] = deque(maxlen=5)

    def set_offset(self, offset: int) -> None:
        self._offset = offset
        self._processed = max(self._processed, offset)

    def __call__(
        self,
        metric_name: str,
        batch_index: int,
        total_batches: int,
        processed_queries: int,
        _total_queries: int,
        batch_seconds: float,
        _elapsed_seconds: float,
    ) -> None:
        if metric_name != self.metric_name:
            logger.debug(
                "Received progress callback for %s but tracking %s", metric_name, self.metric_name
            )
        global_processed = self._offset + processed_queries
        batch_delta = max(0, global_processed - self._processed)
        if batch_delta and batch_seconds >= 0:
            self._window.append((batch_delta, max(batch_seconds, 1e-6)))

        self._processed = max(self._processed, global_processed)

        elapsed_total = time.perf_counter() - self._start_time
        rate = self._rate(elapsed_total)
        remaining_queries = max(0, self.total_queries - self._processed)
        eta_seconds = remaining_queries / rate if rate > 0 else float("inf")
        percent = (self._processed / self.total_queries) * 100 if self.total_queries else 0.0

        typer.echo(
            f"{self.run_name}: {self.metric_name} {percent:.1f}% "
            f"(batch {batch_index}/{total_batches}) "
            f"({self._processed}/{self.total_queries} queries) "
            f"elapsed {_format_timespan(elapsed_total)} | "
            f"rate {rate:.2f} q/s | ETA {_format_timespan(eta_seconds)}"
        )

    def _rate(self, elapsed_total: float) -> float:
        if self._window:
            total_queries = sum(count for count, _ in self._window)
            total_seconds = sum(duration for _, duration in self._window)
            if total_seconds > 0:
                return total_queries / total_seconds

        processed_now = max(0, self._processed - self._baseline)
        return processed_now / elapsed_total if elapsed_total > 0 else 0.0


def _score_metric_in_batches(
    scorer: MetricRunner,
    samples: Sequence[MetricSample],
    spans: Sequence[Tuple[int, int]],
    queries_per_batch: int,
    metric_name: str,
    progress_callback: Optional[
        Callable[[str, int, int, int, int, float, float], None]
    ] = None,
) -> List[float]:
    if not samples or not spans:
        return []
    if queries_per_batch <= 0 or queries_per_batch >= len(spans):
        candidate_scores, _ = scorer(samples)
        return candidate_scores

    candidate_scores: List[float] = []
    total_queries = len(spans)
    cursor = 0
    total_batches = math.ceil(total_queries / queries_per_batch)
    processed_queries = 0
    total_start = time.perf_counter()
    for batch_index in range(total_batches):
        start_query = cursor
        end_query = min(total_queries, start_query + queries_per_batch)
        batch_spans = spans[start_query:end_query]
        if not batch_spans:
            break
        start = batch_spans[0][0]
        last_offset, last_len = batch_spans[-1]
        end = last_offset + last_len
        segment = samples[start:end]
        batch_start = time.perf_counter()
        batch_scores, _ = scorer(segment)
        batch_duration = time.perf_counter() - batch_start
        candidate_scores.extend(batch_scores)
        processed_queries += len(batch_spans)
        cursor += len(batch_spans)
        if progress_callback:
            elapsed = time.perf_counter() - total_start
            progress_callback(
                metric_name,
                batch_index + 1,
                total_batches,
                processed_queries,
                total_queries,
                batch_duration,
                elapsed,
            )
    if len(candidate_scores) != len(samples):
        raise RuntimeError(
            f"Metric scorer returned {len(candidate_scores)} scores but {len(samples)} samples were provided."
        )
    return candidate_scores


def _log_metric_progress(
    tracker: _MetricProgressLogger,
    metric_name: str,
    batch_index: int,
    total_batches: int,
    processed_queries: int,
    total_queries: int,
    batch_seconds: float,
    elapsed_seconds: float,
) -> None:
    tracker(
        metric_name,
        batch_index,
        total_batches,
        processed_queries,
        total_queries,
        batch_seconds,
        elapsed_seconds,
    )


def _score_metric_streaming(
    run_name: str,
    metric_key: str,
    metric_label: str,
    scorer: MetricRunner,
    samples: Sequence[MetricSample],
    spans: Sequence[Tuple[int, int]],
    oracle_ranks: Sequence[int],
    query_batch_size: int,
    existing: MetricResult | None,
    detail_writer: _DetailWriter,
    checkpoint_size: int = CHECKPOINT_QUERIES,
) -> MetricResult:
    total_queries = len(spans)
    processed_queries = _metric_progress_count(existing, total_queries)
    tracker = _MetricProgressLogger(run_name, metric_label, total_queries, processed_queries)
    progress_logger = partial(_log_metric_progress, tracker)
    metric_result = existing

    while processed_queries < total_queries:
        window = max(1, min(checkpoint_size, total_queries - processed_queries))
        chunk_spans = spans[processed_queries : processed_queries + window]
        if not chunk_spans:
            break

        start_offset = chunk_spans[0][0]
        last_offset, last_len = chunk_spans[-1]
        end_offset = last_offset + last_len
        chunk_samples = samples[start_offset:end_offset]
        relative_spans = [(start - start_offset, length) for start, length in chunk_spans]

        chunk_start = time.perf_counter()
        tracker.set_offset(processed_queries)
        candidate_scores = _score_metric_in_batches(
            scorer,
            chunk_samples,
            relative_spans,
            queries_per_batch=query_batch_size,
            metric_name=metric_label,
            progress_callback=progress_logger,
        )
        chunk_duration = time.perf_counter() - chunk_start
        chunk_breakdowns = _aggregate_metric_scores(
            metric_label,
            candidate_scores,
            relative_spans,
            oracle_ranks,
        )
        detail_writer.write_chunk(
            relative_spans,
            chunk_samples,
            candidate_scores,
            chunk_duration,
        )
        metric_result = _merge_metric_breakdowns(metric_result, chunk_breakdowns, total_queries)
        processed_queries = _metric_progress_count(metric_result, total_queries)

    if metric_result is None:
        raise RuntimeError(f"Failed to compute {metric_key} metrics for {run_name}")

    return metric_result


def _collect_prediction_files(resources: Sequence[Path]) -> List[Path]:
    files: List[Path] = []
    detail_root = _details_directory(None).resolve()
    for resource in resources:
        if resource.is_file():
            resolved = resource.resolve()
            if detail_root in resolved.parents:
                logger.info("Ignoring detail CSV under %s", resolved.parent)
                continue
            files.append(resolved)
            continue
        if resource.is_dir():
            csv_files = sorted(resource.rglob("*.csv"))
            if not csv_files:
                logger.warning("No CSV files found under %s", resource)
                continue
            for csv_file in csv_files:
                resolved = csv_file.resolve()
                if detail_root in resolved.parents:
                    logger.info("Ignoring detail CSV under %s", resolved.parent)
                    continue
                files.append(resolved)
            continue
        raise typer.BadParameter(f"{resource} is neither a file nor a directory.")

    if not files:
        raise typer.BadParameter("No CSV files discovered under the provided --predictions paths.")

    return files


def _resolve_names(prediction_paths: Sequence[Path], overrides: List[str] | None) -> List[str]:
    if not overrides:
        return [path.stem for path in prediction_paths]

    if len(overrides) == 1 and len(prediction_paths) > 1:
        return [overrides[0]] * len(prediction_paths)

    if len(overrides) != len(prediction_paths):
        raise typer.BadParameter("--name must be provided once or match the number of --predictions entries.")

    return list(overrides)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug or "run"


def _parse_metric_keys(option_value: Optional[str]) -> List[str]:
    if option_value is None:
        return list(DEFAULT_METRIC_KEYS)

    tokens = re.split(r"[ ,]+", option_value.strip())
    keys: List[str] = []
    for token in tokens:
        normalized = token.strip().lower()
        if not normalized:
            continue
        if normalized not in METRIC_REGISTRY:
            valid = ", ".join(DEFAULT_METRIC_KEYS)
            raise typer.BadParameter(f"Unknown metric '{token}'. Supported metrics: {valid}.")
        if normalized not in keys:
            keys.append(normalized)

    if not keys:
        raise typer.BadParameter("--metrics cannot be empty.")

    return keys


def _build_candidate_matrix(
    pools: Sequence[CandidatePool],
    limit: int,
) -> Tuple[List[MetricSample], List[Tuple[int, int]]]:
    samples: List[MetricSample] = []
    spans: List[Tuple[int, int]] = []
    skipped = 0
    for pool in pools:
        top_candidates = pool.top_candidates(limit)
        if not top_candidates:
            skipped += 1
            continue
        spans.append((len(samples), len(top_candidates)))
        samples.extend(top_candidates)
    if skipped:
        logger.warning("Dropped %d queries with no valid candidates after filtering", skipped)
    return samples, spans


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _aggregate_metric_scores(
    metric_name: str,
    candidate_scores: Sequence[float],
    spans: Sequence[Tuple[int, int]],
    ranks: Sequence[int],
) -> Dict[int, MetricBreakdown]:
    aggregates: Dict[int, MetricBreakdown] = {}
    for rank in ranks:
        per_query: List[float] = []
        for start, length in spans:
            if length <= 0:
                continue
            upto = min(length, rank)
            if upto <= 0:
                continue
            segment = candidate_scores[start : start + upto]
            if not segment:
                continue
            per_query.append(float(max(segment)))
        if len(per_query) != len(spans):
            logger.warning(
                "%s: computed %d/%d queries for rank %d",
                metric_name,
                len(per_query),
                len(spans),
                rank,
            )
        aggregates[rank] = MetricBreakdown(scores=per_query, average=_mean(per_query))
    return aggregates


def _metric_progress_count(result: MetricResult | None, sample_size: int | None = None) -> int:
    if result is None or not result.breakdowns:
        return 0
    count = min(len(breakdown.scores) for breakdown in result.breakdowns.values())
    if sample_size is not None:
        return min(count, sample_size)
    return count


def _merge_metric_breakdowns(
    existing: MetricResult | None,
    new_breakdowns: Dict[int, MetricBreakdown],
    sample_size: int,
) -> MetricResult:
    merged: Dict[int, MetricBreakdown] = {}
    if existing is not None:
        for rank, breakdown in existing.breakdowns.items():
            merged[rank] = MetricBreakdown(scores=list(breakdown.scores), average=breakdown.average)

    for rank, breakdown in new_breakdowns.items():
        prior = merged.get(rank)
        combined = list(prior.scores) if prior else []
        combined.extend(breakdown.scores)
        if len(combined) > sample_size:
            combined = combined[:sample_size]
        merged[rank] = MetricBreakdown(scores=combined, average=_mean(combined))

    return MetricResult(breakdowns=merged, computed_at=datetime.now(timezone.utc))


def _label_for_rank(rank: int) -> str:
    return f"top_{rank}"


def _write_report(summary: EvaluationSummary) -> Path:
    payload: Dict[str, object] = {"name": summary.name, "sample_size": summary.sample_size}
    for metric_name, result in summary.metrics.items():
        metric_payload: Dict[str, float] = {}
        for rank in summary.oracle_ks:
            breakdown = result.breakdowns.get(rank)
            if breakdown is None:
                continue
            metric_payload[_label_for_rank(rank)] = round(breakdown.average, 6)
        payload[metric_name] = metric_payload

    file_path = _summary_file_path(summary.name)
    file_path.write_text(json.dumps(payload, indent=2))
    summary.report_path = file_path
    return file_path


def _column_label(metric_name: str, rank: int) -> str:
    return f"Top-{rank} {metric_name}"


def _print_results_table(rows: Sequence[EvaluationSummary]) -> None:
    if not rows:
        typer.echo("No evaluations were completed.")
        return

    metric_keys = rows[0].metric_keys
    metric_labels = rows[0].metric_labels
    oracle_ranks = rows[0].oracle_ks
    header = ["Experiment", "Sample Size"]
    for metric in metric_keys:
        for rank in oracle_ranks:
            header.append(_column_label(metric_labels.get(metric, metric), rank))
    typer.echo("\nEvaluation Summary")
    typer.echo("| " + " | ".join(header) + " |")
    typer.echo("| " + " | ".join([":---" for _ in header]) + " |")
    for row in rows:
        cells = [row.name, str(row.sample_size)]
        for metric in metric_keys:
            for rank in oracle_ranks:
                metric_result = row.metrics.get(metric)
                breakdown = metric_result.breakdowns.get(rank) if metric_result else None
                cells.append(f"{breakdown.average:.4f}" if breakdown else "-")
        typer.echo("| " + " | ".join(cells) + " |")


def _build_metric_suite(
    metric_keys: Sequence[str], device: str, batch_size: int, bertscore_batch_size: int
):
    suite = []
    for key in metric_keys:
        spec = METRIC_REGISTRY.get(key)
        if spec is None:  # pragma: no cover - validated earlier
            valid = ", ".join(DEFAULT_METRIC_KEYS)
            raise typer.BadParameter(f"Unknown metric '{key}'. Supported metrics: {valid}.")
        per_metric_batch = bertscore_batch_size if spec.key == "bertscore" else batch_size
        suite.append((spec.key, spec.label, spec.builder(device, per_metric_batch)))
    return suite


def _evaluate_file(
    path: Path,
    name: str,
    metric_keys: Sequence[str],
    device: str,
    batch_size: int,
    query_batch_size: int,
    candidate_limit: Optional[int],
    details_dir: Optional[Path],
    bertscore_batch_size: int,
) -> EvaluationSummary | None:
    summary_path = _summary_file_path(name)
    if summary_path.exists():
        try:
            json.loads(summary_path.read_text())
        except json.JSONDecodeError:
            logger.warning("%s exists but is unreadable; recomputing evaluation.", summary_path)
        else:
            typer.echo(f"{name}: summary already exists at {summary_path}, skipping evaluation.")
            return None

    candidate_depth = min(MAX_CANDIDATE_DEPTH, candidate_limit or MAX_CANDIDATE_DEPTH)
    if candidate_limit and candidate_limit < MAX_CANDIDATE_DEPTH:
        typer.echo(
            f"{name}: limiting evaluation depth to top {candidate_depth} candidates; "
            "top_10 averages will reflect this cap.",
            err=True,
        )
    elif candidate_limit and candidate_limit > MAX_CANDIDATE_DEPTH:
        logger.info(
            "%s: ignoring candidates beyond rank %d to honor fixed evaluation depth",
            name,
            MAX_CANDIDATE_DEPTH,
        )

    pools = load_candidate_pools(path, max_rank=candidate_depth)
    if not pools:
        typer.echo(f"No valid candidates found in {path}, skipping.")
        return None

    samples, spans = _build_candidate_matrix(pools, candidate_depth)
    if not samples or not spans:
        typer.echo(f"No complete queries discovered in {path}, skipping.")
        return None
    typer.echo(
        f"{name}: evaluating {len(spans)} queries covering {len(samples)} candidate segments "
        f"(max candidates {candidate_depth})"
    )
    if len(spans) != len(pools):
        logger.warning(
            "%s: only %d/%d queries retained after filtering",
            name,
            len(spans),
            len(pools),
        )

    metric_suite = _build_metric_suite(metric_keys, device, batch_size, bertscore_batch_size)
    metric_key_order: List[str] = [key for key, _, _ in metric_suite]
    metric_labels: Dict[str, str] = {key: label for key, label, _ in metric_suite}

    sample_size = len(spans)
    metrics: Dict[str, MetricResult] = {}

    for metric_key, metric_label, scorer in metric_suite:
        detail_path = _detail_file_path(name, metric_key, details_dir)
        existing, processed_queries = _restore_metric_progress(detail_path, samples, spans, EVAL_RANKS)
        if processed_queries > 0 and existing:
            restored = existing.breakdowns.get(1)
            restored_average = restored.average if restored else 0.0
            typer.echo(
                f"Resuming {metric_label} from query {processed_queries}. "
                f"Restored average score: {restored_average:.4f}."
            )
        if existing and processed_queries >= sample_size:
            metrics[metric_key] = existing
            typer.echo(f"{name}: {metric_label} already complete in detail CSV.")
            clear_model_cache()
            continue

        writer = _DetailWriter(detail_path, metric_label)
        start = time.perf_counter()
        try:
            result = _score_metric_streaming(
                name,
                metric_key,
                metric_label,
                scorer,
                samples,
                spans,
                EVAL_RANKS,
                query_batch_size,
                existing,
                writer,
            )
        finally:
            writer.close()
        metrics[metric_key] = result
        duration = time.perf_counter() - start
        typer.echo(f"{name}: computed {metric_label} metrics in {duration:.1f}s")
        clear_model_cache()

    summary = EvaluationSummary(
        name=name,
        path=path,
        sample_size=sample_size,
        metrics=metrics,
        oracle_ks=list(EVAL_RANKS),
        metric_keys=metric_key_order,
        metric_labels=metric_labels,
    )
    report_path = _write_report(summary)
    typer.echo(f"Saved metrics report to {report_path}")
    return summary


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
    names: List[str] | None = NAMES_OPTION,
    device: Optional[str] = DEVICE_OPTION,
    batch_size: int = BATCH_SIZE_OPTION,
    query_batch_size: int = QUERY_BATCH_OPTION,
    metrics: Optional[str] = METRICS_OPTION,
    max_candidates: Optional[int] = CANDIDATE_LIMIT_OPTION,
    details_dir: Optional[Path] = DETAILS_DIR_OPTION,
    bertscore_batch_size: int = BERTSCORE_BATCH_OPTION,
) -> None:
    """Evaluate prediction CSVs with top_1/top_5/top_10 metrics and detail CSV logging."""

    _configure_logging()
    prediction_files = _collect_prediction_files(predictions)
    resolved_names = _resolve_names(prediction_files, names)
    metric_keys = _parse_metric_keys(metrics)

    normalized_device = _normalize_device_option(device)

    summaries: List[EvaluationSummary] = []
    for path, name in zip(prediction_files, resolved_names, strict=True):
        typer.echo(f"\nEvaluating {name} ({path})")
        summary = _evaluate_file(
            path,
            name,
            metric_keys,
            normalized_device,
            batch_size,
            query_batch_size,
            max_candidates,
            details_dir,
            bertscore_batch_size,
        )
        if summary is None:
            continue
        summaries.append(summary)

    _print_results_table(summaries)


if __name__ == "__main__":
    app()
