#!/usr/bin/env python3
"""Aggregate Okapi subset metrics and run paired statistical testing with per-query outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import median
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

PENSIEVE_RUN = "pensieve_baseline_seed11"
BM25_RUN = "bm25_retrieval_seed11"
PENSIEVE_CANONICAL_METRIC = "comet"
DETAILS_DIR = Path("outputs/evaluations/details")
OUTPUT_DIR = Path("outputs/evaluations/okapi_query_subset")
METRIC_SUFFIXES = ("comet", "bertscore", "chrf", "meteor")
RANKS = (1, 5, 10)
MAX_RANK = max(RANKS)
SAMPLE_SEED = 42
SAMPLE_PER_BUCKET = 300
BOOTSTRAP_SEED = 7
DEFAULT_ANCHOR_RUNS = (PENSIEVE_RUN, BM25_RUN)

QueryKey = str


class MissingPolicy(str, Enum):
    INTERSECTION = "intersection"
    ZERO_PENALTY = "zero_penalty"


@dataclass(slots=True)
class QueryScores:
    top_1: Optional[float]
    top_5: Optional[float]
    top_10: Optional[float]
    latency_ms: Optional[float]


@dataclass(slots=True)
class MetricAggregate:
    top_1: float
    top_5: float
    top_10: float
    matched_queries: int
    missing_queries: int
    latency_ms_avg: float
    latency_ms_p50: float
    latency_ms_p95: float
    detail_file: str


@dataclass(slots=True)
class MetricDetail:
    summary: MetricAggregate
    per_query: Dict[QueryKey, QueryScores]


@dataclass(slots=True)
class RunAggregate:
    name: str
    expected_queries: int
    metrics: Dict[str, MetricAggregate]


@dataclass(slots=True)
class RunDetail:
    name: str
    expected_queries: int
    metrics: Dict[str, MetricDetail]
    latency_ms: Dict[QueryKey, float]


@dataclass(slots=True)
class OutputPaths:
    base_dir: Path
    summary_json: Path
    sample_csv: Path
    per_query_dir: Path
    test_json: Path
    test_md: Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate Okapi subset metrics and run paired statistical testing."
    )
    parser.add_argument(
        "--query-anchor-run",
        type=str,
        default="all",
        help=(
            "Run name whose detail CSV defines the query universe (uses COMET detail). "
            "Set to 'all' to execute the full anchored suite (Pensieve and BM25)."
        ),
    )
    parser.add_argument(
        "--missing-policy",
        type=str,
        choices=[policy.value for policy in MissingPolicy],
        default=MissingPolicy.INTERSECTION.value,
        help="How to treat queries missing for any run when aligning per-query scores.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Number of bootstrap resamples for confidence intervals.",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=PENSIEVE_RUN,
        help="Model used as the reporting baseline in the Markdown summary.",
    )
    parser.add_argument(
        "--log-transform-latency",
        action="store_true",
        help="Apply log1p transform to per-query latency before computing differences.",
    )
    return parser.parse_args()


def _parse_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _parse_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _build_output_paths(anchor_run: str, multi_anchor: bool) -> OutputPaths:
    base_dir = OUTPUT_DIR / anchor_run if multi_anchor else OUTPUT_DIR
    return OutputPaths(
        base_dir=base_dir,
        summary_json=base_dir / "okapi_query_subset_summary.json",
        sample_csv=base_dir / "query_samples.csv",
        per_query_dir=base_dir / "per_query",
        test_json=base_dir / "statistical_tests.json",
        test_md=base_dir / "statistical_tests.md",
    )


def _normalize_text(value: str) -> str:
    """Normalize Unicode, quotes, and whitespace for stable string-based matching."""

    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.replace("\u00a0", " ")
    normalized = normalized.replace("\u2018", "'").replace("\u2019", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"')
    normalized = normalized.replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-")
    normalized = normalized.replace("\u2026", "...")
    normalized = normalized.replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-")
    normalized = normalized.replace("\u2026", "...")
    # Strip control chars and uncommon symbols while keeping letters/numbers/basic punctuation.
    normalized = "".join(" " if unicodedata.category(ch).startswith("C") else ch for ch in normalized)
    normalized = re.sub(r"[^\w\s.,;:'\"?!/\\()-]", " ", normalized, flags=re.UNICODE)
    normalized = " ".join(normalized.split())
    return normalized


def _normalize_source(source: str) -> QueryKey:
    return _normalize_text(source)


def _percentile(values: Sequence[float], percentile: float) -> float:
    if len(values) == 0:
        return 0.0
    if percentile <= 0:
        return float(min(values))
    if percentile >= 100:
        return float(max(values))
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (percentile / 100.0)
    lower = int(k)
    upper = min(lower + 1, len(sorted_vals) - 1)
    if lower == upper:
        return float(sorted_vals[lower])
    frac = k - lower
    return float(sorted_vals[lower] * (1 - frac) + sorted_vals[upper] * frac)


def _average(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if len(values) > 0 else 0.0


def _load_pensieve_queries(
    detail_path: Path,
) -> Tuple[Counter[QueryKey], Dict[QueryKey, Tuple[str, str]], int]:
    """Collect normalized sources and original text from the Pensieve detail CSV (non-empty queries only)."""

    if not detail_path.exists():
        raise FileNotFoundError(detail_path)

    counts: Counter[QueryKey] = Counter()
    originals: Dict[QueryKey, Tuple[str, str]] = {}
    raw_pairs = 0
    with detail_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = {field for field in (reader.fieldnames or []) if field}
        if "source_text" not in header or "reference_target" not in header:
            raise ValueError(f"{detail_path} is missing required columns (source_text, reference_target).")

        seen: set[QueryKey] = set()
        for row in reader:
            raw_source = (row.get("source_text") or "").strip()
            raw_reference = (row.get("reference_target") or "").strip()
            if not raw_source or not raw_reference:
                continue
            raw_pairs += 1
            key = _normalize_source(raw_source)
            if key in seen:
                continue
            seen.add(key)
            counts[key] += 1
            originals.setdefault(key, (raw_source, raw_reference))

    return counts, originals, raw_pairs


def _parse_run_metric(path: Path) -> Tuple[str, str] | None:
    stem = path.stem
    for metric in METRIC_SUFFIXES:
        suffix = f"_{metric}"
        if stem.endswith(suffix):
            return stem[: -len(suffix)], metric
    return None


def _discover_detail_runs(details_dir: Path) -> Dict[str, Dict[str, Path]]:
    runs: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for csv_file in sorted(details_dir.glob("*.csv")):
        parsed = _parse_run_metric(csv_file)
        if not parsed:
            continue
        run_name, metric = parsed
        runs[run_name][metric] = csv_file
    return runs


def _aggregate_detail_file(path: Path, target_counts: Counter[QueryKey]) -> MetricDetail:
    per_rank_scores: Dict[int, List[float]] = {rank: [] for rank in RANKS}
    per_query_scores: Dict[QueryKey, QueryScores] = {}
    processed_counts: Counter[QueryKey] = Counter()
    matched_queries = 0
    missing_scores: Counter[int] = Counter()
    query_latencies: List[float] = []
    expected_total = sum(target_counts.values())

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = {field for field in (reader.fieldnames or []) if field}
        if "source_text" not in header or "reference_target" not in header:
            raise ValueError(f"{path} is missing required columns (source_text, reference_target).")

        current_key: QueryKey | None = None
        current_scores: List[Tuple[int, float]] = []
        current_latency: Optional[float] = None
        should_collect = False

        def finalize_current() -> None:
            nonlocal matched_queries
            if current_key is None or not should_collect:
                return

            processed_counts[current_key] += 1
            matched_queries += 1

            if current_scores:
                current_scores.sort(key=lambda item: item[0])
            if current_key not in per_query_scores:
                per_query_scores[current_key] = QueryScores(
                    top_1=None, top_5=None, top_10=None, latency_ms=current_latency
                )
            for rank in RANKS:
                subset = [score for candidate_rank, score in current_scores if 0 < candidate_rank <= rank]
                score_value = max(subset) if subset else None
                if subset:
                    per_rank_scores[rank].append(score_value)
                else:
                    missing_scores[rank] += 1
                if rank == 1:
                    per_query_scores[current_key].top_1 = score_value
                elif rank == 5:
                    per_query_scores[current_key].top_5 = score_value
                elif rank == 10:
                    per_query_scores[current_key].top_10 = score_value
            if current_latency is not None:
                per_query_scores[current_key].latency_ms = current_latency
                query_latencies.append(current_latency)

        for row in reader:
            raw_source = (row.get("source_text") or "").strip()
            raw_reference = (row.get("reference_target") or "").strip()
            key = _normalize_source(raw_source)
            if key != current_key:
                finalize_current()
                if matched_queries >= expected_total:
                    current_key = None
                    break
                current_key = key
                should_collect = target_counts.get(key, 0) > processed_counts.get(key, 0)
                current_scores = []
                current_latency = None

            if not should_collect:
                continue

            rank_value = _parse_int(row.get("rank"))
            if rank_value <= 0 or rank_value > MAX_RANK:
                continue
            try:
                score_value = float(row.get("score") or 0.0)
            except (TypeError, ValueError):
                continue
            try:
                latency_value = float(row.get("latency_ms") or 0.0)
            except (TypeError, ValueError):
                latency_value = 0.0

            current_scores.append((rank_value, score_value))
            if current_latency is None and latency_value > 0:
                current_latency = latency_value

        finalize_current()

    missing_queries = max(0, expected_total - matched_queries)
    summary = MetricAggregate(
        top_1=_average(per_rank_scores[1]),
        top_5=_average(per_rank_scores[5]),
        top_10=_average(per_rank_scores[10]),
        matched_queries=matched_queries,
        missing_queries=missing_queries,
        latency_ms_avg=_average(query_latencies),
        latency_ms_p50=median(query_latencies) if query_latencies else 0.0,
        latency_ms_p95=_percentile(query_latencies, 95.0),
        detail_file=str(path),
    )
    return MetricDetail(summary=summary, per_query=per_query_scores)


def _load_query_keys_from_detail(path: Path) -> Dict[QueryKey, Tuple[str, str]]:
    keys: Dict[QueryKey, Tuple[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_source = (row.get("source_text") or "").strip()
            raw_reference = (row.get("reference_target") or "").strip()
            if not raw_source or not raw_reference:
                continue
            norm_key = _normalize_source(raw_source)
            keys.setdefault(norm_key, (raw_source, raw_reference))
    return keys


def _find_latency_file(run_name: str) -> Optional[Path]:
    candidates = []
    for candidate in Path("outputs").rglob(f"{run_name}.csv"):
        if "evaluations" in candidate.parts:
            continue
        candidates.append(candidate)
    if not candidates:
        return None
    return sorted(candidates)[0]


def _load_latency_file(path: Path, target_counts: Counter[QueryKey]) -> Dict[QueryKey, float]:
    latencies: Dict[QueryKey, float] = {}
    expected_total = sum(target_counts.values())
    processed_counts: Counter[QueryKey] = Counter()

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return latencies
        for row in reader:
            if len(latencies) >= expected_total:
                break

            raw_source = (
                row.get("input_source")
                or row.get("source_text")
                or row.get("source")
                or row.get("query")
                or ""
            ).strip()
            if not raw_source:
                continue
            key = _normalize_source(raw_source)
            if processed_counts[key] >= target_counts.get(key, 0):
                continue

            total_latency_seconds = _parse_float(row.get("total_latency_seconds"))
            retrieval_latency_seconds = _parse_float(row.get("retrieval_latency_seconds"))
            rerank_latency_seconds = _parse_float(row.get("rerank_latency_seconds"))
            latency_seconds = total_latency_seconds
            if latency_seconds <= 0.0:
                latency_seconds = retrieval_latency_seconds + rerank_latency_seconds
            if latency_seconds <= 0.0:
                latency_seconds = _parse_float(row.get("total_latency_ms")) / 1000.0
            if latency_seconds <= 0.0:
                continue

            latencies[key] = latency_seconds * 1000.0
            processed_counts[key] += 1

    return latencies


def _write_output(path: Path, runs: List[RunAggregate], expected_queries: int) -> None:
    payload = {
        "expected_queries": expected_queries,
        "runs": [
            {
                "name": run.name,
                "expected_queries": run.expected_queries,
                "metrics": {metric: asdict(summary) for metric, summary in run.metrics.items()},
            }
            for run in runs
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_query_samples(
    path: Path,
    answered: Sequence[Tuple[str, str]],
    unanswered: Sequence[Tuple[str, str]],
    sample_seed: int,
) -> None:
    rng = Random(sample_seed)
    answered_sample = rng.sample(answered, k=min(SAMPLE_PER_BUCKET, len(answered)))
    unanswered_sample = rng.sample(unanswered, k=min(SAMPLE_PER_BUCKET, len(unanswered)))

    rows = []
    for source, reference in answered_sample:
        rows.append({"source_text": source, "reference_target": reference, "answered_by_pensieve": 1})
    for source, reference in unanswered_sample:
        rows.append({"source_text": source, "reference_target": reference, "answered_by_pensieve": 0})

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source_text", "reference_target", "answered_by_pensieve"])
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_ci(
    values: Sequence[float],
    statistic_fn,
    rng: np.random.Generator,
    samples: int,
    alpha: float = 0.05,
) -> Tuple[float, Tuple[float, float]]:
    if len(values) == 0:
        return 0.0, (0.0, 0.0)
    arr = np.asarray(values, dtype=float)
    stat_value = float(statistic_fn(arr))
    if samples <= 0:
        return stat_value, (stat_value, stat_value)
    res = stats.bootstrap(
        (arr,),
        statistic_fn,
        confidence_level=1.0 - alpha,
        n_resamples=samples,
        method="percentile",
        random_state=rng,
        vectorized=False,
    )
    return stat_value, (float(res.confidence_interval.low), float(res.confidence_interval.high))


def _wilcoxon_signed_rank(values: Sequence[float]) -> Dict[str, float]:
    """SciPy Wilcoxon signed-rank test (paired, two-sided)."""

    if len(values) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n": 0}

    non_zero = np.asarray([val for val in values if val != 0], dtype=float)
    if non_zero.size == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n": 0}

    result = stats.wilcoxon(non_zero, alternative="two-sided", zero_method="wilcox", correction=True)
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue), "n": int(non_zero.size)}


def _extract_rank_values(detail: MetricDetail, rank: int) -> Dict[QueryKey, float]:
    values: Dict[QueryKey, float] = {}
    for key, scores in detail.per_query.items():
        if rank == 1:
            score = scores.top_1
        elif rank == 5:
            score = scores.top_5
        elif rank == 10:
            score = scores.top_10
        else:
            score = None
        if score is not None:
            values[key] = score
    return values


def _build_aligned_values(
    per_model_values: Dict[str, Dict[QueryKey, float]],
    missing_policy: MissingPolicy,
) -> Tuple[List[QueryKey], Dict[QueryKey, Dict[str, float]], Dict[str, Dict[str, int]]]:
    if not per_model_values:
        return [], {}, {}

    model_keys = {model: set(values.keys()) for model, values in per_model_values.items()}
    if missing_policy == MissingPolicy.INTERSECTION:
        selected_keys = set.intersection(*model_keys.values())
    else:
        selected_keys = set.union(*model_keys.values())

    coverage: Dict[str, Dict[str, int]] = {}
    for model, keys in model_keys.items():
        coverage[model] = {"available": len(keys), "missing": len(selected_keys - keys)}

    aligned: Dict[QueryKey, Dict[str, float]] = {}
    for key in selected_keys:
        aligned[key] = {}
        for model, values in per_model_values.items():
            aligned[key][model] = values.get(key, 0.0)

    return sorted(selected_keys), aligned, coverage


def _write_aligned_csv(
    path: Path,
    keys: Sequence[QueryKey],
    aligned: Dict[QueryKey, Dict[str, float]],
    model_names: Sequence[str],
    query_lookup: Dict[QueryKey, Tuple[str, str]],
) -> None:
    fieldnames = ["query_key", "source_text", "reference_target", *model_names]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key in keys:
            source_text, reference_target = query_lookup.get(key, ("", ""))
            row = {
                "query_key": key,
                "source_text": source_text,
                "reference_target": reference_target,
            }
            for model in model_names:
                row[model] = aligned.get(key, {}).get(model, 0.0)
            writer.writerow(row)


def _collect_detail_latencies(detail: Optional[MetricDetail]) -> Dict[QueryKey, float]:
    latencies: Dict[QueryKey, float] = {}
    if not detail:
        return latencies
    for key, scores in detail.per_query.items():
        if scores.latency_ms is not None:
            latencies[key] = scores.latency_ms
    return latencies


def _summarize_differences(
    differences: Sequence[float],
    rng: np.random.Generator,
    bootstrap_samples: int,
) -> Dict[str, object]:
    if not differences:
        zero_effect = {"estimate": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
        return {
            "count": 0,
            "mean_delta": zero_effect,
            "median_delta": zero_effect,
            "p95_delta": zero_effect,
            "wilcoxon": {"statistic": 0.0, "p_value": 1.0, "n": 0},
        }

    arr = np.asarray(differences, dtype=float)
    mean_estimate, mean_ci = _bootstrap_ci(arr, np.mean, rng, bootstrap_samples)
    median_estimate, median_ci = _bootstrap_ci(arr, np.median, rng, bootstrap_samples)
    percentile_fn = lambda data: float(np.percentile(data, 95.0))
    p95_estimate, p95_ci = _bootstrap_ci(arr, percentile_fn, rng, bootstrap_samples)
    wilcoxon = _wilcoxon_signed_rank(arr)

    def _pack(estimate: float, ci: Tuple[float, float]) -> Dict[str, float]:
        return {"estimate": float(estimate), "ci_lower": ci[0], "ci_upper": ci[1]}

    return {
        "count": len(arr),
        "mean_delta": _pack(mean_estimate, mean_ci),
        "median_delta": _pack(median_estimate, median_ci),
        "p95_delta": _pack(p95_estimate, p95_ci),
        "wilcoxon": wilcoxon,
    }


def _run_statistical_tests(
    run_details: List[RunDetail],
    query_lookup: Dict[QueryKey, Tuple[str, str]],
    missing_policy: MissingPolicy,
    bootstrap_samples: int,
    baseline: str,
    log_transform_latency: bool,
    paths: OutputPaths,
) -> None:
    test_seed = np.random.default_rng(BOOTSTRAP_SEED)
    eligible_runs = [run for run in run_details if "bm25" not in run.name.lower()]
    excluded_runs = sorted({run.name for run in run_details} - {run.name for run in eligible_runs})
    if len(eligible_runs) < 2:
        print("Not enough non-BM25 runs for statistical testing; skipping.")
        return

    quality_results: List[Dict[str, object]] = []
    latency_results: List[Dict[str, object]] = []
    coverage_summary: Dict[str, object] = {"metrics": {}, "latency": {}}
    per_query_paths: Dict[str, Dict[str, str]] = {}
    missing_latency_runs = [run.name for run in eligible_runs if not run.latency_ms]

    print(
        f"\nRunning paired tests with missing policy '{missing_policy.value}' "
        f"({len(eligible_runs)} runs; excluded {excluded_runs or 'none'})."
    )

    for metric in METRIC_SUFFIXES:
        per_query_paths[metric] = {}
        for rank in RANKS:
            per_model_values: Dict[str, Dict[QueryKey, float]] = {}
            for run in eligible_runs:
                detail = run.metrics.get(metric)
                if detail:
                    per_model_values[run.name] = _extract_rank_values(detail, rank)
            keys, aligned, coverage = _build_aligned_values(per_model_values, missing_policy)
            if not keys:
                continue

            model_columns = sorted(per_model_values.keys())
            csv_path = paths.per_query_dir / f"{metric}_top{rank}_{missing_policy.value}.csv"
            _write_aligned_csv(csv_path, keys, aligned, model_columns, query_lookup)
            per_query_paths[metric][f"top_{rank}"] = str(csv_path)
            coverage_summary["metrics"].setdefault(metric, {})[f"top_{rank}"] = coverage

            for model_a, model_b in combinations(model_columns, 2):
                differences = [aligned[key][model_a] - aligned[key][model_b] for key in keys]
                effects = _summarize_differences(differences, test_seed, bootstrap_samples)
                quality_results.append(
                    {
                        "metric": metric,
                        "rank": rank,
                        "model_a": model_a,
                        "model_b": model_b,
                        "delta_definition": "model_a - model_b",
                        "used_queries": len(keys),
                        "coverage": {
                            "model_a_missing": coverage.get(model_a, {}).get("missing", 0),
                            "model_b_missing": coverage.get(model_b, {}).get("missing", 0),
                        },
                        "effects": effects,
                        "per_query_file": str(csv_path),
                    }
                )

    latency_values = {run.name: run.latency_ms for run in eligible_runs if run.latency_ms}
    latency_keys, latency_aligned, latency_coverage = _build_aligned_values(
        latency_values, missing_policy
    )
    if latency_keys:
        latency_models = sorted(latency_values.keys())
        latency_csv = paths.per_query_dir / f"latency_ms_{missing_policy.value}.csv"
        _write_aligned_csv(latency_csv, latency_keys, latency_aligned, latency_models, query_lookup)
        coverage_summary["latency"] = latency_coverage
        per_query_paths["latency_ms"] = {"latency": str(latency_csv)}

        for model_a, model_b in combinations(latency_models, 2):
            differences: List[float] = []
            for key in latency_keys:
                value_a = latency_aligned[key][model_a]
                value_b = latency_aligned[key][model_b]
                if log_transform_latency:
                    value_a = math.log1p(value_a)
                    value_b = math.log1p(value_b)
                differences.append(value_a - value_b)
            effects = _summarize_differences(differences, test_seed, bootstrap_samples)
            latency_results.append(
                {
                    "metric": "latency_ms",
                    "rank": "",
                    "model_a": model_a,
                    "model_b": model_b,
                    "delta_definition": "model_a - model_b",
                    "used_queries": len(latency_keys),
                    "coverage": {
                        "model_a_missing": latency_coverage.get(model_a, {}).get("missing", 0),
                        "model_b_missing": latency_coverage.get(model_b, {}).get("missing", 0),
                    },
                    "effects": effects,
                    "per_query_file": str(latency_csv),
                    "log_transform": log_transform_latency,
                }
            )

    payload = {
        "missing_policy": missing_policy.value,
        "delta_definition": "model_a - model_b",
        "bootstrap_samples": bootstrap_samples,
        "log_transform_latency": log_transform_latency,
        "excluded_runs": excluded_runs,
        "coverage": coverage_summary,
        "quality": quality_results,
        "latency": latency_results,
        "latency_missing_runs": missing_latency_runs,
        "per_query_files": per_query_paths,
    }

    paths.test_json.parent.mkdir(parents=True, exist_ok=True)
    paths.test_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote statistical test report to {paths.test_json}")

    _render_markdown_report(
        paths.test_md,
        paths.per_query_dir,
        paths.test_json,
        missing_policy,
        bootstrap_samples,
        baseline,
        quality_results,
        latency_results,
        coverage_summary,
        per_query_paths,
        excluded_runs,
        missing_latency_runs,
        log_transform_latency,
    )
    print(f"Wrote Markdown report to {paths.test_md}")


def _render_markdown_report(
    path: Path,
    per_query_dir: Path,
    json_path: Path,
    missing_policy: MissingPolicy,
    bootstrap_samples: int,
    baseline: str,
    quality_results: List[Dict[str, object]],
    latency_results: List[Dict[str, object]],
    coverage: Dict[str, object],
    per_query_paths: Dict[str, Dict[str, str]],
    excluded_runs: Sequence[str],
    missing_latency_runs: Sequence[str],
    log_transform_latency: bool,
) -> None:
    def _format_effect(effect: Dict[str, float]) -> str:
        return f"{effect['estimate']:.4f} [{effect['ci_lower']:.4f}, {effect['ci_upper']:.4f}]"

    def _flip(effect: Dict[str, float]) -> Dict[str, float]:
        lower = -effect["ci_upper"]
        upper = -effect["ci_lower"]
        if lower > upper:
            lower, upper = upper, lower
        return {"estimate": -effect["estimate"], "ci_lower": lower, "ci_upper": upper}

    lines = [
        "# Statistical testing for Okapi query subset",
        "",
        f"- Missing-query policy: `{missing_policy.value}` (delta = model_a - model_b).",
        f"- Bootstrap resamples: {bootstrap_samples}; test: Wilcoxon signed-rank (normal approximation).",
        f"- Log-transform latency: {'enabled' if log_transform_latency else 'disabled'}",
        f"- Excluded runs: {', '.join(excluded_runs) if excluded_runs else 'none'}",
        f"- Per-query aligned tables written under `{per_query_dir}`.",
        "",
        "## Coverage overview",
    ]

    for metric, ranks in sorted(coverage.get("metrics", {}).items()):
        for rank_key, coverage_map in sorted(ranks.items()):
            if not coverage_map:
                continue
            total_keys = next(iter(coverage_map.values())).get("available", 0)
            total_keys += next(iter(coverage_map.values())).get("missing", 0)
            coverage_lines = []
            for model, stats in sorted(coverage_map.items()):
                coverage_lines.append(
                    f"{model}: available {stats.get('available', 0)}, missing {stats.get('missing', 0)}"
                )
            lines.append(f"- {metric} {rank_key}: {', '.join(coverage_lines)} (used ~{total_keys} queries)")

    latency_cov = coverage.get("latency", {})
    if latency_cov:
        latency_lines = []
        for model, stats in sorted(latency_cov.items()):
            latency_lines.append(
                f"{model}: available {stats.get('available', 0)}, missing {stats.get('missing', 0)}"
            )
        lines.append(f"- Latency coverage: {', '.join(latency_lines)}")
    if missing_latency_runs:
        lines.append(f"- Runs without latency traces: {', '.join(sorted(missing_latency_runs))}")

    def _extract_rows(results: List[Dict[str, object]], group_key: str) -> List[str]:
        rows: List[str] = []
        for result in results:
            if baseline not in (result["model_a"], result["model_b"]):
                continue
            mean_effect = result["effects"]["mean_delta"]  # type: ignore[index]
            median_effect = result["effects"]["median_delta"]  # type: ignore[index]
            if result["model_a"] == baseline:
                mean_effect = _flip(mean_effect)  # type: ignore[arg-type]
                median_effect = _flip(median_effect)  # type: ignore[arg-type]
                comparison = f"{result['model_b']} vs {baseline}"
            else:
                comparison = f"{result['model_a']} vs {baseline}"
            wilcoxon = result["effects"]["wilcoxon"]  # type: ignore[index]
            rows.append(
                "| "
                + " | ".join(
                    [
                        str(result.get("metric", group_key)),
                        str(result.get("rank", "")),
                        comparison,
                        _format_effect(mean_effect),
                        _format_effect(median_effect),
                        f"{wilcoxon['p_value']:.3g}",  # type: ignore[index]
                        str(result["used_queries"]),
                    ]
                )
                + " |"
            )
        return rows

    lines.extend(
        [
            "",
            "## Baseline quality (candidate - baseline)",
            "| metric | rank | comparison | mean Δ | median Δ | Wilcoxon p | queries |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            *sorted(_extract_rows(quality_results, "quality")),
        ]
    )

    lines.extend(
        [
            "",
            "## Baseline latency (candidate - baseline; ms)",
            "| metric | rank | comparison | mean Δ | median Δ | Wilcoxon p | queries |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            *sorted(_extract_rows(latency_results, "latency")),
        ]
    )

    lines.extend(
        [
            "",
            "## Reuse",
            f"- Full JSON output: `{json_path}`.",
            "- Per-query CSVs can be joined with external metadata; names include metric, rank, and missing-policy.",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Compute top-k averages and paired tests for predefined anchor runs."""

    args = _parse_args()
    missing_policy = MissingPolicy(args.missing_policy)

    if not DETAILS_DIR.exists():
        raise SystemExit(f"Detail directory not found: {DETAILS_DIR}")

    anchors: Sequence[str]
    if args.query_anchor_run.lower() == "all":
        anchors = DEFAULT_ANCHOR_RUNS
    else:
        anchors = (args.query_anchor_run,)
    multi_anchor = len(anchors) > 1

    for anchor_run in anchors:
        paths = _build_output_paths(anchor_run, multi_anchor)
        print(f"\n=== Anchor run: {anchor_run} | outputs -> {paths.base_dir}")

        anchor_detail = DETAILS_DIR / f"{anchor_run}_{PENSIEVE_CANONICAL_METRIC}.csv"
        if not anchor_detail.exists():
            raise SystemExit(f"Anchor detail CSV not found: {anchor_detail}")

        query_counts, anchor_originals, raw_pairs = _load_pensieve_queries(anchor_detail)
        total_queries = sum(query_counts.values())
        unique_queries = len(query_counts)
        if total_queries == 0:
            raise SystemExit("No queries discovered in the anchor detail CSV.")

        print(
            f"Loaded {total_queries} anchor queries ({unique_queries} unique sources; {raw_pairs} total rows) "
            f"from {anchor_detail.name}."
        )

        runs = _discover_detail_runs(DETAILS_DIR)
        if not runs:
            raise SystemExit(f"No detail CSVs found under {DETAILS_DIR}.")

        answered_keys = set(query_counts.keys())
        all_query_keys: Dict[QueryKey, Tuple[str, str]] = dict(anchor_originals)

        run_summaries: List[RunAggregate] = []
        run_details: List[RunDetail] = []
        for run_name, metric_files in runs.items():
            metric_summaries: Dict[str, MetricAggregate] = {}
            metric_details: Dict[str, MetricDetail] = {}
            for metric, csv_path in sorted(metric_files.items()):
                detail = _aggregate_detail_file(csv_path, query_counts)
                metric_summaries[metric] = detail.summary
                metric_details[metric] = detail

            canonical_path = metric_files.get(PENSIEVE_CANONICAL_METRIC)
            if canonical_path:
                all_query_keys.update(_load_query_keys_from_detail(canonical_path))

            latency_file = _find_latency_file(run_name)
            latency_ms = _load_latency_file(latency_file, query_counts) if latency_file else {}
            if not latency_ms:
                latency_ms = _collect_detail_latencies(metric_details.get(PENSIEVE_CANONICAL_METRIC))
            latency_source = latency_file.name if latency_file else "detail_fallback"

            run_summaries.append(
                RunAggregate(name=run_name, expected_queries=total_queries, metrics=metric_summaries)
            )
            run_details.append(
                RunDetail(
                    name=run_name,
                    expected_queries=total_queries,
                    metrics=metric_details,
                    latency_ms=latency_ms,
                )
            )

            matched = max((summary.matched_queries for summary in metric_summaries.values()), default=0)
            print(f"\n{run_name}: matched {matched}/{total_queries} queries")
            for metric_key, summary in sorted(metric_summaries.items()):
                print(
                    f"  {metric_key:<9} top1 {summary.top_1:.4f} | "
                    f"top5 {summary.top_5:.4f} | top10 {summary.top_10:.4f} | "
                    f"queries {summary.matched_queries} | "
                    f"lat ms avg {summary.latency_ms_avg:.2f} p50 {summary.latency_ms_p50:.2f} "
                    f"p95 {summary.latency_ms_p95:.2f}"
                )
            print(f"  latency source: {latency_source} ({len(latency_ms)} queries)")

        paths.base_dir.mkdir(parents=True, exist_ok=True)
        _write_output(paths.summary_json, run_summaries, total_queries)
        print(f"\nWrote JSON summary to {paths.summary_json}")

        unanswered_keys = sorted(key for key in all_query_keys if key not in answered_keys)
        answered_list = [anchor_originals.get(key, all_query_keys[key]) for key in sorted(answered_keys)]
        unanswered_list = [all_query_keys[key] for key in unanswered_keys]
        if answered_list and unanswered_list:
            _write_query_samples(paths.sample_csv, answered_list, unanswered_list, SAMPLE_SEED)
            print(
                f"Wrote query samples (answered {len(answered_list)}, unanswered {len(unanswered_keys)}) "
                f"to {paths.sample_csv}"
            )
        else:
            print("Skipping query sampling; missing answered or unanswered pool.")

        _run_statistical_tests(
            run_details,
            all_query_keys,
            missing_policy,
            args.bootstrap_samples,
            args.baseline,
            args.log_transform_latency,
            paths,
        )


if __name__ == "__main__":
    main()
