#!/usr/bin/env python3
"""Deterministic Okapi subset testing with corrected retrieval latencies.

This script performs two fixed stages:
1) Patch evaluation detail CSVs to replace per-metric latencies with the raw retrieval latency
   from the original run CSVs under `outputs/<model>/`.
2) Run three static statistical regimes (no CLI args):
   - BM25-anchored intersection (queries answered by BM25 across all models).
   - Pensieve-anchored intersection (queries answered by the Pensieve baseline).
   - Zero-penalty union (union of anchor queries; missing scores/latencies penalised as zero).

Outputs are written under `outputs/evaluations/okapi_query_subset_fixed/<regime>/`.
"""

from __future__ import annotations

import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import scripts.okapi_query_subset_metrics as oqs
import numpy as np

QueryKey = oqs.QueryKey

# Directories and constants
RAW_OUTPUTS_DIR = Path("outputs")
DETAILS_SRC_DIR = Path("outputs/evaluations/details")
OUTPUT_ROOT = Path("outputs/evaluations/okapi_query_subset_fixed")
PATCHED_DETAILS_DIR = OUTPUT_ROOT / "details_corrected"

BASELINE = oqs.PENSIEVE_RUN
BOOTSTRAP_SAMPLES = 2000
LOG_TRANSFORM_LATENCY = False

# Fixed regimes: name, anchor label, anchor runs, missing policy, include_bm25 flag.
REGIMES = [
    {
        "name": "bm25_intersection",
        "anchor_label": "bm25",
        "anchor_runs": (oqs.BM25_RUN,),
        "missing_policy": oqs.MissingPolicy.INTERSECTION,
        "exclude_bm25": False,
    },
    {
        "name": "pensieve_intersection",
        "anchor_label": "pensieve",
        "anchor_runs": (oqs.PENSIEVE_RUN,),
        "missing_policy": oqs.MissingPolicy.INTERSECTION,
        "exclude_bm25": False,
    },
    {
        "name": "zero_penalty_union",
        "anchor_label": "union",
        "anchor_runs": (oqs.PENSIEVE_RUN, oqs.BM25_RUN),
        "missing_policy": oqs.MissingPolicy.ZERO_PENALTY,
        "exclude_bm25": False,
    },
]


def _find_latency_file(run_name: str) -> Optional[Path]:
    candidates: List[Path] = []
    for candidate in RAW_OUTPUTS_DIR.rglob(f"{run_name}.csv"):
        if "evaluations" in candidate.parts:
            continue
        candidates.append(candidate)
    if not candidates:
        return None
    return sorted(candidates)[0]


def _load_latency_map(latency_path: Path, target_counts: Counter[QueryKey]) -> Dict[QueryKey, float]:
    """Load per-query latency (ms) from the raw retrieval CSV."""

    latencies: Dict[QueryKey, float] = {}
    expected_total = sum(target_counts.values())
    processed: Counter[QueryKey] = Counter()

    with latency_path.open("r", encoding="utf-8", newline="") as handle:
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
            key = oqs._normalize_source(raw_source)
            if processed[key] >= target_counts.get(key, 0):
                continue

            latency_ms: Optional[float] = None

            total_latency_seconds = oqs._parse_float(row.get("total_latency_seconds"))
            total_latency_ms = oqs._parse_float(row.get("total_latency_ms"))
            prediction_latency_ms = oqs._parse_float(row.get("prediction_latency_ms"))
            prediction_latency_seconds = oqs._parse_float(row.get("prediction_latency_seconds"))
            retrieval_latency_seconds = oqs._parse_float(row.get("retrieval_latency_seconds"))
            rerank_latency_seconds = oqs._parse_float(row.get("rerank_latency_seconds"))
            retrieval_latency_ms = oqs._parse_float(row.get("retrieval_latency_ms"))
            rerank_latency_ms = oqs._parse_float(row.get("rerank_latency_ms"))

            if latency_ms is None and total_latency_seconds > 0.0:
                latency_ms = total_latency_seconds * 1000.0
            if latency_ms is None and total_latency_ms > 0.0:
                latency_ms = total_latency_ms
            if latency_ms is None and prediction_latency_ms > 0.0:
                latency_ms = prediction_latency_ms
            if latency_ms is None and prediction_latency_seconds > 0.0:
                latency_ms = prediction_latency_seconds * 1000.0
            if latency_ms is None and (retrieval_latency_seconds > 0.0 or rerank_latency_seconds > 0.0):
                latency_ms = (retrieval_latency_seconds + rerank_latency_seconds) * 1000.0
            if latency_ms is None and (retrieval_latency_ms > 0.0 or rerank_latency_ms > 0.0):
                latency_ms = retrieval_latency_ms + rerank_latency_ms

            if latency_ms is None:
                continue

            latencies[key] = latency_ms
            processed[key] += 1

    return latencies


def _rewrite_detail_file(
    detail_path: Path, dest_path: Path, latency_lookup: Dict[QueryKey, float]
) -> Tuple[int, int]:
    """Rewrite one detail CSV, replacing latency with retrieval latency where available."""

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    found = 0
    missing = 0

    with detail_path.open("r", encoding="utf-8", newline="") as src, dest_path.open(
        "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.DictReader(src)
        fieldnames = list(reader.fieldnames or [])
        if "latency_ms" not in fieldnames:
            fieldnames.append("latency_ms")
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            source = (row.get("source_text") or "").strip()
            key = oqs._normalize_source(source)
            latency_value = latency_lookup.get(key)
            if latency_value is not None:
                row["latency_ms"] = f"{latency_value:.6f}"
                found += 1
            else:
                row["latency_ms"] = row.get("latency_ms", "")
                missing += 1
            writer.writerow(row)

    return found, missing


def _patch_all_details() -> None:
    """Patch every detail CSV with raw retrieval latencies and write to PATCHED_DETAILS_DIR."""

    print(f"Stage 1: Patching detail latencies from raw runs in {RAW_OUTPUTS_DIR}")
    runs = oqs._discover_detail_runs(DETAILS_SRC_DIR)
    if not runs:
        raise SystemExit(f"No detail CSVs found under {DETAILS_SRC_DIR}.")

    run_counts: Dict[str, Counter[QueryKey]] = {}
    run_latencies: Dict[str, Dict[QueryKey, float]] = {}

    for run_name, metric_files in sorted(runs.items()):
        if run_name not in run_counts:
            anchor_path = DETAILS_SRC_DIR / f"{run_name}_{oqs.PENSIEVE_CANONICAL_METRIC}.csv"
            counts, _, _ = oqs._load_pensieve_queries(anchor_path)
            run_counts[run_name] = counts
            latency_file = _find_latency_file(run_name)
            if not latency_file:
                print(f"- {run_name}: missing raw latency CSV; latencies will remain unchanged.")
                run_latencies[run_name] = {}
            else:
                run_latencies[run_name] = _load_latency_map(latency_file, counts)

        for metric, detail_path in sorted(metric_files.items()):
            dest_path = PATCHED_DETAILS_DIR / detail_path.name
            found, missing = _rewrite_detail_file(detail_path, dest_path, run_latencies[run_name])
            print(
                f"- {detail_path.name}: replaced {found} latencies, kept {missing} (run {run_name}, metric {metric})"
            )


def _load_anchor_queries(anchor_runs: Sequence[str]) -> Tuple[Counter[QueryKey], Dict[QueryKey, Tuple[str, str]]]:
    counts: Counter[QueryKey] = Counter()
    originals: Dict[QueryKey, Tuple[str, str]] = {}

    for run_name in anchor_runs:
        anchor_path = PATCHED_DETAILS_DIR / f"{run_name}_{oqs.PENSIEVE_CANONICAL_METRIC}.csv"
        anchor_counts, anchor_originals, raw_pairs = oqs._load_pensieve_queries(anchor_path)
        for key, value in anchor_counts.items():
            counts[key] = max(counts.get(key, 0), value)
        for key, value in anchor_originals.items():
            originals.setdefault(key, value)

    return counts, originals


def _build_paths(base_dir: Path) -> oqs.OutputPaths:
    return oqs.OutputPaths(
        base_dir=base_dir,
        summary_json=base_dir / "okapi_query_subset_summary.json",
        sample_csv=base_dir / "query_samples.csv",
        per_query_dir=base_dir / "per_query",
        test_json=base_dir / "statistical_tests.json",
        test_md=base_dir / "statistical_tests.md",
    )


def _run_statistical_tests_fixed(
    run_details: List[oqs.RunDetail],
    query_lookup: Dict[QueryKey, Tuple[str, str]],
    missing_policy: oqs.MissingPolicy,
    bootstrap_samples: int,
    baseline: str,
    log_transform_latency: bool,
    paths: oqs.OutputPaths,
    exclude_bm25: bool,
) -> None:
    """Paired testing that can include or exclude BM25 explicitly."""

    test_seed = np.random.default_rng(oqs.BOOTSTRAP_SEED)
    eligible_runs = (
        [run for run in run_details if "bm25" not in run.name.lower()] if exclude_bm25 else list(run_details)
    )
    excluded_runs = sorted({run.name for run in run_details} - {run.name for run in eligible_runs})
    if len(eligible_runs) < 2:
        print("Not enough runs for statistical testing; skipping.")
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

    for metric in oqs.METRIC_SUFFIXES:
        per_query_paths[metric] = {}
        for rank in oqs.RANKS:
            per_model_values: Dict[str, Dict[QueryKey, float]] = {}
            for run in eligible_runs:
                detail = run.metrics.get(metric)
                if detail:
                    per_model_values[run.name] = oqs._extract_rank_values(detail, rank)
            keys, aligned, coverage = oqs._build_aligned_values(per_model_values, missing_policy)
            if not keys:
                continue

            model_columns = sorted(per_model_values.keys())
            csv_path = paths.per_query_dir / f"{metric}_top{rank}_{missing_policy.value}.csv"
            oqs._write_aligned_csv(csv_path, keys, aligned, model_columns, query_lookup)
            per_query_paths[metric][f"top_{rank}"] = str(csv_path)
            coverage_summary["metrics"].setdefault(metric, {})[f"top_{rank}"] = coverage

            for model_a, model_b in combinations(model_columns, 2):
                differences = [aligned[key][model_a] - aligned[key][model_b] for key in keys]
                effects = oqs._summarize_differences(differences, test_seed, bootstrap_samples)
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
    latency_keys, latency_aligned, latency_coverage = oqs._build_aligned_values(
        latency_values, missing_policy
    )
    if latency_keys:
        latency_models = sorted(latency_values.keys())
        latency_csv = paths.per_query_dir / f"latency_ms_{missing_policy.value}.csv"
        oqs._write_aligned_csv(latency_csv, latency_keys, latency_aligned, latency_models, query_lookup)
        coverage_summary["latency"] = latency_coverage
        per_query_paths["latency_ms"] = {"latency": str(latency_csv)}

        for model_a, model_b in combinations(latency_models, 2):
            differences: List[float] = []
            for key in latency_keys:
                value_a = latency_aligned[key][model_a]
                value_b = latency_aligned[key][model_b]
                if log_transform_latency:
                    value_a = np.log1p(value_a)
                    value_b = np.log1p(value_b)
                differences.append(value_a - value_b)
            effects = oqs._summarize_differences(differences, test_seed, bootstrap_samples)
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
    paths.test_json.write_text(oqs.json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote statistical test report to {paths.test_json}")

    oqs._render_markdown_report(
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


def _run_regime(
    name: str,
    anchor_label: str,
    anchor_runs: Sequence[str],
    missing_policy: oqs.MissingPolicy,
    exclude_bm25: bool,
) -> None:
    """Run aggregation + testing for a single fixed regime."""

    print(f"\nStage 2: Running regime '{name}' (anchor={anchor_label}, policy={missing_policy.value})")
    query_counts, anchor_originals = _load_anchor_queries(anchor_runs)
    total_queries = sum(query_counts.values())
    if total_queries == 0:
        raise SystemExit(f"No queries found for anchors {anchor_runs}")

    runs = oqs._discover_detail_runs(PATCHED_DETAILS_DIR)
    if not runs:
        raise SystemExit(f"No patched detail CSVs found under {PATCHED_DETAILS_DIR}.")

    base_dir = OUTPUT_ROOT / name
    paths = _build_paths(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    answered_keys = set(query_counts.keys())
    all_query_keys: Dict[QueryKey, Tuple[str, str]] = dict(anchor_originals)

    run_summaries: List[oqs.RunAggregate] = []
    run_details: List[oqs.RunDetail] = []

    for run_name, metric_files in sorted(runs.items()):
        metric_summaries: Dict[str, oqs.MetricAggregate] = {}
        metric_details: Dict[str, oqs.MetricDetail] = {}
        for metric, csv_path in sorted(metric_files.items()):
            detail = oqs._aggregate_detail_file(csv_path, query_counts)
            metric_summaries[metric] = detail.summary
            metric_details[metric] = detail

        canonical_path = metric_files.get(oqs.PENSIEVE_CANONICAL_METRIC)
        if canonical_path:
            all_query_keys.update(oqs._load_query_keys_from_detail(canonical_path))

        latency_file = _find_latency_file(run_name)
        latency_ms = _load_latency_map(latency_file, query_counts) if latency_file else {}
        if not latency_ms:
            latency_ms = oqs._collect_detail_latencies(metric_details.get(oqs.PENSIEVE_CANONICAL_METRIC))
        latency_source = latency_file.name if latency_file else "detail_fallback"

        run_summaries.append(
            oqs.RunAggregate(name=run_name, expected_queries=total_queries, metrics=metric_summaries)
        )
        run_details.append(
            oqs.RunDetail(
                name=run_name,
                expected_queries=total_queries,
                metrics=metric_details,
                latency_ms=latency_ms,
            )
        )

        matched = max((summary.matched_queries for summary in metric_summaries.values()), default=0)
        print(f"  {run_name}: matched {matched}/{total_queries} queries | latency source: {latency_source}")

    oqs._write_output(paths.summary_json, run_summaries, total_queries)
    print(f"Wrote JSON summary to {paths.summary_json}")

    unanswered_keys = sorted(key for key in all_query_keys if key not in answered_keys)
    answered_list = [anchor_originals.get(key, all_query_keys[key]) for key in sorted(answered_keys)]
    unanswered_list = [all_query_keys[key] for key in unanswered_keys]
    if answered_list and unanswered_list:
        oqs._write_query_samples(paths.sample_csv, answered_list, unanswered_list, oqs.SAMPLE_SEED)
        print(
            f"Wrote query samples (answered {len(answered_list)}, unanswered {len(unanswered_keys)}) "
            f"to {paths.sample_csv}"
        )
    else:
        print("Skipping query sampling; missing answered or unanswered pool.")

    _run_statistical_tests_fixed(
        run_details,
        all_query_keys,
        missing_policy,
        BOOTSTRAP_SAMPLES,
        BASELINE,
        LOG_TRANSFORM_LATENCY,
        paths,
        exclude_bm25,
    )


def main() -> None:
    """Run the patched, static testing workflow end-to-end."""

    _patch_all_details()
    for regime in REGIMES:
        _run_regime(
            regime["name"],
            regime["anchor_label"],
            regime["anchor_runs"],
            regime["missing_policy"],
            regime["exclude_bm25"],
        )


if __name__ == "__main__":
    main()
