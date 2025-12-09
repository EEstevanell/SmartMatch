#!/usr/bin/env python3
"""Summarise statistical_tests.json and flag significant pairwise differences."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple


def _categorize(value: float, thresholds: Tuple[float, float, float]) -> str:
    """Return a coarse effect size label based on absolute magnitude."""

    abs_val = abs(value)
    small, medium, large = thresholds
    if abs_val < small:
        return "negligible"
    if abs_val < medium:
        return "small"
    if abs_val < large:
        return "medium"
    return "large"


def _is_significant(effect: Dict[str, float], p_value: float, alpha: float) -> Tuple[bool, str]:
    """Check if CI excludes zero and Wilcoxon p is below alpha."""

    lower = effect.get("ci_lower", 0.0)
    upper = effect.get("ci_upper", 0.0)
    ci_sign = "positive" if lower > 0 else "negative" if upper < 0 else "mixed"
    return p_value < alpha and ci_sign != "mixed", ci_sign


def _extract_score(summary_map: Dict[str, Dict[str, Dict[str, float]]], model: str, metric: str, rank: int) -> float:
    """Get top-k score from summary JSON if available."""

    run_metrics = summary_map.get(model, {})
    metric_data = run_metrics.get(metric, {})
    return float(metric_data.get(f"top_{rank}", 0.0))


def summarize(
    payload: Dict[str, object],
    summary_map: Dict[str, Dict[str, Dict[str, float]]],
    alpha: float,
    quality_thresholds: Tuple[float, float, float],
    latency_thresholds: Tuple[float, float, float],
    min_category: str = "large",
) -> Tuple[List[Dict[str, object]], List[str]]:

    rows: List[Dict[str, object]] = []
    highlights: List[str] = []

    def _handle_entry(entry: Dict[str, object], thresholds: Tuple[float, float, float]) -> None:
        effects = entry.get("effects", {})
        mean = effects.get("mean_delta", {})
        median = effects.get("median_delta", {})
        p_value = float(effects.get("wilcoxon", {}).get("p_value", 1.0))
        significant, ci_sign = _is_significant(mean, p_value, alpha)
        if not significant:
            return

        mean_estimate = float(mean.get("estimate", 0.0))
        category = _categorize(mean_estimate, thresholds)
        if category == "negligible":
            return
        if min_category == "large" and category != "large":
            return

        model_a = str(entry.get("model_a", ""))
        model_b = str(entry.get("model_b", ""))
        metric = str(entry.get("metric", ""))
        rank = int(entry.get("rank", 0) or 0)
        direction = ">" if ci_sign == "positive" else "<"
        entry_type = "latency" if metric == "latency_ms" else "quality"
        a_score = _extract_score(summary_map, model_a, metric, rank) if summary_map else None
        b_score = _extract_score(summary_map, model_b, metric, rank) if summary_map else None

        rows.append(
            {
                "metric": metric,
                "rank": rank,
                "model_a": model_a,
                "model_b": model_b,
                "mean_delta": mean_estimate,
                "ci_lower": float(mean.get("ci_lower", 0.0)),
                "ci_upper": float(mean.get("ci_upper", 0.0)),
                "median_delta": float(median.get("estimate", 0.0)),
                "wilcoxon_p": p_value,
                "queries": entry.get("used_queries", 0),
                "effect_category": category,
                "direction": direction,
                "type": entry_type,
                "model_a_score": a_score,
                "model_b_score": b_score,
            }
        )

        highlights.append(
            f"{metric} top{rank}: {model_a} {direction} {model_b} "
            f"(mean Δ={mean_estimate:.4f} [{mean.get('ci_lower', 0):.4f}, {mean.get('ci_upper', 0):.4f}], "
            f"effect={category}, p={p_value:.2g})"
        )

    for entry in payload.get("quality", []):
        _handle_entry(entry, quality_thresholds)

    for entry in payload.get("latency", []):
        _handle_entry(entry, latency_thresholds)

    return rows, highlights


def _build_model_table(summary_path: Path, out_path: Path) -> None:
    """Emit a Markdown table of top-k scores, latency, and response ratio per model."""

    summary = json.loads(summary_path.read_text())
    runs = summary.get("runs", [])
    metrics = ("comet", "bertscore", "meteor", "chrf")
    ranks = (1, 5, 10)

    lines: List[str] = []
    header = "| Model | Top N | COMET | BERTScore | METEOR | chrF | Latency p50 (ms) | Response Ratio |"
    separator = "| --- | --- | --- | --- | --- | --- | --- | --- |"
    lines.append(header)
    lines.append(separator)

    for run in runs:
        name = run.get("name", "")
        expected = float(run.get("expected_queries", 0))
        metric_map = run.get("metrics", {})
        # Use COMET matched/expected for response ratio (they all share same counts in this setup)
        comet = metric_map.get("comet", {})
        matched = float(comet.get("matched_queries", 0))
        response_ratio = f"{(matched/expected*100):.1f}%" if expected else ""
        latency_p50 = float(comet.get("latency_ms_p50", 0.0))

        for idx, rank in enumerate(ranks):
            row = [name if idx == 0 else "", str(rank)]
            for metric in metrics:
                score = metric_map.get(metric, {}).get(f"top_{rank}", 0.0)
                row.append(f"{score:.4f}")
            row.append(f"{latency_p50:.2f}")
            row.append(response_ratio if idx == 0 else "")
            lines.append("| " + " | ".join(row) + " |")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_thresholds(raw: str) -> Tuple[float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 3:
        raise ValueError("Thresholds must be three comma-separated numbers.")
    return parts[0], parts[1], parts[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize significant model differences from statistical_tests.json."
    )
    parser.add_argument("path", type=Path, help="Path to statistical_tests.json")
    parser.add_argument(
        "--summary",
        type=Path,
        help="Optional path to okapi_query_subset_summary.json to include absolute scores.",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="Wilcoxon significance level.")
    parser.add_argument(
        "--quality-thresholds",
        type=str,
        default="0.005,0.015,0.03",
        help="Absolute delta thresholds for quality (small,medium,large).",
    )
    parser.add_argument(
        "--latency-thresholds",
        type=str,
        default="10,30,80",
        help="Absolute delta thresholds for latency in ms (small,medium,large).",
    )
    parser.add_argument(
        "--min-category",
        type=str,
        default="large",
        choices=["negligible", "small", "medium", "large"],
        help="Minimum effect category to report.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        help="Optional path to write a CSV table of significant comparisons.",
    )
    parser.add_argument(
        "--model-table",
        type=Path,
        help="Optional path to write a Markdown table of model top-k scores and response ratio (requires --summary).",
    )
    args = parser.parse_args()

    quality_thresholds = _parse_thresholds(args.quality_thresholds)
    latency_thresholds = _parse_thresholds(args.latency_thresholds)

    summary_map: Dict[str, Dict[str, Dict[str, float]]] = {}
    if args.summary:
        try:
            summary_payload = json.loads(args.summary.read_text())
            for run in summary_payload.get("runs", []):
                run_name = run.get("name")
                metrics = run.get("metrics", {})
                if run_name:
                    summary_map[run_name] = metrics  # type: ignore[assignment]
        except Exception:
            pass

    tests_payload = json.loads(args.path.read_text())
    rows, highlights = summarize(
        tests_payload,
        summary_map,
        args.alpha,
        quality_thresholds,
        latency_thresholds,
        min_category=args.min_category,
    )
    if not rows:
        print("No significant differences found with current thresholds/alpha.")
        return

    if args.out_csv:
        with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "metric",
                    "rank",
                    "model_a",
                    "model_b",
                    "mean_delta",
                    "ci_lower",
                    "ci_upper",
                    "median_delta",
                    "effect_category",
                    "wilcoxon_p",
                    "queries",
                    "direction",
                    "type",
                    "model_a_score",
                    "model_b_score",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote CSV table to {args.out_csv}")

    if args.model_table:
        if not args.summary:
            print("Model table requested but --summary not provided; skipping model table.")
        else:
            _build_model_table(args.summary, args.model_table)
            print(f"Wrote model summary table to {args.model_table}")

    print(f"Significant differences (alpha={args.alpha}, effect ≥ {args.min_category}):")
    for line in sorted(highlights):
        print(f"- {line}")


if __name__ == "__main__":
    main()
