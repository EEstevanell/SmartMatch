# Okapi subset statistical testing

This repository includes a reproducible significance-testing script for the Okapi query subset. It materialises per-query aggregates (top-1/5/10) for each evaluation metric, aligns queries across models with a configurable missing-query policy, and runs paired tests for quality and latency.

## How to run

```bash
python scripts/okapi_query_subset_metrics.py \
  --missing-policy intersection \
  --bootstrap-samples 2000 \
  --baseline pensieve_baseline_seed11
```

By default the script runs the full anchored suite (Okapi/Pensieve and BM25 anchors) so you don't forget a condition. Outputs are written under `outputs/evaluations/okapi_query_subset/<anchor>/`.

Key flags:

- `--query-anchor-run`: which run defines the query universe (COMET detail file). Set to `all` (default) to execute both anchors. Use `pensieve_baseline_seed11` for the Okapi-covered subset or `bm25_retrieval_seed11` for the BM25-covered subset alone.
- `--missing-policy`: `intersection` (default) keeps only queries present for every model under test; `zero_penalty` inserts 0.0 for missing scores/latencies to surface coverage gaps as penalties.
- `--bootstrap-samples`: number of bootstrap resamples for confidence intervals (95% by default).
- `--baseline`: model used for the Markdown baseline tables; results always report `model_a - model_b` in the JSON payload.
- `--log-transform-latency`: optional `log1p` transform before latency deltas, useful when long tails dominate means.

Statistical tests use SciPy primitives (`scipy.stats.bootstrap` for CIs; `scipy.stats.wilcoxon` for paired tests) to avoid custom-test drift.

## Outputs

- `outputs/evaluations/okapi_query_subset/<anchor>/okapi_query_subset_summary.json`: aggregate top-k scores and latency quantiles per run/metric.
- `outputs/evaluations/okapi_query_subset/<anchor>/per_query/*`: aligned per-query CSVs for each metric/rank and latency, already filtered with the chosen missing-policy.
- `outputs/evaluations/okapi_query_subset/<anchor>/statistical_tests.json`: full effect sizes, 95% CIs (bootstrap), and Wilcoxon signed-rank test results for every model pair and metric/rank.
- `outputs/evaluations/okapi_query_subset/<anchor>/statistical_tests.md`: lightweight baseline-facing summary suitable for paper appendices.

Effect sizes are reported as `model_a - model_b` in JSON; the Markdown baseline section flips signs so that positive quality deltas mean “candidate better than baseline” and positive latency deltas mean “candidate slower than baseline.”
