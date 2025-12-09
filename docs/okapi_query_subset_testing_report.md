# Okapi query subset statistical testing (paper-ready)

This note captures the fixed evaluation flow implemented in `scripts/okapi_query_subset_fixed.py` and the outputs under `outputs/evaluations/okapi_query_subset_fixed/`.

## Scope and data
- Query universe: Pensieve COMET detail (`pensieve_baseline_seed11`) defines 111,525 unique queries; BM25 answers a subset. The zero-penalty pass uses the union of Pensieve and BM25 anchors (currently dominated by the Pensieve cardinality).
- Runs: semantic encoders (`bge_m3`, `t5_seq2seq_embeddings`, `labse_embeddings`, `laser_embeddings`, `e5_multilingual`, `m3e_base`, `minilm_all_l6_v2`, `mpnet_all_base_v2`, `sbert_all_distilroberta`, `llama31_decoder_embeddings`) plus `pensieve_baseline_seed11` and `bm25_retrieval_seed11`.
- Metrics: COMET, BERTScore, ChrF, METEOR; top-1/5/10 aggregates. Latency comes from raw retrieval traces (`outputs/<run>/<run>.csv`), not per-metric evaluation times.

## Fixed pipeline (no CLI args)
Run `python scripts/okapi_query_subset_fixed.py`. The script:
1) **Latency correction:** rewrites each detail CSV into `outputs/evaluations/okapi_query_subset_fixed/details_corrected`, replacing `latency_ms` with retrieval latency from the raw run CSV (supports total/prediction/retrieval/rerank fields). Falls back to detail latency only if no raw file exists.
2) **Three regimes (deterministic):**
   - `bm25_intersection`: intersect on BM25-answered queries; compares all runs including BM25.
   - `pensieve_intersection`: intersect on Pensieve-answered queries.
   - `zero_penalty_union`: union of Pensieve + BM25 anchors; missing scores/latencies are penalised as zero.
3) **Statistics:** for each regime, align per-query values, compute deltas (`model_a - model_b`), bootstrap 95% CIs (2,000 resamples) for mean/median/p95, and run two-sided Wilcoxon signed-rank tests. Latency is untransformed; toggle `LOG_TRANSFORM_LATENCY` in the script if needed.

## Outputs
Per regime under `outputs/evaluations/okapi_query_subset_fixed/<regime>/`:
- `okapi_query_subset_summary.json`: top-k aggregates and latency quantiles per run/metric.
- `per_query/*.csv`: aligned per-query tables for each metric/rank and latency, reflecting the regime’s missing-policy.
- `statistical_tests.json` / `statistical_tests.md`: effect sizes with 95% CIs, Wilcoxon p-values, coverage stats, and links to per-query files.
- `query_samples.csv`: answered vs. unanswered samples for qualitative checks (when available).

## Aggregate reference points (from current Pensieve summary)
Top-1 leaders with p50 latency (ms):

| metric    | leader run                      | top-1 | p50 latency (ms) | baseline (Pensieve) top-1 / p50 ms |
| ---       | ---                             | ---   | ---              | ---                                |
| COMET     | `t5_seq2seq_embeddings_seed11`  | 0.8495| 58.75            | 0.8294 / 52.83                     |
| BERTScore | `t5_seq2seq_embeddings_seed11`  | 0.8791| 73.85            | 0.8624 / 63.35                     |
| ChrF      | `pensieve_baseline_seed11`      | 0.7257| 2.37             | baseline                           |
| METEOR    | `laser_embeddings_seed11`       | 0.7244| 3.20             | 0.7190 / 3.08                      |

Notes:
- Latencies in the fixed pipeline come from raw retrieval traces, ensuring metric-agnostic reporting.
- BM25 has ~14.6% missing queries; use the zero-penalty union to surface coverage penalties or the BM25-intersection regime for coverage-equalized comparisons on its answered set.
- Positive deltas are reported as `model_a - model_b`; Markdown summaries flip signs relative to the configured baseline for readability.

## Paper usage guidance
- Cite the regime explicitly (BM25 intersection, Pensieve intersection, or zero-penalty union) and its missing-policy semantics.
- Report effect sizes with 95% CIs; treat Wilcoxon p-values as secondary evidence.
- State the latency source (raw retrieval CSVs) and whether any log transform was applied.
- Reference the per-query CSVs for reproducibility and error analysis; include the baseline-flipped Markdown tables in appendices where helpful.
