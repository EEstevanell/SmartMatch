# Experiment Configuration Playbook

This note describes how to define retrieval experiments, which knobs are exposed in the YAML
configs, and the methodology we use for apples-to-apples comparisons across fuzzy, lexical, and
embedding-based translation memory models.

## Schema Overview

Top-level key |
--------------|----------------------------------------------------------------------
`experiments` | List of experiment entries. At least one entry is required per config file.

Each experiment entry accepts the following blocks:

- **`name`** (str): Unique slug for the experiment. The sanitized name seeds derived artefacts such
  as Weaviate collection names and output file stems.
- **`model`**: Retrieval backbone configuration.
  - `type`: One of `fuzzy`, `bm25`, `transformer`, `sentence-embedding`, `decoder-only`, or `seq2seq`.
  - `model_name`: Identifier resolvable by the loader (RapidFuzz alias, Hugging Face repo id, etc.).
  - `loader` (optional): Loader backend (`rapidfuzz`, `huggingface`, `sentence-transformers`, `laser`, …).
  - `device` (optional): Runtime device hint (`cpu`, `cuda`, `mps`, `auto`).
  - `batch_size` / `query_batch_size` (optional): Overrides for encode-time batching. Useful for
    memory-heavy models such as `BAAI/bge-m3` or LLM-derived embeddings.
  - `document_prompt` / `query_prompt` (optional): Templates used when forming text sent to the
    encoder. Must include `{text}`.
  - `normalize_embeddings` (bool, default `true`): Whether to L2-normalise sentence embeddings.
- **`vector_store`** (optional): Weaviate-specific overrides.
  - `url`: Target cluster endpoint (`http://localhost:8080` by default).
  - `collection_name`: Explicit class name; when omitted we derive a CamelCase version of
    `experiment.name`.
  - `vectorizer`: Weaviate vectoriser module name (`none` when we bring our own embeddings).
  - `vector_index_type`, `vector_index_config`, `inverted_index_config`, `module_config`:
    Schema-level overrides forwarded to Weaviate.
  - `batch_size` (int, default `64`): Import batch size during seeding.
  - **BM25 dependency:** BM25 experiments require an active Weaviate instance (e.g., `docker compose up -d weaviate`) and will fail fast if `vector_store.url` is empty or unreachable.
- **`data`**: Dataset wiring.
  - `translation_memories_path`: Directory with TMX training corpus (recursively scanned).
  - `test_data_path`: Directory with TMX evaluation corpus.
  - `output`: Directory where predictions/metrics are written.
  - `source_language` / `target_language` (optional): Two-letter or locale-specific TMX language
    codes to disambiguate bilingual segments.
  - `max_test_units` (optional): Hard cap on the number of queries evaluated. Our baseline configs
    pin this to `10` so smoke runs complete quickly; lift the cap (or raise it uniformly) when you
    transition to full-benchmark reporting.
- **`matching_mode`**: Retrieval pipeline flavour.
  - `standard`: Single method (Levenshtein, BM25, or semantic cosine) depending on `model.type`.
  - `hybrid`: Semantic + BM25 fusion with optional fuzzy components.
  - `rerank`: Semantic retrieval followed by a cross-encoder reranker (enforced via config checks).
- **`retrieval`** (optional): Runtime execution controls. Defaults shown in parentheses.
  - `top_k` (default `5`): Number of results to persist per query. Values > 1 are now supported for
    non-reranked runs so we can compute Recall@K and MRR directly from the primary retrieval stage.
  - `candidate_pool_size` (default `None`): How many candidates to fetch per method before fusion
    or reranking. When omitted, the engine uses `max(top_k, top_k * 3)` for reranked pipelines and
    simply `top_k` otherwise. Setting this explicitly (e.g., `60`) gives the reranker more headroom.
  - `fusion_weights` (dict[str -> float]): Relative contribution when blending hybrid scores. Keys
    are method names (`semantic`, `bm25`, `levenshtein`).
  - `include_latency_metrics` (bool, default `true`): Whether to persist timing stats in metadata
    JSON artefacts.
  - `reranker` (optional): Cross-encoder reranker block.
    - `model_name`: e.g., `BAAI/bge-reranker-large` (current default for state-of-the-art reranking).
    - `batch_size`: Inference batch size (default `16`). Set lower for large rerankers to control
      memory usage.
    - `device` (optional): Device override mirroring `model.device`.
- **`seeds`** (list[int]): Explicit random seeds. Runs expand to one job per seed; we standardise on
  `[7, 13, 29]` so stochastic components (e.g., batching order, sampling) align across models.

## Methodology Guardrails

- **Consistent evaluation window**: Every experiment points at the same TMX train/test split and
  applies the shared `max_test_units` value (`10` in the quick-start suite). Never mix capped and
  uncapped runs when reporting aggregated metrics; if you scale past ten queries, adjust the cap
  everywhere.
- **Top-k parity**: Retrieval configs default to `top_k = 5`. This supports computation of
  Recall@1/3/5, MRR, and nDCG without reranking, and matches typical CAT tool suggestion panes.
  Reranked runs preserve the same `top_k` so the cross-encoder grades the same number of candidates
  surfaced to linguists.
- **Candidate pools**: Set `candidate_pool_size` ≥ `top_k`. Both baseline and reranked configs fix
  this at `60`, giving fusion and cross-encoders the same breadth across every model family.
- **Reranker baseline**: `BAAI/bge-reranker-large` is configured for rerank experiments. When
  evaluating alternative rerankers, clone the experiment entry and swap the `reranker.model_name`
  while keeping every other field identical.
- **Latency & coverage reporting**: The runner logs per-stage wall-clock timings (retrieval,
  rerank, end-to-end) and now records prediction coverage statistics (`results_per_query`,
  `empty_result_queries`, `total_predictions_recorded`). Indexing time is captured once per run, so
  latency comparisons stay meaningful.
- **No data leakage**: Translation memories used for indexing *must* stay disjoint from the TMX
  files used for evaluation. The runner enforces this by ingesting from `translation_memories_path`
  only when seeding the index and reading queries from `test_data_path` every time; do not point
  both paths at the same directory.

## Recommended Experiment Matrix

Each YAML in `configs/` defines a base experiment and a matching rerank variant (suffix `_rerank`)
for the same model family. Together they cover fuzzy (RapidFuzz), lexical (BM25), transformer-based
embeddings (MiniLM, E5, MPNet, etc.), seq2seq, decoder-only, and hybrid pipelines. All of them share
the same seeds, dataset split, `top_k`, and candidate pool, so their metrics can be compared
directly.

To add a new backbone, duplicate the closest YAML, adjust the `model` block, and keep the data,
retrieval, and seed sections intact unless you are conducting a study that explicitly targets those
variables.

## Execution Workflow

1. Load a config with `ExperimentSuite = load_experiment_suite(<path>)`.
2. Iterate runs with `suite.expand_runs()` to obtain one `ExperimentRun` per seed.
3. Execute runs through `ExperimentRunner`, which handles deterministic seeding, Weaviate seeding
   (including reuse of existing collections), retrieval/rerank timing, CSV prediction dumps, and
   metadata logging.

For batch execution (including Slurm submissions with `-c all`), use the helper script:

```bash
python scripts/run_all_experiments.py all
```

Pass explicit YAML paths to run a subset, and add `--no-overwrite` if you want to keep existing
outputs.

## Strategy Architecture

- `ExperimentRunner` now delegates retrieval work to a `StrategyRegistry`. Each `(model.type, matching_mode)`
  pair resolves to a dedicated strategy in `tm_retrieval/experiments/strategies/`.
- Strategies receive a `RunContext` (config, dataset slices, collection status, logger, retrieval options) and
  rely on a shared `StrategyToolkit` for seeding, querying, reranking, and metrics composition.
- Adding a new retrieval mode entails creating a strategy module, registering it via
  `register_default_strategies`, and (if needed) extending the toolkit with reusable helpers so we keep
  cross-strategy behaviour aligned.
