# SmartMatch

SmartMatch is our Translation Memory (TM) retrieval lab for comparing BM25, semantic retrieval, and Okapi Pensieve. The stack runs on Python 3.11+, Typer CLI, Weaviate, LangChain, and a Dockerised Streamlit UI for side-by-side ranking.

## Abstract
Translation Memory systems remain central to professional CAT workflows, yet fuzzy-matching baselines miss semantically relevant segments whenever surface forms diverge. SmartMatch pairs modern sentence encoders with a vector database and drives the entire retrieval pipeline through an interactive Streamlit UI so reviewers can enter query segments, toggle embedding backends, inspect ranked matches with qualitative cues, and observe end-to-end latency in real time. Our reproducible multilingual benchmark reports COMET, BERTScore, METEOR, and chrF alongside coverage and latency/throughput trade-offs. On DGT-TM we reach full coverage with encoder-based retrieval (p50/p90 latency within 6–20 ms, BERTScore up to 0.91 at `k=10`), while BM25 continues to offer a lightweight lexical fallback. Overall, SmartMatch bridges recent progress in sentence encoders with the strict responsiveness requirements of production TM retrieval; see https://github.com/EEstevanell/SmartMatch for the paper artifact.

## What's inside
- Typer CLI (`tm-retrieval`) with `search` for quick CSV/JSONL queries and `experiments run` for TMX experiment suites with telemetry and per-run metadata.
- Weaviate-backed semantic and BM25 retrieval, LangChain/Hugging Face/OpenAI embeddings, and hybrid/rerank strategies in `tm_retrieval/experiments/strategies`.
- Lexical baselines powered by Weaviate’s native BM25 scorer and Okapi Pensieve (JPype), plus helpers to build `.pentm` assets.
- Streamlit winner-voting UI packaged via `Dockerfile.ui` and `docker-compose.yaml`, defaulting to LaBSE, BM25, and Pensieve on the provided TMX split.
- Evaluation scripts for COMET, BERTScore, chrF, METEOR, and vector sanity checks in `scripts/`.

## EACL Demo Quickstart
Follow this path for the EACL-ready Docker demonstration:
1. Install Docker + Compose and clone this repo locally.
2. From the repo root run `docker compose up -d weaviate ui`. Compose builds the Streamlit image and waits for the Weaviate readiness probe.
3. Tail `docker compose logs -f ui` until Streamlit exposes the external URL, then open http://localhost:8501 to compare LaBSE, BM25, and Pensieve.
4. Seed the experiments you plan to show from the Streamlit **Seeding** page; the containers never ingest automatically.
5. To use your own TM, copy `configs/suite.yaml` to `configs/<demo>.yaml`, update each experiment’s `data.translation_memories_path`/`test_data_path` to the mounted location (the default compose file already mounts `./data` to `/app/data`), then launch with `UI_CONFIG=/app/configs/<demo>.yaml docker compose up -d weaviate ui`. Additional knobs: `WEAVIATE_URL`, `UI_FEEDBACK_PATH`, and persistent volumes (`./configs`, `./data`, `./outputs`, `hf_cache:/root/.cache/huggingface`).
6. When finished, run `docker compose down` to free resources. Subsequent demos reuse the cached Hugging Face models through the `hf_cache` volume.

## Installation & Local Development
1. Create and activate the Conda env:
   ```bash
   conda env create -f environment.yml
   conda activate tm-retrieval
   ```
   Any Python 3.11+ virtualenv also works.
2. Install dependencies:
   ```bash
   pip install -e .[dev]
   # add extras when needed:
   pip install -e .[metrics]  # quality metrics
   pip install -e .[ui]       # Streamlit UI
   ```
3. Start Weaviate (Compose also defines the UI service):
   ```bash
   docker compose up -d weaviate
   ```
4. Choose a workflow:
   - **Ad-hoc CSV/JSONL search (Weaviate BM25 + optional semantic layer)**
     ```yaml
     # config.yaml
     dataset:
       path: /path/to/tm.csv        # CSV/JSONL with source/target columns
       source_field: source
       target_field: target
       metadata_fields: [domain]    # optional
     semantic:
       model:
         provider: hf
         model_name: sentence-transformers/all-MiniLM-L6-v2
       vector_db:
         host: http://localhost
         port: 8080
     ```
     Save this YAML alongside your TM, update `dataset.path` to the real CSV/JSONL (or mount a directory when running inside Docker), then run `tm-retrieval search config.yaml "Hello world" --method hybrid --top-k 5`. The CLI always executes Weaviate’s BM25 scorer and adds semantic retrieval when the `semantic` block is present.
   - **TMX experiment suite (LaBSE + BM25 + Pensieve on `data/tmx`)**
     ```bash
     export OKAPI_HOME=/path/to/okapi-apps  # required for Pensieve
     tm-retrieval experiments run configs/suite.yaml
     ```
     Outputs land under `outputs/<experiment>.csv` with `<experiment>.metadata.json` alongside.
     Remove or comment out the Pensieve experiment in `configs/suite.yaml` if Okapi is not available.
   - **Streamlit UI**
     ```bash
     export OKAPI_HOME=/path/to/okapi-apps  # Pensieve depends on Okapi + JPype
     docker compose up -d weaviate ui
     ```
     Open http://localhost:8501 to compare the three suite retrievers and log feedback.

## Configuration
- `tm_retrieval/config.py` powers `tm-retrieval search` and expects CSV/JSONL datasets with `dataset.path`, `source_field`, `target_field`, optional `metadata_fields`, plus optional `levenshtein`, `semantic`, and `hybrid.sequence` blocks.
- `tm_retrieval/experiments/config.py` defines the TMX suite schema (model type, vector store, seeds, matching_mode, reranker, telemetry, Pensieve). See `docs/experiment_spec.md` for the full field list and guardrails.
- Ready-to-run configs:
  - `configs/suite.yaml`: LaBSE embeddings, BM25, and Pensieve over `data/tmx/train` + `data/tmx/test`, writing to `outputs/` (cap `max_test_units` for faster smoke runs).
  - `configs/openai_embedding_small.yaml` / `configs/openai_embedding_large.yaml`: OpenAI embeddings (set `OPENAI_API_KEY`).
  - `configs/okapi_fuzzy.yaml`: Pensieve-only baseline; update the Windows-style paths and `OKAPI_HOME`/`PENSIEVE_TM_DIR` before running.
  - Other files in `configs/` are templates with the `experiments` block commented out—uncomment and edit them when adding new backbones.
- Logs live in `logs/<experiment>.log`; each predictions CSV has a sibling `<stem>.metadata.json` produced by the experiment runner.

## CLI Usage
- `tm-retrieval search CONFIG QUERY --method {levenshtein,semantic,hybrid,pensieve} --top-k 5`
- `tm-retrieval experiments run CONFIG_PATH [--telemetry ... overrides]`
- Weaviate helpers: `tm-retrieval weaviate schema list`, `tm-retrieval weaviate data list ...`, etc.

## Streamlit Retrieval Ranking UI
- **Docker quickstart (recommended)**  
  1) Prereqs: Docker + Compose; ports 8080 (Weaviate) and 8501 (UI) free; `OKAPI_HOME` pointing to an okapi-apps bundle for Pensieve.  
  2) From the repo root run: `docker compose up -d weaviate ui`. The UI waits for `WEAVIATE_URL` readiness and auto-loads `/app/configs/suite.yaml`.  
  3) Open http://localhost:8501.  
  4) Mounted volumes: `./configs:/app/configs:ro`, `./data:/app/data`, `./outputs:/app/outputs`, and `hf_cache:/root/.cache/huggingface` (to reuse model downloads).  
  5) Env knobs: `UI_CONFIG` (default `/app/configs/suite.yaml`), `WEAVIATE_URL` (default `http://weaviate:8080`), `UI_FEEDBACK_PATH` (default `/app/data/feedback/streamlit_rankings.jsonl`), `UI_PORT` (default `8501`), `UI_WAIT_SECONDS` (readiness timeout).
  6) Custom datasets: duplicate a config under `configs/`, set `data.translation_memories_path` and `data.test_data_path` to the mounted files (e.g., `/app/data/my_tm/train`), and start the UI with `UI_CONFIG=/app/configs/<custom>.yaml docker compose up -d weaviate ui`.
- **Host fallback**  
  1) Start Weaviate: `docker compose up -d weaviate`.  
  2) Install UI deps: `pip install -e .[ui]`.  
  3) Launch: `tm-retrieval-ui --config configs/suite.yaml --weaviate-url http://localhost:8080`.
- **Pensieve/Okapi**  
  - The image includes OpenJDK and a sample `.pentm` under `/app/outputs/pensieve`, but you must mount an Okapi bundle for local Pensieve use: e.g., `- ./okapi-apps:/opt/okapi:ro` with `OKAPI_HOME=/opt/okapi`.  
  - Remote Pensieve server mode works via `pensieve.use_server`/`pensieve.server_url` in the config; no Okapi mount needed.
- Use the “Seeding” page to ingest Weaviate collections on demand (no automatic seeding occurs on start-up), run three retrievers side-by-side, and log rankings in `data/feedback/streamlit_rankings.jsonl`. The “Feedback charts” page visualises winners and exposes JSONL downloads.

## Remote (OpenAI/Fireworks) Embeddings
- Export `OPENAI_API_KEY` and/or `FIREWORKS_API_KEY` (optionally set `api_base` in the YAML for custom endpoints). Runs fail fast if the key is missing—no mock vectors are generated.
- Run semantic-only experiments with the provided configs: `configs/openai_embedding_small.yaml` and `configs/openai_embedding_large.yaml`. Example: `tm-retrieval experiments run configs/openai_embedding_small.yaml`.
- Gate remote smokes behind `RUN_REMOTE_PROVIDER_SMOKE_TESTS=1` to avoid accidental API usage: `RUN_REMOTE_PROVIDER_SMOKE_TESTS=1 OPENAI_API_KEY=... python scripts/run_all_smoke_tests.py --overwrite`.
- `scripts/run_all_smoke_tests.py` expects each referenced YAML to declare an `experiments` block; the commented templates in `configs/` must be populated before that harness will pass.
- Every run writes `<name>.metadata.json` alongside predictions; remote providers add `embedding_usage` with tokens/request counts and cost (when price tables are known).
- Sanity-check Weaviate vectors with `python scripts/verify_weaviate_vectors.py --url http://localhost:8080 --class OpenAIEmbedding3Small --expect-dim 1536` (adjust the class name/dimension per model). A Fireworks Qwen template exists at `configs/fireworks_qwen_embedding.yaml`; uncomment the `experiments` block and set `FIREWORKS_API_KEY` before running it.

## Pensieve / Okapi Baselines
Okapi's Pensieve TM offers the reference fuzzy baseline expected in TAUS/WMT studies. To reproduce the officially documented workflow ([Pensieve TM overview](https://okapiframework.org/wiki/index.php?title=Pensieve_TM), [How to Create a Pensieve TM](https://okapiframework.org/wiki/index.php?title=How_to_Create_a_Pensieve_TM), [How to Query a Pensieve TM](https://okapiframework.org/wiki/index.php?title=How_to_Query_a_Pensieve_TM)):

> **Important:** Activate the `tm-retrieval` Conda environment (`conda activate tm-retrieval`) before running any of the commands below so that the correct Python dependencies (JPype, Typer, pytest, etc.) are available.

1. Download the `okapi-apps` bundle and export `OKAPI_HOME=/path/to/okapi-apps` plus `JAVA_HOME` for the installed JDK. Install `jpype1` (`pip install -e .[dev]` already provides it).
2. Convert your dataset to a `.pentm` directory with the helper script (wrap paths in quotes as needed):
   ```bash
   python scripts/build_pensieve_tm.py \
     --dataset data/tmx/train \
     --source-language en-GB --target-language es-ES \
     --tm-directory outputs/pensieve/train.pentm
   ```
   The script writes a temporary TMX, runs `tikal -imp ... -sl ... -tl ...`, and ensures the target `.pentm` directory exists. Alternatively, source `scripts/setup_okapi_environment.sh --okapi-home /path/to/okapi-apps --java-home /path/to/jdk --tm-dir outputs/pensieve/train.pentm` to set `OKAPI_HOME`, `JAVA_HOME`, `PENSIEVE_TM_DIR`, and PATH entries in one step.
3. Run a Pensieve experiment via the runner:
   ```bash
   tm-retrieval experiments run configs/okapi_fuzzy.yaml
   ```
   Update the paths in that YAML (they default to Windows-style placeholders) or reuse `outputs/pensieve/train.pentm` from `configs/suite.yaml`.
4. For a scripted workflow, use the two-script helper:
   ```bash
   source scripts/setup_okapi_environment.sh \
     --okapi-home /path/to/okapi-apps \
     --java-home /path/to/jdk \
     --tm-dir outputs/pensieve/train.pentm
   scripts/run_okapi_experiment.sh \
     --config configs/okapi_fuzzy.yaml \
     --experiment pensieve_baseline \
     --force-build \
     --overwrite
   ```
   The Python equivalent is `scripts/run_okapi_experiment.py --config configs/okapi_fuzzy.yaml --experiment pensieve_baseline`.

## Telemetry & Carbon Reporting
- Every `tm-retrieval experiments run` execution collects ingest, indexing, retrieval, and reranking telemetry (CPU/GPU utilisation, energy, CodeCarbon emissions) and stores the report next to the predictions as `<name>.metadata.json`.
- Telemetry is enabled by default; use `--telemetry-interval`, `--telemetry-country`, `--telemetry-region`, `--telemetry-cloud-provider`, `--telemetry-cloud-region`, `--telemetry-pue`, or `--no-telemetry` on the CLI to tune sampling or (temporarily) opt out.
- GPU sampling relies on `pynvml` and CPU/emissions tracking routes through `codecarbon` (both installed via `pip install -e .[dev]`), so make sure the NVIDIA drivers and NVML interfaces are available when semantic models run on GPUs.
- The metadata JSON exposes derived metrics such as `energy_per_query_kwh`, `energy_per_hit_kwh`, per-phase wall times, and a `telemetry_overhead_within_sla` flag to ensure overhead stays within the 5% SLA.

## Quality Metrics for TM Predictions
- Generate CSV predictions via `tm-retrieval experiments run ...` (each row includes `seed`, `input_source`, `reference_target`, `matched_target`, and more).
- Install the `[metrics]` extra, then run `python scripts/report_tm_metrics.py --predictions outputs/pensieve_baseline.csv`.
- The script groups by `(seed, input_source)` and only evaluates the top hit per query, reporting COMET, BERTScore, chrF, and METEOR scores alongside the sample count.
- Use `--device` (`cpu`/`cuda`) and `--batch-size` to accelerate COMET/BERTScore runs; chrF and METEOR always run on CPU.
- Point `--predictions` to individual CSV files or a directory—the tool recursively evaluates every `.csv` it finds (ideal when passing `outputs/` with nested experiment folders).
- A concise console table is printed and a JSON summary is stored under `outputs/metrics/<run>_<timestamp>.json` for downstream dashboards.

## Testing & QA
Run the automated gates plus two smoke tests before shipping a card:
```bash
pytest
ruff check .
black --check .
isort --check-only .
```
- CLI smoke test: `tm-retrieval search configs/sample_experiment.yaml "Hello world"` to confirm the Typer entrypoint and semantic fallback behaviour.
- Docker smoke test: `docker compose up -d weaviate ui`, validate http://localhost:8501, then `docker compose down`.
- Stop background services (`docker compose down`) when idle to release ports and memory.

## Okapi subset significance testing

Run
`python scripts/okapi_query_subset_metrics.py --missing-policy intersection --bootstrap-samples 2000 --baseline pensieve_baseline_seed11`
to materialise per-query aligned tables and paired statistical tests for all non-BM25 models.
By default the full anchored suite executes (Okapi/Pensieve and BM25 anchors) and writes under
`outputs/evaluations/okapi_query_subset/<anchor>/`. See `docs/statistical_testing.md` for options
(missing-query policy, latency log-transform, selecting a single anchor) and how to interpret the JSON/Markdown reports.
