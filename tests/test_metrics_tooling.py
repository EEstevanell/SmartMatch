import csv
import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from scripts import evaluate_predictions, report_tm_metrics
from tm_retrieval.metrics import devices as device_utils
from tm_retrieval.metrics.data import MetricSample, load_top_matches


def _make_sample(index: int) -> MetricSample:
    return MetricSample(
        seed=str(index),
        source="src",
        translation=f"t{index}",
        reference="ref",
        tm_source=f"tm{index}",
    )


def test_load_top_matches_selects_first_row_and_warns(tmp_path, caplog):
    csv_path = tmp_path / "predictions.csv"
    csv_path.write_text(
        "seed,input_source,reference_target,matched_source,matched_target\n"
        "1,Hello world,Bonjour le monde,Salut source,Salut\n"
        "1,Hello world,Bonjour le monde,Coucou source,Coucou\n"
        "2,Bye,,Adios source,Adios\n"
        "2,Bye,Au revoir,Ciao source,Ciao\n"
    )

    caplog.set_level("WARNING")
    samples = load_top_matches(csv_path)

    assert [sample.translation for sample in samples] == ["Salut", "Ciao"]
    assert "Dropped 1 incomplete rows" in caplog.text


def test_report_tm_metrics_cli_calls_metrics_and_writes_summary(monkeypatch, tmp_path):
    predictions = tmp_path / "pred.csv"
    predictions.write_text("seed,input_source,reference_target,matched_source,matched_target\n")

    sample = MetricSample(seed="1", source="hello", translation="hola", reference="bonjour", tm_source="tm")

    def fake_loader(path: Path):
        assert Path(path) == predictions
        return [sample]

    monkeypatch.setattr(report_tm_metrics, "load_top_matches", fake_loader)

    called = {}

    def fake_metric(name: str, expected_kwargs=None):
        expected_kwargs = expected_kwargs or {}

        def _inner(samples, **kwargs):
            called[name] = {"samples": samples, "kwargs": kwargs}
            assert samples == [sample]
            for key, value in expected_kwargs.items():
                assert kwargs.get(key) == value
            return [0.42], 0.42

        return _inner

    monkeypatch.setattr(
        report_tm_metrics,
        "score_comet",
        fake_metric("comet", {"device": "cuda", "batch_size": 4}),
    )
    monkeypatch.setattr(
        report_tm_metrics,
        "score_bertscore",
        fake_metric("bertscore", {"device": "cuda", "batch_size": 4}),
    )
    monkeypatch.setattr(report_tm_metrics, "score_chrf", fake_metric("chrf"))
    monkeypatch.setattr(report_tm_metrics, "score_meteor", fake_metric("meteor"))
    monkeypatch.setattr(report_tm_metrics, "resolve_device", lambda value: ("cuda", False))

    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        report_tm_metrics.app,
        [
            "--predictions",
            str(predictions),
            "--name",
            "baseline",
            "--device",
            "cuda",
            "--batch-size",
            "4",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert {"comet", "bertscore", "chrf", "meteor"} == set(called)

    metrics_dir = Path("outputs") / "metrics"
    files = list(metrics_dir.glob("baseline_*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text())
    assert payload["name"] == "baseline"
    assert payload["num_samples"] == 1
    assert pytest.approx(payload["metrics"]["COMET"]["average"], rel=1e-6) == 0.42
    assert payload["metrics"]["METEOR"]["scores"] == [0.42]


def test_collect_prediction_files_accepts_directories(tmp_path):
    root = tmp_path / "runs"
    first_dir = root / "a"
    second_dir = root / "b"
    first_dir.mkdir(parents=True)
    second_dir.mkdir(parents=True)
    file_a = first_dir / "run_a.csv"
    file_b = second_dir / "nested" / "run_b.csv"
    file_b.parent.mkdir(parents=True)
    file_a.write_text("")
    file_b.write_text("")

    files = report_tm_metrics._collect_prediction_files([root])

    assert files == [file_a, file_b]


def test_parse_metric_keys_defaults_and_validates():
    assert evaluate_predictions._parse_metric_keys(None) == evaluate_predictions.DEFAULT_METRIC_KEYS

    parsed = evaluate_predictions._parse_metric_keys("chrf, meteor, chrf")
    assert parsed == ["chrf", "meteor"]

    with pytest.raises(typer.BadParameter):
        evaluate_predictions._parse_metric_keys("unknown")


def test_score_metric_in_batches_respects_query_window():
    samples = [_make_sample(i) for i in range(5)]
    spans = [(0, 2), (2, 1), (3, 2)]
    calls = []
    progress_updates = []

    def fake_scorer(chunk):
        calls.append([sample.translation for sample in chunk])
        scores = [float(sample.translation[1:]) for sample in chunk]
        return scores, 0.0

    def progress(metric_name, batch_index, total_batches, processed, total, batch_seconds, elapsed):
        progress_updates.append(
            (metric_name, batch_index, total_batches, processed, total, batch_seconds, elapsed)
        )

    scores = evaluate_predictions._score_metric_in_batches(
        fake_scorer,
        samples,
        spans,
        queries_per_batch=2,
        metric_name="COMET",
        progress_callback=progress,
    )

    assert scores == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert [len(call) for call in calls] == [3, 2]
    assert len(progress_updates) == 2
    assert progress_updates[0][:5] == ("COMET", 1, 2, 2, 3)
    assert progress_updates[1][:5] == ("COMET", 2, 2, 3, 3)


def test_restore_and_streaming_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    samples = [
        MetricSample(seed="1", source="q1", translation="t0", reference="ref1", tm_source="tm1"),
        MetricSample(seed="1", source="q1", translation="t1", reference="ref1", tm_source="tm1b"),
        MetricSample(seed="2", source="q2", translation="t2", reference="ref2", tm_source="tm2"),
    ]
    spans = [(0, 2), (2, 1)]
    detail_path = tmp_path / "details.csv"
    writer = evaluate_predictions._DetailWriter(detail_path, "COMET")
    writer.write_chunk(
        spans=[(0, 2)],
        samples=samples[:2],
        candidate_scores=[0.2, 0.5],
        chunk_duration=0.1,
    )
    writer.close()

    existing, processed = evaluate_predictions._restore_metric_progress(
        detail_path, samples, spans, evaluate_predictions.EVAL_RANKS
    )

    assert processed == 1
    assert existing is not None
    assert pytest.approx(existing.breakdowns[1].average, rel=1e-6) == 0.2

    def fake_scorer(chunk):
        scores = [float(sample.translation[1:]) for sample in chunk]
        return scores, 0.0

    writer = evaluate_predictions._DetailWriter(detail_path, "COMET")
    result = evaluate_predictions._score_metric_streaming(
        "demo",
        "comet",
        "COMET",
        fake_scorer,
        samples,
        spans,
        evaluate_predictions.EVAL_RANKS,
        query_batch_size=1,
        existing=existing,
        detail_writer=writer,
        checkpoint_size=1,
    )
    writer.close()

    assert evaluate_predictions._metric_progress_count(result, len(spans)) == len(spans)
    with detail_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3  # two candidates for first query, one for second
    assert rows[-1]["query_id"] == "2"


def test_build_candidate_matrix_caps_candidates():
    pool = evaluate_predictions.CandidatePool(
        seed="s",
        source="src",
        reference="ref",
        candidates=[_make_sample(i) for i in range(5)],
    )
    samples, spans = evaluate_predictions._build_candidate_matrix([pool], limit=2)

    assert len(samples) == 2
    assert spans == [(0, 2)]


def test_detail_writer_writes_candidate_rows(tmp_path):
    samples = [_make_sample(i) for i in range(3)]
    spans = [(0, 1), (1, 2)]
    writer = evaluate_predictions._DetailWriter(tmp_path / "details.csv", "COMET")

    writer.write_chunk(
        spans=[(0, 1)],
        samples=samples[:1],
        candidate_scores=[0.1],
        chunk_duration=0.2,
    )
    writer.write_chunk(
        spans=[(1, 2)],
        samples=samples[1:],
        candidate_scores=[0.2, 0.3],
        chunk_duration=0.2,
    )
    writer.close()

    with (tmp_path / "details.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["query_id"] == samples[0].seed
    assert rows[0]["tm_source"] == samples[0].tm_source
    assert len(rows) == 3
    assert rows[-1]["rank"] == "2"


def test_resolve_device_helper(monkeypatch):
    monkeypatch.setattr(device_utils, "_torch_cuda_is_available", lambda: True)
    monkeypatch.setattr(device_utils, "_torch_mps_is_available", lambda: True)
    resolved, auto = device_utils.resolve_device(None)
    assert resolved == "cuda"
    assert auto is True

    monkeypatch.setattr(device_utils, "_torch_cuda_is_available", lambda: False)
    resolved, auto = device_utils.resolve_device("auto")
    assert resolved == "mps"
    assert auto is True

    monkeypatch.setattr(device_utils, "_torch_mps_is_available", lambda: False)
    resolved, auto = device_utils.resolve_device("auto")
    assert resolved == "cpu"
    assert auto is True

    with pytest.raises(ValueError):
        device_utils.resolve_device("tpu")

    with pytest.raises(RuntimeError):
        device_utils.resolve_device("cuda")

    with pytest.raises(RuntimeError):
        device_utils.resolve_device("mps")


def test_evaluate_file_skips_when_summary_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name = "demo_run"
    summary_path = evaluate_predictions._summary_file_path(name)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text('{"name": "demo_run", "sample_size": 1}')

    called = False

    def fake_loader(path, max_rank=None):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(evaluate_predictions, "load_candidate_pools", fake_loader)

    result = evaluate_predictions._evaluate_file(
        path=tmp_path / "predictions.csv",
        name=name,
        metric_keys=["comet"],
        device="cpu",
        batch_size=1,
        query_batch_size=1,
        candidate_limit=None,
        details_dir=None,
        bertscore_batch_size=1,
    )

    assert result is None
    assert called is False


def test_collect_prediction_files_ignores_detail_directory(tmp_path, monkeypatch):
    detail_root = tmp_path / "outputs" / "evaluations" / "details"
    detail_root.mkdir(parents=True, exist_ok=True)
    detail_csv = detail_root / "run_detail.csv"
    detail_csv.write_text("")
    valid_csv = tmp_path / "outputs" / "bge" / "predictions.csv"
    valid_csv.parent.mkdir(parents=True, exist_ok=True)
    valid_csv.write_text("")

    files = evaluate_predictions._collect_prediction_files([tmp_path])

    assert valid_csv.resolve() in files
    assert detail_csv.resolve() not in files
