import pytest

from tm_retrieval.metrics.data import MetricSample
from tm_retrieval.metrics import scoring


class FakeCometModel:
    def __init__(self):
        self.calls = []

    def predict(self, data, **kwargs):
        self.calls.append(kwargs)
        return {"segment_scores": [0.5 for _ in data], "system_score": 0.5}


def _sample() -> MetricSample:
    return MetricSample(
        seed="1",
        source="hello",
        translation="hola",
        reference="bonjour",
        tm_source="tm",
    )


def test_score_comet_uses_mps_when_available(monkeypatch):
    fake_model = FakeCometModel()
    monkeypatch.setattr(scoring, "_load_comet_model", lambda: fake_model)
    monkeypatch.setattr(scoring, "_cuda_available", lambda: False)
    monkeypatch.setattr(scoring, "_mps_available", lambda: True)

    scores, average = scoring.score_comet([_sample()], device="mps", batch_size=4, num_workers=2)

    assert pytest.approx(average, rel=1e-6) == 0.5
    assert scores == [0.5]
    assert fake_model.calls == [
        {"batch_size": 4, "gpus": 1, "accelerator": "mps", "num_workers": 2}
    ]


def test_score_comet_falls_back_when_cuda_unavailable(monkeypatch, caplog):
    fake_model = FakeCometModel()
    monkeypatch.setattr(scoring, "_load_comet_model", lambda: fake_model)
    monkeypatch.setattr(scoring, "_cuda_available", lambda: False)
    monkeypatch.setattr(scoring, "_mps_available", lambda: False)

    caplog.set_level("WARNING")
    scores, average = scoring.score_comet([_sample()], device="cuda", batch_size=2)

    assert "falling back to CPU" in caplog.text
    assert fake_model.calls == [
        {"batch_size": 2, "gpus": 0, "accelerator": "auto"}
    ]
    assert pytest.approx(average, rel=1e-6) == 0.5
    assert scores == [0.5]
