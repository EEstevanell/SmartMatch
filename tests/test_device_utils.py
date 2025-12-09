from types import SimpleNamespace

import logging

from tm_retrieval.utils import device as device_utils


def _torch_stub(cuda_available: bool, mps_available: bool) -> SimpleNamespace:
    cuda = SimpleNamespace(is_available=lambda: cuda_available)
    mps_backend = SimpleNamespace(
        is_available=lambda: mps_available,
        is_built=lambda: mps_available,
    )
    backends = SimpleNamespace(mps=mps_backend)
    return SimpleNamespace(cuda=cuda, backends=backends)


def test_resolve_device_auto_prefers_cuda(monkeypatch) -> None:
    monkeypatch.setattr(device_utils, "torch", _torch_stub(cuda_available=True, mps_available=True))
    logger = logging.getLogger("test.resolve.cuda")
    assert device_utils.resolve_device("auto", logger=logger) == "cuda"


def test_resolve_device_auto_falls_back_to_mps(monkeypatch) -> None:
    monkeypatch.setattr(device_utils, "torch", _torch_stub(cuda_available=False, mps_available=True))
    assert device_utils.resolve_device("auto") == "mps"


def test_resolve_device_handles_unavailable_request(monkeypatch) -> None:
    monkeypatch.setattr(device_utils, "torch", _torch_stub(cuda_available=False, mps_available=False))
    assert device_utils.resolve_device("cuda") == "cpu"
