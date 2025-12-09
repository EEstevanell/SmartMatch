"""Metric adapter functions for evaluating TM predictions."""

from __future__ import annotations

import gc
import logging
import os
from functools import lru_cache
from typing import Iterable, List, Sequence, Tuple

import torch

from .data import MetricSample

logger = logging.getLogger(__name__)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_DEFAULT_COMET_MODELS = ("Unbabel/wmt22-comet-da", "Unbabel/XCOMET-XL")
_COMET_MODEL_ENV = "TM_COMET_MODEL"


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    return bool(backend.is_available())


def clear_model_cache() -> None:
    """Release cached metric models and free accelerator memory."""

    try:
        _load_comet_model.cache_clear()
    except Exception:  # pragma: no cover - defensive guard
        logger.debug("Failed to clear COMET model cache", exc_info=True)

    gc.collect()

    if torch.cuda.is_available():  # pragma: no cover - depends on hardware
        torch.cuda.empty_cache()

    mps = getattr(torch, "mps", None)
    if mps and hasattr(mps, "empty_cache"):  # pragma: no cover - depends on hardware
        try:
            mps.empty_cache()
        except Exception:
            logger.debug("Failed to clear MPS cache", exc_info=True)


@lru_cache(maxsize=1)
def _load_comet_model():
    from comet import download_model, load_from_checkpoint

    model_candidates: Tuple[str, ...]
    override = os.environ.get(_COMET_MODEL_ENV)
    if override:
        model_candidates = (override,)
    else:
        model_candidates = _DEFAULT_COMET_MODELS

    last_error: Exception | None = None
    for model_name in model_candidates:
        try:
            model_path = download_model(model_name)
        except Exception as exc:  # pragma: no cover - network/compatibility issue
            last_error = exc
            logger.warning("Failed to download COMET model %s: %s", model_name, exc)
            continue
        logger.info("Loaded COMET model %s", model_name)
        return load_from_checkpoint(model_path)

    raise RuntimeError(
        "Unable to download a supported COMET model. "
        "Set TM_COMET_MODEL to a valid checkpoint from https://github.com/Unbabel/COMET"
    ) from last_error


def _extract_comet_scores(result: object) -> Tuple[List[float], float]:
    candidates: Iterable[float]
    system_average: float | None = None

    if isinstance(result, dict):
        for key in ("segment_scores", "segments", "scores"):
            if key in result:
                candidates = result[key]
                break
        else:  # pragma: no cover - defensive guard
            raise ValueError("COMET prediction result missing segment scores")
        if "system_score" in result:
            system_average = float(result["system_score"])
    else:  # pragma: no branch - attribute fallback
        for key in ("segment_scores", "scores"):
            if hasattr(result, key):
                candidates = getattr(result, key)
                break
        else:  # pragma: no cover - defensive guard
            raise ValueError("COMET prediction result missing segment scores")
        if hasattr(result, "system_score"):
            system_average = float(result.system_score)

    scores = [float(score) for score in candidates]
    average = system_average if system_average is not None else _mean(scores)
    return scores, average


def _resolve_comet_num_workers(gpus: int, override: int | None = None) -> int | None:
    if override is not None:
        return override

    if _mps_available():
        return max(1, 2 * gpus) if gpus > 0 else 1

    return None


def score_comet(
    samples: Sequence[MetricSample],
    device: str = "cpu",
    batch_size: int = 8,
    num_workers: int | None = None,
    progress_bar: bool = True,
) -> Tuple[List[float], float]:
    if not samples:
        return [], 0.0

    model = _load_comet_model()
    normalized_device = device.lower()
    use_cuda = normalized_device == "cuda"
    use_mps = normalized_device == "mps"

    gpus = 0
    accelerator = "auto"
    if use_cuda:
        if _cuda_available():
            gpus = 1
            accelerator = "gpu"
        else:
            logger.warning("Requested CUDA device but CUDA is unavailable; falling back to CPU.")
    elif use_mps:
        if _mps_available():
            gpus = 1
            accelerator = "mps"
        else:
            logger.warning("Requested MPS device but Metal is unavailable; falling back to CPU.")

    worker_count = _resolve_comet_num_workers(gpus, num_workers)
    predict_kwargs: dict[str, object] = {}
    if worker_count is not None:
        predict_kwargs["num_workers"] = worker_count

    data = [sample.to_mapping() for sample in samples]
    predictions = model.predict(
        data,
        batch_size=batch_size,
        gpus=gpus,
        accelerator=accelerator,
        progress_bar=progress_bar,
        **predict_kwargs,
    )
    scores, average = _extract_comet_scores(predictions)
    return scores, average


def score_bertscore(
    samples: Sequence[MetricSample],
    device: str = "cpu",
    batch_size: int = 32,
) -> Tuple[List[float], float]:
    if not samples:
        return [], 0.0

    from bert_score import score as bert_score

    candidates = [sample.translation for sample in samples]
    references = [sample.reference for sample in samples]
    _, _, f1 = bert_score(
        candidates,
        references,
        model_type="microsoft/deberta-xlarge-mnli",
        device=device,
        batch_size=batch_size,
    )
    scores = [float(value) for value in f1.tolist()]
    return scores, _mean(scores)


def score_chrf(samples: Sequence[MetricSample]) -> Tuple[List[float], float]:
    if not samples:
        return [], 0.0

    from sacrebleu.metrics import CHRF

    metric = CHRF(word_order=2)
    scores = [
        float(metric.sentence_score(sample.translation, [sample.reference]).score) / 100.0
        for sample in samples
    ]
    return scores, _mean(scores)


def _ensure_nltk_resource(resource: str) -> None:
    import nltk

    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource.split("/")[-1], quiet=True)


def _ensure_meteor_dependencies() -> None:
    _ensure_nltk_resource("corpora/wordnet")
    _ensure_nltk_resource("corpora/omw-1.4")


def score_meteor(samples: Sequence[MetricSample]) -> Tuple[List[float], float]:
    if not samples:
        return [], 0.0

    _ensure_meteor_dependencies()
    from nltk.translate.meteor_score import meteor_score
    from nltk.tokenize import wordpunct_tokenize

    def _tokenize(text: str) -> List[str]:
        # NLTK 3.9+ expects pre-tokenized inputs for METEOR.
        return [token for token in wordpunct_tokenize(text) if token]

    scores = [
        float(meteor_score([_tokenize(sample.reference)], _tokenize(sample.translation)))
        for sample in samples
    ]
    return scores, _mean(scores)
