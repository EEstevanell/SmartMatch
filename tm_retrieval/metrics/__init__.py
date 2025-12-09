"""Utilities for evaluating Translation Memory predictions."""

from .data import CandidatePool, MetricSample, load_candidate_pools, load_top_matches
from .devices import resolve_device
from .scoring import clear_model_cache, score_bertscore, score_chrf, score_comet, score_meteor

__all__ = [
    "MetricSample",
    "CandidatePool",
    "load_top_matches",
    "load_candidate_pools",
    "clear_model_cache",
    "score_bertscore",
    "score_chrf",
    "score_comet",
    "score_meteor",
    "resolve_device",
]
