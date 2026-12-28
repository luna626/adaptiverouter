"""Pre-inference query scorer protocol and ranking diagnostic metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class QueryScorer(Protocol):
    """Predicts coarse-grained per-model quality scores in [0, 1] from query text alone."""

    def score(self, query: str, model_ids: Sequence[str]) -> dict[str, float]:
        """Return predicted quality scores keyed by model_id in [0, 1]."""
        ...


@dataclass(frozen=True)
class ScorerEvaluationReport:
    """Coarse-screening diagnostics matching Section 4.3 (Top-1-Hit, Top-3-Hit, Top-3-Agree)."""

    num_samples: int
    top1_hit: float
    top3_hit: float
    top3_agree: float
    rmse: float


def evaluate_scorer_predictions(
    predicted: Sequence[dict[str, float]],
    ground_truth: Sequence[dict[str, float]],
    model_ids: Sequence[str],
    *,
    k: int = 3,
) -> ScorerEvaluationReport:
    """Compute Top-1-Hit, Top-k-Hit, Top-k-Agree, and RMSE over a set of queries.

    - Top-1-Hit: fraction of queries where the ground-truth best model is ranked #1.
    - Top-k-Hit: fraction of queries where the ground-truth best model appears in predicted top-k.
    - Top-k-Agree: mean Jaccard/overlap fraction |pred_top_k ∩ gt_top_k| / min(k, N).
    """
    if len(predicted) != len(ground_truth) or not predicted:
        raise ValueError("predicted and ground_truth must be non-empty and of equal length.")

    eff_k = min(k, len(model_ids))
    top1_hits = 0.0
    topk_hits = 0.0
    topk_agrees = 0.0
    sq_errors: list[float] = []

    for pred_map, gt_map in zip(predicted, ground_truth, strict=True):
        pred_ranked = sorted(model_ids, key=lambda m: pred_map.get(m, 0.0), reverse=True)
        gt_ranked = sorted(model_ids, key=lambda m: gt_map.get(m, 0.0), reverse=True)

        # Handle ties in ground-truth best model fairly.
        best_gt_score = gt_map[gt_ranked[0]]
        best_gt_models = {m for m in model_ids if gt_map[m] >= best_gt_score - 1e-9}

        if pred_ranked[0] in best_gt_models:
            top1_hits += 1.0
        if any(m in best_gt_models for m in pred_ranked[:eff_k]):
            topk_hits += 1.0

        pred_set = set(pred_ranked[:eff_k])
        gt_set = set(gt_ranked[:eff_k])
        topk_agrees += len(pred_set & gt_set) / float(eff_k)

        for m in model_ids:
            sq_errors.append((pred_map.get(m, 0.0) - gt_map.get(m, 0.0)) ** 2)

    n = float(len(predicted))
    return ScorerEvaluationReport(
        num_samples=len(predicted),
        top1_hit=top1_hits / n,
        top3_hit=topk_hits / n,
        top3_agree=topk_agrees / n,
        rmse=float(np.sqrt(np.mean(sq_errors))),
    )
