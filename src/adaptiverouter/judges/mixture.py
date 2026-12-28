"""Posterior score refinement via Mixture of Judges (self + cross-assessment).

Implements Section 3.3 (Equations 14–17):
    s_2 = U(s_1, s_1^self)
    s_l = U(s_1, s_{l-1}^self, s_{l-2}^cross)   for l > 2
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from adaptiverouter.config import JudgesConfig
from adaptiverouter.types import ProposerOutput


@runtime_checkable
class ScoreRefiner(Protocol):
    """Refines per-model candidate scores using posterior evidence from prior layers."""

    def refine(
        self,
        *,
        prior_scores: dict[str, float],
        current_scores: dict[str, float],
        layer_outputs: Sequence[ProposerOutput],
        prev_layer_outputs: Sequence[ProposerOutput] | None,
        layer_index: int,
    ) -> dict[str, float]:
        """Compute updated model score vector in [0, 1] after completing layer_index."""
        ...


def _normalize_signal(
    values: dict[str, float],
    mode: str,
) -> dict[str, float]:
    """Normalize a sparse signal map over observed model_ids into [0, 1]."""
    if not values:
        return {}
    clamped = {k: max(0.0, min(1.0, float(v))) for k, v in values.items()}
    if mode == "clip" or len(clamped) < 2:
        return clamped

    arr = np.asarray(list(clamped.values()), dtype=np.float64)
    if mode == "minmax":
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if hi - lo < 0.05:
            return clamped
        # Blend normalized rank contrast with absolute scale so early stopping
        # preserves calibration while still amplifying score gaps.
        out: dict[str, float] = {}
        for k, v in clamped.items():
            mm = (v - lo) / (hi - lo)
            out[k] = 0.5 * v + 0.5 * mm
        return out

    if mode == "zscore_sigmoid":
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std < 1e-6:
            return clamped
        return {
            k: float(1.0 / (1.0 + np.exp(-((v - mean) / std))))
            for k, v in clamped.items()
        }

    raise ValueError(f"Unsupported judge normalization mode: {mode}")


class MixtureOfJudges:
    """Combines query-scorer priors with self-assessment and selective cross-assessment."""

    def __init__(self, config: JudgesConfig | None = None) -> None:
        self.config = config or JudgesConfig()

    def select_cross_judge_ids(
        self,
        selected_models: Sequence[str],
        scores: dict[str, float],
    ) -> set[str]:
        """Select only the highest-scoring active model(s) to perform cross-assessment."""
        if not self.config.enable_cross_assessment or not selected_models:
            return set()
        ranked = sorted(selected_models, key=lambda m: scores.get(m, 0.0), reverse=True)
        return set(ranked[: self.config.cross_judge_count])

    def refine(
        self,
        *,
        prior_scores: dict[str, float],
        current_scores: dict[str, float],
        layer_outputs: Sequence[ProposerOutput],
        prev_layer_outputs: Sequence[ProposerOutput] | None,
        layer_index: int,
    ) -> dict[str, float]:
        """Refine scores using prior s_1, layer self-assessments, and cross-assessments."""
        self_raw: dict[str, float] = {}
        if self.config.enable_self_assessment:
            for out in layer_outputs:
                if out.self_score is not None:
                    self_raw[out.model_id] = out.self_score

        # Cross-assessment: extract peer_scores targeting prev_layer_outputs
        # from the highest-scoring judge(s) in layer_outputs (Section 3.3, Eq. 15).
        cross_raw: dict[str, float] = {}
        if (
            self.config.enable_cross_assessment
            and prev_layer_outputs
            and layer_index >= 2
        ):
            judges_with_peers = [
                out
                for out in layer_outputs
                if len(out.peer_scores) >= len(prev_layer_outputs)
            ]
            # Order by current score so the strongest model acts as primary cross-judge.
            judges_with_peers.sort(
                key=lambda o: current_scores.get(o.model_id, 0.0),
                reverse=True,
            )
            active_judges = judges_with_peers[: self.config.cross_judge_count]
            if active_judges:
                for idx, prev_out in enumerate(prev_layer_outputs):
                    vals = [j.peer_scores[idx] for j in active_judges]
                    cross_raw[prev_out.model_id] = float(np.mean(vals))

        prior_norm = _normalize_signal(prior_scores, "clip")

        # Saturation dampening: when live LLMs all emit saturated self_score (~0.95–1.00)
        # with near-zero variance, self-assessment carries no discriminative signal and
        # would otherwise artificially inflate posterior confidence above stopping thresholds.
        eff_self_weight = self.config.self_weight
        self_for_norm = dict(self_raw)
        if self.config.enable_saturation_dampening and self_for_norm:
            vals = np.asarray(list(self_for_norm.values()), dtype=np.float64)
            spread = float(np.max(vals) - np.min(vals)) if len(vals) >= 2 else 0.0
            mean_val = float(np.mean(vals))
            if len(vals) >= 2 and (
                (mean_val >= 0.94 and spread < 0.05)
                or (mean_val >= 0.85 and spread < 0.03)
            ):
                eff_self_weight = self.config.self_weight * self.config.saturation_dampening_factor
                # Shrink saturated scores gently toward a conservative ceiling.
                self_for_norm = {
                    k: min(v, self.config.saturated_score_cap)
                    for k, v in self_for_norm.items()
                }
            elif len(vals) == 1 and mean_val >= 0.99:
                self_for_norm = {
                    k: min(v, self.config.saturated_score_cap)
                    for k, v in self_for_norm.items()
                }

        self_norm = _normalize_signal(self_for_norm, self.config.normalization)
        cross_norm = _normalize_signal(cross_raw, self.config.normalization)

        refined: dict[str, float] = {}
        for mid in prior_scores:
            weighted_sum = 0.0
            total_weight = 0.0

            if self.config.prior_weight > 0.0:
                weighted_sum += self.config.prior_weight * prior_norm[mid]
                total_weight += self.config.prior_weight

            if mid in self_norm and eff_self_weight > 0.0:
                weighted_sum += eff_self_weight * self_norm[mid]
                total_weight += eff_self_weight

            if mid in cross_norm and self.config.cross_weight > 0.0:
                weighted_sum += self.config.cross_weight * cross_norm[mid]
                total_weight += self.config.cross_weight

            if total_weight > 0.0:
                refined[mid] = round(max(0.0, min(1.0, weighted_sum / total_weight)), 6)
            else:
                refined[mid] = current_scores.get(mid, prior_scores[mid])

        return refined
