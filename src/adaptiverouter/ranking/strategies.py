"""Multi-objective model ranking strategies balancing quality, cost, and latency."""

from __future__ import annotations

import math

from adaptiverouter.config import RankingConfig
from adaptiverouter.ranking.base import RankedModel
from adaptiverouter.types import ModelPrior


class LexicographicRanker:
    """Priority-ordered ranker following Section 3.4:
        performance (within score_band_epsilon) > output token cost > input token cost > latency.

    Using score_band_epsilon lets cost and latency break near-ties cleanly without
    compromising quality when one model clearly leads.
    """

    def __init__(self, *, score_band_epsilon: float = 0.03) -> None:
        if score_band_epsilon < 0.0:
            raise ValueError("score_band_epsilon must be >= 0")
        self.score_band_epsilon = score_band_epsilon

    def rank_detailed(
        self,
        scores: dict[str, float],
        priors: dict[str, ModelPrior],
    ) -> list[RankedModel]:
        def sort_key(mid: str) -> tuple[float, float, float, float, float]:
            s = float(scores[mid])
            p = priors[mid]
            band = math.floor(s / self.score_band_epsilon) if self.score_band_epsilon > 0 else s
            return (
                -band,
                p.output_cost_per_1m,
                p.input_cost_per_1m,
                p.latency_prior_ms,
                -s,
            )

        ordered = sorted(scores.keys(), key=sort_key)
        return [
            RankedModel(
                model_id=mid,
                quality_score=float(scores[mid]),
                utility=float(scores[mid]),
                output_cost_per_1m=priors[mid].output_cost_per_1m,
                input_cost_per_1m=priors[mid].input_cost_per_1m,
                latency_prior_ms=priors[mid].latency_prior_ms,
            )
            for mid in ordered
        ]

    def select(
        self,
        scores: dict[str, float],
        priors: dict[str, ModelPrior],
        top_k: int,
    ) -> list[str]:
        ranked = self.rank_detailed(scores, priors)
        return [r.model_id for r in ranked[: max(1, top_k)]]


class WeightedUtilityRanker:
    """Continuous multi-objective utility ranker for smooth Pareto frontier tuning.

    Computes:
        U_i = w_q * s_i - w_c * norm(cost_i) - w_l * norm(lat_i) - w_r * (1 - reliability_i)
    where cost_i weights output token price (70%) and input token price (30%), and
    lat_i blends mean latency (40%) with p95 tail latency (60%) when use_p95_latency=True.
    """

    def __init__(
        self,
        *,
        weight_quality: float = 1.0,
        weight_cost: float = 0.25,
        weight_latency: float = 0.15,
        weight_reliability: float = 0.25,
        use_p95_latency: bool = True,
    ) -> None:
        self.weight_quality = weight_quality
        self.weight_cost = weight_cost
        self.weight_latency = weight_latency
        self.weight_reliability = weight_reliability
        self.use_p95_latency = use_p95_latency

    @staticmethod
    def _minmax_norm(vals: dict[str, float]) -> dict[str, float]:
        if not vals:
            return {}
        lo = min(vals.values())
        hi = max(vals.values())
        span = hi - lo
        if span <= 1e-12:
            return {k: 0.0 for k in vals}
        return {k: (v - lo) / span for k, v in vals.items()}

    def rank_detailed(
        self,
        scores: dict[str, float],
        priors: dict[str, ModelPrior],
    ) -> list[RankedModel]:
        blended_cost = {
            mid: 0.7 * priors[mid].output_cost_per_1m + 0.3 * priors[mid].input_cost_per_1m
            for mid in scores
        }
        latencies = {
            mid: (
                0.4 * priors[mid].latency_prior_ms + 0.6 * priors[mid].effective_p95_latency_ms
                if self.use_p95_latency
                else priors[mid].latency_prior_ms
            )
            for mid in scores
        }
        norm_cost = self._minmax_norm(blended_cost)
        norm_lat = self._minmax_norm(latencies)

        ranked: list[RankedModel] = []
        for mid, s in scores.items():
            p = priors[mid]
            unreliability = max(0.0, 1.0 - p.reliability_rate)
            utility = (
                self.weight_quality * float(s)
                - self.weight_cost * norm_cost[mid]
                - self.weight_latency * norm_lat[mid]
                - self.weight_reliability * unreliability
            )
            ranked.append(
                RankedModel(
                    model_id=mid,
                    quality_score=float(s),
                    utility=utility,
                    output_cost_per_1m=p.output_cost_per_1m,
                    input_cost_per_1m=p.input_cost_per_1m,
                    latency_prior_ms=latencies[mid],
                )
            )
        ranked.sort(
            key=lambda r: (
                -r.utility,
                r.output_cost_per_1m,
                r.input_cost_per_1m,
                r.latency_prior_ms,
            )
        )
        return ranked

    def select(
        self,
        scores: dict[str, float],
        priors: dict[str, ModelPrior],
        top_k: int,
    ) -> list[str]:
        ranked = self.rank_detailed(scores, priors)
        return [r.model_id for r in ranked[: max(1, top_k)]]


def build_ranker(config: RankingConfig) -> LexicographicRanker | WeightedUtilityRanker:
    """Factory creating a configured ModelRanker from RankingConfig."""
    if config.strategy == "lexicographic":
        return LexicographicRanker(score_band_epsilon=config.score_band_epsilon)
    if config.strategy == "weighted_utility":
        return WeightedUtilityRanker(
            weight_quality=config.weight_quality,
            weight_cost=config.weight_cost,
            weight_latency=config.weight_latency,
            weight_reliability=config.weight_reliability,
            use_p95_latency=config.use_p95_latency,
        )
    raise ValueError(f"Unknown ranking strategy: {config.strategy}")
