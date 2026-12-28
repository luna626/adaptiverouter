"""Multi-objective model ranking protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from adaptiverouter.types import ModelPrior


@dataclass(frozen=True)
class RankedModel:
    model_id: str
    quality_score: float
    utility: float
    output_cost_per_1m: float
    input_cost_per_1m: float
    latency_prior_ms: float


@runtime_checkable
class ModelRanker(Protocol):
    """Ranks candidate models by balancing quality score, token cost, and latency."""

    def rank_detailed(
        self,
        scores: dict[str, float],
        priors: dict[str, ModelPrior],
    ) -> list[RankedModel]:
        """Return all candidates ordered from highest to lowest selection priority."""
        ...

    def select(
        self,
        scores: dict[str, float],
        priors: dict[str, ModelPrior],
        top_k: int,
    ) -> list[str]:
        """Return top_k model_ids to activate in the current layer."""
        ...
