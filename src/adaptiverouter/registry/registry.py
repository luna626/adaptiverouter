"""Model registry storing candidate pool metadata and operational priors."""

from __future__ import annotations

from collections.abc import Sequence

from adaptiverouter.registry.priors import PriorsProvider, StaticRegistryPriors
from adaptiverouter.types import ModelPrior, ModelSpec, ModelTier


class ModelRegistry:
    """Manages the heterogeneous model pool and delegates prior lookups."""

    def __init__(
        self,
        models: Sequence[ModelSpec],
        priors: PriorsProvider | None = None,
    ) -> None:
        if not models:
            raise ValueError("ModelRegistry requires at least one ModelSpec.")
        self._models: dict[str, ModelSpec] = {}
        for spec in models:
            if spec.id in self._models:
                raise ValueError(f"Duplicate model id in registry: {spec.id}")
            self._models[spec.id] = spec
        self._order: list[str] = [m.id for m in models]
        self._priors: PriorsProvider = priors or StaticRegistryPriors(models)

    @property
    def priors(self) -> PriorsProvider:
        return self._priors

    @property
    def model_ids(self) -> list[str]:
        return list(self._order)

    def __len__(self) -> int:
        return len(self._models)

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._models

    def get(self, model_id: str) -> ModelSpec:
        if model_id not in self._models:
            raise KeyError(f"Unknown model_id: {model_id}. Available: {self._order}")
        return self._models[model_id]

    def list_models(self, tier: ModelTier | None = None) -> list[ModelSpec]:
        specs = [self._models[mid] for mid in self._order]
        if tier is not None:
            specs = [s for s in specs if s.tier == tier]
        return specs

    def get_prior(self, model_id: str) -> ModelPrior:
        return self._priors.get_prior(model_id)

    def get_all_priors(self, model_ids: Sequence[str] | None = None) -> dict[str, ModelPrior]:
        return self._priors.get_all_priors(model_ids or self._order)

    def estimate_cost_usd(
        self,
        model_id: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        return self.get(model_id).estimate_cost_usd(prompt_tokens, completion_tokens)
