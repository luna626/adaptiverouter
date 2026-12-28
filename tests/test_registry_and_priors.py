"""Tests for ModelRegistry and decoupled PriorsProvider implementations."""

from __future__ import annotations

import pytest

from adaptiverouter.config import load_app_config
from adaptiverouter.registry import (
    ModelRegistry,
    PriorsProvider,
    StaticRegistryPriors,
    TelemetryEMAPriors,
)
from adaptiverouter.types import ModelPrior, ModelTier


def test_registry_loads_and_computes_cost() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)

    assert len(reg) == 6
    assert "inkling-2-mini" in reg
    assert len(reg.list_models(tier=ModelTier.SMALL)) == 2
    assert len(reg.list_models(tier=ModelTier.MID)) == 2
    assert len(reg.list_models(tier=ModelTier.STRONG)) == 2

    # 1M input + 1M output on nemotron-3.5-super-120b = 0.60 + 1.20 = $1.80
    cost = reg.estimate_cost_usd("nemotron-3.5-super-120b", 1_000_000, 1_000_000)
    assert cost == pytest.approx(1.80, rel=1e-6)


def test_telemetry_ema_priors_adapt_smoothly() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    ema = TelemetryEMAPriors(cfg.models, latency_alpha=0.5, quality_alpha=0.5)
    assert isinstance(ema, PriorsProvider)

    before = ema.get_prior("inkling-2-mini")
    ema.observe("inkling-2-mini", latency_ms=200.0, quality_score=0.90)
    after = ema.get_prior("inkling-2-mini")

    assert after.observations == 1
    assert after.latency_prior_ms == pytest.approx(0.5 * before.latency_prior_ms + 100.0)
    assert after.quality_prior == pytest.approx(0.5 * before.quality_prior + 0.45)


def test_custom_priors_provider_decoupling() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)

    class CustomLatencyOverridePriors(StaticRegistryPriors):
        def get_prior(self, model_id: str) -> ModelPrior:
            base = super().get_prior(model_id)
            return base.model_copy(update={"latency_prior_ms": 123.0})

    reg = ModelRegistry(cfg.models, priors=CustomLatencyOverridePriors(cfg.models))
    assert reg.get_prior("qwen4-35b-a3b").latency_prior_ms == 123.0
