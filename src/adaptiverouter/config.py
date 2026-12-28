"""YAML and environment-driven configuration loading."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from adaptiverouter.types import ModelSpec


class ProviderConfig(BaseModel):
    name: str = "nvidia_nim"
    base_url: str = "https://integrate.api.nvidia.com/v1"
    api_key_env: str = "NVIDIA_API_KEY"
    rpm_limit: int = Field(default=36, ge=1)
    max_concurrency: int = Field(default=4, ge=1)
    timeout_s: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=4, ge=0)


class BaselinesConfig(BaseModel):
    cheap_model_id: str = "llama-3.2-3b"
    strong_model_id: str = "llama-3.3-70b"
    aggregator_model_id: str = "llama-3.3-70b"
    sparse_judge_model_id: str = "llama-3.1-8b"


class ModelsFileConfig(BaseModel):
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    models: list[ModelSpec]
    baselines: BaselinesConfig = Field(default_factory=BaselinesConfig)


class RouterEngineConfig(BaseModel):
    max_layers: int = Field(default=3, ge=1)
    top_k_per_layer: list[int] = Field(default_factory=lambda: [3, 2, 2])
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    aggregator_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    run_final_aggregator: bool = True
    bypass_aggregator_on_layer1_single_winner: bool = False
    bypass_aggregator_on_unanimous_consensus: bool = False
    # Quorum & straggler cutoff settings (disabled when quorum_k is None or <= 0).
    quorum_k: int | None = None
    quorum_wait_ms: float | None = Field(default=None, ge=0.0)
    straggler_grace_ms: float = Field(default=4000.0, ge=0.0)
    straggler_grace_multiplier: float = Field(default=2.0, ge=0.5)
    consensus_grace_ms: float = Field(default=500.0, ge=0.0)
    # Dynamic Layer-1 fast-path for low-complexity queries.
    enable_easy_fast_path: bool = False
    fast_path_min_score: float = Field(default=0.82, ge=0.0, le=1.0)
    fast_path_max_gap_to_best: float = Field(default=0.08, ge=0.0, le=1.0)
    fast_path_max_complexity: float = Field(default=0.35, ge=0.0, le=1.0)
    # Live posterior quality feedback into PriorsProvider (from peer/consensus signals, never raw 1.0 self).
    update_posterior_quality_priors: bool = True

    def top_k_for_layer(self, layer_index: int) -> int:
        """Return active model count for 1-indexed layer_index."""
        idx = min(max(layer_index - 1, 0), len(self.top_k_per_layer) - 1)
        return self.top_k_per_layer[idx]


class ScorerConfig(BaseModel):
    backend: str = "tfidf"
    artifact_path: str = "artifacts/scorer_tfidf.json"
    model_name: str = "microsoft/mdeberta-v3-base"
    embedding_dim: int = Field(default=64, ge=8)
    alpha_sample_sample: float = Field(default=0.2, ge=0.0)
    num_clusters: int = Field(default=6, ge=2)


class JudgesConfig(BaseModel):
    enable_self_assessment: bool = True
    enable_cross_assessment: bool = True
    normalization: str = "minmax"
    prior_weight: float = Field(default=1.0, ge=0.0)
    self_weight: float = Field(default=1.0, ge=0.0)
    cross_weight: float = Field(default=1.0, ge=0.0)
    cross_judge_count: int = Field(default=1, ge=1)
    enable_saturation_dampening: bool = True
    saturation_dampening_factor: float = Field(default=0.15, ge=0.0, le=1.0)
    saturated_score_cap: float = Field(default=0.88, ge=0.5, le=1.0)


class RankingConfig(BaseModel):
    strategy: str = "lexicographic"
    score_band_epsilon: float = Field(default=0.03, ge=0.0)
    weight_quality: float = Field(default=1.0, ge=0.0)
    weight_cost: float = Field(default=0.25, ge=0.0)
    weight_latency: float = Field(default=0.15, ge=0.0)
    weight_reliability: float = Field(default=0.25, ge=0.0)
    use_p95_latency: bool = True


class StoppingConfig(BaseModel):
    policy: str = "score_threshold"
    score_threshold: float = Field(default=0.86, ge=0.0, le=1.0)
    min_agreement: float = Field(default=0.65, ge=0.0, le=1.0)
    unanimous_min_score: float = Field(default=0.78, ge=0.0, le=1.0)
    single_model_threshold: float = Field(default=0.82, ge=0.0, le=1.0)
    min_layers: int = Field(default=1, ge=1)
    max_cost_usd: float = Field(default=0.02, gt=0.0)
    max_latency_ms: float = Field(default=15000.0, gt=0.0)
    convergence_delta: float = Field(default=0.015, ge=0.0)


class RouterFileConfig(BaseModel):
    router: RouterEngineConfig = Field(default_factory=RouterEngineConfig)
    scorer: ScorerConfig = Field(default_factory=ScorerConfig)
    judges: JudgesConfig = Field(default_factory=JudgesConfig)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    stopping: StoppingConfig = Field(default_factory=StoppingConfig)


class AppConfig(BaseModel):
    provider: ProviderConfig
    models: list[ModelSpec]
    baselines: BaselinesConfig
    router: RouterEngineConfig
    scorer: ScorerConfig
    judges: JudgesConfig
    ranking: RankingConfig
    stopping: StoppingConfig


def load_app_config(
    models_path: str | Path = "configs/models.yaml",
    router_path: str | Path = "configs/router.yaml",
    env_file: str | Path | None = ".env",
) -> AppConfig:
    """Load model registry and router configuration with optional .env overrides."""
    if env_file is not None and Path(env_file).exists():
        load_dotenv(env_file, override=False)

    models_raw = yaml.safe_load(Path(models_path).read_text(encoding="utf-8"))
    router_raw = yaml.safe_load(Path(router_path).read_text(encoding="utf-8"))

    models_cfg = ModelsFileConfig.model_validate(models_raw)
    router_cfg = RouterFileConfig.model_validate(router_raw)

    # Apply environment overrides for provider settings when present.
    provider = models_cfg.provider.model_copy()
    if base_url := os.getenv("NVIDIA_BASE_URL"):
        provider.base_url = base_url
    if rpm := os.getenv("ADAPTIVEROUTER_RPM_LIMIT"):
        provider.rpm_limit = int(rpm)
    if conc := os.getenv("ADAPTIVEROUTER_MAX_CONCURRENCY"):
        provider.max_concurrency = int(conc)
    if timeout := os.getenv("ADAPTIVEROUTER_TIMEOUT_S"):
        provider.timeout_s = float(timeout)

    return AppConfig(
        provider=provider,
        models=models_cfg.models,
        baselines=models_cfg.baselines,
        router=router_cfg.router,
        scorer=router_cfg.scorer,
        judges=router_cfg.judges,
        ranking=router_cfg.ranking,
        stopping=router_cfg.stopping,
    )
