"""High-level factory helpers wiring registry, client, scorer, judges, ranker, and stopping."""

from __future__ import annotations

import json
from pathlib import Path

from adaptiverouter.clients import LLMClient, MockLLMClient, OpenAICompatibleClient
from adaptiverouter.config import AppConfig
from adaptiverouter.engine import AdaptiveMoARouter
from adaptiverouter.judges import MixtureOfJudges, ScoreRefiner
from adaptiverouter.ranking import ModelRanker, build_ranker
from adaptiverouter.registry import (
    AdaptiveTelemetryPriors,
    ModelRegistry,
    PriorsProvider,
    TelemetryEMAPriors,
)
from adaptiverouter.scoring import (
    PriorFallbackScorer,
    QueryScorer,
    TfidfBiEncoderScorer,
    TransformerBiEncoderScorer,
)
from adaptiverouter.stopping import EarlyStoppingPolicy, build_stopping_policy
from adaptiverouter.training import (
    build_synthetic_calibration_dataset,
    train_tfidf_scorer,
)


def build_registry(
    config: AppConfig,
    *,
    use_ema_telemetry: bool = False,
    use_adaptive_telemetry: bool = False,
    telemetry_path: str | Path | None = None,
    priors: PriorsProvider | None = None,
) -> ModelRegistry:
    resolved_priors = priors
    if resolved_priors is None:
        if use_adaptive_telemetry:
            if telemetry_path is not None and Path(telemetry_path).exists():
                resolved_priors = AdaptiveTelemetryPriors.load(telemetry_path, config.models)
            else:
                resolved_priors = AdaptiveTelemetryPriors(config.models)
        elif use_ema_telemetry:
            resolved_priors = TelemetryEMAPriors(config.models)
    return ModelRegistry(config.models, priors=resolved_priors)


def build_client(
    config: AppConfig,
    registry: ModelRegistry,
    *,
    mode: str = "mock",
    seed: int = 42,
) -> LLMClient:
    if mode == "mock":
        return MockLLMClient(registry, seed=seed)
    if mode == "live":
        return OpenAICompatibleClient(registry, config.provider)
    raise ValueError(f"Unsupported mode '{mode}'. Choose 'mock' or 'live'.")


def load_or_train_scorer(
    config: AppConfig,
    registry: ModelRegistry,
    *,
    calibration_path: str | Path = "data/calibration_queries.jsonl",
    allow_auto_calibrate: bool = True,
) -> QueryScorer:
    """Load a persisted query scorer or auto-calibrate the fast local TF-IDF bi-encoder."""
    artifact = Path(config.scorer.artifact_path)

    if config.scorer.backend == "transformer":
        if artifact.exists():
            return TransformerBiEncoderScorer.load_pretrained(artifact)
        raise FileNotFoundError(
            f"Transformer scorer checkpoint not found at {artifact}. "
            "Train and export it via scripts/train_scorer_kaggle.py or switch backend to 'tfidf'."
        )

    if config.scorer.backend == "tfidf":
        if artifact.exists():
            return TfidfBiEncoderScorer.load(artifact)
        cal_file = Path(calibration_path)
        if allow_auto_calibrate and cal_file.exists():
            rows = [
                json.loads(line)
                for line in cal_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            tuples = [
                (str(r["query"]), str(r.get("domain", "general")), float(r.get("difficulty", 0.3)))
                for r in rows
            ]
            examples = build_synthetic_calibration_dataset(tuples, registry)
            scorer, _, _ = train_tfidf_scorer(
                examples,
                registry.model_ids,
                embedding_dim=config.scorer.embedding_dim,
                alpha_sample_sample=config.scorer.alpha_sample_sample,
                num_clusters=config.scorer.num_clusters,
            )
            scorer.save(artifact)
            return scorer
        return PriorFallbackScorer(registry)

    if config.scorer.backend == "prior":
        return PriorFallbackScorer(registry)

    raise ValueError(f"Unknown scorer backend: {config.scorer.backend}")


def build_router(
    config: AppConfig,
    *,
    registry: ModelRegistry | None = None,
    client: LLMClient | None = None,
    scorer: QueryScorer | None = None,
    refiner: ScoreRefiner | None = None,
    ranker: ModelRanker | None = None,
    stopping_policy: EarlyStoppingPolicy | None = None,
    mode: str = "mock",
) -> AdaptiveMoARouter:
    """Assemble a complete AdaptiveMoARouter with optional dependency injection overrides."""
    reg = registry or build_registry(config)
    cli = client or build_client(config, reg, mode=mode)
    scr = scorer or load_or_train_scorer(config, reg)
    ref = refiner or MixtureOfJudges(config.judges)
    rnk = ranker or build_ranker(config.ranking)
    stp = stopping_policy or build_stopping_policy(config.stopping)
    return AdaptiveMoARouter(
        registry=reg,
        client=cli,
        scorer=scr,
        refiner=ref,
        ranker=rnk,
        stopping_policy=stp,
        config=config.router,
    )
