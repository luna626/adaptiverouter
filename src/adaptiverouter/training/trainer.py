"""Training dataset builder and calibration utilities for query scorers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adaptiverouter.clients.mock import DEFAULT_DOMAIN_CAPABILITIES, infer_domain
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.scoring.base import ScorerEvaluationReport, evaluate_scorer_predictions
from adaptiverouter.scoring.tfidf_scorer import TfidfBiEncoderScorer


@dataclass
class ScorerTrainingExample:
    """Single query with ground-truth per-model performance scores in [0, 1]."""

    query: str
    scores: dict[str, float]
    domain: str = "general"


def load_training_examples(path: str | Path) -> list[ScorerTrainingExample]:
    """Load JSONL records with {'query': ..., 'scores': {model_id: float}}."""
    examples: list[ScorerTrainingExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            examples.append(
                ScorerTrainingExample(
                    query=str(obj["query"]),
                    scores={k: float(v) for k, v in obj["scores"].items()},
                    domain=str(obj.get("domain", "general")),
                )
            )
    return examples


def build_synthetic_calibration_dataset(
    queries_with_domains: Sequence[tuple[str, str, float]],
    registry: ModelRegistry,
    *,
    capabilities: dict[str, dict[str, float]] | None = None,
    reward_lambda: float = 0.5,
    seed: int = 42,
) -> list[ScorerTrainingExample]:
    """Create a realistic query-score training set matching Eq. 8.

    Combines a binary accuracy component and a continuous reward/capability score:
        s_j = lambda * 1(correct) + (1 - lambda) * R_j
    Useful for zero-cost offline scorer calibration and unit/integration testing.
    """
    rng = np.random.default_rng(seed)
    caps = capabilities or DEFAULT_DOMAIN_CAPABILITIES
    examples: list[ScorerTrainingExample] = []

    for query, domain, difficulty in queries_with_domains:
        eff_domain = domain or infer_domain(query)
        scores: dict[str, float] = {}
        for mid in registry.model_ids:
            spec = registry.get(mid)
            base = caps.get(mid, {}).get(eff_domain, spec.quality_prior)
            p_acc = float(np.clip(base - 0.35 * (difficulty - 0.25), 0.05, 0.98))
            acc = 1.0 if rng.random() < p_acc else 0.0
            reward = float(np.clip(p_acc + rng.normal(0.0, 0.05), 0.0, 1.0))
            scores[mid] = round(reward_lambda * acc + (1.0 - reward_lambda) * reward, 4)
        examples.append(ScorerTrainingExample(query=query, scores=scores, domain=eff_domain))
    return examples


def train_tfidf_scorer(
    examples: Sequence[ScorerTrainingExample],
    model_ids: Sequence[str],
    *,
    embedding_dim: int = 64,
    epochs: int = 180,
    lr: float = 0.08,
    alpha_sample_sample: float = 0.2,
    beta_bce: float = 0.6,
    num_clusters: int = 6,
    val_examples: Sequence[ScorerTrainingExample] | None = None,
    seed: int = 42,
) -> tuple[TfidfBiEncoderScorer, dict[str, float], ScorerEvaluationReport]:
    """Fit a local TfidfBiEncoderScorer and compute Top-1/Top-3 diagnostics."""
    queries = [ex.query for ex in examples]
    matrix = np.asarray(
        [[ex.scores.get(mid, 0.5) for mid in model_ids] for ex in examples],
        dtype=np.float64,
    )
    scorer = TfidfBiEncoderScorer(
        model_ids=model_ids,
        embedding_dim=embedding_dim,
        seed=seed,
    )
    losses = scorer.fit(
        queries,
        matrix,
        epochs=epochs,
        lr=lr,
        alpha_sample_sample=alpha_sample_sample,
        beta_bce=beta_bce,
        num_clusters=num_clusters,
    )
    eval_set = val_examples if val_examples else examples
    preds = [scorer.score(ex.query, model_ids) for ex in eval_set]
    gts = [ex.scores for ex in eval_set]
    report = evaluate_scorer_predictions(preds, gts, model_ids)
    return scorer, losses, report
