"""Tests for pre-inference TF-IDF bi-encoder scorer, persistence, and ranking metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adaptiverouter.config import load_app_config
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.scoring import (
    PriorFallbackScorer,
    TfidfBiEncoderScorer,
    evaluate_scorer_predictions,
)
from adaptiverouter.training import build_synthetic_calibration_dataset, train_tfidf_scorer


def test_tfidf_scorer_training_save_load_and_hit_rate(tmp_path: Path) -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)

    raw = [
        json.loads(line)
        for line in Path("data/calibration_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tuples = [(r["query"], r["domain"], float(r["difficulty"])) for r in raw]
    examples = build_synthetic_calibration_dataset(tuples, reg, seed=42)

    scorer, losses, report = train_tfidf_scorer(
        examples,
        reg.model_ids,
        embedding_dim=32,
        epochs=120,
        seed=42,
    )
    assert losses["total_loss"] >= 0.0
    assert report.top3_hit >= 0.85

    saved_path = scorer.save(tmp_path / "scorer.json")
    loaded = TfidfBiEncoderScorer.load(saved_path)

    test_q = "Solve the integral of 3x^2 + 2x using calculus."
    s_orig = scorer.score(test_q, reg.model_ids)
    s_load = loaded.score(test_q, reg.model_ids)

    for mid in reg.model_ids:
        assert 0.0 <= s_orig[mid] <= 1.0
        assert s_orig[mid] == pytest.approx(s_load[mid], abs=1e-6)


def test_scorer_evaluation_metrics_exact() -> None:
    models = ["m1", "m2", "m3", "m4"]
    preds = [{"m1": 0.9, "m2": 0.7, "m3": 0.5, "m4": 0.2}]
    gts = [{"m1": 0.95, "m2": 0.8, "m3": 0.4, "m4": 0.1}]
    report = evaluate_scorer_predictions(preds, gts, models, k=3)
    assert report.top1_hit == 1.0
    assert report.top3_hit == 1.0
    assert report.top3_agree == 1.0


def test_prior_fallback_scorer_bounds() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)
    fallback = PriorFallbackScorer(reg)
    scores = fallback.score("Write a Python function to reverse a linked list.", reg.model_ids)
    assert set(scores.keys()) == set(reg.model_ids)
    assert all(0.0 <= v <= 1.0 for v in scores.values())
