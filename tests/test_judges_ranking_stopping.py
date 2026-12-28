"""Tests for Mixture of Judges, parser resilience, rankers, and decoupled stopping policies."""

from __future__ import annotations

import pytest

from adaptiverouter.config import JudgesConfig, load_app_config
from adaptiverouter.judges import MixtureOfJudges, parse_proposer_response
from adaptiverouter.ranking import LexicographicRanker, WeightedUtilityRanker
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.stopping import (
    BudgetAwareStopping,
    CompositeStopping,
    ConvergenceStopping,
    ScoreThresholdStopping,
)
from adaptiverouter.types import ProposerOutput, RoutingState


def test_parser_handles_think_tags_fences_and_fallback() -> None:
    raw = '<think>internal reasoning</think>\n```json\n{"answer": "42", "self_score": 0.91, "peer_scores": [0.8, 0.3]}\n```'
    parsed = parse_proposer_response(raw, expect_json=True, expected_peer_count=2)
    assert parsed.answer == "42"
    assert parsed.self_score == pytest.approx(0.91)
    assert parsed.peer_scores == [0.8, 0.3]
    assert not parsed.parse_fallback

    # Malformed non-JSON fallback should not crash.
    bad = "The answer is 42 and my self_score: 0.77"
    fallback = parse_proposer_response(bad, expect_json=True)
    assert fallback.parse_fallback is True
    assert fallback.self_score == pytest.approx(0.77)

    # Unescaped LaTeX backslashes (\cdot, \frac, \boxed) and preamble braces parse cleanly without fallback.
    latex_raw = (
        'Note $A = {1, 2}$. {"answer": "Since 2 \\cdot 3 = 6, we get \\boxed{\\frac{3}{56}}.", '
        '"self_score": 0.91}'
    )
    latex_parsed = parse_proposer_response(latex_raw, expect_json=True)
    assert latex_parsed.parse_fallback is False
    assert latex_parsed.self_score == pytest.approx(0.91)
    assert r"\frac{3}{56}" in latex_parsed.answer
    assert r"\boxed{" in latex_parsed.answer


def test_mixture_of_judges_posterior_refinement_and_ablations() -> None:
    prior = {"m_good": 0.55, "m_weak": 0.75, "m_unused": 0.40}
    layer1_outs = [
        ProposerOutput(model_id="m_good", answer="correct", self_score=0.92),
        ProposerOutput(model_id="m_weak", answer="wrong", self_score=0.30),
    ]
    moj = MixtureOfJudges(JudgesConfig(normalization="clip"))

    # Layer 1 -> uses prior + self-assessment; m_good overtakes m_weak!
    s2 = moj.refine(
        prior_scores=prior,
        current_scores=prior,
        layer_outputs=layer1_outs,
        prev_layer_outputs=None,
        layer_index=1,
    )
    assert s2["m_good"] > s2["m_weak"]
    assert s2["m_unused"] == pytest.approx(0.40)

    # Layer 2 -> m_good cross-assesses layer1_outs (high on itself, low on m_weak).
    layer2_outs = [
        ProposerOutput(
            model_id="m_good",
            answer="refined",
            self_score=0.95,
            peer_scores=[0.94, 0.15],
        ),
        ProposerOutput(model_id="m_weak", answer="still weak", self_score=0.35),
    ]
    s3 = moj.refine(
        prior_scores=prior,
        current_scores=s2,
        layer_outputs=layer2_outs,
        prev_layer_outputs=layer1_outs,
        layer_index=2,
    )
    assert s3["m_good"] - s3["m_weak"] > s2["m_good"] - s2["m_weak"]

    # Ablation: disabling both leaves priors intact.
    moj_none = MixtureOfJudges(
        JudgesConfig(enable_self_assessment=False, enable_cross_assessment=False)
    )
    s_none = moj_none.refine(
        prior_scores=prior,
        current_scores=prior,
        layer_outputs=layer1_outs,
        prev_layer_outputs=None,
        layer_index=1,
    )
    assert s_none == prior


def test_lexicographic_and_weighted_rankers() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)
    priors = reg.get_all_priors()

    # Near-tie in score (both inside same 0.05 band): cheaper model should win lexicographic ranker.
    scores = {
        "inkling-2-mini": 0.81,
        "nemotron-3-nano-30b": 0.60,
        "nemotron-3.5-lightning-30b": 0.60,
        "qwen4-35b-a3b": 0.60,
        "laguna-xs-2.1": 0.60,
        "nemotron-3.5-super-120b": 0.82,
    }
    lex = LexicographicRanker(score_band_epsilon=0.05)
    top2 = lex.select(scores, priors, top_k=2)
    assert top2[0] == "inkling-2-mini"
    assert top2[1] == "nemotron-3.5-super-120b"

    # Weighted utility ranker balances score against cost & latency.
    util = WeightedUtilityRanker(weight_quality=1.0, weight_cost=0.5, weight_latency=0.5)
    top1 = util.select(scores, priors, top_k=1)[0]
    assert top1 == "inkling-2-mini"


def test_early_stopping_policies_and_composition() -> None:
    state_low = RoutingState(
        query="q",
        layer_index=1,
        max_layers=3,
        current_scores={"a": 0.72, "b": 0.60},
        score_history=[{"a": 0.70, "b": 0.60}, {"a": 0.72, "b": 0.60}],
        cumulative_cost_usd=0.001,
        cumulative_latency_ms=1000.0,
    )
    state_high = state_low.model_copy(
        update={
            "current_scores": {"a": 0.91, "b": 0.60},
            "cumulative_cost_usd": 0.05,
        }
    )

    thresh = ScoreThresholdStopping(score_threshold=0.85, min_layers=1)
    assert not thresh.evaluate(state_low).should_stop
    assert thresh.evaluate(state_high).should_stop

    budget = BudgetAwareStopping(max_cost_usd=0.02, max_latency_ms=10000.0)
    assert not budget.evaluate(state_low).should_stop
    assert budget.evaluate(state_high).should_stop

    conv = ConvergenceStopping(delta=0.03, min_layers=2)
    state_l2 = state_low.model_copy(update={"layer_index": 2})
    assert conv.evaluate(state_l2).should_stop

    comp = CompositeStopping([thresh, budget], mode="any")
    assert comp.evaluate(state_high).should_stop
