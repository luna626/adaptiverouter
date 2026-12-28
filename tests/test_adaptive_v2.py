"""Tests for Pillar A (agreement + saturation dampening), Pillar B (quorum + tail priors),
and Pillar C (complexity features + OOV safeguard + easy fast-path).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from adaptiverouter.clients import MockLLMClient
from adaptiverouter.config import JudgesConfig, RouterEngineConfig, load_app_config
from adaptiverouter.engine import AdaptiveMoARouter
from adaptiverouter.judges import (
    MixtureOfJudges,
    compute_answer_agreement,
    extract_canonical_answer,
)
from adaptiverouter.ranking import WeightedUtilityRanker
from adaptiverouter.registry import AdaptiveTelemetryPriors, ModelRegistry
from adaptiverouter.scoring import estimate_query_complexity
from adaptiverouter.stopping import AgreementAwareStopping
from adaptiverouter.training import build_synthetic_calibration_dataset, train_tfidf_scorer
from adaptiverouter.types import (
    LayerTrace,
    LLMRequest,
    LLMResponse,
    ProposerOutput,
    RoutingState,
)


def test_canonical_agreement_and_saturation_dampening() -> None:
    assert extract_canonical_answer("Final Answer: $70,000") == "num:70000"
    assert extract_canonical_answer("Therefore $\\boxed{43}$.") == "num:43"
    assert extract_canonical_answer("Final Answer: B. Heart") == "mcq:B"
    assert extract_canonical_answer("Option B") == "mcq:B"

    # Unanimous numeric agreement despite different formatting.
    outs_agree = [
        ProposerOutput(model_id="m1", answer="Final Answer: 43", self_score=1.0),
        ProposerOutput(model_id="m2", answer="We get \\boxed{43.0}", self_score=1.0),
        ProposerOutput(model_id="m3", answer="Answer: 43", self_score=1.0),
    ]
    ag = compute_answer_agreement(outs_agree)
    assert ag.is_unanimous is True
    assert ag.agreement_ratio == 1.0

    # Divergent answers with saturated self_score=1.00.
    outs_div = [
        ProposerOutput(model_id="m1", answer="Final Answer: 41", self_score=1.0),
        ProposerOutput(model_id="m2", answer="Final Answer: 43", self_score=1.0),
        ProposerOutput(model_id="m3", answer="Final Answer: 48", self_score=1.0),
    ]
    ag_div = compute_answer_agreement(outs_div)
    assert ag_div.is_unanimous is False
    assert ag_div.agreement_ratio < 0.5

    # Saturation dampening prevents flat 1.00 self-scores from inflating posteriors to 0.90+.
    prior = {"m1": 0.80, "m2": 0.78, "m3": 0.76}
    moj_raw = MixtureOfJudges(
        JudgesConfig(normalization="clip", enable_saturation_dampening=False)
    )
    moj_damp = MixtureOfJudges(
        JudgesConfig(normalization="clip", enable_saturation_dampening=True)
    )
    s_raw = moj_raw.refine(
        prior_scores=prior,
        current_scores=prior,
        layer_outputs=outs_div,
        prev_layer_outputs=None,
        layer_index=1,
    )
    s_damp = moj_damp.refine(
        prior_scores=prior,
        current_scores=prior,
        layer_outputs=outs_div,
        prev_layer_outputs=None,
        layer_index=1,
    )
    assert s_raw["m1"] == 0.90
    assert s_damp["m1"] < 0.83

    # AgreementAwareStopping blocks early stop on divergent answers even with high scores!
    stopper = AgreementAwareStopping(score_threshold=0.85, min_agreement=0.65)
    trace_div = LayerTrace(
        layer_index=1,
        scores_before=prior,
        selected_models=["m1", "m2", "m3"],
        outputs=outs_div,
        scores_after={"m1": 0.95, "m2": 0.92, "m3": 0.91},
    )
    dec_div = stopper.evaluate(
        RoutingState(
            query="q",
            layer_index=1,
            max_layers=3,
            current_scores={"m1": 0.95, "m2": 0.92, "m3": 0.91},
            layers=[trace_div],
        )
    )
    assert dec_div.should_stop is False
    assert "divergent_answers_override" in dec_div.reason

    # Same high scores WITH consensus stops cleanly.
    trace_ok = trace_div.model_copy(update={"outputs": outs_agree})
    dec_ok = stopper.evaluate(
        RoutingState(
            query="q",
            layer_index=1,
            max_layers=3,
            current_scores={"m1": 0.90, "m2": 0.88, "m3": 0.87},
            layers=[trace_ok],
        )
    )
    assert dec_ok.should_stop is True


async def test_quorum_straggler_cutoff_and_adaptive_telemetry_priors(tmp_path: Path) -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    priors = AdaptiveTelemetryPriors(cfg.models, window_size=20, prior_strength=2.0)
    reg = ModelRegistry(cfg.models, priors=priors)

    straggler_id = "laguna-xs-2.1"

    class StragglerClient:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            spec = reg.get(request.model_id)
            if request.model_id == straggler_id:
                await asyncio.sleep(3.0)  # 3s straggler should be cancelled by quorum cutoff!
                lat = 20000.0
            else:
                await asyncio.sleep(0.015)
                lat = 900.0
            priors.observe(spec.id, latency_ms=lat, success=True)
            return LLMResponse(
                model_id=spec.id,
                api_model=spec.api_model,
                text=json.dumps({"answer": "Final Answer: 43", "self_score": 0.92}),
                prompt_tokens=30,
                completion_tokens=20,
                latency_ms=lat,
                cost_usd=0.0001,
            )

        async def aclose(self) -> None:
            return None

    class FixedScores:
        def score(self, query: str, model_ids):
            return {
                "qwen4-35b-a3b": 0.96,
                "nemotron-3.5-lightning-30b": 0.94,
                straggler_id: 0.99,  # High score forces straggler into Layer-1 top-3.
                "nemotron-3.5-super-120b": 0.60,
                "nemotron-3-nano-30b": 0.55,
                "inkling-2-mini": 0.50,
            }

    router = AdaptiveMoARouter(
        registry=reg,
        client=StragglerClient(),
        scorer=FixedScores(),
        refiner=MixtureOfJudges(JudgesConfig()),
        ranker=WeightedUtilityRanker(
            weight_quality=1.0,
            weight_cost=0.20,
            weight_latency=0.35,
            weight_reliability=0.35,
            use_p95_latency=True,
        ),
        stopping_policy=AgreementAwareStopping(score_threshold=0.85, min_agreement=0.65),
        config=RouterEngineConfig(
            max_layers=2,
            top_k_per_layer=[3, 2],
            quorum_k=2,
            straggler_grace_ms=150.0,
            consensus_grace_ms=40.0,
            bypass_aggregator_on_unanimous_consensus=True,
            enable_easy_fast_path=False,
        ),
    )

    res = await router.route("Compute the derivative of 4x^3 - 5x at x = 2.")
    # Straggler must be cancelled well before its 3000ms sleep!
    assert res.wall_clock_ms < 500.0
    assert res.cancelled_stragglers == 1
    assert res.layers[0].cancelled_stragglers == [straggler_id]
    # Unanimous consensus across the 2 fast proposers bypasses the final aggregator.
    assert res.aggregator_bypassed is True
    assert res.total_llm_calls == 2

    # Post-consensus cancellation records latency observation without falsely penalizing reliability.
    straggler_prior = priors.get_prior(straggler_id)
    assert straggler_prior.observations >= 1
    assert straggler_prior.reliability_rate == 1.0
    saved = priors.save(tmp_path / "telemetry.json")
    reloaded = AdaptiveTelemetryPriors.load(saved, cfg.models)
    assert reloaded.get_prior(straggler_id).observations >= 1
    assert reloaded.get_prior(straggler_id).reliability_rate == 1.0


async def test_complexity_oov_safeguard_and_easy_fast_path() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)

    assert estimate_query_complexity("What is the capital of France?") <= 0.25
    assert estimate_query_complexity("What is 15 + 27?") <= 0.25
    assert estimate_query_complexity(
        "Compute the derivative of f(x) = 4x^3 - 5x at x = 2."
    ) >= 0.40
    assert estimate_query_complexity(
        "Write a Python function to detect a cycle in a linked list in O(1) space."
    ) >= 0.50

    raw = [
        json.loads(line)
        for line in Path("data/calibration_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tuples = [(r["query"], r["domain"], float(r["difficulty"])) for r in raw]
    examples = build_synthetic_calibration_dataset(tuples, reg, seed=42)
    scorer, _, _ = train_tfidf_scorer(examples, reg.model_ids, epochs=160, seed=42)

    # Unseen simple queries should NOT crush small models to 0.25 anymore!
    s_paris = scorer.score("What is the capital of France?", reg.model_ids)
    assert s_paris["inkling-2-mini"] >= 0.78
    assert s_paris["nemotron-3-nano-30b"] >= 0.80

    # Easy query should trigger 1-call fast-path and bypass aggregator.
    mock = MockLLMClient(reg, seed=42)
    router = AdaptiveMoARouter(
        registry=reg,
        client=mock,
        scorer=scorer,
        refiner=MixtureOfJudges(cfg.judges),
        ranker=WeightedUtilityRanker(),
        stopping_policy=AgreementAwareStopping(single_model_threshold=0.78),
        config=RouterEngineConfig(
            max_layers=3,
            top_k_per_layer=[3, 2, 2],
            enable_easy_fast_path=True,
            fast_path_min_score=0.78,
            fast_path_max_gap_to_best=0.12,
            fast_path_max_complexity=0.30,
            bypass_aggregator_on_layer1_single_winner=True,
        ),
    )
    easy_res = await router.route("What is the capital of France?")
    assert easy_res.fast_path_used is True
    assert easy_res.aggregator_bypassed is True
    assert easy_res.total_llm_calls == 1
    assert easy_res.layers[0].selected_models[0] in {"inkling-2-mini", "nemotron-3-nano-30b"}

    # Hard query must NOT trigger fast-path; dispatches 3 specialists.
    hard_res = await router.route("Compute the derivative of f(x) = 4x^3 - 5x at x = 2.")
    assert hard_res.fast_path_used is False
    assert len(hard_res.layers[0].selected_models) == 3


def test_functional_code_agreement_mbpp_and_humaneval() -> None:
    # 1. MBPP-12: AST-different but functionally equivalent implementations MUST agree unanimously.
    mbpp12_query = (
        "Write a function to sort a given matrix in ascending order according to the sum of its rows.\n"
        "Use the function signature `def sort_matrix(M)`.\n"
        "Example assertion: `assert sort_matrix([[1, 2, 3], [2, 4, 5], [1, 1, 1]])==[[1, 1, 1], [1, 2, 3], [2, 4, 5]]`.\n"
        "Return valid Python code implementing the function."
    )
    equiv_outs = [
        ProposerOutput(
            model_id="m1",
            answer='```python\ndef sort_matrix(M):\n    """Sort rows by sum."""\n    return sorted(M, key=sum)\n```',
            self_score=0.90,
        ),
        ProposerOutput(
            model_id="m2",
            answer="```python\ndef sort_matrix(matrix):\n    res = list(matrix)\n    res.sort(key=lambda row: sum(row))\n    return res\n```",
            self_score=0.88,
        ),
    ]
    ag = compute_answer_agreement(equiv_outs, query=mbpp12_query)
    assert ag.is_unanimous is True
    assert ag.agreement_ratio == 1.0
    assert ag.canonical_answers["m1"].startswith("code_exec:")
    assert ag.canonical_answers["m1"] == ag.canonical_answers["m2"]

    # 2. Buggy implementation failing the prompt assertion MUST diverge from valid code.
    buggy_outs = [
        equiv_outs[0],
        ProposerOutput(
            model_id="m_bad",
            answer="```python\ndef sort_matrix(M):\n    return sorted(M, key=sum, reverse=True)\n```",
            self_score=1.0,
        ),
    ]
    ag_bug = compute_answer_agreement(buggy_outs, query=mbpp12_query)
    assert ag_bug.is_unanimous is False
    assert ag_bug.agreement_ratio == 0.5
    assert ag_bug.canonical_answers["m_bad"].startswith("code_fail:")

    # 3. Hardcoded implementation passing only the example MUST diverge on synthesized mutation probes!
    hardcoded_outs = [
        equiv_outs[0],
        ProposerOutput(
            model_id="m_cheat",
            answer="```python\ndef sort_matrix(M):\n    return [[1, 1, 1], [1, 2, 3], [2, 4, 5]]\n```",
            self_score=1.0,
        ),
    ]
    ag_cheat = compute_answer_agreement(hardcoded_outs, query=mbpp12_query)
    assert ag_cheat.is_unanimous is False
    assert ag_cheat.agreement_ratio == 0.5

    # 4. MBPP-14: int vs float equivalent return values (240 vs 240.0) MUST agree.
    mbpp14_query = (
        "Write a python function to find the volume of a triangular prism.\n"
        "Use the function signature `def find_Volume(l,b,h)`.\n"
        "Example assertion: `assert find_Volume(10,8,6) == 240`.\n"
    )
    vol_outs = [
        ProposerOutput(model_id="m1", answer="```python\ndef find_Volume(l, b, h):\n    return 0.5 * l * b * h\n```"),
        ProposerOutput(model_id="m2", answer="```python\ndef find_Volume(l, b, h):\n    return (l * b * h) / 2\n```"),
    ]
    assert compute_answer_agreement(vol_outs, query=mbpp14_query).is_unanimous is True

    # 5. HumanEval doctest-based functional agreement + 10-option MMLU-Pro MCQ normalization.
    he_query = (
        "Complete the following Python function:\n```python\n"
        "def sum_to_n(n: int):\n"
        '    """\n    >>> sum_to_n(5)\n    15\n    >>> sum_to_n(10)\n    55\n    """\n```'
    )
    he_outs = [
        ProposerOutput(model_id="m1", answer="```python\ndef sum_to_n(n: int):\n    return n * (n + 1) // 2\n```"),
        ProposerOutput(model_id="m2", answer="```python\ndef sum_to_n(n: int):\n    return sum(range(1, n + 1))\n```"),
    ]
    ag_he = compute_answer_agreement(he_outs, query=he_query)
    assert ag_he.is_unanimous is True
    assert extract_canonical_answer("Final Answer: I") == "mcq:I"
    assert extract_canonical_answer("Final Answer: J. None of the above") == "mcq:J"


async def test_fast_path_filters_eligible_small_models_and_quorum_wait_caps_stalled_peers() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    priors = AdaptiveTelemetryPriors(cfg.models, window_size=20, prior_strength=2.0)
    reg = ModelRegistry(cfg.models, priors=priors)

    # 1. Fast-path must pick an eligible small model (nemotron-3-nano-30b, gap=0.02)
    # even if a cheaper small model (inkling-2-mini, gap=0.18) fails the gap threshold.
    class SkewedSimpleScorer:
        def score(self, query: str, model_ids):
            return {
                "nemotron-3.5-lightning-30b": 0.98,
                "nemotron-3.5-super-120b": 0.97,
                "nemotron-3-nano-30b": 0.96,  # eligible small model (gap 0.02 <= 0.10)
                "laguna-xs-2.1": 0.90,
                "qwen4-35b-a3b": 0.85,
                "inkling-2-mini": 0.80,  # cheaper small model, but gap 0.18 > 0.10
            }

    mock = MockLLMClient(reg, seed=42)
    router_fp = AdaptiveMoARouter(
        registry=reg,
        client=mock,
        scorer=SkewedSimpleScorer(),
        refiner=MixtureOfJudges(cfg.judges),
        ranker=WeightedUtilityRanker(weight_quality=1.0, weight_cost=0.8, weight_latency=0.2),
        stopping_policy=AgreementAwareStopping(single_model_threshold=0.80),
        config=RouterEngineConfig(
            max_layers=3,
            top_k_per_layer=[3, 2, 2],
            enable_easy_fast_path=True,
            fast_path_min_score=0.80,
            fast_path_max_gap_to_best=0.10,
            fast_path_max_complexity=0.30,
            bypass_aggregator_on_layer1_single_winner=True,
        ),
    )
    res_fp = await router_fp.route("What is the capital of Japan?")
    assert res_fp.fast_path_used is True
    assert res_fp.layers[0].selected_models == ["nemotron-3-nano-30b"]
    assert res_fp.total_llm_calls == 1

    # 2. Quorum fallback wait cap: if 1 model completes fast and 2 peers stall,
    # router cancels both stalled peers after quorum_wait_ms instead of hanging.
    class OneFastTwoStalledClient:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            spec = reg.get(request.model_id)
            if request.model_id == "qwen4-35b-a3b":
                await asyncio.sleep(0.01)
                return LLMResponse(
                    model_id=spec.id,
                    api_model=spec.api_model,
                    text=json.dumps({"answer": "Final Answer: 43", "self_score": 0.91}),
                    prompt_tokens=20,
                    completion_tokens=15,
                    latency_ms=500.0,
                    cost_usd=0.0001,
                )
            await asyncio.sleep(5.0)  # Stalled peer
            raise TimeoutError("stalled")

        async def aclose(self) -> None:
            return None

    class FixedHardScorer:
        def score(self, query: str, model_ids):
            return {
                "qwen4-35b-a3b": 0.95,
                "nemotron-3.5-super-120b": 0.94,
                "laguna-xs-2.1": 0.93,
                "nemotron-3.5-lightning-30b": 0.70,
                "nemotron-3-nano-30b": 0.65,
                "inkling-2-mini": 0.60,
            }

    router_cap = AdaptiveMoARouter(
        registry=reg,
        client=OneFastTwoStalledClient(),
        scorer=FixedHardScorer(),
        refiner=MixtureOfJudges(cfg.judges),
        ranker=WeightedUtilityRanker(),
        stopping_policy=AgreementAwareStopping(single_model_threshold=0.80),
        config=RouterEngineConfig(
            max_layers=2,
            top_k_per_layer=[3, 2],
            quorum_k=2,
            quorum_wait_ms=80.0,
            enable_easy_fast_path=False,
            bypass_aggregator_on_layer1_single_winner=True,
        ),
    )
    res_cap = await router_cap.route("Compute the derivative of 4x^3 - 5x at x = 2.")
    assert res_cap.wall_clock_ms < 600.0
    assert res_cap.cancelled_stragglers == 2
    assert res_cap.total_llm_calls == 1
    assert "43" in res_cap.final_answer
    # Genuine quorum-wait stalls MUST penalize reliability on the stalled peers.
    assert priors.get_prior("nemotron-3.5-super-120b").reliability_rate < 1.0
    assert priors.get_prior("laguna-xs-2.1").reliability_rate < 1.0


async def test_single_winner_bypass_guard_runs_aggregator_on_malformed_or_budget_only_survivor() -> None:
    from adaptiverouter.stopping import BudgetAwareStopping, CompositeStopping

    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = ModelRegistry(cfg.models)

    class MalformedSurvivorClient:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            spec = reg.get(request.model_id)
            if request.metadata.get("role") == "aggregator":
                return LLMResponse(
                    model_id=spec.id,
                    api_model=spec.api_model,
                    text="Final Answer: 43",
                    prompt_tokens=20,
                    completion_tokens=10,
                    latency_ms=400.0,
                    cost_usd=0.0001,
                )
            if request.model_id == "qwen4-35b-a3b":
                # Non-JSON prose triggers parse_fallback=True, and latency breaches 35s budget cap.
                return LLMResponse(
                    model_id=spec.id,
                    api_model=spec.api_model,
                    text="Truncated reasoning without JSON formatting...",
                    prompt_tokens=20,
                    completion_tokens=10,
                    latency_ms=40000.0,
                    cost_usd=0.0002,
                )
            raise TimeoutError("peer timed out")

        async def aclose(self) -> None:
            return None

    class FixedScorer:
        def score(self, query: str, model_ids):
            return {
                "qwen4-35b-a3b": 0.90,
                "nemotron-3.5-super-120b": 0.85,
                "laguna-xs-2.1": 0.80,
                "nemotron-3.5-lightning-30b": 0.70,
                "nemotron-3-nano-30b": 0.65,
                "inkling-2-mini": 0.60,
            }

    router = AdaptiveMoARouter(
        registry=reg,
        client=MalformedSurvivorClient(),
        scorer=FixedScorer(),
        refiner=MixtureOfJudges(cfg.judges),
        ranker=WeightedUtilityRanker(),
        stopping_policy=CompositeStopping(
            [
                AgreementAwareStopping(single_model_threshold=0.80),
                BudgetAwareStopping(max_cost_usd=0.0045, max_latency_ms=35000.0, min_layers=1),
            ],
            mode="any",
        ),
        config=RouterEngineConfig(
            max_layers=3,
            top_k_per_layer=[3, 2, 2],
            quorum_k=2,
            enable_easy_fast_path=False,
            bypass_aggregator_on_layer1_single_winner=True,
            bypass_aggregator_on_unanimous_consensus=True,
        ),
    )

    res = await router.route("Compute the derivative of 4x^3 - 5x at x = 2.")
    # Because the lone Layer-1 survivor had parse_fallback=True and stopped only via budget SLA,
    # the router MUST NOT bypass aggregation; it must invoke the final aggregator to repair the output.
    assert res.aggregator_bypassed is False
    assert res.total_llm_calls == 2
    assert "43" in res.final_answer
