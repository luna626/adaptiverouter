"""Tests for SparseMoA call bounds, layer indexing invariants, latency separation, and dataset loaders."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from adaptiverouter.baselines import DenseMoARunner, SparseMoARunner
from adaptiverouter.benchmark import (
    grade_answer,
    grade_python_tests,
    load_benchmark_items,
    load_local_raw_rows,
    normalize_benchmark_rows,
    write_benchmark_jsonl,
)
from adaptiverouter.clients import MockLLMClient
from adaptiverouter.config import JudgesConfig, RouterEngineConfig, load_app_config
from adaptiverouter.engine import AdaptiveMoARouter
from adaptiverouter.factory import build_registry, load_or_train_scorer
from adaptiverouter.judges import MixtureOfJudges
from adaptiverouter.ranking import LexicographicRanker
from adaptiverouter.types import LLMRequest, LLMResponse, RoutingState, StopDecision


async def test_sparse_moa_has_same_depth_and_strictly_fewer_models_and_calls() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = build_registry(cfg)
    client = MockLLMClient(reg, seed=42)

    dense = DenseMoARunner(
        client=client,
        registry=reg,
        aggregator_model_id=cfg.baselines.aggregator_model_id,
        num_proposer_layers=2,
    )
    sparse = SparseMoARunner(
        client=client,
        registry=reg,
        judge_model_id=cfg.baselines.sparse_judge_model_id,
        aggregator_model_id=cfg.baselines.aggregator_model_id,
        num_proposer_layers=2,
        models_per_layer=4,
        keep_k=3,
    )

    q = "Solve the equation 3x + 7 = 28 for x."
    dense_res = await dense.run(q)
    sparse_res = await sparse.run(q)

    assert len(sparse_res.layers) == len(dense_res.layers) == 2
    assert all(len(layer.selected_models) < len(reg) for layer in sparse_res.layers)
    assert sparse_res.total_llm_calls < dense_res.total_llm_calls
    # Layer 1 (4 proposers + 1 judge) + Layer 2 (3 proposers) + 1 aggregator = 9 vs 13.
    assert sparse_res.total_llm_calls == 9
    assert dense_res.total_llm_calls == 13


async def test_layer_indexing_and_posterior_refinement_have_no_off_by_one() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = build_registry(cfg)
    client = MockLLMClient(reg, seed=42)
    scorer = load_or_train_scorer(cfg, reg)

    observed_state_lengths: list[tuple[int, int]] = []

    class RunAllThreeLayersPolicy:
        def evaluate(self, state: RoutingState) -> StopDecision:
            observed_state_lengths.append((state.layer_index, len(state.layers)))
            assert state.layers[-1].layer_index == state.layer_index
            return StopDecision(
                should_stop=state.layer_index >= state.max_layers,
                reason="forced_depth",
                confidence=0.5,
                policy_name="test",
            )

    router = AdaptiveMoARouter(
        registry=reg,
        client=client,
        scorer=scorer,
        refiner=MixtureOfJudges(JudgesConfig(normalization="clip")),
        ranker=LexicographicRanker(score_band_epsilon=0.01),
        stopping_policy=RunAllThreeLayersPolicy(),
        config=RouterEngineConfig(max_layers=3, top_k_per_layer=[3, 2, 2]),
    )
    res = await router.route("Compute the derivative of 4x^3 - 5x at x = 2.")

    assert len(res.layers) == 3
    assert observed_state_lengths == [(1, 1), (2, 2), (3, 3)]

    # Layer 1: self-assessment only, no peer_scores.
    assert all(o.self_score is not None and not o.peer_scores for o in res.layers[0].outputs)
    # Layer 2: top-1 cross-judge evaluates all 3 Layer-1 outputs.
    l2_judges = [o for o in res.layers[1].outputs if o.peer_scores]
    assert len(l2_judges) == 1
    assert len(l2_judges[0].peer_scores) == len(res.layers[0].outputs)
    # Layer 3: top-1 cross-judge evaluates all 2 Layer-2 outputs.
    l3_judges = [o for o in res.layers[2].outputs if o.peer_scores]
    assert len(l3_judges) == 1
    assert len(l3_judges[0].peer_scores) == len(res.layers[1].outputs)


async def test_pure_inference_latency_separated_from_wall_clock_and_parse_fallbacks() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = build_registry(cfg)
    scorer = load_or_train_scorer(cfg, reg)

    class DelayedMalformedClient:
        """Simulates RPM queueing delay (50ms) and malformed JSON on one proposer."""

        async def complete(self, request: LLMRequest) -> LLMResponse:
            await asyncio.sleep(0.05)  # Simulated RPM/queue delay outside pure inference time.
            spec = reg.get(request.model_id)
            role = request.metadata.get("role")
            if role == "proposer" and request.model_id == reg.model_ids[0]:
                text = "Not valid JSON at all, answer is 42"
            elif role == "proposer":
                text = json.dumps({"answer": "Final Answer: 42", "self_score": 0.95})
            else:
                text = "Final Answer: 42"
            return LLMResponse(
                model_id=spec.id,
                api_model=spec.api_model,
                text=text,
                prompt_tokens=20,
                completion_tokens=10,
                latency_ms=10.0,  # Pure inference latency = 10ms (excludes 50ms queue delay).
                queue_wait_ms=50.0,
                cost_usd=0.0001,
            )

        async def aclose(self) -> None:
            return None

    class StopLayer1:
        def evaluate(self, state: RoutingState) -> StopDecision:
            return StopDecision(should_stop=True, reason="l1", confidence=1.0, policy_name="l1")

    # Force reg.model_ids[0] to be selected by giving it top score.
    class FixedScorer:
        def score(self, query: str, model_ids):
            return {m: (0.99 - 0.05 * i) for i, m in enumerate(model_ids)}

    router = AdaptiveMoARouter(
        registry=reg,
        client=DelayedMalformedClient(),
        scorer=FixedScorer() if scorer else FixedScorer(),
        refiner=MixtureOfJudges(JudgesConfig()),
        ranker=LexicographicRanker(score_band_epsilon=0.0),
        stopping_policy=StopLayer1(),
        config=RouterEngineConfig(max_layers=2, top_k_per_layer=[2, 2], run_final_aggregator=True),
    )
    res = await router.route("What is 6*7?")

    # Pure inference latency = max(10, 10) for Layer 1 + 10 for aggregator = 20ms.
    assert res.inference_latency_ms == pytest.approx(20.0, abs=1e-6)
    # Wall-clock includes two sequential ~50ms awaits (>= 90ms).
    assert res.wall_clock_ms >= 90.0
    assert res.wall_clock_ms > res.inference_latency_ms
    # 1 of 2 JSON proposer calls fell back.
    assert res.judge_json_calls == 2
    assert res.judge_parse_fallbacks == 1


def test_real_benchmark_normalizers_and_mbpp_code_grading(tmp_path: Path) -> None:
    gsm8k_raw = [{"question": "Jane has 3 apples and buys 4 more.", "answer": "3 + 4 = 7\n#### 7"}]
    arc_raw = [
        {
            "id": "Mercury_1",
            "question": "Which organ pumps blood?",
            "choices": {"label": ["A", "B", "C"], "text": ["Liver", "Heart", "Lung"]},
            "answerKey": "B",
        }
    ]
    mbpp_raw = [
        {
            "task_id": 11,
            "prompt": "Write a python function to add two numbers.",
            "code": "def add_nums(a, b):\n    return a + b",
            "test_imports": [],
            "test_list": ["assert add_nums(2, 3) == 5", "assert add_nums(-1, 1) == 0"],
        }
    ]

    all_recs = [
        *normalize_benchmark_rows("gsm8k", gsm8k_raw),
        *normalize_benchmark_rows("arc_challenge", arc_raw),
        *normalize_benchmark_rows("mbpp", mbpp_raw),
    ]
    out_file = write_benchmark_jsonl(all_recs, tmp_path / "slice.jsonl")
    items = load_benchmark_items(out_file)

    assert len(items) == 3
    assert items[0].domain == "math" and items[0].answer == "7"
    assert items[1].domain == "science_bio" and items[1].answer == "B" and "Heart" in items[1].aliases
    assert items[2].domain == "coding" and len(items[2].test_cases) == 2

    # Offline local file loader check.
    raw_file = tmp_path / "gsm8k_raw.json"
    raw_file.write_text(json.dumps(gsm8k_raw), encoding="utf-8")
    loaded_offline = load_local_raw_rows(raw_file, "gsm8k")
    assert loaded_offline[0]["answer"] == "7"

    # Functional MBPP grading check (passing vs failing implementation).
    good_code = "```python\ndef add_nums(a, b):\n    return a + b\n```"
    bad_code = "```python\ndef add_nums(a, b):\n    return a - b\n```"
    assert grade_python_tests(good_code, items[2].test_cases) is True
    assert grade_python_tests(bad_code, items[2].test_cases) is False
    assert grade_answer(good_code, items[2].answer, test_cases=items[2].test_cases) is True
    assert grade_answer(bad_code, items[2].answer, test_cases=items[2].test_cases) is False


def test_hard_benchmark_normalizers_and_strict_grading() -> None:
    math_raw = [
        {
            "problem": "Find 3/56.",
            "answer": r"\frac{3}{56}",
            "level": 5,
            "unique_id": "test/algebra/1.json",
        },
        {
            "problem": "Easy problem",
            "answer": "2",
            "level": 2,
            "unique_id": "test/algebra/2.json",
        },
    ]
    hard_recs = normalize_benchmark_rows("math500_hard", math_raw)
    assert len(hard_recs) == 1
    assert hard_recs[0]["domain"] == "math"
    assert "3/56" in hard_recs[0]["aliases"]

    mmlu_raw = [
        {
            "question_id": 77,
            "question": "Pick the correct law.",
            "options": [f"Opt {i}" for i in range(10)],
            "answer": "I",
            "category": "physics",
        }
    ]
    mmlu_recs = normalize_benchmark_rows("mmlu_pro", mmlu_raw)
    assert mmlu_recs[0]["domain"] == "science_bio"
    assert mmlu_recs[0]["answer"] == "I"

    he_raw = [
        {
            "task_id": "HumanEval/99",
            "prompt": 'def dbl(x):\n    """\n    >>> dbl(3)\n    6\n    """\n',
            "canonical_solution": "    return x * 2\n",
            "test": "def check(candidate):\n    assert candidate(3) == 6\n",
            "entry_point": "dbl",
        }
    ]
    he_recs = normalize_benchmark_rows("humaneval", he_raw)
    assert he_recs[0]["domain"] == "coding"
    assert grade_answer(
        "```python\ndef dbl(x):\n    return 2 * x\n```",
        he_recs[0]["answer"],
        test_cases=he_recs[0]["test_cases"],
    ) is True
    # Model-authored __main__ demo blocks must not break official unit test grading.
    assert grade_answer(
        'def dbl(x):\n    return 2 * x\n\nif __name__ == "__main__":\n    assert False\n',
        he_recs[0]["answer"],
        test_cases=he_recs[0]["test_cases"],
    ) is True

    # Grading checks: "$70,000" matches "70000", "\boxed{\frac{3}{56}}" matches "3/56",
    # and prose containing "I think... Final Answer: C" must NOT match MCQ ground truth "I".
    assert grade_answer("Final Answer: $70,000", "70000") is True
    assert grade_answer(r"Therefore $\boxed{\frac{3}{56}}$.", r"\frac{3}{56}", ["3/56"]) is True
    assert grade_answer("I think the answer is C.\nFinal Answer: C", "I", ["I. Opt 8"]) is False
    assert grade_answer("Final Answer: I", "I", ["I. Opt 8"]) is True


async def test_benchmark_checkpoint_resume_skips_completed_calls(tmp_path: Path) -> None:
    from adaptiverouter.baselines import SingleModelRunner
    from adaptiverouter.benchmark import BenchmarkHarness, ProgressEvent

    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = build_registry(cfg)
    items = load_benchmark_items("data/benchmark_suite.jsonl", limit=4)
    mock = MockLLMClient(reg, seed=42)
    mock.register_tasks([it.to_mock_spec() for it in items])

    call_count = 0

    class CountingClient:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            nonlocal call_count
            call_count += 1
            return await mock.complete(request)

        async def aclose(self) -> None:
            return None

    strategy = SingleModelRunner(
        name="single_cheap",
        model_id=cfg.baselines.cheap_model_id,
        client=CountingClient(),
        registry=reg,
    )
    harness = BenchmarkHarness([strategy])
    out_dir = tmp_path / "ckpt_test"

    # Run 1: only first 2 items.
    events_1: list[ProgressEvent] = []
    rep1 = await harness.run(
        items[:2],
        output_dir=out_dir,
        mode="mock",
        dataset_name="benchmark_suite.jsonl",
        generate_plots=False,
        resume=True,
        progress_callback=events_1.append,
    )
    assert call_count == 2
    assert rep1.checkpoint_path is not None and rep1.checkpoint_path.exists()
    assert all(not ev.from_checkpoint for ev in events_1)

    # Run 2: all 4 items with resume=True -> first 2 must come from checkpoint (only 2 new calls).
    events_2: list[ProgressEvent] = []
    await harness.run(
        items,
        output_dir=out_dir,
        mode="mock",
        dataset_name="benchmark_suite.jsonl",
        generate_plots=False,
        resume=True,
        progress_callback=events_2.append,
    )
    assert call_count == 4
    assert [ev.from_checkpoint for ev in events_2] == [True, True, False, False]
