"""End-to-end integration tests for AdaptiveMoARouter, baselines, and benchmark harness."""

from __future__ import annotations

from pathlib import Path

from adaptiverouter.benchmark import (
    BenchmarkHarness,
    build_default_strategies,
    grade_answer,
    load_benchmark_items,
)
from adaptiverouter.clients import MockLLMClient
from adaptiverouter.config import load_app_config
from adaptiverouter.factory import build_registry, build_router, load_or_train_scorer
from adaptiverouter.types import RoutingState, StopDecision


def test_grade_answer_variants() -> None:
    assert grade_answer("Final Answer: 42", "42")
    assert grade_answer("After solving, the answer is O(log n).", "O(log n)")
    assert grade_answer("The organelle is the mitochondrion.", "mitochondria", ["mitochondrion"])
    assert not grade_answer("Final Answer: 41", "42")


async def test_router_end_to_end_and_custom_stopping_extension() -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = build_registry(cfg)
    client = MockLLMClient(reg, seed=42)
    scorer = load_or_train_scorer(cfg, reg)

    class AlwaysStopAfterLayer1:
        def evaluate(self, state: RoutingState) -> StopDecision:
            return StopDecision(
                should_stop=True,
                reason="custom_layer1_stop",
                confidence=1.0,
                policy_name="custom",
            )

    router = build_router(
        cfg,
        registry=reg,
        client=client,
        scorer=scorer,
        stopping_policy=AlwaysStopAfterLayer1(),
    )
    res = await router.route("Compute the derivative of 3x^2 at x=4.")
    assert len(res.layers) == 1
    assert res.early_stopped is True
    assert res.stop_reason == "custom_layer1_stop"
    # Layer 1 (top_k=3) + optional aggregator (bypassed on unanimous consensus) = 3 or 4 calls.
    assert res.total_llm_calls == (3 if res.aggregator_bypassed else 4)
    assert res.total_cost_usd > 0.0
    assert res.total_latency_ms > 0.0


async def test_benchmark_harness_end_to_end_with_plots(tmp_path: Path) -> None:
    cfg = load_app_config("configs/models.yaml", "configs/router.yaml", env_file=None)
    reg = build_registry(cfg)
    items = load_benchmark_items("data/benchmark_suite.jsonl", limit=15)
    client = MockLLMClient(reg, seed=42)
    client.register_tasks([it.to_mock_spec() for it in items])
    scorer = load_or_train_scorer(cfg, reg)

    strategies = build_default_strategies(
        config=cfg,
        registry=reg,
        client=client,
        scorer=scorer,
        include_ablations=True,
    )
    harness = BenchmarkHarness(strategies)
    report = await harness.run(
        items,
        output_dir=tmp_path / "bench_out",
        mode="mock",
        dataset_name="benchmark_suite.jsonl",
        generate_plots=True,
    )

    assert report.json_path.exists()
    assert report.markdown_path.exists()
    assert "pareto_p95_latency" in report.chart_paths
    for path in report.chart_paths.values():
        assert path.exists() and path.stat().st_size > 1000

    md = report.markdown_path.read_text(encoding="utf-8")
    assert "Cost Savings" in md
    assert "Latency Reduction" in md
    assert "P50 Inf Lat (s)" in md
    assert "P95 Inf Lat (s)" in md
    assert "Parse Fallback (%)" in md

    by_name = {s.strategy_name: s for s in report.summaries}
    assert "single_cheap" in by_name
    assert "single_strong" in by_name
    assert "dense_moa" in by_name
    assert "sparse_moa" in by_name
    assert "adaptive_balanced" in by_name

    # SparseMoA must use strictly fewer calls than DenseMoA; Adaptive even fewer.
    assert by_name["sparse_moa"].mean_llm_calls < by_name["dense_moa"].mean_llm_calls
    assert by_name["adaptive_balanced"].mean_cost_usd < by_name["dense_moa"].mean_cost_usd
    assert by_name["adaptive_balanced"].mean_latency_ms < by_name["dense_moa"].mean_latency_ms
    assert by_name["adaptive_balanced"].mean_llm_calls < by_name["dense_moa"].mean_llm_calls
