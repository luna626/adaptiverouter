"""Apples-to-apples benchmark harness comparing adaptive routing against baselines."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adaptiverouter.baselines import (
    DenseMoARunner,
    InferenceStrategy,
    SingleModelRunner,
    SparseMoARunner,
)
from adaptiverouter.benchmark.evaluator import (
    BenchmarkItem,
    ItemEvaluation,
    StrategySummary,
    evaluate_item,
    summarize_evaluations,
)
from adaptiverouter.benchmark.plotting import plot_benchmark_charts
from adaptiverouter.clients.base import LLMClient
from adaptiverouter.config import AppConfig, JudgesConfig, RouterEngineConfig
from adaptiverouter.engine import AdaptiveMoARouter
from adaptiverouter.judges import MixtureOfJudges
from adaptiverouter.ranking import LexicographicRanker, WeightedUtilityRanker
from adaptiverouter.registry import ModelRegistry
from adaptiverouter.scoring.base import QueryScorer
from adaptiverouter.stopping import (
    AgreementAwareStopping,
    BudgetAwareStopping,
    CompositeStopping,
    ScoreThresholdStopping,
)


@dataclass(frozen=True)
class ProgressEvent:
    """Compact progress snapshot emitted after each (strategy, item) completes."""

    strategy_name: str
    item_index: int
    total_items: int
    evaluation: ItemEvaluation
    from_checkpoint: bool = False


@dataclass
class BenchmarkRunReport:
    summaries: list[StrategySummary]
    per_item: list[ItemEvaluation]
    chart_paths: dict[str, Path]
    json_path: Path
    markdown_path: Path
    checkpoint_path: Path | None = None


def build_default_strategies(
    *,
    config: AppConfig,
    registry: ModelRegistry,
    client: LLMClient,
    scorer: QueryScorer,
    include_ablations: bool = False,
) -> list[InferenceStrategy]:
    """Construct apples-to-apples baselines + Adaptive Router Pareto operating points."""
    strategies: list[InferenceStrategy] = [
        SingleModelRunner(
            name="single_cheap",
            model_id=config.baselines.cheap_model_id,
            client=client,
            registry=registry,
        ),
        SingleModelRunner(
            name="single_strong",
            model_id=config.baselines.strong_model_id,
            client=client,
            registry=registry,
        ),
        DenseMoARunner(
            name="dense_moa",
            client=client,
            registry=registry,
            aggregator_model_id=config.baselines.aggregator_model_id,
            num_proposer_layers=2,
        ),
        SparseMoARunner(
            name="sparse_moa",
            client=client,
            registry=registry,
            judge_model_id=config.baselines.sparse_judge_model_id,
            aggregator_model_id=config.baselines.aggregator_model_id,
            num_proposer_layers=2,
            models_per_layer=4,
            keep_k=3,
        ),
        # Cost/latency-optimized Pareto operating point.
        AdaptiveMoARouter(
            name="adaptive_fast",
            registry=registry,
            client=client,
            scorer=scorer,
            refiner=MixtureOfJudges(config.judges),
            ranker=WeightedUtilityRanker(
                weight_quality=1.0,
                weight_cost=0.45,
                weight_latency=0.30,
            ),
            stopping_policy=ScoreThresholdStopping(score_threshold=0.72, min_layers=1),
            config=RouterEngineConfig(
                max_layers=2,
                top_k_per_layer=[2, 2],
                run_final_aggregator=False,
            ),
        ),
        # Balanced default Adaptive Router (paper-aligned Mixture of Judges + Lexicographic ranking).
        AdaptiveMoARouter(
            name="adaptive_balanced",
            registry=registry,
            client=client,
            scorer=scorer,
            refiner=MixtureOfJudges(config.judges),
            ranker=LexicographicRanker(score_band_epsilon=config.ranking.score_band_epsilon),
            stopping_policy=ScoreThresholdStopping(
                score_threshold=config.stopping.score_threshold,
                min_layers=config.stopping.min_layers,
            ),
            config=config.router,
        ),
        # Quality-first Pareto operating point (stricter stopping threshold, deeper refinement).
        AdaptiveMoARouter(
            name="adaptive_quality",
            registry=registry,
            client=client,
            scorer=scorer,
            refiner=MixtureOfJudges(config.judges),
            ranker=LexicographicRanker(score_band_epsilon=0.015),
            stopping_policy=ScoreThresholdStopping(score_threshold=0.96, min_layers=1),
            config=RouterEngineConfig(
                max_layers=3,
                top_k_per_layer=[3, 2, 2],
                run_final_aggregator=True,
            ),
        ),
    ]

    if include_ablations:
        strategies.extend(
            [
                AdaptiveMoARouter(
                    name="adaptive_no_self",
                    registry=registry,
                    client=client,
                    scorer=scorer,
                    refiner=MixtureOfJudges(
                        JudgesConfig(
                            enable_self_assessment=False,
                            enable_cross_assessment=True,
                            normalization=config.judges.normalization,
                        )
                    ),
                    ranker=LexicographicRanker(score_band_epsilon=config.ranking.score_band_epsilon),
                    stopping_policy=ScoreThresholdStopping(
                        score_threshold=config.stopping.score_threshold,
                        min_layers=config.stopping.min_layers,
                    ),
                    config=config.router,
                ),
                AdaptiveMoARouter(
                    name="adaptive_no_cross",
                    registry=registry,
                    client=client,
                    scorer=scorer,
                    refiner=MixtureOfJudges(
                        JudgesConfig(
                            enable_self_assessment=True,
                            enable_cross_assessment=False,
                            normalization=config.judges.normalization,
                        )
                    ),
                    ranker=LexicographicRanker(score_band_epsilon=config.ranking.score_band_epsilon),
                    stopping_policy=ScoreThresholdStopping(
                        score_threshold=config.stopping.score_threshold,
                        min_layers=config.stopping.min_layers,
                    ),
                    config=config.router,
                ),
            ]
        )

    return strategies


def build_ablation_strategies(
    *,
    config: AppConfig,
    registry: ModelRegistry,
    client: LLMClient,
    scorer: QueryScorer,
    include_heavy_baselines: bool = True,
    time_scale: float = 1.0,
) -> list[InferenceStrategy]:
    """Build controlled ablation strategies isolating each v2 routing improvement.

    Progression:
    1. Baselines: single_cheap, single_strong (+ optional dense_moa, sparse_moa)
    2. v1_baseline: score-only early stopping, lexicographic ranker, no quorum, no saturation dampening
    3. v1_plus_agreement: adds AgreementAwareStopping + self-score saturation dampening
    4. v1_plus_quorum_priors: adds quorum straggler cutoff + p95/reliability-aware WeightedUtilityRanker
    5. v2_full: all mechanisms combined (+ easy fast-path + unanimous aggregator bypass)
    """
    strategies: list[InferenceStrategy] = [
        SingleModelRunner(
            name="single_cheap",
            model_id=config.baselines.cheap_model_id,
            client=client,
            registry=registry,
        ),
        SingleModelRunner(
            name="single_strong",
            model_id=config.baselines.strong_model_id,
            client=client,
            registry=registry,
        ),
    ]
    if include_heavy_baselines:
        strategies.extend(
            [
                DenseMoARunner(
                    name="dense_moa",
                    client=client,
                    registry=registry,
                    aggregator_model_id=config.baselines.aggregator_model_id,
                    num_proposer_layers=2,
                ),
                SparseMoARunner(
                    name="sparse_moa",
                    client=client,
                    registry=registry,
                    judge_model_id=config.baselines.sparse_judge_model_id,
                    aggregator_model_id=config.baselines.aggregator_model_id,
                    num_proposer_layers=2,
                    models_per_layer=4,
                    keep_k=3,
                ),
            ]
        )

    v1_judges = JudgesConfig(
        enable_self_assessment=True,
        enable_cross_assessment=True,
        normalization=config.judges.normalization,
        enable_saturation_dampening=False,
    )
    v2_judges = JudgesConfig(
        enable_self_assessment=True,
        enable_cross_assessment=True,
        normalization=config.judges.normalization,
        enable_saturation_dampening=True,
        saturation_dampening_factor=config.judges.saturation_dampening_factor,
        saturated_score_cap=config.judges.saturated_score_cap,
    )

    strategies.extend(
        [
            AdaptiveMoARouter(
                name="v1_baseline",
                registry=registry,
                client=client,
                scorer=scorer,
                refiner=MixtureOfJudges(v1_judges),
                ranker=LexicographicRanker(score_band_epsilon=config.ranking.score_band_epsilon),
                stopping_policy=ScoreThresholdStopping(
                    score_threshold=0.86,
                    min_layers=1,
                ),
                config=RouterEngineConfig(
                    max_layers=3,
                    top_k_per_layer=[3, 2, 2],
                    quorum_k=None,
                    enable_easy_fast_path=False,
                    bypass_aggregator_on_unanimous_consensus=False,
                    update_posterior_quality_priors=False,
                ),
                time_scale=time_scale,
            ),
            AdaptiveMoARouter(
                name="v1_plus_agreement",
                registry=registry,
                client=client,
                scorer=scorer,
                refiner=MixtureOfJudges(v2_judges),
                ranker=LexicographicRanker(score_band_epsilon=config.ranking.score_band_epsilon),
                stopping_policy=AgreementAwareStopping(
                    score_threshold=config.stopping.score_threshold,
                    min_agreement=config.stopping.min_agreement,
                    unanimous_min_score=config.stopping.unanimous_min_score,
                    single_model_threshold=config.stopping.single_model_threshold,
                    min_layers=1,
                ),
                config=RouterEngineConfig(
                    max_layers=3,
                    top_k_per_layer=[3, 2, 2],
                    quorum_k=None,
                    enable_easy_fast_path=False,
                    bypass_aggregator_on_unanimous_consensus=False,
                    update_posterior_quality_priors=False,
                ),
                time_scale=time_scale,
            ),
            AdaptiveMoARouter(
                name="v1_plus_quorum_priors",
                registry=registry,
                client=client,
                scorer=scorer,
                refiner=MixtureOfJudges(v1_judges),
                ranker=WeightedUtilityRanker(
                    weight_quality=config.ranking.weight_quality,
                    weight_cost=config.ranking.weight_cost,
                    weight_latency=config.ranking.weight_latency,
                    weight_reliability=config.ranking.weight_reliability,
                    use_p95_latency=True,
                ),
                stopping_policy=ScoreThresholdStopping(
                    score_threshold=0.86,
                    min_layers=1,
                ),
                config=RouterEngineConfig(
                    max_layers=3,
                    top_k_per_layer=[3, 2, 2],
                    quorum_k=config.router.quorum_k or 2,
                    straggler_grace_ms=config.router.straggler_grace_ms,
                    straggler_grace_multiplier=config.router.straggler_grace_multiplier,
                    consensus_grace_ms=config.router.consensus_grace_ms,
                    enable_easy_fast_path=False,
                    bypass_aggregator_on_unanimous_consensus=False,
                    update_posterior_quality_priors=True,
                ),
                time_scale=time_scale,
            ),
            AdaptiveMoARouter(
                name="v2_full",
                registry=registry,
                client=client,
                scorer=scorer,
                refiner=MixtureOfJudges(v2_judges),
                ranker=WeightedUtilityRanker(
                    weight_quality=config.ranking.weight_quality,
                    weight_cost=config.ranking.weight_cost,
                    weight_latency=config.ranking.weight_latency,
                    weight_reliability=config.ranking.weight_reliability,
                    use_p95_latency=True,
                ),
                stopping_policy=CompositeStopping(
                    [
                        AgreementAwareStopping(
                            score_threshold=config.stopping.score_threshold,
                            min_agreement=config.stopping.min_agreement,
                            unanimous_min_score=config.stopping.unanimous_min_score,
                            single_model_threshold=config.stopping.single_model_threshold,
                            min_layers=1,
                        ),
                        BudgetAwareStopping(
                            max_cost_usd=config.stopping.max_cost_usd,
                            max_latency_ms=config.stopping.max_latency_ms,
                            min_layers=1,
                        ),
                    ],
                    mode="any",
                ),
                config=RouterEngineConfig(
                    max_layers=3,
                    top_k_per_layer=[3, 2, 2],
                    quorum_k=config.router.quorum_k or 2,
                    quorum_wait_ms=config.router.quorum_wait_ms,
                    straggler_grace_ms=config.router.straggler_grace_ms,
                    straggler_grace_multiplier=config.router.straggler_grace_multiplier,
                    consensus_grace_ms=config.router.consensus_grace_ms,
                    enable_easy_fast_path=True,
                    fast_path_min_score=config.router.fast_path_min_score,
                    fast_path_max_gap_to_best=config.router.fast_path_max_gap_to_best,
                    fast_path_max_complexity=config.router.fast_path_max_complexity,
                    bypass_aggregator_on_layer1_single_winner=True,
                    bypass_aggregator_on_unanimous_consensus=True,
                    update_posterior_quality_priors=True,
                ),
                time_scale=time_scale,
            ),
        ]
    )
    return strategies


def render_markdown_report(
    summaries: Sequence[StrategySummary],
    *,
    mode: str,
    dataset_name: str,
) -> str:
    lines = [
        "# Adaptive Multi-LLM Router Benchmark Report",
        "",
        f"- **Backend Mode:** `{mode}`",
        f"- **Dataset:** `{dataset_name}` ({summaries[0].num_items if summaries else 0} items)",
        "- **Latency Note:** Pure inference latency sums the critical path (`max` across concurrent calls per layer, excluding RPM queue wait). Wall-clock time measures actual end-to-end execution including queueing and orchestration.",
        "",
        "## Summary Comparison",
        "",
        "| Strategy | Accuracy (%) | Cost / 1k Queries ($) | Cost Savings | Mean Inf Lat (s) | P50 Inf Lat (s) | P95 Inf Lat (s) | Latency Reduction | Mean Wall (s) | Avg Calls | Early Stop (%) | Fast-Path (%) | Agg Bypass (%) | Straggler Cancel (%) | Parse Fallback (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        cost_1k = s.mean_cost_usd * 1000.0
        cost_sav = (
            f"{s.cost_savings_vs_dense_pct:+.1f}%"
            if s.cost_savings_vs_dense_pct is not None
            else "—"
        )
        lat_sav = (
            f"{s.latency_savings_vs_dense_pct:+.1f}%"
            if s.latency_savings_vs_dense_pct is not None
            else "—"
        )
        fb_str = (
            f"{s.judge_parse_fallback_rate * 100:.1f}%"
            if s.judge_parse_fallback_rate is not None
            else "n/a"
        )
        lines.append(
            f"| `{s.strategy_name}` | {s.accuracy * 100:.1f}% | ${cost_1k:.4f} | {cost_sav} | "
            f"{s.mean_latency_ms / 1000:.2f}s | {s.p50_latency_ms / 1000:.2f}s | {s.p95_latency_ms / 1000:.2f}s | "
            f"{lat_sav} | {s.mean_wall_clock_ms / 1000:.3f}s | {s.mean_llm_calls:.2f} | "
            f"{s.early_stop_rate * 100:.1f}% | {s.fast_path_rate * 100:.1f}% | "
            f"{s.aggregator_bypass_rate * 100:.1f}% | {s.straggler_cancel_rate * 100:.1f}% | {fb_str} |"
        )

    domains = sorted({d for s in summaries for d in s.per_domain_accuracy})
    if domains:
        lines.extend(["", "## Per-Domain Accuracy (%)", ""])
        header = "| Strategy | " + " | ".join(domains) + " |"
        sep = "| --- | " + " | ".join(["---:"] * len(domains)) + " |"
        lines.extend([header, sep])
        for s in summaries:
            row = " | ".join(f"{s.per_domain_accuracy.get(d, 0.0) * 100:.1f}%" for d in domains)
            lines.append(f"| `{s.strategy_name}` | {row} |")

    lines.extend(
        [
            "",
            "## Generated Charts",
            "",
            "- `pareto_cost.png` — Accuracy vs. Mean Cost per 1,000 Queries (with Pareto frontier)",
            "- `pareto_latency.png` — Accuracy vs. Mean Pure Inference Latency (with Pareto frontier)",
            "- `pareto_p95_latency.png` — Accuracy vs. P95 Pure Inference Latency (with Pareto frontier)",
            "- `domain_breakdown.png` — Per-domain accuracy comparison",
            "",
        ]
    )
    return "\n".join(lines)


def _eval_to_checkpoint_record(
    ev: ItemEvaluation,
    *,
    mode: str,
    dataset_name: str,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "dataset": dataset_name,
        "item_id": ev.item_id,
        "domain": ev.domain,
        "strategy_name": ev.strategy_name,
        "correct": ev.correct,
        "cost_usd": ev.cost_usd,
        "latency_ms": ev.latency_ms,
        "wall_clock_ms": ev.wall_clock_ms,
        "llm_calls": ev.llm_calls,
        "layers_executed": ev.layers_executed,
        "early_stopped": ev.early_stopped,
        "aggregator_model_id": ev.aggregator_model_id,
        "prediction_preview": ev.prediction_preview,
        "judge_json_calls": ev.judge_json_calls,
        "judge_parse_fallbacks": ev.judge_parse_fallbacks,
        "cancelled_stragglers": ev.cancelled_stragglers,
        "aggregator_bypassed": ev.aggregator_bypassed,
        "fast_path_used": ev.fast_path_used,
    }


def _load_checkpoint(
    path: Path,
    *,
    mode: str,
    dataset_name: str,
) -> dict[tuple[str, str], ItemEvaluation]:
    """Load previously completed (strategy_name, item_id) records for matching mode/dataset."""
    loaded: dict[tuple[str, str], ItemEvaluation] = {}
    if not path.exists():
        return loaded
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("mode") != mode or obj.get("dataset") != dataset_name:
                continue
            ev = ItemEvaluation(
                item_id=str(obj["item_id"]),
                domain=str(obj["domain"]),
                strategy_name=str(obj["strategy_name"]),
                correct=bool(obj["correct"]),
                cost_usd=float(obj["cost_usd"]),
                latency_ms=float(obj["latency_ms"]),
                wall_clock_ms=float(obj.get("wall_clock_ms", 0.0)),
                llm_calls=int(obj["llm_calls"]),
                layers_executed=int(obj["layers_executed"]),
                early_stopped=bool(obj["early_stopped"]),
                aggregator_model_id=str(obj["aggregator_model_id"]),
                prediction_preview=str(obj.get("prediction_preview", "")),
                judge_json_calls=int(obj.get("judge_json_calls", 0)),
                judge_parse_fallbacks=int(obj.get("judge_parse_fallbacks", 0)),
                cancelled_stragglers=int(obj.get("cancelled_stragglers", 0)),
                aggregator_bypassed=bool(obj.get("aggregator_bypassed", False)),
                fast_path_used=bool(obj.get("fast_path_used", False)),
            )
            loaded[(ev.strategy_name, ev.item_id)] = ev
    return loaded


class BenchmarkHarness:
    """Runs all configured strategies over a shared dataset with incremental checkpointing."""

    def __init__(self, strategies: Sequence[InferenceStrategy]) -> None:
        if not strategies:
            raise ValueError("BenchmarkHarness requires at least one strategy.")
        self.strategies = list(strategies)

    async def run(
        self,
        items: Sequence[BenchmarkItem],
        *,
        output_dir: str | Path = "results",
        mode: str = "mock",
        dataset_name: str = "benchmark_suite.jsonl",
        generate_plots: bool = True,
        checkpoint_path: str | Path | None = None,
        resume: bool = True,
        progress_callback: Callable[[ProgressEvent], None] | None = None,
        strategy_done_callback: Callable[[StrategySummary], None] | None = None,
    ) -> BenchmarkRunReport:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        ckpt_file = (
            Path(checkpoint_path) if checkpoint_path is not None else out_dir / "checkpoint.jsonl"
        )
        cached: dict[tuple[str, str], ItemEvaluation] = (
            _load_checkpoint(ckpt_file, mode=mode, dataset_name=dataset_name) if resume else {}
        )
        if not resume and ckpt_file.exists():
            ckpt_file.unlink()

        all_evals: list[ItemEvaluation] = []
        summaries: list[StrategySummary] = []

        with ckpt_file.open("a", encoding="utf-8") as ckpt_fp:
            for strategy in self.strategies:
                strat_evals: list[ItemEvaluation] = []
                total_items = len(items)
                for idx, item in enumerate(items, start=1):
                    key = (strategy.name, item.id)
                    if key in cached:
                        ev = cached[key]
                        from_ckpt = True
                    else:
                        t_item = time.perf_counter()
                        try:
                            result = await strategy.run(item.query)
                            ev = evaluate_item(item, result)
                        except TimeoutError as exc:
                            elapsed_ms = (time.perf_counter() - t_item) * 1000.0
                            ev = ItemEvaluation(
                                item_id=item.id,
                                domain=item.domain,
                                strategy_name=strategy.name,
                                correct=False,
                                cost_usd=0.0,
                                latency_ms=elapsed_ms,
                                wall_clock_ms=elapsed_ms,
                                llm_calls=1,
                                layers_executed=1,
                                early_stopped=False,
                                aggregator_model_id="timeout",
                                prediction_preview=f"TIMEOUT: {exc}"[:120],
                            )
                        from_ckpt = False
                        ckpt_fp.write(
                            json.dumps(
                                _eval_to_checkpoint_record(
                                    ev, mode=mode, dataset_name=dataset_name
                                )
                            )
                            + "\n"
                        )
                        ckpt_fp.flush()

                    strat_evals.append(ev)
                    if progress_callback is not None:
                        progress_callback(
                            ProgressEvent(
                                strategy_name=strategy.name,
                                item_index=idx,
                                total_items=total_items,
                                evaluation=ev,
                                from_checkpoint=from_ckpt,
                            )
                        )

                all_evals.extend(strat_evals)
                summary = summarize_evaluations(strategy.name, strat_evals)
                summaries.append(summary)
                if strategy_done_callback is not None:
                    strategy_done_callback(summary)

        # Annotate cost & latency savings relative to Dense MoA when present.
        dense = next((s for s in summaries if s.strategy_name == "dense_moa"), None)
        if dense is not None:
            for s in summaries:
                if dense.mean_cost_usd > 0:
                    s.cost_savings_vs_dense_pct = (
                        (dense.mean_cost_usd - s.mean_cost_usd) / dense.mean_cost_usd * 100.0
                    )
                if dense.mean_latency_ms > 0:
                    s.latency_savings_vs_dense_pct = (
                        (dense.mean_latency_ms - s.mean_latency_ms) / dense.mean_latency_ms * 100.0
                    )

        chart_paths = plot_benchmark_charts(summaries, out_dir) if generate_plots else {}

        json_path = out_dir / "benchmark_results.json"
        payload: dict[str, Any] = {
            "mode": mode,
            "dataset": dataset_name,
            "num_items": len(items),
            "summaries": [s.to_dict() for s in summaries],
            "items": [
                {
                    "item_id": e.item_id,
                    "domain": e.domain,
                    "strategy_name": e.strategy_name,
                    "correct": e.correct,
                    "cost_usd": round(e.cost_usd, 8),
                    "inference_latency_ms": round(e.latency_ms, 2),
                    "wall_clock_ms": round(e.wall_clock_ms, 2),
                    "llm_calls": e.llm_calls,
                    "layers_executed": e.layers_executed,
                    "early_stopped": e.early_stopped,
                    "judge_json_calls": e.judge_json_calls,
                    "judge_parse_fallbacks": e.judge_parse_fallbacks,
                    "cancelled_stragglers": e.cancelled_stragglers,
                    "aggregator_bypassed": e.aggregator_bypassed,
                    "fast_path_used": e.fast_path_used,
                    "aggregator_model_id": e.aggregator_model_id,
                }
                for e in all_evals
            ],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        md_path = out_dir / "benchmark_report.md"
        md_path.write_text(
            render_markdown_report(summaries, mode=mode, dataset_name=dataset_name),
            encoding="utf-8",
        )

        return BenchmarkRunReport(
            summaries=summaries,
            per_item=all_evals,
            chart_paths=chart_paths,
            json_path=json_path,
            markdown_path=md_path,
            checkpoint_path=ckpt_file,
        )
