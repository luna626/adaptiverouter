"""Command-line interface for routing, scorer calibration, benchmarking, and NIM verification."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from adaptiverouter.benchmark import (
    BenchmarkHarness,
    ProgressEvent,
    StrategySummary,
    build_ablation_strategies,
    build_default_strategies,
    grade_answer,
    load_benchmark_items,
    load_local_raw_rows,
    prepare_benchmark_slice,
    write_benchmark_jsonl,
)
from adaptiverouter.clients import MockLLMClient, OpenAICompatibleClient
from adaptiverouter.config import load_app_config
from adaptiverouter.factory import (
    build_client,
    build_registry,
    build_router,
    load_or_train_scorer,
)
from adaptiverouter.judges.prompts import build_layer1_messages
from adaptiverouter.registry import AdaptiveTelemetryPriors
from adaptiverouter.training import (
    ScorerTrainingExample,
    build_synthetic_calibration_dataset,
    load_training_examples,
    train_tfidf_scorer,
)
from adaptiverouter.types import LLMRequest

app = typer.Typer(
    name="adaptiverouter",
    help="Adaptive Multi-LLM Inference Router CLI.",
    add_completion=False,
)
console = Console()


@app.command()
def route(
    query: Annotated[str, typer.Argument(help="User prompt to route across the model pool.")],
    mode: Annotated[
        str, typer.Option(help="Execution backend: 'mock' (zero-cost) or 'live' (NIM).")
    ] = "mock",
    models_config: Annotated[
        Path, typer.Option(help="Model registry YAML.")
    ] = Path("configs/models.yaml"),
    router_config: Annotated[
        Path, typer.Option(help="Router settings YAML.")
    ] = Path("configs/router.yaml"),
) -> None:
    """Route a single query through the adaptive multi-layer router and display trace details."""
    cfg = load_app_config(models_config, router_config)
    telemetry_path = Path("artifacts/telemetry_priors.json")
    registry = build_registry(
        cfg,
        use_adaptive_telemetry=(mode == "live"),
        telemetry_path=telemetry_path if mode == "live" else None,
    )
    client = build_client(cfg, registry, mode=mode)
    router = build_router(cfg, registry=registry, client=client, mode=mode)

    async def _run() -> None:
        try:
            result = await router.route(query)
        finally:
            await client.aclose()
            if mode == "live" and isinstance(registry.priors, AdaptiveTelemetryPriors):
                registry.priors.save(telemetry_path)

        console.print(
            Panel(
                escape(result.final_answer),
                title=f"Final Answer (Aggregator: {result.aggregator_model_id})",
                border_style="cyan",
            )
        )

        table = Table(title="Layer-by-Layer Routing Trace")
        table.add_column("Layer", justify="right")
        table.add_column("Selected Models")
        table.add_column("Per-Call Latency")
        table.add_column("Self Scores")
        table.add_column("Layer Cost ($)", justify="right")
        table.add_column("Layer Inf Lat", justify="right")
        table.add_column("Stop Decision")

        for layer in result.layers:
            lat_str = ", ".join(f"{o.model_id}={o.latency_ms:.0f}ms" for o in layer.outputs)
            self_str = ", ".join(
                f"{o.model_id}={o.self_score:.2f}" if o.self_score is not None else f"{o.model_id}=n/a"
                for o in layer.outputs
            )
            stop_str = layer.stop_decision.reason if layer.stop_decision else "continue"
            table.add_row(
                str(layer.layer_index),
                ", ".join(layer.selected_models),
                lat_str,
                self_str,
                f"${layer.layer_cost_usd:.6f}",
                f"{layer.layer_latency_ms:.0f}ms",
                stop_str,
            )
        console.print(table)
        agg_lat = float(result.metadata.get("aggregator_latency_ms", 0.0))
        console.print(
            f"[bold]Totals:[/bold] calls={result.total_llm_calls} | "
            f"cost=${result.total_cost_usd:.6f} | "
            f"agg={result.aggregator_model_id} ({agg_lat:.0f}ms) | "
            f"inf_latency={result.inference_latency_ms:.0f}ms | "
            f"wall_clock={result.wall_clock_ms:.0f}ms | "
            f"parse_fallbacks={result.judge_parse_fallbacks}/{result.judge_json_calls} | "
            f"early_stopped={result.early_stopped}"
        )

    asyncio.run(_run())


@app.command("train-scorer")
def train_scorer_cmd(
    dataset: Annotated[
        Path,
        typer.Option(
            help="Calibration JSONL (either {'query', 'scores'} or {'query', 'domain', 'difficulty'})."
        ),
    ] = Path("data/calibration_queries.jsonl"),
    output: Annotated[
        Path, typer.Option(help="Destination path for saved TF-IDF bi-encoder scorer weights.")
    ] = Path("artifacts/scorer_tfidf.json"),
    models_config: Annotated[
        Path, typer.Option(help="Model registry YAML.")
    ] = Path("configs/models.yaml"),
    router_config: Annotated[
        Path, typer.Option(help="Router settings YAML.")
    ] = Path("configs/router.yaml"),
    epochs: Annotated[
        int, typer.Option(help="Training epochs for dual-contrastive + BCE calibration.")
    ] = 180,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
) -> None:
    """Train and calibrate the local pre-inference-free query scorer on macOS CPU."""
    cfg = load_app_config(models_config, router_config)
    registry = build_registry(cfg)

    raw_rows = [
        json.loads(line)
        for line in dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if raw_rows and "scores" in raw_rows[0]:
        examples = load_training_examples(dataset)
    else:
        tuples = [
            (str(r["query"]), str(r.get("domain", "general")), float(r.get("difficulty", 0.3)))
            for r in raw_rows
        ]
        examples = build_synthetic_calibration_dataset(tuples, registry, seed=seed)

    # Stratified 80/20 split by domain to measure generalization fairly across all domains.
    by_domain: dict[str, list] = {}
    for ex in examples:
        by_domain.setdefault(ex.domain, []).append(ex)
    train_ex, val_ex = [], []
    for _dom, group in sorted(by_domain.items()):
        cut = max(1, int(len(group) * 0.8))
        train_ex.extend(group[:cut])
        val_ex.extend(group[cut:])
    if not val_ex:
        val_ex = examples

    _, val_losses, report = train_tfidf_scorer(
        train_ex,
        registry.model_ids,
        embedding_dim=cfg.scorer.embedding_dim,
        epochs=epochs,
        alpha_sample_sample=cfg.scorer.alpha_sample_sample,
        num_clusters=cfg.scorer.num_clusters,
        val_examples=val_ex,
        seed=seed,
    )
    # Fit final artifact on the full calibration dataset (strictly separate from benchmark_suite.jsonl).
    scorer, losses, _ = train_tfidf_scorer(
        examples,
        registry.model_ids,
        embedding_dim=cfg.scorer.embedding_dim,
        epochs=epochs,
        alpha_sample_sample=cfg.scorer.alpha_sample_sample,
        num_clusters=cfg.scorer.num_clusters,
        seed=seed,
    )
    saved = scorer.save(output)

    console.print(f"[green]Saved calibrated scorer to[/green] {saved}")
    console.print(
        f"Final losses (full fit): total={losses['total_loss']:.4f}, "
        f"sample-LLM={losses['sample_llm_loss']:.4f}, "
        f"sample-sample={losses['sample_sample_loss']:.4f}, "
        f"bce={losses['bce_loss']:.4f} (cv_loss={val_losses['total_loss']:.4f})"
    )
    console.print(
        f"Validation diagnostics ({report.num_samples} queries): "
        f"Top-1-Hit={report.top1_hit * 100:.1f}% | "
        f"Top-3-Hit={report.top3_hit * 100:.1f}% | "
        f"Top-3-Agree={report.top3_agree * 100:.1f}% | "
        f"RMSE={report.rmse:.4f}"
    )


@app.command()
def benchmark(
    mode: Annotated[
        str, typer.Option(help="Backend mode: 'mock' (zero-cost) or 'live' (NIM).")
    ] = "mock",
    dataset: Annotated[
        Path, typer.Option(help="Evaluation JSONL file.")
    ] = Path("data/benchmark_suite.jsonl"),
    output_dir: Annotated[
        Path, typer.Option(help="Directory for reports and Pareto plots.")
    ] = Path("results"),
    models_config: Annotated[
        Path, typer.Option(help="Model registry YAML.")
    ] = Path("configs/models.yaml"),
    router_config: Annotated[
        Path, typer.Option(help="Router settings YAML.")
    ] = Path("configs/router.yaml"),
    limit: Annotated[
        int | None, typer.Option(help="Optional cap on number of evaluation items.")
    ] = None,
    include_ablations: Annotated[
        bool, typer.Option(help="Include no-self-assessment and no-cross-assessment ablations.")
    ] = False,
    suite: Annotated[
        str,
        typer.Option(
            help="Strategy suite: 'default', 'ablation' (v1->v2 controlled ablations), 'live-ablation', or 'live-hard' (lean live comparison)."
        ),
    ] = "default",
    strategies_filter: Annotated[
        str | None,
        typer.Option(
            "--strategies",
            help="Optional comma-separated subset of strategy names to run from the selected suite.",
        ),
    ] = None,
    stress_test: Annotated[
        bool,
        typer.Option(
            help="Mock mode only: inject self_score=1.00 overconfidence + 18-22s straggler spikes."
        ),
    ] = False,
    scorer_artifact: Annotated[
        Path | None,
        typer.Option(help="Optional override path for TF-IDF scorer artifact JSON."),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help="Resume from incremental checkpoint.jsonl in output-dir to avoid re-running completed calls.",
        ),
    ] = True,
    quiet: Annotated[
        bool, typer.Option("--quiet", help="Suppress per-query live progress lines.")
    ] = False,
    seed: Annotated[int, typer.Option(help="Deterministic seed for mock mode.")] = 42,
) -> None:
    """Run apples-to-apples benchmark across single-model, Dense/Sparse MoA, and Adaptive Router."""
    cfg = load_app_config(models_config, router_config)
    if scorer_artifact is not None:
        cfg.scorer.artifact_path = str(scorer_artifact)
    telemetry_path = output_dir / "telemetry_priors.json"
    seed_telemetry_path = (
        telemetry_path
        if telemetry_path.exists()
        else (
            Path("artifacts/telemetry_priors.json")
            if Path("artifacts/telemetry_priors.json").exists()
            else None
        )
    )
    use_telemetry = mode == "live" or stress_test or suite in {"ablation", "live-ablation", "live-hard"}
    registry = build_registry(
        cfg,
        use_adaptive_telemetry=use_telemetry,
        telemetry_path=seed_telemetry_path if mode == "live" else None,
    )
    items = load_benchmark_items(dataset, limit=limit)

    time_scale = 1.0
    if mode == "mock" and stress_test:
        time_scale = 0.002  # 1000ms simulated = 2ms real asyncio.sleep for authentic quorum cutoff
        client = MockLLMClient(
            registry,
            seed=seed,
            overconfident_self_score_rate=0.85,
            straggler_models={
                "nemotron-3.5-lightning-30b": (0.35, 18000.0),
                "laguna-xs-2.1": (0.35, 22000.0),
            },
            latency_sleep_scale=time_scale,
            update_priors_telemetry=True,
        )
    else:
        client = build_client(cfg, registry, mode=mode, seed=seed)

    if isinstance(client, MockLLMClient):
        client.register_tasks([it.to_mock_spec() for it in items])

    scorer = load_or_train_scorer(cfg, registry)
    if suite == "ablation":
        strategies = build_ablation_strategies(
            config=cfg,
            registry=registry,
            client=client,
            scorer=scorer,
            include_heavy_baselines=True,
            time_scale=time_scale,
        )
    elif suite == "live-ablation":
        strategies = build_ablation_strategies(
            config=cfg,
            registry=registry,
            client=client,
            scorer=scorer,
            include_heavy_baselines=False,
            time_scale=time_scale,
        )
    elif suite == "live-hard":
        all_live = build_ablation_strategies(
            config=cfg,
            registry=registry,
            client=client,
            scorer=scorer,
            include_heavy_baselines=False,
            time_scale=time_scale,
        )
        keep = {"single_cheap", "single_strong", "v1_baseline", "v2_full"}
        strategies = [s for s in all_live if s.name in keep]
    else:
        strategies = build_default_strategies(
            config=cfg,
            registry=registry,
            client=client,
            scorer=scorer,
            include_ablations=include_ablations,
        )
    if strategies_filter:
        wanted = {s.strip() for s in strategies_filter.split(",") if s.strip()}
        strategies = [s for s in strategies if s.name in wanted]
        if not strategies:
            raise typer.BadParameter(f"No matching strategies in suite '{suite}' for: {strategies_filter}")
    harness = BenchmarkHarness(strategies)

    def _on_progress(ev: ProgressEvent) -> None:
        if quiet:
            return
        e = ev.evaluation
        status = "OK" if e.correct else "MISS"
        tag = " [cached]" if ev.from_checkpoint else ""
        console.print(
            f"[{ev.strategy_name}] {ev.item_index}/{ev.total_items} {e.item_id} | "
            f"{status} | inf={e.latency_ms / 1000:.2f}s wall={e.wall_clock_ms / 1000:.2f}s | "
            f"${e.cost_usd:.5f} | calls={e.llm_calls}{tag}",
            markup=False,
            highlight=False,
        )

    def _on_strategy_done(summary: StrategySummary) -> None:
        if quiet:
            return
        console.print(
            f"[{summary.strategy_name}] DONE | "
            f"acc={summary.accuracy * 100:.1f}% | cost=${summary.total_cost_usd:.5f} | "
            f"p50={summary.p50_latency_ms / 1000:.2f}s p95={summary.p95_latency_ms / 1000:.2f}s | "
            f"avg_calls={summary.mean_llm_calls:.2f}",
            style="bold cyan",
            markup=False,
            highlight=False,
        )

    async def _run() -> None:
        try:
            report = await harness.run(
                items,
                output_dir=output_dir,
                mode=mode,
                dataset_name=dataset.name,
                generate_plots=True,
                resume=resume,
                progress_callback=_on_progress,
                strategy_done_callback=_on_strategy_done,
            )
        finally:
            await client.aclose()
            if isinstance(registry.priors, AdaptiveTelemetryPriors):
                registry.priors.save(telemetry_path)

        table = Table(title=f"Benchmark Summary ({mode}, {len(items)} items)")
        table.add_column("Strategy", style="bold")
        table.add_column("Accuracy", justify="right")
        table.add_column("Cost/1k ($)", justify="right")
        table.add_column("Cost Savings", justify="right")
        table.add_column("Mean/P50/P95 Inf", justify="right")
        table.add_column("Latency Reduction", justify="right")
        table.add_column("Wall (s)", justify="right")
        table.add_column("Calls", justify="right")
        table.add_column("Fallback", justify="right")

        for s in report.summaries:
            c_sav = (
                f"{s.cost_savings_vs_dense_pct:+.1f}%"
                if s.cost_savings_vs_dense_pct is not None
                else "—"
            )
            l_sav = (
                f"{s.latency_savings_vs_dense_pct:+.1f}%"
                if s.latency_savings_vs_dense_pct is not None
                else "—"
            )
            fb_str = (
                f"{s.judge_parse_fallback_rate * 100:.1f}%"
                if s.judge_parse_fallback_rate is not None
                else "n/a"
            )
            lat_triplet = (
                f"{s.mean_latency_ms / 1000:.2f}/"
                f"{s.p50_latency_ms / 1000:.2f}/"
                f"{s.p95_latency_ms / 1000:.2f}s"
            )
            table.add_row(
                s.strategy_name,
                f"{s.accuracy * 100:.1f}%",
                f"${s.mean_cost_usd * 1000:.4f}",
                c_sav,
                lat_triplet,
                l_sav,
                f"{s.mean_wall_clock_ms / 1000:.3f}s",
                f"{s.mean_llm_calls:.2f}",
                fb_str,
            )
        console.print(table)
        console.print(f"[green]Reports written to:[/green] {report.markdown_path} & {report.json_path}")
        if report.checkpoint_path is not None:
            console.print(f"[green]Checkpoint saved to:[/green] {report.checkpoint_path}")
        for label, path in report.chart_paths.items():
            console.print(f"  - {label}: {path}")

    asyncio.run(_run())


@app.command("prepare-dataset")
def prepare_dataset_cmd(
    benchmarks: Annotated[
        str,
        typer.Option(
            help="Comma-separated benchmarks to load: gsm8k, math500, math500_hard, arc_challenge, arc_easy, mmlu_pro, mbpp, humaneval."
        ),
    ] = "gsm8k,arc_challenge,mbpp",
    per_benchmark: Annotated[
        int, typer.Option(help="Number of verifiable items to fetch per benchmark.")
    ] = 10,
    offset: Annotated[int, typer.Option(help="Starting row offset per benchmark.")] = 0,
    output: Annotated[
        Path, typer.Option(help="Output JSONL file matching the adaptiverouter schema.")
    ] = Path("data/real_benchmark_slice.jsonl"),
    source_file: Annotated[
        Path | None,
        typer.Option(
            help="Optional local raw JSON/JSONL file to convert offline (uses first benchmark name)."
        ),
    ] = None,
) -> None:
    """Load verifiable GSM8K, ARC, or MBPP slices into the adaptiverouter JSONL format."""
    names = [b.strip() for b in benchmarks.split(",") if b.strip()]
    if not names:
        raise typer.BadParameter("Specify at least one benchmark name.")

    if source_file is not None:
        records = load_local_raw_rows(source_file, names[0], limit=per_benchmark)
        saved = write_benchmark_jsonl(records, output)
    else:
        saved, records = prepare_benchmark_slice(
            names,
            per_benchmark=per_benchmark,
            offset=offset,
            output_path=output,
        )

    console.print(f"[green]Wrote {len(records)} verifiable items to[/green] {saved}")
    by_src: dict[str, int] = {}
    for rec in records:
        src = str(rec.get("source", rec.get("domain", "unknown")))
        by_src[src] = by_src.get(src, 0) + 1
    for src, count in sorted(by_src.items()):
        console.print(f"  - {src}: {count} items")


@app.command("calibrate-live")
def calibrate_live_cmd(
    dataset: Annotated[
        Path,
        typer.Option(help="Verifiable JSONL slice for live NIM calibration."),
    ] = Path("data/live_calibration_slice.jsonl"),
    output_scorer: Annotated[
        Path, typer.Option(help="Destination path for live-calibrated TF-IDF scorer JSON.")
    ] = Path("artifacts/scorer_live_tfidf.json"),
    output_telemetry: Annotated[
        Path, typer.Option(help="Destination path for observed live NIM telemetry priors JSON.")
    ] = Path("artifacts/telemetry_priors.json"),
    checkpoint: Annotated[
        Path, typer.Option(help="Incremental checkpoint JSONL so interrupted calibration resumes.")
    ] = Path("artifacts/live_calibration_checkpoint.jsonl"),
    models_config: Annotated[
        Path, typer.Option(help="Model registry YAML.")
    ] = Path("configs/models.yaml"),
    router_config: Annotated[
        Path, typer.Option(help="Router settings YAML.")
    ] = Path("configs/router.yaml"),
    limit: Annotated[int | None, typer.Option(help="Optional cap on calibration items.")] = None,
    blend_synthetic: Annotated[
        bool,
        typer.Option(
            "--blend-synthetic/--no-blend-synthetic",
            help="Blend live NIM observations with offline calibration queries for broader vocabulary coverage.",
        ),
    ] = True,
) -> None:
    """Probe the live NVIDIA NIM model pool on a verifiable slice to calibrate scorer & tail priors."""
    cfg = load_app_config(models_config, router_config)
    registry = build_registry(cfg, use_adaptive_telemetry=True)
    items = load_benchmark_items(dataset, limit=limit)
    client = OpenAICompatibleClient(registry, cfg.provider)

    cached: dict[tuple[str, str], dict] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                cached[(str(rec["item_id"]), str(rec["model_id"]))] = rec
            except (json.JSONDecodeError, KeyError):
                continue

    async def _probe_all() -> list[ScorerTrainingExample]:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        examples: list[ScorerTrainingExample] = []
        try:
            with checkpoint.open("a", encoding="utf-8") as ckpt_fp:
                for idx, item in enumerate(items, start=1):

                    async def _probe_one(mid: str, cur_item=item, cur_idx=idx) -> tuple[str, float]:
                        key = (cur_item.id, mid)
                        if key in cached:
                            rec = cached[key]
                            ok = bool(rec["correct"])
                            lat_ms = float(rec["latency_ms"])
                            score_val = float(rec["score"])
                            registry.priors.observe(
                                mid,
                                latency_ms=lat_ms,
                                quality_score=score_val,
                                success=ok or score_val > 0.05,
                            )
                            console.print(
                                f"[cal] {cur_idx}/{len(items)} {cur_item.id} {mid} | "
                                f"{'OK' if ok else 'MISS'} | {lat_ms / 1000:.2f}s [cached]",
                                markup=False,
                                highlight=False,
                            )
                            return mid, score_val

                        try:
                            resp = await client.complete(
                                LLMRequest(
                                    model_id=mid,
                                    messages=build_layer1_messages(
                                        cur_item.query, enable_self_assessment=False
                                    ),
                                    temperature=0.1,
                                    metadata={"role": "calibrate", "layer": 1},
                                )
                            )
                            ok = grade_answer(
                                resp.text,
                                cur_item.answer,
                                cur_item.aliases,
                                test_cases=cur_item.test_cases,
                            )
                            lat_ms = resp.latency_ms
                            score_val = 0.92 if ok else (0.05 if not resp.text.strip() else 0.12)
                            registry.priors.observe(
                                mid,
                                latency_ms=lat_ms,
                                quality_score=score_val,
                                success=bool(resp.text.strip()),
                            )
                        except Exception as exc:
                            ok = False
                            lat_ms = cfg.provider.timeout_s * 1000.0
                            score_val = 0.05
                            registry.priors.observe(
                                mid, latency_ms=lat_ms, quality_score=0.05, success=False
                            )
                            console.print(
                                f"[cal] {cur_idx}/{len(items)} {cur_item.id} {mid} | ERR ({type(exc).__name__})",
                                markup=False,
                                highlight=False,
                            )

                        rec = {
                            "item_id": cur_item.id,
                            "domain": cur_item.domain,
                            "model_id": mid,
                            "correct": ok,
                            "latency_ms": round(lat_ms, 2),
                            "score": score_val,
                        }
                        ckpt_fp.write(json.dumps(rec) + "\n")
                        ckpt_fp.flush()
                        console.print(
                            f"[cal] {cur_idx}/{len(items)} {cur_item.id} {mid} | "
                            f"{'OK' if ok else 'MISS'} | {lat_ms / 1000:.2f}s",
                            markup=False,
                            highlight=False,
                        )
                        return mid, score_val

                    pairs = await asyncio.gather(*(_probe_one(mid) for mid in registry.model_ids))
                    scores = dict(pairs)
                    examples.append(
                        ScorerTrainingExample(query=item.query, scores=scores, domain=item.domain)
                    )
        finally:
            await client.aclose()
        return examples

    live_examples = asyncio.run(_probe_all())

    train_examples = list(live_examples) * 3
    cal_file = Path("data/calibration_queries.jsonl")
    if blend_synthetic and cal_file.exists():
        raw = [
            json.loads(ln)
            for ln in cal_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        tuples = [
            (r["query"], r.get("domain", "general"), float(r.get("difficulty", 0.3))) for r in raw
        ]
        train_examples.extend(build_synthetic_calibration_dataset(tuples, registry, seed=42))

    scorer, losses, report = train_tfidf_scorer(
        train_examples,
        registry.model_ids,
        embedding_dim=cfg.scorer.embedding_dim,
        alpha_sample_sample=cfg.scorer.alpha_sample_sample,
        num_clusters=cfg.scorer.num_clusters,
        val_examples=live_examples,
        seed=42,
    )
    saved_scorer = scorer.save(output_scorer)
    if isinstance(registry.priors, AdaptiveTelemetryPriors):
        registry.priors.save(output_telemetry)

    console.print(f"[green]Saved live-calibrated scorer to[/green] {saved_scorer}")
    console.print(f"[green]Saved live telemetry priors to[/green] {output_telemetry}")
    console.print(
        f"Live probe diagnostics ({report.num_samples} items): "
        f"Top-1-Hit={report.top1_hit * 100:.1f}% | Top-3-Hit={report.top3_hit * 100:.1f}% | "
        f"RMSE={report.rmse:.4f} | total_loss={losses['total_loss']:.4f}"
    )

    table = Table(title="Observed Live NVIDIA NIM Telemetry Priors")
    table.add_column("Model ID")
    table.add_column("Mean Lat (s)", justify="right")
    table.add_column("P95 Lat (s)", justify="right")
    table.add_column("Reliability", justify="right")
    table.add_column("Quality Prior", justify="right")
    for mid in registry.model_ids:
        p = registry.get_prior(mid)
        table.add_row(
            mid,
            f"{p.latency_prior_ms / 1000:.2f}s",
            f"{p.effective_p95_latency_ms / 1000:.2f}s",
            f"{p.reliability_rate * 100:.0f}%",
            f"{p.quality_prior:.2f}",
        )
    console.print(table)


@app.command("check-nim")
def check_nim(
    models_config: Annotated[
        Path, typer.Option(help="Model registry YAML.")
    ] = Path("configs/models.yaml"),
    router_config: Annotated[
        Path, typer.Option(help="Router settings YAML.")
    ] = Path("configs/router.yaml"),
    list_remote: Annotated[
        bool, typer.Option(help="Also print all live model slugs returned by /v1/models.")
    ] = False,
) -> None:
    """Verify NVIDIA NIM connectivity and confirm configured model slugs exist in /v1/models."""
    cfg = load_app_config(models_config, router_config)
    registry = build_registry(cfg)
    client = OpenAICompatibleClient(registry, cfg.provider)

    async def _run() -> None:
        try:
            remote_list = await client.list_remote_models()
            remote = set(remote_list)
        finally:
            await client.aclose()

        table = Table(title=f"NVIDIA NIM Catalog Verification ({len(remote)} live models)")
        table.add_column("Registry ID")
        table.add_column("Configured API Slug")
        table.add_column("Tier")
        table.add_column("Status")

        missing = 0
        for spec in registry.list_models():
            ok = spec.api_model in remote
            if not ok:
                missing += 1
            table.add_row(
                spec.id,
                spec.api_model,
                spec.tier.value,
                "[green]AVAILABLE[/green]" if ok else "[red]NOT FOUND (update configs/models.yaml)[/red]",
            )
        console.print(table)
        if list_remote:
            console.print("\n[bold]All live NIM slugs:[/bold]")
            for slug in remote_list:
                console.print(f"  - {slug}")
        if missing:
            raise typer.Exit(code=1)

    asyncio.run(_run())


if __name__ == "__main__":
    app()
