"""Apples-to-apples benchmarking, dataset loaders, evaluation, and Pareto plotting."""

from adaptiverouter.benchmark.datasets import (
    BENCHMARK_SPECS,
    fetch_hf_rows,
    load_local_raw_rows,
    normalize_benchmark_rows,
    prepare_benchmark_slice,
    write_benchmark_jsonl,
)
from adaptiverouter.benchmark.evaluator import (
    BenchmarkItem,
    ItemEvaluation,
    StrategySummary,
    evaluate_item,
    grade_answer,
    grade_python_tests,
    load_benchmark_items,
    summarize_evaluations,
)
from adaptiverouter.benchmark.harness import (
    BenchmarkHarness,
    BenchmarkRunReport,
    ProgressEvent,
    build_ablation_strategies,
    build_default_strategies,
    render_markdown_report,
)
from adaptiverouter.benchmark.plotting import compute_pareto_frontier, plot_benchmark_charts

__all__ = [
    "BENCHMARK_SPECS",
    "BenchmarkHarness",
    "BenchmarkItem",
    "BenchmarkRunReport",
    "ItemEvaluation",
    "ProgressEvent",
    "StrategySummary",
    "build_ablation_strategies",
    "build_default_strategies",
    "compute_pareto_frontier",
    "evaluate_item",
    "fetch_hf_rows",
    "grade_answer",
    "grade_python_tests",
    "load_benchmark_items",
    "load_local_raw_rows",
    "normalize_benchmark_rows",
    "plot_benchmark_charts",
    "prepare_benchmark_slice",
    "render_markdown_report",
    "summarize_evaluations",
    "write_benchmark_jsonl",
]
