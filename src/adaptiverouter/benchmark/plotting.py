"""Publication-quality Cost/Latency Pareto frontier and domain breakdown plots."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless backend safe for macOS terminals and CI.
import matplotlib.pyplot as plt
import numpy as np

from adaptiverouter.benchmark.evaluator import StrategySummary


def compute_pareto_frontier(
    points: Sequence[tuple[str, float, float]],
) -> list[tuple[str, float, float]]:
    """Return non-dominated points maximizing y (accuracy) while minimizing x (cost/latency)."""
    ordered = sorted(points, key=lambda p: (p[1], -p[2]))
    frontier: list[tuple[str, float, float]] = []
    best_y = -1.0
    for name, x, y in ordered:
        if y > best_y + 1e-9:
            frontier.append((name, x, y))
            best_y = y
    return frontier


def _style_for_strategy(name: str) -> tuple[str, str, int]:
    if name.startswith("adaptive_no_"):
        return ("#9467bd", "X", 95)
    if name == "v2_full":
        return ("#1f77b4", "*", 170)
    if name.startswith("v1_"):
        return ("#17becf", "o", 110)
    if name.startswith("adaptive"):
        return ("#1f77b4", "o", 115)
    if name == "dense_moa":
        return ("#d62728", "s", 110)
    if name == "sparse_moa":
        return ("#ff7f0e", "D", 100)
    if name == "single_strong":
        return ("#2ca02c", "^", 120)
    if name == "single_cheap":
        return ("#7f7f7f", "v", 110)
    return ("#8c564b", "P", 100)


def _compute_label_offsets(
    points: Sequence[tuple[str, float, float]],
) -> dict[str, tuple[int, int]]:
    """Assign clean non-overlapping text offsets (in points) for clustered points."""
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    x_span = max(max(xs) - min(xs), 1e-6)
    y_span = max(max(ys) - min(ys), 1e-6)

    candidate_offsets = [
        (10, 8),
        (10, -14),
        (-10, 8),
        (-10, -14),
        (12, 24),
        (12, -26),
        (-12, 24),
        (-12, -26),
        (14, 38),
        (-14, 38),
    ]
    placed_boxes: list[tuple[float, float]] = []
    offsets: dict[str, tuple[int, int]] = {}

    # Place labels deterministically ordered by x then y.
    for name, x, y in sorted(points, key=lambda p: (p[1], p[2])):
        nx = x / x_span
        ny = y / y_span
        chosen = candidate_offsets[0]
        for dx, dy in candidate_offsets:
            shift_x = 0.11 if dx > 0 else -0.11
            tx = nx + shift_x + (dx / 450.0)
            ty = ny + (dy / 220.0)
            collision = any(
                abs(tx - px) < 0.22 and abs(ty - py) < 0.095 for px, py in placed_boxes
            )
            if not collision:
                chosen = (dx, dy)
                placed_boxes.append((tx, ty))
                break
        else:
            shift_x = 0.11 if chosen[0] > 0 else -0.11
            placed_boxes.append((nx + shift_x, ny + chosen[1] / 220.0))
        offsets[name] = chosen
    return offsets


def _plot_pareto_scatter(
    summaries: Sequence[StrategySummary],
    *,
    x_getter,
    x_label: str,
    title: str,
    out_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9.4, 5.8), dpi=160)
    points: list[tuple[str, float, float]] = []

    for s in summaries:
        x_val = float(x_getter(s))
        y_val = s.accuracy * 100.0
        points.append((s.strategy_name, x_val, y_val))
        color, marker, size = _style_for_strategy(s.strategy_name)
        ax.scatter(
            x_val,
            y_val,
            c=color,
            marker=marker,
            s=size,
            edgecolors="white",
            linewidths=1.2,
            zorder=4,
            label=s.strategy_name,
        )

    offsets = _compute_label_offsets(points)
    for name, x_val, y_val in points:
        dx, dy = offsets[name]
        ha = "left" if dx >= 0 else "right"
        ax.annotate(
            name,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
            arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.7},
            zorder=5,
        )

    # Highlight Pareto frontier across primary strategies (excluding ablations if desired).
    primary_points = [p for p in points if not p[0].startswith("adaptive_no_")]
    frontier = compute_pareto_frontier(primary_points or points)
    if len(frontier) >= 2:
        fx = [p[1] for p in frontier]
        fy = [p[2] for p in frontier]
        ax.plot(
            fx,
            fy,
            linestyle="--",
            color="#1f77b4",
            linewidth=1.8,
            alpha=0.85,
            zorder=3,
            label="Pareto Frontier",
        )

    ax.set_xlabel(x_label, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.set_ylim(max(0.0, min(p[2] for p in points) - 8.0), min(105.0, max(p[2] for p in points) + 8.0))
    ax.margins(x=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_benchmark_charts(
    summaries: Sequence[StrategySummary],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Generate Cost, Mean Inference Latency, P95 Inference Latency, and Domain charts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cost_plot = _plot_pareto_scatter(
        summaries,
        x_getter=lambda s: s.mean_cost_usd * 1000.0,  # USD per 1,000 queries for readability
        x_label="Mean Cost per 1,000 Queries (USD)",
        title="Accuracy vs. Cost Pareto Frontier",
        out_path=out / "pareto_cost.png",
    )

    latency_plot = _plot_pareto_scatter(
        summaries,
        x_getter=lambda s: s.mean_latency_ms / 1000.0,
        x_label="Mean Pure Inference Latency per Query (s)",
        title="Accuracy vs. Mean Inference Latency Pareto Frontier",
        out_path=out / "pareto_latency.png",
    )

    p95_latency_plot = _plot_pareto_scatter(
        summaries,
        x_getter=lambda s: s.p95_latency_ms / 1000.0,
        x_label="P95 Pure Inference Latency per Query (s)",
        title="Accuracy vs. P95 Inference Latency Pareto Frontier",
        out_path=out / "pareto_p95_latency.png",
    )

    # Per-domain breakdown comparing core baselines vs adaptive router.
    preferred = [
        "single_cheap",
        "single_strong",
        "dense_moa",
        "v1_baseline",
        "adaptive_balanced",
        "v2_full",
    ]
    by_name = {s.strategy_name: s for s in summaries}
    chosen = [by_name[n] for n in preferred if n in by_name]
    if len(chosen) < 2:
        chosen = list(summaries[:4])

    domains = sorted({d for s in chosen for d in s.per_domain_accuracy})
    domain_plot = out / "domain_breakdown.png"
    if domains:
        fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=160)
        x = np.arange(len(domains))
        width = 0.78 / len(chosen)
        palette = ["#7f7f7f", "#2ca02c", "#d62728", "#1f77b4", "#ff7f0e"]

        for idx, s in enumerate(chosen):
            vals = [s.per_domain_accuracy.get(d, 0.0) * 100.0 for d in domains]
            offset = (idx - (len(chosen) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=s.strategy_name,
                color=palette[idx % len(palette)],
                edgecolor="white",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(domains, fontsize=10)
        ax.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold")
        ax.set_title("Per-Domain Accuracy Comparison", fontsize=12, fontweight="bold", pad=12)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        ax.legend(frameon=False, ncol=min(4, len(chosen)), loc="upper center")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        fig.savefig(domain_plot)
        plt.close(fig)

    return {
        "pareto_cost": cost_plot,
        "pareto_latency": latency_plot,
        "pareto_p95_latency": p95_latency_plot,
        "domain_breakdown": domain_plot,
    }
