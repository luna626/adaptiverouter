"""Verifiable task loading, grading, and summary metric computation."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from adaptiverouter.clients.mock import MockTaskSpec
from adaptiverouter.types import RoutingResult


@dataclass(frozen=True)
class BenchmarkItem:
    id: str
    domain: str
    query: str
    answer: str
    aliases: list[str] = field(default_factory=list)
    difficulty: float = 0.3
    distractors: list[str] = field(default_factory=list)
    source: str = ""
    test_cases: list[str] = field(default_factory=list)

    def to_mock_spec(self) -> MockTaskSpec:
        return MockTaskSpec(
            query=self.query,
            domain=self.domain,
            answer=self.answer,
            difficulty=self.difficulty,
            distractors=self.distractors,
        )


def load_benchmark_items(path: str | Path, limit: int | None = None) -> list[BenchmarkItem]:
    items: list[BenchmarkItem] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(
                BenchmarkItem(
                    id=str(obj["id"]),
                    domain=str(obj.get("domain", "general")),
                    query=str(obj["query"]),
                    answer=str(obj["answer"]),
                    aliases=[str(a) for a in obj.get("aliases", [])],
                    difficulty=float(obj.get("difficulty", 0.3)),
                    distractors=[str(d) for d in obj.get("distractors", [])],
                    source=str(obj.get("source", "")),
                    test_cases=[str(t) for t in obj.get("test_cases", [])],
                )
            )
            if limit is not None and len(items) >= limit:
                break
    return items


def _normalize_text(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _extract_candidate_answer(prediction: str) -> tuple[str, bool]:
    """Return (extracted_candidate, has_explicit_final_marker)."""
    # Prefer the LAST explicit "Final Answer: ..." line if multiple appear.
    matches = list(re.finditer(r"final\s+answer\s*[:\-]\s*(.+)", prediction, flags=re.I))
    if matches:
        return matches[-1].group(1).strip().splitlines()[0].strip(), True
    idx = prediction.rfind(r"\boxed{")
    if idx != -1:
        start = idx + len(r"\boxed{")
        depth = 1
        pos = start
        while pos < len(prediction) and depth > 0:
            if prediction[pos] == "{":
                depth += 1
            elif prediction[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return prediction[start : pos - 1].strip(), True
    return prediction.strip(), False


def _extract_mcq_letter(text: str) -> str | None:
    cleaned = text.strip().strip("*`\"' ")
    m = re.match(r"^(?:option\s+)?\(?([A-Ja-j])\)?(?:[\.\):]\s+.*)?$", cleaned, flags=re.I)
    if m and len(cleaned) <= 80:
        return m.group(1).upper()
    return None


def _normalize_math_expr(text: str) -> str:
    """Canonicalize simple LaTeX/numeric expressions (e.g. $70,000, \\frac{3}{4}, 70000.0)."""
    s = text.strip()
    if s.startswith(r"\boxed{") and s.endswith("}"):
        s = s[len(r"\boxed{") : -1].strip()
    s = s.strip("$`* ").rstrip(".!?;:")
    if "=" in s and len(s) <= 48:
        s = s.split("=")[-1].strip().strip("$ ")
    s = s.replace(",", "")
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", "").replace(r"\!", "").replace(r"\ ", "")
    s = re.sub(r"\s+", "", s).lower()
    return s


def _try_parse_rational(expr: str) -> float | None:
    """Parse integer, decimal, or simple integer fraction a/b into a float for comparison."""
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", expr):
        try:
            return float(expr)
        except ValueError:
            return None
    m = re.fullmatch(r"([+-]?\d+)/([+-]?\d+)", expr)
    if m:
        den = int(m.group(2))
        if den != 0:
            return int(m.group(1)) / float(den)
    return None


def _extract_python_code(prediction: str) -> str:
    blocks = [
        b.strip()
        for b in re.findall(r"```(?:python)?\s*(.*?)```", prediction, flags=re.S | re.I)
        if b.strip()
    ]
    for blk in blocks:
        if "def " in blk:
            return blk
    if blocks:
        return blocks[0]
    cleaned = re.sub(r"^\s*final\s+answer\s*[:\-]\s*", "", prediction, flags=re.I)
    if "def " in cleaned:
        lines = cleaned.splitlines()
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith(("def ", "import ", "from ", "@", "class ")):
                return "\n".join(lines[i:]).strip()
    return cleaned.strip()


def grade_python_tests(prediction: str, test_cases: Sequence[str], *, timeout_s: float = 3.0) -> bool:
    """Execute extracted Python code against MBPP/HumanEval assertions in an isolated subprocess."""
    code = _extract_python_code(prediction)
    if "def " not in code:
        return False
    # Execute candidate with __name__='candidate' so model-authored __main__ demo blocks
    # do not interfere with official benchmark assertions.
    runner = (
        "import json, sys\n"
        "p = json.loads(sys.stdin.read())\n"
        "ns = {'__name__': 'candidate'}\n"
        "exec(compile(p['code'], '<candidate>', 'exec'), ns, ns)\n"
        "exec(compile(p['tests'], '<tests>', 'exec'), ns, ns)\n"
    )
    payload = json.dumps({"code": code, "tests": "\n".join(test_cases)})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def grade_answer(
    prediction: str,
    ground_truth: str,
    aliases: Sequence[str] = (),
    *,
    test_cases: Sequence[str] = (),
) -> bool:
    """Verify whether prediction matches ground_truth, accepted aliases, or Python unit tests."""
    if test_cases and "def " in prediction:
        return grade_python_tests(prediction, test_cases)

    cand_raw, has_explicit = _extract_candidate_answer(prediction)
    cand_norm = _normalize_text(cand_raw)
    cand_math = _normalize_math_expr(cand_raw)
    cand_num = _try_parse_rational(cand_math)
    cand_mcq = _extract_mcq_letter(cand_raw)
    full_norm = _normalize_text(prediction)

    # Single-letter MCQ ground truth (A–J): grade strictly via extracted letter/candidate
    # so letters like "I" or "A" in reasoning prose never trigger false positives.
    gt_stripped = ground_truth.strip()
    if len(gt_stripped) == 1 and gt_stripped.upper() in "ABCDEFGHIJ":
        expected_letter = gt_stripped.upper()
        if cand_mcq is not None:
            return cand_mcq == expected_letter
        # Also allow matching the last short line if no explicit Final Answer marker.
        if not has_explicit:
            lines = [ln.strip() for ln in prediction.splitlines() if ln.strip()]
            if lines:
                tail_mcq = _extract_mcq_letter(lines[-1])
                if tail_mcq is not None:
                    return tail_mcq == expected_letter
        for alias in aliases:
            a_norm = _normalize_text(alias)
            if a_norm and len(a_norm) > 2 and a_norm in cand_norm:
                return True
        return False

    targets = [ground_truth, *aliases]
    for target in targets:
        t_norm = _normalize_text(target)
        if not t_norm:
            continue
        if cand_norm == t_norm:
            return True
        if cand_norm.rstrip(".!,;:") == t_norm.rstrip(".!,;:"):
            return True
        t_math = _normalize_math_expr(target)
        if cand_math and t_math and cand_math == t_math:
            return True
        if cand_num is not None:
            t_num = _try_parse_rational(t_math)
            if t_num is not None and abs(cand_num - t_num) <= 1e-6:
                return True
        if re.fullmatch(r"[a-z0-9]+", t_norm):
            pattern = rf"(?<![a-z0-9]){re.escape(t_norm)}(?![a-z0-9])"
            if re.search(pattern, cand_norm):
                return True
            if not has_explicit and re.search(pattern, full_norm):
                return True
        else:
            if t_norm in cand_norm:
                return True
            if not has_explicit and t_norm in full_norm:
                return True
    return False


@dataclass
class ItemEvaluation:
    item_id: str
    domain: str
    strategy_name: str
    correct: bool
    cost_usd: float
    latency_ms: float
    wall_clock_ms: float
    llm_calls: int
    layers_executed: int
    early_stopped: bool
    aggregator_model_id: str
    prediction_preview: str
    judge_json_calls: int = 0
    judge_parse_fallbacks: int = 0
    cancelled_stragglers: int = 0
    aggregator_bypassed: bool = False
    fast_path_used: bool = False


@dataclass
class StrategySummary:
    strategy_name: str
    num_items: int
    accuracy: float
    mean_cost_usd: float
    total_cost_usd: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_wall_clock_ms: float
    p50_wall_clock_ms: float
    p95_wall_clock_ms: float
    mean_llm_calls: float
    mean_layers: float
    early_stop_rate: float
    judge_json_calls: int
    judge_parse_fallbacks: int
    judge_parse_fallback_rate: float | None
    per_domain_accuracy: dict[str, float]
    straggler_cancel_rate: float = 0.0
    aggregator_bypass_rate: float = 0.0
    fast_path_rate: float = 0.0
    cost_savings_vs_dense_pct: float | None = None
    latency_savings_vs_dense_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "num_items": self.num_items,
            "accuracy": round(self.accuracy, 4),
            "mean_cost_usd": round(self.mean_cost_usd, 8),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "mean_inference_latency_ms": round(self.mean_latency_ms, 2),
            "p50_inference_latency_ms": round(self.p50_latency_ms, 2),
            "p95_inference_latency_ms": round(self.p95_latency_ms, 2),
            "mean_wall_clock_ms": round(self.mean_wall_clock_ms, 2),
            "p50_wall_clock_ms": round(self.p50_wall_clock_ms, 2),
            "p95_wall_clock_ms": round(self.p95_wall_clock_ms, 2),
            "mean_llm_calls": round(self.mean_llm_calls, 2),
            "mean_layers": round(self.mean_layers, 2),
            "early_stop_rate": round(self.early_stop_rate, 4),
            "straggler_cancel_rate": round(self.straggler_cancel_rate, 4),
            "aggregator_bypass_rate": round(self.aggregator_bypass_rate, 4),
            "fast_path_rate": round(self.fast_path_rate, 4),
            "judge_json_calls": self.judge_json_calls,
            "judge_parse_fallbacks": self.judge_parse_fallbacks,
            "judge_parse_fallback_rate": (
                round(self.judge_parse_fallback_rate, 4)
                if self.judge_parse_fallback_rate is not None
                else None
            ),
            "per_domain_accuracy": {
                k: round(v, 4) for k, v in sorted(self.per_domain_accuracy.items())
            },
            "cost_savings_pct": (
                round(self.cost_savings_vs_dense_pct, 2)
                if self.cost_savings_vs_dense_pct is not None
                else None
            ),
            "latency_reduction_pct": (
                round(self.latency_savings_vs_dense_pct, 2)
                if self.latency_savings_vs_dense_pct is not None
                else None
            ),
        }


def evaluate_item(item: BenchmarkItem, result: RoutingResult) -> ItemEvaluation:
    correct = grade_answer(
        result.final_answer,
        item.answer,
        item.aliases,
        test_cases=item.test_cases,
    )
    layers_executed = int(result.metadata.get("layers_executed", len(result.layers) or 1))
    inf_lat = result.inference_latency_ms if result.inference_latency_ms > 0 else result.total_latency_ms
    return ItemEvaluation(
        item_id=item.id,
        domain=item.domain,
        strategy_name=result.strategy_name,
        correct=correct,
        cost_usd=result.total_cost_usd,
        latency_ms=inf_lat,
        wall_clock_ms=result.wall_clock_ms,
        llm_calls=result.total_llm_calls,
        layers_executed=layers_executed,
        early_stopped=result.early_stopped,
        aggregator_model_id=result.aggregator_model_id,
        prediction_preview=result.final_answer[:120],
        judge_json_calls=result.judge_json_calls,
        judge_parse_fallbacks=result.judge_parse_fallbacks,
        cancelled_stragglers=result.cancelled_stragglers,
        aggregator_bypassed=result.aggregator_bypassed,
        fast_path_used=result.fast_path_used,
    )


def summarize_evaluations(
    strategy_name: str,
    evals: Sequence[ItemEvaluation],
) -> StrategySummary:
    if not evals:
        raise ValueError(f"No evaluations recorded for strategy {strategy_name}")

    costs = np.asarray([e.cost_usd for e in evals], dtype=np.float64)
    lats = np.asarray([e.latency_ms for e in evals], dtype=np.float64)
    walls = np.asarray([e.wall_clock_ms for e in evals], dtype=np.float64)
    calls = np.asarray([e.llm_calls for e in evals], dtype=np.float64)
    layers = np.asarray([e.layers_executed for e in evals], dtype=np.float64)
    acc = float(np.mean([1.0 if e.correct else 0.0 for e in evals]))
    early_rate = float(np.mean([1.0 if e.early_stopped else 0.0 for e in evals]))
    straggler_rate = float(np.mean([1.0 if e.cancelled_stragglers > 0 else 0.0 for e in evals]))
    bypass_rate = float(np.mean([1.0 if e.aggregator_bypassed else 0.0 for e in evals]))
    fast_rate = float(np.mean([1.0 if e.fast_path_used else 0.0 for e in evals]))

    total_json = sum(e.judge_json_calls for e in evals)
    total_fallbacks = sum(e.judge_parse_fallbacks for e in evals)
    fallback_rate = (total_fallbacks / float(total_json)) if total_json > 0 else None

    domain_buckets: dict[str, list[float]] = defaultdict(list)
    for e in evals:
        domain_buckets[e.domain].append(1.0 if e.correct else 0.0)
    per_domain = {d: float(np.mean(vals)) for d, vals in domain_buckets.items()}

    return StrategySummary(
        strategy_name=strategy_name,
        num_items=len(evals),
        accuracy=acc,
        mean_cost_usd=float(np.mean(costs)),
        total_cost_usd=float(np.sum(costs)),
        mean_latency_ms=float(np.mean(lats)),
        p50_latency_ms=float(np.percentile(lats, 50)),
        p95_latency_ms=float(np.percentile(lats, 95)),
        mean_wall_clock_ms=float(np.mean(walls)),
        p50_wall_clock_ms=float(np.percentile(walls, 50)),
        p95_wall_clock_ms=float(np.percentile(walls, 95)),
        mean_llm_calls=float(np.mean(calls)),
        mean_layers=float(np.mean(layers)),
        early_stop_rate=early_rate,
        judge_json_calls=total_json,
        judge_parse_fallbacks=total_fallbacks,
        judge_parse_fallback_rate=fallback_rate,
        per_domain_accuracy=per_domain,
        straggler_cancel_rate=straggler_rate,
        aggregator_bypass_rate=bypass_rate,
        fast_path_rate=fast_rate,
    )
