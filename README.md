# Adaptive Multi-LLM Inference Router (`adaptiverouter`)

A clean, modular, production-oriented multi-LLM inference router implementing pre-inference-free query scoring, complexity-aware Layer-1 fast-pathing, quorum-bounded Mixture-of-Agents collaboration with Mixture-of-Judges posterior refinement, tail-latency-aware model ranking, and SLA-bounded agreement stopping—adapted with neutral production abstractions from *RouteMoA: Dynamic Routing without Pre-Inference Boosts Efficient Mixture-of-Agents* (Wang et al., ACL 2026, arXiv:2601.18130).

---

## Architecture Overview

```text
User Query x
   │
   ▼
[1] Pre-Inference-Free Query Scorer  s_1 = sigmoid(scale * h(x)^T k_j + b_j)
   │  • 0 LLM calls; local CPU TF-IDF + 8 structural complexity features (or mDeBERTaV3-base)
   │  • Low-complexity / OOV safeguard prevents heavy-model bias on simple unseen queries
   ▼
[2] Layer-Wise Collaborative Loop (l = 1 .. L_max)
   ├── Dynamic Layer-1 Fast-Path:
   │     • Low-complexity queries (<= 0.30) filter eligible small models first,
   │       then pick top utility model (1 LLM call, bypasses aggregation)
   ├── Multi-Objective Model Ranker (WeightedUtilityRanker / LexicographicRanker):
   │     • Balances quality score, token cost, rolling mean/p95 latency, and reliability
   │       backed by AdaptiveTelemetryPriors (sliding window + Bayesian shrinkage)
   ├── Quorum-Bounded Parallel Dispatch (async RPM + concurrency limiter):
   │     • Proceeds after quorum_k (2/3) + grace window (500ms unanimous / scaled cap)
   │     • Bounded quorum_wait_ms (25s) once >= 1 proposer finishes so stalled peers don't hang
   │     • Cancels stragglers; records right-censored latency (reliability penalized on stalls/errors)
   ├── Posterior Refinement — Mixture of Judges + LaTeX-Safe JSON Parser (0 extra calls):
   │     • Layer 1: self_score in same JSON pass -> s_2 = U(s_1, s_1^self)
   │     • Layer l >= 2: self_score + selective top-1 peer_scores -> s_{l+1} = U(s_1, s_l^self, s_{l-1}^cross)
   │     • Saturation dampening attenuates flat 0.95–1.00 self-scores by 85%
   │     • LaTeX-safe JSON decoder repairs unescaped \frac/\cdot/\boxed and restores control chars
   └── Composite Early Stopping (AgreementAwareStopping OR BudgetAwareStopping):
         • Requires posterior confidence AND canonical answer consensus (numeric, MCQ A–J,
           docstring-stripped AST + isolated python3 -I functional equivalence on assertions/doctests)
         • Hard SLA guard halts extra proposer layers at cumulative >= 35s or >= $0.0045
   │
   ▼
[3] Final Aggregation Stage (with Guarded Bypass & Ordered Failover)
   • Bypasses aggregator on Layer-1 fast-path, unanimous multi-model consensus, or clean
     non-budget-only single survivor
   • Otherwise top-ranked aggregator synthesizes final answer (ordered failover #1 -> #2 -> best proposer)
```

### Key Decoupled Extension Points

Every policy layer sits behind a clean Python `Protocol` so custom strategies can be injected without modifying the orchestrator:

| Component | Protocol | Built-in Implementations |
| :--- | :--- | :--- |
| **Operational Priors** | `PriorsProvider` | `StaticRegistryPriors`, `TelemetryEMAPriors`, `AdaptiveTelemetryPriors` (sliding-window mean+p95, reliability EWMA, Bayesian shrinkage, JSON persistence) |
| **Query Scorer** | `QueryScorer` | `TfidfBiEncoderScorer` (TF-IDF + complexity features + OOV anchor), `TransformerBiEncoderScorer` (`mDeBERTaV3-base`), `PriorFallbackScorer` |
| **Posterior Judges** | `ScoreRefiner` | `MixtureOfJudges` (self/cross toggles, saturation dampening), LaTeX-safe `parser.py`, canonical + isolated Python functional `agreement.py` |
| **Model Ranking** | `ModelRanker` | `WeightedUtilityRanker` (quality, cost, p95 latency, reliability), `LexicographicRanker` (epsilon band) |
| **Early Stopping** | `EarlyStoppingPolicy` | `AgreementAwareStopping`, `BudgetAwareStopping`, `CompositeStopping`, `ScoreThresholdStopping`, `ConvergenceStopping` |
| **LLM Backend** | `LLMClient` | `OpenAICompatibleClient` (NVIDIA NIM, RPM + concurrency + hard timeout + reasoning `max_tokens` floor), `MockLLMClient` (deterministic + stress injectors) |

---

## Benchmark Results

### 1. 40-Item Harder Mixed-Traffic Live NVIDIA NIM Benchmark

Evaluated on [`data/live_mixed_hard_40.jsonl`](data/live_mixed_hard_40.jsonl) (**12 Level-4/5 MATH-500, 12 diverse 10-option MMLU-Pro, 8 HumanEval, 8 simple queries**; 2.5% resolution per item) across a 6-model live NIM pool under a 60s per-request SLA. Full report: [`results/live_hard_40/benchmark_report.md`](results/live_hard_40/benchmark_report.md).

| Strategy | Accuracy | Cost / 1k | Mean Inf Lat | P50 Inf Lat | P95 Inf Lat | Mean Wall | Avg Calls | Fast-Path | Agg Bypass | Straggler Cancel | Parse Fallback |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 87.5% (35/40) | $0.1880 | 11.45s | 8.46s | 27.91s | 11.62s | 1.00 | 0.0% | 0.0% | 0.0% | n/a |
| `single_strong` | 85.0% (34/40) | $1.1459 | 20.31s | 11.92s | 60.01s | 20.31s | 1.00 | 0.0% | 0.0% | 0.0% | n/a |
| `v1_baseline` | 95.0% (38/40) | $2.3169 | 42.03s | 40.88s | 76.05s | 61.79s | 3.40 | 0.0% | 5.0% | 0.0% | 3.1% |
| **`v2_full`** | **97.5% (39/40)** | **$0.8374** | **16.89s** | **10.33s** | **58.58s** | **23.10s** | **1.70** | **20.0%** | **100.0%** | **75.0%** | **1.5%** |

- **Strictly dominates `single_strong` on every axis:** +12.5 pts accuracy, -26.9% cost, -16.8% mean latency, -13.3% P50, and lower P95.
- **Strictly dominates `v1_baseline` on every axis:** +2.5 pts accuracy, -63.9% cost, -74.7% P50, -23.0% P95, -62.6% wall-clock, half the calls (1.70 vs. 3.40), and 1.5% parse fallback (1/67 JSON calls).
- **Clean 2-point Pareto frontier with `single_cheap`:** +10.0 pts accuracy (80% error reduction: 5 misses -> 1 miss) for +$0.65/1k and +1.87s median latency, with 8/8 (100%) simple queries taking the 1-call fast-path at $0.00003–$0.00005.

<p align="center">
  <img src="results/live_hard_40/pareto_cost.png" alt="40-Item Live NIM Accuracy vs Cost Pareto Frontier" width="49%" />
  <img src="results/live_hard_40/pareto_p95_latency.png" alt="40-Item Live NIM Accuracy vs P95 Latency Pareto Frontier" width="49%" />
</p>

### 2. 60-Item Mock Stress-Test Ablation (Overconfidence + Straggler Injection)

Evaluated on [`data/benchmark_mixed_suite.jsonl`](data/benchmark_mixed_suite.jsonl) with 85% saturated `self_score=1.00` injection and 18–22s straggler spikes on two models. Full report: [`results/mock_ablation/benchmark_report.md`](results/mock_ablation/benchmark_report.md) (standard 12-item live ablation: [`results/live_ablation/benchmark_report.md`](results/live_ablation/benchmark_report.md)).

| Strategy | Accuracy | Cost / 1k | Cost Savings | P50 Inf Lat | P95 Inf Lat | Latency Reduction | Avg Calls | Fast-Path | Agg Bypass | Straggler Cancel |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 53.3% | $0.0283 | +99.1% | 0.71s | 0.87s | +97.2% | 1.00 | 0.0% | 0.0% | 0.0% |
| `single_strong` | 91.7% | $0.5395 | +82.2% | 1.22s | 1.38s | +95.3% | 1.00 | 0.0% | 0.0% | 0.0% |
| `dense_moa` | 98.3% | $3.0383 | +0.0% | 24.56s | 44.69s | +0.0% | 13.00 | 0.0% | 0.0% | 0.0% |
| `sparse_moa` | 100.0% | $2.4045 | +20.9% | 25.14s | 43.07s | +8.2% | 9.00 | 0.0% | 0.0% | 0.0% |
| `v1_baseline` | 96.7% | $1.0989 | +63.8% | 2.96s | 24.25s | +62.9% | 4.00 | 0.0% | 0.0% | 0.0% |
| `v1_plus_quorum_priors` | 88.3% | $0.8535 | +71.9% | 2.20s | 2.86s | +91.4% | 3.77 | 0.0% | 0.0% | 23.3% |
| **`v2_full`** | **93.3%** | **$0.7633** | **+74.9%** | **1.34s** | **4.09s** | **+90.2%** | **2.95** | **18.3%** | **71.7%** | **23.3%** |

---

## Evaluation Audit & Billing Sensitivity

Trace-level audit of the 40-item live benchmark isolates *where* routing gains come from and bounds billing sensitivity under straggler cancellation:

- **Failure-mode attribution:** Against `single_strong` (85.0%), **5/6 misses were hard 60s SLA timeouts** (34/35 = 97.1% conditional accuracy on completed calls vs. `v2_full`'s 39/40 = 97.5% with 0/40 timeouts)—so the +12.5 pt live lift is primarily **tail-latency hedging and SLA resilience** while matching completed-call quality at lower cost and latency. Against `single_cheap` (87.5%), **4/5 misses were genuine reasoning errors**, so the +10.0 pt lift is predominantly **reasoning capability**.
- **Cancelled-straggler billing sensitivity:** Across 38 cancelled in-flight calls (30/40 queries), `v2_full` remains cheaper than `single_strong` ($1.15/1k unadjusted; ~$1.31/1k if its 5 timeouts are billed) under realistic disconnect billing (**$0.91–$1.01/1k** prefill-only; **$1.10/1k** prefill + 50% partial output).
- **Verified bypass paths & post-audit hardening:** All 40/40 aggregation bypasses came from intentional paths (**8** fast-path, **22** unanimous consensus, **10** clean single-survivors, **0** non-unanimous SLA stops). Two surgical `router.py` guards were added *after* the 40-item live run (zero effect on the 40-item score since all 10 single-survivors had zero parse fallbacks and 10/10 accuracy; guards malformed/budget-only single survivors and prevents false reliability penalties on healthy slow peers in future runs).

<details>
<summary><strong>Detailed 40-item exit breakdown &amp; cancelled-call billing sensitivity table</strong></summary>

#### `v2_full` 40-Item Exit / Aggregation-Bypass Breakdown (68 Completed Calls = 1.70 Avg)
| Exit / Bypass Path | Queries | Share | Accuracy | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Layer-1 Fast-Path** | 8 / 40 | 20.0% | 8/8 (100%) | All 8 simple queries (`mixed-simple-01..08`), 1 small-model call, 0 cancellations. |
| **Multi-Model Unanimous Consensus** | 22 / 40 | 55.0% | 21/22 (95.5%) | 19 at Layer 1 (2/2 agreed, 3rd cancelled after 500ms grace) + 3 at Layer 2 (`humaneval-91/113` OK, `mmlu_pro-5651` MISS). |
| **Layer-1 Single-Survivor Fallback** | 10 / 40 | 25.0% | 10/10 (100%) | 8 cancelled 2 stalled peers at `quorum_wait_ms = 25s`; 2 had both peers hit 60s timeout (`prealgebra-1139`, `mmlu_pro-1592`). |
| **Non-Unanimous SLA Stop** | 0 / 40 | 0.0% | — | Non-unanimous multi-model SLA stops intentionally route through the final aggregator. |

#### Cancelled-Straggler Billing Sensitivity (38 Cancelled Calls, ~294 Est. Input Tokens/Call)
| Billing Assumption on Cancelled Calls | Added Cost / 1k | Adjusted `v2_full` / 1k | vs. `single_strong` ($1.1459/1k) |
| :--- | ---: | ---: | :--- |
| Reported (completed calls only) | +$0.0000 | **$0.8374** | -26.9% cheaper |
| Prefill-only (mid-tier blend $0.25/1M input) | +$0.0699 | **$0.9073** | -20.8% cheaper |
| Prefill-only (worst-case 100% `super-120b` $0.60/1M) | +$0.1678 | **$1.0052** | -12.3% cheaper |
| Prefill + 50% partial output (at `v2_full` hard-call mean) | +$0.2629 | **$1.1004** | -4.0% cheaper |
| Extreme upper bound: 100% full output billed (disconnect ignored) | +$0.5259 | **$1.3633** | +19.0% above unadjusted (-41.2% vs. `v1_baseline`) |

#### Post-Audit `router.py` Hardening (Applied After the 40-Item Live Run)
1. **Single-survivor bypass guard:** Requires `not parse_fallback` and non-budget-only stopping before skipping aggregation on a lone Layer-1 survivor.
2. **Right-censored cancellation telemetry:** Post-consensus cancellations record a right-censored latency bound (`max(2 * elapsed, 3 * straggler_grace_ms)`) with `success=None`, reserving `success=False` reliability penalties for genuine errors, timeouts, and `quorum_timed_out` stalls.

</details>

---

## Local Setup (Apple Silicon macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional deep-learning scorer dependencies (for `mDeBERTaV3-base` local MPS/CPU inference or GPU training):

```bash
pip install -e ".[ml]"
```

### Live NVIDIA NIM Setup

1. Copy `.env.example` to `.env` and add your API key from [build.nvidia.com](https://build.nvidia.com/):
   ```bash
   cp .env.example .env
   # Edit .env and set NVIDIA_API_KEY=nvapi-...
   ```
2. Verify connectivity and inspect live NIM model slugs against `configs/models.yaml`:
   ```bash
   adaptiverouter check-nim --list-remote
   ```
   The client enforces an async sliding-window RPM limiter (`rpm_limit=36`), concurrency semaphore (`max_concurrency=4`), strict per-request timeout, reasoning `max_tokens` floor, and exponential backoff + `Retry-After` handling on HTTP 429/5xx.

---

## Quickstart CLI

```bash
# 1. Calibrate the local TF-IDF+complexity scorer on CPU (<1s) or live on NVIDIA NIM
adaptiverouter train-scorer
adaptiverouter calibrate-live --dataset data/live_calibration_slice.jsonl

# 2. Route a single query (mock or live NIM with per-layer trace & latency breakdown)
adaptiverouter route "Compute the derivative of f(x) = 4x^3 - 5x at x = 2." --mode mock
adaptiverouter route "Compute the derivative of f(x) = 4x^3 - 5x at x = 2." --mode live

# 3. Prepare a verifiable slice (supports gsm8k, math500, math500_hard, arc_challenge, arc_easy, mmlu_pro, mbpp, humaneval)
adaptiverouter prepare-dataset \
  --benchmarks math500_hard,mmlu_pro,humaneval \
  --per-benchmark 6 \
  --output data/live_mixed_hard_slice.jsonl

# 4. Run 60-item mock stress-test ablation (overconfidence + 18–22s stragglers)
adaptiverouter benchmark \
  --mode mock \
  --dataset data/benchmark_mixed_suite.jsonl \
  --suite ablation \
  --stress-test \
  --output-dir results/mock_ablation \
  --no-resume --quiet

# 5. Run resumable live NIM benchmarks (suites: default | ablation | live-ablation | live-hard; optional --strategies filter)
#    (a) Run against the slice generated in Step 3:
adaptiverouter benchmark \
  --mode live \
  --dataset data/live_mixed_hard_slice.jsonl \
  --suite live-hard \
  --scorer-artifact artifacts/scorer_live_tfidf.json \
  --output-dir results/live_hard \
  --resume

#    (b) Or reproduce the full 40-item live benchmark reported above:
adaptiverouter benchmark \
  --mode live \
  --dataset data/live_mixed_hard_40.jsonl \
  --suite live-hard \
  --scorer-artifact artifacts/scorer_live_tfidf.json \
  --output-dir results/live_hard_40 \
  --resume
```

---

## Optional: Training the Transformer Scorer on Kaggle T4 x2

NVIDIA T4 GPUs do not support native `bfloat16`. `scripts/train_scorer_kaggle.py` strictly uses FP16 AMP (`torch.float16` + `GradScaler`) on CUDA (with automatic `DataParallel` on T4 x2) and exports portable FP32 head + encoder weights that load cleanly on Apple Silicon macOS (MPS or CPU):

```bash
python scripts/train_scorer_kaggle.py \
  --dataset data/calibration_queries.jsonl \
  --backbone microsoft/mdeberta-v3-base \
  --output-dir artifacts/scorer_mdeberta \
  --epochs 8 \
  --batch-size 16 \
  --fp16
```

Download `artifacts/scorer_mdeberta/` to your Mac and update `configs/router.yaml`:

```yaml
scorer:
  backend: transformer
  artifact_path: artifacts/scorer_mdeberta
```

---

## Layering a Custom Extension (Example)

```python
from adaptiverouter.config import load_app_config
from adaptiverouter.factory import build_router
from adaptiverouter.types import RoutingState, StopDecision

class MarginConfidenceStopping:
    """Stop early only when top-1 leads top-2 by a clear margin AND exceeds min_score."""

    def __init__(self, min_score: float = 0.80, min_margin: float = 0.12) -> None:
        self.min_score = min_score
        self.min_margin = min_margin

    def evaluate(self, state: RoutingState) -> StopDecision:
        ranked = sorted(state.current_scores.values(), reverse=True)
        top1 = ranked[0] if ranked else 0.0
        margin = (ranked[0] - ranked[1]) if len(ranked) >= 2 else top1
        stop = state.layer_index >= state.max_layers or (
            top1 >= self.min_score and margin >= self.min_margin
        )
        return StopDecision(
            should_stop=stop,
            reason=f"top1={top1:.3f}, margin={margin:.3f}",
            confidence=top1,
            policy_name="margin_confidence",
        )

cfg = load_app_config()
router = build_router(cfg, stopping_policy=MarginConfidenceStopping(), mode="mock")
```

---

## Running Tests & Linting

```bash
ruff check src tests scripts
pytest -v
```
