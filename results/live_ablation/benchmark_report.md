# Adaptive Multi-LLM Router Benchmark Report

- **Backend Mode:** `live`
- **Dataset:** `real_benchmark_slice.jsonl` (12 items)
- **Latency Note:** Pure inference latency sums the critical path (`max` across concurrent calls per layer, excluding RPM queue wait). Wall-clock time measures actual end-to-end execution including queueing and orchestration.

## Summary Comparison

| Strategy | Accuracy (%) | Cost / 1k Queries ($) | Cost Savings | Mean Inf Lat (s) | P50 Inf Lat (s) | P95 Inf Lat (s) | Latency Reduction | Mean Wall (s) | Avg Calls | Early Stop (%) | Fast-Path (%) | Agg Bypass (%) | Straggler Cancel (%) | Parse Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 91.7% | $0.0471 | — | 4.88s | 3.50s | 12.80s | — | 4.882s | 1.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `single_strong` | 100.0% | $0.3409 | — | 4.00s | 3.28s | 8.54s | — | 4.000s | 1.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `v1_baseline` | 91.7% | $1.6218 | — | 33.76s | 20.10s | 103.31s | — | 33.766s | 4.17 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `v1_plus_agreement` | 100.0% | $1.3978 | — | 21.16s | 14.22s | 46.75s | — | 31.170s | 4.00 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `v1_plus_quorum_priors` | 100.0% | $1.0026 | — | 12.30s | 8.69s | 26.94s | — | 12.647s | 3.33 | 100.0% | 0.0% | 0.0% | 66.7% | 0.0% |
| `v2_full` | 100.0% | $0.2946 | — | 7.94s | 3.95s | 23.85s | — | 8.270s | 1.92 | 100.0% | 25.0% | 100.0% | 58.3% | 0.0% |

## Per-Domain Accuracy (%)

| Strategy | coding | math | science_bio | simple_general |
| --- | ---: | ---: | ---: | ---: |
| `single_cheap` | 100.0% | 66.7% | 100.0% | 100.0% |
| `single_strong` | 100.0% | 100.0% | 100.0% | 100.0% |
| `v1_baseline` | 66.7% | 100.0% | 100.0% | 100.0% |
| `v1_plus_agreement` | 100.0% | 100.0% | 100.0% | 100.0% |
| `v1_plus_quorum_priors` | 100.0% | 100.0% | 100.0% | 100.0% |
| `v2_full` | 100.0% | 100.0% | 100.0% | 100.0% |

## Generated Charts

- `pareto_cost.png` — Accuracy vs. Mean Cost per 1,000 Queries (with Pareto frontier)
- `pareto_latency.png` — Accuracy vs. Mean Pure Inference Latency (with Pareto frontier)
- `pareto_p95_latency.png` — Accuracy vs. P95 Pure Inference Latency (with Pareto frontier)
- `domain_breakdown.png` — Per-domain accuracy comparison
