# Adaptive Multi-LLM Router Benchmark Report

- **Backend Mode:** `live`
- **Dataset:** `live_mixed_hard_slice.jsonl` (20 items)
- **Latency Note:** Pure inference latency sums the critical path (`max` across concurrent calls per layer, excluding RPM queue wait). Wall-clock time measures actual end-to-end execution including queueing and orchestration.

## Summary Comparison

| Strategy | Accuracy (%) | Cost / 1k Queries ($) | Cost Savings | Mean Inf Lat (s) | P50 Inf Lat (s) | P95 Inf Lat (s) | Latency Reduction | Mean Wall (s) | Avg Calls | Early Stop (%) | Fast-Path (%) | Agg Bypass (%) | Straggler Cancel (%) | Parse Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 90.0% | $0.2097 | — | 11.29s | 11.86s | 24.54s | — | 11.289s | 1.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `single_strong` | 75.0% | $1.1439 | — | 28.25s | 20.87s | 60.11s | — | 28.252s | 1.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `v1_baseline` | 90.0% | $2.2383 | — | 42.72s | 42.24s | 76.05s | — | 72.784s | 3.05 | 95.0% | 0.0% | 10.0% | 0.0% | 4.7% |
| `v2_full` | 95.0% | $1.0292 | — | 23.63s | 13.96s | 59.62s | — | 31.938s | 1.75 | 100.0% | 20.0% | 100.0% | 70.0% | 2.9% |

## Per-Domain Accuracy (%)

| Strategy | coding | logic | math | science_bio | simple_general |
| --- | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 100.0% | 75.0% | 100.0% | 50.0% | 100.0% |
| `single_strong` | 100.0% | 50.0% | 66.7% | 50.0% | 100.0% |
| `v1_baseline` | 100.0% | 50.0% | 100.0% | 100.0% | 100.0% |
| `v2_full` | 100.0% | 75.0% | 100.0% | 100.0% | 100.0% |

## Generated Charts

- `pareto_cost.png` — Accuracy vs. Mean Cost per 1,000 Queries (with Pareto frontier)
- `pareto_latency.png` — Accuracy vs. Mean Pure Inference Latency (with Pareto frontier)
- `pareto_p95_latency.png` — Accuracy vs. P95 Pure Inference Latency (with Pareto frontier)
- `domain_breakdown.png` — Per-domain accuracy comparison
