# Adaptive Multi-LLM Router Benchmark Report

- **Backend Mode:** `live`
- **Dataset:** `live_mixed_hard_40.jsonl` (40 items)
- **Latency Note:** Pure inference latency sums the critical path (`max` across concurrent calls per layer, excluding RPM queue wait). Wall-clock time measures actual end-to-end execution including queueing and orchestration.

## Summary Comparison

| Strategy | Accuracy (%) | Cost / 1k Queries ($) | Cost Savings | Mean Inf Lat (s) | P50 Inf Lat (s) | P95 Inf Lat (s) | Latency Reduction | Mean Wall (s) | Avg Calls | Early Stop (%) | Fast-Path (%) | Agg Bypass (%) | Straggler Cancel (%) | Parse Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 87.5% | $0.1880 | — | 11.45s | 8.46s | 27.91s | — | 11.621s | 1.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `single_strong` | 85.0% | $1.1459 | — | 20.31s | 11.92s | 60.01s | — | 20.311s | 1.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `v1_baseline` | 95.0% | $2.3169 | — | 42.03s | 40.88s | 76.05s | — | 61.786s | 3.40 | 97.5% | 0.0% | 5.0% | 0.0% | 3.1% |
| `v2_full` | 97.5% | $0.8374 | — | 16.89s | 10.33s | 58.58s | — | 23.099s | 1.70 | 100.0% | 20.0% | 100.0% | 75.0% | 1.5% |

## Per-Domain Accuracy (%)

| Strategy | coding | logic | math | science_bio | simple_general |
| --- | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 77.8% | 66.7% | 100.0% | 75.0% | 100.0% |
| `single_strong` | 100.0% | 50.0% | 84.6% | 75.0% | 100.0% |
| `v1_baseline` | 100.0% | 66.7% | 100.0% | 100.0% | 100.0% |
| `v2_full` | 100.0% | 83.3% | 100.0% | 100.0% | 100.0% |

## Generated Charts

- `pareto_cost.png` — Accuracy vs. Mean Cost per 1,000 Queries (with Pareto frontier)
- `pareto_latency.png` — Accuracy vs. Mean Pure Inference Latency (with Pareto frontier)
- `pareto_p95_latency.png` — Accuracy vs. P95 Pure Inference Latency (with Pareto frontier)
- `domain_breakdown.png` — Per-domain accuracy comparison
