# Adaptive Multi-LLM Router Benchmark Report

- **Backend Mode:** `mock`
- **Dataset:** `benchmark_mixed_suite.jsonl` (60 items)
- **Latency Note:** Pure inference latency sums the critical path (`max` across concurrent calls per layer, excluding RPM queue wait). Wall-clock time measures actual end-to-end execution including queueing and orchestration.

## Summary Comparison

| Strategy | Accuracy (%) | Cost / 1k Queries ($) | Cost Savings | Mean Inf Lat (s) | P50 Inf Lat (s) | P95 Inf Lat (s) | Latency Reduction | Mean Wall (s) | Avg Calls | Early Stop (%) | Fast-Path (%) | Agg Bypass (%) | Straggler Cancel (%) | Parse Fallback (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 53.3% | $0.0283 | +99.1% | 0.72s | 0.71s | 0.87s | +97.2% | 0.002s | 1.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `single_strong` | 91.7% | $0.5395 | +82.2% | 1.21s | 1.22s | 1.38s | +95.3% | 0.003s | 1.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `dense_moa` | 98.3% | $3.0383 | +0.0% | 26.05s | 24.56s | 44.69s | +0.0% | 0.056s | 13.00 | 0.0% | 0.0% | 0.0% | 0.0% | n/a |
| `sparse_moa` | 100.0% | $2.4045 | +20.9% | 23.91s | 25.14s | 43.07s | +8.2% | 0.051s | 9.00 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `v1_baseline` | 96.7% | $1.0989 | +63.8% | 9.66s | 2.96s | 24.25s | +62.9% | 0.023s | 4.00 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `v1_plus_agreement` | 95.0% | $1.1713 | +61.4% | 9.78s | 3.13s | 24.25s | +62.5% | 0.023s | 4.13 | 98.3% | 0.0% | 0.0% | 0.0% | 0.0% |
| `v1_plus_quorum_priors` | 88.3% | $0.8535 | +71.9% | 2.25s | 2.20s | 2.86s | +91.4% | 0.008s | 3.77 | 100.0% | 0.0% | 0.0% | 23.3% | 0.0% |
| `v2_full` | 93.3% | $0.7633 | +74.9% | 2.55s | 1.34s | 4.09s | +90.2% | 0.009s | 2.95 | 98.3% | 18.3% | 71.7% | 23.3% | 0.0% |

## Per-Domain Accuracy (%)

| Strategy | coding | logic | math | reading_qa | science_bio | simple_general |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_cheap` | 60.0% | 40.0% | 40.0% | 60.0% | 30.0% | 90.0% |
| `single_strong` | 80.0% | 100.0% | 90.0% | 90.0% | 90.0% | 100.0% |
| `dense_moa` | 100.0% | 100.0% | 90.0% | 100.0% | 100.0% | 100.0% |
| `sparse_moa` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `v1_baseline` | 100.0% | 90.0% | 100.0% | 100.0% | 100.0% | 90.0% |
| `v1_plus_agreement` | 100.0% | 80.0% | 100.0% | 100.0% | 100.0% | 90.0% |
| `v1_plus_quorum_priors` | 90.0% | 80.0% | 100.0% | 100.0% | 70.0% | 90.0% |
| `v2_full` | 90.0% | 80.0% | 100.0% | 90.0% | 100.0% | 100.0% |

## Generated Charts

- `pareto_cost.png` — Accuracy vs. Mean Cost per 1,000 Queries (with Pareto frontier)
- `pareto_latency.png` — Accuracy vs. Mean Pure Inference Latency (with Pareto frontier)
- `pareto_p95_latency.png` — Accuracy vs. P95 Pure Inference Latency (with Pareto frontier)
- `domain_breakdown.png` — Per-domain accuracy comparison
