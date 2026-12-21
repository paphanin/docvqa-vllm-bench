# DocVQA serving measurements

The primary clock starts at streaming HTTP submission and ends after answer validation. Throughput counts completed answers over the entire workload makespan. The latency columns describe completed requests. ANLS and exact match use the fixed expected denominator and range from 0 to 1.

| Stage | Config | Rep | C | Complete / expected | Fail / cap | p50 ready s | p95 ready s | Complete/s | Outcome ANLS | Outcome EM | Prompt / output tokens | Peak device MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke | B0 | 0 | 1 | 1 / 1 | 0 / 0 | 0.160 | 0.160 | 6.266 | 1.000 | 1.000 | 304 / 3 | 20613 |
| smoke | B0 | 0 | 1 | 10 / 10 | 0 / 0 | 0.187 | 0.261 | 5.245 | 0.998 | 0.900 | 9747 / 52 | 20885 |
| smoke | B0 | 0 | 1 | 20 / 20 | 0 / 0 | 0.195 | 0.270 | 4.936 | 0.999 | 0.950 | 20168 / 115 | 20945 |
| load | B0 | 0 | 1 | 20 / 20 | 0 / 0 | 0.196 | 0.279 | 5.086 | 0.999 | 0.950 | 20168 / 115 | 20997 |
| load | B0 | 0 | 2 | 20 / 20 | 0 / 0 | 0.306 | 0.443 | 6.437 | 1.000 | 1.000 | 20168 / 114 | 20937 |
| load | B0 | 0 | 4 | 20 / 20 | 0 / 0 | 0.470 | 0.897 | 7.633 | 0.999 | 0.950 | 20168 / 115 | 21246 |
| profile | B0 | 0 | 1 | 5 / 5 | 0 / 0 | 0.184 | 0.266 | 5.538 | 0.996 | 0.800 | 4504 / 26 | 20951 |
| scheduler | S1 | 0 | 4 | 20 / 20 | 0 / 0 | 0.486 | 0.871 | 7.273 | 1.000 | 1.000 | 20168 / 114 | 21275 |
| scheduler | S1 | 0 | 4 | 20 / 20 | 0 / 0 | 0.462 | 0.913 | 7.453 | 0.999 | 0.950 | 20168 / 115 | 21856 |
| variant | Q1 | 0 | 4 | 20 / 20 | 0 / 0 | 0.315 | 0.486 | 12.041 | 1.000 | 1.000 | 20168 / 114 | 14646 |
| confirm | B0 | 1 | 4 | 200 / 200 | 0 / 0 | 0.513 | 0.841 | 7.561 | 0.959 | 0.880 | 206872 / 1307 | 21317 |
| confirm | S1 | 1 | 4 | 200 / 200 | 0 / 0 | 0.512 | 0.842 | 7.515 | 0.959 | 0.875 | 206872 / 1302 | 21921 |
| confirm | Q1 | 1 | 4 | 200 / 200 | 0 / 0 | 0.330 | 0.580 | 11.670 | 0.966 | 0.895 | 206872 / 1304 | 14713 |
| confirm | Q1 | 2 | 4 | 200 / 200 | 0 / 0 | 0.338 | 0.524 | 11.585 | 0.964 | 0.895 | 206872 / 1308 | 14656 |
| confirm | B0 | 2 | 4 | 200 / 200 | 0 / 0 | 0.530 | 0.902 | 7.320 | 0.959 | 0.880 | 206872 / 1307 | 21322 |
| confirm | S1 | 2 | 4 | 200 / 200 | 0 / 0 | 0.537 | 0.846 | 7.326 | 0.959 | 0.875 | 206872 / 1305 | 22002 |
| confirm | S1 | 3 | 4 | 200 / 200 | 0 / 0 | 0.526 | 0.862 | 7.288 | 0.959 | 0.875 | 206872 / 1304 | 21885 |
| confirm | Q1 | 3 | 4 | 200 / 200 | 0 / 0 | 0.338 | 0.574 | 11.328 | 0.961 | 0.890 | 206872 / 1309 | 14664 |
| confirm | B0 | 3 | 4 | 200 / 200 | 0 / 0 | 0.539 | 0.907 | 7.210 | 0.959 | 0.875 | 206872 / 1302 | 21333 |
| profile | Q1 | 0 | 4 | 4 / 4 | 0 / 0 | 0.378 | 0.403 | 9.824 | 1.000 | 1.000 | 4205 / 26 | 14397 |

## Held-out comparison

Campaign `48e12effa48d494d8b7abb7565f75258` used fresh processes and the same request order within each repetition.

| Configuration | Repetitions | Throughput range, completed/s | p95 range, s | Mean outcome ANLS | Mean outcome EM | Mean output tokens / request | Loaded weights, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 3 | 7.210–7.561 | 0.841–0.907 | 0.9593 | 0.8783 | 6.53 | 16.49 |
| S1 | 3 | 7.288–7.515 | 0.842–0.862 | 0.9589 | 0.8750 | 6.52 | 16.63 |
| Q1 | 3 | 11.328–11.670 | 0.524–0.580 | 0.9637 | 0.8933 | 6.54 | 10.07 |

- S1 passed the quality guardrail. Candidate/B0 throughput ratios ranged from 0.994 to 1.011. Paired mean ANLS change was -0.0004, with a 95% document-bootstrap interval of [-0.0011454753722794958, 0.0]. [Page-level gains and losses](S1-paired.jsonl)
- Q1 passed the quality guardrail. Candidate/B0 throughput ratios ranged from 1.543 to 1.583. Paired mean ANLS change was +0.0044, with a 95% document-bootstrap interval of [-0.00413547150976509, 0.016468229500649457]. [Page-level gains and losses](Q1-paired.jsonl)

The dataset consists of project-defined English subsets of the labeled validation release. The display shared the GPU. Results apply to closed-loop short-answer serving at the recorded concurrency.

[All run metrics, including HTTP completion, time to first content, failure durations and raw text scores](runs.jsonl) · [Paired comparisons](comparisons.json) · [Retained blocked attempts](blocked.json)
