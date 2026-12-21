# DocVQA confirmation figures

Campaign `48e12effa48d494d8b7abb7565f75258` used three fresh processes per configuration, the same 200 questions per repetition, and four concurrent clients. B0 used BF16 at a 2,048-token scheduler budget, S1 used BF16 at 8,192, and Q1 used the official FP8 variant at 2,048. [Per-run evidence](../baseline/runs.jsonl) · [Frozen design](../../configs/final_comparison.yaml)

| Export | Caption |
|---|---|
| [Throughput](completed_per_s.png) | Each point is one run. Q1 completed 11.33–11.67 requests/s. B0 completed 7.21–7.56 and S1 completed 7.29–7.52. |
| [Answer-ready latency](p95_ready_s.png) | Each point is the 95th percentile from HTTP submission to validated answer in one run. Q1 reached 0.524–0.580 s, B0 reached 0.841–0.907 s and S1 reached 0.842–0.862 s. |
| [Answer quality](outcome_anls.png) | Failure-inclusive ANLS uses a 0–1 scale. Every expected page contributes. Mean scores across repetitions were 0.9593 for B0, 0.9589 for S1 and 0.9637 for Q1. |
| [Paired quality change](48e12effa48d494d8b7abb7565f75258-quality-change.png) | Points show candidate minus baseline in percentage points. Intervals use 2,000 bootstrap draws of the 171 source documents, with repetitions averaged per page. The dashed line marks the predeclared one-point loss threshold for the observed mean. |
| [Device memory](peak_device_mib.png) | Each point is the highest whole-device reading from a 250 ms sampler, including desktop graphics. Q1 used 14,656–14,713 MiB, B0 used 21,317–21,333 MiB and S1 used 21,885–22,002 MiB. |

The report command regenerates the four run-level figures. The post-run audit regenerates the paired quality figure from the retained comparisons. [Commands](../../README.md) · [Report](../baseline/README.md) · [Paired statistics](../baseline/comparisons.json)
