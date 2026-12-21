# Experiment index

The original comparison used 20 development pages for tuning and 200 held-out pages for confirmation. Follow-up experiments reused those pages. Compare each candidate with its own paired baseline.

| Study | Finding | Evidence |
|---|---|---|
| [BF16, scheduler budget and FP8](bench/) | FP8 delivered 54–58% more answers/s than BF16 at four clients. A larger BF16 token budget had no consistent benefit. | [Runs](results/baseline/README.md) · [Paired results](results/baseline/comparisons.json) |
| [Matched profiling](matched_profile/) | On 20 development pages, mean server prefill fell from 201 to 125 ms and decode from 253 to 149 ms with FP8. The intervals overlap across concurrent requests. | [Activity breakdown](results/profiling/activity.csv) |
| [Prefill CUDA graphs](prefill_graph/) | Broader capture sizes reduced throughput in all three pairs, by 1.15% on the geometric mean. | [Pairs](results/prefill/paired-comparisons.csv) · [Quality](results/prefill/quality.json) |
| [Encoder compilation](encoder_compile/) and [compatible endpoint](encoder_compile_compatible/) | The original 8,192-token endpoint conflicted with the 2,048-token scheduler budget. With both arms at 2,048, compilation improved geometric-mean throughput by 6.14%. Most of the gain came from one pair. | [Pairs](results/encoder/paired-comparisons.csv) · [Comparison](results/encoder/comparison.json) |
| [NVFP4 startup](nvfp4/), [recovery](nvfp4_recovery/) and [unprofiled follow-up](nvfp4_followup/) | After recovery, NVFP4 ran 28.28% faster on the geometric mean but lost 0.0231 ANLS and 3.5 percentage points of exact match. It failed the quality guardrail. | [Pairs](results/nvfp4/all-paired-measures.csv) · [Quality](results/nvfp4/quality.json) |
| [KV cache at eight clients](kv_capacity/) | Doubling the pool to 1,536 MiB eliminated 28 preemptions. P95 latency rose in all three pairs. The first pair includes a 4.009 s pause. | [Pairs](results/kv-cache/talk-table.csv) · [Quality](results/kv-cache/quality.json) |

For this workload the supported choice remains the official FP8 checkpoint with a 2,048-token scheduler budget and a 768 MiB KV pool. The encoder study changed the compile endpoint in both arms, so it cannot establish a gain over the original FP8 configuration.

[Reproduce the main comparison](docs/reproduction.md) · [Scoring rules](docs/scoring.md) · [Project overview](README.md)
