# Serving experiment

The workload is one English question per packaged page from the original DocVQA validation release. Twenty development examples support selection and profiling. Held-out examples receive predictions only after the matrix freezes. Stable IDs, source documents, image bytes, reference aliases and selection order are recorded before inference.

| Arm | Development intervention | Evidence and selection |
|---|---|---|
| B0 | Resident BF16, default resolved scheduler token ceiling | Characterize one server configuration at client concurrency 1, 2 and 4. Prefer the highest feasible concurrency. |
| S1 | Change the per-step token ceiling, with its dependent scheduled-token ceiling | Compare at most two distinct alternatives on the same 20 questions at C*. Select the highest completed throughput passing the guardrail. Keep one feasible negative comparison if all regress. |
| Q1 | Official block-FP8 language checkpoint, baseline scheduler | Require equal rendered inputs, matching prompt usage, resident parameters, resolved kernel evidence and a real image response. |
| G1 | Development fallback enabling vision encoder CUDA graphs | Require actual replay counts and record eager fallbacks and capture budgets with the same inputs. |

All arms use the same vLLM build, runner, chat order, greedy parameters, output reserve, CPU image processor, decoder attention backend, context, sequence limit, block size and explicit BF16 KV byte budget. Prefix caching, multimodal processor caching, extensible KV and CPU weight offload are disabled. The environment fixes WSL2 pin memory and leaves the obsolete model runner selector unset. The worker records actual captures, weight location and cache capacity. Dataset and resource-derived values are recorded in the workload file. [Request contract](../configs/request.json) · [Runtime controls](../configs/runtime.json) · [Workload](../configs/workload.json)

The release adds the scheduler budget to the dynamic compilation range even when the caller supplies range endpoints. The common worker sets the same supported compilation range field before model and device initialization in every arm. It records native and applied endpoints. Prefill-token and decode-request graph sizes are explicit, and comparisons check resolved captures before timing. [Worker](../bench/worker.py) · [Pinned range resolution](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/vllm.py)

Preparation verifies and preloads the exact image bytes and builds canonical HTTP bodies. Four development pages span processed sizes for warm-up. Each client slot submits its next prepared request immediately after a terminal outcome. Client timestamps use a monotonic nanosecond clock. The harness buffers SSE payloads and normalized outputs until the workload finishes. Downloads, startup, graph capture, warm-up, preparation, profiling and scoring are outside primary timing. [Client](../bench/replay.py)

Confirmation uses three fresh-process repetitions with one shared seeded sample order per repetition and rotated arm order. Completed requests per second is the primary performance measure. Compare p95 latency, output length, failures, memory and failure-inclusive quality alongside it. Evaluate quality after averaging repetitions within each example. Resample UCSF source documents for paired quality intervals. Record each repetition and preserve failed attempts. [Scoring](scoring.md)

## Development evidence and final design

B0 completed all 20 pages at each tested concurrency. Completed throughput rose from 5.09 requests/s at one client to 6.44 at two and 7.63 at four. P95 answer-ready latency rose from 0.279 s to 0.443 s and 0.897 s respectively. C* is four. The same four development images warm each process in three passes at concurrency 1, 2 and 4. Capture, warm-up and startup stay outside the measured interval. [Load characterization](../results/baseline/load.json)

The separate five-question profile recorded mean server prefill of 106.3 ms and decode of 45.9 ms. The encoder calls, including input transfers, took 13.8–40.8 ms on their CUDA stream. This supports measuring how the token ceiling shares input work across concurrent pages. The traces do not by themselves identify encoder launch overhead as the dominant cost, so the official FP8 comparison has priority. [Profile](../results/profiling/activity.csv)

The resolved baseline budget is 2,048 tokens. The two alternatives are 4,096 and 8,192. vLLM derives encoder input and temporary encoder-cache token limits from this ceiling as well. The reusable processor cache remains disabled and the persistent decoder KV pool stays at 805,306,368 bytes in 85 blocks. Three repetitions of 200 questions per selected arm use an identical sample order within each repetition. At B0's development rate, 200 requests would take about 26 seconds of serving time per run. Fresh process startup is additional. [Candidate settings](../configs/development_candidates.json)

Development selected S1 at 8,192 tokens for a negative confirmation. Its 7.45 completed requests/s was below B0 and above the 4,096 candidate. Q1 reached 12.04 completed requests/s and passed the provisional quality guardrail. Its worker verified the official FP8 revision and selected language-layer kernel. The frozen order is B0/S1/Q1, Q1/B0/S1, then S1/Q1/B0. [Decision artifacts](../results/baseline/tune.json) · [Frozen confirmation matrix](../configs/final_comparison.yaml) · [Configuration differences](../configs/condition_diffs.json)
