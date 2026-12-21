# docvqa-vllm-bench

How fast can a single RTX 5090 answer questions about document images? This benchmark serves one page and one question per request with Qwen3-VL-8B-Instruct and vLLM.

**The official FP8 checkpoint completed 54–58% more answers per second than BF16** at four concurrent clients. It cut p95 answer-ready latency by 261–378 ms and passed the [quality guardrail](docs/scoring.md). Raising the BF16 scheduler budget from 2,048 to 8,192 tokens changed throughput by −0.6% to +1.1% across the three pairs.

[Experiment index](STATUS.md) · [Per-run results](results/baseline/README.md) · [Methodology](docs/methodology.md) · [Reproduction guide](docs/reproduction.md)

## Results on 200 held-out pages

| Checkpoint | Scheduler tokens | Answers/s | p95 latency (ms) | Mean ANLS | Exact match | Peak device memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| B0 · BF16 | 2,048 | 7.21–7.56 | 841–907 | 0.9593 | 87.83% | 21,317–21,333 |
| S1 · BF16 | 8,192 | 7.29–7.52 | 842–862 | 0.9589 | 87.50% | 21,885–22,002 |
| **Q1 · FP8** | **2,048** | **11.33–11.67** | **524–580** | **0.9637** | **89.33%** | **14,656–14,713** |

<p align="center">
  <img src="results/figures/completed_per_s.png" width="48%" alt="Throughput in three fresh processes per configuration">
  <img src="results/figures/p95_ready_s.png" width="48%" alt="95th percentile answer-ready latency in seconds">
</p>

Each point represents a fresh server process. All [1,800 submissions](results/baseline/evidence-check.json) completed without failures or truncations. The three repetitions used the same English validation pages from 171 source documents, with matched request order within each repetition. Quality scores average repetitions within a page.

FP8's mean ANLS change was +0.0044. Its [95% document-bootstrap interval](results/baseline/comparisons.json) spanned −0.0041 to +0.0165, so the results leave the direction of the quality change uncertain.

[All figures and captions](results/figures/README.md) · [Run metrics](results/baseline/runs.jsonl) · [Startup, warm-up and memory](results/baseline/runtime-costs.json)

## What the benchmark measures

The client keeps four requests in flight. Throughput counts completed answers from the first submission to the last terminal response. Latency ends when the client has validated the answer. Downloads, server launch, graph capture, warm-up, profiling and scoring are timed separately.

The original runs used a desktop-shared RTX 5090, Ubuntu 24.04 under WSL2, Python 3.12.3, PyTorch 2.14.0 with CUDA 13.0 and vLLM 0.34.0. All three configurations reserved 768 MiB for the BF16 KV cache. Device memory samples include desktop graphics. These measurements cover short answers at this load on one machine.

## Run it

Review the [dataset and model sources](SOURCES.md) before downloading. The [reproduction guide](docs/reproduction.md) covers prerequisites, local files, verification and the distinction between the original experiment and later studies.

```bash
bash scripts/setup.sh
source "${DOCVQA_ENV:-$HOME/.venvs/docvqa-runtime-034}/bin/activate"
python -m unittest discover -s tests -v
python -m bench doctor
python scripts/fetch_tsv.py
python -m bench.model_info
python -m bench prepare
python -m bench reproduce
python -m bench report
python -m bench.verify
```

## License

The project code is distributed under [Apache-2.0](LICENSE). The vendored scorer retains its [upstream license](bench/upstream/LICENSE). Dataset content and model weights are obtained separately under their respective terms.
