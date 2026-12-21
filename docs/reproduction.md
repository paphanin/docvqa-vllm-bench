# Reproduce the main comparison

The [original matrix](../configs/final_comparison.yaml) records the source hashes, checkpoint settings, order of the three arms and all 200 request IDs per repetition. Its [checksum](../configs/final_comparison.sha256) remains unchanged. The [reproduction lock](../configs/reproduction.json) binds that matrix to the public checkout, which adds manifest reconstruction and updates the CLI name. The server records the actual source hash for each new process.

## Environment

Run the commands from the repository root in Ubuntu 24.04 under WSL2. The benchmark used CPython 3.12.3, pip 24.0, NVIDIA driver 610.88 and a desktop-shared RTX 5090. The [package lock](../configs/runtime-requirements.txt) targets this Linux environment. Use a dedicated virtual environment on the Linux filesystem. To choose another location, export `DOCVQA_ENV` as an absolute path before setup.

```bash
bash scripts/setup.sh
source "${DOCVQA_ENV:-$HOME/.venvs/docvqa-runtime-034}/bin/activate"
python -m unittest discover -s tests -v
python -m bench scorer-check
python -m bench doctor
```

The tests and scorer checks run without serving a model. The doctor command checks the CUDA runtime and host memory mapping. Confirmation checks the installed package inventory against the original lock. Use a fresh environment for the main comparison if you previously installed the extra FlashInfer JIT cache wheels for NVFP4.

## Inputs

Review the [source and access notes](../SOURCES.md) before fetching the validation package and two model snapshots. The [source inventory](../sources.json) lists the exact revisions, sizes and checksums. Allow space for both checkpoints, the 631 MB validation package, extracted images and run archives.

```bash
python scripts/fetch_tsv.py
python -m bench.model_info
python -m bench prepare
```

Preparation reconstructs the 20 development and 200 evaluation records from the checked TSV, [development IDs](../data/dev_ids.json) and [language decisions](../data/language_audit.jsonl). It checks the [original manifest hashes](../data/manifest.sha256), restores images and computes preprocessing metadata for both checkpoints. Use `python -m bench prepare --data-only` to stop before processor execution. This still downloads source metadata if absent.

## Serving and verification

```bash
python -m bench smoke --count 1
python -m bench reproduce
python -m bench report
python -m bench.verify
python audit_results.py --check-regeneration
```

The optional smoke test uses one development page. Reproduction starts nine fresh server processes, rotating the three configurations across three repetitions at four clients. Each process warms up at one, two and four clients before measuring 200 requests. Leave enough time and GPU memory for model loading and graph capture.

Each campaign gets a new identifier. The report command reads local runs and writes `BENCHMARK_REPORT.md`, metrics and figures. The verifier checks saved request hashes, response streams and timestamps. The audit re-scores saved answers and checks report regeneration. These outputs stay local. The [published results](../results/baseline/README.md) remain a snapshot of the original measurements.

## Archive scope

Paths beginning with `artifacts/` in machine-readable evidence identify files from the original machine. The public repository excludes raw streams, logs, traces, machine-specific plans and internal experiment instructions. The [follow-up studies](../STATUS.md) include their analysis code and selected measurements. Their historical collection and verification commands depend on those local archives. A fresh clone supports running the main comparison and auditing its newly generated evidence.
