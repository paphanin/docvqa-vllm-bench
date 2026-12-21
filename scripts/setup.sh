#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
envdir="${DOCVQA_ENV:-$HOME/.venvs/docvqa-runtime-034}"
mkdir -p artifacts/setup
python3 -m venv "$envdir"
if [[ -f configs/runtime-requirements.txt ]]; then
    "$envdir/bin/python" -m pip install --disable-pip-version-check --require-hashes -r configs/runtime-requirements.txt
else
    "$envdir/bin/python" -m pip install --disable-pip-version-check --report artifacts/setup/install.json "vllm[b12x]==0.34.0" tesserocr lingua-language-detector matplotlib editdistance
    "$envdir/bin/python" scripts/lock_environment.py
fi
"$envdir/bin/python" -m pip freeze --all > artifacts/setup/packages.txt
env -u VLLM_USE_V2_MODEL_RUNNER VLLM_WSL2_ENABLE_PIN_MEMORY=1 "$envdir/bin/vllm" serve --help=all > artifacts/setup/serve-help.txt
