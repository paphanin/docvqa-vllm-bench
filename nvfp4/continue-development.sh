#!/usr/bin/env bash
set -eu
source "${DOCVQA_ENV:-$HOME/.venvs/docvqa-runtime-034}/bin/activate"
campaign=$1
python -u -m nvfp4.jit_recovery "$campaign" resume "${2:-bounded}"
python -u -m nvfp4.resume_dev "$campaign"
python -u -m nvfp4.results "$campaign" dev
