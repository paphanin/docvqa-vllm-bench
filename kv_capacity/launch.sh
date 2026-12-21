# Sourced environment matches the recovered Q1 serving protocol.
set -e
source "${DOCVQA_ENV:-$HOME/.venvs/docvqa-runtime-034}/bin/activate"
printf 'Python %s, ninja %s, nvcc %s, CUDA_HOME %s\n' "$(command -v python)" "$(command -v ninja || true)" "$(command -v nvcc || true)" "${CUDA_HOME:-unset}"
exec python -m "$@"
