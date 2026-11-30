#!/usr/bin/env bash
# Private local inference only; never installs, downloads, trains or publishes.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
if [[ ! -x .venv/bin/python ]]; then
  echo 'Missing local environment. Follow demo/PHASE6_README.md.' >&2
  exit 1
fi
if [[ ! -f embeded/artifacts/phase6_local_assets/inference_manifest.json ]]; then
  echo 'Missing verified local assets. Follow demo/PHASE6_README.md.' >&2
  exit 1
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
exec .venv/bin/python -m demo.compare \
  --assets "$PROJECT_ROOT/embeded/artifacts/phase6_local_assets" "$@"
