#!/usr/bin/env bash
# RM75 four-task OpenPI entry point. No argument prints the configuration only.
set -euo pipefail
rm75_root="${RM75_PROJECT_ROOT:-/root/autodl-tmp/pi_real}"
cd "$rm75_root"
source "$rm75_root/env_pi.sh"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
rm75_mode="${1:-describe}"
if [[ $# -gt 0 ]]; then shift; fi
case "$rm75_mode" in
  describe)
    exec python scripts/train_rm75_pi05.py --describe "$@" ;;
  check)
    exec python scripts/check_rm75_pipeline.py --output outputs/rm75_training_setup_20261128/pipeline_full_check.json "$@" ;;
  convert)
    exec python scripts/convert_rm75_pi05.py "$@" ;;
  pilot)
    exec python scripts/train_rm75_pi05.py --config pi05_rm75_pilot "$@" ;;
  train)
    exec python scripts/train_rm75_managed.py "$@" ;;
  evaluate)
    exec python scripts/evaluate_rm75_pi05.py "$@" ;;
  serve)
    exec python scripts/serve_rm75_pi05.py "$@" ;;
  *)
    echo 'Usage: bash scripts/run_rm75.sh {describe|check|convert|pilot|train|evaluate|serve} [options]' >&2
    exit 2 ;;
esac
