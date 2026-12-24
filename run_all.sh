#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
phase="${1:-all}"
shift || true
case "$phase" in
  cpu) make cpu ;;
  mpi) make cpu mpi ;;
  cuda) make cpu cuda ;;
  all) make cpu mpi cuda ;;
  *) echo "Usage: bash run_all.sh [cpu|mpi|cuda|all] [benchmark options]" >&2; exit 2 ;;
esac
python3 benchmark.py --phase "$phase" "$@"
