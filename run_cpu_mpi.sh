#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash run_all.sh cpu "$@"
bash run_all.sh mpi "$@"
