#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make cpu mpi
python3 benchmark.py --phase extension "$@"