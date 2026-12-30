#!/bin/zsh
# All shapes and pictures of the muscle page, about 20 seconds; then: models/inside/build.sh muscle
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
mkdir -p tmp && python3 belly.py tmp/belly.png && python3 whole.py && python3 steps.py && python3 paint.py
