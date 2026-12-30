#!/bin/zsh
# All shapes and pictures of the skin page, from its tables:  models/inside/skin/make.sh      then models/inside/build.sh skin
# Run from the project folder. About six minutes with three cores; the pictures are painted over the lines laid in the second step.
set -e
export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
for step in plan route shape paint; do python3 models/inside/skin/$step.py; done
