#!/bin/zsh
# All shapes and pictures of the lymph node:  models/inside/lymph-node/make.sh      then models/inside/build.sh lymph-node
# Run from the project folder. About four minutes with three cores.
set -e
export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
D=models/inside/lymph-node
python3 $D/plan.py; python3 $D/vessels.py; python3 $D/shape.py; python3 $D/steps.py; python3 $D/paint.py
