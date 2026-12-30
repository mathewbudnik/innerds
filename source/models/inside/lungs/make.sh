#!/bin/zsh
# All of the lungs, from the shapes to the page:  models/inside/lungs/make.sh [grid of the lobes, mm] [one twig for a cube of, mm] [grid of the tubes, mm] [share of the pictures' full size]
# Run from the project folder. read_trees.py (two minutes) is only needed when tmp/pieces.npz is gone.
set -e
export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
cd models/inside/lungs
[ -f tmp/pieces.npz ] || python3 read_trees.py
python3 lobes.py ${1:-.8}
python3 trees.py ${2:-11}
python3 tubes.py ${3:-.6}
python3 skins.py
python3 paint.py ${4:-1}
python3 lay.py
cd ../../..
models/inside/build.sh lungs
