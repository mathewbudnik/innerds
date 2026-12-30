#!/bin/zsh
# Builds the shapes of the liver, step by step, in models/inside/liver/tmp; then models/inside/build.sh liver makes the page.
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
for step in ${@:-"room.py .8" trees.py "tubes.py .5" cover.py "skins.py .45" "bile.py .3" lobule.py apart.py}; do
  echo "== $step"; python3 models/inside/liver/${=step} || exit 1
done
