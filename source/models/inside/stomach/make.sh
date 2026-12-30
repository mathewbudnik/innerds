#!/bin/zsh
# Everything before the kit: zsh models/inside/stomach/make.sh [first step]      then zsh models/inside/build.sh stomach
cd "${0:a:h}"; export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
on=${1:-outline}; go=0
for s in outline skin fields wall folds charts bodies vessels fat gland paint; do
  [[ $s == $on ]] && go=1
  (( go )) && { python3 $s.py || exit 1; }
done
