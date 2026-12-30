#!/bin/zsh
# Everything before the kit: zsh models/inside/pancreas/make.sh [first step] [last step]      then zsh models/inside/build.sh pancreas
cd "${0:a:h}"; export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
on=${1:-bowel_line}; go=0
for s in bowel_line lines block gland skin tubes bowel papilla cells; do
  [[ $s == $on ]] && go=1
  (( go )) && { echo "== $s"; python3 $s.py || exit 1; }
  [[ $s == $2 ]] && exit 0
done
exit 0
