#!/bin/zsh
# Builds the knee, shapes and page: zsh models/inside/knee/make.sh [first step]
# It ends with the steps of models/inside/build.sh, but with shade.py in place of models/body/build.py: with the kit's own, the seams of the front look like cracks.
cd "${0:a:h}"; export OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3
on=${1:-base}; go=0
for s in base bones cartilage menisci ligaments sheets vessels plug finish paint; do
  [[ $s == $on ]] && go=1
  (( go )) && { python3 $s.py || exit 1; }
done
cd ../../..; T=models/inside/knee/tmp; source models/inside/knee/build.env
tools/blender-run.sh -P models/inside/prepare.py -- knee > $T/log.txt 2>&1 && node models/body/simplify.mjs $T ${=SIMPLIFY} >> $T/log.txt &&
tools/blender-run.sh -P models/inside/knee/shade.py -- $T web/knee/model.glb models/inside/knee/measure.json --apart --reach $REACH >> $T/log.txt 2>&1 || { tail -20 $T/log.txt; exit 1; }
grep written $T/log.txt; python3 models/inside/make_manifest.py knee
