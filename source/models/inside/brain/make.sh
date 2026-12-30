#!/bin/sh
# Every step of the brain in order, then the kit's build; what each does is said in parts.py. After a change to one step, run
# it and those after it. Needs python3 with numpy, scipy, numba and Pillow; node; Blender through tools/blender-run.sh.
set -e
cd "$(dirname "$0")/../../.."
D=models/inside/brain
tools/blender-run.sh -P $D/voxels.py
for s in left right; do python3 $D/folds.py $s; done
python3 $D/cerebellum.py
python3 $D/stem.py
for s in left right cerebellum stem; do python3 $D/skin.py $s; done
for s in left right; do python3 $D/vessels.py $s; python3 $D/paint.py $s; done
python3 $D/paint.py cerebellum
python3 $D/deep.py
python3 $D/base.py
models/inside/build.sh brain
