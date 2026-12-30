#!/bin/zsh
# Build an organ one can look into:  models/inside/build.sh <organ> [simplify options]
# Run from the project folder. Each step stops the next when it fails.
set -e
T=models/inside/$1/tmp
source models/inside/$1/build.env
tools/blender-run.sh -P models/inside/prepare.py -- $1
node models/body/simplify.mjs $T ${=SIMPLIFY}
mkdir -p web/$1
tools/blender-run.sh -P models/body/build.py -- $T web/$1/model.glb models/inside/$1/measure.json --apart --reach $REACH
python3 models/inside/make_manifest.py $1
