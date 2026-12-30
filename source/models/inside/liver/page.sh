#!/bin/zsh
# The page of the liver from the shapes in tmp (make.sh makes those). As models/inside/build.sh, but with light.py in the place of models/body/build.py;
# models/inside/build.sh liver comes here too (build.env).
set -e
cd "$(dirname "$0")/../../.."
T=models/inside/liver/tmp
tools/blender-run.sh -P models/inside/prepare.py -- liver
node models/body/simplify.mjs $T --most 0.002 --least 0.002 --round 0.001 --bend 0.002
tools/blender-run.sh -P models/inside/liver/light.py -- $T web/liver/model.glb models/inside/liver/measure.json --apart --reach 40
python3 models/inside/make_manifest.py liver
