#!/bin/zsh
# Build the whole body and its page, about three minutes:  models/body/build.sh
# WITHOUT="head-vessels pelvis-vessels" leaves pieces out that are not finished.
set -e
cd "$(dirname "$0")/../.."
T=models/body/tmp
python3 models/body/parts.py | tail -3
tools/blender-run.sh -P models/body/prepare.py -- $T | grep -E "PIECE|SKIN|DRAWN|SWUNG|RUN ON|TUCKED|Error" || true
node models/body/simplify.mjs $T --tint 0.12
tools/blender-run.sh -P models/body/build.py -- $T web/body/model.glb models/body/measure.json | grep -E "BUILD|Error"
python3 models/body/make_manifest.py
python3 tools/notice.py body
node tools/build_gallery.mjs | tail -1
