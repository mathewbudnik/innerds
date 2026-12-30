#!/bin/zsh
# One picture of the trial page with the fine branches:  look.sh <query> <name> [width height pixel-ratio] [azimuth elevation distance x y z]   (body axes, metres)
# PAGE=far.html look.sh ... shows the trial copy of the page in which the threads deep in the trunk come in only from near
cd "${0:A:h}/../../.."
Q=$1; N=$2; W=${3:-390}; H=${4:-844}; D=${5:-2}; CAM=""
if [ -n "$6" ]; then CAM="{\"eval\":\"(()=>{const t=window.__explorer.three;const [az,el,d,x,y,z]=[$6,$7,$8,$9,${10},${11}];const r=Math.PI/180;t.controls.target.set(x,z,-y);t.camera.position.set(x+d*Math.cos(el*r)*Math.sin(az*r),z+d*Math.sin(el*r),-y+d*Math.cos(el*r)*Math.cos(az*r));t.controls.update();t.invalidate();return 'moved'})()\"},{\"wait\":500},{\"until\":\"window.__explorer.state().settled\"},"; fi
node tools/shot.mjs --url "http://localhost:4173/_net/${PAGE}?still&$Q" --out shots/net/$N.png --w $W --h $H --dpr $D --timeout 60000 --actions "[{\"until\":\"window.__explorer && window.__explorer.state().settled\"},$CAM{\"wait\":250}]" 2>&1 | grep -v "^\[eval\] \"moved\"\|saved" | tail -4
