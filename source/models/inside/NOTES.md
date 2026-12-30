# Organs one can look into: how they are built

The heart mock-up set the standard, `models/inside/eye/` is the worked example of this kit. An organ is one folder:

```
models/inside/<organ>/
  parts.py       what it is made of, and its page (PAGE)
  paint.py       only if it has pictures of its own: writes tmp/*.png with system Python (numpy, scipy, PIL)
  build.env      SIMPLIFY='--most 0.3 --least 0.03 --round 0.15 --bend 0.3'  and  REACH=15   (mm, see below)
  measure.json   written: size of every part
  tmp/           written: arrays between the steps
```

Build it from the project folder (a minute at most):  `models/inside/build.sh <organ>`
Look at it: `http://localhost:4173/<organ>/` is served already; take pictures with

```
zsh tools/desk/organ.sh <organ> "bare" <picture name> 900 900 1                      the opening view
... <organ> "bare&explode=1" <name> 900 900 1                                      taken apart
... <organ> "explode=1" <name> 390 844 2                                           on a phone
... <organ> "bare" <name> 900 900 1  <azimuth> <elevation> <distance> <x> <y> <z>  from anywhere: degrees, then metres in body axes
```

which land in `shots/inside/<name>.png`. `zsh tools/desk/stops.sh <organ> shots/inside/<name>.jpg [w h]` takes every stop of the lift at once, on a phone or at the size you give. Always look at the pictures. Cut the model to see what lies where:
`python3 tools/section.py models/inside/<organ>/tmp <x|y|z> <mm> <out.png> [--box a0 a1 b0 b1]`. Put pictures side by side with `tools/strip.py out.png a.png b.png --h 700`.

## Steps

1. `prepare.py` (in Blender) reads `parts.py`: atlas meshes sorted by `RULES`, and/or parts made in `make(add)`. Axes: metres, +X the body's left, -Y front, +Z up.
2. `models/body/simplify.mjs` thins every shape until its surface has moved by a set distance: `--most` mm at most, `--least` mm at least, `--round` as a share of its thickness, `--bend` mm of moving that are worth one radian of turning. With `--tint 0.12` it keeps every point where your second color begins or ends (more than 12 % from one point to the next), so that a drawn edge stays as you drew it; without it, thinning tears such edges up. For an organ 24 mm wide `most` is 0.012; for one 150 mm wide about 0.1. Aim for 100,000 to 300,000 triangles and a file under 4 MB with its pictures.
3. `models/body/build.py --apart --reach R` (in Blender) shades every part by itself with a reach of R mm (about a third of the organ's width), works out how much light is left while the parts lie together (`_near`, let go as they part), and writes the .glb.
4. `make_manifest.py` joins `PAGE`, the names and facts in `research/inside/`, and the measurements into `web/<organ>/manifest.json`.

## parts.py

See the head of `prepare.py` and of `make_manifest.py` for every field. In short:

- `SOURCES`, `RULES` for atlas shapes; `shape(mesh, part, tissue, v, f)` to change one on the way in (cut it, give it fibres, a second colour, two tissues).
- `make(add)`: `add(part, name, group, tissue, v, f, second=None, fibre=None, uv=None, normal=None)` in metres. A closed shape that faces inward stops the build; an open sheet is taken as it comes.
- `TISSUE = {name: [sRGB, roughness, opacity, picture]}`; the names `models/body/build.py` knows (muscle, tendon, artery, vein, nerve, bone, cartilage, brain, lung, kidney...) need no entry. A colour comes from `research/inside/<organ>/swatches.json`, or says `by eye`.
- `PAGE['tissue']` says how the viewer draws the grain of each tissue: `{'mottle', 'over', 'relief', 'fine'}`, or `{'strands': [mm, mm], 'second': '#hex'}` for anything with fibres (`fibre` per point is their direction, `second` 0 to 1 how far it has turned into the second colour), or `'clear': [middle, edge]` for glass, or `'fields': [mm, strength], 'ink': '#hex'` for the net of lines between a lung's lobules. A tissue with a picture wants mottle 0.
- `PAGE['chips']`: a row of buttons that each show some of the parts alone: `{'Valves': {'parts': [ids, or names of groups], 'detail': 'one plain phrase', 'view': {'azimuth': -135, 'elevation': 45}}}`. A part may stand in several; every part must stand in one. `view` is the side the camera turns to.
- `PAGE['groups']`: bottom to top, the last one is lifted off first. `PAGE['explode']`: where each part goes, in mm. `PAGE['wide']`: the same for a screen wider than high, where the pieces can lie side by side. Name on the model: `PAGE['label']`, the most telling first.
- A stop of the lift can say what it is about: `PAGE['view'][group] = {'azimuth', 'elevation', 'on': [parts the camera frames there instead of everything], 'names': [parts named first there]}`. Use `on` where the subject would be small on a phone, but not for the last stop, which should show everything laid out. `PAGE['short'] = {part: name}` gives a long name a shorter one on the model; the same name never stands twice.
- A cord or tube that is lifted off leaves a cut face behind and shows one itself: no hollow sleeves. Look at every chip from the side.
- `PAGE['turn'] = {part or group: [axis, degrees, hinge]}`: it swings open while it goes, like the cover of a book, about a line along `axis` through `hinge` (mm). Give a front half and everything cut with it the same turn: then both cut faces show at once.
- `PAGE['rides'] = {part: the part it lies in}` with `PAGE['clears'] = {'Lobes': 'Segments'}`: a piece in two cuts. The segments lie inside the lobes (0.4 mm under their surface) and go along when the lobes are lifted; when the stage of the segments begins, the lobes clear away and the segments go on from there by their own `explode`. Tapped or chosen in the list before that, a segment shows inside its lobe, which turns to glass. Give each such part its lobe under `within` too.
- Chosen, a part must be seen. If something hides it, the camera goes round to the side it lies free on, and only what still hides more than a fifth of it turns to glass. `tools/blender-run.sh -P tools/sides.py -- <organ> models/inside/<organ>/sides.json` finds those sides for the finished page (some seconds; then run `make_manifest.py` again). `PAGE['view'] = {part: {'azimuth', 'elevation'}}` overrules it for one part. `PAGE['on'] = {'macula': 'retina'}`: a spot of another part turns to glass along with that one.
- `PAGE['tissue'][name]['shine']`: the share (0 to 1) of the light it mirrors that is left. For flat cut faces, which a large lamp veils at some angles.
- `PAGE['within'] = {part: [parts]}`: what shows dark through an opening (the retina behind the pupil) until one of those parts has left it. Without it, every part gets its light as soon as anything moves.
- `PAGE['context']`: a chosen part is framed no tighter than this share of the whole, .25 if left out. Lower it for an organ with small parts.
- Every measurement sits in one table with its source, and every invented thing (a pattern drawn by rule, a colour by eye) is said in `PAGE['notes']` or a part's `note`.

`shapes.py` has the building blocks: `grid`, `solid`, `tube`, `strap` (flat, can hug a ball), `polar` + `layer` (a sheet with a front, a back and a rim), `smooth_path`, `normals`, `unit`.
Blender's Python has `openvdb`: a mesh becomes a signed-distance array and back in under a second, which is the way to cut, hollow, join or thicken shapes cleanly.

## What the brain taught: taken apart like a plate in an anatomy book

Pushing every piece outward from the middle made a heap. What works (`apart()` in `models/inside/brain/parts.py`):

- Everything faces one side (`apartView`), and every group lies on a plate of its own. A phone gets two columns, about 300 by 480 mm for an organ of 170 mm; a wide screen one row. What belongs together stays together: each half of the cortex moves as one shell, it does not scatter.
- Large hollow pieces swing on their way (`turn`), so that one shows its outer side and its twin the inner side.
- Small pieces lie in rows, left and right mirrored, close enough to be large, far enough not to touch. Write the places down as right, up and toward the viewer, and work out the vectors from the measured middles.
- Order the groups so that no stop leaves pieces far from their neighbors, and look at every stop, also with each chip on: a chip shows its parts alone, wherever they went.

## What the eye taught

- Look at a cut before trusting the outside: it showed the drainage ring buried in the white and the white's edge a quarter of a millimetre off.
- The viewer frames the circle that the pieces sweep when the model is turned. Pieces far in front of or behind the axis make everything small on a phone. Two columns near the axis, 90 to 110 mm tall for a 24 mm eyeball, are large enough; one long line is not.
- Shapes that sit in one another cut through each other unless they are moved clear by their full width.
- The two faces of a wall are different stuff (the inside of the white is brown, the back of the retina black-brown). Two tissues for one part make a cup readable.
- Light: the lamp stands to the left of the viewer and goes along with them. What gets a twentieth of the light or less is black while the parts are together.
- A soft crease, a wet highlight and a second colour along the strands do more than triangles.
- Sheets that lie on a curved surface must follow it from side to side too, not only along their length.
