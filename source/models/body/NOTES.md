# The body map: how it is made

Source: BodyParts3D 4.0 (`research/body/bodyparts3d/`, CC BY 4.0), read through `tools/bp3d.py`. Frame: metres, +X the body's left, -Y its front, +Z up.
Page: `web/body/` (viewer: `web/kit/explorer.js`, tissue surfaces: `web/kit/tissue.js`, fast rays: `web/kit/rays.js`).

Run from the project folder, in this order (about a minute in all):

    python3 models/body/parts.py                                                            # sorts 2,234 shapes into parts; must say "forgotten 0"
    tools/blender-run.sh -P models/body/prepare.py -- models/body/tmp                        # welds, notes relief, makes the skin neutral
    node models/body/simplify.mjs models/body/tmp                                            # thins to a set error
    tools/blender-run.sh -P models/body/build.py -- models/body/tmp web/body/model.glb models/body/measure.json   # shade, fibres, export
    python3 models/body/make_manifest.py                                                     # names, systems, facts, credits

Not measured, drawn by rule: fibre directions, tendon ends, colours. The groin and one deep fold in the left thigh of the skin are smoothed over.
Descriptions come from `research/body/facts/<batch>.json` (checked by `tools/check_facts.py`); `regrouped.json` lists groups that changed while they were being written.

Later texts lie in `research/body/facts-new/`. A batch with `replaces` holds single rows that take the place of rows with the same label; one without holds whole texts. `make_manifest.py` takes both in, and the joints, landmarks and spaces of `points/points.json` as `points`. After a build whose bones have moved, run `python3 tools/body_now.py --take` and `points/build.py`, then `make_manifest.py` again.

The ligaments, capsules, bursae and discs are in `joints-lower/` and `joints-upper/`, one part each. Those of `joints-upper` have square edges: `prepare.py` gives each side its own shading there (`mend.creased`), or thinning turns the edge into a saw.
Pieces the source lacks are modelled in `nerves/`, `organs/`, `muscles/` (see their NOTES.md) and join in prepare.py.
`atlas-first-look/` is the first version, built on the Human Reference Atlas; `backup/` holds older copies of the viewer.

The bursae have a clear tissue of their own, `bursa` (named by their ids in `prepare.py`, color and opacity in `build.py`, how clear in `make_manifest.py`). The viewer lets taps pass through clear stuff, and it throws no shade on the bone under it: an opaque prepatellar bursa hides the whole kneecap.
A landmark shown on one bone as an example is named after that bone ("Spinous process of the third lumbar vertebra"). With a general name, every sheet that says "spinous processes" would link to it. The general words stand under `find`.
`last-mends/join/kit.patch` holds changes to `web/_kit` that were tested on a copy and are for whoever owns that folder: `patch -p0 < models/body/last-mends/join/kit.patch`.
