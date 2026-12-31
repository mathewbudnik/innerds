# Joints, landmarks and spaces as points (2026-12-29)

201 points in `points.json`, in the format of the block "points" of web/_kit/MANIFEST.md, and their 158 sources in `sources.json`:
35 joints (20 kinds: the 16 of SPEC.md 4.2 and four sutures), 145 landmarks (78 kinds) and 21 spaces (12 kinds). The first 104 are described
up to "Second reading"; what came after stands under "The second round".

    python3 -B models/body/points/build.py      writes points.json and sources.json and checks them
    python3 -B models/body/points/places.py     prints where every point lies and how it was found
    python3 -B models/body/points/shots.py      pictures of joints and landmarks on their bones: shots/all-*.png
    python3 -B models/body/points/spaces.py     pictures and cross sections of the spaces: shots/spaces-*.png

| File | What it holds |
|---|---|
| places.py | the places, found on the shapes of the snapshot models/body/now (tools/body_now.py); if the shapes change, run build.py again and look at the pictures |
| texts.py | names, texts, and for each fact the page of Gray 1918 (Gnnn) or the StatPearls chapter (Snnnnnn) it was read in |
| build.py | puts both together; stops with an error when a text is too long, a side is missing, a landmark is off its bone, and so on |

## How the places were found
- Joints: the middle of the gap between the two joint faces that lie nearest each other. Sutures: a spot on the seam between the two bones.
- Landmarks: on the surface of the bone, by its shape (the farthest point in a direction, the narrowest stretch, the bend), and where the muscle
  or ligament of this body that belongs there ends, as a check. At most 1 mm from the surface; the foramen ovale is marked in the middle of its opening.
- Spaces: the middle between the structures that border them, at a height where all of them are there. Their point is "on" one of the borders.
- Each side was worked out for itself; left and right agree within a few millimeters.

## Choices
- One vertebra and one rib stand for all: L3 (disc and facet joint to L4) and the sixth rib. The note of each point says so.
- The joint is `pubic-symphysis-joint`, since a part of the body already is `pubic-symphysis` (the disc) and has the same name.
- "Medial epicondyle" and "Lateral epicondyle" alone are ambiguous (humerus and femur): they stand under `find`, not under `also`, so no text links to the wrong one.
- The elbow joint has no `short`: tools/check_names.py takes "Elbow" without a side for an everyday word.

## What to know
- A space ("space") has its own words in the viewer now. Its dot hides when its own part covers it.
- The angle of the rib is covered by the scapula from behind, the hip joint lies inside its bones, the mediastinum behind the sternum: no side is free.
- The sagittal suture is "on" the left parietal bone, though it belongs to both.
- Gray (1918) is old: where the newer StatPearls chapter was at hand for the same fact, it was used. Numbers that rest on Gray alone: length of the rib's neck,
  forward lean of the femur's neck, length of the inguinal canal, distance of the tuberosity of the navicular from the medial malleolus.
- Tried in the viewer (web/_kit/page.html?m=_after) on 2026-12-29 with the points put into the manifest on its way to the page only, no file changed: all left and midline points
  except the pubic symphysis, ischial tuberosity, femoral triangle and inguinal canal. Pictures: shots/viewer-*.jpg. The viewer turns to `view` only when it thinks a point hidden,
  so the spine of the scapula and the neck and tubercle of the rib still open from the front.

## Second reading (2026-12-29)
- Every fact was looked up again in its source; the texts of 18 kinds of points were corrected (`models/body/backup/2026-12-29-joints/points/` holds the files before). No place was moved.
- All 104 points, left and right, were opened in the viewer (web/_kit/page.html?m=_after), points put in on the way to the page only: no error.
- "Deltoid ligament" in the ankle joint links to the deltoid muscle until the parts left-deltoid-ligament and right-deltoid-ligament of models/body/joints-lower are in the manifest: join those first.
- Beware of the word "axis" in a text: it becomes a link to the second cervical vertebra.
- The adductor magnus of this body ends about 13 mm (left) and 18 mm (right) from the adductor tubercle, in front of it and lower. The point is right by the bone; the muscle is not.
- The occipital bone of this body has no real bump: the external occipital protuberance is marked at the corner in the midline, 6 mm from the top of the trapezius and 11 mm from the nuchal ligament.
- The page shows the id of a source beside each fact, so gray-1918-p209 and the like must become short ids (B25 and so on) when the points are joined.

## The second round (2026-12-29)
- 97 points more: 50 kinds of landmarks (what the job named and what at least a third of the lists of landmarks for students name) and the pleural, pericardial and peritoneal cavities.
- Found the same way, on the bone's own shape, each side for itself. An opening is marked in its middle: `OPEN` in build.py says how far from the bone that may be.
- Superior and inferior articular process, transverse process, vertebral foramen and intervertebral foramen are those of L3, like the older points of the spine.
- Left out because the shape does not show them: deltoid tuberosity (the shaft of the humerus is smooth there), stylomastoid foramen, costal facets of the vertebrae.
- Left out because fewer than a third of the lists name them: jugular foramen, foramen spinosum, carotid canal, infraorbital and mandibular foramen, dens, transverse foramen,
  sacral promontory, costal groove, posterior superior iliac spine, radial groove, head of the femur, intercondylar fossa, sustentaculum tali.
- The three cavities: pleura, pericardium and peritoneum are not drawn, and each summary says so. The point lies where the gap would be: 0.5 mm off the lung or the heart, 4 mm in front of the jejunum.
- Paired openings and processes of one unpaired bone (sphenoid, occipital bone, mandible) keep their side in `short`, or two dots on the bone would have the same label.
- A word under `find` must not put a point above the part that is called so: "atlas" led to the occipital condyle and "biceps" to the coracoid process before the parts themselves. "L3", "temple" and
  "mandibular nerve" were taken from older points for the same reason. Try a new word with tools/build_search.mjs.
- All 201 points were opened in the viewer at 390 x 844 (web/body, with the points put in on the way to the page only, skin off): no error. Pictures: shots/new-*.jpg.
- The new facts were read in their sources by the one who wrote them; on 2026-12-29 a second reader compared them with their sources: research/release/points.check.json.
- The quiz sets, search words and test words that go with them: research/body/points-study.json.

## The third round (2026-12-30)
- 22 points more, 11 kinds: jugular foramen, carotid canal, stylomastoid foramen, foramen spinosum, foramen lacerum, and the three trunks and three cords of the brachial plexus. They were left out before; the audit by a physician's eye asked for them.
- The jugular foramen and the foramen lacerum are open gaps between the bones here. The other three are pits 3 to 4 mm deep, closed behind, and their notes say so. Each lies where the vessel or nerve of this body meets the bone:
  the internal jugular vein runs through the jugular foramen, the carotid artery enters 3 mm behind the pit, the middle meningeal artery 4 mm above it, the facial nerve comes out 5 mm above its pit.
- The plexus is one shape, but its strands were drawn one by one, and models/body/nerves/tmp/routes.pkl keeps their middle lines by name. The mesh was moved aside for a vessel later (vessel-mends/s_shoulder.py); `plexus` in places.py moves the lines the same way
  and stops unless each place lies inside the mesh. Cross-check: the lateral cord lies on the outer side of the axillary artery, the posterior cord behind it, the medial cord on its inner side.
- The plexus points belong to the nervous system (`SYSTEM` in build.py) and keep "of the brachial plexus" in the name: a bare "Lateral cord" says too little in the search.
