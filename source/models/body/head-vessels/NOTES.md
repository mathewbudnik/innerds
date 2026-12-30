# Vessels of the head and neck

`head-vessels.glb` holds 21 parts and 59,790 triangles (60,000 allowed). `reshaped.npz` holds shapes of the source and of other pieces that had to give way: both vagus nerves, the neck lymph nodes with their vessels, the arch of the thoracic duct, both superficial cervical arteries. No other piece may reshape these. Run from the project root: `build.py` (five minutes), `check.py` (one), `shots.py` (two). The build steers around the other pieces; build again if they change. `check.py` needs `tmp/lines.pkl`, which the build writes.

## How it was made
- **Courses.** `routes.py` holds landmarks read off this body's left side and mirrored; then every line settles like a spring among the bones, muscles, nerves, glands and brain of its own side.
- **Surface.** Each connected tree is one smooth skin, cut into parts along shared edges, so neighboring parts fit point to point.
- **Old stretches.** Only the lowest ends of carotid and jugular, the carotid above its canal, the vertebral above C6 and the basilar follow the source. `in_place_of` names the source shapes to take out.

## What the checks say
- **Joins with the source.** Within 6 mm the center line is off by at most 0.19 mm, the half-width by 0.14 mm. Higher up, one spot of each carotid is off by 0.22 mm (goal 0.2). Bends are 8 to 31 degrees.
- **Neck.** From z 1374 to 1446 the jugular lies outside the carotid, 12 to 26 degrees behind (47 near the skull), the walls pressed together by up to 0.5 mm or up to 1 mm apart; the vagus runs behind and between the two. The fork is 7 mm above the thyroid cartilage, level with hyoid bone and C4.
- **Overlaps.** Nothing leaves the skin. `measure.json` gives a reason for each of the 232 overlaps over 0.5 mm. Outside canals, new stretches cut at most 0.7 mm into bone, but for the short left fork of the basilar artery (1.3 mm).

## Uncertain, or not as good as it should be
- **Closed canals.** Four are solid bone in the source, so arteries run through it: carotid canal (22 mm), spinous hole (5), lower jaw (62), under the eye socket (up to 24).
- **The source's own places.** The right common carotid starts inside the sternothyroid; the left jugular starts 5 mm deep in the sternohyoid. Basilar and vertebral arteries lie up to 2.8 mm deep in the skull.
- **No room.** The carotids press 2 mm into the thyroid gland, the jugulars 2 mm into sternocleidomastoid and omohyoid. The platysma lies directly on the jaw, so the vessels beneath it press up to 3 mm into it. At the temple the vessels lie under 0.6 mm of skin.
- **Cavernous sinus.** The carotid is wholly inside for 6 mm; its front bend lies against the bone and is only partly covered. The seam where it comes out looks ragged very close up.
- **Carotid fork.** 39 and 38 degrees, narrower than published (48.5 in young adults).
- **External jugular.** 5.6 mm wide, not the published 9.3: only 7 to 8 mm lie between neck muscle and skin at its narrowest place.
- **Widths.** None published was found for the posterior auricular (normal), anterior jugular, retromandibular and maxillary veins, and the inferior sagittal and cavernous sinuses.
- **Deep brain veins.** Great cerebral vein, straight sinus and internal cerebral veins are longer than average (14, 55 and 50 mm; published 9, 44, 37). The first two meet at 118 degrees (published 25 to 111); a sharper bend would enter the corpus callosum. Beside the front of the midbrain the basal vein touches the peduncle and so runs up to 4 mm outside the posterior cerebral artery, not inside.
- **One pattern of several.** Sagittal sinus to the right, straight sinus to the left, maxillary artery outside the lateral pterygoid, anterior jugular ending in the external jugular, greater occipital nerve over the occipital artery.

## Left out
Small branches of the external carotid tree to muscles, glands, throat, teeth and deep face; occipital, sphenoparietal and intercavernous sinuses; veins of the eye, tongue, thyroid, cerebellum and back of the scalp; the venous net between the chewing muscles; the vertebral veins.

## Repairs of 2026-12-29
Before-state in `models/body/backup/2026-12-29-repairs/head-vessels/`.
- **Right carotid and both internal jugulars** are now handed to the great vessels: `reshaped.npz` holds their whole course under FJ3564, FJ3585 and FJ3485, and prepare.py joins them to the trunk as one skin. The parts of the same name in the glb, and FJ1682, are taken out (empty keys), or they would be there twice. The course is the same (within 0.2 mm for the carotid, 0.3 for the jugulars).
- **External jugulars**: the lowest 8 mm are narrowed to 0.55 and end in the middle of the subclavian vein, 1.4 and 1.6 mm inside its wall at the worst point (0.2 and 0.4 before).
- **Neck lymph nodes**: the node in each submandibular gland now lies on its outer side, 2.5 and 1.9 mm further out and flattened.
- `build.py` overwrites all this: run `roots.py`, then `glands.py --write`, in `models/body/last-mends/upper/` after it. body.py and check.py skip shapes that were taken out.
