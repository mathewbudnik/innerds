# joints-upper: ligaments and discs of spine, shoulder, elbow, wrist and jaw

44 parts, 47,520 triangles since 2026-12-29 (16 and 27,244 before, see the end): 42 new ones, and a tendon end on the adductor of both thumbs that carries the inner small bone. 31 shapes of the body were moved a little to make room (`reshaped.npz`).

**How.** A ligament is a sheet between two lines of attachment on this body's own bones, after the sources (Gray 1918 for the courses, newer papers for the sizes and wherever they contradict him). Its ends are sunk 0.3 to 1.2 mm into the bone. In between it is pulled taut, kept clear of what it crosses, and thin at the edges.

**Rebuild.** `python3 build.py` for the older shapes and then `python3 bands.py` for those of 2026-12-29 (6 min; or only `nuchal spine shoulder elbow wrist thumb jaw`, which needs what it keeps in `tmp/`), `python3 check.py` (4 min), `python3 look.py` (pictures, 1 min). Keep this folder first on the path: the check.py of the nerves writes when it is loaded.

**Fit.** Every new shape is closed, faces outward and does not cross itself. All 109 sizes with a published range are inside it; a range is the published one, or the mean and two standard deviations. For the neck band only means are published (7.5 mm, and 3.8 at the top; here 4.9 at the second vertebra), so it is printed and not counted. The distance of the trapezoid ligament is judged by Rios 2007, because the range in the review (9 to 24) leaves out its own mean (25.3).

**Moved** (at most, mm). Cephalic veins 9.3 and radial nerves 7.8, now led over the wrist band as round tubes, the vein 2.4 wide at its narrowest; throat wall 6.6 and gullet 4.2, which ran through the neck vertebrae; basilic veins 5.5 with the hand veins that join them 5.2, off the tendon and the band; radial artery 5.0, axillary nerve 4.7, median nerve 4.3, head of the jaw 3.9, which lay in the skull; collarbone 2.4, ulnar artery 2.1, deltoid 1.4.

**Overlaps that stay** (mm, all in `measure.json`), because the source has these neighbors in the bone or across the midline
- Front of the spine: right renal artery 4.4, vena cava 2.8, azygos vein 2.5, left iliac veins and aorta 2.4, deep neck flexors 2.1; throat and gullet at most 0.5.
- Back of the spine: trapezius 3.2, serratus posterior inferior 2.9, splenius 2.2.
- Shoulder: deltoid 3.7, supraspinatus 3.5, subscapularis and triceps 2.2.
- Elbow: flexor digitorum superficialis 3.4, supinator 2.3, brachialis 1.7.
- Wrist, thumb, jaw: brachioradialis 1.4, flexor carpi ulnaris 1.3, short muscles of the thumb 1.3, lateral pterygoid 0.8.

**For other pieces.** The azygos vein lies up to 6 mm inside the vertebrae, so behind the right edge of the front band (z 1028 to 1104); it should be lifted onto the band. Only the short flexor of the thumb stopped short of its bone in the source (by 3.1 to 3.5 mm); muscle-mends lengthens it, so this piece no longer adds an end to it.

**Uncertain**
- Throat: the shifted walls still cross themselves in a few places (84 pairs of edge and face in five shapes, 33 in the source, 562 in the version before). The left cephalic vein has 2 at the inside of its last bend.
- The veins and the nerve of the thumb side bend more than in the source, by up to 24 degrees, because the skin all but touches the band there.
- Outer small bone of the thumb: only about half of it lies in the short flexor.
- Conoid ligament: 10.5 and 10.7 mm long on the coracoid, at the low end of the published 10 to 18 (mean 11).
- Wrist band: 24 mm high at the thumb, 28 in the middle and 19 at the little finger, as dissected; MRI gives 13.6. It covers the head of the ulna without holding on to it, after PMC12209593 and PMC2904904 and against Gray.
- Coracohumeral ligament: ends in both tendons and on both tubercles, the classical description. PMC12101240 found a direct hold on the bone in 1 of 16 shoulders.
- Rear band of the spine: ends on the fourth lumbar spine; Gray leads it to the sacrum, and no modern text on this could be read.
- Axillary nerve: 6 to 7 mm below the socket, published mean 12.4; vessels and the radial nerve leave no more room.
- Shoulder capsule smooth and taut, in life loose and folded; thickness of the nuchal ligament estimated.
- Only 0.3 to 0.6 mm are left to the skin at the wrist band and the collarbone.

**Left out.** The partitions under the wrist band, the elbow's capsule, the ligaments between the spinous and the transverse processes, the other bands between axis and skull (tectorial membrane, apical ligament, upright arms of the cross), the small ligaments round the wrist disc, and the joints of breastbone, ribs and fingers.

**Repairs of 2026-12-29** (after the final audit; before-state in `models/body/backup/2026-12-29-repairs/joints-upper/`)
- Coracohumeral ligament: one broad, smooth band from the root of the coracoid over the capsule to both tubercles (`hood()` in build.py), no longer a leaf with torn edges. Cross-section 36.4 and 36.7 square mm (published 16 to 66), 2.2 mm thick. Price: it now lies up to 1.3 mm in the subscapularis (0.7 before) and 0.8 mm in the shoulder veins (0.4).
- Radial collateral ligament: the lower end is sunk 0.55 mm into the ring and its rim rounded; the dark and bright streak is gone.
- New in `reshaped.npz`: FJ2212 and FJ2264 (the twig of the anterior circumflex artery stays in the bone where it enters; it came out again as a loose crumb). FJ2740 and FJ2752 (lower throat wall) are 1.9 mm further out over the two chips of cartilage at (+-15, -95, 1400).
- build.py writes neither of these four: run `models/body/last-mends/upper/twig.py --write` and `pharynx.py --write` after it.
- check.py: skips shapes that a piece has taken out, knows vessels that are now part of a trunk, and starts from two points on the elbow that no longer fall on the same ligament.

**One part for each ligament, 2026-12-29** (before-state in `models/body/backup/2026-12-29-joints/joints-upper/`)

The lumps were always made of separate closed bands, so nothing had to be cut through: `cut.json` says which bands make which part, `build.py` writes them out one by one. Every triangle is the old one; thinned and drawn from six sides, 0.14 percent of the pixels differ slightly and no gap shows. `reshaped.npz` is untouched.
- `left-` and `right-elbow-ligaments`: `ulnar-collateral-ligament`, `radial-collateral-ligament` (with its band to the ulna), `annular-ligament`
- `left-` and `right-shoulder-ligaments`: `coracoclavicular-ligament`, `coracoacromial-ligament`, `coracohumeral-ligament`, `acromioclavicular-ligament`, `glenohumeral-capsule` (what is left)
- `spine-ligaments`: `anterior-longitudinal-ligament`, `supraspinous-ligament`

New, drawn by `bands.py` (`canal dens jaw rim bursa`, each can be run alone; it also writes the glb):
- `posterior-longitudinal-ligament`: laid on the front wall of the canal, broad at the discs, narrow at the bodies; axis to upper edge of the sacrum, because the canal of the source is closed below.
- `ligamenta-flava`: 23 shells, axis to sacrum, from the front of the upper arch to the upper edge of the lower one; left and right half are one shell with a groove.
- `transverse-ligament-of-atlas`, `alar-ligament`: behind the dens and from the dens to the condyles.
- `glenoid-labrum`: a three-sided ring on the edge of the socket. Below, the capsule of this body bends inward, so there the ring leans in with it.
- `subacromial-bursa`: fills the gap under the acromion and lies on the supraspinatus, drawn almost empty.
- `temporomandibular-`, `sphenomandibular-`, `stylomandibular-ligament`: ends after Gray; no published widths, so those are estimates.

`check.py` measures the parts of a lump together under its old name (`measured_together` in measure.json), so that the older numbers stay comparable. All 126 sizes with a published range are inside it. After thinning the cut and new parts together have 19,936 triangles where the lumps had 10,132: 9,804 more.

**Overlaps of the new ones** (mm): deep spine muscles 1.4 and multifidus in the ligamenta flava; the sphenomandibular ligament 3.6 (left) and 4.5 (right) deep in the medial pterygoid; left parotid gland 1.0 in the stylomandibular ligament; deltoid 1.4 and capsule 0.6 in the bursa; dens 0.5 in the transverse ligament, which slides on it. None reaches the spinal cord, a spinal nerve or the axillary nerve.

**Uncertain**: posterior longitudinal ligament at the bodies 6.6 mm wide in the neck (published about 5) and 4.6 at the fifth lumbar vertebra (mean 1.9), a little wider than published; alar ligament 5 mm wide and 2.5 thick against published 6 and 3, so a little slimmer than in life; sphenomandibular ligament runs through the medial pterygoid instead of beside it, because the inferior alveolar nerve of this body lies in that muscle too and the ligament has to pass on its inner side; subacromial bursa 24.5 mm from the axillary nerve, published 0 to 14 mm (bursa1998).

**Second reading, 2026-12-29** (before-state in `models/body/backup/2026-12-29-joints/joints-upper-second-reader/`): the sphenomandibular ligament ran on the outer side of the inferior alveolar nerve and ended in a point; it now runs between that nerve and the lingual nerve and widens to its foot at the lingula. Alar ligaments made wider, edges of the temporomandibular ligament smoothed.

**When it is joined**: ceilings for simplify.mjs, lines for names.txt and the places that still name the lumps are in `models/body/last-mends/upper/NOTES.md`.
