# head-mends: nerves and glands of head and neck

**Files.** `python3 build.py` makes `head-mends.glb` (17 parts, 11,922 triangles), `reshaped.npz` (11 keys, 10,986; 4,640 of them belong to four branches of the source that were only cut shorter and had 4,882 before, so without these the piece has 18,268), `parts.json` and `sources.json` (100 s; Blender only writes the glb). `python3 check.py` measures the finished files into `measure.json`. `python3 pictures.py` draws `shots/`. Landmarks and their sources are in `routes.py`.

**How.** Landmarks were read off cross-sections of this body (now-2, with the new shapes of joints-upper, muscle-mends and vessel-mends of 2026-12-28 laid over it) and set where Gray 1918 and StatPearls put each nerve. Each line then settled like a springy wire among its neighbors. The right side starts as the mirror image of the left. At a fork the trunk runs on as one branch and the other starts inside it; they overlap and are not welded.

**What is there, measured**
- Olfactory bulb 11.3 x 3.6 x 2.4 mm (published 10 x 3.5 x 2.4), abducens 0.92 wide (from a mean of 0.67 square mm, range 0.30 to 1.74), oculomotor 2.2 (2.7), glossopharyngeal 1.2 (1.2), hypoglossal 1.5 (about 1.6), duct 49 by 1.5 (50 by 1.5), parathyroids 5.3 to 6.7 long.
- All ends reach what they belong to, 0.14 mm inside at least; `check.py` tests the free end of each glossopharyngeal branch by itself (stylopharyngeus 1.1 mm deep, carotid fork 0.7); new meshes are closed, face outward, do not cross themselves; nothing lies outside the skin.
- Oculomotor nerve: its trunk tapers out inside the two branches of the source. The lower one (FJ1293, FJ1344) ran on for 7 mm behind the fork, through up to 2 mm of the anterior clinoid process; that end is cut off, and the cut lies inside the new trunk.
- Hypoglossal nerve lies on the outer side of the tongue from y -118 to -128, half its surface free, and sinks in only further forward.
- Glossopharyngeal trunk winds round the back and outer face of the stylopharyngeus. Hypoglossal nerve passes deep to digastric tendon and stylohyoid. From the jaw inward: sublingual gland, duct, genioglossus.

**What is not right**
- **Olfactory tract**: in this body the brain sits higher above the ethmoid bone than in life. The bulb lies 16 mm below the lobe and the tract climbs at up to 41 degrees; the front edge of the sphenoid bone bars a gentler rise.
- **Hypoglossal canal is closed** in this skull; the nerve runs through solid bone there. In the superior orbital fissure the abducens touches the bone.
- **Trochlear nerve** stays outside the brain stem (center 0.35 mm off, half-width 0.44, so it dents it by 0.1) but lies up to 1.7 and 1.9 mm deep in the temporal lobe, which touches the stem.
- **Tight places**: where muscle, artery and pharynx touch, the nerves press in. Glossopharyngeal: 1.2 (left) and 1.1 mm into the stylopharyngeus, 1.0 into the left digastric, less than 0.5 into the external carotid. Hypoglossal: 1.6 and 1.6 into the middle constrictor, 0.7 into the left digastric tendon (center line 0.1), 0.7 and 0.8 into the mylohyoid. On the left it still turns sharply under the tendon (radius about 4 mm): tendon, constrictor, external carotid and lingual artery leave no wider way; about 200 other courses were tried. Rami: at most 0.7 into the longus capitis, 0.9 into the scalenes.
- **Submandibular gland**: 6.0 cubic cm (source 1.8, published 11.6), 12 mm back and 14 mm down from the old place. A small lymph node vessel passes through it (3.7 mm deep left, 1.5 right).
- **Sublingual glands** press 1.6 (left) and 1.1 mm into the tongue, the ducts 1.6 and 1.4; left gland and duct overlap by 0.7.
- Small branches, rootlets and the single thread per ramus are typical, not measured.

**Left out:** olfactory threads through the cribriform plate, ansa cervicalis and links with C1, tympanic branch, otic links, inner-ear endings, pharyngeal plexus, ducts of the sublingual gland.

## Repairs of 2026-12-29
Submandibular glands (FJ2766, FJ2768): the crater of the cut-out lymph node is filled to the smooth outline, by up to 2.6 and 2.4 mm; 5.99 cubic cm (5.96 before). The node moved beside the gland (key in head-vessels) and rests in a shallow bed, 0.7 and 0.5 mm deep. `build.py` overwrites this: run `models/body/last-mends/upper/glands.py --write` after it. Before-state in `models/body/backup/2026-12-29-repairs/head-mends/`.
