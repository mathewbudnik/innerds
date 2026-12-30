# Muscle mends

What the reviewers found missing, misplaced or broken off in the muscles (B2, B3, B11, B13 to B17, B23). `build.py` makes it in plain Python (Blender only writes the file), `check.py` measures the finished files into `measure.json`, `shots.py` draws `shots/` (new or moved: the stronger red). 12 parts, 29,980 triangles; 46 shapes moved, 195,460 triangles (196,520 before).

**To do by others**
- When this goes in, delete `'extensor-indicis'` from DIFFERS in `make_manifest.py`: that tendon now ends at the knuckle.
- head-vessels: its external jugular vein (glb of Dec 28, 00:32) lies under platysma but for 3 to 6 mm², at most 0.8 mm. If the vein moves, run `check.py platysma_cover`, and `build.py platysma` if more shows. The facial vessels and nerve at the jaw still cut the sheet (up to 2 mm).
- vessel-mends: FJ2119, FJ2095, FJ2174, FJ2204 (first space of the foot) are moved here. FJ2073 ends 2 mm short of FJ2068.
- belly: FJ2588 to FJ2593 (ileum) are moved here, which put them deeper (mm, before in brackets) into the bladder, FJ2590 5.6 (4.9) and FJ2591 5.5 (4.6); the right femoral vein, FJ2592 4.6 (3.4) and FJ2593 2.9 (2.3); the right iliac veins, FJ2592 2.6 (1.7); the left iliac nodes, FJ2589 2.0 (0); the left iliac veins, FJ2589 1.6 (0). Please lead these loops clear.

**New** (published value in brackets)
- Inner rib muscles, spaces 1 and 2, 3.4 mm thick in front (4.2). Lung seen there: 16.8 cm² before, now none.
- Linea alba, 3 mm thick (3), 4 at the navel. The gap between the straight muscles sets its width: 14 to 17 mm free above the navel (15 to 16), 16 at it (19 to 23), 12 to 7 below (5 to 6); 1 to 2 mm more on each side lies in the muscles.
- Multifidus, 70 bundles a side, from just above the fourth opening of the sacrum to C2, one bundle a side from the hip bone. Over it the flat common tendon of erector spinae, on sacrum and spines L1 to L5, running out thin beside T11 and T12.
- Foot: four dorsal interossei, 4.2 to 2.4 cm³ (first: 4.0); short toe extensor, 5.9 cm³ (7.7, one woman).
- Fingers: hood, middle slip and two side bands as one closed sheet per finger; the cords run into it, the lumbricals into its side band toward the thumb.

**Moved**
- Nape: trapezius, splenius, semispinalis, up to 14.5 mm. Deep things seen before trapezius: 300 of 9,634 lines before, now none.
- Platysma reaches 53 to 83 mm below the line between the collarbone's ends, measured along the sheet (55 to 84). Its rim is 0.7 mm thick, half sunk: a thinner one turns over when the page thins it. Sternocleidomastoid is 5 % smaller to leave it room.
- Longissimus aside by up to 33 mm, 1 % smaller; iliocostalis 11 % smaller, thinned from its deep side at the lower end, to give multifidus room.
- Ends led into their bone: long extensor of the big toe, short abductor and flexor of the thumb (both heads of the flexor on the thumb side of the base, the long flexor tendon free beside them), omohyoid (cut at the shoulder blade's border), sartorius. Sartorius now holds the shin over 31 mm (32, 26 to 37); before, it hung 5 to 10 mm off it. Gracilis and semitendinosus already lie there.
- Deep fibular nerve under the short extensor tendon of the big toe, then on the first interosseous.

**After the audit of 29 December 2026** (`ends.py`, a last step after `build.py`, which otherwise puts the old ends back; it starts from `last-mends/muscles/before-ends.npz`)
- The rear rim of platysma (FJ1558, FJ1587), a collar 2.8 mm (most 11) off the neck, lies 1.8 mm (middle) off trapezius and sternocleidomastoid. At the lower neck, over the external jugular vein, it stays as far off as it was, up to 8.8 mm, so that it does not cut that vein or the lymph nodes.
- The lumpy ends of the short thumb muscles (FJ1469, FJ1514, FJ1483, both hands) thin out over 23 mm to flat tips on the first bone of the thumb.

**Not as good as it should be**
- Multifidus is too slim low down: 44 % of the disc at L4/5 (58), 42 % at L5/S1 (78). The groove of this body has no more room (94 % given out). Between the bundles 12 to 45 % stays empty, 77 % at the sacral ends. In the neck 0.8 to 1.0 cm² (1.3 with the short rotators). Some bundles bend at a slight angle.
- The fine relief of the rib muscles is mostly lost when the page thins them.
- After the page thins them, platysma shows a few shallow dents and the finger cords small slits where they end.
- Skin: platysma lies up to 1.4 mm in it; one point of the right sartorius, above the knee and as the source has it, stands 0.4 mm outside (114 points of both before).

**Overlaps over 2 mm** (all in `measure.json`)
- Foot vessels between the heads of interossei 2 to 4, where they pass in life (3.7). Common tendon and multifidus in the lumbar spines and each other (2.9). Rib muscles in breastbone and first rib (2.2). Multifidus in the sacrum (2.8) and the rear spinal nerves (2.3).
- The fibular nerve, pressed under its tendon, dips 1.2 mm into artery and bone; sartorius touches the popliteal vein (1.4). Deeper overlaps of moved muscles, such as sternocleidomastoid in the breastbone (9), are the source's own.

**Left out**: links between the finger tendons, small ligaments of the hoods, tendon sheaths, bursae.

**Sources**: `sources.json`; some papers were read only as abstracts, which the list says.

## 2026-12-29, the last small faults
The scripts stand in `last-mends/leftovers/`; each writes an npz whose keys were put into `reshaped.npz`. They work on the shapes of `models/body/now` as it was on 29 December, before these changes. After a new run of `build.py` or `ends.py` put them in again: flank, tendons, thumb, platysma, in any order.
- `flank.py` (`muscles:left-` and `right-external-oblique`, now with a third array `|t`, the share of tendon at each point, which `prepare.py` reads): the ragged rear edge with holes is replaced by one sheet that runs on under latissimus. Only the rear part is new, from z 1003 to 1114 mm; the front is the old mesh, point by point. 5,800 → 21,200 triangles before thinning. It now touches more, because it covers more: outer intercostals 302 → 460 mm² left and 184 → 334 right at about the same depth (1.4 and 1.1 mm); left latissimus 0 → 30 mm², 0.1 mm; ribs 8, 10 and 12 at most 18 mm² more, 0.4 mm. Second reader: the sheet had 6 and 11 small tunnels where it stepped down under latissimus, two of them open to view as the holes at its front edge; it now sinks in as a slope and none is seen any more (one of 0.25 mm² is left on the right, under latissimus).
- `tendons.py` (FJ1423, FJ1395, FJ1444, FJ1405, FJ1440 and their mirror images): the ragged lower ends of iliotibial tract, biceps femoris, Achilles tendon and tibialis posterior are cut along one line and sunk into their bone. Moved by up to 3.5 mm. Second reader: the wrinkles at the ends of tract and biceps are smoothed away on a grid (`evened()`). They stand deeper only in the bone they are fixed to: fibula 4.1 → 4.4 mm (area 562 → 173 mm² left), calcaneus 2.0 → 3.9, navicular 0.8 → 2.9; the short head of biceps also in its own long head (1.1 → 2.0 mm) and in soleus (1.1 → 1.3).
- `thumb.py` (FJ1469, FJ1514, FJ1483 and mirror images; the right is the mirror image of the left): the three flat ends are one strip that dips into the first phalanx. Up to 11 mm² and 1.4 mm in the phalanx; right median nerve 4 mm², 0.6 mm. The tendon over the outer sesamoid bone is painted as tendon (`said()` in `prepare.py`; Gray 1918, page 461); it was a red bulb.
- `platysma.py` (FJ1558, FJ1587): the free rim runs in one line; moved by up to 3 mm. More in trapezius by 8 mm² (0.2 mm) on the right, in pectoralis major by 5 mm². The corner at the side of the neck is rounder but still stands off the trapezius, because the jugular vein lies under it. Its paint is all flesh now (`said()` in `prepare.py`); `rim_of()` in `last-mends/muscles/mends.py` is no longer used.
- `simplify.mjs` has `SEAMS`: places where a tendon dips into bone or another muscle, thinned with a ceiling of 0.07 to 0.2 mm, or the seam comes out as a saw edge. The lumbar fascia is unchanged in shape: finer thinning at its midline alone turned the hard crease into a low soft ridge over the fifth lumbar spine. With the ligaments of the spine in single parts, `prepare.py` must name `anterior-longitudinal-ligament` and `supraspinous-ligament` in place of `spine-ligaments` (`last-mends/upper/NOTES.md`); without it the supraspinous ligament comes through the fascia here.

Both rhomboids (FJ1536, FJ1537 and mirror images) in `reshaped.npz` come from `last-mends/shapes/shapes.py`. After building this piece again, run it again.
