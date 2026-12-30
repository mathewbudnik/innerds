# vessel-mends

**How.** Every vessel was measured as a tube (middle line and width), the line was laid anew like a springy wire among bones, muscles, nerves and skin, and the shape was bent or run on along it. New vessels are closed, tapering tubes. Courses are from Gray 1918, widths and levels from papers at Europe PMC (`sources.json`). `python3 build.py` makes everything again in about 20 minutes (stages `s_*.py`; `s_second.py` holds the corrections of the second check), `check.py` (17 minutes) measures the finished files. 99 shapes reshaped, 12 objects added to parts that exist (20,044 triangles). In the pictures orange and light blue are new or reshaped.

**Findings.** V2, V3, V23 shin and foot; V4, V20 knee; (a) and the perforating vessels in the thigh; V6 great saphenous vein; V5, V20, V25 shoulder; V21, V12 forearm and hand; V7, V8, V22, V25, (b) chest wall and aortic roots; V20 lumbar and azygos veins; V10 heart. After the second check: fibular veins joined again, popliteal artery and ankle join redrawn, inferior epigastric veins laid in front of the bowel, subclavian and axillary vessels evened, upper left intercostal vein led into the left brachiocephalic vein, 16 loose ends of branches led into their vessels..

**Measured**, on all corners, middles of triangles and middles of edges over 0.8 mm. Nothing more than 1 mm in bone or cartilage (deepest: FJ3479 in the clavicle, 1.0). Nothing outside the skin. No open edges, flat faces or self-crossings. No contact lost, and no end set free: an end counts as joined only if its middle lies inside the other vessel (210 do). Steps at joins at most 0.13 mm in the middle line and 0.09 in half width, except femoral to popliteal artery: 0.25 left and 0.15 right in the middle line, 0.12 in half width. The first two perforating arteries reach the femur 123.8 and 177.1 mm below the greater trochanter (published 123.4 and 178.9).

**Uncertain or not as good as it should be**
- 18 pairs overlap by more than 1 mm with another vessel, a nerve or the gut: the femoral veins in the femoral arteries 2.2 and 2.1 (as in the original), the others 1.0 to 1.4 (`measure.json`). New among them: right tibial nerve in the popliteal vein 1.2, azygos vein in a small branch of the aorta 1.3.
- The azygos arch presses 3.1 mm into the upper lobe of the right lung and 1.4 into lymph nodes; a rib artery lies 2.1 in the liver (1.8 before).
- Muscles that fill the space of a vessel are still entered: soleus up to 14 mm (as before), tibialis anterior 9.5, gracilis 7; the perforating vessels end inside muscles on purpose. The upper left intercostal vein enters the sternohyoid by 1.8.
- Where there is no room, vessels are narrowed to about half (FJ3658, FJ1985, FJ1994, FJ1991, FJ1977).
- Estimated, no published figure found: widths of the perforating vessels, levels of the lower two, widths of the superior epigastric vein, the left marginal artery and the right marginal vein. The left internal thoracic vein mirrors the right.
- Widths of the original that miss the published ones and were left: subclavian vein 6.6 mm (9.5), suprascapular artery 1.3 (2.5), superior epigastric artery 2.7 (1.6 to 1.9), right ascending lumbar vein 4.4 (2.75).
- Branches overlap at forks and are not welded; a fine seam can be seen there from close by.

## 2026-12-29
Six shapes in reshaped.npz come from other scripts now: FJ2121, FJ2176, FJ2093, FJ2197 from `last-mends/lower/for-the-team.npz`, `nerves:left-` and `nerves:right-brachial-plexus` from `last-mends/upper/for-the-team.npz`. After building this piece again, put them in again.

The rough lower ends of the popliteal vessels: the arteries and veins of the lower leg are now drawn in one run with them (`TRUNKS` in `prepare.py`): FJ2065, FJ2087, FJ2093, FJ2130, FJ2172, FJ2197 with the arteries, FJ2118, FJ2183, FJ2187, FJ2173, FJ2193, FJ2200 with the veins. These twelve keys are still read from here, but in the finished body their shapes are called `<part>:trunk`. Measured on the left: in all neighbors together popliteal, tibial and femoral vessels and the veins of the lower leg stand on less area than before, the fibular artery on 2 % more (1,392 → 1,422 mm²), the external iliac artery on 21 mm² more, at the aorta it comes from.

FJ2097 and FJ2132 have their arch over the patella raised along with it, by `last-mends/shapes/shapes.py`. After building this piece again, run it again.
