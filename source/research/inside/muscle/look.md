# Biceps, down to what makes it pull: how it really looks, for the modeler

We build the RIGHT biceps of a man: FJ1478 long head, FJ1512 short head (the M shapes are exact mirrors). See `pictures/mesh-views.jpg` (front, inner side, back, outer side), `mesh-ends.jpg` (shoulder, elbow) and `mesh-cuts.png` (six cuts, front at the top, inner side at the right; red long head, orange short head, violet brachialis, green coracobrachialis).

- Codes such as [MA] are sources, listed at the end with the place in the source. Long lower-case names are folders in `references/`.
- "By eye" is my reading of a picture. "Calc" is my arithmetic from sourced numbers. "Ours" is measured on the shapes. Sizes in mm unless stated; 1 µm is a thousandth of a mm, 1 nm a thousandth of a µm.
- Colors are measured patches from `swatches.json`. Living = in the body during surgery. Fresh = just removed, or a fresh-frozen donor.
- **From the single fiber down nothing has a color you could see in life.** In the references red and yellow, pink and violet are dyes; green and red are glowing labels; gray is electrons; rainbow colors only tell pieces apart. A color on those parts is our code. Say so on the page.

## 1. The parts

| Part | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| Muscle, bare | living, lit `#732e27`; plain `#541b1e`; shade `#4f1418` | Wet; short broken white glints that follow the strings | Strings (bundles, 1 to 2 wide [AK]) side by side along the belly, dark lines between | muscle-strings-living-abing2022, biceps-under-sheath-living-bhandari2009, by eye | Yes; first is a thigh muscle |
| Sheath of the muscle (NEW) | belly seen through it: fresh `#783840`, living `#7a1d1e`; where thick `#904c52` | Thin glossy film, long soft highlights | See-through: tint the belly, do not hide it. Hair-thin red vessels in it, whitish patches | whole-muscle-fresh-persad2022, biceps-under-sheath-living-bhandari2009, by eye | Yes |
| Front sheet of the short head (NEW) | fresh `#cfb49b` at the bone, `#c4a48d` lower down | Pearly, satin shine along the streaks | White and gray streaks lengthwise; full width from the bone on; its lower end frays into white threads on the muscle; inner edge of the head stays bare, dark `#743b30` [CR fig. 5]; streaks and threads by eye | short-head-strap-fresh-crichton2009, short-head-sheet-and-muscle-fresh-crichton2009 | Yes |
| Long-head tendon | none measured; use `#cfb49b` | Smooth, satin | Flat cord with fine lengthwise threads; the side on the bone is fibrocartilage, nearly without vessels [KO] | words | Color approximate |
| Elbow tendon | fresh `#dc996b` in warm light; pull it toward `#cfb49b` | Satin, lengthwise glints | Begins as a sheet on the lower belly, narrows to a band; two strands (long and short head) in 91% on leaving the belly [BO] | elbow-tendon-fresh-qawasmi2025; biceps-drawn-sobotta1914 | Fair |
| Side sheet of the elbow tendon (NEW) | fresh `#cd695a`, muscle shows through | Thin, shiny | Fan of fine white threads, fading out into the sheath of the forearm muscles | same two | Yes |
| Bundles in their sheaths | as bare muscle; seams `#904c52` | Cut face moist, fine-grained | On the cut: many-sided tiles 0.2 to 0.5 wide, grouped in fields of 0.4 to 1.0 by thicker whitish seams; vessels, nerves and spindles sit where seams meet [SO 91-93] | bundles-in-section-debruin2014, bundle-and-spindle-drawn-sobotta1903, by eye | Pattern yes; seam color borrowed from the outer sheath |
| Artery and vein | no clean patch: use the project's `artery` and `vein` | | They branch before they enter, then run in the seams | nerves-and-vessels-living-jackson2026 | No color |
| Capillaries (NEW) | code | | Long narrow meshes along every fiber, short cross links [SO 93] | words; count [MC] | Layout yes |
| Nerve | living `#b0585c`, thin branch `#9a3c46`, warm light `#d87a5f` | Satin cord | Faint cross bands, hair-thin vessels along it (by eye); about 8 end branches to the biceps [CB] | biceps-under-sheath-living-bhandari2009, nerves-and-vessels-living-jackson2026 | Yes |
| Muscle spindle | code (dyes: fibers `#99638e`, capsule `#91748b`) | | Long thin spindle: capsule of 4 to 8 layers like an onion, clear fluid, 8 to 20 thin fibers of unequal width [BD, KR]; nerve ending wound round their middle [BB fig. 1, cat] | spindle-section-marinho2009, plate 12 fig. 2 | Form yes |
| Fiber, membrane, nuclei | code; suggestion: `#732e27`, lightened | Smooth tube | Five- to six-sided where packed (by eye). Faint cross stripes. Nuclei: long flat ovals, all just under the membrane [SO 91-93], evenly scattered, not in one line [HA fig. 2] | bundles-in-section-debruin2014 | Form yes |
| Motor end plate | code | | In people 3 to 5 separate round patches in one loose group, fed by one very thin nerve fiber: not the big pretzel of the mouse [JO fig. 1] | end-plates-jones2017 | Yes |
| Myofibrils | code; order of lightness from the electron picture: light band 149, middle of the dark band 132, dark band 111, Z disc 5 (of 255) | | Parallel striped rods; stripes of neighbors nearly level, stepped by 0.2 to 0.4 µm (by eye) | fiber-electron-micrograph-howard | Yes |
| Calcium store | code | | Lacy sleeve round each myofibril: small flat sacs at both edges of the dark band, a collar with holes over its middle, an open net over the light band and Z disc [HY, OG] | words only | Layout yes, look approximate |
| Transverse tubules (SPLIT OFF) | code | | Flat nets straight across the fiber, two per sarcomere, at the edges of the dark band, not at the Z disc [HY]; few links lengthwise, mostly near the fiber's edge | tubules-3d-cully2017 | Yes |
| Mitochondria | code | | In pairs, one on each side of a Z disc, bent round the myofibrils: long and thin in white (fast) fibers, stubby in red (slow) ones, where thin stalks and rows also run lengthwise [OG]; half branch evenly, most of the rest across the fiber [VI] | fiber-electron-micrograph-howard, mitochondria-3d-vincent2019 | Yes |
| Thick filaments | code `#e2b2be`, heads `#deca30` | | Straight shaft, bare in the middle, three pairs of heads per row, each row turned 40 degrees (calc). At rest the heads lie back on the shaft [SQ], at work they reach the thin filaments | filaments-in-place-wang2021 (mouse) | Yes |
| Thin filaments | code `#4b893c`, tropomyosin `#768ac6` | | Two strings of beads twisted together, a strand in each groove, a three-part knob (troponin) every 37 nm [WA fig. 6] | same | Yes |
| Z discs | code, darkest | | Not a solid plate: a square net of thin filament ends from both sides, tied by short slanting rods [LU]. Thick filaments stop short of it; titin is anchored in it | WA fig. 7D-F | Yes |
| M line (NEW) | code | | Five fine cross lines in the very middle, the inner three strong in every fiber type; they tie the thick filaments together [SJ] | words | Fair |
| Titin | code | | Thread, slack and springy in the light band, then straight along the thick filament to the M line [SQ fig. 1, BE] | words | Yes; drawn thickness is free |

- Take sheet and muscle from one photo (`#cfb49b` beside `#743b30`): if you brighten the muscle, keep that step in lightness (75 to 32).
- Bare living muscle is very dark (lightness 19 of 100). On our dark page start from the lit values (29 to 32).
- Fat (fresh `#cd9061`) fills the grooves between the muscles in both donor photos (by eye); a little in the seam where the vessels enter looks right.
- Elbow, strap and nerve photos have a warm or red cast. The brightest spots in all living photos are flash.

## 2. Sizes

| Whole muscle | Real | Ours | Do |
|---|---|---|---|
| Volume, both heads | 125 cm3, only 4 people, 95% range up to 253 [AD]; 164 g in a dissection [BA] | 169 cm3 with tendons (95 + 74) | Keep |
| Largest cross-section | 10.8 ± 2.2 cm2 untrained men, 18.4 ± 2.7 trained [MA] | 14.5 at z 1165 (8.0 + 6.5) | Keep, a strong man's arm |
| Long-head tendon | 98.5 long to the first muscle; 6.6 wide at the joint, 5.1 to 5.3 lower [DE] | about 120 long; 6.0 x 4.3 | Keep path and width |
| Short head near the bone | strap 24.3 ± 6.7 wide, 5.8 ± 1.1 thick, 142 mm2; front sheet 117 ± 11 long, a quarter of the thickness [CR table 1, results] | round cord 9 x 6, 40 to 45 mm2, for the top 60 | **Rebuild 24 x 6** |
| Elbow tendon | 92 long, 2.9 to 6.1 thick [BH]; 8.4 ± 1.9 x 2.7 ± 0.7 [BL] | about 70 long, 10.5 x 5 | Build 90 x 8.5 x 3 |
| Its foot on the radius | 21 x 7, starts 23 below the rim of the radial head [AT]; 20.5 x 9.7 [CH] | 21.6 x 8.8, starts 16 below | Keep |
| Side sheet | 45 to 62 long, 5 to 26 wide [CA]; 0.85 ± 0.28 thick [BL] | missing | Build 55 x 11 at its root, wider below |
| Sheet inside the lower belly | 39.6 ± 10 wide, 0.75 ± 0.24 thick [BL] | missing | Add; the fibers end on it |
| Bundle length | 143 (138 to 149) with the elbow at 25 degrees [AD], 25 shorter at 80 [NE] | surface only | Grain lines this long |

| Inside, in people | Measured in | Real | Build |
|---|---|---|---|
| Bundle width | in general; forearm | 1 to 2 [AK]; 0.4 to 1.0 between thick seams, smallest 0.2 (by eye, BR fig. 6A). Biceps: not found | 1.2 for the enlarged one |
| Number of fibers | biceps | 194,000 ± 50,000, an upper bound by the authors' own words [MA]; 234,000 to 253,000 [KL]; 172,000 to 419,000 [MD] | say "about 200,000" |
| Fiber width | biceps | men 87 µm (5,881 ± 1,726 µm2 as a circle); slow fibers 73 to 82, fast 90; women 71 (calc from MA, MC, MI). 46 to 48% are slow [MA] | 87 µm, mixed 70 to 95; about 115 fibers in a 1 mm bundle (calc) |
| Sheaths | forearm | 1.1 µm round a fiber, 7.5 round bundles, 32 ± 7 the thick seams [BR figs. 5-6] | true only on the cut |
| Capillaries | biceps; thigh | 5 round each fiber [MC]; opening 5.3 x 3.6 µm, wall 0.5, corrected for shrinking [GI] | 5, each 6 µm |
| Spindles | biceps; in general | 320 in one muscle [BA]; 0.75 to 4 long, 0.08 to 0.2 wide [BD]; inner fibers 8 to 25 µm wide, up to 8 long [KR] | one, 0.15 wide |
| Nerve | biceps | 1,826 nerve fibers in its branch [SC] | |
| Nuclei | thigh | 154 per mm of fiber [HA]; 10 to 15 µm long (by eye, HA fig. 2a) | 15 per 100 µm |
| End plate | lower leg | 36 µm across, 3.9 patches of about 8 µm (calc), nerve fiber 0.84 µm [BM table 1] | 4 patches |
| Myofibrils | biceps | 0.98 µm wide (0.748 ± 0.192 µm2); 8,800 per fiber, an upper bound, about 7,000 if they fill 80 to 85% [MA] | 1 µm |
| Tubules | **rat**, not people | flat: 38 nm along the fiber, 132 across it, an estimate [JA]; gap to the sacs 9 to 12 nm [AQ] | these, say so |
| Mitochondria | not stated; thigh | 0.15 to 0.25 µm thick, 0.3 to 0.6 long on the cut (by eye, howard); 3% span a whole sarcomere [VI] | 0.2 x 0.5 µm, branched |
| Sarcomeres in a row | biceps | about 40,000 from end to end of a bundle [AD] | say it |
| Thick filament | forearm; in general | 1.66 µm long [LI]; 30 nm wide with heads [AK], shaft 16 (by eye, WA fig. 3C, mouse); bare middle 154 nm, 49 rows of heads per half, 14.5 nm apart [BE] | as is |
| Thin filament | forearm; shoulder, chest | 1.30 µm long [LI]; 1.19 to 1.37 [GO]; 10 nm wide [AK] | 1.30 µm |
| Spacing | biceps | thick to thick 42.4 ± 2.5 nm [MA]; thin to thick 24.5 (calc); two thin for each thick; about 480 thick in a myofibril (calc) | hexagons |
| Z disc, M line | not stated | Z 95 nm in slow fibers, 74 and 69 in fast; M 89, 79, 60 [PY] | 95 and 89 |
| Titin | in general; calf | 6 threads per half thick filament [SQ]; one springy stretch grows from 100 to 550 nm between 2.4 and 4.0 µm [TR] | 6 on the middle filament, 1 on the others |

| Sarcomere (filaments never change length) | Length | Light band, each side | Gap between thin ends | Overlap, each side |
|---|---|---|---|---|
| **At rest**: elbow at 25 degrees, living biceps [AD] | 3.58 µm (3.44 to 3.72) | 0.96 | 0.98 | 0.34 |
| Elbow at 80 degrees (calc, AD and NE) | 2.95 | 0.65 | 0.35 | 0.65 |
| **Pulled together**: thin ends just meet (calc, LI) | 2.60 | 0.47 | 0 | 0.83 |

With the elbow fully bent it is probably 2.1 to 2.3 µm (calc from MU and PA); then the thin ends cross. Do not draw that.

**How far to enlarge.** Phone screen 65 wide [PH], picture 60, smallest tap target 4 (24 CSS pixels [W3]). The whole muscle, 90 tall, is then 0.26 of life size, so a piece that stands beside the life-size muscle in one file needs the second factor. All calc. In our kit such a piece is a group marked `appears`, modeled clear of the rest; `clears` takes the step before away; six stages at most (web/kit/MANIFEST.md). No page uses this yet: the finished kidney has no enlarged nephron to copy.

| Step | Field | On the phone | In the file | Sizes on the phone | Not true to scale: say it |
|---|---|---|---|---|---|
| Window in the belly | 20 x 30 | x3 | x12 | bundles 3 to 6 | seams drawn thicker |
| One bundle | 1.2 | x50 | x190 | fibers 4.3, spindle 4 to 10 | capillaries 0.3: draw 1; spindle cut short; fiber sheaths as gaps |
| One fiber | 0.1 | x600 | x2,300 | fiber 52, end plate 22, nuclei 6 to 9, stripes 2 | myofibrils 0.6: one rod for about 25 |
| A few myofibrils | 6 µm | x10,000 | x38,000 | myofibril 10, sarcomere 30 to 36, mitochondria 1.5 to 6 | tubules 0.4 x 1.3: draw 2 to 3 times thicker |
| One sarcomere | 3.6 x 0.2 µm | x15,000 along, x150,000 across | x58,000, x580,000 | 54 long at rest, 39 pulled together; 19 thick filaments 30 wide | ten times too thick; 9 rows of heads per half, not 49 |

## 3. What is wrong or missing in the shapes

Fit to show alone and larger? The two bellies yes, after smoothing. The tendons no: rebuild all ends.

1. The short head ends at the shoulder in a thin round cord. In all 5 shoulders dissected it was a broad fleshy strap under a front sheet, no tendon [CR]. This is the worst fault.
2. The short head stops in a ragged point at z 1065, on the front of the long head, 71 above the lower end. The whole elbow tendon belongs to the long head. Give it a short-head strand and the side sheet.
3. The elbow tendon keeps its flat side sideways down to z 1014. Really muscle and tendon turn a quarter from top to bottom [AT] and the front face ends up facing outward [G 444].
4. Very coarse: 712 and 932 points, mean edge 8.4 and 6.7, longest 49 and 58. Weld at 0.02 first (seams are split), drop the loose two-triangle slivers (1 and 7), then subdivide and smooth.
5. One skin for muscle and tendon. Long head: muscle from z 1258 down to z 1063. Short head: muscle from the bone on.
6. Vessels run through the muscle: the brachial artery (FJ2271) is sunk into the short head from z 1165 to 1100, up to 13 of its 23 mm2, and its one companion vein (FJ2341) lies wholly inside the short head from z 1190 to 1120. Move the vein back beside the artery and press a groove for both.
7. Missing altogether: sheath, front sheet, side sheet, inner sheet, the nerve (BodyParts3D has none in the arm) and the muscle's own artery and vein. The shapes are empty skins.

## 4. How the parts lie (right arm: front -Y, inner side +X, z in mm)

- Long-head tendon: from the top of the socket (-138, -72, 1328), 19 degrees upward over the ball of the humerus, highest at (-159, -87, 1337), then down the groove at x -177, 4 degrees off upright.
- Short head: from the coracoid tip (-138, -100, 1324) down, outward and slightly back, 31 degrees off upright, to z 1270.
- Bellies: side by side, 20 to 22 between centers, short head on the inner side, both 10 to 12 degrees off upright like the humerus. Widest at z 1165 (35 x 31) and z 1176 (34 x 30). Lower down the short head wraps the inner front of the long head like a crescent. They part by hand down to 75 above the elbow joint [G 443], z 1110.
- Behind both: brachialis from z 1215 down. Behind the inner side of the short head: coracobrachialis, down to z 1170. The humerus touches the back of the long head above z 1165.
- Brachial artery with two companion veins: straight behind the short head at z 1190 (17 back from its center), beside the elbow tendon at z 1050 (11 inward). The biceps edge overlaps it [CU 99-107].
- Nerve: pierces coracobrachialis, runs down and outward between biceps and brachialis, comes out at the outer edge of the tendon [CU]. First biceps branch at 37.1% of the way from coracoid to outer elbow knob, last at 55.7% [CB]: z 1223 to 1173.
- Main artery of the biceps: from the brachial artery, enters about where the nerve gives off its brachialis branch [KA], 193 below the acromion [BP]: z 1150 (calc). So nerve and vessels enter from behind and from the inner side.
- End plates lie in a band 10 wide like an upside-down V: z 1125 at the outer edge, 1165 in the middle, 1133 at the inner edge [AM].
- Elbow: tendon 15 degrees outward to the inner side of the radius; long-head strand ends higher, short-head strand lower [AT]. Side sheet leaves the tendon's inner edge, down and inward across the artery [G 444].
- Fiber, from outside in: membrane, nuclei, myofibrils; tubule nets start at the membrane. Capillaries lie outside, in the corners between fibers (by eye).
- Sarcomere at rest, from the Z disc: thick filaments begin at 0.96 µm, thin ones end at 1.30, M line at 1.79. Across: thick ones in triangles, one thin in the middle of each triangle, so six round each thick; loose order in the light band [WA fig. 6H]; square net at the Z disc, the other side's ends in the middle of the squares [WA fig. 7F, LU].
- Keep the long axis upright (Z) in every step, shoulder end up, so nobody loses the direction of pull.

## 5. Taking it apart (seen from the front and inner side, about (0.6, -0.8, 0); anatomy from the books, the order of the enlarged steps is my suggestion)

Closed: the whole muscle, with scapula, humerus, radius, brachialis and coracobrachialis as faint context. Then six stages, as many as the kit allows:

1. Sheath: opens along the front, two flaps to the sides.
2. Heads: they part from above to z 1110, short head inward [G 443]. Nerve and artery now show, coming from behind between biceps and brachialis; follow them into the muscle [CU]. (The books first free the short head from coracobrachialis [CU].)
3. Window and bundle: a block of 20 x 30 lifts forward out of the short head near z 1165, where nerve, artery and end plates are close together. Beside it the enlarged bundle: sheath off, front fibers aside, capillaries, spindle out of its seam.
4. Fiber: end plate off, membrane back, nuclei, then rods.
5. A few myofibrils: mitochondria out, store off like a sleeve, tubules last.
6. Sarcomere: slide from 3.58 to 2.60 µm, then Z discs apart, thin filaments out, thick ones, titin.

## 6. Not found

- Thickness of the biceps's own sheath. The arm's outer sleeve over it is 0.61 ± 0.11 [PI]: stay thinner. Number of bundles in the biceps, angle of its bundles to the tendon.
- A living biceps with a color chart, a photo of one fresh human fiber, clean patches for artery and vein, width of the vessels that enter.
- Human widths of tubules and sacs; an open picture of the human store in 3D; mitochondria share in the biceps. End plates and nuclei measured in the biceps (ours: leg and thigh).

## 7. Sources (abstract unless another place is named)

- **G** Gray 1918, archive.org/details/anatomyofhumanbo1918gray (page). **CU** Cunningham 1920, .../cunninghamsmanua01cunnrich, pp. 99-107. **SO** Sobotta 1903, .../cu31924001036429 (page). **BD** Böhm, Davidoff, Huber 1904, .../textbookofhistol00bh, p. 175.
- **MA** Maeo 2024, results, discussion, figs. 2-5, PMC11419278. **AD** Adkins 2021, pmid 34172565; numbers from the results of its open preprint, doi 10.1101/2020.03.12.989525 (the final paper would not open). **NE** Nelson 2016, results, PMC4885783. **MU** Murray 2000, pmid 10828324. **PA** Pappas 2002, 12015351. **KL** Klein 2003, 12811774. **MD** MacDougall 1984, 6520032. **MI** Miller 1993, 8477683. **MC** McCall 1996, 8941522.
- **CR** Crichton 2009, PMC2878700. **DE** Denard 2012, 22925883. **KO** Kolts 1994, 8304595. **BL** Blasi 2019, 30187110. **BH** Bhatia 2017, 28052833. **AT** Athwal 2007, 17923307. **CH** Cho 2011, 21698491. **BO** Boyle 2022, 34973425. **CA** Caetano 2018, results, PMC5771790. **PI** Pirri 2021, PMC8700752.
- **KA** Kanbayashi 1993, 8469520. **BP** Bhandari 2009, methods, PMC2845356. **CB** Cambon-Binder 2015, 25193328. **SC** Schreiber 2015, 25539320. **AM** Amirali 2007, 18090684. **BA** Banks 2006 in Kissane 2023, extra file 1, row 46, PMC9938265.
- **AK** Al-Khayat 2013, first section, general values for striated muscle, PMC3963759. **BR** de Bruin 2014, PMC4076209. **GI** Gidlöf 1988, 3350624. **KR** Kröger 2021, introduction, PMC7788844. **BB** Bewick 2015, PMC4281366. **HA** Hansson 2020, results, PMC7722898. **BM** Boehm 2020, PMC7542190. **JO** Jones 2017, PMC5723673.
- **HY** Hayashi 1987, 2443041. **OG** Ogata 1997, 9185987. **JA** Jayasinghe 2015, text to fig. 4, PMC4748971. **AQ** Al-Qusairi 2011, PMC3156648. **VI** Vincent 2019, results, PMC6513570. **LI** Lieber 1994, 8201427. **GO** Gokhin 2012, 22075691. **PY** Payne 1975, 124767. **SJ** Sjöström 1982, 7054271.
- **WA** Wang 2021, results, PMC8054911. **BE** Bennett 2020, introduction, results, PMC7427331. **LU** Luther 2009, PMC2799012. **SQ** Squarci 2023, PMC9992839. **TR** Trombitás 1998, 9724620. **PH** iPhone 15 (1179 pixels at 460 per inch), support.apple.com/en-us/111831. **W3** WCAG 2.2, 2.5.8, w3.org/TR/WCAG22. Shapes: BodyParts3D, © The Database Center for Life Science, CC BY 4.0.
