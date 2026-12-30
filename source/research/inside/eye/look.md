# Eye: how it really looks, for the modeler

We build the LEFT eye of an adult of about 40. Open first: `pictures/guide-section.png` (atlas against measurements), `pictures/guide-iris.jpg`, `pictures/guide-retina.jpg`.

- "Healy 2026, abstract" is a source and the place in it; [G 1009] is page 1009 of Gray 1918. The list is at the end. Names like `iris-brown` are folders in `references/`.
- "By eye" is my own reading of a picture; "measured on" means I measured that picture. The Surface column is by eye where it names no source. "words" means text only, no picture. "Atlas" is our mesh `eye-male-left`, measured. Sizes are in mm.
- Every color is a patch in `swatches.json` unless the line says otherwise. Cameras differ: compare colors inside one picture, not between pictures.
- "Now" is the value in `SIZE` of the first rebuilt eye (`models/inside/eye/parts.py`) on 2026-12-23. All its sources are still "?". Section 4 supplies them key by key; "check" there means the table has no such key.

## 1. The parts

| Part | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| White of the eye | `#c8c8c4` to `#d6dbd8`: neutral, not cream. Bluish beside the cornea `#9fc2d4`, pinker near the lids `#c6ac9e` | Smooth [G 1005], wet | Below the sharp vessels a second set, paler, violet-pink, blurred. Donor and fixed eyes look tan (`#b38d64`, `#815e48`): do not copy them | `iris-features`, `iris-blue-and-white`, `eye-front` | Yes |
| Film over the white | clear; its vessels `#bc826e`, `#c18477` | Wet, small sharp glints | A net of wavy loops, not a tree. Denser toward the inner corner, where a pink knob sits (`#b36b5b`) | `eye-front`, `iris-blue-and-white`, by eye | Yes |
| White, inside | no patch; cut wall `#e4bd87` (warm lamp) | Dull | Brown, with shallow grooves; openings for the outlet veins half way between nerve and cornea [G 1005], 6.85 ± 1.57 per eye (Tao 2025, Results) | words | Color weak |
| Cornea | clear | The sharpest highlight of the eye | Nothing on it: no vessels (Sridhar 2018, first paragraph) | `eye-front`, by eye | Yes |
| Edge between cornea and white | half way through the fade: `#5a626d` on a dark brown eye, `#708087` green, `#434548` blue | as cornea | A soft fade, never a line: 0.5 to 0.9 wide (measured on seven eyes); widest above and below (Sridhar 2018, second paragraph) | `iris-features`, `iris-brown`, `iris-blue-and-white`, `eye-front` | Yes |
| Drainage ring | none found | ? | Three-sided band of fine mesh in the corner between cornea and iris [G 1005]; a flat canal right outside it, all the way round, 36 to 40 long (Lewczuk 2021, Anatomy) | words | Color unknown |
| Iris, front | section 2 | Soft, moist, behind the cornea's glass | section 2 | `iris-features`, `iris-brown`, `iris-green` | Yes |
| Iris, back | `#0a0a08` | Satin | Even black; Gray calls it deep purple [G 1013] | `front-half-from-behind`, donor | Yes |
| Folds (ciliary processes) | crests `#583f3f` to `#825d52`, valleys `#0d0c09` | Moist | A ruff of long ridges: lilac-brown crests, black valleys, a small fold between every two large ones | `front-half-from-behind` right half; `drawings-front-half`; Rathaur 2026, Results | Color: one donor |
| Flat zone from the folds to the retina | `#0d0c09`; `#472a26` where pigment rubbed off | Moist, dark | Many fine radial ridges [G 1010]; ends at the retina in shallow scallops | same | Yes |
| Ciliary muscle | none found | ? | One closed ring, grayish, half clear, about 3 wide, thickest in front [G 1011] | words | Color weak |
| Threads of the lens | clear (Pan 2023, Introduction) | Fine glints | Three sets: to the front of the lens (45%), its edge (10%), its back (45%), in bands 0.6, 0.8 and 0.7 wide with 0.1 between. They run between the folds and over them, and fray into finer threads at the lens | Rathaur 2026, The Primary Zonule | Yes, no photo |
| Lens | at 40 a faint straw tint; `#f4ad2a` at 58 with light through it; old donor `#9c5e0b` | Like glass | Six or more faint radial lines [G 1020]; colorless in adults, amber in old age [G 1021]. Blue-green light that gets through: about 77% at 40, 64% at 60, 45% at 75 (Kessel 2010, figure 4, read off by eye) | `lens-58-years`, `front-half-from-behind` | Tint at 40 by eye |
| Gel (vitreous) | clear | Soft shine | Hollow in front for the lens [G 1018]; taken out, that hollow carries a black print of the folds | `front-half-from-behind` left half, by eye | Yes |
| Retina | flash `#d64d31`; white light `#ae6e40` | Smooth, wet | The photograph, section 3. The orange is not its own: fresh retina is half clear and purplish, soon cloudy [G 1014]; the color shines through from behind | `fundus-left-hrf12`, `fundus-left-cc0`, `fundus-200deg`, by eye | Yes |
| Macula, fovea | pit `#851a11`, around `#9b311f`; white light `#7a4e2a` | Tiny central glint | Darker red without an edge; no vessels in the pit [G 1018] | same | Yes |
| Optic disc | hollow `#ffc88b`; rim `#f79557` temple side, `#d43f2b` nose side | Matte | Rim slightly raised [G 1015], widest below, then above, nose side, temple side (Jonas 1988). Vessels climb out along the nose side of the hollow | same | Yes |
| Retinal vessels | arteries `#c52920`, veins `#961d15` | Thin light line along the middle, clearest on arteries, 0.03 wide (Alten 2014, Table 2) | Up and down first, then nose and temple; always forking in two, never cross-linked [G 1018]; veins wider and darker | same | Yes |
| Choroid | lining `#2d1912`; its veins seen through the retina `#ef6c52` | Satin | Dark brown or chocolate, thicker behind [G 1009-1010]. Far out: broad orange bands between dark patches | `fundus-200deg`, `front-half-from-behind` | Outer face weak |
| Optic nerve | `#a3807e`, fixed, in its sheath | Satin | Thick smooth cord | `muscles-and-nerve` | Fixed only |
| Six muscles, lid lifter | living `#a2625c`, `#9f5c5b`; fixed `#8c5c4d` to `#774835` | Wet gloss | Pink-red, fine lengthwise streaks, bright red hair vessels; flat pale tendon (no patch) | `muscle-living` (a child), `muscles-and-nerve` | Adult not found |
| Pulley | none found | ? | Ring of fiber and cartilage on the upper inner wall; the upper oblique's round tendon turns in it [G 1022] | `drawing-orbit-muscles` | Shape yes |
| Tear gland | none found | ? | Oval like an almond, two lobes [G 1028]; 20 x 12, lobes 5 and 3 thick (Conrady 2016, 2.1); above, temple side | words | Color unknown |

For the names in `COLOUR` and `TISSUE`: iris strand `#7e523f`, bright `#a96d31`, deep `#482b21`, rim `#4b3d42`, ruff `#67321a`; white `#c8c8c4` (take the neutral tint, make it lighter; `#ece5da` is too creamy); disc rim `#f79557`, cup `#ffc88b`; choroid deep and lining `#2d1912`; ciliary `#583f3f` with second `#825d52`; pigment `#0d0c09`; sheath `#a3807e`. White vessel `#b5483f`: keep, my patches are paled by coarse pixels. No patch exists for fusca, thread, drain, gel, film: those stay "by eye".

## 2. The iris close up

- Zones for an iris 11.84 across (measured on figure 2 of Edwards 2016): pupil 3.5; ridge on a circle of 5.7, 48% of the radius; pupil zone 1.1 wide, outer zone 3.1. The pupil sits 0.4 toward the nose and 0.15 up; [G 1012] also puts it nose side.
- Ridge (collarette): the thickest place of the iris (Yang 2024, 2.2). An uneven zigzag that catches the light, not a circle. Its height: not found.
- Pupil zone: fine straight folds; gray-brown even in blue and green eyes (`#676c6f`, `#58534c`). The pupil's rim is a dark beaded ruff, red-brown where lit (`#67321a`).
- Outer zone: wavy strands, paler than the gaps. Blue `#748b96` over `#454f5b`; gray-green `#7a857d`, orange `#8e7c62` at the ridge; light brown `#7e523f`; dark brown `#4c3029`, almost no strands. Brown in side light: `#62341c`, lit side `#a96d31`, ridge `#893b19`.
- Pits: diamond-shaped gaps, most of them at the ridge; large ones cross more than half of the outer zone (Edwards 2016). Floor in a brown eye `#482b21`, crossed by thin strands (by eye).
- Contraction rings: many short shallow steps near the outer edge, staggered, each seldom longer than a quarter turn (Edwards 2016); at 77 to 90% of the radius (by eye, `iris-green`).
- Dark outer ring, darkest at 85 to 92% of the radius (measured on seven eyes): clear in two blue ones (`#48535f`, a fifth darker), strong in a gray-green one (`#4b4138`, half as bright), hardly there in a green one (`#616c6d`), absent in three brown ones, which only turn grayer (`#4b3d42`). About half of it is an effect of the cornea (Shyu 2009, abstract). On a brown iris leave it out.
- Freckles `#5f3a06`: flat, in 50 to 60% of adults (Edwards 2016).

## 3. The retina photograph

- Use `fundus-left-hrf12/12_h.jpg`: healthy LEFT eye, CC BY 4.0, 3504 x 2336, seen from the front (nose side on the viewer's left). It spans 16.9 x 12.1 (58 degrees across), about a sixth of the retina's 1,094 square mm (Webvision, item 1). Credit line in its SOURCE.json.
- Pixel = (1901.5 + 193.4 x mm toward the temple, 1157 - 193.4 x mm up), counted from the fovea. Scale from the mean disc to fovea distance (Jonas 2015a). Disc center (997, 986), 1.86 x 1.99 in size.
- In this eye the fovea lies 10.7 degrees below the disc, on average 7.8 (Jonas 2015b). Turn the picture 3 degrees counterclockwise about the fovea; the disc then sits 4.72 to the nose side and 0.64 up. Sculpt the dent there.
- Color: even out the light (divide by a copy blurred over 240 pixels, at 70%), then match each channel's histogram to `fundus-left-cc0` and mix the two half and half. Tried: between vessels `#d45941`, fovea `#95261b`, vein `#9c2820`, hollow `#eeca93` (results, not swatches). Do not multiply the channels: the disc turns green.
- `12_h-vessels.png` is a hand-drawn mask of the vessels, `12_h-field.png` of the field. The mask gives you relief and the vessel ends to continue from.
- Outside the photograph paint after `fundus-200deg`: vessels thin out, choroid bands and dark patches show. At the edge of the photo the widest vessels measure 0.09 to 0.13.
- Paint out: the pale spot at x 1478 to 1545, y 2278 to 2336; the ring-shaped glint on the fovea.
- Main arches cross above the fovea at 4.4 and 5.3, below it at 4.5 and 5.2; 1.5 from the disc's center there are 19 vessels, the widest 0.19, 0.15, 0.14, 0.14 (measured on the mask).
- Second choice: `fundus-left-cc0`, CC0, left eye, evenly lit, but only 13.2 across. Pixel = (712 + 105 x mm, 702 - 105 x mm).

## 4. Sizes

| What (`key`) | Real | Source | Atlas | Now |
|---|---|---|---|---|
| Eyeball `width`, `height`, `length` | 24.2 x 23.7 x 22.0 to 24.8 | Bekerman 2014, abstract | 24.5 x 24.4 x 25.0 | 24.2, 23.7, 24.0: keep |
| `cornea width`, `cornea height` | 11.84 ± 0.79 wide; height 0.93 of the width (11.46 x 10.63 in one study) | Healy 2026, abstract; Background | 12.2 x 12.3 | 11.7, 10.6: fine, 10.9 is closer |
| Front of the cornea below its top, at 11 / 12 / 13 / 15 across | 1.92 / 2.27 / 2.63 / 3.35; others 2.86 at 13, 3.61 at 15 | Bataille 2021, Table 2; Martínez-Plaza 2024, Table 2 | 2.21 / 2.62 / 2.98 / 3.91 | a 7.8 sphere gives 2.27 / 2.82: flatten toward the edge |
| `cornea radius`, `cornea back radius` | 7.8, 6.5 | Sridhar 2018, second paragraph | 7.8, not measured | keep |
| `cornea middle`, `cornea edge` | 0.53 to 0.565, 0.61 to 0.64 | Ren 2022, 3.1; Sridhar 2018 | 0.28, 0.12 | 0.54 keep; 0.67: 0.63 |
| `chamber depth` | 3.41 ± 0.30 at 38 years; 3.31 at 26 (nearsighted) | Ren 2022, 2.3 and 3.1; Kim T 2023, Table 1 | 2.72 | 3.1: 3.4 |
| `iris width` at its root | 11.7 level, 11.95 upright | Yun 2022, Table 2 | 10.5 | 12.0: 11.8 |
| `iris thick`, average | 0.365 temple side, 0.372 nose side | Li Q 2021, abstract | 0.05 to 0.08 | 0.4: 0.37 |
| `pupil`; `collarette` from its edge | 3.5; 1.1 | section 2 | 3.2; none | 3.6 fine; 1.5: 1.1 |
| `lens width`, `lens thick` | 9.33 (9.03 to 9.42); 3.93 ± 0.37 at 38, 4.45 at 53 | Li Z 2021, Table 5, Discussion; Ren 2022, 3.1; Yun 2022, Table 1 | 7.8, 3.79 | 9.4, 4.0: keep |
| `lens front radius`, `lens back radius` at 40 | 9.1, 10.5 or 10.6 by three studies; 5.8 | Li Z 2021, Table 5 (my arithmetic) | 7.4, 5.0 | 10.0, 6.0: keep |
| Gap from lens to folds | about 0.75 | Rathaur 2026, Methods | 0.8 | check |
| `processes` | 67 to 83 large, about as many small (donors 63 to 83 years old) | Rathaur 2026, Results | 172 equal stubs | 72 keep; add the small ones |
| `folds long`, `folds high` | large 1.2 to 1.8, small 0.5 to 1; 0.5 to 0.8 high, 0.5 wide | Rathaur 2026, Results; Guedes 2024, Introduction | 1.6 to 1.9 long | 2.0, 0.9: 1.6, 0.7 |
| Flat zone; folds and flat zone together | 3.8 (2.8 to 4.9); 5 to 6 (nose side 4.8, temple side 5.8) | Guedes 2024, 3.2; Introduction | together 3.0 | check |
| Threads | 600 to 2,000 reach the lens; 10 to 15 main ones at each fold, 0.04 thick there | Rathaur 2026, Results | 322 rods | your choice, say so |
| `ora nasal`, `ora temporal`, from the inner edge of the cornea | 5.73 ± 0.81, 6.53 ± 0.75 | Naganawa 2021, Image analysis | 1.4 to 3.5 | 6.0, 7.0: 5.7, 6.5 |
| `sclera front`, `middle`, `back` | 0.50, 0.42, 0.94; half way back 0.65, beside the nerve 0.86, disc rim 0.39 (fixed eyes) | Vurgese 2012, abstract | 1.1 everywhere | 0.75, 0.45, 1.0: 0.50, 0.42, 0.94 |
| `choroid back` | 0.195 ± 0.071 at the macula; 0.34 on the temple side, 5.25 from the disc; 0.18 far below | Jiang 2024, Results; Soylu 2026, Results | 0.12; 0.3 to 0.57 in front | 0.25 fine |
| `retina back`, `retina front` | rim of the fovea 0.23 to 0.32, pit 0.10 to 0.20; 0.188 at 9 from the fovea; 0.08 at its front edge | Webvision, item 10; Wenner 2014, abstract | 0.43 to 0.46; 0.23 | 0.25 fine; 0.11: 0.08 |
| `disc width`, `disc height` | 1.76 ± 0.31, 1.92 ± 0.29 | Jonas 1988, abstract | 2.41, 2.67 | keep, or the photo's 1.86, 1.99 |
| `disc from fovea`, `disc above fovea` | 4.76 ± 0.34 in all; 0.64 up (7.76 ± 3.63 degrees) | Jonas 2015a and b, Results | 3.87; 0.36 | 4.5, 0.6: 4.72, 0.64 |
| `cup` | deepest 0.36 ± 0.21 or 0.58 ± 0.16; 0.83 x 0.77 wide | Mansoori 2011, Table 1; Hata 2014, Table 2; Jonas 1988 | a hole | 0.45 keep |
| `macula`, `fovea` | 5.5, 1.5 | Koksaldi 2025, Anatomical Landmarks | 3.9, 1.1 | keep |
| Main vessels, on a circle 3.5 across around the disc | arteries 0.106 (above and below 0.11, nose side 0.09), veins 0.124 | Alten 2014, Table 2, Figure 2 | none | check |
| Vessels on the white | mean 0.021 ± 0.008; the ones you see 0.02 to 0.05 | Brennan 2021, abstract; medians measured on two pictures | none | check |
| `nerve` | with its sheath 4.71 (3.75 to 6.20), 3 behind the eye; nerve alone 3 to 4. It leaves behind the disc, about 26 from the cornea's edge round the nose side (my arithmetic) | Kim DH 2018, Results, Discussion | none | 3.2 is drawn as sheath: 4.7 |

| Muscle | From the cornea's edge | Width there | Tendon | Hugs the eyeball for | Length | Now (edge, width, tendon) |
|---|---|---|---|---|---|---|
| Medial (nose side) | 5.5 to 5.7 | 9.2 to 10 | 4.4 ± 1.9 | 6 | 39 to 41 | 5.5, 10.3, 4.5: fine |
| Lower straight | 6.0 to 6.6 | 8.2 to 8.3 | 6 | 7 | 41 to 42 | 6.5, 9.8, 5.5: width 8.3 |
| Lateral (temple side) | 6.8 to 6.9 | 8.6 | 8 to 9.6 | 10 | 46 | 6.9, 9.2, 8.0: fine |
| Upper straight | 6.8 to 7.7 | 9.6 | 7 | 6.5 | 43 | 7.7, 10.6, 5.8: width 9.6, tendon 7 |
| Upper oblique | 16.9 | 9.3 | 17 to 19 from pulley to eye | - | 41 to the pulley | check |
| Lower oblique | 18.4 | 7.8 to 9.5 | - | - | 27 to 31 | check |

- Muscle sources: Haładaj 2019, 2.1 to 2.2.4; Surawatsatien 2017, Table 1; Haładaj 2020, Results; Haładaj 2024, Table 1. Thickness: upper straight 1.8, lid lifter 1.6 (Hains 2026, Table 1), upper oblique 2.8 to 3.0, lower oblique 2.5 to 2.7 (Rana 2022, Tables 1 and 2).
- Upper and lower straight muscles run 23 degrees off the line of sight (Haładaj 2019). All four start at a ring round the nerve [G 1022]. The upper oblique ends behind the equator, the lower one a little farther back, both between the upper and the lateral muscle [G 1023].

## 5. What is wrong in the atlas meshes (renders: `pictures/atlas-*.png`)

1. No textures: one flat color for each mesh, some false (yellow retina, blue drainage canal). Of 23 meshes only the pupil has the coordinates (UV) a picture needs.
2. Iris: a film in 6 loose pieces with 215 open edges, 1.3 too narrow. A dozen coarse raised loops stand in for ridge, pits and strands; no rings. The pupil is a solid disc. Build a new one.
3. Lens too narrow and too round, facets visible. It sits 0.7 too far forward.
4. Cornea: half as thick as it should be and thinnest where it should be thickest; as high as it is wide; bulges 0.35 too much. An empty gap of 0.86 behind it.
5. White: 1.1 thick everywhere, facets. The dark triangle beside the nerve opening is a dent, not a hole.
6. Folds: loose equal stubs, 532 open edges. Ciliary muscle: 40 separate blocks instead of one ring.
7. The whole ciliary body is squeezed to about half its length, so retina and choroid start much too far forward.
8. Threads: loose rods, some run through the lens. Front edge of the retina: 40 loose beads.
9. Choroid thin behind and thick in front, the reverse of the real one [G 1010]. It pokes 0.03 to 0.06 into the white over the whole back; near the front the retina sinks up to 0.3 into it.
10. Disc a flat washer with a hole, fovea a peg in a hole, macula a separate plate; the three too close together.
11. Lid lining and film: 90 to 180 open edges each; the film and the lower lid are inside out.
12. Missing: every vessel, optic nerve, six muscles, pulley, lid lifter, tear gland, outlet veins.

## 6. Taking it apart

The order follows the line of sight; the sides are my advice.

1. Whole: straight from the front, then swing toward the temple. From the front the bulge of the cornea cannot be seen.
2. Muscles, lid lifter, tear gland: back, each along its own line. See them from above and the temple side, the pulley from the nose side.
3. Film, then cornea: forward. The drainage ring stays in the corner; show it at a slant.
4. Iris: forward. Its face first, then its black back.
5. Lens: forward, the threads staying behind on the folds.
6. Ciliary body: seen from BEHIND. The folds point back and inward; from the front they stay hidden.
7. Gel: forward, its hollow face toward the viewer.
8. Retina: look into the cup from the front, disc on the viewer's left. Keep the choroid behind it while it wears the photograph.
9. Choroid, then the white with the nerve: from behind and the nose side.

## 7. Not found

- Teeth of the ora (`ora teeth`, now 44): no count on real eyes. Gray's figure 875 shows about 50 shallow, uneven bays (by eye, a drawing). Mark it approximate.
- `choroid front` (0.12): no source. Height of the ridge. Color of an adult's living muscle, of tendon, of a fresh optic nerve.
- Open photographs of a bare choroid, outlet veins, drainage ring, ciliary muscle, lens threads, tear gland. A full-size ultra-wide photograph of the retina: ours is 970 pixels wide, good for layout only.

## Sources

- Pictures: author, page, license and credit line are in each folder's SOURCE.json. CC BY-SA (share alike): `iris-brown`, `iris-blue-and-white`, `eye-front`; look at them, but a texture made from them would have to carry the same license. The articles below gave numbers only.
- Gray H, Anatomy of the Human Body, 20th ed., 1918, public domain. Kolb H, Webvision, Facts and Figures concerning the human retina, items 1-10, webvision.pitt.edu. Atlas: Browne K, Schlehlein H 2024, 3D Reference Organ for Eye, Male, Left v1.3, doi:10.48539/HBM769.RWTZ.963, CC BY 4.0.
- Whole eye and front (doi): Bekerman 2014 10.1155/2014/503645; Vurgese 2012 10.1371/journal.pone.0029692; Healy 2026 10.1007/s00414-026-03733-0; Sridhar 2018 10.4103/ijo.IJO_646_17; Bataille 2021 10.3390/diagnostics11030542; Martínez-Plaza 2024 10.1111/opo.13402; Ren 2022 10.3390/jcm11133696; Kim T 2023 10.1186/s12886-023-02814-7; Yun 2022 10.1371/journal.pone.0277703; Lewczuk 2021 10.1111/aos.15027; Brennan 2021 10.1038/s41598-021-87315-7; Tao 2025 10.1007/s00417-025-06907-5.
- Iris, lens, ciliary body: Edwards 2016 10.1098/rsos.150424; Li Q 2021 10.1155/2021/2653564; Yang 2024 10.1152/physrev.00024.2023; Shyu 2009 10.1097/opx.0b013e3181b4f010; Li Z 2021 10.1097/j.jcrs.0000000000000693; Kessel 2010 10.1371/journal.pone.0009711; Rathaur 2026 10.1167/iovs.67.4.62; Guedes 2024 10.3390/vision8020030; Pan 2023 10.1016/j.aopr.2023.02.002; Naganawa 2021 10.2463/mrms.mp.2021-0100.
- Back: Jonas 1988, Invest Ophthalmol Vis Sci 29:1151 (PubMed 3417404); Jonas 2015a 10.1371/journal.pone.0138701; Jonas 2015b 10.1371/journal.pone.0141771; Mansoori 2011 10.4103/0301-4738.73716; Hata 2014 10.1371/journal.pone.0112403; Koksaldi 2025 10.51329/mehdiophthal1520; Wenner 2014 10.1007/s00417-013-2560-8; Alten 2014 10.1371/journal.pone.0112311; Jiang 2024 10.1167/tvst.13.4.24; Soylu 2026 10.1007/s00417-026-07234-z.
- Around: Kim DH 2018 10.3988/jcn.2018.14.3.345; Haładaj 2019 10.1155/2019/8909162; Haładaj 2020 10.1155/2020/9037693; Haładaj 2024 10.3390/brainsci14090925; Surawatsatien 2017 10.5603/FM.a2017.0024; Rana 2022 10.1007/s00276-022-02915-w; Hains 2026 10.1007/s10792-026-03967-2; Conrady 2016 10.1155/2016/7542929.
