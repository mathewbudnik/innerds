# Liver with gallbladder: how it really looks, for the modeler

**Build on BodyParts3D (BP3D), not on the Human Reference Atlas (HRA).** BP3D gives eight closed solid segments, gallbladder, ducts, vena cava and vessel trees of one man, at a normal size, and it is the liver the body map already shows (`models/body/parts.py`), so the outline stays the one that was tapped. The HRA liver has open skins instead of solids, no vessels and no gallbladder: take from it only the course of the ligaments. The BP3D trees do not belong in it: at the best fit (scale 1.053, turned 20°) the two skins still lie 5.5 apart on average, the gates 12, and 4 to 13% of the tree sticks out. In their own liver they fit, all but the left hepatic vein (section 3, item 6).

Open first: `references/underside-fixed-laval1955` (under side and back), `references/trees-piersol1907-fig1443`, then `pictures/bp3d-1`, `bp3d-8` and `guide-lobule-to-scale`.

- Sizes in mm unless stated. "Ours" is measured on BP3D. "By eye" is my reading of a picture. Codes such as [G 1191] are a source and its printed page (section 7). Names such as `clean-cut` are the first words of a folder in `references/`; `bp3d-3` and the like are in `pictures/`.
- Every hex is a measured patch from `swatches.json`, except where it says "code": that is the body map's own color for the vessel (`models/body/build.py`). Living = blood flowing. Fresh = just taken out, or autopsy. Fixed = preserved, yellow-brown, good for shape only.
- Axes and coordinates are BP3D's own: +X the body's left, -Y front, +Z up.

## 1. The parts

| Part | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| Skin of all segments | living `#a03e3d`; full light `#b96463`, shade `#542e2b` | Wet gloss, small sharp highlights, smooth | Fine speckle: the lobules, 1 to 2 wide [P 1706, C 1067]. A few darker dots, a thin pale line along the front edge (by eye). No lines between segments: in life a border shows only when the supply of one side is shut (`main-plane`) | `gallbladder-living`, `main-plane` | Yes |
| Cut face of all segments | fresh `#c77858`, hollows `#581e10` | Moist, dull, fine grain | Mosaic of lobules, thin tan rim. Hepatic veins: bare holes that stay open. Portal branches: a pale oval sheath with a collapsed slit, an artery and a duct in it [G 1194] | pattern `clean-cut`, color `cut-face` | Pattern yes, color fair (surgeon's crushing tool, warm lamp) |
| Caudate lobe (1) | as skin | as skin | Upright four-sided block between the cava and the cleft of the ligamentum venosum [P 1707]; knob at its lower left end, narrow bridge to the right lobe at its lower right [G 1191-92] | `underside-fixed` | Yes |
| Segment 2 | as skin | as skin | Back of the left lobe: thin flat tip, groove of the esophagus beside the caudate [G 1191] | words, `bp3d-1` | Yes |
| Segment 3 | as skin | as skin | Front of the left lobe: sharp edge, hollow of the stomach, rounded bump beside the back of the round-ligament cleft [G 1189, P 1709] | `underside-fixed` | Yes |
| Segment 4a | as skin | as skin | Smooth upper half, right of the falciform line | `whole-fresh` | Yes |
| Segment 4b | as skin | as skin | Lower half. Seen from below it is the quadrate lobe: longer front to back than wide, between gallbladder, gate and round-ligament cleft [G 1192] | `underside-fixed` | Yes |
| Segment 5 | as skin | as skin | Lower front. Shares the shallow gallbladder bed with 4b [G 1191]; sometimes a notch in the edge at its tip [P 1708, C 1064] | `underside-fixed` | Yes |
| Segment 6 | as skin | as skin | Lower back corner: deep hollow of the right kidney, shallow dent of the colon in front of it, a ridge between [G 1189] | words, `bp3d-1` | Yes |
| Segment 7 | as skin | as skin | Upper back: nearly all of the bare area, outer lip of the cava's groove [G 1191] | words, `bp3d-7` | Yes |
| Segment 8 | as skin | as skin | Top of the dome, the largest. Optional: 1 to 5 shallow grooves about 45 x 4 x 2, seen on 13 of 40 livers [GRO] | words | Yes |
| Capsule (NEW) | living veil `#94686c`, fresh `#dab3d1` | Clear film, gloss | Only a milky sheen. At the gate it runs inward as the sheath round the vessels [G 1194-95] | `whole-fresh`, `main-plane` | Fair |
| Falciform ligament | sheet `#dab3d1`, cut root `#cd9d91` | Thin, see-through, satin | Sickle of two leaves with the round ligament in its free edge [G 1192]. Near the cava the leaves part round a small bare triangle [C 1066] | `whole-fresh` (cut off there) | Shape yes, color fair |
| Round ligament | fat round it `#c67362` | Soft, satin | A stout cord at the bottom of a narrow cleft [C 1064], running to the gate [G 1193] | `gallbladder-living`, `underside-fixed` | Yes |
| Coronary and triangular ligaments | sheet `#dab3d1`, borrowed from the capsule | Thin, see-through | Low folds round the bare area, meeting in a point on the right [P 1721, fig. 1456] | cut lines in `underside-fixed` | Shape yes, no color of its own |
| Bare area (NEW) | only fixed: `#89672f` beside skin `#8e5e1c`, greyer | Dull, rough | Shreds of loose tissue, pinholes of small veins (by eye) | `underside-fixed` | Texture yes, color weak |
| Gallbladder, outside | living `#9d778d` (`#b4828c` to `#a16673`), neck `#c88184` | Wet gloss, taut | Blue-grey to pearl with fine branching red vessels | `gallbladder-living` | Yes |
| Gallbladder, opened | ridges `#706e1a`, pits `#8d4805`; "yellowish-brown" in [G 1198] | Velvety, wet | Honeycomb of low ridges. A strong fold parts the neck from the sac, one or two smaller ones lie in the neck [P 1719] | `gallbladder-lining`, `gallbladder-opened`, `gallbladder-duct` | Pattern yes, color weak (bile-stained) |
| Bile ducts | dissected body `#cc846e`; code `#6f7f3a` | Satin | Cystic duct: 5 to 12 crescent folds set askew [G 1198], in adults no true spiral [P 1720, CYS] | `gate-cadaver`, `gallbladder-duct` | Shape yes, color weak |
| Portal vein | dissected body `#c76379`, cut rim `#f2d3a3`; code `#7b5ea3` | Smooth, soft | Thick short trunk that forks; inside the liver it shares one pale sheath with artery and duct [G 1194] | `gate-cadaver`, `cut-face` | Fair |
| Hepatic artery | dissected body `#ec7773`; code `#b8362f` | Round, firm | A third as wide as the vein (built sizes). NEW: cystic artery, one twig over the free side of the gallbladder, a smaller one between it and the liver [G 605, P 1719] | `gate-cadaver` | Fair |
| Hepatic veins | inner wall `#f0bea5`; code `#3c66a6` | Smooth, thin, no sheath [G 1194] | Gaping mouths; many pinholes of tiny veins inside [G 1195-96] | `cut-face` | Fair |
| Inferior vena cava | as hepatic veins | Smooth | Sunk in its groove; widens just below the diaphragm, where the two big mouths open; small mouths lower down [P 1710-11] | `underside-fixed`, `trees` | No patch of its own |
| Lobule: plates of cells | `#c77858`, borrowed from the cut face | Matt | One cell thick [HIS], forked and bridged; many-sided cells with 1 or 2 round nuclei [G 1196] | `plates`, `lobule-hexagon` | Shape yes, color borrowed |
| Lobule: sinusoids | `#581e10`, borrowed | Open channels | Run from rim to center, joined crosswise [G 1196]; blood fills 1 part, cells 3 [P 1714] | `plates`, `lobule-piersol1907` | as above |
| Lobule: central vein | code `#3c66a6` | Thin wall | Starts about halfway up, widens downward, opens at the base into a vein running crosswise [P 1713-14] | `lobule-piersol1907` | Yes |
| Lobule: portal triads | codes; bed `#f2d3a3`, borrowed | Fibers | Vein widest; duct a ring of upright cells; artery small, thick wall | `lobule-hexagon`, lower picture | Yes |
| Lobule: bile canaliculi | code `#6f7f3a` | Gaps, no wall | A net between touching cells, never on the side toward the blood [P 1715-16] | `canaliculi`, `lobule-piersol1907` | Yes |

Coloring rules
- The body page paints the liver `#7a3627`: between our lit and shaded patches in lightness, 12° browner in hue. Use one skin color on both pages.
- `cut-face` is much lighter and more orange than the skin under the same lamp (`#951617`). On the clean preserved cut both are equally light (`#84612e`, `#8e5e1c`). So start at `#c77858` and darken about halfway toward the skin (my choice).
- True vessel walls are pale pink to cream and say nothing about the blood in them. Outside use the codes and say so on the page; at cut ends show the pale wall.
- A green or brown gallbladder is a sign of death: bile soaks through, and the lining is always stained when opened then [C 1069]. `gallbladder-lining` is yellow from disease and `gallbladder-opened` has polyps: copy the pattern, not those.
- Do not mix cameras: `underside-living` is purplish, `whole-fresh` a cool flash. All microscope pictures are stained.

## 2. Sizes: real against ours

| What | Real | Ours | Do |
|---|---|---|---|
| Liver: wide, deep, high | 200-225, 100-125, 150-175 [G 1188]; 220-240, 120-185, 160 [P 1706] | 210, 159, 155 (HRA 191, 194, 175) | Keep |
| Volume, weight | 1,360 ± 273 cm³ in healthy adults [VOL]; men 1,561 g, 838 to 2,584 [WM] | 1,432 cm³ (HRA about 1,640) | Keep |
| Shares of the segments | largest to smallest 8, 7, 4, 5, 3, 6, 2, 1; 8 has 26% (11 to 38), 2 and 3 under 10% each [SEG]; 2 + 3 together 16% [SEG2] | 8: 24, 7: 20, 4: 16, 6: 15, 5: 8, 2: 8, 3: 7, 1: 2.4% | Keep; 5 is small and 6 large, as one man may be |
| Caudate lobe | 44-85 high, 14-36 wide [CAD] | 75 high, 45 wide with its bridge | Keep |
| Bare area | up to 75 high, 125 wide [P 1707]; 37-62 by 75-100 [C 1061] | none; my line gives 62 by 73 | Draw |
| Round-ligament cleft | narrow, 18 to 25 deep or more [C 1064-65] | none | Carve 20 deep |
| Falciform ligament | 83 ± 16 long, 49 ± 8 at its widest, 11 ± 3 at its narrowest [FAL] | none; line on our skin 135 | Low over the top, 50 high in front |
| Triangular ligaments | right about 50 long, left longer [P 1721] | none; left line 74 | Right 50, left 75 |
| Capsule | 0.070 ± 0.014 thick [CAP] | none (HRA 0.9) | 0.5, and say it is thickened |
| Gallbladder | 70-100 long [G 1197], 25-40 wide [G 1197, SP], holds 30-50 ml [SP]; fasting, in life 22 ± 7 ml [GB1], 17 (14 to 21) [GB2] | 60 to 65 long, 31 x 20 across, 16.8 ml | Enlarge 1.1 times: 22 ml |
| Its wall; meshes of its lining | 2.5 on ultrasound [US]; meshes 1 to 2 on [P figs. 1453-54], measured by me, though his text says 5 | solid, no lining | Wall 2, meshes 1.5 |
| Cystic duct | 25.4 x 4.5 [CYS]; 31-37 x 3 [C 1069]; 40 long [G 1198] | 17 x 1.7, solid | Rebuild: 28 x 4.5, bore 3, 6 folds |
| Common hepatic, common bile duct | 20-40 x 4-6 [P 1718]; 60-80 long [SP2] x 4.7 [CBD] | one tube, 103 x 5.0 | Join the cystic duct at z 1070: 43 + 60 long |
| Left hepatic duct | 18.8 ± 8 long [LHD] | 50 x 3.7 | First 20 is the duct, the rest its branches |
| Portal vein, trunk | 11-13 wide, 70-80 long on CT [PV]; 9 ± 2 wide on ultrasound [PVU]; 15 or more [P 1709] | 7.0 wide, 52 long | Widen to 12 |
| Its right, left branch | 10 or more wide [P 1709]; 21 ± 6, 35 ± 7 long [PVL, men] | 5.5, 6.2 wide; 15, 48 long | Widen to 10, 9 |
| Hepatic artery | common 5.5 wide [CHA]; bore 4.7 near its origin, 2.8 seven cm on, ten old donors [HA] | common 4.0, proper 4.1, right 3.8, left 3.6 | Common to 5.5, rest as is |
| Cystic artery | 17 (2 to 55) x 1.6 [CYA] | none | Take over the one fitted in `models/body/belly/upper.py`, turned and scaled with the gallbladder |
| Hepatic veins | right 9.0 ± 2.3 wide [RHV]; mouths right 15 (8 to 27), left 12 (7 to 26) [IVC1] | 6.8, 6.8, 7.3 at their widest | Widen to 9, mouths 15 and 12 |
| Vena cava behind the liver | 57 (33-82) x 23 (15-30) [IVC1]; 73 (62-84) long [IVC2] | touches the liver over 79; 20 to 22 wide | Keep |
| Lobule | center to corner 0.60 (0.43 to 0.72), 17 human ones [LOB1]; 1.20 x 1.00 across on `lobule-hexagon` (by eye). Against that 0.46 ± 0.10 across, 1.39 ± 0.50 long [LOB2] | no shape exists | 1.2 corner to corner, 1.4 tall |
| Liver cell | 0.012-0.025 [G 1196]; 0.015-0.025 [P 1715] | none | 0.022 |
| Sinusoid | 0.0088 ± 0.0009, 0.0226 apart, 11 living donors [SIN] | none | 0.009 |
| Bile canaliculus | 0.001-0.002 [P 1716, HIS] | none | 0.002; on screen 3 times wider, and say so |
| Central vein | 0.11 x 0.07 on `lobule-hexagon`; 0.04 to 0.10 on [P figs. 1445-46]; both by eye | none | 0.09 |
| Triad | smallest ones: vein 0.035, duct 0.013, artery 0.012 [TRI]; a larger one: vein 0.12, duct 0.034 (`lobule-hexagon`, by eye) | none | vein 0.07, duct and artery 0.03 |

## 3. What is wrong or missing in the shapes

Load. Segments 1 to 8: FJ2816, 2818, 2819, 2820, 2821, 2822, 2823, 2824. Gallbladder FJ2817. Cava FJ3441 (below it FJ3659). Trunks: portal FJ3082, right 3122, left 3102; artery FJ3078, 3081, right 3117, left 3095; ducts FJ3079, cystic 3080, right 3123, left 3096; hepatic veins with branches: right FJ2416, 3118 to 3121; middle 2414, 3083 to 3086, 1867; left 2415, 3097 to 3101.
Branches (portal / artery / duct), all FJ: 1: 3124, 1914 / 3077, 1916 / 3094. 2: 3126 / 3091, 3093 / 3088, 3090. 3: 3125 / 3092 / 3089. 4a: 3127 / 3107 / 3104, 3105. 4b: 3128 / 3106 / 3103. 5: 3074 / 3075 / 3072. 6: 3111 / 3114 / 3108. 7: 3112, 3113 / 3115, 3116 / 3109, 3110. 8: 3073 / 3076 / 3071.
1. **Wrong names.** FJ2823 is called VIII but is segment 7. FJ1858 ("IX") and FJ2409 ("VII") are second copies of 7 and 6: leave them out.
2. **Segment 4 is one piece**, with 19 loose bits and vessel holes pitted into its under side. Split it level at z 1120, the middle height of the left portal vein: 4a 149, 4b 80 cm³.
3. **The cut between 2 and 3 lies nearly level** (26° tilt). In 27 patients it stood 15° off upright, 3 in front, 2 behind [S23]. Recut through (31, -165, 1140), normal (0.250, 0.933, 0.259): 106 cm³ each, and 87% of the branches named for 2 and 94% of those for 3 then lie in their own piece (`bp3d-4`).
4. **Branches run in the neighbor's piece**: of the portal branch to 5 only 26% lies in 5, to 6 only 24% in 6 (`bp3d-3`). Recutting the segments by nearest branch made it worse. Keep trunks and first forks, throw away the twigs, grow new ones inside each segment.
5. **All trees are thin and sparse** (section 2). A cast of one human liver counted 13 generations [CAST]; show 4 or 5.
6. **Hepatic veins.** Left: its first 25, to (12, -134, 1148), lies near the border of 4 and 2; beyond that it **hangs out of the under side of the left lobe**, 29% of its surface and as much as 16 away from the liver (`bp3d-9`). Keep the first 25, regrow the rest inside the liver in the new cut between 2 and 3, where it belongs [EUS]. At the cava it stops 2.7 short: give left and middle one mouth, as in 65 to 90% [IVC1-3]. Middle: its trunk runs 5 to 12 inside segment 4 as far as its fork at (-20, -146, 1152): shift it to the right onto the main cut, where its right limb already lies; the left limb is 4's own. Right: within 4 of its border, apart from the first 35 at the cava. Leave it.
7. **Gallbladder**: solid, hangs 2 (0.3 to 5) below its bed and lies on 5 alone (`bp3d-6`). Hold the neck at (-28, -136, 1090), enlarge 1.1, swing the tip 15° toward the body's left and 3° up, then subtract it from the liver: 9% sinks in and the main plane runs through its middle.
8. **No open cleft for the round ligament**: 3 and 4b lie flush. Carve it from the front edge to the gate, as in `underside-fixed`.
9. **Missing**: capsule, all ligaments, bare area, cystic artery, folds and lining, hollow tubes, everything of the lobule.
10. Grooves 1 to 2 wide run along all segment borders. For the closed liver join the pieces into one skin. A fifth of the cava's surface sits inside the liver: subtract the cava.
11. HRA, if used: segments are open skins, a hole of 87 x 90 gapes under 4 (`atlas-2`), the capsule is an empty shell, there is no right triangular ligament. Moved onto BP3D (x 0.95) its ligaments miss the skin by 3 to 9, at worst 20 (`atlas-3`): redraw them.

## 4. How the parts lie to one another

- **Main plane**, 4 against 5 and 8: through (-39, -161, 1127), normal (0.97, -0.22, -0.10). Upright within 6°, front end turned 13° to the right, flat within 2. From the gallbladder's bed to the cava [CAN], with the middle hepatic vein.
- **Right plane**, 5 and 8 against 6 and 7: through (-67, -117, 1121), normal (0.41, -0.78, 0.47). 62° to the horizontal, front end 62° to the right, so 6 and 7 lie behind. The right hepatic vein runs in it. In life it is curved, 8 bulging over 7 near the dome [PLN].
- **Left plane**, 4 against 2 and 3: through (5, -161, 1136), upright, front end 7° to the right. Falciform on top, round ligament below.
- **Level cuts** near the height of the portal fork (-18, -141, 1111): 8 over 5 at z 1112, 7 over 6 at z 1102, 4a over 4b at z 1120. The caudate lies behind the gate, its border with 4 faces front and back.
- **Gate** at z 1085, centers: portal vein (-14, -133), common duct 7 to its right, proper artery 8 in front, cava 18 behind (`bp3d-5`). Books: duct front right, artery front left, vein behind [G 1191]. A vein 12 wide needs room: duct to (-20, -142), artery to (-9, -141).
- **Supply**: right portal branch gives one trunk to 5 and 8, one to 6 and 7; the left gives 2 first, then 3, 4a, 4b [LA]. It climbs forward and left, 48 long, and ends at (5, -158, 1135), 29 above the under side.
- **Hepatic veins** run alone between the segments, mostly above the portal branches, and cross the big ones at right angles near the cava [P 1710-11].
- **Left hepatic duct**, disputed: in front of the left portal vein at first [P 1718], behind it in all of 40 fresh livers [LHD]. Build: crossing in front at the fork, behind farther left.
- **Gallbladder**: neck up, back and left, axis 55° off vertical; tip just past the front edge [G 1197]. The cystic duct runs down the right side of the hepatic duct before it joins.
- **Neighbors** (this man's): right kidney under 6 at (-79, -80, 1057), adrenal (-48, -88, 1089), duodenum (-54, -124, 1073), colon (-82, -152, 1047), stomach under 2 and 3 (55, -132, 1149).
- **Lines to draw on the skin** (mine, after the books and HRA, `bp3d-7`; snap to the skin between the points). Falciform: (0,-191,1093) (1,-197,1136) (3,-189,1157) (9,-148,1171) (11,-126,1165). Coronary, upper leaf: (11,-126,1165) (-13,-129,1173) (-38,-75,1169) (-58,-51,1149) (-84,-50,1126) (-100,-70,1108); lower leaf: (-27,-90,1112) (-55,-46,1100) (-91,-56,1104) (-100,-70,1108). Right triangular: (-100,-70,1108) (-109,-88,1107) (-114,-116,1107). Left triangular: (11,-125,1165) (31,-100,1156) (63,-114,1163). Round ligament: (0,-191,1091) (3,-168,1104) (6,-139,1108); on as ligamentum venosum: (8,-125,1121) (11,-119,1142) (-4,-120,1158).

## 5. Taking it apart (the order is my suggestion, the anatomy is sourced)

Begin from the front and a little above [G fig. 1085, P fig. 1440]. For step 4 roll the front edge up about 90°, the books' view of gate and gallbladder [G fig. 1086, P figs. 1442-43].
1. **Falciform with round ligament**, forward. 2. **Coronary and triangular ligaments**, up and back; the bare area stays on 7 as a dull patch.
3. **Capsule**, one thin skin, lifts off.
4. **Gallbladder** with cystic duct, down and forward out of its bed. Then cut it open lengthwise on its free under side and spread it (`gallbladder-duct`).
5. **Halves** part along the main plane; the middle vein lies bare on the face. 6. **Right plane**: 6 and 7 back, right vein bare. **Left plane**: 2 and 3 to the left.
7. **Level cuts**: 8 up from 5, 7 up from 6, 4a up from 4b, 2 back from 3. Shifts used in `bp3d-8`: 2 (62, 10, 30), 3 (62, -20, -22), 4 (12, -62, 8), 5 (-52, -34, -34), 6 (-92, 8, -34), 7 (-92, 34, 24), 8 (-52, -22, 38).
8. **Caudate** stays on the cava to the last: its veins go straight into it [P 1711]. 9. **Trees**: portal vein, artery and duct come down and forward as one bundle, each segment's branch with its piece; hepatic veins stay on the cava, up and back.
10. **Lobule**, enlarged about 80 times: front third cut away to the central vein, as in `lobule-piersol1907`. Blood runs from rim to center, bile from center to rim. Draw far fewer plates than in life and say so (`guide-lobule-to-scale`). In people the outline is irregular; the sharp hexagon is the pig's [G 1195].

## 6. Not found

- Colors in life of portal vein, artery, ducts and falciform ligament under an open licence (ours: a dissected body, an autopsy). The falciform in life exists only for a child: PMC8206295 fig. 3a.
- A clean, healthy, fresh knife cut. Ours is either fresh and crushed, or clean and preserved. A healthy gallbladder lining close up, with a scale.
- A published width of the human central vein; the share of each single segment (only their order and that of 8); an open source for Couinaud's plane angles.
- Whether the Uthman gallbladders are fresh or fixed, and the species of [P figs. 1445-46]. The kidney page (model of 24 December) has no enlarged nephron to copy from.

## 7. Sources

- **G** Gray 1918, archive.org/details/anatomyofhumanbo1918gray. **P** Piersol 1907, .../humananatomyincl00pierrich. **C** Cunningham 1902, .../b21458856. Numbers are printed pages.
- **VOL** Kromrey 2018, pmid 30150048. **WM** Molina 2012, pmid 22182984. **SEG** Mise 2014, 107 livers, pmid 24033584. **SEG2** Abdalla 2004, pmid 15041964. **CAD** Deshwal 2024, PMC11135240. **GRO** Raju 2026, PMC13109805. **S23** Lee 2007, PMC2627163. **PLN** Shindoh 2010, pmid 20395853. **CAN** Geller 2021, PMC8007521. **LA** Abdel-Misih 2010, PMC4038911, as read for `research/inside/liver.json`.
- **FAL** Li 2004, pmid 14586564. **CAP** Llewellyn 2023, PMC10393548. **PV** Carneiro 2019, PMC6428891. **PVU** Siddiqui 2014, PMC3999015. **PVL** Shrikantaiah 2018, 40 bodies, PMC6318453. **CHA** Gliwa 2026, pmid 41257503. **HA** Tokcan 2026, table 1, PMC13841558. **CYA** Dandekar 2016, PMC5086348. **RHV** Gündoğdu 2023, PMC10289848. **IVC1** Joshi 2009, pmid 20177869. **IVC2** Ghosh 2012, pmid 22146982. **IVC3** Sahni 2006, pmid 16926458. **CAST** Debbaut 2014, pmid 24433401.
- **SP**, **SP2** StatPearls NBK459288 (gallbladder), NBK459246 (ducts). **GB1** Gourtsoyiannis 1995, pmid 8549883. **GB2** Vezina 1990, pmid 2179026. **US** Khammas 2025, PMC12758875. **CYS** Pina 2015, PMC5530626. **CBD** Yason 2024, PMC11512644. **LHD** Najah 2025, pmid 41405301.
- **LOB1** Fabyan 2026, PMC12915621. **LOB2** Chen 2027, 29 lobules, pmid 42721758. **SIN** Puhl 2003, pmid 12660497. **TRI** Crawford 1998, pmid 9695993. **HIS** Choi 2025, PMC12387026. **EUS** Tsujino 2018, PMC6106153. For pmid entries I read the abstract only.
- More pictures, all open: right vein laid bare in life PMC11868873 fig. 6C; donor liver split in two PMC12471216 figs. 3-4; gallbladder with spiral fold, Commons `Sobo 1906 395.png`; sharp pig lobules, Commons `Pigliver40x1.jpg`.
- Shapes: BodyParts3D, © The Database Center for Life Science, CC BY 4.0. HRA liver v1.2, Browne and Schlehlein 2024, doi 10.48539/HBM896.WMSL.867, CC BY 4.0. Credits of the pictures: each `SOURCE.json`.
