# Kidney: how it really looks, for the modeler

We build the LEFT kidney of a man. Open `pictures/guide-cut-face-labeled.jpg` first: it is the target for the cut face.

- Codes such as [G 1221] are a source and its page or table; the list is at the end. Lower-case names (wellcome, burlacu, yu ...) are folders in `references/`.
- "By eye" is my own reading of a picture. "Ours" is measured on the atlas mesh. Sizes are in mm unless stated.
- Every color is a measured patch from `swatches.json`. Fresh = just removed. Living = blood flowing. Fixed = preserved, browner and darker.

## 1. The parts

| Part | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| Capsule (outside) | fresh `#882525`; living `#a42230`, in bright light `#dd759a` | Wet gloss, small sharp highlights; smooth [G 1220] | Thin white strands and stuck lumps of orange fat. Optional: shallow grooves between lobes, 0.5 to 2 deep. They fade after birth and only sometimes stay [P 1875]; one lobe is one pyramid with its cortex [C 1086]. Star veins: 3 to 5 tiny veins meeting at a point [P 1885], scattered, not a net, 2 to 10 across | haggstrom (diseased: ignore its speckle), yu panel F, bikauskaite panels A and C, by eye. Grooves measured on the outline of wellcome (0.4 to 1.8% of the length, taken as 115) | Color yes. Star size weak: the paper does not name those red marks |
| Hilum | lips as capsule, fat inside | as capsule | An opening, not a body: a deep lengthwise slit with overhanging lips [G 1219]; the lips are cortex [P 1876] | piersol fig. 1596 | Yes |
| Cortex | `#732f2e` (`#5b2524` to `#74383a`) | Moist, soft, grainy [G 1221] | Fine dark specks and dark threads running straight outward. Lighter rays start at each pyramid base and thin out toward the surface [G 1221]. Thin pale rim at the capsule | color burlacu; pattern wellcome, by eye | Yes |
| Columns | as cortex | as cortex | Cortex dipping between the pyramids to the hollow [G 1221]. One can be as wide as a pyramid. Vessels along its edges | wellcome, by eye | Yes |
| Pyramid, outer zone | `#693740` | Moist, smooth | Dark and light streaks in turn [C 1086], fanning out from the tip; the dark ones are bundles of straight vessels [P 1885]. Base edge fuzzy, side edges sharp | burlacu; wellcome, by eye | Yes |
| Pyramid, inner zone | `#73272b` | Moist, smooth | Lighter than the outer zone, faint even stripes [C 1086]. In burlacu it is redder, not lighter, so lighten it a little by hand | one patch, burlacu | Fair |
| Papilla (pyramid tip) | fresh `#642726`; living `#d37664` | Smooth, wet | Rounded cone, often flattened [P 1875]; 16 to 24 pin-holes on the tip, barely visible [G 1221, P 1875]; fine lengthwise vessels | burlacu; pless panel A (scope light), by eye | Yes |
| Minor calyx (small cup) | fresh `#a16d74`; living `#e1ae9e` (over-lit) | Glossy, thin wall | Its rim grows into the tissue round the foot of the papilla; a narrow gap stays between the two [P 1895] | burlacu, pless | Yes |
| Major calyx (large cup) | as small cup | as small cup | Short tube; runs into cups and funnel without a seam | piersol fig. 1614, by eye | No patch of its own |
| Renal pelvis (funnel) | inside `#a16d74`; outside only known fixed, `#a59083` | Satin | Flattened front to back; empty walls touch [M 1248]. Cut open: pale, finely wrinkled | wellcome, trivedi panel B, by eye | Inside fair, outside weak |
| Ureter | only known fixed, `#b19a8b`; fresh: use the funnel's | Satin | Pale, thick wall, narrow bore [C 1088]; a flattened tube [P 1895] | trivedi panel B; words | Approximate |
| Renal artery | `#f28382` | Smooth, round | Pink wall, not bright red (by eye) | yu panel F, a patch of 7 x 5 pixels | Approximate |
| Renal vein | none measured; if blue, say it is a code | Smooth, thin | Wide, flat and wrinkled when empty | bikauskaite panel C, by eye | No color |
| Fat in the hollow (NEW) | `#bc8658` (`#a35f3e` to `#c28257`) | Soft shine | Small round lumps, finely grained; fills every gap between cups and vessels [P 1895] | burlacu; wellcome, by eye | Yes |
| Adrenal, outside | `#b36348`, in shade `#944331` (warm light) | Thin glossy skin | Yellow-orange, lumpy; long deep furrow on the front; fine red vessels; bits of fat `#9d5727` | adrenal-fresh-haggstrom, by eye; "yellowish" [G 1278] | Yes |
| Adrenal, cut | none measured | Outer layer firm [C 1154], core soft and pulpy [G 1279] | Outer layer deep yellow [G 1279] with a thin brown line next to the core and fine lines running outward [P 1802, M 1326]. Core dark red or brown [G 1279], greyish with little blood [P 1802] | words; morris fig. 1079 for the layout | Approximate |

Coloring rules
- Border of cortex and pyramid: on the fresh cut the lightness stays the same (L* 27 to 30) and only the hue turns, from purple-red to brown-red, 7 to 9 below the capsule (color profile along three lines on burlacu; its ruler looks added, so the scale is approximate).
- On a fresh cut a thin bright red line of small vessels runs along that border [S 119]. On wellcome, oval vessel holes with thin pale walls sit on it, about 1 x 2, with pin-holes beside them (by eye).
- Books disagree: pyramids darker than cortex [SEER, OS], or paler [P 1876, S 119]. The fresh photo shows them more purple, the fixed one darker. Follow the photos.
- wellcome gives the pattern, not the color (fixed, dark exposure). In burlacu use only the healthy areas named in its SOURCE.json: the orange lumps are a tumor, the fine parallel lines are knife marks.

## 2. Sizes: real against ours

| What | Real | Ours | Do |
|---|---|---|---|
| Length | 114.9 ± 12.0, range 88 to 140 (2nd to 98th percentile) [CT, men, left] | 123.5 | Keep |
| Width | 50 to 75 [G 1215]; 60 [P 1869] | 73.3 | Keep or narrow a little |
| Thickness | 30 to 40 [S 117]; 35 [P 1869]; 40 [OS] | 49.7 | Flatten to about 40 |
| Volume, weight | 202 ± 36 ml [MR, men]; left 137 g, range 74 to 235 [WM] | 184 cm³ of tissue | Keep |
| Cortex over the pyramids | 7.0; 10th to 90th percentile 5.0 to 8.8 [CT, men, left]; 5.3 to 9.0% of the length on wellcome, so 6 to 10 (by eye) | median 8.8; 5th to 95th percentile 6.3 to 11.7 | Thin to about 7 |
| Capsule to hollow | 16.5 ± 2.4 [CT, men, left] | 18.0 to 22.2 to the pyramid tips | Follows from the cortex |
| Pyramids: number | 8 to 18 [G 1225]; 21.3 ± 4.6 if each part of a double one counts [GR] | 9 | Keep 9, make several double |
| Pyramids: volume | all together 41.2 ± 10.4 cm³ [GR]; 23.5% of the organ [HP, one kidney] | 26.7 cm³, 14.5% | 1.6 times the volume, taken from the cortex |
| Pyramids: shape | about as high as wide: 22 x 21 and 15 x 14 (wellcome, by eye, at 115 length) | slabs, 20 to 45 x 15 to 28 x 9 to 21 | Rebuild as cones |
| Column | a wide one 11 (same) | one solid block, 37.7 cm³ with the hilum | Carve, see 3 |
| Papilla | 7 to 10 high [P 1875]; 5.4 across seen end-on (wellcome, by eye) | 4.3 to 8.0 x 3.3 to 5.9 x 2.4 to 3.6 | Enlarge |
| Papillae: number | usually 8 to 10, 4 to 18 seen [P 1875]; 7.6 ± 2.3 by scope [PL, stone patients] | 9 | Keep |
| Minor calyces | 4 to 11, mostly 7 or 8 [CAL 3] | 9; each 5 to 10 long | Keep |
| Major calyces | 2 in 59%; 3 in 21% or 38%, the paper's tables disagree [CAL 2, 6] | 3 | Keep |
| Stem of the lowest major calyx | 5 to 31 long, mostly 16 to 21; under 4 wide in 83% [CAL 4] | 11 long, 5 to 9 wide | Longer, slimmer |
| Hollow (sinus) | about the inner half of the inside, 25 to 35 deep [P 1875]; fat alone 31.6 ± 10.3 cm³ [FAT, men, left]; width 21.5, 13.8 to 30.7 (10th to 90th) [CT "pyelon", which seems to mean the whole hollow] | none | Carve about 30 cm³ |
| Funnel | no clear figure found | 27.0 x 13.8 x 4.2 | Keep |
| Ureter | 4 to 5 wide, almost 3 at 40 to 90 below the hilum, 270 long [P 1895]; 3 or less in 96% on CT [UR] | 3.7 to 5.0 wide, bore 2.7 to 3.9, 255 long | Keep, add the narrow spot |
| Artery, trunk | 5.4 ± 1.1 wide, 33.8 ± 12.5 long [RA, left] | 2.7 to 4.1 wide | Widen about 1.6 times |
| Artery, branches | entering 1.9; beside the pyramids 0.8; arches 0.16; threads in the cortex 0.11 [HP, one kidney, radius doubled] | none | Build; draw the finest ones as paint |
| Vein | 12 ± 2 wide, 59 ± 15 long [RV, left] | 8.5 to 12.3 wide | Keep, add two branches |
| Adrenal, left | 3.2 ± 0.9 cm³ [AV, men]; body 8.8 ± 1.9 thick, the two wings 4.7 and 4.9 [AT]; 48 x 24 to 28 on the photo's ruler (by eye) | not in the atlas. BodyParts3D FJ3129: 52.7 x 38.8 x 17.7, 9.9 cm³ | Keep the outline, thin to a third |
| Adrenal layers | outer 0.25 to 1.2; core over 3 in the middle, missing at thin edges [P 1802] | none | Paint on a cut face |

## 3. What is wrong or missing in the meshes

1. **No hollow.** The column mesh fills the middle as solid tissue and the cups run in tight tunnels (`atlas-left-9-sections.png`, `atlas-left-5-columns-front.png`). Real columns are 4.1% of the organ [HP], about 8 of its 37.7 cm³. The other 30 cm³ is where the hollow belongs.
2. **No fat**, inside or at the hilum.
3. **Pyramids are lumpy, folded slabs** with gaps around them, not cones (`atlas-left-6`, `-7`). They are too small, and one corner of pyramid i comes within 0.4 of the capsule.
4. **No flat cut shows them all.** The best plane (section 5) cuts a, b, f and i and grazes g; c and e lie in front of it, d and h behind. For the book view, set the new cones so that the plane runs through 7 or 8 of them; wellcome shows about 8 (by eye).
5. Papillae are too small and are open cups with 14 to 22 open edges.
6. **Artery names are swapped.** The left kidney's artery is `VH_M_right_renal_artery`. The one called left goes to the right kidney.
7. Artery and vein are bare stubs without branches. The vein stops 9 short of the hilum surface, the artery 1.5. No artery branch passes behind the funnel.
8. **No adrenal.** The BodyParts3D one has three times the volume it should. Its renal vessels do branch, but the trunk is 8.4 to 10.8 wide and some branches poke out through its own kidney (`bp3d-left-back.png`): use them for the course only.
9. The kidney is too thick from front to back (49.7 against 30 to 40). Its smooth outline is right for an adult; grooves are a choice.
10. The cortex has a slit near the lower lip of the hilum (`atlas-left-9-sections.png`, second panel) and is in 3 pieces.
11. Open edges: capsule 36, cortex 56, funnel 202, ureter 80, artery 52, vein 82. Column + hilum and pyramid + papilla close only when joined.
12. No UVs and no images on any mesh.
13. `renal-pelvis-male-left` holds the same funnel mesh as `ureter-male-left`. Load one.

## 4. Front to back, and how the artery divides

- Commonest order in left kidneys, 46 of 108, front to back: front vein branch, front artery branch, funnel, back vein branch, back artery branch [TR 1]. The funnel is lowest [S 118].
- The artery splits just before or in the hilum into a front and a back branch. Each hugs its wall of the hollow and makes 4 or 5 twigs, and each twig 3 to 5 more [P 1884]. The front branch carries about three quarters of the blood [P 1894], so make it the thicker one.
- The vessels enter beside the papillae, never through them [P 1876], two to a pyramid. They run up its sides and arch over its base; threads leave the arch at right angles and run outward between the rays [G 1223]. Veins take the same way [P 1885].
- See piersol fig. 1611 (a right kidney from behind: mirror it). For a left artery tree see Fig. 8 C and D of the Trivedi paper, linked in `hilum-fixed-trivedi2023/SOURCE.json`.

## 5. Taking it apart (the order is my suggestion, the anatomy is sourced)

Start from the front, turned a little toward the midline, so that the hilum shows.
1. **Adrenal** lifts up and toward the midline. It sits on the upper inner edge like a crescent [G 1279, piersol fig. 1523].
2. **Capsule** peels from the outer edge toward the hilum. It strips easily and leaves a smooth, deep red surface [G 1220].
3. **Front half** lifts straight forward along (0.624, -0.566, 0.539). Plane through (75.4, 27.5, 308.6), in Blender axes after import (+X body's left, -Y front, +Z up). It opens the funnel, all 3 major calyces, 7 of 9 small cups and 7 of 9 papillae. The cut enters at the outer edge, where few large vessels run [P 1884]. The plane also meets the vein: leave the vessels whole on the back half.
4. **Fat** comes out toward the viewer.
5. **Vein**, then the **front artery branch**, forward and toward the midline.
6. **Funnel** with cups and ureter in one piece, toward the midline. The cups slip off the papillae.
7. **Back artery branch**, which lies behind the funnel.
8. **Pyramids**, one at a time toward the viewer, each with its papilla.
9. Cortex and columns stay as one piece: they are the same tissue [G 1221].

## 6. Not found

- Capsule thickness in mm, and a clear size for the healthy adult funnel.
- An open-licence photo that names the star veins, or one of a healthy adrenal cut open.
- A measured fresh color for a vein full of blood, the ureter, or the outside of the funnel.
- A published table of pyramid height and width. Ours come from one photo without a ruler.
- The species on the Wellcome page. It sits among human museum specimens (A0001431 to A0001479), but the page does not say "human".
- How common lobe grooves are in adults: two small preprints, not peer reviewed, give 16 of 54 (doi 10.21203/rs.3.rs-2440384/v1) and 5 of 50 (doi 10.21203/rs.3.rs-1473150/v1).

## 7. Sources

- **G** Gray 1918, archive.org/details/anatomyofhumanbo1918gray. **P** Piersol 1907, .../humananatomyincl00pierrich. **S** Sobotta and McMurrich 1906, vol. 2, .../atlasandtextboo01thomgoog. **C** Cunningham 1902, .../b21458856. **M** Morris 1914, .../morrisshumananat00morr. Numbers after the letter are printed pages.
- **CT** Glodny 2009, 1,040 adults, tables 1 and 2, PMC2813848. **MR** Cheong 2007, abstract, pmid 17699385. **WM** Molina 2012, men 18 to 35, abstract, pmid 22182984.
- **GR** Gregory 2023, 2,876 donors, table 1, PMC10561778. **HP** Rahmani 2025, one kidney, table 2 and results, PMC12408821. **FAT** Zhang 2023, abstract, PMC10446762.
- **CAL** Gandhi 2019, 196 kidneys, PMC6595142 (the number after CAL is the table). **PL** Pless 2019, results, PMC6679988. **UR** Zelenko 2004, abstract, pmid 15039184.
- **RA** Shen 2021, table 3, PMC8731270 (its text calls the right one wider, its table the left). **RV** Satyapal 1995, abstract, pmid 7710142. **TR** Trivedi 2023, table 1, PMC10439307.
- **AV** Chen 2023, 554 men, abstract, PMC10279821. **AT** John 2018, 586 adults, table 1 and text, PMC6319091.
- Meshes: Human Reference Atlas, CC BY 4.0. BodyParts3D, © The Database Center for Life Science, CC BY 4.0. Labeled photo: Michael Frank, Wellcome Collection, CC BY 4.0.
