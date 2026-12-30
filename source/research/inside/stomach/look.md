# Stomach: how it really looks, for the modeler

The stomach with the last stretch of the esophagus and the start of the duodenum. Open three references first: `outside-inside-fresh-friis2023` (a real one, outside and inside, with a scale), `opened-sobotta1906-fig374-375` (the shape of the opened organ), `inside-living-bai2025` (the colors inside).

- Codes such as [G 1165] are a source and its printed page, table or figure; the list is at the end. Lower-case names (friis, hur, bai ...) are folders in `references/`: sun1 is outside-living-sun2025, sun2 is outside-living-2-sun2025.
- "By eye" is my own reading of a picture. "Measured" means I measured that figure on its scale. "Ours" is measured on the BodyParts3D shapes, seen in `pictures/`. Sizes are in mm unless stated.
- Every color is a measured patch from `swatches.json`. Living = blood flowing. Fresh = just removed. Fixed = preserved.

## 1. The parts

| Part | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| Outer coat | living `#b37478`, in full light `#fcbfc8`, in shade `#95626a` | Thin, wet, smooth and glistening [C 1007] | Fine red vessel trees `#7a2a36`: short stems enter at both curves every few mm and thin out toward the middle (by eye). Muscle shines through as faint cross stripes (friis, by eye). Leave open: a strip along both curves and, at the back below and left of the cardia, a patch 50 wide and 40 high [C 1007, G 1164] | sun2 c and d, sun1 c; friis left; vessel pattern lee a | Yes |
| Fat strips along the curves (NEW) | living `#d8956f`, lit `#fbaf7a`, shade `#ad6d4e` | Soft shine | Lumpy yellow-orange lobes with small winding arteries on them (by eye). Keep a strip about 25 wide, enough to hold the vessels, and leave the rest of the apron off (my choice) | sun2 a; friis left | Yes |
| Lengthwise muscle | `#d97b77` to `#e99198`, living, taken from the esophagus, whose fibers run on as this layer | Moist, fine grain | A fan and bands, not an even sheet: see 4 | sun1 d; fixed `#e9aaac` in hur; course gray fig. 1051 | Course yes, color borrowed |
| Circular muscle | living `#c69ea6`, `#c0999b`; fixed `#e1a6a8` | Moist, fine grain | Bundles side by side; near the outlet they stand up as parallel ridges with slits between them (by eye) | sorge; hur Fig. 1 | Yes |
| Oblique muscle | living `#c9a8ac`; `#b67779` where blood lies between the bundles | as circular | Two flat bands of coarse bundles, clear edge toward the lesser curve [P 1627] | sorge; gray fig. 1052 | Yes |
| Submucosa | `#c19aa2`: a thin rim that I take for it by eye | Wet, soft, half clear | A net of branching arteries with wider veins beside them [P 1628]; look only at [PE Fig. 1C], it is dyed blue | sorge, right edge | Weak |
| Lining, dome | living: fold tops `#d29288`, grooves `#b87c76` | Soft and velvety [G 1166], wet, soft highlights | Dense winding folds, some smooth patches between them (friis, by eye) | bai g; friis right, top | Yes |
| Lining, body | living `#b4756e` in shade, `#fdcbc4` next to the lamp | same | Round winding folds packed side by side, mainly lengthwise, joined by cross folds into a net [C 1009]; largest along the greater curve [C 1009, G 1166]. 2 to 4 long straight ones along the lesser curve | friis right; bai h; collado | Yes |
| Lining, notch and antrum | living `#c28278`; `#bc716f`, in shade `#a15149` | same, smoother | No large folds [EGD]; a few fine ridges (by eye) | bai i and j; lee b | Yes |
| Grain of the whole lining | as the lining | Fine bumps | Bump map for close views: fields 1 to 6 across [C 1009], in them a honeycomb of pits 0.12 to 0.25 wide [G 1166] | sobotta fig. 374 | Yes |
| Ring of the pylorus | lining on it `#c57a7a`; cut muscle only fixed, `#c9837d` to `#db9c9a` | Smooth, wet | A round-ended lip that points into the passage. Open: a smooth hole. Closed, seen from the stomach: a star of plump lips. From the duodenum: a wall with an oval hole [P 1618, C 1006] | bai k, ignis; hur Fig. 1 | Yes |
| Esophagus end, outside | living `#e99198`, in shade `#d97b77` | Satin, clear lengthwise stripes | Outer coat on its front and left only [G 1146] | sun1 c and d | Yes |
| Esophagus end, inside | living, above the jagged line `#b9787e` to `#dfaab8`, below it `#b0594e` | Above satin, below velvety | The line is a sharp zigzag between a paler and a redder side [P 1622], a color edge and not a step (by eye). Lengthwise folds when empty, gone when stretched [G 1146] | bai a to e | Yes |
| Start of the duodenum | inside, living: `#b05e4f`, lit `#e88a6a` (yellowish lamp); in neutral light `#bb6b6a` (small bowel) | Velvety, fine red dots | Smooth at first, ring folds only from 25 to 50 on [G 1173] | gomes C and D; bai l | Inside yes. Outside: no patch, use the outer coat |
| Arteries | living `#c64249` to `#f4606f` | Round, smooth, winding | Slim, with a light wall | sun2 a, 3 to 4 pixels wide | Fair |
| Veins | living `#8e6d87` | Smooth, flatter than the artery | Wider than the artery beside them | sun1 e and f: a vein by eye, the caption does not name it | Fair |
| Vagus nerve | living `#f6c2ba`, highlights near white | Silky, pale cord | Flat cords that split into thinner ones | sun1 d, named by the caption | Yes |
| Enlarged gland | stain, not life: pit cells `#f69dc3`, pit base `#ba5397`, parietal `#f584ad`, chief `#bb6cac`, tissue between `#fab8d3`, thin muscle `#f8a9c8` | Matte | See 4. Neck and hormone cells have no patch: give them a code color and say so on the page | nephron | Yes, as stain |

- Living pictures are lit by a lamp a few cm away. Start from the half-shade color and let our own light make the bright one.
- Inside follow bai, the most neutral lamp. ignis is redder (`#ea5e57`), gomes yellower: use them for shape.
- Two fresh pictures agree on a dusty pink coat, a little browner than in life (friis `#9a5b54`, `#a55d52`; lee `#aa5d50`). The orange fat in lee (`#c2500e`) is the camera: friis has `#b06e4d`.
- Fresh lining is pinkish at the outlet and red-brown elsewhere [G 1166]; friis shows the red-brown: `#b16959`, `#a44d45`, grooves `#632f23`. It darkens after death [C 1009], so collado (`#665645`) serves for the course of the folds only.
- Living stomach muscle is pale pink to whitish, not red like meat (sorge). Blue veins would be a code: say so on the page.

## 2. Sizes: real against ours

| What | Real | Ours | Do |
|---|---|---|---|
| Length | 211 ± 14 [LI, 9 healthy donor organs]; 190 ± 25 [KA, men]; 250 [P 1619] | 149 | Too short, see 3 |
| Greatest width; front to back | 100 to 120; 75 to 100 [P 1619]. Nearly empty: 40 to 50 across [M 1152] | 95; 80 | Keep: it is partly filled |
| Volume | 290 ± 69 ml [KA, dead bodies]; can hold 600 to 2000 [P 1619] | 566 cm³ outside, about 460 inside once it has a wall | Keep |
| Dome above the cardia | 62 to 100 [C 1003] | 33 | Low, see 3 |
| Cardia to pylorus, straight | 75 to 125 [C 1003] | 75 | Keep |
| Lesser curve | 75 to 150, average 100 [M 1152]; 270 [KA] stands alone | 98 the shortest way, 148 along the outline | Keep |
| Greater curve | 3 to 4 times the lesser [M 1152], 4 to 5 times [G 1162]; 336 [KA] | 367 | Keep |
| Tilt of the long axis | 40 to 45° to the horizontal and to the sagittal plane, when full [C 1002] | 36.5° and 42.1° | Keep |
| Esophagus below the diaphragm | 30.6 long, wall 3.5 [MA, 38 living adults; the wall value repeats poorly]; 20 to 30 [P 1621]; 12.5 [G 1146]; 5 to 25 [BA] | 25 to 33 long, 18 x 14 outside, no wall | Keep. Cut the tube at z 1168, just above the diaphragm. Wall 3.5 leaves a bore of 11 x 7 |
| Jagged line | 12.4 ± 5.3 above the notch outside, range 0 to 20 [BA, 50 bodies] | none | 12 up from the notch: tube center near (8, -104, 1143). Below it the esophagus piece carries stomach lining |
| Notch between esophagus and dome | 108° [MA, living]; 63.5° [KA, dead bodies] | 69° at the notch, 80° to the top of the dome (front view) | Keep |
| Pyloric opening | 13 x 15, small ones 6 x 7 [P 1618]; 7.7 men, 6.8 women [KA]; 13 with a balloon in it, living [JA] | none | 8, half closed. It fits: 20 outside less two walls of 6 |
| Ring muscle | 3.8 to 8 thick [HA]; 4.4 in 13 fresh ones [older study in KA]; 3.8 and 4.8, lip 3.7 to 5.2 long [HU Fig. 5, measured] | none | 4.5 thick, lip 5 long; whole wall there 6 (5.6 to 7, same figure) |
| Duodenum, first part | 50 long [G 1169]; 40 wide or more on average [M 1161]; in life, by MRI, the whole duodenum is 25 ± 4.5 across [CR, 65 people]; in sobotta about 1.4 times as wide as the pylorus outside (by eye). Wall 1.6 to 1.7 ± 0.3 [NY], 1.5 ± 0.5 [CR] | 24 x 20 for the first 30, then up to 36 x 22, no wall | Widen to about 30 right behind the ring (25 and two walls, or sobotta, give 28). Wall 1.6. Cut the tube 60 past the ring |
| Ring folds of the duodenum | from 25 to 50 past the pylorus; up to 8 high; most go half to two thirds of the way round [G 1173]; 2.1 thick on average [CR] | none | Start at 40, so that 2 or 3 show |
| Folds: width | normal up to 4 to 5 [PR]; in an inflated stomach 5 or more counts as enlarged [CE] | none | 4 to 5 |
| Folds: number and spacing | empty and slack 4.5 to 6.6 from groove to groove; 24 grooves (16 to 31) cross the opened piece (friis, measured), which is four fifths of the stomach [FR]. About 7 apart near the outlet [P Fig. 1373, measured]. An old book counts only 11 folds [VE] | none | About 30 round the body: 9 apart at our widest place, 5 at the bend. Too fine for a phone? Halve the number and say so |
| Folds: height | only two old sections: 1.1 to 2.2 high, 0.4 to 0.75 of the width [P Figs. 1375, 1377, measured] | none | 3, mark as approximate |
| Left gastric artery | 2.7 ± 0.3 [TU]; 2.8 ± 0.6 [HE] | 2.8 | Keep |
| Right gastric artery | 1.6 ± 0.2 [TU] | 2.3 | Thin |
| Right gastroepiploic artery | 2.6 to 3.0 at its start, larger than the left one [TR] | 2.1; left 1.7 | 2.8 at the start, then taper |
| Left gastric vein | 4.7 ± 0.8 [LV, living] | 2.4 | Double it |
| One gland | 1.2 ± 0.22 long, 0.03 to 0.05 wide, 135 to a mm² [KU] | none | 30 to 1 is too slim to read: shorten to about 10 to 1 and write "not to scale" |

| Layer, outside to inside | Measured: outlet end / body / dome | Build (my choice in the range) |
|---|---|---|
| Whole wall | outlet end in 122 healthy living adults 2.9 to 3.1 ± 0.8 [NY]; healthy donors 3.2 / 2.4 / 1.9 [LI]; patients with obesity 3.2 / 3.3 / 2.8 [FR], preserved 2.9 / 2.6 / 2.3 [EN]; living, all places together, 2.8 to 4.2 [UL], average 3.25 ± 0.45 [LA]. Highest: about 4.4 at the outlet end, worked out from [TE] | 3.3 / 2.9 / 2.3 |
| Outer coat | 0.1 / - / 0.1 to 0.2 [P Figs. 1375, 1377, measured] | 0.1 |
| Lengthwise muscle | 0.55 / - / 0.4 [P, same figures] | 0.5 / 0.4 / 0.35 |
| Circular and oblique muscle | 2.1 / - / 0.7 to 0.9 [P, same]; all muscle together 2.1 / 1.5 / 1.1 [LI], 1.8 / 1.9 / 1.5 [FR], 1.2 / 1.0 / 0.9 [EN] | 1.2 / 1.0 / 0.7. Under an oblique band give each half of it |
| Submucosa | 0.4 to 0.7 / - / 0.75 to 1.35 [P, same]; living, outlet end, 1.2 ± 0.4 [TE] | 0.4 between the folds; it also fills their cores |
| Lining | living 1.0 to 1.6 [UL], outlet end 1.1 ± 0.4 [TE]; 1.15 / - / 0.7 to 0.8 [P, same]; 0.5 or less at the cardia [P 1622]. Over 2 at the outlet end [C 1009] stands alone | 1.1 / 1.0 / 0.75 |

- [LI] and [FR] peeled the wall into two sheets, so their "mucosa" (1.0 to 1.3) holds lining and submucosa together. P Fig. 1377 is the folder `wall-section-piersol1907-fig1377`.
- If the layers must be thicker to be seen on a phone, keep these proportions and say "layers drawn thicker" on the page.

## 3. What is wrong or missing in the shapes

1. **One closed skin, no wall.** Stomach (FJ2564), esophagus (FJ2563) and duodenum (FJ2573) are each a closed bag without thickness (`bp3d-cut-flat.jpg`). Every layer, the folds, the ring and the jagged line must be built.
2. **The bags are stuck into each other.** The closed end of the esophagus sits up to 9.9 deep in the stomach, the duodenum overlaps by up to 3.6, and the stomach's skin closes both mouths (`bp3d-joint-*.jpg`). A ragged collar shows outside (`bp3d-junction-*.jpg`). Join the three volumes, smooth the collar, then hollow them as one. Really the esophagus widens like a cone; its right edge runs straight on into the lesser curve, its left edge meets the dome in a sharp notch [G 1161-1162].
3. **Too short, dome too low.** But the diaphragm lies 1.4 above it, the pancreas touches it and the spleen cuts 2.4 into it. Keep the outline so that it still fits the body map. If it stands alone on its page, raising the dome by about 30 is the one change that brings it nearer to the books (my suggestion).
4. **No pylorus.** Only a soft waist of 19.9 x 19.3 at (-15, -156, 1066). Really a groove usually marks the ring outside [G 1162, S 45]. The lesser curve should have a clear angular notch, nearer the pylorus than the cardia [G 1162]; ours only bends softly near (22, -149, 1075).
5. **No bulb.** The duodenum starts as a narrow straight tube.
6. **Arteries are sunk into the wall.** 47% of the left gastric artery lies inside the stomach, up to 8.5 deep; 24 to 32% of the three others.
7. **The gastroepiploic vessels lie on the wall** (half of the left pair within 0.6). Really they run in the fat a finger's breadth away (about 15 to 20); the right artery touches the stomach only at the pylorus [G 604-606].
8. **Vessels are bare cords.** No branch runs onto the wall. The left gastric vein has half its real width. Their far ends do join the right trunks without a gap: keep the ends when you move the rest.
9. **Missing altogether:** short gastric vessels, both vagus trunks, the fat and folds of peritoneum along the curves.
10. The stomach has only 1,810 triangles: smooth it before you make shells.

## 4. How the parts lie to one another

- Axes of the shapes: +X the body's left, -Y front, +Z up. Cardia (14, -112, 1124), at the disk between vertebrae T10 and T11; pylorus (-20, -149, 1068), at the upper edge of L1. Both agree with [G 1161-1162, M 1153]. Dome top (59, -119, 1157), up and back; lowest point (25, -172, 1040), in front.
- The stomach is a flat bag that leans: its front wall looks forward and up, along (-0.18, -0.68, 0.71); its back wall looks back and down. The outlet runs to the right and back, level, along (-0.58, 0.81, 0.07): in a plain front view it points away from you.
- Zones for color, folds and wall thickness [G 1163]: dome = above a level plane through the cardia (z 1124). Body = from there to a plane through (22, -149, 1075) on the lesser curve and (47, -185, 1049) on the greater. Outlet end (antrum) = the rest, 59 along the middle line. Its last 25 are the pyloric canal, which stays narrow even in a full stomach [C 1005]; ours is a funnel there, from 37 x 33 to 20.
- In front: left lobe of the liver, diaphragm. Behind: spleen at the dome, pancreas with the splenic vessels at the body, left kidney [M 1154].
### The three muscle layers, and where each is missing
- **Lengthwise, outside.** Set one comes from the esophagus and fans out like a star from the cardia; it is thickest along the lesser curve [M 1155] and almost gone before the outlet part. Set two begins on the body and thickens toward the pylorus [G 1165], with a denser band in front and behind [C 1008]. Between them, on the middle of the front and back walls, it is very thin and patchy, and the circular layer shows through [C 1008, S Fig. 372]. Left of the cardia its fibers end in the oblique layer; only those on the right run on [ZI]. At the ring it is thickest on the lesser-curve side; its deep fibers, about a third, dive in and split the ring [HU].
- **Circular, middle.** The only layer over the whole stomach [G 1165]. Starts as U-shaped loops over the lesser curve just right of the cardia, then full rings square to the long axis [C 1008]. Beside the cardia the rings are not closed: they run into the edges of the oblique bands [ZI]. On top of the dome a whorl, mixed with oblique fibers [P 1626]; [C 1008] gives the dome to the oblique layer alone. Build the whorl in the circular shell. Thickest at the pylorus, then it stops sharply at the duodenum [G 1165].
- **Oblique, inside.** Only the upper part. Ring fibers of the esophagus cross at the back, close to the notch, and run on as two bands that start side by side at the notch and move apart, one down the front wall, one down the back wall, toward the lesser curve [ZI]. Their clear edge lies beside that curve [P 1627]; lower down they fan to the right and toward the greater curve and end in the circular layer [C 1008, S 47]. Stronger behind [P 1627]. **Missing:** along the lesser curve, in the antrum and at the pylorus. "A sling over the fundus" in our part list is misleading: it hooks over the notch.
### Inside
- Folds: a winding net on the dome and the greater-curve side. Along the lesser curve 2 to 4 long straight folds that do not join, from the cardia to the antrum: the groove between them is the gastric canal [VE, M 1154]. In collado they are lower than the others and stop about at the notch (by eye).
- Let the folds fade at the angular notch, which shows inside as a ridge [G 1164]: in life the antrum is flat [EGD, bai j]. [G 1166] says they are strongest toward the pylorus; follow the living.
- Each fold is lining over a core of submucosa (0.55 thick at its neck); the muscle below stays flat [P Fig. 1377, VK].
- The ring is no separate muscle: it is the thick end of the circular layer with a fold of lining over it [G 1164]. Toward the stomach it narrows gradually, toward the duodenum it is a step [P 1618].
### Vessels and nerves
- Drawing of the arteries: `arteries-gray1918-fig532`. Left gastric artery: up to the cardia, twigs to the esophagus, then down along the lesser curve to meet the right gastric [G 603], joined in 81% [TU]. 4 or 5 large branches cross each wall [C 1009]; their side branches join, their ends meet those from the greater curve; more at the back and near the cardia. They run under the outer coat first, then pierce the muscle and branch in the submucosa [P 1627].
- Gastroepiploic pair: in the fat along the greater curve, joined in 70% [BU]. Short gastric arteries: 4 to 7 [TR], 5 to 7 [G 606], from the spleen to the upper left of the dome. Build 5.
- Veins run beside the arteries. Both gastric veins go to the portal vein, the left gastroepiploic and the 4 or 5 short ones to the splenic vein, the right gastroepiploic to the superior mesenteric vein [C 1010, G 681].
- Vagus: the front trunk crosses the esophagus from upper left to lower right, stuck to the muscle under the outer coat; the back trunk, usually the thicker one, lies in loose tissue behind it on the right [ZH Figs. 4, 5]. Each gives a main nerve that runs beside the lesser curve with 3 to 5 branches to its wall and ends in a "crow's foot" at the antrum; the front one also sends a branch to the liver, the back one to the celiac plexus [BE] (sketch: banerjee). One front trunk is found in 27%, one back trunk in 40% [BE]: call it one common pattern.
### The enlarged gland: the acid-making kind of the dome and body
- From the top: pit (a quarter of the depth), neck and pink zone (two fifths), chief-cell zone (a third), thin muscle layer (nephron, by eye). Build one pit with 3 tubes, one cut open: 3 to 5 tubes share a pit [M 1154].
- Pit cells: tall, clear mucus on top, nucleus at the base (nephron, by eye). Neck cells: small, triangular, halfway down [CH]. Parietal cells: largest, oval, about 0.010 x 0.015 [P Fig. 1376, measured], pushed outward so that the tube looks beaded [G 1167], most near the neck [P 1623]. Chief cells: short columns, grainy, at the bottom [G 1167].
- Hormone cells: small, among the parietal cells, at the outer side and mostly not reaching the channel; no gastrin cells here [FA]. Count of cells: 43% mucous, 40% chief, 12% parietal, 4% hormone [HL].

## 5. Taking it apart

The old atlases go the same way: outside (S Fig. 370), outer coat off (Fig. 372), lengthwise layer off with a window to the oblique fibers (Fig. 373), opened from the front (Fig. 375). The directions are my suggestion.
Look square onto the front wall: camera in front, 15° toward the body's right and 45° up. Cut each shell in a front and a back half with the plane through (54, -141, 1100), normal (-0.18, -0.68, 0.71). It passes within 5 of both mouths. Bend the cut along the middle of the two tubes: the esophagus lies in front of that plane, the duodenum behind it. The back halves stay; let each deeper one stand 5 further out at the cut, so that all rims show.
1. Fat strip of the greater curve with the gastroepiploic pair: down and to the body's left. Short gastric vessels with it.
2. Lesser curve: vagus branches, then the gastric arteries and veins with their fat: up and to the body's right.
3. Outer coat, front half: toward the viewer.
4. Lengthwise muscle, front half: the same way.
5. Circular muscle, front half: the same way. The ring stays behind on its own.
6. Front oblique band: up and to the body's left, off the notch.
7. Submucosa, front half: toward the viewer.
8. Lining, front half: the same way. Now folds, canal, jagged line and ring are open to view.
9. The two tube ends, each one piece and opened by the same cut: esophagus up and back along (-0.24, 0.52, 0.82), duodenum along the outlet. Then the ring, also along the outlet.
10. The gland: out of a small square of body lining near the greater curve.

## 6. Not found

- A measured height of folds in people (ours is a ratio from two old sections); thickness of the oblique layer alone; widths of the gastroepiploic, right and short gastric veins and of the vagus trunks.
- An undyed picture of bare submucosa in life. In one frozen, unpreserved body it was dark brown, the lining light brown, the muscle white [VK].
- A living color for the outer lengthwise muscle of the stomach itself and for the outside of the duodenum; a scale for the gland slide.
- A newer measured source for the first part of the duodenum than 1914 and 1918. Open shapes of the vagus on the stomach, the short gastric vessels or the omentum: BodyParts3D has none.

## 7. Sources

- **G** Gray 1918 (text archive.org/details/anatomyofhumanbo1918gray, pictures .../anatomyofhumanbo00grayrich). **P** Piersol 1907, .../humananatomyincl00pierrich. **C** Cunningham 1902, .../b21458856. **M** Morris 1914, .../morrisshumananat00morr. **S** Sobotta and McMurrich 1906, vol. 2, .../atlasandtextboo01thomgoog. Numbers are printed pages.
- **LI** Li 2024, section 3.1, PMC10968203. **FR** Friis 2023, ten patients, table 1 and fig. 1, doi 10.1016/j.jmbbm.2022.105614. **EN** Endo 2025, table 2, 53 patients, PMC11906570. **NY** Nylund 2012 as listed in Möller 2025, table 5, PMC12129437. **CR** Cronin 2010, abstract, pmid 19500930. **UL** Huh 2003, abstract, pmid 14658784. **LA** Larsen 2011, abstract, pmid 19381738. **TE** Terracciano 2025, table 2, PMC11763164.
- **KA** Karnul 2022, 50 bodies, PMC9515405. **MA** Ma 2021, table 2, PMC8059267. **BA** Baruah 2023, PMC10604499. **JA** Jagtap 2020, PMC7329157. **HA** Hattori 2021, discussion, PMC7857292. **HU** Hur 2021, PMC8505543. **ZI** Zifan 2017, one specimen, PMC5640646.
- **PR** Press 1975, abstract, pmid 1200210. **CE** Kim 2021, PMC7939774. **VE** Verzoviti 2024, PMC11237905. **EGD** StatPearls NBK532268. **VK** Kwon 2015, PMC4414653. **PE** Peng 2023, PMC10105452. **TU** Tuan 2026, 385 people, abstract, PMC13440139. **HE** Hesketh 2025, PMC12528509. **TR** Triantafyllou 2025, PMC12651528. **LV** Li 2016, abstract, pmid 27336836. **BU** Buunen 2008, 20 bodies, abstract, pmid 18430111. **BE** Berthoud 2026, PMC13624939. **ZH** Zheng 2021, PMC8502372.
- **KU** Kurbel 2001, abstract, pmid 11397134. **HL** Helander 1986, abstract, pmid 3789420. **CH** Choi 2014, PMC4117823. **FA** Fakhry 2019, abstract, PMC6451671.
- Shapes: BodyParts3D, © The Database Center for Life Science, CC BY 4.0. Licence and credit of each picture: its `SOURCE.json`.
