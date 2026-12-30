# Pancreas: how it really looks, for the modeler

**Build on BodyParts3D (BP3D).** It has the gland, duct tree, duodenum, bile duct and vessels of one man, all closed bodies, at a normal size. The Human Reference Atlas (HRA) gland has no ducts or vessels; use it only to see head, uncinate process, neck, body and tail marked (`pictures/hra-front-and-back.png`).
**Target picture:** `references/ducts-exposed-sobotta` (from in front, ducts laid bare, bowel opened). Second: `duct-gray`.

- Codes such as [G 1201] are a source and its page; list at the end. Lower-case names are folders in `references/`.
- "By eye" is my reading of a picture. "Ours" is measured on the BP3D mesh. "Our sum" is my arithmetic. Sizes in mm unless stated. Axes: +X the body's left, -Y front, +Z up.
- Measured colors are in `swatches.json`. Living = in an operation, under warm lamps. "Balanced" = the living patch corrected by me against the white gauze in the same photo.

## 1. The parts

| Part | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| Gland, all four parts | balanced `#db9c86` (raw living `#f39c79`, `#f49074`). Books: "reddish cream" [C 1077], light straw to red with more blood [P 1732] | Wet, soft, small sharp highlights | Raised lobules, rounded or many-sided, over the WHOLE surface, parted by fine grooves. Sculpt the large ones, use a normal map for the small ones. No smooth thick skin [G 1203] | gland-living-cris2015, in-place-piersol | Color fair, form yes |
| Grooves | balanced `#c44a4a` (raw `#da4a43`) | Wet, dull | Red net of fine vessels; here and there fat | gland-living-cris2015 | Yes |
| Fat | balanced `#bd6e4f`; fresh and cooled `#cf952b`. Build between them | Soft shine | Small lumps along the borders and in a few grooves; amount differs much between people | gland-living-cris2015, tail-fresh, gland-fresh-donors | Fair |
| Head, uncinate process | as gland; living head `#f0756e` (red light) | as gland | Flat front to back; hook runs left behind the superior mesenteric vessels [G 1201] | portal-confluence-living, from-behind-gray | Yes |
| Neck | as gland | as gland | Deep groove behind for the portal vein [P 1733], shallow one in front on the right for the gastroduodenal artery [G 1201] | from-behind-gray | Yes |
| Body | as gland | as gland | Three-sided bar; a bump (omental eminence) where neck meets body [G 1201] | in-place-piersol | Yes |
| Tail | as gland | as gland | Narrow, blunt, turned up [M 1194] | duct-gray | Yes |
| Cut bed of the gland (NEW) | no patch; use gland, a little darker | Moist, grainy | Same mosaic of lobules in section, tiny pale duct ends | ducts-exposed-sobotta | No color |
| Pancreatic duct, twigs | no patch; walls "white" against darker gland [C 1077]: try `#eadfce` | Satin | Smooth tube, wider toward the head; twigs on all sides, long and short in turn | ducts-exposed-sobotta | Form yes, color words only |
| Accessory pancreatic duct | as above | as above | Thinner, higher, further front | same | Same |
| Bile duct | none here; take the liver dossier's | Satin | Runs down behind the head in a groove or in the gland | from-behind-gray | Form yes |
| Duodenum, outside | nearest living match is the stomach: balanced `#c76870` (raw `#dd6865`) | Smooth, wet, thin fine red vessels | Faint lengthwise sheen | gland-living-cris2015 | Stand-in |
| Duodenum, lining | living `#e25f3c`, `#ff714b` (scope light, too red); try `#dd8068` | Wet, velvety | Crosswise folds, big and small in turn, half to two thirds of the way round, up to 8 deep, crowded below the papilla [G 1173] | papilla-living, papilla-gray | Form yes, color fair |
| Major duodenal papilla | mound `#ff8960`, ridge `#ff9568`, rim `#f03c21` | Wet, finely wrinkled | Rounded mound, pin-hole at the tip with a red rim, a hood fold above, a lengthwise ridge below | papilla-living panel a, papilla-gray | Yes |
| Minor duodenal papilla (NEW) | as the lining | as the lining | Small knob above and in front, opening with a raised rim [P 1736] | words, ducts-exposed-sobotta | Fair |
| Splenic artery, arches | living artery (common hepatic) `#fbcae5`; splenic fixed `#b4a0be`; if red, it is a code | Round, firm | Splenic: large loops, up and down along the upper border [G 605] | portal-confluence-living, dissection-front-fixed; the loops from words only | Fair |
| Veins | living `#ac6e87` (wall with red threads), portal `#e293b8` (blood film) | Smooth, thin | Bluish violet, wide, fine red vessels on the wall. If plain blue, it is a code | portal-confluence-living | Fair |

After death the gland turns: emptied and fresh `#673c0d` (gland-fresh-donors), fixed `#edc0c0`, greyish white in old bodies [S 62]. Do not use these for the living look.

## 2. Real sizes against ours

| What | Real | Ours | Do |
|---|---|---|---|
| Length along the gland | mean 160 [US]; 140 to 180 [D]; 125 to 150 [G 1199] | about 140 along the bend | Keep |
| Volume | 72 ± 26 cm³ [SA]; weight 60 to 100 g [G 1199] | 64.6 cm³ (HRA 77) | Keep |
| Head, front to back | 23 ± 5 (14 to 39) [US] | 20 | Keep |
| Head, height x width | 49 ± 10 x 34 ± 8 [US] | 60 x 30 | Keep |
| Neck, thickness | median 13 in patients [SO]; length 20 to 30 [P 1733] | 18 | Thin to 13 to 15, from behind: that makes the vein's groove |
| Body, front to back | 11 ± 3 [US] to 14 ± 2 [AG] | 16 | Keep |
| Tail, front to back | 21 ± 5 (14 to 30) [US]; 13 ± 2 [AG] | 11, tip 8 | **Too thin.** Widen to 15 to 18 |
| Pancreatic duct, length | 165 (157 to 174) [DM] | 139 to the tip | Follows our shorter gland |
| Pancreatic duct, width head / body / tail | 3.4 / 2.4 / 1.6 [DM]; 3 / 2 / 1 [US] | about 1.5 all along | **Too thin.** Taper 3.4 to 1.6 |
| Accessory duct | 34 long, 1.7 wide; found at all in 41% [DM], open into the bowel in 43% [KA] | about 30 long, 1 to 1.5 wide (by eye) | Keep, widen a little |
| Papilla to pylorus | 82 ± 13 [SU]; 75 to 100 [G 1202] | 86 | Keep |
| Major to minor papilla | 20 ± 6 [SU]; 16 to 30 [RL] | 23 higher | Keep |
| Papilla, size | major 7.6, minor 4 [SU] | none | Build: 7.5 and 4 across, standing about 8 and 2 proud ([IU] 7.8 for the major) |
| Common channel (ampulla) | 4.7 ± 2.5 long; ducts share it in 63% [MI], 65% [IU] | none | Build 5 long |
| Bile duct, width | 6.7 [PA]; under 6 [SPB] | 5.1 | Widen to 6 |
| Bile duct inside the bowel wall | 12.2 [IU] | none | Build, slanting down |
| Duodenum, length | 250 to 300 [SPD]; parts 50, 70 to 100, 50 to 75, 25 [G 1169-70] | 202, ends cut | Keep |
| Portal vein | 10.3 ± 1.8 [ST] to 15.5 ± 1.9 [SM] | 7.2 | Widen to 11 to 12 |
| Superior mesenteric vein | 8.2 ± 1.6 [ST] | 5.0 to 5.8 | Widen to 8 |
| Splenic vein | 6.6 ± 2.3 [ST] | 3.3 to 4.1, tail side 2 | Widen to 6 |
| Superior mesenteric artery | 7.8 ± 0.9 [ST] | 5.7 to 7.7 | Keep |
| Celiac trunk | 7.2 ± 1.4 [CE] | 7.8 | Keep |
| Pancreaticoduodenal arches | front 1.5 ± 0.4, back 1.4 ± 0.3 [SZ] | 2.0 to 2.5 | Thin to 1.5 |
| Dorsal pancreatic artery | 2.05 (1.0 to 4.8) [SH] | 1.5 to 1.9 | Keep |
| Lobule | 1 to 10 [D] | none (bumps of 5 to 15) | Mix of 2 to 8 |

**Enlarged pieces (micrometers, µm)**

| What | Real | Build |
|---|---|---|
| Acinus | 30 to 40 across (by eye, scale bar in gland-fresh-donors f); tube-shaped, almost no lumen [G 1204] | 35 wide, 35 to 80 long |
| Acinar cell | about 10 long, blunt pyramid, nucleus at the outer end [P 1735]; 790 µm³, so about 9 (our sum from [WR]) | 10; 6 to 9 cells in a cross section |
| Grains (zymogen granules) | 0.4 to 0.55 (by eye, scale bar in [EM] fig. 1 B4) | 0.5, packed at the inner end; up to 3/4 of a resting cell [G 1204] |
| First duct (intercalated) | flat cells 12 x 3 [P 1734] | tube about 8 to 10 wide (our choice), its first cells reaching into the acinus |
| Islet | mean 109 [IT] to 154 [BO]; up to 500 to 700 [D] | 150 |
| Islet cells | about 1,560 in a 150 islet [PI]; so about 10 each (our sum) | show 150 to 200 and say it is thinned out |
| Kinds | beta 50 to 70%, alpha 20 to 40%, delta and PP under 10% [D]; beta 74% in isolated islets [PI] | beta 60, alpha 30, delta 10 |
| Capillaries | 5 to 7 wide, feeding arteriole 8 to 12 [GO]; 7 to 8% of islet volume [D]; 1 to 5 arterioles [D] | 6 and 10; one or two arterioles |
| How many islets | 3.2 million in one gland [IT]; 1 to 15 million [D]; 1 to 2% of the mass [IM] | say "a few million" |

## 3. What is wrong or missing in our shapes

1. **The gland is almost smooth** (`pictures/surface-and-papilla-cut.png`): soft dents instead of lobules. This is the biggest gap to life.
2. **One body.** Head, neck, body and tail are not split. Cut planes, all square to the gland's own axis: head and neck at x -18; neck and body at x +6 (left edge of the superior mesenteric artery, the border used in [D]); body and tail at x +40 (halfway along the rest, [D]). Shares now: head with uncinate process 46%, neck 20%, body 25%, tail 9%.
3. **The pancreatic duct pokes about 13 into the bowel** and ends free there (tip -57, -125, 1023). Cut it at the inner wall, x about -43.
4. **The bile duct stops blind** outside the bowel at (-42, -119, 1021), 7 short of the pancreatic duct. They must meet in one ampulla. It is stored as FJ3079 "Common hepatic duct" but runs all the way down: cut it where the cystic duct (FJ3080) joins and name the lower piece Bile duct.
5. **No papilla, no minor papilla, no folds.** The duodenum (FJ2573) is one solid body with closed ends: no lumen, no wall. Shell it, about 3 thick (our choice), and model the lining.
6. The accessory duct touches the bowel wall at (-52, -120, 1045) but has no opening.
7. **The splenic artery is nearly straight** (path 1.13 times the straight line). In life it is very winding [G 605]; the number is our choice: 3 or 4 loops, 5 to 10 high. At x 10 it hangs 7 above the gland, at x 70 it is 5 off.
8. Great pancreatic artery and artery of the tail are threads of 0.7 and 0.5: hard to tap. Give them a wider invisible tap area.
9. The front pancreaticoduodenal vein (FJ3545) ends in the air in front of the head. Lead it to the superior mesenteric vein.
10. Overlaps with the gland, cm³: duodenum 2.1, inferior vena cava 1.1, stomach 0.55, superior mesenteric vein 0.38, superior mesenteric artery 0.28, bile duct 0.25, aorta 0.19, splenic vein 0.16. The bile duct may stay sunk in the head; press the rest into grooves.
11. No fat, no lobule, no islet: build them. All 26 BP3D bodies checked are closed, without holes. HRA has 162 open edges when joined.
12. Doubles: FJ2629 = gland FJ1895; FJ1896 = a thinner duct tree. Use FJ1895 and FJ2630.

## 4. How the parts lie

- The head fills the bend of the duodenum and overlaps its edge a little in front and behind [G 1200]. From the neck to the tail ours rises 15° and runs back 25°, steepest back (37°) where it crosses the spine. The tail tip lies 1 from the spleen.
- Front to back at the neck: stomach, neck, portal vein, then inferior vena cava. The splenic and superior mesenteric veins meet behind the neck, nearly at a right angle [G 681].
- Below the neck the superior mesenteric vein (right) and artery (left) come out from under the gland and pass IN FRONT of the uncinate process [G 1201]. Ours does this from z 1008 to 1023.
- Splenic artery along the upper border; splenic vein lower, straight, in a groove on the back [G 1201, P 1734].
- Front arch: in the groove between duodenum and head, in front. Back arch: behind, close to the bile duct. The back one is missing in 20% [KU]; two arches in 58%, three in 30% [SZ].
- The bile duct comes down behind the head, near its right edge; the pancreatic duct lies just in front of it [P 1736].
- **Depth of the duct:** Sobotta says nearer the front [S 63], Morris nearer the back [M 1194], Piersol the middle [P 1736]. Ours is mid-depth (4 to 13 from the front, 5 to 17 from the back). Keep.
- **Angle of the twigs:** right angles [P, C, M]; Sobotta says acute, like a poplar [S 63]. Build 60 to 90°, leaning toward the tail.
- The duct runs from the tail, turns down, back and right at the neck, and opens on the inner (left) wall of the descending part. The accessory duct goes straight on, higher and further front.

## 5. Order to take it apart (view from the front)

1. Stomach already gone. Whole: gland in the bend, bowel closed, vessels behind.
2. **Open the duodenum:** cut lengthwise and lift off the front of the descending and lower parts, so the back and inner wall with both papillae stays (as in Sobotta fig. 392).
3. **Lift the front of the gland** straight forward (-Y): a long trough from the tail to the head just in front of the duct, not a half-and-half split. A border of lobules stays above and below (Sobotta fig. 392, Gray fig. 1100). Split the lifted piece at the borders of the four parts.
4. **Duct tree** comes forward with the accessory duct; then the bile duct, to show how they join.
5. **Back of the gland** in its four parts: tail and body to the left, head to the right, neck last. That uncovers the portal vein.
6. **Vessels:** arteries, then veins. Turn to the back for the bile duct, back arch and splenic vein (from-behind-gray).
7. **A lobule, enlarged:** a small wedge, not a whole one. A 3 mm lobule would hold over 100,000 acini (our sum). Show 30 to 50 acini like grapes on a branching duct, two or three cut open: wedge cells, nuclei outside, grains inside, a hair-thin lumen. Loose tissue with one artery and one duct at the edge (lobules-section-piersol).
8. **An islet, enlarged:** a ball with an uneven edge and almost no envelope, set among acini 1/4 its size. All kinds of cells mixed through it, alpha and delta lying along the vessels [BO, CA]; 71% of beta cells touch another kind [CA]. NOT the mouse pattern with beta inside and a shell of alpha. Few, winding capillaries.

The cells have no color of their own. Any color there is a code and the text must say so.

## 6. Not found

- An open photograph of a whole living pancreas in place, of the opened ducts, or of the outside of a living duodenum.
- A measured color for ducts, bile duct or the cut face. For these there are only words.
- Normal width of the splenic artery and of the duodenum; thickness of the bowel wall; neck thickness in healthy people ([SO] measured patients before surgery).
- A published size for the human acinus and for its first duct; how many acini are in a lobule.
- [SU], [IU], [KA], [RL], [MI], [ST], [SM], [SO], [SZ], [SH], [AG], [CE], [PA], [PI], [WR], [KU] and [CA] were read as abstracts only.

## 7. Sources

Books, public domain, Internet Archive: G Gray 1918 `anatomyofhumanbo1918gray`; P Piersol 1907 `humananatomyincl00pierrich`; C Cunningham 1902 `b21458856`; S Sobotta/McMurrich 1906 `atlasandtextboo01thomgoog`; M Morris 1914 `morrisshumananat00morr`.
Papers (PMID or PMC): US PMC11475099; DM PMC10968189; D PMC4589993; SA PMC2680737; AG 26856277; SO 37968411; WR 32388592; PI 20697378; IT PMC4586491; BO PMC2857900; CA 16461897; GO PMC7843926; IM PMC8433206; EM PMC7869933; SZ 29446119; SH 37638995; KU 33392701; ST 6421015; SM 27251734; CE 29511421; PA 20431765; MI 2914651; KA 14696497; RL 22180006.
SU Sulochana 2013, Natl J Clin Anat 2(2):61. IU Iuchi 1980, Gastroenterol Endosc 22(12):1715. SPD, SPB StatPearls, PMID 29494012 and 29083810.
