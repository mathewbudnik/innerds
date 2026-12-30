# Right knee: how it really looks, for the modeler

We build the RIGHT knee of a man, straight, bones cut 10 cm above and below the joint line (z 372 in our body).

- Axes: +X the body's left (so MEDIAL for a right knee), -Y front, +Z up. Sizes in mm.
- Codes like [G 341] are a source and its page or table; list in section 8. Lower-case names (lobo, park ...) are folders in `references/`.
- "By eye" = my reading of a picture. "Ours" = measured on our meshes. "Choice" = no source, decided here inside the published range.
- BP = BodyParts3D (the man of our body). HRA = the other man. JL = our own `joints-lower`, made to fit BP.
- Living = blood flowing. Fresh = thawed donor. Fixed = preserved: browner, pinker or peach, never for life. All colors are measured in `swatches.json` unless marked "calculated".

## 1. The parts

| Part (id) | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| Femur, Tibia, Fibula | none in life measured here; ear folder has living drilled bone `#f3cfba` | Satin, slightly damp | Smooth shell with pin-holes near the ends. Cut faces: shell thick in the shaft, thinning to a skin at the ends, coarse sponge with marrow inside; faint line of the old growth plate | gray fig. 350; morales, by eye | Shape yes, color no |
| Bone, cut face | fixed `#cfa390` to `#a36a5a` | Rough, open pores | Do not use `#b65a20` (colorant) | edama A, B | Weak |
| Patella | front, fresh `#d3b48a`, pink spots `#caa88e` | Moist fiber sheet, not bare bone | Fine lengthwise fibers of the quadriceps run over the front into the patellar ligament [C 407] | biz | Yes |
| Femoral cartilage | living `#dbe2d9`; to the lamp `#d6e5e7`; warm side `#eee6d5` | Glassy smooth, wide soft highlight, no texture | Blue-white in cool light, cream in warm. Slightly see-through at the thin rim, where bone warms it (by eye). One sheet from groove to both condyles | saseendar A, park F | Yes |
| Tibial cartilage | living `#8b867e` in a dim picture; same light as femur about `#d7d0c3` (calculated) | as femur | Two separate fields, medial and lateral; a shade warmer than the femur | saseendar B | Fair |
| Patellar cartilage | only fixed `#e8bfba`; use the femur's living color | as femur | One smooth oval with an upright ridge; the lateral field wider [Ba] | edama A | Shape yes, color no |
| Medial and Lateral meniscus | living `#978d81` beside cartilage `#948b83` in the same light; bright about `#d8cab8` (calculated) | Satin, less gloss than cartilage | Cream wedge, knife-thin inner edge, thick outer edge. Very faint rings along the C. Outer 10 to 25% reddened by vessels [Ar], strongest at the horns; inner two thirds clean | saseendar B; orellana | Yes |
| Anterior cruciate ligament | living `#d9ced4`, shade `#cbc2cb` | Silky, wet | Flat ribbon of fine parallel strands with a slight twist; thin pink cover `#cfa8a1` with hair vessels toward the top | arthroscopist | Yes |
| Posterior cruciate ligament | none measured; use the anterior's | as above | Thicker, rounder bundle; its back is bare of synovium [C 411] | words | Approximate |
| Tibial collateral ligament | fixed `#c9bead`, `#c6b397` | Satin, flat, silky lengthwise strands | Thin wide band lying flat on the tibia | kikuchi | Shape yes, color weak |
| Fibular collateral ligament | none; use the one above | as above | Round cord standing clear of the joint [C 407] | words; gray fig. 351 | Approximate |
| Tendon of quadriceps femoris muscle | none; use the patellar ligament's | Silky, lengthwise | Two to four layers, seldom the textbook three [Wa] | words | Approximate |
| Patellar ligament | fresh `#d1c395`, in shade `#a49262`; fixed `#e8d2d3` | Silky; dense parallel strands | Wide at the patella, narrowing down; yellowish because of fat films, so go whiter where clean (by eye) | biz; edama A, B | Yes |
| Medial and lateral patellar retinacula (NEW) | fresh `#c3bbad` | Thin, gray-white, half see-through | Sheet with crossing fibers from the patella to both sides | biz | Yes |
| Capsule, fibrous layer | living, seen from inside `#d1bfb1`, `#cec1bb` | Dull satin | Broad pale bundles, crossing; behind, the oblique popliteal ligament runs up and lateral [G 340] | vittone A | Yes |
| Capsule, synovial membrane | living calm `#bbaeb0`; over fat `#b48777`; irritated `#b49199` | Very wet, thin film | Branching red hair vessels `#8d5058`. Use panel A; B is an injured knee | vittone; park D | Yes |
| Infrapatellar fat pad | living, bare `#bd9740`, lit `#f2dd8f`; under synovium `#966b48` in shade | Wet, soft lumps 1 to 3 across (by eye) | Butter yellow, broken by thin pink-white films; fine vessels | park E, F | Yes |
| Popliteal vein | fresh, pale wall `#c48b9e`, blood showing `#9c506e` | Smooth, thin, half collapsed | Mauve, not blue. If painted blue, call it a code | kim B | Yes |
| Popliteal artery | none in a knee; living artery of the stomach folder `#c64249` | Smooth, round, firm | Thicker wall than the vein | other folder | Weak |
| Cartilage plug | block as femoral cartilage; cut edge the same; bone as cut face | Glassy top, matte cut side | Section 5 | bian; [Fo] | Layers yes |

Coloring rules: (1) The sharpest contrast in life is white cartilage against yellow fat; keep both clean. (2) Cartilage has no vessels and no red. (3) Ligaments are pinkish or cream white, never blue. (4) Arthroscopy pictures have a lamp at the lens: use hue, not brightness.

## 2. Real sizes beside the shapes we have

| What | Published | BP / JL now | HRA now | Do |
|---|---|---|---|---|
| Femur, width of the condyles | men 86.0 ± 5.6; Chinese men 82.6 ± 3.6 [Y T1] | 80.7 | 88.6 to 90.9 | Keep BP |
| Femur, front to back | 67.5 ± 3.6; 65.0 ± 2.8 [Y T1] | 62.2 | 72 (condyles) | Keep BP |
| Tibia, width | 78.7 ± 5.4; 75.2 ± 3.6 [Y T2] | 74.1 | 81.0 | Keep BP |
| Patella, height | 50.8 ± 6.4 [Ai T2] | 39.3 | 46.1 | **Replace: HRA x 0.90 = 45.5 wide, 41.5 high, 23 thick; stretch the height to 45** (choice) |
| Patella, joint oval | 46 wide, 36 high; ridge 4.8 high and 3.6 medial of the middle [Ba] | whole bone only 41.7 wide | 50.6 | Oval 41 x 32 on the new patella (same ratio) |
| Cartilage, patella | men: mean 2.76, thickest 5.72 [E1]; medial field 2.18 ± 0.32 [Li] | none | none | 2.6 mean; 5 at the ridge; 1.5 at the rim |
| Cartilage, femur, groove (front) | medial 2.06, lateral 2.15 [Li] | none | zero-thickness patch | 2.2 |
| Cartilage, femur, bearing part | medial 1.75, lateral 1.77 [Li]; 2.4 [Hu]; 2.3 [Bi] | none | same | 2.0 |
| Cartilage, femur, back | 1.59 medial, 1.61 lateral [Li] | none | same | 1.7, to 0.5 at the rim |
| Cartilage, tibia, front / middle / back | medial 1.48 / 1.60 / 1.44; lateral 1.51 / 1.66 / 1.40 [Li]; about 2.4 mean on slices [Mi fig. 4C, by eye] | none | none | 1.6 / 2.0 / 1.5 |
| Medial meniscus, outline | 31.6 wide, 46.8 front to back [Be] | 32.0 x 47.8 | 34.8 x 46.2 | Keep JL outline |
| ... body, width / height | 7.9 to 8.4 wide [Ha] | 8.8 / 5.3 | - | Keep |
| ... front horn | 8.7 wide, 4.7 to 5.0 high [Ha] | 8.5 / 4.6 | - | Keep size, move (section 3) |
| ... back horn | broader than the front [G 343] | 13.0 / 7.9 | - | Keep width |
| Lateral meniscus, outline | 31.7 x 35.3 [Be] | 37.5 x 39.0 | 36.5 x 45.4 | Narrow to 33 x 36 |
| ... body, width / height | 9.7 to 10.5 / 5.6 to 5.7 [Ha] | 10.5 / 5.9 | - | Keep |
| Anterior cruciate, length | 26 to 38 [Ru]; 32 to 33 straight [S1] | 32.0 | none | Keep |
| ... middle | 30 to 53 mm² [Ru]; 7 to 12 wide [S1] | 41.6 mm²; 8.8 x 5.9 | none | Flatten to 10 x 4.5 |
| ... feet | femur 60 to 130 mm², tibia 100 to 160 mm² [Ru] | not measured | none | Fan out to 100 and 130 |
| Posterior cruciate, length | 36 to 38 [Wi] | 29.2 | none | Lengthen to 36 |
| ... middle | 40 to 60 mm², about 13 x 5 [Wi] | 50.6 mm²; 10.4 x 6.1 | none | Keep area |
| Tibial collateral, long part | 94.8 long, lower foot 61.2 below the joint [L1]; "about 10 cm" [G 341] | 108.1; 15.2 wide, 2.4 thick | none | Shorten to 95 to 100 |
| Fibular collateral | 48 x 4 [Ch]; up to 66 long, 2.1 to 2.6 thick [Cw] | 53.0; 4.4 x 2.4 | none | Keep; lower foot 8 behind the front edge of the fibular head [L2] |
| Patellar ligament | 48.8 ± 6.5 long; 35.6 wide above, 26.2 below; 5.9 thick [Ai T2] | 52.7; 32.0, 27.2; 5.7 | none | Shorten to 47 when the patella grows |
| Quadriceps tendon | 83.3 ± 14.4 long; width 44.8 at the patella, 35.0 at 20 up, 25.4 at 40, 18.4 at 60, 14.2 at 80 [Qu T2]; 8.7 thick at the patella, 6.5 at 65 up [Sc] | none | none | 80 long; widths x 0.94 |
| Fat pad, body | type II, the commonest (49%): 50 ± 7 long, 75 ± 9 wide, 19 ± 4 ml, with one tongue up the medial side 36 long, 18 to 10 wide [Ed T2] | none | none | Build type II x 0.94: about 16 ml |
| Joint space, top edge above the joint line | front 65 lateral, 46 medial; sides 27, 17; back 15, 20 [Ca] | none | none | Use these as the edge of the capsule |
| Popliteal artery | outside 7.3, inside 5.8, wall 0.78 [Ox] | 8.5 to 9.0 | none | 7.3 |
| Popliteal vein | 6.4 to 6.8; about 1.2 x the artery [He] | 7.5 to 7.9 | none | 7.8 |
| Artery to tibia, straight knee | 10.1 ± 3.5 at the plateau; 6.7 ± 2.4 at 9 lower [Kn] | 6.7; 0 (touches) | none | Move back 4 to 7 |

Thickness of the capsule and of the synovial membrane: no usable source found. Choice: 1.5 and 0.3.

## 3. The shapes: which to start from, and their faults

HRA laid over BP: femur x 0.89, tibia x 0.905, patella x 0.79, then 0.9 to 1.2 apart on average (95% within 3). So HRA is a man about 10% bigger in bone, with a much bigger patella. He stands bent by 11°, BP by about 2°.

| Part | Best start | Why |
|---|---|---|
| Femur, tibia, fibula | BP for place and size; HRA (scaled) as a guide for form | Ligaments, vessels and the whole body hang on BP |
| Patella | HRA, scaled as above | BP's is too small, with a false upright groove on its back (`pictures/patella-back-*.png`) |
| Menisci | JL | HRA menisci are not cleanly separate from the tibia: the medial back horn sinks into it |
| All ligaments | JL | HRA has none, BP none |
| Vessels | BP, rebuilt | only source |
| Cartilage, capsule, fat pad, synovium, quadriceps tendon, plug | new | No source has them. HRA "articular cartilage" is an open sheet without thickness |

Faults, worst first:
1. **No room for cartilage.** BP bones in the bearing area are 1.9 apart laterally and 3.4 medially; at the medial slope of the eminence they overlap by 2.2. Needed: 4.0 (2.0 + 2.0). HRA is worse medially (overlap 0.2 to 1.5). Raise the femur 2.1; trim the medial eminence; fill the medial plateau (next line). See `pictures/section-front-*.png`.
2. BP medial plateau falls backward by about 14° (two-point measure); published 5.1 ± 3.3° [Y]. Raise its back part, which also closes the medial gap.
3. **Patella touches the femur** in BP (0 apart); it needs 4 to 5 for two cartilages. Move it forward 5, together with the top of the patellar ligament.
4. **Not fine enough.** BP femur has 1,294 triangles within 10 cm of the joint, tibia 940, patella 306; edges about 5 long, some over 50 on the shafts. Ligaments and menisci of JL: 250 to 1,100 triangles, edges 2 to 4. HRA femur 2,144. Filling a phone screen, a 5 mm facet is about 25 pixels wide: flat faces and corners show. Remesh to about 1 mm, smooth, then sculpt; do not just subdivide.
5. The quadriceps heads of our body run as sheets BEHIND the patella down to its lower end, over the joint face. Cut them off at the top of the patella and build a real tendon.
6. Medial meniscus: front end 8 too far back. Its outer edge is under 2 to 5 of empty space; after step 1 fit both faces to the cartilage again. Lateral meniscus: 18% too wide; lip only 1.1.
7. Posterior cruciate 19% short; tibial collateral 14% long and 2.4 too low at the top (should be 3.2 above and 4.8 behind the medial epicondyle [L1]).
8. Popliteal vein ends in a flat cut near z 320 and artery and vein sink into the tibia and 2.5 to 2.9 into the cruciates.
9. HRA femur is an open surface (134 open edges) patched by 17 thin pieces: use as a guide only.

## 4. How the parts lie

- **Cruciates.** Anterior: from the front of the tibial eminence UP, BACK and LATERAL to the inner face of the lateral condyle [G 342]. Angle to the plateau 55 ± 5° from the side and 61 ± 7° from the front [Zh]; a larger group gives 63 ± 6° from the front [Mo]. Ours 48° and 66°: steepen the side view a little. Posterior: from behind and slightly below the plateau UP, FRONT and MEDIAL to the lateral face of the medial condyle; ours 65° from the side, no published angle found. They cross like an X from the side; the anterior passes in front and lateral.
- **Feet on the tibia, from front to back** [C 417-418]: medial meniscus front horn; anterior cruciate and, beside it laterally and partly under it, the lateral meniscus front horn; lateral meniscus back horn between the two tubercles; medial meniscus back horn just behind the eminence; posterior cruciate last.
- **Horn distances.** Medial front 27.5 in front of the medial tubercle tip; lateral front 14.4 in front and medial of the lateral tubercle tip, 63% under the cruciate [R2]. Medial back 9.6 behind and 0.7 lateral of the medial tubercle tip, 8.2 from the posterior cruciate [R1]. Scale x 0.94.
- **Menisci.** Each covers the outer two thirds of its plateau; medial an open C, lateral almost a ring [G 343]. Medial is grown to the tibial collateral ligament [G 341]; lateral is free of the fibular ligament and grooved behind by the popliteus tendon. Transverse ligament joins the two in front.
- **Collaterals.** Tibial: behind the middle, runs down and forward. Fibular: from just above and behind the lateral epicondyle (1.4, 3.1 [L2]) down and slightly back to the fibular head; popliteus tendon passes under it.
- **Front.** Quadriceps tendon, patella, patellar ligament are one strap. Behind the ligament, from top to bottom: fat pad, then the deep infrapatellar bursa. The fat pad is a triangle in the side view, filling patella to femur to tibia [C 410]; a synovial fold ties it to the notch.
- **Capsule.** Fibrous part missing above the patella: there only synovial membrane lies under the tendon [G 340, C 407]. Pouch goes up between tendon and femur, more under the vastus medialis. Cruciates are inside the capsule but outside the synovial space [G 344].
- **Behind.** From skin to bone: tibial nerve, vein, artery, oblique popliteal ligament, capsule. Vein is medial to the artery below the knee, on top of it (behind) at the joint, lateral above the knee [G 672]. BP has it lateral at the joint: shift it.
- **Bend of the knee in pictures.** Saseendar: fully straight. Our build: straight. Gray fig. 347 and lobo: bent about 90° by eye. Not stated for the other pictures. When straight, the femur turns slightly inward and locks [C 413]. The cruciates are poorly seen from the front when straight, so in the take-apart view lift the femur; do not just bend it.

## 5. The cartilage plug (enlarged step at the end)

Cylinder 8 across, from the bearing part of the medial condyle (size is a choice). Top to bottom:

| Layer | Thickness | Fibers | Cells |
|---|---|---|---|
| Superficial zone | 10 to 20% [Fo]; 0.1 to 0.2 [Lu] | flat, parallel to the surface | many, flat, lying down |
| Middle zone | 40 to 60% [Fo] | slanting, thicker, bending over | few, round, single |
| Deep zone | about 30% [Fo] | upright, thickest | round, in upright columns |
| Tidemark | a line | crossed by the upright fibers | - |
| Calcified cartilage | 0.10 mean, 0.01 to 0.28 [Wg] | anchored in the bone | very few, large |
| Bone plate | about 0.5 [Mi fig. 4E, by eye] | - | holes of 0.034 mean [Bi T1] |
| Spongy bone | choice: show 5 | - | marrow between beams of about 0.25 (by eye) |

- Fibers together form arches: up from the bone, over, and flat along the surface. Tidemark and bone border are wavy and lock into each other (bian f, g).
- Cells are 13 µm across, about 9,600 per mm³, 1.65% of the volume [Hu]. True to scale they are dust: draw them about 10 times too large and say "cells enlarged" on the page. No vessels, no nerves in the cartilage.
- Stains (red, blue, green) are not the look: keep glassy white. A pig slice with cells by zone: commons.wikimedia.org/wiki/File:Histology_of_articular_cartilage_zones.jpg (CC0).

## 6. Taking it apart

Order of the dissection book [C 406-418], with our changes marked:
1. From behind: vein, then artery, move straight back (+Y). The book removes them first; our page may leave them hanging behind until the end (choice).
2. From the front: quadriceps cut about 75 above the patella, then across just above it and down both sides 37 behind it. **The strap turns DOWN, hinged at the tuberosity**, and shows the cartilage of the patella. The page may bring it forward (-Y) and turn it 180° about the upright axis (choice).
3. Synovial fold, then fat pad: forward. Then the rest of the capsule: front and sides, last the back.
4. Collaterals to their own sides: tibial +X, fibular -X.
5. Femur straight up (+Z) with its cartilage, 40 to 60. The book saws it lengthwise through the notch to show each cruciate alone: a good extra view, one condyle at a time.
6. Cruciates stay standing on the tibia, then lift. Mark both feet on both bones.
7. Menisci lift off the tibia, lateral first (it is looser); tibial cartilage last.
8. Plug out of the medial condyle, enlarged.

## 7. Not found

Living color of the patellar cartilage, posterior cruciate, both collaterals, quadriceps tendon, popliteal artery and bone (free picture); a free color photograph of a human cartilage plug on its bone; thickness of capsule and synovial membrane; angle of the posterior cruciate; cartilage thickness map of one man point by point; bend of the knee in most pictures. Vein size is from the thigh, not the knee.

## 8. Sources (PMC numbers open at pmc.ncbi.nlm.nih.gov; pmid = abstract only read)

[G] Gray 1918, archive.org anatomyofhumanbo00grayrich. [C] Cunningham, Manual of Practical Anatomy vol. 1, 7th ed. 1920, archive.org cunninghamsmanua01cunnrich. [Y] Yue 2011 PMC3740371. [Ai] Aithal 2021 PMC8536615. [Ba] Baldwin 2005 pmid 15902866. [E1] Eckstein group 2001 pmid 11237657 (27 men, MRI). [Li] 2,481 knees, both sexes, MRI, PMC7900571. [Hu] Hunziker 2002 pmid 12127837. [Bi] Bian 2016 PMC4944264. [Mi] Michaelis 2022 PMC8882244. [Fo] Sophia Fox 2009 PMC3445147. [Lu] PMC12292503. [Wg] Wang 2009 pmid 19723582. [Be] Beeler 2020 PMC7041285. [Ha] Hamdan 2020 PMC6977720. [Ar] Arnoczky 1982 pmid 7081532. [R1] Johannsen 2012 pmid 22962297. [R2] LaPrade 2014 pmid 25106782. [Ru] Runer 2023 PMC10067784. [S1] StatPearls NBK559233. [Zh] PMC11500921 (50 healthy sides). [Mo] PMC12985072 (636 knees). [Wi] Winkler 2021 PMC7917041. [L1] LaPrade 2007 pmid 17768198. [L2] LaPrade 2003 pmid 14623649. [Ch] Chappell 2014 pmid 24840861. [Cw] Chaware 2021 PMC7878636. [Qu] PMC7746052. [Sc] PMC12447147. [Wa] Waligora 2009 PMC2772911. [Ed] Edama 2022 PMC9142527. [Ca] PMC8618804. [Ox] PMC8483503 (ages 45 to 79). [He] Hertzberg 1997 pmid 9129422. [Kn] PMC4563072.
