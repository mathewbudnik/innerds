# Lymph node: how it really looks, for the modeler

One node, greatly enlarged. Open three references first: `sobotta-1903-human-cervical-node` (a human node through its notch), `piersol-1907-node-hilum` (the same cut, clearer), `normal-nodes-cell-maps` (real outlines with a scale).

- Codes such as [G 688] are a source and its page or figure; the list is at the end. Lower-case names are folders in `references/`.
- "By eye" is my own reading of a picture. "Measured" means I measured that figure on its scale bar, axis or stated magnification. "Ours" is the atlas mesh, seen in `pictures/`. Sizes in mm unless stated.
- Living = blood flowing. Fresh = just removed. Every micrograph is dyed: it shows form only, never color.

## 1. The parts

| Part | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| Capsule (outside) | living `#e2787a`; fresh `#a8683d` to `#72372f` | Wet, smooth, small sharp highlights | Thin clear skin: the pink is the tissue below. Low bumps where follicles push up [D 92]. Very fine red vessels | living-node-in-fat; fresh-nodes-three-donors | Yes; one living node only |
| Capsule (cut edge) | none measured; pale, by choice | Matt, fibrous | A thin line, uneven: in he-small-node-whole one side is about 4 times as thick as the other. Thicker at the hilum [D 90] | measured, by eye | Color: no |
| Afferent lymphatic vessels | `#b98981`, half clear | Glassy, thin wall | Beaded: a bulge above each valve [G 688]. Contents milky white where filled [D 63] | living-lymph-vessel-widened (a diseased, widened one) | Form yes, color fair |
| Efferent lymphatic vessel | as afferent | as afferent | Same beads, a little wider [D 96] | words | Fair |
| Lymphoid follicles | cut tissue `#968967`, see the rules below | Moist, soft | Round or pear-shaped, one row under the capsule [P 937]; some with a paler center | piersol, sobotta | Form yes, color no |
| Paracortex | as follicles, a step apart | Moist, soft | No edge of its own: it fills the space between and below the follicles. Rounded lumps about 0.7 across, ringed by venules | normal-node-paracortex-venules | Form yes, color no |
| Medullary cords | a step darker than the cortex [G 688] | Moist, soft | Crooked, joined cords running on from the deep side of the cortex to the hilum [P 938] | piersol fig. 789; fig. 791 [P 938], not in the folder | Form yes, color no |
| Sinuses | dark gap, or thin clear fluid | Wet | Even gap under the capsule and along the beams, wide crooked channels in the medulla; crossed by fine threads [G 689, P 938] | he-node-capsule-sinus | Form yes |
| Trabeculae | as capsule edge | Matt, fibrous | Thin tapering beams from the capsule, each with a sinus on both sides [P 938] | piersol-1907-trabecula-sinus | Yes |
| Artery of the node | none measured; red by code | Smooth, round | Enters at the hilum, splits at once, branches in the beams and cords [S 209] | words, sobotta | Route yes, color code |
| Vein of the node | `#e5a9a2`; blood showing `#f2878a` | Smooth, thin, flat when empty | Beside the artery | living-node-in-fat (a nearby vein, not the node's own) | Fair; if blue, say it is a code |
| High endothelial venules | none; code color | Plump lining | Short curved tubes round and into the paracortex lumps; none in the follicles, by eye | normal-node-paracortex-venules | Yes |
| Fat (NEW) | living `#e9b282` (`#deae7e` to `#edaa80`) | Soft shine, small lobes | Bed round the node and plug in the hilum | living-node-in-fat, he-small-node-whole | Yes |

Coloring rules
- The living picture is lit warm and pinker than life may be; [D 83-84] calls the usual node rosy white, bronchial ones black from soot, those of the liver yellow, of the spleen brown. So lighten `#e2787a` toward `#e5a9a2` and stay pinkish tan.
- Cut open and washed of blood, the tissue is one plain cream tan (`live-cut-slices`): the eye cannot tell the zones. Only "cortex paler, medulla darker" is documented [G 688]. Any stronger color difference between follicles, paracortex and medulla is **our color code: the page must say so**.
- `#f29bda` and `#bd8dd8` in swatches.json are dyes. Never use them as tissue colors.

## 2. Real sizes against ours

| Measure | Real, in people | Build | Ours |
|---|---|---|---|
| Whole node | 9.0 x 7.3 and 7.2 x 6.4 across two sections, shrunken by paraffin [B Fig. 7B, measured]; 5.0 x 5.2 [So, measured]; fresh 11.5 x 6 [F Fig. 2, measured]. Millet seed to almost an inch [P 937] | 12 x 8 x 6 | 19.0 x 11.5 x 7.6 along its own axes; 1,042 mm3 |
| Short axis | 5.4, range 2.1 to 13.6, 77 healthy people, groin, CT [Bo]; 8.7, range 6.2 to 14.1, six nodes [B Methods]; about 10 is the usual upper limit [B] | 6 | 7.6 |
| Capsule | 0.025 to 0.075 [B Fig. 10A i, measured]; 0.05 to 0.07, about 0.2 where afferents enter [So, measured]; 0.04 to 0.05 [P 790, measured] | 0.05; 0.15 at the hilum | a skin without thickness |
| Sinus under the capsule | 0.02 is the line between narrow and wide in armpit nodes [V Table 2]; 0.035 to 0.05 [P 790, measured]; 0.10 to 0.14 [So, measured] | 0.04 | absent |
| Trabecula | 0.03 to 0.055 thick, 0.4 to 0.9 long [B Fig. 10A i, iv, measured]; 0.07 thick, 0.8 long [P 790, measured]. In to a quarter or third of the way [G 688] | 0.05 x 0.8 | absent |
| Follicle, across | 0.17 to 0.19 without center [F Fig. 8, measured]; 0.28 to 0.45 [So, measured]; 0.4 to 0.7 [B Figs. 7B, 10A iv, measured]; 0.66 [P 789, measured] | 0.3 to 0.7, most 0.5 | 0.6 to 3.2, middle 2.2: about 4 times too large |
| Follicles in one cut | 11 to 14 in small nodes [P 789, So]; about 20 to 30 [B Fig. 7B], by eye | 22 on the cut face | 14 in the whole node |
| Follicles in the whole node | no count found. A 12 x 8 x 6 body has about 230 mm2 of surface; one per 1 mm2 or so | about 150, since the hilum side has none; copies of 5 shapes (my estimate) | 14 |
| Germinal center | mean area 0.06 mm2 = 0.28 across, range 0.022 to 0.34 mm2 [V]; 0.2 to 0.3, largest 0.5 to 0.8 [B Fig. 7B, measured]; 0.18 to 0.20 [So, measured] | 0.28 | absent |
| Paracortex lump | 0.70 x 0.57 [B Fig. 10A iv, measured] | 0.7 | two lumps, about 8 across |
| Medullary cord; channel between | 0.05 to 0.10; 0.05 to 0.10 [P 789, 791, measured] | 0.08; 0.07 | one solid of 255 mm3 |
| High endothelial venule | outside 0.018 to 0.030, pieces 0.1 to 0.25 long in the slice [B Fig. 10A iv, measured]; bore under 0.01, wider when dilated [H]. About 73 per mm2 of paracortex [H, my division] | 0.025 | not told apart |
| Vessels at the hilum | cut vessels 0.10 to 0.14 [So, measured] | artery 0.14, vein 0.2 (my choice) | two equal stubs, about 1.5 |
| Afferent vessels | 0.2 on average, valves every 2 (1 to 3) [Pn, excerpt only]; 0.19 x 0.08 flattened at the capsule [So, measured] | 0.25 | about 1.1; two stubs |
| Number of afferents | several for a node of a main group, one or two for a node lying on the way [Su]; no count per node found | 5, marked approximate | 2 |
| Efferent | fewer than the afferents [P 935, D 96] and wider [D 96]. [D 83] says "more numerous": against all others, ignore | 2 roots joining to one, 0.35 | one, about 1.6 |
| Cells | small lymphocytes 0.005 to 0.008; large 0.009 to 0.015 [D 91] | for the enlarged step | - |

## 3. What is wrong with our shapes

Atlas node (`research/body/atlas/lymph-node-male`, made from drawings, labeled a mesenteric node). See `pictures/atlas-outside.png`, `atlas-cut.png`, `atlas-parts.png`.
1. **Use none of the inner meshes.** Follicles are 14 lumps, several fused in pairs; the largest is 3.2 across. They and the paracortex lie on the lower side only.
2. The medulla is a bowl under the capsule of the upper side that holds the paracortex. Really it is the core, reaching the surface only at the hilum [G 688].
3. An empty gap of about 0.25 to 1 lies between capsule and contents. Solids add up to 667 of 1,042 mm3, and vessels run through all the other solids.
4. Blood vessels: one red tangle of 131,309 triangles, 633 bad edges. Artery, vein, capillaries and high endothelial venules are one mesh; both trunks look alike.
5. The efferent is a sausage lying across the hilum with two ends. The afferents are two short plain pipes. No valves anywhere.
6. The notch is a shallow dent facing up. No sinuses, trabeculae, cortex between follicles, germinal centers, fat.
7. No texture coordinates, no colors. The atlas file calls the blood vessels "Lymph vasculature": wrong label, do not carry over.
8. The capsule alone is usable as a rough egg: scale by about 0.65 and cut a real notch, or build new (easier).

The bean shapes of our own body map carry no inside.

## 4. How the parts lie

Real nodes point every way in the body, so the pose is **our choice**, taken from the plates [P 789, So]: long axis along X, notch down (-Z), round side up (+Z), cut face toward the viewer (-Y). In mm from the center of a 12 x 8 x 6 node (X, Z, Y):
- **Hilum**: at (0, -4), a notch about 1.2 wide and 1.2 deep, filled with fibrous tissue and fat; in sobotta the plug is 1.2 wide and runs 1.4 in (measured). The two lips are lumpy cortex.
- **From rim to core**: capsule 0.05, sinus 0.04, cortex with follicles 0.5 to 0.7, paracortex to about 1.8, then medulla to the hilum. The cortex is a horseshoe that stops short of the hilum [D 91].
- **Follicles** touch the sinus and make the outer edge of the pulp scalloped. Where a trabecula goes in, the pulp dips between two follicles.
- **Trabeculae** leave the capsule at right angles, one every 1 to 2 (by eye, piersol). In people they are few and do not make closed rooms [G 688]. They thin out to a net in the medulla.
- **Sinus**: one connected space: under the capsule, down both sides of each trabecula, into the medullary channels, out at the hilum [P 938]. No valves inside [P 939].
- **Paracortex lumps** sit under one or two follicles, with a cap of B cells about 0.22 thick between lump and sinus (measured, [B] Fig. 10A iv). Venules ring the lump and enter it.
- **Afferents** come in slantwise over the round side [D 96], split into several stems just before the capsule and pierce it [P 935]. Spread them from about 20 to 160 degrees round the top, some on the back half.
- **Hilum order**: artery, vein and efferent side by side. No source gives a fixed order: mark it approximate.
- **Arteries**: hilum, then trabeculae, then the axis of a cord, then the middle of a follicle; veins cross the sinus back to the trabeculae [S 209, after a dog]. Capillary rosette round each follicle in human casts [Pi]. Nodes of the mesentery also take several arteries through the capsule, groin nodes usually one at the hilum [Se]. Build the hilum one, plus two fine ones through the capsule.

**Enlarged step A, a follicle** (0.55 wide, 0.6 deep): capsule and sinus on top; mantle of small dark cells 0.10 to 0.15 thick, in rings [So 121], thicker on the capsule side (my choice); center 0.28 wide.
- Dark zone: crowded dividing cells, on the paracortex side. Light zone: looser, with the net of follicular dendritic cells, on the far side [IL, seen in mouse spleen; zones PMC9936310]. Both about equal in size [W, mouse].
- The net is much denser in the light zone [PMC9982092]. Cell counts are for show: say "not every cell drawn".
- Most follicles of an adult have no center: 2 of 41 adult groin nodes had any [Ha]. On the main cut give a center to about one in three (my choice) and say that it is a node at work.

**Enlarged step B, a valve** (build with a vessel width of 1 = 0.25 in life):
- Two half-moon flaps, usually equal, face each other; the curved edge grows into the wall, the free edge points downstream [G 687, D 64]. The wall above bulges.
- Bulge 1.65 times the vessel width, 5.8 times as long as the width, widest at half its length; flaps are fixed to the wall up to 2.4 widths from the root, the middle of the free edge hangs back at 1.4; flap about 0.005 thick in the model [Wi, 74 rat vessels]. Human skin vessels bulge about 1.5 to 1.9 times (by eye, human-lymph-valves-in-skin).
- Flap: a thin connective core with lining on both sides; the muscle of the wall stops at its root [L Fig. 2, human].
- Open: flaps lie back, leaving a slot; the open gap was about 0.65 of the root width in the rat vessels [Wi Table 1]. Shut: free edges meet along one line, flaps belly backward, the pouch fills.
- Spacing on the main model: one bead every 2.

## 5. Taking it apart

No book gives a dissection of a single node; this follows the layers of the plates [P 789-792, So].
1. Closed node in a little fat, seen from the front (-Y). Lift the **fat**.
2. **Front half** (capsule, follicles and all) swings off toward the viewer at the plane through long axis and hilum. Hinge at the right end (-X), so the hilum vessels stay with the back half.
3. **Afferents** draw up (+Z), **efferent** down (-Z).
4. **Capsule** of the back half moves back (+Y) with its **trabeculae**; the **sinus** stays as a clear cast.
5. **Sinus** cast lifts off; then **follicles** outward along their own radius.
6. **Paracortex** moves up, **medullary cords** down.
7. **Artery, vein and venules** stand free.
8. Step A, then step B, as enlarged pieces with a small key showing where they come from.

Work at true scale and enlarge the whole. Capsule and sinus are 1/240 and 1/300 of the length: on a phone they vanish. Draw both at twice the true thickness and say so.

## 6. Not found

- A living color of a cut node, or of any inner zone. A second living, unmarked node.
- A published normal thickness of the human capsule or trabeculae; ours are my measurements on five sections.
- A human count of afferents or efferents per node, and of follicles per node.
- A shape of human valve flaps in numbers (rat only). The 2 mm spacing was read only in a search excerpt [Pn]; the chapter page did not load.
- Which way the light zone points in human nodes; the source is mouse spleen.
- Width of the node's own vein. Species of the Piersol sections.
- Full texts of [Bo], [Se], [Pi]: abstracts only.

## Sources

- [G] Gray, Anatomy, 1918. [P] Piersol, Human Anatomy, 1907. [S] Stöhr/Lewis, Histology, 1913. [So] Sobotta, Atlas of Human Histology, 1903, Plate 23 (human neck node, x18). [D] Delamere, Poirier, Cunéo, The Lymphatics, archive.org lymphaticsgenera00delarich. All public domain.
- [B] Bolognesi 2026, PMC13099103 (normal human nodes; 0.45 µm per pixel; the bar of Fig. 10A iii is misprinted, use that of iv). [F] Fergusson 2026, PMC12994026. [V] PMC10720675 (armpit nodes, breast cancer patients). [H] Bekkhus 2021, PMC7827313. [Ha] Hadamitzky 2010, PMC2871991. [Su] PMC7281515. [IL] PMC10355162. [L] PMC9603277.
- Abstracts: [Bo] Bontumasi 2014, PubMed 24435023. [Se] Semeraro and Davies 1986, 3693046. [Pi] Pitynski 2012, 22296861. [W] Wittenbrink 2011, 22102720. [Wi] full text PMC4600660. [Pn] Pan 2017, doi 10.1007/978-981-10-3749-8_2, excerpt.
- Ours: Yao, Browne, Schlehlein 2024, 3D Reference Organ for Lymph Node, Male v1.4, doi 10.48539/HBM532.TNXR.875, CC BY 4.0. TA2 terms: `research/names/ta2.json` 3924, 5192 to 5197.
