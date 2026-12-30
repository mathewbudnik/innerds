# Ear: how it really looks, for the modeler

We build an adult's RIGHT ear seen from the front: shell at the viewer's left, throat at the right. Open `pictures/guide-1-front.jpg` first, then `pictures/block-halves.jpg`, the target for the opened ear.

- Brackets such as [Péus T1] or [G 1039] name a source and its table or page; the list is at the end. "(abs.)" there means that only the abstract could be read. Lower-case names such as back-wall-endoscope are folders in `references/`.
- "By eye" is my own reading of a picture or scan. "Ours" is measured on the files in `shapes/`. Sizes are in mm unless stated.
- All shapes share one place: head upright, +X inward (the body's left), -Y front, +Z up, zero in the middle of the labyrinth. In each file `v` is points in mm, `f` triangles. `shapes/guide-lines.json` ("guide" below) holds lines and positions for what has no shape yet. Only the shell must be moved, by the amount in its entry there.
- Every color is a measured patch from `swatches.json`. Living = in an operation or a living ear. "Living?" = the paper does not say whether patient or donor. Fresh = soon after death. Fixed = preserved, browner. Each scope has its own tint: back-wall-endoscope and eardrum-right-living are near neutral (`light-check`), through-drum-hole is reddish, and so by eye are nerve-8-living and cochlea-opened-in-operation.

## 1. The parts

| Part | Start from | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|---|
| outer-ear | `fabian-ear` | skin: no patch, take the body model's; cartilage: only fixed `#c2aead` (from the tube), in words yellow [G 1034] | Thin skin, tight on the cartilage, fine hairs, stronger on the tragus [G 1034] | Rim, inner ridge forked at the top, bowl, tragus and its partner, soft lobe. Under the skin ONE plate of cartilage: none in the lobe, a gap between tragus and the start of the rim [G 1034] | gray1918-outer-and-front-cut 904, 905 | Shape yes, color no |
| ear-canal | `ear-canal` + guide | living `#bc7e6b`, flushed `#d27c6a` | Very thin skin, tight on bone and cartilage [G 1037]; soft wet shine, hair-fine vessels running to the drum (by eye) | Flattened tube, S-bend, two narrow spots. Outer third a gutter of cartilage, open above and behind, 2 or 3 deep slits in front [G 1036]; wax glands only there [G 1037] | eardrum-right-living; gray 907 | Yes |
| eardrum | `eardrum` | free, fresh `#979ba4`, `#878e95`; in place, living `#724744` to `#7c4f48` over dark air, `#9f6c57` in the middle, rim `#976746` | See-through [G 1039], pearl gray, slightly glossy; one bright wedge from the middle down and forward [G 1301] | Shallow funnel, deepest a little below the center. Two small folds run from the short process to the rim, the field above them is slack [G 1300]. Red vessels along the handle and round the rim (by eye) | eardrum-right-living; ossicles-and-windows-autopsy 1 A | Yes |
| hammer | `hammer` | bare: borrow the anvil's; under the drum skin: short process `#c28b78`, handle with vessels `#b9674c` | as anvil | Egg-shaped head with the joint face behind; neck; short process; handle, its tip bent a little forward; a thin spike in front [G 1044] | gray1918-middle-ear 916 (left bone, mirror it) | Shape yes, color borrowed |
| anvil | `anvil` | living? `#d6b295`, lit side `#e9d0bc` | Satin ivory under a thin wet skin, a few red hair vessels running lengthwise (by eye) | Like a tooth with two roots [G 1044]: joint face in front, short leg level backward, long leg down, ending in a small knob turned inward [G 1045] | back-wall-endoscope A, C; muscle-tendons-cadaver | Yes |
| stirrup | `stirrup` | loose, fresh: head `#c7b498`, neck `#f0f4dc` (over-lit), footplate `#a09c88` | as anvil; footplate so thin that the dark shows through (by eye) | Front leg shorter and straighter than the back one [G 1045]; legs are gutters open to the inside [Bradel]; footplate like a footprint [Calligas], held by a ring band [G 1040] | ossicles-and-windows-autopsy 1 E; gray 917-918 (left, mirror) | Yes |
| ear-muscles | guide | tendons living? `#dcc4b8`, `#caac90`; bellies: no picture, borrow `#732e27` (research/inside/muscle) | Tendons: silky white cords (by eye) | Two pieces. Tensor tympani: slim, in a bony half-pipe above the tube; its tendon bends round a bony hook to the top of the handle. Stapedius: hidden in a hollow bony cone, only the tendon shows [G 1046] | muscle-tendons-cadaver; back-wall-endoscope A, B | Tendons yes, bellies borrowed |
| hearing-tube | guide | lining: no patch, borrow the middle ear's; cartilage fixed `#c2aead`, `#bda49f` | Wet; thin in the bone, thick with glands near the throat [G 1043] | One third bone, two thirds cartilage, narrowest where they meet, widest at the throat. Cartilage curled over like a hook on top, open below and outward, closed there by membrane [G 1043] | gray 915; tube-cartilage-cadaver | Shape fair, color no |
| temporal-bone | `bone-block` | cut face, living, drilled `#f3cfba` (canal wall), `#c19480` (dense); lining living `#9f6c57`, paler living? `#b59780`, `#b09d83` | Cut: dense and smooth round the labyrinth, sponge of air cells elsewhere (scan). Lining: wet, thin, pale [G 1046] | Lining dull pink-beige with branching red hair vessels `#842d2f`. Rounded promontory with fine grooves, hollow cone for the stapedius, long bulge of the facial nerve `#b29179` [G 1042] | back-wall-endoscope; through-drum-hole-living; cochlea-opened-in-operation | Yes |
| semicircular-canals | `labyrinth`, `membranes-in-zeta` | bone as cut bone; bulge of the side canal `#a48773`; soft ducts: no color picture | Smooth | Three hoops at right angles, one swelling each; front and back hoop share a leg [G 1049]. Thin duct inside, a crest across each swelling [G 1052] with a jelly flap on it (atlas "Cup" files) | gray1918-inner-ear 920-921, 925-926 | Shape yes, color none |
| vestibule | same two | as above | Smooth | Small chamber, utricle above and behind, round saccule below in front [G 1051-52], each with a sensory patch under fine crystals [G 1054]. Oval window: kidney-shaped, long side level. Round window: thin skin, hollow toward the middle ear [G 1040] | gray 921, 925; round-window-from-inside | Shape yes, color none |
| cochlea | `labyrinth` + guide | bone, dissected `#d5d9eb`, `#c3bfc1` (cold light) | Smooth canal walls | Cone-shaped core full of pores, a thin bony shelf winding up it like a screw thread, three ducts above one another, a small hole joining two of them at the tip [G 1050-51] | gray 928; cochlea-section-stained; cut-5 | Shape yes, colors are a code |
| balance-nerve | `eighth-nerve` (cast) | living `#c8837b`, `#da9885`, bright `#f9a68c` | Moist, faint strands lengthwise, a small vessel on it (by eye) | Back half of the bundle; a knot inside the inner ear canal, then branches to utricle, saccule and the three swellings [G 1058] | nerve-8-living | Fair |
| hearing-nerve | same cast | as above | as above | Front lower part; enters the core from below in a spiral of pores [G 1050], fans out into the shelf; its cell bodies form a yellow-marked spiral in cochlea-section-stained | nerve-8-living; cochlea-nerve-stapedius-scan | Fair |
| facial-nerve | `facial-nerve` | bare: borrow the balance nerve's; under thin bone `#b29179` | as nerves | Two sharp bends; see section 4 | back-wall-endoscope; scan | Path yes, color borrowed |
| hearing-organ | none, see section 6 | none in nature: known only stained or painted | Clear, soft | One row of inner cells, a tunnel, three rows of outer cells, a clear flap over all | organ-of-corti-micrograph; gray 930-931 | Shape yes, colors are a code |
| chorda tympani (NEW) | `chorda-tympani` | living `#c8ceb3` (through the drum, greenish light) | Thin pale cord | Crosses inside the drum over the top of the handle [G 1047] | eardrum-right-chorda-living | Yes |

Coloring rules
- The drum must be see-through: through its upper back part one sees the anvil's long leg [G 1300] and the chorda (by eye). Free and lit from the front it is gray, in place it takes the color behind it.
- Ossicles are ivory in neutral light. The red-brown ones of through-drum-hole (`#a15149`, `#996665`) are mostly that picture's light and shade.
- Lining: two surely living pictures agree on a dull pink-brown: `#9f6c57` through the drum, and `#875447` in reddish light, about `#8f6a59` once that light is divided out (computed). back-wall-endoscope is paler and yellower. Start from `#9f6c57`, lighten toward `#b59780`, keep the red for the vessels.
- Fluids, membranes and the three ducts have no natural color picture. Pick code colors and say so on the page.

## 2. Sizes: real against ours

| What | Real | Ours | Do |
|---|---|---|---|
| Shell, length x width | 60.2 ± 3.5 x 30.2 ± 4.0 at 18 to 50 years, 64.9 x 33.7 above 50 [Husain]; 63.2 x 30.0 at 18 to 25 [Acharya T1] | 61.8 x 34.9 | Keep |
| Shell, distance from the head | 17.7 ± 2.9 [Husain, 18 to 50] | 19.4 | Keep |
| Middle of drum to bowl, to tragus | 25, 40 [G 1036] | 25.8, 36.5 as placed | Keep |
| Canal: cartilage part, bony part | 8, 16 [G 1036] | bone all round the inner 13; above and behind to 19 | Build the cartilage gutter outside that |
| Canal, bore | 7.9 x 6.2 where cartilage meets bone, 6.8 x 5.2 at the narrow spot [El-Anwar]; 62 ± 14 mm² 12 deep [Voss] | 8.0 x 6.0 and 9.1 x 6.4 in the bone, 11.4 x 5.8 outside | Keep |
| Drum, size | 9 to 10 x 8 to 9 [G 1039]; 68 mm² [Nummela in Péus] | 11.8 x 9.8; the bone ring in the scan is 11.6 x 9.4 | Keep: this donor's ring is large |
| Drum, thickness | 0.08 to 0.10; middle zone 0.05 to 0.07, rim and handle 0.10 to 0.12 [Van der Jeught] | about 0.45 | One clean sheet, 0.1 |
| Middle ear, width | 6 above, 4 below, 2 opposite the middle of the drum; 15 high and long [G 1038] | drum to promontory 3.1 | Keep |
| Hammer | 8.15 ± 0.37 long, 12.7 ± 2.0 mm³ [Péus T1]; 7.2 to 8.5 [Noussios] | 8.66, 15.6 mm³ | Keep |
| Anvil | 6.4 to 6.5 long [Noussios]; 14.8 ± 2.5 mm³ [Péus T2] | 6.67, 16.7 mm³ | Keep |
| Stirrup, height | 3.28 ± 0.21 [Péus T3]; 3.43 [Calligas]; 3.19 without the plate [aWengen] | 3.87 | Shorten to 3.4 |
| Stirrup, footplate | 2.71 x 1.23 [Calligas] to 2.93 x 1.46 x 0.30 [Gong] | 2.99 x 1.49 | Keep, 0.3 thick |
| Stirrup, legs and volume | walls 0.10 to 0.13 [Bradel]; 1.43 ± 0.24 mm³ [Péus T3] | 2.94 mm³, legs solid | Thin and hollow them |
| Stapedius | belly 3.0 x 1.3, tendon 1.3 x 0.35 to 0.47 [Wojciechowski] | hollow 9.7 long, tendon gap 1.6 | Fill only the upper hollow |
| Tensor tympani | full length not found; 2.3 to 3.1 x 1.8 to 2.0 is what CT shows [Velasco, patients] | bony canal 8.2 long, up to 1.7 x 1.3; tendon 3.1 | Fill the canal, let it run on along the tube |
| Tube, length | 36 [G 1042]; 11.2 bone + 26.7 cartilage [Udagatti]; 41.7 to 42.7 [Karadag, cadaver] | guide 38 | Build 38, narrowest at 11 |
| Tube, width | bone part 2.4, narrowest 1.2 [Udagatti]; throat mouth 9 x 11, mostly a slit [Yasmin] | none | Build these |
| Tube, slope | 45° to the midline, 30 to 40° down [G 1042]; down 27.6° [Nemade], 44.7° [Udagatti] | guide 45°, 36° | Build the guide |
| Hoops (semicircular canals), length along the middle | front 15.0 ± 1.2, back 16.7 ± 1.3, side 12.6 ± 0.9 [Johnson T2] | 14.7, 17.0, 11.3 | Keep |
| Hoops, bone and duct width | bone 0.8 [G 1049]; duct 0.10 mm², so 0.36 across, 10 to 15% of the bone's section [Johnson] | bone 1.1 to 1.3; duct 0.6 | Redraw ducts at 0.36 |
| Swellings of the ducts, length | 2.3 to 2.5 [Johnson T2] | 2.1 to 2.6 | Keep |
| Vestibule | 5 x 5 x 3 [G 1047] | one body with the hoops | Cut it out by hand |
| Utricle, saccule | 8.2 and 2.1 mm³; their sensory patches 3.3 and 2.2 mm² [Igarashi] | 6.6 mm³ (about 11 with its back piece) and 2.1 mm³; 5.5 x 2.5 x 2.3 and 2.3 x 2.0 x 1.4 | Keep |
| Round window | 1.90 x 1.54 [Atturo]; 1.62 x 1.15 [Singla]; 1.4 to 3.6 from the oval one [Singla] | 1.7 x 1.1; 2.9 apart | Keep |
| Cochlea | 9 wide, 5 high [G 1050]; 4.9 high [Aphiwatthanasumet] | 9.3 wide; 4.4 high, 6.0 with the hook | Keep |
| Cochlea, turns and length | 2¾ [G 1050]; duct 35.5 to 43.1 [Breitsprecher] | real ducts 2.4 turns; guide line (with spiral formula) 2.97 turns, 34.3 | Build 2¾, close the tip by hand |
| Ducts of the cochlea | whole tube 2.6 across in the first turn [Aphiwatthanasumet]; lower duct 1.29 wide at the base, 0.44 to 0.57 near the tip [Liu T4] | both together 2.6 high at 45°; lower duct 2.45 wide there, 1.7 at one turn, 1.1 at two | Keep, follow the scan |
| Hearing nerve | 1.3 x 1.06 [Aphiwatthanasumet] | cast 18.4 x 8.8 x 6.6 | Redraw both nerves |
| Inner ear canal | 11.0 long, 4.2 across, mouth 7.9 [Gözen] | in `bone-block` | Keep |
| Facial nerve, three stretches | 4.1 + 9.3 + 12.8 [Kalaiarasi] | 27.9 in all, 1.5 thick on average | Keep |

## 3. What is wrong or missing in the shapes

See `pictures/fault-ossicles-drum-chorda.jpg`, `fault-membranes.jpg`, `shape-two-real-ducts.jpg`, `shell-new-and-old.jpg`.

1. `eardrum`: rippled slab, five times too thick, ragged rim partly inside the bone. Redraw as one smooth sheet through its middle.
2. `stirrup`: twice too bulky, legs solid, too tall. `hammer` and `anvil` are good; they touch at the joint, so part them by a hair.
3. `ear-canal`: a closed lump that fills the canal, with a ragged outer end. Use its surface as the skin tube, cut both ends open. The cartilage part is missing.
4. `chorda-tympani`: its last 3 mm, inward from the hammer's neck, are really the tendon of the tensor tympani (by eye). Cut there; the true nerve leaves forward (guide).
5. `eighth-nerve`: a cast of the whole inner ear canal and of the cochlea's core. Use it only as the outline.
6. `facial-nerve`: ragged inner end that melts into nerve 8. `carotid-fragment`: a broken scrap, leave it out.
7. `labyrinth`: a cast of the hollow, in two loose pieces: lower duct (scala tympani, 34.0 mm³) and upper duct (scala vestibuli) with vestibule and hoops (149.9 mm³). They touch without a wall: the shelf and the membranes belong on that border. Windows and hoops are not separate.
8. `membranes-in-zeta`: pieces end in flat cuts; hoop ducts almost twice too wide; saccule not joined to the cochlea. The cochlear duct is a thin oval that slips out of place in the upper turns: replace it by a wedge (section 6). The atlas' own two scalae are shrunken: use ours.
9. `bone-block`: true bone, but paper-thin walls have holes at this resolution (roof of the middle ear, air cells). Bottom, front and inner side are saw cuts. Crumbs of air cells need smoothing. For finer work use `scan-0.15mm.npz`, bone at value 139 and above.
10. `fabian-ear`: every fold is there, but the canal is plugged and there is only skin. BodyParts3D's own ear (FJ2811) has 1,412 triangles, no tragus and a hole for a bowl; its temporal bone shows dents where the canals open. Do not use either.
11. No shape at all: both muscles, hearing tube, cartilage of shell and canal, lining, organ of Corti.

## 4. How the parts lie

Pictures: `guide-1` to `guide-4`, `cut-1` to `cut-5`. Angles and distances are ours unless a source is named. The head position is good to about 8°.

- One plane from left to right, y = -0.5, cuts canal, drum, anvil, stirrup, vestibule, first turn and inner ear canal (`cut-1-front.jpg`). It is the cut between the two halves of the block.
- The canal climbs 10° and runs 6° backward on its way out.
- The drum faces outward, down and forward. It stands 55° from level [G 1039 gives the same], top edge farther out, and 48° from the midline plane.
- Heads of hammer and anvil sit above the drum's upper edge. The handle lies on the drum, pointing down, inward and a little backward. The anvil is behind the hammer; its long leg runs down behind the handle and parallel to it [G 1045], 4.4 from joint to joint.
- The stirrup lies nearly level, at a right angle to that leg (88° [Gong]); from its head it runs inward, 22° up and 18° backward to the oval window.
- Round window: 2.9 below the oval one, facing back and down, with the promontory between them [G 1040].
- Tensor tympani: above the tube, coming from the front. Hook at (-4.2, -3.0, 0.2); from there the tendon crosses outward to the hammer. Stapedius: from behind, cone tip at (-5.4, 1.7, -1.4), tendon forward to the stirrup's neck.
- Hearing tube: leaves the front wall below the tensor and goes inward, forward and down. Its throat end is 27 inward, 25 in front and 20 below the drum's center.
- Facial nerve: from the inner ear canal above the cochlea, sharp bend back, along the inner wall just above the oval window (0.9 from the stirrup), second bend under the side hoop, then straight down behind the drum (3.1 from it).
- Chorda: leaves the facial nerve 4.4 above its exit, 2 to 6 [Kalaiarasi]; enters behind the drum, passes between the anvil's long leg and the handle, leaves in front.
- Hoops: front one upright, 38° to the midline plane, back one 51° (35° each in [El Khoury]); side one tilted 27°, front end up (26 ± 7° [El Khoury], 20 ± 7° [Della Santina]).
- Cochlea: in front of the vestibule, axis level, tip pointing forward and 32° outward. So the front view looks almost onto the tip; from base to tip it winds counterclockwise there.
- Inner ear canal: facial nerve and upper balance nerve in its upper half, hearing nerve and lower balance nerve in its lower half [Aphiwatthanasumet]; hearing in front, balance behind [G 1058].

## 5. Taking it apart

Front view, outside to inside, as Gray goes (907, 912 to 918, 920 to 931).

1. Closed: shell, canal, whole block (`front` + `back`).
2. Shell goes outward with its cartilage and the canal's cartilage gutter.
3. Front half of the bone comes toward the viewer. Now it looks like Gray 907 plus the inner ear.
4. Skin tube of the canal slides outward; it ends at the drum.
5. Drum goes outward. In life the handle is grown into it [G 1039]: leave the hammer hanging.
6. Hammer goes outward and forward with the tensor's tendon; anvil up and back, out of its small pit [G 1045]; stirrup outward along its axis, out of the oval window, with the stapedius trailing back.
7. Hearing tube with the tensor tympani on it: forward, inward, down.
8. Back half of the bone goes back. Labyrinth, facial nerve with chorda, and nerve 8 stand free.
9. Facial nerve lifts up; balance and hearing nerves draw inward.
10. Bone shell of the labyrinth turns to glass: ducts, utricle, saccule show. Hoops lift up, cochlea goes forward.
11. Cochlea opens along its axis as in `cut-5-cochlea.jpg` and Gray 928, tip up. From one wedge of the second turn the organ of Corti grows out.

## 6. Inside the cochlea, enlarged

- One turn in section (second turn, by eye on cochlea-section-stained a, c): upper duct 0.86 x 0.48 above the wedge. Wedge: roof 0.49, floor 0.50 to 0.56, outer wall 0.28, sharp angle about 30° at the core. Shelf 0.44 long, 0.06 thick. Vessel-rich strip on the outer wall [G 1055].
- Basilar membrane: 126 µm wide at the base, 418 at the tip [Liu, results], about 1 µm thick [Liu T3]. It ends 1.6 ± 0.9 mm before the tip [Helpard].
- Organ (by eye on organ-of-corti-micrograph, near the tip): 125 µm high; tunnel 94 wide and 59 high; outer cells 73 long, 12 thick, leaning. Its clear flap has shrunk away: draw the flap as in Gray 931, from the lip of the shelf over all hair cells.
- Order from the core outward: nerve fibers through the shelf, inner hair cell, inner pillar (60° to the floor), tunnel, outer pillar (40°), three rows of outer hair cells each on a supporting cell, a hump of tall supporting cells [G 1056-58].
- Numbers: 3,400 inner and 12,000 outer cells; one inner cell every 8.7 µm [Rask-Andersen]. A slice 0.1 mm long holds 11 or 12 of them. Outer rows: three at the base, irregular fourth and fifth ones near the tip [G 1058, Rask-Andersen].
- Hairs: inner cells 40 to 60 in 3 or 4 nearly straight rows [Rask-Andersen]; outer cells in a V [Mishra].

## 7. Not found

- Color in life of ear cartilage, tube lining, the two muscle bellies, soft inner ear and a loose hammer or anvil. The sources show them fixed, stained, painted or not at all.
- A free 3D shape of tube, muscles or cartilage. Full length of the tensor tympani.
- Whether back-wall-endoscope shows patients or donors.
- Closed to us: Zenodo (OpenEar originals 1473724, labyrinths 3355271), Fairdata (48 bones, CC BY), figshare, Jagiellonian micro-CT. Refused for their license: Antwerp, GRO.data (NC); two sets without any license.
- The best labeled photograph of a human organ of Corti (PMC6758701, Fig. 1) carries its own Wiley terms: look, do not use.

## 8. Sources

- [G page] Gray, Anatomy of the Human Body, 20th ed. 1918, public domain; figure numbers without a page are his. Shapes: see each SOURCE.json in `shapes/`.
- Shell: Husain 2024 PMC11743906; Acharya 2025 PMC12032520. Canal and drum: El-Anwar 2023 PMC10593536, Voss 2020 PMC7791892, Van der Jeught 2013 PMC3705083 (all abs.).
- Ossicles: Péus 2020 PMC7392934; Noussios 2016 PMC4701061; Bradel 2017 PMC5434309; Calligas 2018 PMID 29940679, aWengen 1995 doi 10.1177/000348949510400411, Gong 2024 doi 10.5603/fm.a2023.0056 (all abs.).
- Muscles: Wojciechowski 2019 PMC6942563; Velasco 2024 PMC11081415 (abs.). Tube: Karadag 2024 PMC11074219; Yasmin 2023 PMC10232923; Udagatti 2024 PMC11569361, Nemade 2018 PMC6284192 (abs.).
- Hoops and windows: Johnson Chacko 2018 PMC5834493; El Khoury 2014 PMC3978048; Della Santina 2005 doi 10.1007/s10162-005-0003-x, Atturo 2014 doi 10.1097/mao.0000000000000332, Singla 2014 doi 10.1002/ca.22339, Igarashi 1983 PMID 6829305 (abs.).
- Nerves: Kalaiarasi 2018 PMC6171777; Gözen 2026 PMC12897888. Cochlea: Aphiwatthanasumet 2024 PMC11790716; Breitsprecher 2021 PMC8794899; Helpard 2020 PMC6945762; Liu 2015 PMC4412841; Rask-Andersen 2017 PMC5361427; Mishra 2023 PMC10153736 (abs.).
