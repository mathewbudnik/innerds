# Reproductive organs of a woman: how they really look, for the modeler

We build a woman of about 30: before menopause, small round cervix opening (no births), second half of the month (thick lining, a yellow body in one ovary). Open `pictures/guide-1-midline-in-life.jpg` and `pictures/guide-2-spread-front.jpg` first: own drawings, to scale, from the numbers below.

- Codes such as [P 1997] are a source and its page; the list is at the end. Lower-case names (fukui, kumar ...) are folders in `references/`. "By eye" is my reading of a picture. "Ours" is measured on the atlas mesh. Sizes in mm.
- Every color is a measured patch from `swatches.json`. Living = blood flowing (surgery). Fresh = just removed: paler or browner. Stand-in = no open picture exists, color borrowed.
- **Two poses, decide first.** Atlases draw the organ spread and straight. In life the uterus is bent forward and lies on the bladder; from the front you see only its top, end-on. One rigid model cannot do both. My advice: spread pose as the main model, with "spread out for display" on the page, and the life pose in the midline step only.
- **The sheet hides the ovaries.** They hang on the back of the broad ligament [G 1254, P 1986]; the well-known plates look from behind [P fig. 1696, G fig. 1170]. From the front, make the sheet see-through or take it off first.

## 1. The parts

| Part | Start color | Surface | Paint or sculpt | Evidence | Sure? |
|---|---|---|---|---|---|
| Uterus, outside | living `#d68b7f`, neutral light `#da9a9b`, shade `#b45c5e` | Smooth, wet gloss | Fine red vessels, mostly side to side (by eye); front flatter, back rounder [P 2003] | fukui, sharma, benjamin | Yes |
| Uterus, cut wall | fresh `#d9cac4`, outer part `#e0b4b6` | Dense, fine grain | Short red vessel arcs parallel to the surface in the outer part; thin paler zone beside the lining | kumar, by eye | In life redder, no picture |
| Lining of the uterus | living `#bd494b`, lit `#cc6362`; cut edge fresh `#845466` | Velvety, wet | A dark dot `#9d202f` in each upper corner: the tubes. 1 to 6 low soft folds in 46% of women at this time of the month [JOK] | sharma; kumar | Yes |
| Cervix | fresh `#d2aa99`, red ring at the opening `#ae685e`; canal `#ded7be` | Smooth glossy dome | Opening in a shallow dip. Canal: a ridge down the middle of front and back, side ridges slanting up and out like a palm leaf [P 2004, G 1260] | vizet; kumar | Color in life not found |
| Fallopian tube | living `#be7074` (`#b86268` to `#d37e7e`), inside `#d47a8e` | Wet gloss | Thin and straight near the uterus, then wide and wavy. Inside: tall leaf-like folds lengthwise; the bore is a star in the narrow part [P 1997] | fukui, bozsa; gordts | Yes |
| Fringe | living `#973a36`, `#923329` | Velvety, crumpled | Darker and redder than the tube. Notched leaves, spread like a sea anemone in fluid; one longer finger toward the ovary [P 1997] | fukui; P fig. 1696 | Yes |
| Ovary, outside | living `#c6bcb9` (`#ccb1ab` to `#f0cfc4`) | Dull, not glossy [G 1255, P 1985] | Cream to pearl white, low bumps, dents and scars [P 1985]. A fine line at the attached edge where the glossy skin of the pelvis stops [G 1255] | fukui, sharma, bozsa | Yes |
| Ovary, cut | fresh `#94594c` to `#997173`, skin `#bf9878` | Moist | Pale rim, follicles in the outer zone; core with many large vessel holes toward the attached edge [P 1987] | asseler, jensen | Yes |
| Follicles | through the skin, living `#bfa7a4` (blue-grey); cut: hollow `#542b26`, wall `#a37358` | Tense clear bubble | Thin smooth yellowish wall, clear fluid. Small ones under the skin; a ripe one fills the whole zone and bulges out [P 1989] | sharma; jensen, asseler | Yes |
| Yellow body | cut: band `#ac935d` (or orange `#b2604c`), core `#8b6333` or dark clot `#6c352c`; outside living `#a67871` | Soft, folded | A wavy yellow band round a hollow or bloody core; outside a dome with a dark red vessel across it. Old one: a pale folded scar `#8b5e4b` | sousa, asseler; benjamin | Yes; state of sousa unknown |
| Vagina | `#de9798`, lit `#eea9a4`, shade `#d57c7f` | Wet, soft | A long ridge on front and back wall, cross folds running out from both, most of them near the opening [G 1264] | ahmad (woman of 47); P fig. 1703 | State of the tissue unknown |
| Clitoris | none. Stand-in for its coat `#dccfb6` (tendon of our body model) | Smooth cords | Two cords of spongy tissue in a tough pale coat, side by side in the body [G 1266]; legs flat and blunt [P 2024]; tip mostly fibrous [P 2025] | P fig. 1708; words | Approximate |
| Bulbs of the vestibule | none. Stand-in `#a26b71` (a vein seen through thin skin) | Soft | Wedges of blood spaces in a thin coat, narrow in front, broad and round behind, together a horseshoe [P 2025] | P fig. 1708; words | Approximate |
| Vestibular glands | none; "reddish-yellow" [G 1266] | Small, roundish | One against the back end of each bulb, a thin duct toward the vaginal opening [G 1266] | P fig. 1709; words | Approximate |
| Broad ligament | clear; over tissue `#be8c8e`, over fat `#ca7a4c` | Thin, wet, see-through | Two layers, a little fat and a net of fine red vessels between; tube in its upper edge | fukui | Yes |
| Ligament of the ovary | living `#cd868c` | Smooth cord | Seen through the sheet as a pale band; fans into the ovary in white streaks | sharma, bozsa, by eye | Yes |
| Round ligament | living `#ca8a96` | Smooth flat cord | On the front of the sheet; fans out at the side wall (by eye) | fukui | Yes |
| Suspensory ligament | living `#a85e68` | Flat fold | Runs up and out over the great vessels of the leg; carries the vessels of the ovary [P 1987] | fukui | Yes |
| Uterosacral ligament | no patch; its cover `#a97675` | Low ridge | Two ridges under the clear skin, left and right of the pouch behind the uterus [P 2006] | fukui, by eye | Approximate |
| Uterine artery | stand-in `#f28382` (kidney dossier, living) | Round, smooth | Climbs the side of the uterus in tight windings inside a net of veins [P 2009] | G fig. 1170, anatomist90 | Shape yes |
| Uterine veins | living `#a26b71` through the skin; blue is a code | Thin, soft | A net round the artery; one or two main veins leave beside it, the upper ones run off with the vein of the ovary [P 2010] | fukui | Approximate |
| Artery and vein of the ovary | as above | as above | Run together inside the suspensory ligament, then between tube and ovary; the vein starts as a net at the attached edge [G 1256] | G fig. 1170 | Shape yes |
| Bladder, urethra | none; roof of the bladder over fat `#ca7a4c` | Wet gloss on the roof only | Clear skin on the roof only; the urethra is a soft closed tube | M fig. 1034 | Color weak |
| Rectum | bowel, living `#dfc4b8` | Wet gloss | Plain; keep it quiet | benjamin | Fair |
| Pelvic floor | stand-in `#a2625c` (eye dossier, living muscle) | Matte | Thin sheet, fibers running back and inward around the gap (by eye) | M fig. 1036 | Approximate |
| Pelvis | bone of our body model `#e6dcc4` | Matte | Faint backdrop. Add the disc between the pubic bones | atlas | Yes |

- One clear wet skin covers uterus, tubes, ligaments and bladder roof: one gloss for all of them. Only ovary (dull) and fringe (velvet) break it.
- In life, from red to pale: fringe, lining, tube, uterus, ligaments, ovary. Keep this order. Cut faces are known only fresh; warm them slightly beside living colors (my suggestion).
- Parts I would add: the **cardinal ligament** (fan from the cervix to the side wall at the foot of the sheet, about 100 long, 20 thick near the cervix [SP-C]; the ureter runs through it), the **ureter**, the **vaults** as a named place, the **old scar** in the ovary. The outer and inner lips are not on the list: build them plainly or say on the page that they are left out.

## 2. Sizes: real, ours, build

| What | Real | Ours | Build |
|---|---|---|---|
| Uterus: long x wide x front to back | 86.6 x 49.6 x 40.6; no births 72.8 x 42.8 x 32.4; several births 90.8 x 51.7 x 43.0 [ESM]; 75 long [KAR]; 75 x 50 x 25 [G 1259] | 62.9 x 43.2 x 23 | 75 x 48 x 37 |
| Its volume | median 70.9 cm³ at 30 [KEL-U]; 56.6 ± 9.6 [KAR] | 33 cm³ | about 70 |
| Length and age | 72 at 40, 42 at 80 [VER]: ours fits her 59 years | | |
| Muscle wall | front 14.3 ± 2.4, back 15.5 ± 2.4 [MAD]; top 11.4 [FUJ]; tube corners 8 to 9 [P 2007] | front 4 to 6, back 9 to 12, top 12 | 13, 14, 12, 9 |
| Cavity | triangle 40.6 high, 30 wide, roof nearly flat (175°) [FUJ]; 27 to 31 wide [BEN]; 22 [WIL]. Sides bulge inward; front and back wall touch [P 2003] | 23 high, 21 wide, gapes 4 | 38 x 30, closed slit |
| Lining, both layers | 4.5 first half, 8.3 at egg release, 10.2 second half [SON]; 10.4 (6.0 to 17.3) [JOK]; 12.8 at release [BAK] | none | 10: 5 on each wall |
| Cervix | 20 long [FLX, LI22], 25 [P 2003]; 25 ± 5 wide [LUO]; front to back 22 (vizet, by eye) | 15 + a collar; 27 x 26 | 25 long, 25 x 22 |
| Canal | spindle, widest in the middle [G 1260]; 2.5 there, 1.5 at both ends [CAV, a model's values] | plain tube, no folds | as real |
| Tube, length | 115 (60 to 200) [P 1996]; 110 to 120 [SP-T] | 84 | 110 along the curve |
| Tube, width | narrow third 3 to 4, 35 long; wide part 6 to 8, 80 long [P 1997, its ".35 cm" is a misprint] | 2.3 to 2.6 throughout | 3.5, then 5 growing to 8 |
| Fringe | 10 to 15 long [P 1997]; about 11 main leaves a side, 3 to 4 wide at the root, longest to the ovary about 18 (by eye, P fig. 1696) | 15 claws, 4 to 5 long | 11 leaves + 1 long |
| Ovary | 36 x 18 x 12 [P 1985]; 7.7 mL at 20 [KEL-O]; 6.1 at 30 to 39, 1.8 past 70 [PAV]; right one 11% larger [KOR] | 25.5 x 9.8 x 7.9, 1.0 mL | 36 x 20 x 16, 6 mL |
| Outer zone of the ovary | 2 to 3 [P 1987]; white skin about 1 (asseler, by eye) | none | 2.5, rim 1 |
| Follicles in one ovary | median 13 left, 14 right, of 2 to 10, at 18 to 22 years [WARP]; the ripe one 21.4 (17.4 to 27.0) [BAK], the others stay under 11 [PAC] | none | 12 of 2 to 9; one of 20 only with a note |
| Yellow body | 14.0 ± 1.5 [SON]; 15 to 20, up to 30 in pregnancy [P 1991]; healthy wall 3 or more [NAK] | none | 16, wall 3 |
| Vagina, length | front 63 ± 9, back 98 ± 18 [LUO]; young women 65 and 85 [LI26] | none | life pose 63 and 98; spread pose 80 all round |
| Vagina, width | 17, 24, 30, 41, 45 at five levels from the opening up [LUO] | none | the same |
| Vagina, cross section | an H: side legs together 0.85 of the cross bar (by eye, M fig. 1036) | none | at 24 wide: bar 19, legs 7 forward, 9 back |
| Vagina, folds | one every 1.6 (1.1 to 2.6), about 36 in 61 (by eye, P fig. 1703) | none | every 1.6 to 2; height 1 to 1.5 is my guess |
| Vagina, wall | 2 to 3 [P 2017]; its lining alone 1.7 [MUC] | none | 3 |
| Clitoris | tip 6.4 x 5.1, body 25.5 x 9.0, legs 52.4 x 8.7 [LONG]; tip 8 x 4, body 29 x 9, legs 50 x 9 [JACK]; scans in life, 65 years: body 21.5, legs 33 [BOW] | none | tip 6 x 5, body 27 x 9, legs 50 x 9 |
| Bulbs | 52.0 x 10.3 [LONG]; 30 to 40 long, 10 to 15 at the broad end [P 2025] | none | 52; 14 wide behind, 5 in front (5 is my guess) |
| Vestibular glands | 5 [SP-B]; 10 to 15 x under 10 [P 2026]; duct 20 [G 1266] | none | 6; duct 20 x 1 (1 is my guess) |
| Ligament of the ovary | 22 ± 6 right, 23 ± 8 left [LIG]; 3 to 4 thick [P 1987] | none | 23 x 3.5 |
| Round ligament | 100 to 120 [G 1261, SP-R]; 120 to 140, flat, 5 [P 2005] | none | 110 x 5 |
| Broad ligament | fills the space from uterus to side wall, about as high as the uterus is long; tube to ovary about 19 (both by eye, P fig. 1696) | none | one thin see-through sheet, 1 thick |
| Suspensory ligament | no length found; about as wide as the tube (fukui, by eye); ends in the cover of the psoas muscle in front of the sacroiliac joint [P 1987] | none | flat fold 8 wide, cut at the brim |
| Uterosacral ligament | 120 to 140 long, 5 to 20 thick at the cervix and 5 further back [VU, thickness as quoted in PMC5894539]; seen over 21 ± 8 of height [UMEK]; its deep strand 33 ± 9 [LUO14] | none | 120; 15 thick, thinning to 5 |
| Uterine artery | 3.2 at its start, 68 long before it climbs [UA]; bore 2.0 ± 0.4 along its course [DON] | 2.4 wide, 54 long | 3.2, then 2.5; windings to the top corner |
| Vein of the ovary | left 5.0, right 4.4 [OV] | none | the same |
| Artery of the ovary; veins of the uterus | no width found for healthy young women | none; one strand | 1.5; main vein 4, net 1 to 2 (my guess) |
| Urethra | 34.1 ± 3.5 [LI26], 19 to 45 [URE] long; 8.4 to 11.5 thick, by the way of scanning [UR3] | none | 34 x 11, closed |
| Gap in the pelvic floor | 50 front to back [LI26]; 33 wide [ALT]. Muscle 2.9 ± 0.8 thick [SIN]; sheet 4.5 to 6.5, front sling 6 to 9.5 [DOW, medians of two groups] | none | 50 x 33; sheet 4, sling 7 |
| Rectum | 120 to 150 long [SP-G] | 113, of it 33 anal canal; 12 to 24 wide below the swing | see 3 |
| Pelvis | inlet 128 deep x 124 wide, spines 112 apart [SZE] | 127 x 150, 116 | keep |

## 3. What is wrong or missing in our shapes (pictures/atlas-1 to 9)

- **Uterus** (atlas-5, 6): after menopause: small, flat, straight (175° where life has a bend). Shells are open (142 to 302 loose edges each) and doubled by inner solids 0.2 to 0.8 inside that cut through each other at the sides. No lining. Rebuild it; use ours only as a check of place.
- Lower end (atlas-7): a double-walled collar, 38 wide, with a ragged edge, in place of the vaults. The node named "abdominal ostium" sits at the corners of the uterus, not at the fringe.
- **Ovaries** (atlas-8): a seventh of the volume to build, smooth, empty; the right one is a mirror copy. They sit 35 in front of the ureter, but the free edge should face it [G 1255].
- **Tubes** (atlas-8, 9): one even string, 15 thin claws; the funnel hangs free, no finger to the ovary. Their course over the ovary is right [G 1257].
- **Vessels**: uterine artery and vein are bare stubs that start in mid-air and end at the uterus. No windings, no link, no vessels of the ovary, no internal iliac artery.
- **Bladder**: about 24 too low against scans of young women [LI26]. Shift it 8.5 back and 22.7 up in our axes; its roof then just touches the uterus. Open shells, no urethra.
- **Rectum** (atlas-4): above z = 46 it swings forward through the place of the uterus, and the loop of bowel lies on top of it. Cut it there and lead it along the sacrum, or stop. Its last 33 are the anal canal (by eye).
- **Pelvis**: the pubic bones overlap by 2, no disc between them. The midline of the bones is x = -8.8, not 0; the uterus is 4 and the bladder 6 off it to the right.
- Not in the atlas at all: vagina, clitoris, bulbs, glands, every ligament, pelvic floor. No mesh has UVs.

## 4. How the parts lie to one another

Life pose, midline x = -8.8. First pair: mm behind and above the lower edge of the symphysis, standing. Second pair: our y and z (+X the body's left, -Y front, +Z up). Our pelvis is tipped 7° less than when standing; the second pair allows for it.

| Point | (back, up) | ours (y, z) | From |
|---|---|---|---|
| Lower edge of the symphysis; promontory | (0, 0); (16, 132) | (50, -19); (82, 110) | ours |
| Vagina: opening; front vault; back vault | (16, -6); (27, 53); (49, 71) | (65, -27); (84, 30); (108, 46) | [LUO, LI26] |
| Cervix: outer opening; inner opening | (42, 51); (33, 75) | (98, 27); (93, 51) | outer: mean of [LUO, LI22, LI26]; inner: 25 up the cervix, [LI26] has (38, 73) |
| Top of the uterus | (-14, 92) | (48, 74) | from the bend; varies by 30 and more [LI26] |
| Bladder neck; opening of the urethra | (7, 26); (10, -8) | (60, 6); (59, -28) | [LI26] |
| Clitoris with bulbs, center | (4, -12) | (53, -31) | [BOW], turned into this frame, approximate |
| Bend of the rectum; ischial spines | (37, 21); (62, 48) | (90, -2); (117, 21) | [LI26]; ours |
| Ovary, center, 50 from the midline | (6, 84) | (66, 64) | my estimate: ligament, tube and ureter must fit |

- **Tilt and bend.** Uterus forward in 87%, back in 13% [FLX, 250 women without births]; 78, 12 and 5% upright [SAN]; back in 18% [HAY]. Angle of body to cervix on the front side: 83° with empty, 131° with full bladder [FLX]; 140 ± 30° [LI22]; 120 to 125° [SP-A]. Build 130°. Cervix to upper vagina: 99 ± 19° [LI22]. Vagina 90° to level at the bottom, 72° in the middle, 41° at the top [LUO].
- Books put the outer opening level with the upper edge of the symphysis [P 2007]; three scan studies put it about 30 higher. Follow the scans.
- **Vaults.** The vagina grips the cervix obliquely: a third of its front and half of its back stand inside [M 1272]. Front vault 8, back vault 15 up the cervix.
- **Midline, front to back:** symphysis, bladder and urethra, uterus and vagina, pouch, rectum. The bladder base lies on the upper quarter of the front wall, the urethra is fused to the rest [P 2016]. The clear skin runs from the waist of the uterus to the bladder, and behind 15 to 25 down the vagina before it turns to the rectum [P 2006, 2016]. Vagina to rectum: 2.8, 2.2, 2.5 thick from top to bottom [RVS].
- **Upper corner of the uterus:** tube on top, round ligament in front and below [P 2005, G 1261], ligament of the ovary behind [G 1254, 1259].
- **Tube and ovary.** The ovary stands upright: attached edge forward and a little out, free edge back and in [P 1986]. The tube runs out to its lower pole, up the attached edge, over the top, down the free edge and inner face [G 1257].
- **Artery and ureter.** The uterine artery comes in at the level of the inner opening, crosses in front of the ureter 20 from the cervix, turns up 5 to 10 beside the uterus and splits just below the ligament of the ovary to join the ovarian artery [P 2009]. Ureter to cervix: 28 in 22 bodies [MAG]. Build 20 to 25.
- **Ligaments.** Life pose: the sheet lies nearly level over the bladder, its back face turned up [P 2004]. Round ligament: out, then forward over the vessels of the leg to the groin canal [P 2005]; end it there. Uterosacral: from the cervix back past the rectum; 82% of its end points lie over the sacrospinous ligament, 7% on the sacrum [UMEK].
- **Clitoris.** Each leg follows the inner lower edge of the pubic arch, ours (distance from midline; y, z): (3; 38, -19), (11; 35, -23), (32; 58, -32), (40; 66, -39), 52 long. The legs meet under the symphysis; the body folds back on itself there, at 90° or less between its two halves [TAP], a sharp bend [P 2024]. Tip to urethral opening 22 [LONG] to 25 [JACK]. The bulbs flank urethra and vaginal opening and meet in front of the urethra without fusing [TAP].

## 5. Taking it apart (the order is my suggestion, the anatomy is sourced)

1. Whole, spread, from the front, sheet see-through, bones faint. Inlet 150 wide, organ about 230: the bones are a backdrop, not a fit.
2. Bladder and urethra come forward and down. Then the sheet with the round ligaments, to both sides: ovaries, vessels and ureters appear.
3. Vessels go to the sides, one side first, so that the artery in front of the ureter can be seen.
4. Front half of uterus, cervix and vagina lifts toward the viewer in one piece: wall, lining, cavity, canal, vault, folds. Books take the back half off instead [P fig. 1696]; the view is the same.
5. One tube opens lengthwise [P fig. 1696]. One ovary opens like a book, hinge at the attached edge where the vessels enter.
6. Uterus and vagina rise away: pelvic floor from above with its gap. Then from below and in front: clitoris, bulbs, glands on the pubic arch [P fig. 1708, 1709].
7. Life pose: left half taken off, seen from the left, front is left [M fig. 1034].

## 6. Not found

Open pictures in life of: vagina, cervix, cut wall of the uterus, bladder outside, clitoris, bulbs, glands, pelvic floor. Height of the vaginal folds in mm; number of fringe leaves in any paper; length of the suspensory ligament; width of the ovarian artery and uterine veins in healthy young women; place of the ovary in scan coordinates. A ripe 20 mm follicle and a fresh yellow body belong to different weeks of the month [SON]: say so if you show both.

## 7. Sources

Books: P = Piersol 1907, G = Gray 1918, M = Morris 1914 (printed pages). Credits of the pictures: `pictures/SOURCE.json`. StatPearls: SP-T NBK547660, SP-A NBK554601, SP-B NBK557803, SP-R NBK499970, SP-C NBK557384, SP-G NBK537245.
PMC: KEL-U 4905658, KAR 12913567, FUJ 9949362, MAD 10875306, BEN 3645905, SON 12244600, CAV 9818231, FLX 13761106, SAN 13467538 (quotes Sanders 2014, 641 women), LI22 8866694, LI26 13891239 (16 women of 18 to 30), LUO 4916004 (80 women), KEL-O 3760857, WARP 12478698, MUC 11317504, BOW 11822609, LUO14 3982298, UA 11217114, DON 8921132.
PMID: ESM 16212222 (231 women), VER 23754297 (5,466 scans), WIL 27768966, JOK 25044364, BAK 7817731, HAY 17627690, PAV 10831351, KOR 27910705, PAC 2209884, NAK 12796971, LONG 37775965, JACK 31254525, TAP 36828296, LIG 30071512, VU 20458468, UMEK 14990404, OV 40810479, MAG 35460879, URE 29427320, UR3 11380968, ALT 25393071, SIN 11864670, DOW 18060955, SZE 9932561, RVS 32577787.

## 8. Added by the lead on 2026-12-24, when the texts of the added parts had been checked

The texts for the cardinal ligament, the lower ends of the ureters and the nerves of the clitoris are written and checked; they are now in `research/inside/additions.json` (sources X33 to X70) and join the page at its next build. Model and text have to agree, so these are the sizes to hold to:

- **Cardinal ligament.** Fan from cervix and top of the vagina to the side wall of the pelvis, about 100 long. It has three stretches, 21 long by the cervix, 34 midway, 46 by the side wall [X34] (lengths that add up to 100, not heights); thickness about 20 near the cervix, 18 midway [X33]. It is loose tissue full of vessels, not a clean band: no hard edges. The ureter runs through its middle stretch, the uterine artery and vein cross above the ureter [X33]. Standing, it runs up and down.
- **Ureter.** 23 from the cervix [X37, 52 women]; beside the uterine artery for about 25, then the artery crosses in front [X38]; the last 20 or so go through the bladder wall at a slant; the two openings about 25 apart in an empty bladder, 50 in a full one [X35]. The page should call the part "Lower end of the left ureter" (and right), because the text is only about that stretch.
- **Nerves of the clitoris.** 3 wide beside the leg, 1 at the far end of the body [X43, 22 bodies; another study has 2.0 to 3.2 along the body]. They come out of the perineal membrane 34 (20 to 48) from the middle of the pubic arch and run against the inner face of the bone [X43]. On the body they lie on top: from 11 to 1 o'clock where the two meet, 10 to 2 farther along [X41]. In the tip they branch toward the surface, trunks 0.2 to 0.7 [X44, a preprint].
