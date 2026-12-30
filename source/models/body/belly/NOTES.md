# Vessels of the small bowel, gallbladder and stomach top; the end of the gut; the urethra

`belly.glb`: 5 objects, 40,394 triangles. `reshaped.npz`: rectum, urethra and the ends of two nerves, 5,192. Together 45,586 (limit 46,000). Run from the project root: `build.py` (three minutes), `check.py` (seven, writes `measure.json`), `shots.py`. The `tmp/` they leave can be deleted.

## How it was made
- `mesentery.py` unfolds the source's mesentery (FJ3396) into a strip, kept in `grid.npz`. `layout.py` lays the arteries on one side of it (1 row of arches at the start of the bowel, 4 at its end) and the veins on the other. The arteries leave the left side of their trunk in the order of the loops. `settle.py` shifts and smooths the lines until they keep clear of one another, the loops and the neighbors; at a fork the two straightest vessels run on as one curve. Where an artery and a vein still pass too close, both are drawn up to 0.23 mm thinner. `net.py` makes one closed skin of each net, with a rounded foot at every start.
- `upper.py` lays the cystic artery and five short gastric arteries over gallbladder and stomach. The two short ones from FJ3501 go round the vein FJ3502 beside it.
- `pelvis.py` draws the canal out of the rectum's own wall (nothing above z 838 has moved). Round it, as smooth solids: the sleeve, as thick as the pelvic floor leaves room for, with its wedge up to the tailbone, the perineal body, a flat slip to each sit bone. The urethra keeps the source's course; it widens in the glans and opens as an upright slit.
- The lower rectal arteries and nerves now end in the sleeve; the nerves' last points moved by up to 2 mm.

## What the checks say
- All closed; no new shape crosses itself. All 25 starts at the two trunks and all 127 ends in the bowel are covered. Arteries and veins of the bowel stay about 0.17 mm or more apart, the short gastric arteries 0.23 mm or more from the veins beside them.
- No vessel bends by more than 40 degrees where it runs on through a fork.
- The anal canal is 26.7 mm long on its middle line (front wall 26.2, back wall 27.6). The sides of the sleeve are 5.6 to 7.0 mm thick at 11 to 20 mm above the outlet, 6.1 and 6.5 at 20 mm (ultrasound: 5.9 to 8.4); the pelvic floor leaves no more room.
- Of 15 sizes compared with published ones, 13 lie in their range. The urethra is 169 mm long (published 175 to 222), because the source's course was kept. The middle one of the straight arteries of the ileum is 10.1 mm long (10 or less).
- Overlaps over 0.5 mm are parts where they belong (ends in bone or vessel, the urethra in prostate and penis) or were there before, but for two. The cystic artery starts 3.7 mm deep in the liver, where the artery it comes from lies. The wedge lies up to 1.8 mm in the edges of the gluteus maximus and 0.9 mm in the pelvic floor, where they meet at the tip of the tailbone.

## Uncertain
- The main artery and vein are thin in this body. So the lowest arteries are thin, and the veins are fewer (10) and thinner than in most people.
- Four veins join the main vein from the front instead of from its left, where the artery leaves no way.
- The place of each arch is likely, not measured. There are 82 straight arteries and 41 straight veins, far fewer than in life: 39 arteries to a meter of jejunum, 46 to a meter of ileum. How many more the ileum should have was not found.
- The thin vessels have 5 to 6 sides, for want of triangles; close up they look faceted.
- No published width was found for the short gastric arteries, and no thickness for the slips. In three men (wu2018) the slip did not reach the sit bone; here it does, after Gray and StatPearls.
- The wedge stands for Gray's anococcygeal body. ligament2011 finds a thinner band with the pelvic floor behind it; in this body the floor runs in front.
- At its opening the urethra stands 0.7 mm in the source's cavernous bodies, which reach almost to the tip.

## Faults of the source, not changed
- The middle and right colic veins (FJ3543, FJ3591) stick 3 to 5 mm out on the far side of the superior mesenteric vein.
- The rectum lies 11.6 mm in the sigmoid colon and 9.7 mm in the left iliac veins.

## Left out
Straight vessels that would touch the colon, the duodenum or one another; the inner sphincter, which is part of the canal's wall; on purpose, the muscles on the outer sex organs.
