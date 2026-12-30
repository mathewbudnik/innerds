# Arteries of the pelvis and buttock

`pelvis-vessels.glb`: 14 objects, 25,814 triangles (limit 26,000). `reshaped.npz`: 21 shapes of the source that the page must take in this form; no other piece may reshape them. Run `build.py`, `check.py` (writes `measure.json`) and `shots.py`, about a minute each.

## How it was made
- `mends.py` makes room in the source. It leads the epigastric arteries into the new ones, bends the top of the femoral arteries, draws in the end of the aorta, redraws the left common iliac vein clear of the spine, shifts eight more veins, presses in the sigmoid colon (up to 8.1 mm) and lowers the upper edge of both piriformis muscles (2 and 3 mm).
- `arteries.py` lays each vessel between landmarks and shifts it until its neighbors press on it least. `tree.py` makes the skins; small branches of another part are closed pieces, so that thinning keeps them whole.
- Lengths and widths come from 30 sources (`sources.json`). Where Gray (1918) and modern papers differ, the modern one was followed: obturator artery below its nerve, iliolumbar artery in front of it.
- The checks find no point in bone, main joins within 0.15 mm, and every passage asked for right on both sides.

## Uncertain, or not good enough
- **Thinning.** At the page's ceiling of 0.9 mm, the joins at the aorta, groins and epigastric arteries stray by up to 1.2 mm (4.4 before this round) and show small teeth: `shots/10`, upper row, made with the page's own steps on these vessels only.
- **Overlaps for want of room.** Left external iliac artery: lymph nodes 3.0 mm, deferent duct 3.0. Inferior gluteal arteries: sacrotuberous ligament 2.5 right, 2.2 left. Left superior gluteal artery: sacral nerves 2.3.
- **Price of the mended veins.** The left common iliac lost a tenth of its volume: an oval, 14.4 by 8.7 mm at its flattest, slightly uneven at the back of the fork, against the spine. New overlaps of up to 1.0 mm: three veins in lymph nodes, the right external iliac in the ileum. The left superior gluteal vein lies 2.2 mm in the sacral plexus (1.4 before). Two smaller left veins still press up to 2.8 mm into the sacrum and the last disk (4.5 before).
- The medial circumflex artery leaves the outer back side of the deep femoral artery, not the inner: the only gap between pectineus and psoas lies farther out.
- Lengths off the published ones: middle rectal artery 42 and 45 mm (mean 70), iliolumbar 46 and 50 to its fork (12; psoas, behind which it forks, lies farther off here).
- No published width was found for the umbilical, bladder, perineal and inferior rectal arteries and the trunk of the medial circumflex.
- A middle rectal artery is drawn on both sides, though many people have one or none.

## Left out
The last branches of the internal pudendal artery to the outer genitals (on purpose), and all finer branches.

## 2026-12-29, the last small faults
- FJ3656 and FJ3657 (superior rectal artery and vein) are held here now, made by `last-mends/leftovers/rectal.py`. They ended blunt; now each divides into two branches that run down the sides of the rectum and taper on its wall: artery 49 and 84 mm, vein 49 and 41 mm. That the artery does so opposite the third piece of the sacrum: Gray 1918. The length of the branches and the course of the vein beside them are chosen. In the rectum 4 mm², at most 0.7 mm. Second reader: the blunt end of each trunk still stood out beyond its fork and is cut off there now; the right branch of the vein, which looped under the artery, runs beside it, behind.
- The ring at the groin: the external iliac arteries `pelvis-vessels:left-iliac-arteries:3` and `right-iliac-arteries:9` now run on into the femoral arteries as one vessel (`TRUNKS` in `prepare.py`). They keep their ids. The number at the end counts the objects of the glb; if it changes, `prepare.py` stops with the name.
