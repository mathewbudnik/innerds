# Nerve net

The fine branches that carry the 60 modeled nerves on to the skin, into 280 muscles and to 34 organs, as lines (`web/_net/threads.glb`), and four new parts with a small body of their own (`nerve-net.glb`, `parts.json`): nerves of the heart, solar plexus, nerves of the bowel, nerves of the pelvis. Every line carries the id of the nerve it belongs to.

## Make it again

`python3 models/body/nerve-net/build.py` reads the nerves fresh, grows the net and packs it (about two minutes, longer when the machine is busy; the first time, when `cache/` is empty, four to eight). The same nerves give the same net. It stops when a row names a branch that is not there. If the nerves change, run it again: `check.py` says so when they have.

`python3 models/body/nerve-net/check.py` measures the result (`measure.json`); with `list` behind it, it names the places. `tap.py` taps on twigs and on solid parts and counts what opens. `words.py` writes `parts.json` and `sources.json`. `views.sh <prefix>` takes the pictures.

For the main page, `pack.py` without a name behind it writes the same lines to `web/body/threads.glb`; after that `models/body/build.sh` takes in the four new parts and names the file in the manifest.

`table.json` (from `table.py`) comes before everything: 44 rows for the skin, 144 for muscles, 39 for organs and the cords that lead to them, each with nerve, starting place and source. Nothing is drawn that has no row.

## How it grows

- **Skin.** The areas were read off Gray's plates of 1918 (Figs. 784, 811 to 814, 825, 826, 830, 831, 834) and laid on this body between the same marks: elbow and wrist creases, knee, ankle, ears, brow. The back branches follow Figs. 801 and 802, one band for each nerve, the rib nerves this body's own ribs, the branch to the scrotum the spermatic cord. A nerve gives twigs only inside its own area. First the branches drawn on the plates are laid under the skin, then ends are strewn and joined one by one to the branch that lets them go on forward without turning back.
- **Muscles.** One stem leaves the nerve upstream at a slant and parts into two to six twigs along the fibers, in the fleshy part, not in the tendon. Where a nerve runs along the muscle, more twigs leave it higher up. Muscles that lie across many nerves (between the ribs, belly wall, along the spine, diaphragm) get twigs straight from those nerves, piece by piece.
- **Organs.** Threads follow this body's arteries (heart, liver, spleen, pancreas, kidneys, bowel, testes) or airways (lungs) and end on or in the organ. Stomach, gullet and throat get theirs straight from the vagus nerves.
- **Finish.** Width grows with the number of ends beyond (0.2 mm across for a last twig, 2.5 mm at most, where a thread leaves its nerve). Lines are pushed out of bone, eyeballs, hollow organs and the wider blood vessels, kept under the skin and smoothed. Each begins on its nerve as the page draws it (the solid nerves cut corners that their middle lines go round), and the cords between two nerves end on the second one. From the tip of a new part a thread sets out the way the tip points.
- **Mark.** Threads to the organs and into the walls of the trunk, neck and spine carry `inner` in the file, so that a page can keep them back from afar.

## How closely the ends lie

Corniani and Saal (2020, Table 1) count touch fibers per square centimeter: 241 at the fingertips, 58 in the palm, 48 to 84 in the face, about 21 in the sole, 13 on the arm, 10 on the leg, 9 on the trunk. These ratios are kept; only the number is cut: one end stands for about 60 fibers. That puts the ends 26 mm apart on the trunk and 5 mm at the fingertips, which still reads on a phone. Measured: 25 and 6 mm.

## What is sourced

- Which nerve serves which skin, muscle and organ (Gray 1918 by page, and a newer source each; for the muscles the checked facts in `research/body/facts/`).
- Where the nerve enters: 30 rows (Gray, and papers on adductors, sartorius, latissimus dorsi, rhomboids, supraspinatus, popliteus, masseter, mylohyoid).
- Place, make and reach of the four new parts.
- That skin nerves run inside the fat under the skin and fork at small angles. The angle was measured on Gray's plates: 22 degrees in the middle of 75 forks. The net has 31.

## What is drawn by rule

- Every exact path, the number of twigs and their widths.
- Where the nerve enters the other muscles: 92 rows between a quarter and half way down the fleshy part, on the side of the nerve, since most muscles whose source gives a place have it in the upper half; 22 rows with twigs all along.
- Depth: ends 1 mm under the skin, stems up to 4.6 mm. No number was found in a source.
- Overlap of neighboring skin areas: 1.2 % of the length lies more than 3 mm over the border, 0.15 % more than 10 mm. No number was found in a source.
- The twigs to the temple are approximate: the branch through the cheekbone has no tube on the map, so they start on the maxillary nerve.
- Threads for organs keep to the arteries, as the books say; where a small artery is missing in this body they run straight to the organ.

## Left bare

- Their nerve is not on the map: outer eye muscle (abducens), muscles of the tongue (hypoglossal; the threads there carry feeling only), back third of the tongue and tonsils (glossopharyngeal), upper teeth and gums.
- Not in every body: the skin branch of the obturator nerve on the inner thigh. It was found in 6 of 25 legs (PubMed 41575060) and in 43 % of the sides looked at (39971389); 17 of 30 patients had no feeling from it (11812716). Its neighbors fill the place.
- Not drawn because they were not asked for, though Gray names their nerves: thyroid, thymus, ureters, urethra, salivary and tear glands, lower teeth. Each would need a row, a newer source and a few lines in `organs.py`.
- Not looked up: pituitary, bile ducts, lymph nodes, blood vessels, bones and joints. No nerve fact: the bands and tendons listed among the muscles, and the opposing muscle of the little toe.
- Organs of women: this body is a man's. What the same networks reach in a woman is told in the texts.

## Not good enough yet

- **Fog.** Seen whole, chest and belly show several layers through one another: 68 % of the upper belly is nerve yellow, 44 % of the thigh. A fainter far side does not clear this up. Keeping the `inner` threads back from afar does (37 %), but the page has to do it. The trial page `web/_net/far.html` shows how (`threads-far.js`, a copy of the kit's file with four places changed).
- **Taps.** A tap right on a twig opens its nerve in 53 % of cases (nine views, `tap.py`); 12 % open a solid part behind it, 16 % one before it, 19 % another nerve. On the trial page (`explorer-near.js`) it is 83 %, and 1 tap of 2,700 opened what lies behind. The price: a tap on a solid part opens that part in 76 % of cases, now always; else it opens a twig that lies before it.
- 0.03 % of the length lies in bone (77 mm of 246 m, by 1 mm or less for the most part), 19 mm in the bowel, 0.1 % in a wide blood vessel.
- Two small pieces of the back muscles have no thread, only one that passes close by.
- The top of the head looks almost empty. That is what the counts ask for.
- Real skin nerves lie in loops and join one another. Here every twig ends by itself.

## 2026-12-29
33 threads at the left elbow and 24 at the right were led along with the medial cutaneous nerve of the forearm (`last-mends/upper/threads.py`). The net was not grown again.
