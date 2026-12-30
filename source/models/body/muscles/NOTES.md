# Muscles

41 parts in `muscles.glb`: 33,932 triangles, plus 8,720 (left) and 8,712 (right) for the two divided originals. In the colour attribute, red runs from 0 (flesh) to 1 (tendon or fascia).

**Hide FJ1452 and FJ1452M.** The external oblique and rectus abdominis parts here replace them. The original "external oblique" is a closed shell that also covers the rectus, so a rectus under it would never be seen. It is cut along the linea semilunaris: the outer part stays external oblique, the inner part became a 10 mm thick rectus with the sculpted bellies and furrows and three tendinous bands on its front.

**How it was made.** Run `build.py` (it uses `kit.py` and `thin.mjs`), then `check.py`, with `tools/blender-run.sh -P`. Fibres run between the published attachments. Each sheet is seated on what lies beneath it and thickened as far as its neighbours and the skin allow. Each side is fitted to its own bones, which are not mirror images.

**Checks** (`measure.json`). Every mesh is closed and none crosses itself. Nothing lies deeper than 0.8 mm in bone, or outside the skin (closest 0.5 mm, frontal bellies and eye rings). The skin is a shell 2 mm thick; a third of the eye rings, 14 to 20% of temporalis (by points or by area) and a tenth of depressor anguli oris and the frontal bellies lie inside it.

**Keep `--tint 0.12` in `../build.sh`.** Without it `simplify.mjs` folds the thin edges of these sheets into their visible faces, as dark patches; the hidden lower edge of each sheet is tinted 0.15 off for this purpose. Tried on this file: 34,806 triangles left, nothing through the skin (closest 0.25 mm), at most 0.83 mm in bone, belly sheets in order.

**Not the published size** (published value in brackets)
- Internal oblique 7 mm thick at the flank and 3 to 4 further forward (8.5), transversus 3 and 1 (about 4), external oblique 3.5 to 4 (5.5), latissimus dorsi 9 (13). Quadratus lumborum starts 34 mm wide at the iliac crest (about 50).
- Lateral pterygoid 4 cm³ (10), medial 5 (9). Masseter up to 17 mm thick (10 to 12 at rest).
- Frontal belly 0.6 mm thick (0.35). Levator labii superioris 40 mm long (25), zygomaticus major 50 (42).

**Overlaps**
- Transversus and internal oblique with colon and small bowel, 5.5 and 4 mm: the original bowel lies against the belly wall.
- Top of rectus with pectoralis major, 6 mm: the original pectoralis lies directly on the ribs. External oblique with the edge of pectoralis and the left iliac vessels, 4 mm. Temporalis with the ear, 4 mm.
- **To do in `../nerves/`** (file of 24 December, 01:59): the facial nerve runs up to 6 mm inside the masseter and belongs on its outer face. The trigeminal nerve runs 5 mm inside the medial pterygoid, intercostal and lumbar branches up to 5 mm inside the belly muscles.
- `../organs/` (file of 24 December, 01:48): the parotid gland overlaps the masseter by 2 mm. Its `build.py` steers round this piece, so it has to run after it.

**Also approximate.** This body has no cartilages for ribs 8 to 10, so the deep belly sheets span between rib tips. Zygomaticus major starts a little higher than published.

**Left out.** Front of the rectus sheath, arcuate line, rib slips of latissimus, deeper layers of the back fascia, temporal fascia, the layers of orbicularis oris. Neither this piece nor the original body has risorius, depressor labii inferioris, levator anguli oris, levator labii superioris alaeque nasi, nasalis, procerus or corrugator.

**Sources.** StatPearls and the papers were read through Europe PMC and Gray through archive.org, as NCBI and Bartleby showed bot checks. Many papers were open only as abstracts; `sources.json` marks them. `tmp/` is scratch.
