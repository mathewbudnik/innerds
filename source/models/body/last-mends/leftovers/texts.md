# Three texts to set right

Written on 29 December 2026 for whoever joins the pieces. Nothing below has been changed in its place yet: the files belong to others.
Run `python3 tools/check_facts.py` afterwards.

## 1. Superior vena cava under Respiratory: "Both are shown with it"

- Where: `research/body/facts/vessels.json`, part `superior-vena-cava`, last sentence of `summary`. That sentence is right under Circulatory. `models/body/make_manifest.py` copies the summary to `vena-cava-of-the-chest` (Respiratory), where only a short tube without either vein stands.
- Leave the facts file as it is. In `models/body/make_manifest.py`, straight after the line `entry.update(summary=f['summary'], sources=f.get('sources', []))`, in the same block:

  ```python
        if copy == 'vena-cava-of-the-chest':  # the two side veins are not drawn there
            entry['summary'] = entry['summary'].replace(' Both are shown with it.', '')
  ```

- The text then reads: "Blood from the head, neck, arms and chest comes back to the heart through this vein. It forms just right of the sternum, where the two brachiocephalic veins, one from each side of the neck, join."
- Source: as before, V139, V58 and V138. The note "Only its end at the heart is shown here. All of it stands under Circulatory." already says the rest.

## 2. Veins of the shoulder: where the suprascapular vein drains

- Where: `research/body/facts/vessels.json`, part `shoulder-veins`, second fact (`Exception`); shown for `left-shoulder-veins` and `right-shoulder-veins`.
- Now: "The suprascapular vein drains to the external jugular vein in the neck" (V99). In this body the vein (FJ2250, FJ2302) runs into the subclavian vein: 0.1 to 0.4 mm from it, more than 6 mm from the external jugular vein.
- New second fact, in place of the old one (the format allows one source for a fact, and only the new one carries the share):

  ```json
  {"label": "Exception", "value": "In about half of necks, the suprascapular vein drains to the external jugular vein", "source": "V180"}
  ```

- New entry in `sources` of the same file (take another number if V180 is in use by then; V99 stays in the part's list, for the summary):

  ```json
  {"id": "V180", "title": "Contribution to the study of the tributaries and the termination of the external jugular vein (Surgical and Radiologic Anatomy, 1994; abstract)", "url": "https://pubmed.ncbi.nlm.nih.gov/7940081/", "licence": "Copyrighted abstract; read for facts only", "credit": "B Deslaugiers, P Vaysse, J M Combes and others", "accessed": "2026-12-29"}
  ```

- New line in `DIFFERS` of `models/body/make_manifest.py` (it becomes the row "In this body", source A1):

  ```python
  'shoulder-veins': 'The suprascapular vein ends in the subclavian vein'
  ```

- Sources, all opened on 29 December 2026:
  - The study itself, Deslaugiers and others 1994 (abstract, kept in `research/_sources-cache/leftovers-second-reader-2026-12-29/`): 100 external jugular veins in 50 cadavers; the suprascapular vein joined 47 of them.
  - "Anatomical Variations of the External Jugular Vein: A Pictorial and Critical Review", M. C. Rusu and others, Medicina 2023, 59(3), 622, https://pmc.ncbi.nlm.nih.gov/articles/PMC10052824/ (CC BY 4.0), passes the same 47 % on.
  - V99, Gray 1918, page 647: near its end the external jugular vein takes up the transverse scapular vein, the older name of the suprascapular vein. It gives no share.
- The word "variant" is left out on purpose: no source opened here says how often the vein ends in the subclavian vein. That it does so in this body was measured (0.1 mm apart on both sides).

## 3. Subtitle of the Skeletal system: "Bones and teeth"

- Where: `models/body/parts.py`, `SYSTEMS`, line `'skeletal': ('Skeleton', 'Bones and teeth', [])`. From there it goes to `detail` in `web/body/manifest.json`.
- New: `'Bones, joints and teeth'`.
- Source: the body itself. In `web/body/manifest.json` the system also holds cartilage, discs, menisci, joint capsules and ligaments.
