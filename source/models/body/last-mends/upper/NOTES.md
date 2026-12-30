# last-mends/upper: repairs after the final audit of 2026-12-29

All scripts run from the project root and read the audited body kept in `tmp/audit`, so they can be run again. `kit.py` and `forks.py` are helpers.
- `joints.py --write`: coracohumeral and radial collateral ligaments -> joints-upper.glb
- `roots.py`: right carotid, internal and external jugulars -> head-vessels/reshaped.npz
- `glands.py --write`: submandibular glands and their lymph node -> head-mends and head-vessels
- `parotid.py --write`: left parotid -> organs/reshaped.npz
- `twig.py --write`, `pharynx.py --write`: artery twig at the shoulder, lower throat wall -> joints-upper/reshaped.npz
- `arm.py`: medial cutaneous nerve of the forearm beside the basilic vein -> `for-the-team.npz` here (keys `nerves:left-brachial-plexus`, `nerves:right-brachial-plexus`; vessel-mends holds them and has to take them over)
- `capsule.py`: after `joints.py --write`; presses the shoulder capsule 1 mm in where it showed through the coracohumeral band as a speck (then build joints-upper.glb again, see its first lines)
- `threads.py`: leads the fine branches of the forearm nerve (nerve-net/net.npz, web/body/threads.glb) to its new way

Joined on 2026-12-29: both for-the-team.npz files (upper, lower) are in vessel-mends/reshaped.npz; its state before is in `models/body/backup/2026-12-29-repairs/vessel-mends/`. build.py and simplify.mjs as they were before are in `.../join/`.

# Ligaments of arm, spine and head, one part each (later on 2026-12-29)

The shapes are in `models/body/joints-upper/` (what and how: its NOTES.md), the texts in `research/body/facts-new/ligaments-upper.json`. `bands_look.py` thins the new shapes as simplify.mjs does and draws them among their neighbors; `epmc.py` and `fulltext.py` fetched the sources. No key of any reshaped.npz changes, nothing new for `for-the-team.npz`.

**To do when it is joined**
- `models/body/simplify.mjs`, FINER: the lines `${s}-shoulder-ligaments` and `${s}-elbow-ligaments` go. New, for both sides: `${s}-ulnar-collateral-ligament`, `${s}-radial-collateral-ligament`, `${s}-annular-ligament` 0.199; `${s}-coracoclavicular-ligament`, `${s}-coracoacromial-ligament`, `${s}-coracohumeral-ligament`, `${s}-acromioclavicular-ligament`, `${s}-glenohumeral-capsule` 0.195; `${s}-alar-ligament`, `${s}-temporomandibular-ligament`, `${s}-sphenomandibular-ligament`, `${s}-stylomandibular-ligament` 0.08; `${s}-glenoid-labrum` 0.07. In the middle: `anterior-longitudinal-ligament`, `supraspinous-ligament` 0.182; `transverse-ligament-of-atlas` 0.08. (0.18 to 0.2 is what the lumps were thinned with; without these lines the pieces of a lump come out finer or coarser than before.)
- `models/body/prepare.py`, step of the thoracolumbar fascia (lines 419 and 424): `'spine-ligaments'` becomes `'anterior-longitudinal-ligament', 'supraspinous-ligament'`. Without it the step no longer sees the supraspinous ligament.
- `research/names/names.txt`: out go `spine-ligaments`, `shoulder-ligaments`, `elbow-ligaments`; in come
```
anterior-longitudinal-ligament | Anterior longitudinal ligament | ?ALL; ?ligaments of the spine
posterior-longitudinal-ligament | Posterior longitudinal ligament | ?PLL; ?ligaments of the spine
supraspinous-ligament | Supraspinous ligament | supraspinal ligament
ligamenta-flava | Ligamenta flava | yellow ligaments; ?ligamentum flavum
transverse-ligament-of-atlas | Transverse ligament of the atlas | ?cruciate ligament of the atlas
alar-ligament | Alar ligament | check ligament
coracoclavicular-ligament | Coracoclavicular ligament | ?conoid ligament; ?trapezoid ligament
coracoacromial-ligament | Coracoacromial ligament |
coracohumeral-ligament | Coracohumeral ligament |
acromioclavicular-ligament | Acromioclavicular ligament |
glenohumeral-capsule | Capsule of the ~ shoulder joint | ?glenohumeral ligaments; ?joint capsule of the shoulder
glenoid-labrum | Glenoid labrum |
subacromial-bursa | Subacromial bursa | ?subdeltoid bursa
ulnar-collateral-ligament | Ulnar collateral ligament of the ~ elbow | medial collateral ligament of the elbow; ?UCL
radial-collateral-ligament | Radial collateral ligament of the ~ elbow | ?lateral collateral ligament of the elbow; ?lateral ulnar collateral ligament
annular-ligament | Annular ligament of the ~ radius |
temporomandibular-ligament | Lateral temporomandibular ligament | lateral ligament of the jaw joint
sphenomandibular-ligament | Sphenomandibular ligament |
stylomandibular-ligament | Stylomandibular ligament |
```
- `research/body/facts/joints.json` and `parts-to-describe.json`: the texts of the three lumps give way to those in facts-new (`removed` there lists old and new).
- `tools/check_words.py`, lines 34, 97, 132, 133 and 136 name the old ids.
