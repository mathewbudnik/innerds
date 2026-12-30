"""The male reproductive organs and the way sperm takes, in the body of the whole-body map (BodyParts3D), with form and size put right by
published measurements (research/inside/male/look.md, which lists every source by the letters used below).

The shapes are made by shape.py in the system's python3 (testis.py, cord.py, prostate.py, penis.py, around.py; millimeters, body axes) and
the pictures by paint.py; make() runs both, for what is out of date, and hands the shapes on. Here stand the sizes with their sources and
what the page says and does."""
import os, subprocess
import numpy as np
from tissues import LOOK, TISSUE  # noqa: F401  (prepare.py takes TISSUE from here)

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES, RULES = [], []
SECTIONS = 'testis', 'cord', 'prostate', 'penis', 'around'
CREDIT = 'Modeled from published measurements. Places and courses of the organs, penis, pelvis and floor muscles after BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html); changed. Zones of the prostate: Browne, Kristen, and Heidi Schlehlein. 2024. "3D Reference Organ for Prostate, Male v1.2." https://doi.org/10.48539/HBM545.CTNV.442 HuBMAP CCF 3D Reference Object Library, CC BY 4.0. Made from the Visible Human Male, courtesy of the U.S. National Library of Medicine. Changed: fitted into a modeled gland, tinted.'

SIZE = {  # what is built: (mm unless it says otherwise, source)
    'left testis': ((45, 29, 24.5), 'NIS: longest axis 46, 36 to 55, shortest 26; G 1240: 30 front to back; EAA: left smaller than right'), 'right testis': ((46, 30, 25), 'the same'),
    'coat of the testis': (.45, 'NIS: 0.40 to 0.45 in young men'), 'lobules on a cut': ((15, 2), 'T 853, 854, by eye: lengthwise and across'), 'loose threads': (.35, 'NIS: real ones 0.18 to 0.20; drawn wider to be seen'),
    'bed of the net': ((25, 6, 5), 'P 1942: 25 to 30 long; T 853, by eye'), 'small ducts': (10, 'GOC: 6 to 15'),
    'epididymis': ((9, 4, 5), 'EAA: head 9.0, body 3.8, tail 4.8 thick'), 'sperm duct': (2.5, 'EAA 3.5, LIU 2.17, MID 1.9, P 1954: 2 to 3'), 'bore of the duct': (.55, 'LIU: 0.56'),
    'end part of the duct': ((36, 6.5, 5), 'ZHU: 36 long; P 1955: 7 to 10 wide; EAB: 4.4 thick'), 'ejaculatory duct': (20, 'G 1247: 20; P 1955: 18 to 20; EJA: 15'),
    'vesicle': ((46, 14, 9), 'EAB: 48.1 x 12.5'), 'tube in it': ((89, 5.2), 'G 1246, P 1956: 100 to 150 long; T 856, by eye: 6 wide'), 'walls between its rooms': (.6, 'T 857, by eye'),
    'bulbourethral gland': ((7, 6), 'P 1984: 5 to 8'), 'its duct': (25, 'G 1253'),
    'prostate': ((42, 26, 34), 'between EAB 45 x 26 x 42 at 35 years, G 1251: 40 x 20 x 30, and BER 20 g at 21 to 30: 19 mL'), 'zones, percent': ((70, 25, 5), 'MCN, SKL'),
    'urethra in the prostate': (25, 'M 1264: 25 to 30'), 'in the floor': (16, 'BOE: 10 to 17'), 'in the penis': (145, 'G 1235: 150'), 'mound': ((16, 3, 4), 'G 1234: 15 to 17 long, 3 high; knob 4 wide by eye'),
    'columns': ((22, 11), 'CHE: 8.5 each; T 868, by eye'), 'their length with legs': (158, 'P 1966: 150'), 'sheath': ((2.2, 1.2, .8), 'HSU: above, at the sides, beside the spongy body'), 'deep artery': (1.0, 'LUE: bore 0.5 at rest; its wall by eye'),
    'spongy body': ((13, 7), 'T 868 and filipoiu, by eye'), 'bulb, mL': (8.1, 'WAL'), 'glans': ((30, 24, 25), 'T 867: 29 wide, 24.5 long'),
    'cord': ((15, 12), 'P 1960'), 'twists of that artery': (1.35, 'by eye: times as long as straight, in the scrotum'), 'veins of the cord': ((11, 6, 3), 'HOP, WU, SHI, KAN: below the outer ring, in the canal; G 1240: at the inner ring'), 'artery of the testis': (1.1, 'SHI'),
    'wall of the bladder': (3.3, 'HAK'), 'sheet in the pubic arch, with its muscle': ((37, 5), 'its page: 40 deep, 4.7 thick'), 'muscles on the legs': (50, 'its page: 73; as long as the legs of the body map allow'),
}

from frame import AROUND, AXES, CORD, PENIS, PROSTATE, RIGHT_SIDE, TESTIS, place  # noqa: E402
STILL = [0, 0, 0]
LEFT_HALF = 'prostate-outer-zone', 'prostate-central-zone', 'prostate-transition-zone', 'prostate-front'
hinge_book, hinge_tail = place(np.array([2.7, 14.2, 0.])).round(2).tolist(), [12.7, -144.2, 676.5]      # the epididymis turns about the place where the sperm duct leaves its tail

PAGE = {
    'order': 16, 'title': 'Male reproductive organs', 'blurb': 'The way of the sperm, from the coiled tubes of the testis to the end of the urethra.',
    'camera': {'azimuth': 40, 'elevation': 6, 'fov': 24}, 'apartView': {'azimuth': 96, 'elevation': 2},
    'groups': [PENIS, PROSTATE, TESTIS, CORD, RIGHT_SIDE, AROUND], 'fade': [AROUND],
    'clears': {RIGHT_SIDE: CORD, CORD: TESTIS, TESTIS: PROSTATE, PROSTATE: PENIS},      # what has been shown makes room, so that every stop has its subject large
    'view': {AROUND: {'azimuth': 40, 'elevation': 6}, CORD: {'azimuth': 98, 'elevation': 2}, TESTIS: {'azimuth': 88, 'elevation': 2, 'on': ['left-testis', 'left-testis-cover', 'seminiferous-tubules', 'rete-testis', 'tubules-loose', 'tubules-threads', 'left-epididymis']},
             PROSTATE: {'azimuth': 120, 'elevation': 6, 'on': [*LEFT_HALF, *(f'{k}-left' for k in LEFT_HALF), 'left-seminal-vesicle', 'left-seminal-vesicle-half', 'right-seminal-vesicle', 'bulbourethral-glands']}, PENIS: {'azimuth': 45, 'elevation': 0}},
    'context': .12,
    # five names fit on a phone: at every stop those of its own subject come first, for the subjects before it are gone by then
    'label': ['seminiferous-tubules', 'rete-testis', 'left-testis-cover', 'left-epididymis', 'prostate-front-left', 'left-testicular-artery', 'left-sperm-duct', 'left-cremaster', 'left-testicular-veins-front', 'left-ejaculatory-duct', 'bulbourethral-glands', 'left-seminal-vesicle', 'prostate-outer-zone', 'prostate-central-zone', 'urethra',
              'prostate-transition-zone', 'right-seminal-vesicle', 'left-sperm-duct-end', 'bladder', 'deep-arteries', 'glans', 'corpus-spongiosum', 'corpora-cavernosa', 'penile-vessels', 'penile-nerves', 'pelvis'],
    'explode': {
        RIGHT_SIDE: STILL,
        CORD: STILL, 'left-cremaster': [12, 24, 47], 'left-cremaster-inner': [12, -27, 47], 'left-testicular-veins-front': [-2, -15, 0],
        TESTIS: STILL, 'left-testis-cover': STILL, 'left-epididymis': STILL, 'tubules-loose': [12, 62, 34], 'tubules-threads': [8, 65, -1],
        PROSTATE: STILL, **{f'{k}-left': [0, -12, 3] for k in (*LEFT_HALF, 'urethra')}, 'prostate-nerves-left': [0, 22, 0], 'left-seminal-vesicle-half': [0, -12, 5],
        PENIS: STILL, 'penile-vessels': [0, -14, 34], 'penile-nerves': [0, -14, 34], 'corpora-cavernosa-front': [-10, -12, -14], 'corpus-spongiosum': [0, 6, -26], 'glans': [0, 6, -26]},
    'turn': {'left-testis-cover': [AXES[2].round(5).tolist(), 172, hinge_book], 'left-epididymis': [[1, 0, 0], -120, hinge_tail],
             **{k: [[0, 0, 1], 180, [0, -97, 802]] for k in (*(f'{k}-left' for k in (*LEFT_HALF, 'urethra')), 'left-seminal-vesicle-half')}},
    'status': {'all': 'reconstruction', **{k: 'approximate' for k in ('pelvic-floor', 'perineal-membrane')},
               **{k: 'schematic' for k in ('seminiferous-tubules', 'tubules-loose', 'tubules-threads', 'rete-testis', 'left-testis-sac', 'right-testis-sac', 'left-testicular-artery', 'right-testicular-artery', 'left-testicular-veins', 'left-testicular-veins-front',
                                           'right-testicular-veins', 'left-cremaster', 'left-cremaster-inner', 'right-cremaster', 'prostate-nerves', 'prostate-nerves-left', 'penile-vessels', 'penile-nerves')}},      # drawn by rule
    # where a number on a sheet does not fit the shape beside it, its sheet says why
    'note': {**{k: 'The two are 4.5 cm (left) and 4.6 cm (right) long here, averages from scans of healthy young men. How they are tilted, and how much lower the left one hangs, is approximate.' for k in ('left-testis-cover', 'left-testis', 'right-testis')},
             **{k: 'Real tubes are about 0.2 mm wide: packed ones are a painted pattern here, the loose threads are drawn 0.35 mm wide and much shorter than life. About 30 compartments are shown for the 250 or so of a real testis.' for k in ('seminiferous-tubules', 'tubules-loose', 'tubules-threads')},
             **{k: 'About 30 cm long here, measured along its course in this body. Its coiled start is not pulled out.' for k in ('left-sperm-duct', 'right-sperm-duct')},
             **{k: 'The whole duct is about 30 cm long here. This piece is only its end behind the bladder, not the whole stretch in the pelvis.' for k in ('left-sperm-duct-end', 'right-sperm-duct-end')},
             **{k: '18 cm long here, within the measured range but below the average, with 2.5 cm of it in the prostate. Its walls touch at rest; it is drawn a little open.' for k in ('urethra', 'urethra-left')},
             'urethra-penis': 'The whole urethra is 18 cm long here, within the measured range but below the average. Its walls touch at rest; it is drawn a little open.',
             **{k: 'Drawn as one clear skin that stands for both walls and the film of fluid between them.' for k in ('left-testis-sac', 'right-testis-sac')},
             **{k: 'The folds and chambers of the tube are drawn by rule. Pulled out straight it would be about 9 cm long.' for k in ('left-seminal-vesicle', 'left-seminal-vesicle-half', 'right-seminal-vesicle')},
             **{k: ('' if 'outer' in k else '') + 'Its tint is a code. On a real slice the zones look almost alike.' for k in (*LEFT_HALF, *(f'{k}-left' for k in LEFT_HALF)) if 'front' not in k},
             **{k: 'What shows above it from the front is the top of the gland, where the bladder sits. The pubic symphysis stands 1.6 cm in front of it here, as the bones of the whole-body map lie.' for k in ('prostate-front', 'prostate-front-left')},
             **{k: 'Drawn as a neat bundle, with fewer strands than in life, each about twice as thick as a real one.' for k in ('prostate-nerves', 'prostate-nerves-left')},
             **{k: 'The sheath is about 2 mm thick only on top here. It is 1.2 mm at the sides and thinner still below, as measurements found.' for k in ('corpora-cavernosa', 'corpora-cavernosa-front')},
             'rete-testis': 'The course of the net is drawn by rule. Ten efferent ductules are shown, cut off where they enter the epididymis, and only about 30 of the many straight tubules.',
             'penile-nerves': 'One main branch and six strands stand for each nerve and its many fine ones. Two of the six run into the glans; the others end where they would enter the skin, which is left out.',
             'penile-vessels': 'Their branches to the skin are left out along with the skin. The great vein on top opens into a net of veins on the front of the prostate; four branches stand for that net.',
             'deep-arteries': 'This part is only the two deep arteries. The others and the vein are a part of their own, called Dorsal arteries and vein of the penis.',
             'bladder': 'Shown nearly empty: it holds about 55 mL here.', 'pelvis': 'Only the front of the ring is shown, without the sacrum and the coccyx.',
             'rectum': 'Only the stretch behind the prostate and the bladder is shown.', 'pelvic-floor': 'Only its inner part is shown: the two bands that run from the pubic bones close along both sides of the prostate, cut off before they meet behind the rectum.',
             'root-muscles': 'The two ischiocavernosus muscles are 5 cm long here, as the crura of the penis in this body are short.'},
    # they share a text; with "left-" before it the kit keeps the name a part has here, so that no name stands on the model twice
    'same': {**{k: f'left-{k}' for k in LEFT_HALF}, 'left-testis-cover': 'left-testis', 'tubules-loose': 'left-seminiferous-tubules', 'tubules-threads': 'left-seminiferous-tubules', 'left-testicular-veins-front': 'left-testicular-veins', 'left-cremaster-inner': 'left-cremaster', 'left-seminal-vesicle-half': 'left-seminal-vesicle',
             **{f'{k}-left': f'left-{k}' for k in (*LEFT_HALF, 'urethra', 'prostate-nerves')}, 'corpora-cavernosa-front': 'left-corpora-cavernosa'},
    'chips': {
        'Testes': {'parts': ['left-testis', 'left-testis-cover', 'right-testis', 'seminiferous-tubules', 'tubules-loose', 'tubules-threads', 'rete-testis', 'left-epididymis', 'right-epididymis', 'left-testis-sac', 'right-testis-sac', 'left-cremaster', 'left-cremaster-inner', 'right-cremaster'],
                   'view': {'azimuth': 70, 'elevation': 4}, 'detail': 'Where sperm form'},
        'Way of the sperm': {'parts': ['left-testis', 'left-testis-cover', 'right-testis', 'seminiferous-tubules', 'tubules-loose', 'tubules-threads', 'rete-testis', 'left-epididymis', 'right-epididymis', 'left-sperm-duct', 'right-sperm-duct', 'left-sperm-duct-end', 'right-sperm-duct-end', 'left-ejaculatory-duct', 'right-ejaculatory-duct', 'urethra', 'urethra-left', 'urethra-penis'],
                             'view': {'azimuth': 40, 'elevation': 6}, 'detail': 'From start to end'},
        'Prostate and glands': {'parts': [*LEFT_HALF, *(f'{k}-left' for k in LEFT_HALF), 'left-seminal-vesicle', 'left-seminal-vesicle-half', 'right-seminal-vesicle', 'bulbourethral-glands', 'left-sperm-duct-end', 'right-sperm-duct-end', 'left-ejaculatory-duct', 'right-ejaculatory-duct', 'urethra', 'urethra-left'],
                                'view': {'azimuth': 120, 'elevation': 8}, 'detail': 'Add fluid'},
        'Penis': {'parts': ['corpora-cavernosa', 'corpora-cavernosa-front', 'corpus-spongiosum', 'glans', 'urethra-penis', 'deep-arteries', 'penile-vessels', 'penile-nerves'], 'view': {'azimuth': -62, 'elevation': 0}, 'detail': 'Inner bodies, at rest'},
        'Vessels and nerves': {'parts': ['left-testicular-artery', 'right-testicular-artery', 'left-testicular-veins', 'left-testicular-veins-front', 'right-testicular-veins', 'penile-vessels', 'deep-arteries', 'penile-nerves', 'prostate-nerves', 'prostate-nerves-left'], 'view': {'azimuth': 40, 'elevation': 8}, 'detail': 'By color'},
        'Neighbors': {'parts': [AROUND], 'view': {'azimuth': 40, 'elevation': 8}, 'detail': 'What lies around'}},
    'tissue': LOOK,
    'notes': [
        'These are the organs as an anatomist lays them open. The skin of the penis and the scrotum is left out, and so are fat, the thin coverings of the spermatic cord and a small knob that most testes carry at the upper end, the appendix of the testis. The penis is at rest and shown as its inner bodies.',
        'Taken apart, every stop keeps only what is still to come, so that its subject can be large: the right side clears away first, then the left cord, the left testis and the prostate. Slide back and they return.',
        'The organs lie as in the whole-body map, but their form and size follow averages measured on healthy men, not the one man that map was made from: the testes were rebuilt at full volume, the bladder raised by about 19 mm, the prostate made anew, the front wall of the rectum moved up to it.',
        'How far the left testis hangs lower (10 mm here) and how the testes are tilted is approximate. That the left one hangs lower is known; no source gives a number.',
        'Colors that are a code: arteries red, veins blue and nerves yellow, as in the whole-body map. The veins of the cord look slate gray in life. The four tints of the cut prostate are a code too: on a real slice its zones look almost alike.',
        'The tubules of the testis are about 0.2 mm wide. Packed ones are a painted pattern; the loose threads are drawn 0.35 mm wide so that they can be seen, and far shorter than real ones.',
        'The urethra is 18 cm long here. That is within the measured range of 16.5 to 28 cm but below the average on its sheet, and 2.5 cm of it lie in the prostate. The ductus deferens is about 30 cm long as it lies here, its coiled start not pulled out, which is why it is shorter than the 38 cm on its sheet.',
        'Drawn by rule, not copied from one person: the lobules and their tubules, the rete testis, the course and the links of single veins, the twists of the artery, the course of nerves and muscle loops, the fine vessels on the tunica albuginea, the folds and chambers of the seminal vesicles, the gland lobes on the cut prostate and the holes on the cut erectile bodies.',
        'The pelvis, the rectum and the levator ani are cut off all round, and the bladder is nearly empty. All of these are pale so that the organs behind them can be seen.'],
}


def make(add):
    clean = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}      # Blender's own python is not the system's
    for script in ('shape.py', 'paint.py'):
        subprocess.run(['python3', f'{HERE}/{script}'], check=True, env=clean)
    for section in SECTIONS:
        got, shapes = np.load(f'{HERE}/tmp/{section}.npz'), {}
        for key in got.files:
            i, k = key.split(':')
            shapes.setdefault(int(i), {})[k] = got[key]
        for _, s in sorted(shapes.items()):
            add(*(str(s[k]) for k in ('part', 'name', 'group', 'tissue')), s['v'].astype(float) / 1000, s['f'], s.get('second'), s.get('fibre'), s.get('uv'), s.get('n'))
