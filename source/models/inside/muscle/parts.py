"""The muscle page: what the kit is given (models/inside/prepare.py), and what the page says about it (models/inside/make_manifest.py).
The shapes are made beforehand by make.sh in this folder: belly.py and whole.py (the muscle, life size), bundle.py, fiber.py, rods.py, sarcomere.py (four enlarged steps), steps.py (puts those four and their small origins together), paint.py (pictures)."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = f'{HERE}/tmp'
SOURCES, RULES = [], []
CREDIT = 'Bellies, tendon paths and bones after BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html); the ends rebuilt, painted. Everything else modeled for this page.'
SHAPE = json.load(open(f'{HERE}/shape.json'))                                # hinges, written by whole.py
AZ = np.radians(37)                                                         # the way one looks at the steps
RIGHT, NEAR = np.array([np.cos(AZ), np.sin(AZ), 0]), np.array([np.sin(AZ), -np.cos(AZ), 0])
MIDDLE = np.array([-13., 41, 1160])                                         # where every enlarged piece has its middle: 90 mm of air between it and the muscle
FRAME = np.stack([RIGHT, -NEAR, [0, 0, 1.]])                                # a step's own axes: across the picture, away, up
place = lambda v: np.asarray(v) @ FRAME + MIDDLE
there = lambda v: (np.asarray(v) - MIDDLE) @ FRAME.T
SLIDE, FOOT, LEFT = 28.27, 47.94, .4669                                      # how far a Z disc moves in, where a spring is fixed to its thick filament, what is left of its length (sarcomere.py)

WORKING, WORK, RESTING, SARCOMERE, RODS, FIBER, BIG, BUNDLE, HEADS, AROUND = GROUPS = ['Heads at work', 'At work', 'Heads at rest', 'One sarcomere', 'Myofibrils', 'One fiber', 'The bundle, enlarged', 'One bundle', 'The two heads', 'Around it']
NAME = {'short-head-upper': 'Short head, upper piece', 'short-head-foot': 'Short head, lower end', 'muscle-sheath-inner': 'Sheath, inner flap', 'heads-rest': 'Heads of the thick filaments, at rest', 'heads-work': 'Heads of the thick filaments, at work',
        'thin-filaments-lower': 'Thin filaments, lower half', 'z-discs-lower': 'Lower Z disc', 'titin-upper': 'Titin, upper springs', 'titin-lower': 'Titin, lower springs',
        'fascicles-copy': 'The bundle, small', 'fiber-copy': 'The fiber, small', 'myofibrils-copy': 'The myofibrils, small'}
SAME = {'short-head-upper': 'short-head', 'short-head-foot': 'short-head', 'muscle-sheath-inner': 'muscle-sheath', 'thin-filaments-lower': 'thin-filaments', 'z-discs-lower': 'z-discs',
        'titin-upper': 'titin', 'titin-lower': 'titin', 'fascicles-copy': 'fascicles', 'fiber-copy': 'fiber', 'myofibrils-copy': 'myofibrils'}

# Sizes: in the model | measured | source. mm, unless it says otherwise. C numbers are those of research/inside/muscle.json, S numbers those of MEASURED below.
#   short head at its top       24.5 x 6.5             | 24.3 (6.7) x 5.8 (1.1)          | C2
#   its front sheet             117 long               | 117 (11)                     | C2; drawn as a skin on the flesh, its thickness shows nowhere
#   long tendon                 6.6 wide at the joint, 6.0 x 4.3 lower, about 120 long | 6.6, 5.1 to 5.3, 98.5 long | C10; its path is that of BodyParts3D
#   elbow tendon                8.1 x 3.0, free of flesh for 66 (strand of the short head), 58 (of the long head) | 8.4 (1.9) x 2.7 (0.7); 65 (44 to 87) on MRI, 92 after death | C14, C16, C15
#   sheet inside the muscle     22 wide, 0.75 thick    | 39.6 (10) x 0.75 (0.24)         | C14; shown only where the heads touch
#   side sheet                  50 long, 10 to 23 wide, 0.85 to 0.5 thick | 45 to 62, 5 to 26, 0.85 (0.28) | C18, C14
#   the cut at z 1165           607 + 757 mm2          | 1,080 (220) untrained men, 1,840 (270) trained | C34; the shapes of BodyParts3D
#   bundles on the cut          0.7 to 1.9, half of them 1.1 to 1.6 | 1 to 2     | C24
#   seams between them          0.05 to 0.15           | 0.0075 round bundles, 0.032 the thick ones | S2; drawn wider
#   branches of the nerve       at z 1223 and 1173     | 37% and 56% of the way down     | C21
#   artery of the muscle        enters at z 1150       | 193 below the top of the shoulder | S7
# x 190: the bundle 227 wide = 1.19 | 1 to 2 | C24;  fibers 13 to 23 = 68 to 121 um, middle 91 | 87 | C34;  sleeve 1.4 = 7.5 um | 7.5 um | S2
#        spindle 30 wide = 0.16 | 0.08 to 0.2 | S1;  ten thin fibers in it | 8 to 20 | C31;  capillaries 2.4 thick = 12 um | about 6 um with their walls | C28; drawn wider
# x 2,300: the fiber 199 wide = 87 um | 87 um | C34;  15 nuclei on 0.1 mm | 154 per mm | C38;  end plate: four patches of 17 to 18 = 7.5 um, 84 = 36 um across in all | 3.9 of about 8 um, 36 um | C40;  236 rods of 12 = 5.2 um, each for 30 to 37 myofibrils
# x 38,000: a myofibril 38.7 wide = 1.0 um | 0.98 um | C34;  sarcomere 136 = 3.58 um | 3.58 um | C8;  dark band 63 = 1.66 um | 1.66 um | C51;  Z line 3.6 = 95 nm | 95 nm | C58;  M line 3.4 = 89 nm | 89 nm | C58
#        tubules 5.2 x 3.5 = 137 x 92 nm | 132 x 38 nm (rat) | C47; drawn thicker;  mitochondria 8.6 thick = 0.23 um, 15 to 39 long = 0.4 to 1.0 um | 0.15 to 0.25 and 0.3 to 0.6 um | S5, by eye
# x 58,000 along, 580,000 across: Z disc to Z disc 207.6 = 3.58 um at rest, 151.1 = 2.60 um at work | 3.58; 2.60 is twice the length of a thin filament | C8, C51
#        thick filament 96.3 = 1.66 um | 1.66 um | C51;  thin 75.4 = 1.30 um | 1.30 um | C51;  bare middle 9.4 = 0.16 um | 0.154 um | S3;  thick to thick 24.6 = 42.4 nm | 42.4 (2.5) nm | C34
#        108 heads on each thick filament | 588 | C52;  6 threads of titin on each half of the middle filament | 6 | C61
MEASURED = [
    ('A Text-Book of Histology, Including Microscopic Technic (1904), page 175: muscle spindles', 'https://archive.org/details/textbookofhistol00bh', 'Böhm, Davidoff, Huber, 1904'),
    ('Intramuscular connective tissue differences in spastic and control muscle: a mechanical and histological study (PLoS ONE, 2014)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4076209/', 'de Bruin M, Smeulders MJ, Kreulen M, Huijing PA, Jaspers RT'),
    ('The Axial Alignment of Titin on the Muscle Thick Filament Supports Its Role as a Molecular Ruler (Journal of Molecular Biology, 2020)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC7427331/', 'Bennett P, Rees M, Gautel M'),
    ('Procedures for obtaining muscle physiology parameters during a gracilis free-functioning muscle transfer (Scientific Reports, 2022): the color of fresh muscle in Fig. 17', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC9005531/', 'Persad LS, Ates F, Evertz LQ, Litchy WJ, Lieber RL, Kaufman KR, Shin AY'),
    ('Human skeletal muscle tissue 3, electron picture (Wikimedia Commons)', 'https://commons.wikimedia.org/wiki/File:Human_skeletal_muscle_tissue_3_-_TEM.jpg', 'Louisa Howard, Dartmouth Electron Microscope Facility, public domain'),
    ('Human skeletal muscle plasmalemma alters its structure to change its Ca2+-handling following heavy-load resistance exercise (Nature Communications, 2017): the net of tubules in Fig. 1', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5316829/', 'Cully TR, Murphy RM, Roberts L, Raastad T, Fassett RG, Coombes JS, Jayasinghe I, Launikonis BS'),
    ('Surgical outcomes following nerve transfers in upper brachial plexus injuries (Indian Journal of Plastic Surgery, 2009)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC2845356/', 'Bhandari PS, Sadhotra LP, Bhargava P, Bath AS'),
    ("Cunningham's Manual of Practical Anatomy (1920), pages 99 to 107: the front of the arm", 'https://archive.org/details/cunninghamsmanua01cunnrich', 'Cunningham DJ, 1920'),
]
X190, X2300, X38000, X58000 = 'Enlarged 190 times.', 'Enlarged 2,300 times.', 'Enlarged 38,000 times.', 'Enlarged 58,000 times along the filaments and 580,000 times across, so everything looks ten times too thick for its length.'
NOTE = {
    'muscle-sheath': "The clear film around the muscle. Drawn 0.3 mm thick; we found no measurement for the biceps. Its fine vessels are drawn by rule. Above and below it thins out on the flesh here; in life it runs on, down into the tendon and up to the bone (C1, C2). It is left open at the back, where nerve and vessels go in.",
    'short-head': 'Cut in two here so that you can look inside; in life it is one piece. The pale seams between the fascicles are drawn three to seven times wider than they are. The 24 mm at its top were measured 2 cm below the tip of the bone, with the muscle pressed flat (C2). Nearer the bone it is drawn narrower, as wide as the tip it sits on.',
    'long-head-tendon': 'About 12 cm long here: its path over the bones is that of the man the body map shows.',
    'elbow-tendon': 'Two lengths have been measured: 6.5 cm on scans of 106 living elbows (C16), 9.2 cm in 11 elbows after death (C15). Drawn here it is free of muscle for about 6.6 cm, which fits the shorter figure; above that it goes on as a sheet inside the muscle. In most people the two strands merge before they reach the bone (C16). Here they stay apart, so that you can follow each one: the one from the long head ends higher, the one from the short head lower. The sheet inside the muscle shows only where the two heads touch, so it looks narrower than it is.',
    'side-sheet': 'Drawn by rule at a middling size, 5 cm long. It ends in threads here because the fascia of the forearm, into which it runs, is left out.',
    'muscle-nerve': 'Its width is drawn by eye, and its yellow is a code: in a living arm it is pinkish. Above and below it is cut off here. In life it comes through the muscle beside the short head and runs on into the forearm.',
    'muscle-vessels': "Only the main artery of the muscle is drawn. The wide vessels are the brachial artery and its two veins, cut off at the armpit and the elbow; the artery follows the scan, the veins are laid beside it. All widths are by eye.",
    'fascicles': f'{X190} In life this fascicle is 1.2 mm wide. The fascicles on the cut face are life size. One of them is lighter: that is the one enlarged.',
    'muscle-capillaries': f'{X190} Drawn about twice as thick as they are. Red fading into blue is a code for the way the blood runs.',
    'muscle-spindle': f'{X190} In life it is about 0.16 mm wide. Its capsule is opened to show the thin fibers, and its ends are cut off.',
    'fiber': f'{X2300} In life it is 0.087 mm wide. Its membrane is drawn far thicker than it is. Each striped rod stands for 30 to 40 myofibrils. The colors are a code.',
    'fiber-nuclei': f'{X2300} The violet is a code. The membrane is turned down so that you can see them.',
    'motor-end-plate': f'{X2300} Size and shape are those measured in muscles of the leg.',
    'myofibrils': f'{X38000} Seven of the thousands in a fiber, two sarcomeres tall. The colors are a code; the pattern follows an electron picture (S5).',
    'calcium-store': f'{X38000} Taken off one myofibril in front and slipped halfway down another. Green is a code.',
    'transverse-tubules': f'{X38000} Drawn a little more than twice as thick as measured. They have the color of the membrane because they are part of it.',
    'mitochondria': f'{X38000} Rust is a code. In life they branch more.',
    'thick-filaments': X58000,
    'heads-rest': f'{X58000} The small heads that stand out from the thick filaments. At rest, as here, they lie back along their filament and hold on to nothing. Only 108 of the nearly 600 are drawn.',
    'heads-work': f'{X58000} The same heads in a pull: they reach across and hold on to the thin filaments. On the page they fade in where the resting ones fade out; in life each head swings over. Only 108 of the nearly 600 are drawn, and all of them hold on; in a real pull only some do at a time.',
    'thin-filaments': f'{X58000} They have fewer beads and turns than in life.',
    'z-discs': f'{X58000} Ivory is a code. On the myofibrils the same discs are the dark lines in the light bands.',
    'm-line': f'{X58000} Violet is a code.',
    'titin-upper': f'{X58000} Drawn thicker than it is. The filament in the middle has all six threads on each half, the others have one.',
    'arm-bones': 'Shown only in part: the outer third of the scapula, the humerus, and the upper halves of the radius and the ulna. They stand around as thin glass, and as bone when you choose Whole muscle.',
    'fascicles-copy': 'A small copy of the fascicle, to show where the fiber beside it comes from.',
    'fiber-copy': 'A small copy of the fiber, to show where the myofibrils beside it come from.',
    'myofibrils-copy': 'A small copy of the myofibrils, to show where the sarcomere beside it comes from. Its thin lines end where the upper Z disc stands at rest, so that you can see how far it moves.',
}
NOTE.update({pid: NOTE[of] for pid, of in SAME.items() if pid not in NOTE and of in NOTE} | {k: NOTE['titin-upper'] for k in ('titin', 'titin-lower')})


CARRIER = 'myofibrils-copy'                                                 # what the upper piece of the short head, its sheet and the inner flap ride on. The viewer hides what rides on a chosen part, so they must not ride on the short head itself;
                                                                            # this one swings along with it, out of sight, and is therefore stored turned back by as much: at its own stop it stands where it belongs


def turned_back(v, hinge=(0, 0, 0)):
    axis, degrees, _ = SHAPE['swing']
    a, k, d = -np.radians(degrees), np.array(axis, float), v - np.array(hinge)
    return np.array(hinge) + d * np.cos(a) + np.cross(k, d) * np.sin(a) + np.outer(d @ k, k) * (1 - np.cos(a))


def make(add):
    for name, at in (('whole', lambda v: v), ('steps', place)):
        z, meta = np.load(f'{TMP}/{name}.npz'), json.load(open(f'{TMP}/{name}.json'))
        turn = (lambda w: w) if name == 'whole' else (lambda w: w @ FRAME)
        for i, m in enumerate(meta):
            a = {k: z[f'{i}|{k}'].astype(float) for k in ('v', 'second', 'fibre', 'uv', 'normal') if f'{i}|{k}' in z}
            a |= {'v': at(a['v']), **{k: turn(a[k]) for k in ('fibre', 'normal') if k in a}}
            if m['part'] == CARRIER:
                a |= {'v': turned_back(a['v'], SHAPE['swing'][2]), **{k: turned_back(a[k]) for k in ('fibre', 'normal') if k in a}}
            add(m['part'], NAME.get(m['part'], m['part']), m['group'], m['tissue'], a['v'] / 1000, z[f'{i}|f'], a.get('second'), a.get('fibre'), a.get('uv'), a.get('normal'))


UPPER = ['short-head-upper', 'short-head-sheet']
WHOLE = ['muscle-sheath', 'muscle-sheath-inner', 'long-head', 'short-head', 'short-head-upper', 'short-head-foot', 'long-head-tendon', 'short-head-sheet', 'elbow-tendon', 'side-sheet', 'muscle-nerve', 'muscle-vessels', 'arm-bones']
IN_BUNDLE = ['fascicles', 'muscle-capillaries', 'muscle-spindle']
IN_FIBER = ['fiber', 'fiber-nuclei', 'motor-end-plate']
IN_RODS = ['myofibrils', 'calcium-store', 'transverse-tubules', 'mitochondria']
IN_SARCOMERE = ['thick-filaments', 'thin-filaments', 'thin-filaments-lower', 'z-discs', 'z-discs-lower', 'm-line', 'titin', 'titin-upper', 'titin-lower', 'heads-rest']
flap = lambda k: [round(float(x), 5) for x in np.subtract(*SHAPE['flaps'][k][::-1]) / np.linalg.norm(np.subtract(*SHAPE['flaps'][k][::-1]))]
still = [0, 0, 0]
TISSUE = {  # sRGB color, roughness, opacity, picture. Colors down to the bundle: research/inside/muscle/look.md, section 1; from the single fiber on they are a code
    'belly': ['#732e27', .27, 1], 'cut': ['#7d3129', .36, 1], 'seam': ['#c08a80', .5, 1], 'spot': ['#e9a085', .4, 1], 'sheet': ['#cfb49b', .34, 1], 'film': ['#ffffff', .22, .5, f'{TMP}/film.png'], 'nerve': ['#e8cf82', .42, 1],
    'fibers': ['#9c4236', .36, 1], 'fibercut': ['#8b362c', .4, 1], 'perimysium': ['#cfa594', .34, 1], 'capillary': ['#c2333a', .34, 1], 'capsule': ['#d9c7ae', .36, 1], 'thinfiber': ['#b8604f', .4, 1],
    'stripes': ['#ffffff', .42, 1, f'{TMP}/stripes.png'], 'rodcut': ['#a4483e', .5, 1], 'nucleus': ['#6c5b9a', .38, 1], 'membrane': ['#de9488', .34, 1], 'plate': ['#e3bd6a', .36, 1], 'speck': ['#ffffff', 1, .5],
    'rod': ['#ffffff', .42, 1, f'{TMP}/rod.png'], 'rodend': ['#ffffff', .5, 1, f'{TMP}/rodend.png'], 'store': ['#93b38a', .36, 1], 'mito': ['#b7643a', .36, 1],
    'thick': ['#a83f38', .36, 1], 'heads': ['#e79a86', .4, 1], 'thin': ['#ffffff', .36, 1, f'{TMP}/beads.png'], 'zdisc': ['#ebe0c4', .42, 1], 'mline': ['#8f6cc4', .36, 1], 'titin': ['#e2a13a', .34, 1], 'line': ['#f3ecdf', .9, 1]}
PAGE = {
    'order': 13.9, 'title': 'A human muscle', 'kicker': 'The biceps', 'liftLabel': 'Look inside', 'liftTo': 1,
    'blurb': 'The biceps of the right arm, and a way into it in four enlarged steps, down to the filaments that pull.',
    'camera': {'azimuth': 37, 'elevation': 8, 'fov': 24}, 'apartView': {'azimuth': 37, 'elevation': 14}, 'context': .05,
    'groups': GROUPS,
    'appears': {FIBER: True, RODS: True, SARCOMERE: True, BIG: BUNDLE, RESTING: SARCOMERE, WORK: SARCOMERE, WORKING: WORK},
    'clears': {BIG: FIBER, FIBER: RODS, RODS: SARCOMERE, RESTING: WORK},
    'ghost': ['arm-bones'],
    'label': ['long-head', 'short-head', 'elbow-tendon', 'long-head-tendon', 'side-sheet', 'muscle-sheath', CARRIER, 'short-head-sheet', 'short-head-upper', 'muscle-nerve', 'muscle-vessels', 'fascicles', 'muscle-spindle', 'muscle-capillaries', 'fiber', 'fiber-nuclei', 'motor-end-plate',
              'myofibrils', 'calcium-store', 'transverse-tubules', 'mitochondria', 'thick-filaments', 'thin-filaments', 'z-discs', 'm-line', 'titin-upper', 'heads-rest', 'heads-work'],
    'unnamed': ['short-head-foot', 'muscle-sheath-inner', 'thin-filaments-lower', 'z-discs-lower', 'titin', 'titin-lower', 'fascicles-copy', 'fiber-copy', 'myofibrils-copy'],
    'short': {'long-head-tendon': 'Long tendon', 'elbow-tendon': 'Elbow tendon', 'side-sheet': 'Side sheet', 'short-head-sheet': 'Front sheet', 'short-head-upper': 'Short head', 'muscle-nerve': 'Nerve', 'muscle-vessels': 'Artery and veins', 'muscle-sheath': 'Sheath', 'fascicles': 'Bundle of fibers',
              'heads-rest': 'Heads', 'heads-work': 'Heads', 'titin-upper': 'Titin', 'z-discs': 'Z disc', 'fiber': 'Muscle fiber'},
    'explode': {WORKING: still, WORK: still, 'z-discs': [0, 0, -SLIDE], 'thin-filaments': [0, 0, -SLIDE], 'z-discs-lower': [0, 0, SLIDE], 'thin-filaments-lower': [0, 0, SLIDE], RESTING: still, BIG: still,
                **dict.fromkeys(UPPER, [0, 0, 55]), HEADS: still, 'muscle-sheath': [-10, 0, 0], 'muscle-sheath-inner': [6, 0, 0], AROUND: still},
    'turn': {'short-head': SHAPE['swing'], 'muscle-sheath': [flap('muscle-sheath'), -100, SHAPE['flaps']['muscle-sheath'][0]], 'muscle-sheath-inner': [flap('muscle-sheath-inner'), 100, SHAPE['flaps']['muscle-sheath-inner'][0]]},
    'squeeze': {'titin-upper': [[0, 0, 1], LEFT, (MIDDLE + [0, 0, FOOT]).round(3).tolist()], 'titin-lower': [[0, 0, 1], LEFT, (MIDDLE - [0, 0, FOOT]).round(3).tolist()]},
    'rides': {CARRIER: 'short-head', **dict.fromkeys([*UPPER, 'muscle-sheath-inner'], CARRIER)},
    'view': {
        HEADS: {'azimuth': 12, 'elevation': 8, 'on': ['long-head', 'short-head', 'short-head-upper', 'long-head-tendon', 'elbow-tendon', 'muscle-nerve', 'muscle-vessels'], 'names': ['short-head-upper', 'long-head', 'muscle-nerve', 'muscle-vessels', 'elbow-tendon', 'side-sheet', 'long-head-tendon', 'short-head-sheet']},
        BUNDLE: {'azimuth': 37, 'elevation': 26, 'on': ['short-head', 'fascicles'], 'names': ['fascicles', 'muscle-spindle', 'muscle-capillaries', 'short-head']},
        FIBER: {'azimuth': 37, 'elevation': 16, 'on': [*IN_FIBER, 'fascicles-copy'], 'names': ['fiber', 'fiber-nuclei', 'motor-end-plate']},
        RODS: {'azimuth': 37, 'elevation': 14, 'on': [*IN_RODS, 'fiber-copy'], 'names': ['myofibrils', 'calcium-store', 'transverse-tubules', 'mitochondria']},
        SARCOMERE: {'azimuth': 37, 'elevation': 8, 'on': ['z-discs', 'z-discs-lower', 'thick-filaments', 'myofibrils-copy'], 'names': ['m-line', 'thick-filaments', 'z-discs', 'thin-filaments', 'titin-upper', 'heads-rest']},
        WORK: {'azimuth': 37, 'elevation': 8, 'on': ['z-discs', 'z-discs-lower', 'thick-filaments', 'myofibrils-copy'], 'names': ['m-line', 'heads-work', 'thin-filaments', 'z-discs', 'thick-filaments', 'titin-upper']}},
    # the small copy of the myofibrils swings with the short head: away from its own stop its lines would point beside the sarcomere
    'chips': {'Whole muscle': {'parts': [*WHOLE, 'heads-work', CARRIER], 'detail': 'life size'}, 'Bundle': {'parts': IN_BUNDLE, 'detail': '1.2 mm wide'}, 'Fiber': {'parts': [*IN_FIBER, 'fascicles-copy'], 'detail': '0.09 mm wide'},
              'Myofibrils': {'parts': [*IN_RODS, 'fiber-copy'], 'detail': '0.001 mm wide each'}, 'Sarcomere': {'parts': IN_SARCOMERE, 'detail': '0.0036 mm long'}},
    'same': {pid: f'left-{of}' for pid, of in SAME.items()},                 # so each goes by its own name below, with the text of the other
    'status': {'all': 'schematic', **dict.fromkeys(WHOLE, 'reconstruction')},
    'unlined': ['muscle-vessels', 'muscle-nerve'],
    'tissue': {
        'belly': {'strands': [1.5, .32], 'second': '#cfb49b', 'glint': [.12, .06, .05]}, 'cut': {'strands': [.6, .2], 'second': '#c08a80', 'glint': [.05, .03, .03]}, 'sheet': {'strands': [.7, .25], 'second': '#a99a8c', 'glint': [.10, .09, .08]},
        'seam': dict(mottle=.1, over=1, relief=.05, fine=.3), 'film': {'clear': [.015, .30], 'mottle': 0, 'over': 5, 'relief': .03, 'fine': 1.5}, 'nerve': {'strands': [1.1, .4], 'second': '#f3e3b4', 'glint': [.09, .08, .05]},
        'fibers': {'strands': [3.2, .8], 'second': '#cfa594', 'glint': [.08, .05, .04]}, 'fibercut': {'strands': [1.6, .5], 'second': '#cfa594', 'glint': [.04, .03, .03]}, 'perimysium': {'strands': [2.2, .6], 'second': '#dcbbab', 'glint': [.12, .11, .10]},
        'capillary': dict(second='#5b4fa0', strands=[2, .6], glint=[.05, .04, .04]), 'capsule': dict(mottle=.08, over=5, relief=.10, fine=1.2), 'thinfiber': {'strands': [1.2, .4], 'second': '#e0b0a0', 'glint': [.05, .04, .04]},
        'stripes': {'strands': [1.6, .5], 'second': '#ffffff', 'glint': [.05, .05, .05]}, 'rodcut': dict(mottle=.25, over=1.0, relief=.05, fine=.5), 'nucleus': dict(mottle=.18, over=2.0, relief=.08, fine=.8), 'membrane': dict(mottle=.10, over=5, relief=.10, fine=1.3),
        'rod': {'strands': [1.6, .5], 'second': '#ffffff', 'glint': [.05, .05, .05]}, 'rodend': dict(mottle=0, over=2, relief=.03, fine=.5), 'store': dict(mottle=.10, over=4, relief=.06, fine=.9), 'mito': dict(mottle=.16, over=2.2, relief=.12, fine=.8),
        'thick': {'strands': [1.4, .4], 'second': '#c96a5c', 'glint': [.07, .05, .05]}, 'heads': dict(mottle=.08, over=1.6, relief=.06, fine=.6), 'thin': {'strands': [2, .6], 'second': '#ffffff', 'glint': [.03, .03, .03]}, 'zdisc': dict(mottle=.08, over=2, relief=.06, fine=.6),
        'mline': dict(mottle=.06, over=2, relief=.04, fine=.6), 'titin': dict(mottle=.06, over=2, relief=.04, fine=.6), 'spot': dict(mottle=.06, over=2, relief=.04, fine=.6), 'line': dict(mottle=0, over=2, relief=0, fine=1), 'plate': dict(mottle=.10, over=2.4, relief=.10, fine=.8), 'speck': {'clear': [0, 0]}},
    'note': NOTE,
    'notes': [
        'This is the right biceps of BodyParts3D, the man the whole body map shows, at rest and with the elbow a little bent. Its two bellies and the path of the tendon of its long head are his. It is a strong arm: the two heads together measure about 13.6 square centimeters across, between the averages of untrained men (10.8) and trained ones (18.4) (C34). Its ends were rebuilt from measurements, because in the scan the short head is a thin cord at the shoulder, the distal tendon is short and thick, and the bicipital aponeurosis is missing.',
        'Rebuilt sizes: the short head is a strap 24 mm wide and 6 mm thick 2 cm below the bone, under an aponeurosis (a flat sheet of tendon) 117 mm long (C2). The distal tendon is 8 mm wide and 3 mm thick (C14). The bicipital aponeurosis is 50 mm long and up to 23 mm wide (C18). The tendon of the long head is 6.6 mm wide at the joint and about 6 by 4 mm in its groove (C10).',
        'Beside the life size muscle stand four enlarged steps. The fascicle, a bundle of muscle fibers, is enlarged 190 times and is 1.2 mm wide in life. The muscle fiber is enlarged 2,300 times (0.087 mm wide), the myofibrils 38,000 times (0.001 mm each) and the sarcomere 58,000 times (0.0036 mm long). A small copy with a lighter spot and thin lines shows where each piece comes from.',
        'The sarcomere is drawn ten times too thick for its length, so that you can look between the filaments.',
        'Drawn by rule, not taken from one person: the fascicles on the bellies and on the cut face, the vessels in the epimysium, and everything in the four enlarged steps. Sizes and numbers follow measurements; the exact place of each fiber, vessel and nucleus does not.',
        'Drawn thicker than in life, so that you can see them: the epimysium, the pale seams on the cut face (S2), the capillaries (C28), the membrane of the muscle fiber, the transverse tubules (C47) and titin.',
        'Fewer than in life: the enlarged fascicle has 146 fibers, all cut to a short length, one striped rod in the fiber stands for 30 to 40 myofibrils (C34), a thick filament has 108 myosin heads instead of nearly 600 (C52), and the thin filaments have fewer beads.',
        'The colors of muscle and tendon follow photographs of fresh muscle (S4, C2). From the single fiber down the colors are a code, because these parts are too small to show a color in life. Red and blue vessels and the yellow nerve are a code too.',
        'At rest the sarcomere is 0.0036 mm long, as measured in the living biceps with the elbow nearly straight (C8). Most textbooks show it shorter. At work it is drawn at 0.0026 mm, where the thin filaments from both sides just meet; that was worked out from their length (C51). The filaments keep their length, and only their overlap grows. The last stop shows one sarcomere alone; the muscle beside it does not shorten. The heads at rest fade out there and the heads at work fade in, in place of the real movement.',
        'Measured in people, but not in the biceps: the width of a fascicle (C24), the sleeves around fascicles (forearm, S2), the capillaries and the nuclei (thigh, C28, C38), the neuromuscular junction (leg, C40), the mitochondria (hamstrings, C49), the length of the filaments (forearm, C51) and the lines of the M line (shin, C60). The net of tubules follows a tracing in a thigh muscle (S6), the spindle an old textbook (S1).',
        'Not measured in people: the width of the tubules (rats, C47), the number of myosin heads on a thick filament (a model of frog muscle, C52), its bare middle (rabbits and mice, S3) and the six threads of titin (frogs, C61).',
        'Nerve and vessels run where textbooks and dissections put them (C4, C21, C23, S7, S8). Their widths are by eye. A second artery to the lower part of the muscle and a third to the top of the short head are left out.',
        'Also left out: skin and fat, the muscles behind and beside the biceps, and the lower half of the forearm.',
    ],
    'sources': [{'id': f'S{i}', 'title': title, 'url': url, 'licence': 'Used for sizes, courses and colors only; no text or picture copied', 'credit': credit, 'accessed': '2026-12-27'} for i, (title, url, credit) in enumerate(MEASURED, 1)],
}
