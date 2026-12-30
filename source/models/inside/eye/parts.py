"""A left eye, modelled from published measurements rather than from a scan.

Everything is in millimetres in the eye's own frame: x toward the temple (the body's left), z up, w forward along the
line the eye looks. make() turns that into the body's frame (metres, +X left, -Y front, +Z up). SIZE holds every
measurement, with where it comes from (author and year; the papers are listed at the end of research/inside/eye/look.md);
a size without a source is marked "by eye". Not in that list: Haladaj 2019 (PMC6954479), 2020 (PMC7210515) and 2024
(PMC11430368), Huang 2025 (PMC12068757), PMC11396396, arXiv 1807.07332.
"""
import os
import numpy as np
from shapes import along, grid, join, layer, normals, polar, smooth_path, solid, strap, tube, unit

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES, RULES = [], []
COURSE = {}                                                                 # what paint.py must know of each muscle: its mean width; mm from its end on the eyeball; how much of it is tendon there; whether it ends there
CREDIT = 'Modeled from published measurements; places of the ring of tendon, the pulley, the lid lifter, the start of the inferior oblique and the tear gland with the help of BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html); iris after "Green iris" by Lizapopova143, via Wikimedia Commons, https://commons.wikimedia.org/wiki/File:Green_iris.jpg, CC BY 4.0, cut out, unrolled and recolored; back of the eye after picture 12_h of the High-Resolution Fundus Image Database, A. Budai and others 2013, https://doi.org/10.1155/2013/154860, https://www5.cs.fau.de/research/data/fundus-images/, CC BY 4.0, its light evened out after a CC0 photograph by Mikael Häggström and its vessels carried on beyond its edge'

SIZE = {  # name: (value in mm unless it says otherwise, source)
    'width': (24.2, 'Bekerman 2014'), 'height': (23.7, 'Bekerman 2014'), 'length': (24.0, 'Bekerman 2014: 22.0 to 24.8'),   # of the whole eyeball
    'cornea width': (11.8, 'Healy 2026: 11.84 +- 0.79'), 'cornea height': (11.0, 'Healy 2026: 0.93 of the width'), 'cornea radius': (7.8, 'Sridhar 2018'),
    'cornea shape': (-.7, 'no size: how much it flattens outward, set so that it falls 2.42 at 12 across and 2.87 at 13; Bataille 2021 has 2.27 and 2.63, Martinez-Plaza 2024 has 2.86 at 13'),
    'cornea middle': (.54, 'Ren 2022: 0.53; Sridhar 2018: to 0.565'), 'cornea edge': (.63, 'Ren 2022; Sridhar 2018: 0.61 to 0.64'),
    'chamber depth': (3.4, 'Ren 2022: 3.41 +- 0.30 at 38 years'),                              # back of the cornea to the lens
    'pupil': (3.5, 'Edwards 2016, measured on figure 2'), 'pupil aside': ((-.4, .15), 'the same: toward the nose, and up'),
    'iris width': (11.8, 'Yun 2022: 11.7 level, 11.95 upright'), 'iris thick': (.37, 'Li Q 2021'),
    'lens width': (9.33, 'Li Z 2021'), 'lens thick': (4.0, 'Ren 2022: 3.93 +- 0.37 at 38 years'), 'lens front radius': (10.0, 'Li Z 2021: 9.1 to 10.6 at 40, three studies'), 'lens back radius': (5.8, 'Li Z 2021'),
    'processes': (72, 'Rathaur 2026: 67 to 83, and about as many small ones between'), 'folds long': (1.6, 'Rathaur 2026: 1.2 to 1.8'), 'small folds long': (.8, 'Rathaur 2026: 0.5 to 1'),
    'folds high': (.55, 'Ren 2022: 0.51; Guedes 2024: 0.5 to 0.8; about 0.5 wide'), 'ciliary thick': (.81, 'Ren 2022: 1 mm behind its front edge; 1.25 at most, with the folds'),
    'threads': (5, 'by eye, for each large fold; Rathaur 2026 has 10 to 15, of which 45% run to the front of the lens, 10% to its edge, 45% to its back'), 'thread': (.04, 'Rathaur 2026: at the folds; each frays into three here, by eye'),
    'ora nasal': (5.7, 'Naganawa 2021: 5.73 +- 0.81'), 'ora temporal': (6.5, 'Naganawa 2021: 6.53 +- 0.75'), 'ora teeth': (50, "by eye, after Gray 1918, figure 875: no count found"),   # behind the edge of the cornea
    'sclera back': (.94, 'Vurgese 2012'), 'sclera half way': (.65, 'Vurgese 2012'), 'sclera middle': (.42, 'Vurgese 2012'), 'sclera front': (.5, 'Vurgese 2012'),
    'choroid back': (.25, 'Jiang 2024: 0.195 at the macula; Soylu 2026: 0.34 on its temple side'), 'choroid front': (.12, 'by eye'),
    'retina back': (.25, 'Webvision: 0.23 to 0.32 at the rim of the fovea'), 'retina half way': (.188, 'Wenner 2014: 9 mm from the fovea'), 'retina front': (.08, 'Webvision'),
    'disc from fovea': (4.72, 'Jonas 2015: 4.76 +- 0.34 in all'), 'disc above fovea': (.64, 'Jonas 2015: 7.76 +- 3.63 degrees'),
    'disc width': (1.86, 'the photograph; Jonas 1988: 1.76 +- 0.31'), 'disc height': (1.99, 'the photograph; Jonas 1988: 1.92 +- 0.29'), 'cup': (.45, 'Mansoori 2011: 0.36 +- 0.21; Hata 2014: 0.58 +- 0.16'), 'cup wide': (.8, 'Jonas 1988: 0.83 x 0.77'),
    'macula': (5.5, 'Koksaldi 2025'), 'fovea': (1.5, 'Koksaldi 2025'), 'nerve': (4.7, 'Kim DH 2018: 4.71 with its sheath, 3 mm behind the eye'),
    # muscle: (where it ends behind the edge of the cornea, width there, how far it lies on the eyeball, length of its tendon, thickness and width of its belly)
    'medial': ((5.70, 9.17, 6.0, 4.0, 3.7, 9.0), 'Surawatsatien 2017, table 1: 5.70 +- 0.41, 9.17 +- 0.90; on the eyeball, and tendon: Haladaj 2019; thickness Lerdlum, quoted in Surawatsatien, table 5: 3.70 +- 0.90; width of the belly by eye'),
    'inferior': ((6.59, 8.31, 7.0, 6.0, 3.1, 7.9), 'the same: 6.59 +- 0.34, 8.31 +- 2.09; belly Haladaj 2020: 3.1 +- 0.7 by 7.9 +- 0.8'),
    'lateral': ((6.94, 8.61, 10.0, 8.0, 3.6, 8.6), 'the same: 6.94 +- 0.49, 8.61 +- 0.78; thickness Lerdlum: 3.60 +- 1.20; width of the belly by eye'),
    'superior': ((7.35, 9.64, 6.5, 7.0, 2.2, 8.1), 'the same: 7.35 +- 0.39, 9.64 +- 0.94; belly Haladaj 2020: 2.5 +- 0.4 by 8.1 +- 1.6; Hains 2026: 1.8 thick'),
    'superior oblique': ((17.8, 9.27, 2.9), 'middle of its line behind the cornea, round the ball: Surawatsatien 2017 has 16.88 +- 0.98 with a caliper, straight across, which is 16.2 here; width there 9.27 +- 1.19; thickness Rana 2022'),
    'inferior oblique': ((.6, 7.76, 2.6), 'from the macula to the near corner of its line, before that is rounded, which leaves 1.3: PMC11396396 has 1 to 2; width there Haladaj 2024: 7.76 +- 0.79; thickness Rana 2022'),
    # places in this frame, set where the lengths come out as measured
    'ring': ((-13.8, 1.0, -32.0), 'between BodyParts3D (-13.3, 9.4, -26.7) and arXiv 1807.07332, table 1 (the four starts lie round -15.5, 0.6, -31.9)'), 'ring opening': ((9.3, 5.5), 'Huang 2025: 10.23 +- 1.01 by 4.91 +- 0.69, the opening for the optic nerve; the one beside it is left out'),
    'pulley': ((-14.3, 10.6, 6.5), 'BodyParts3D (-14.5, 15.0, 11.7), arXiv 1807.07332 (-15.2, 12.2, 8.2); nearer to the eyeball here, for the tendon is 19.04 +- 1.27 long in front and 17.06 +- 1.04 behind in Surawatsatien 2017'),
    'inferior oblique from': ((-10.0, -12.8, 9.2), 'BodyParts3D (-14.9, -9.1, 13.3), arXiv 1807.07332 (-11.1, -15.4, 11.3); the muscle is 31.2 +- 1.7 long in Haladaj 2024'),
    'levator thick': (1.6, 'Hains 2026'),
    'tear gland': ((20, 12, 5, 3), 'Conrady 2016: 20 long and 12 wide in all, the lobe above the tendon 5 thick, the one below it 3'), 'tear gland at': ((47, 78), 'degrees up from the temple and off the line of sight: the middle of the gland in BodyParts3D'),
}
S = {k: v for k, (v, _) in SIZE.items()}
TISSUE = {  # sRGB colour (from research/inside/eye/swatches.json unless it says by eye), roughness, opacity, image
    'cornea': ['#e8f1f3', .1, .2], 'film': ['#ffffff', .08, .2, f'{HERE}/tmp/film.png'], 'lens': ['#f4ecd0', .3, .4], 'gel': ['#e4eef0', .5, .1],   # clear stuff: by eye
    'white': ['#ffffff', .3, 1, f'{HERE}/tmp/white.png'], 'plain white': ['#dad4ce', .3], 'iris': ['#ffffff', .38, 1, f'{HERE}/tmp/iris.png'],
    'retina': ['#ffffff', .62, 1, f'{HERE}/tmp/fundus.png'], 'choroid': ['#ffffff', .6, 1, f'{HERE}/tmp/choroid.png'],
    'choroid lining': ['#2d1912', .45], 'pigment': ['#2a1d17', .5], 'ciliary': ['#ffffff', .4, 1, f'{HERE}/tmp/ciliary.png'],
    'muscle': ['#ffffff', .42, 1, f'{HERE}/tmp/muscles.png'], 'pulley': ['#e4d9c2', .75],                            # by eye
    'fusca': ['#8a6f5f', .6], 'sheath': ['#dccab4', .45], 'thread': ['#e8efee', .12, .5], 'thread veil': ['#e8efee', .6, .1], 'drain': ['#d8c3a5', .4], 'mesh': ['#ffffff', .5, 1, f'{HERE}/tmp/mesh.png'], 'nerve end': ['#ffffff', .5, 1, f'{HERE}/tmp/nerve.png'], 'tear gland': ['#c79c88', .4],   # by eye: no open photograph found
}
FADE = [round(.92 * ((i + 1) / 14) ** 2, 3) for i in range(14)]             # how white the outermost mm of the cornea is, from the inside out: by eye, after the photographs in iris-features
TISSUE.update({f'cornea edge {i}': ['#' + ''.join('%02x' % round(np.interp(i, [-1, 5], c)) for c in ((232, 147), (241, 161), (243, 168))), round(TISSUE['cornea'][1] + .02 * i, 2), .5] for i in range(len(FADE))})     # from its own tint to a gray, and duller from ring to ring, so that a highlight fades out there
TISSUE['cornea back'] = TISSUE['cornea']
THIN = [.75, .5, .25]                                                       # how much is left, ring by ring, of the film over the white in its last 1.5 mm: in life it goes on into the lids, so it gets no edge
TISSUE.update({f'film edge {i}': TISSUE['film'][:3] for i in range(len(THIN))})
FRONT, BACK, WALL, AROUND = 'Front of the eye', 'Lens and gel', 'Layers of the wall', 'Muscles and nerve'


PAGE = {
    'order': 12, 'title': 'The human eye', 'kicker': 'A left eye', 'blurb': 'A left eye with the muscles that turn it, built from measurements.',
    'camera': {'azimuth': 28, 'elevation': 8, 'fov': 24},
    'groups': [WALL, BACK, FRONT, AROUND],
    'label': ['cornea', 'iris', 'lens', 'retina', 'sclera', 'choroid', 'vitreous', 'optic-nerve', 'ciliary-body', 'lateral-rectus', 'superior-rectus', 'optic-disc', 'macula', 'conjunctiva', 'tear-gland', 'superior-oblique', 'lens-fibers', 'drainage-ring', 'inferior-oblique', 'inferior-rectus', 'medial-rectus', 'levator', 'tendon-ring'],
    # Two columns close to the axis the model turns about, so that they stay large on a phone: on the left what light meets first,
    # from the top; on the right the layers of the wall, from the outside in; the muscles above.
    'explode': {AROUND: [2, -8, 44.5], 'sclera': [9, 5, 19], 'choroid': [9.5, 5, -5], 'retina': [9.5, 5, -28], 'macula': [9.5, 5, -28], 'optic-disc': [9.5, 5, -28],
                'conjunctiva': [-11, -9, 21], 'cornea': [-11, -8, 21], 'drainage-ring': [-11, -10.5, 7.5], 'iris': [-11, -8, 7.5], 'ciliary-body': [-11, -7, -7], 'lens-fibers': [-11, -7, -7], 'lens': [-11, -7, -20], 'vitreous': [-11, -5, -35]},
    'wide': {AROUND: [-56.5, -8, 4], 'conjunctiva': [-18, -9, 15], 'cornea': [-18, -8, 15], 'drainage-ring': [-18, -10.5, -14], 'iris': [-18, -8, -14], 'ciliary-body': [8, -7, 16], 'lens-fibers': [8, -7, 16],
             'lens': [8, -7, -2], 'vitreous': [8, -5, -20], 'sclera': [37, 5, 14], 'choroid': [37, 5, -14], 'retina': [65, 5, 0], 'macula': [65, 5, 0], 'optic-disc': [65, 5, 0]},
    'on': {'macula': 'retina', 'optic-disc': 'retina'}, 'view': {AROUND: {'azimuth': 28, 'elevation': 8, 'names': ['tear-gland', 'superior-oblique', 'lateral-rectus', 'inferior-oblique', 'optic-nerve']}, 'macula': {'azimuth': 0, 'elevation': 0}, 'optic-disc': {'azimuth': 0, 'elevation': 0}},  # as a doctor sees them, through the pupil
    'within': {part: ['cornea', 'iris', 'sclera'] for part in ('lens', 'lens-fibers', 'vitreous', 'retina', 'macula', 'optic-disc', 'choroid', 'ciliary-body')},
    'context': .1,
    'chips': {'Light path': {'parts': ['cornea', 'iris', 'lens', 'vitreous', 'retina', 'macula', 'optic-disc', 'optic-nerve'], 'detail': 'What light passes, and where it lands'},
              'Focusing': {'parts': ['lens', 'lens-fibers', 'ciliary-body'], 'detail': 'The lens and what pulls it into shape', 'view': {'azimuth': 150, 'elevation': 25}},
              'Moving': {'parts': ['lateral-rectus', 'superior-rectus', 'superior-oblique', 'inferior-oblique', 'inferior-rectus', 'medial-rectus', 'levator', 'tendon-ring'], 'detail': 'Seven muscles', 'view': {'azimuth': 208, 'elevation': -10}},
              'Wall': {'parts': ['sclera', 'choroid', 'retina', 'conjunctiva', 'macula', 'optic-disc'], 'detail': 'Three layers'},
              'Fluid': {'parts': ['tear-gland', 'drainage-ring', 'ciliary-body'], 'detail': 'Tears outside, clear fluid inside'}},
    'status': {'all': 'reconstruction'},
    'note': {'superior-oblique': 'The bone that the trochlea is fixed to is not shown.',
             'tendon-ring': 'Only the opening for the optic nerve is shown, not the second one beside it.',
             'optic-nerve': 'Cut short here. The vessels show only on the cut at the eye, because the artery enters the nerve about 12 mm behind it.',
             'retina': 'A fresh retina is half clear. Its orange in this photograph shines through from the layers behind it, and it stays on the piece when you take it out.',
             'macula': 'Its yellow does not show in this photograph. There the macula looks like a darker red spot.'},
    'tissue': {
        'fusca': {'mottle': .2, 'over': 1.2, 'relief': .06, 'fine': .25}, 'choroid lining': {'mottle': .1, 'over': .8, 'relief': .03, 'fine': .2}, 'pigment': {'mottle': .22, 'over': .5, 'relief': .06, 'fine': .15}, 'sheath': {'mottle': .06, 'over': 1.5, 'relief': .12, 'fine': .35},
        'white': {'mottle': 0, 'over': 2, 'relief': .02, 'fine': .3}, 'plain white': {'mottle': 0, 'over': 2, 'relief': .02, 'fine': .3}, 'iris': {'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'retina': {'mottle': 0, 'over': 1, 'relief': .015, 'fine': .2, 'sunk': .03}, 'choroid': {'mottle': .06, 'over': 1, 'relief': .08, 'fine': .2},
        'ciliary': {'strands': [.3, .09], 'second': '#ffffff', 'glint': [.03, .02, .02]}, 'thread': {'clear': [.30, .85], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'drain': {'mottle': .12, 'over': .3, 'relief': .3, 'fine': .09}, 'tear gland': {'mottle': .12, 'over': 1.1, 'relief': .3, 'fine': .5},
        'cornea': {'clear': [.03, .42], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'thread veil': {'clear': [.05, .16], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'mesh': {'mottle': 0, 'over': 1, 'relief': .1, 'fine': .1, 'sunk': .35}, 'nerve end': {'mottle': 0, 'over': 1, 'relief': .05, 'fine': .15}, 'film': {'clear': [.02, .10], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1},
        'lens': {'clear': [.05, .5], 'sunk': .06, 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'gel': {'clear': [.02, .3], 'sunk': .06, 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1},
        'muscle': {'strands': [.7, .25], 'second': '#ffffff'}, 'tendon': {'strands': [.7, .25]}, 'pulley': {'mottle': .08, 'over': .8, 'relief': .12, 'fine': .3},
    },
    'notes': ['This eye is modeled from published measurements of adult eyes, not scanned from one person.',
              'The iris and the middle of the retina are photographs of two living people. The colors of the iris are toned down: the photographer had made them stronger.',
              'Beyond the photographed middle, the vessels of the retina are carried on by rule. The vessels on the sclera and in the choroid are drawn by rule too. In a real eye no two are alike.',
              'Also drawn by rule: the ora serrata, the scalloped front edge of the retina, the folds of the ciliary body and the dark patches behind them, the zonular fibers and the faint veil between them, the trabecular meshwork, the lobules of the lacrimal gland, the streaks and fine vessels of the muscles, and the bundles and vessels on the cut ends of the optic nerve.',
              'The muscles have the lengths, the widths and the distances from the cornea measured in several studies. How they curve in between, and the exact places of the common tendinous ring and of the trochlea, are set so that these measurements come out.',
              'Colored by eye: the clear parts and the fading edge of the cornea, the choroid, the trabecular meshwork and the scleral venous sinus, the lacrimal gland, the tendons with the common tendinous ring and the trochlea, and the sheath and the cut ends of the optic nerve. The red of the muscles lies half way between a stronger red and a photograph of a living eye muscle. The folds of the ciliary body are a little lighter than in the photograph of a donor eye that they follow.',
              'The eyelids are not shown, nor the part of the conjunctiva that lines them. The bone of the orbit (eye socket), to which the muscles and the trochlea are fixed, is left out too.'],
}
PAGE['tissue'].update({f'cornea edge {i}': {**PAGE['tissue']['cornea'], 'clear': [o, .42 + .58 * o]} for i, o in enumerate(FADE)})
PAGE['tissue']['cornea back'] = {**PAGE['tissue']['cornea'], 'sunk': .06}   # it lies against fluid, so it hardly shines before it is taken out
PAGE['tissue'].update({f'film edge {i}': {**PAGE['tissue']['film'], 'sunk': o} for i, o in enumerate(THIN)})

# ------------------------------------------------------------------ the frame, and the outer shape
half = np.array([S['width'] / 2, S['height'] / 2, 0])
limbus = S['cornea width'] / 2
rise = lambda r, R, Q=S['cornea shape']: r ** 2 / (R * (1 + np.sqrt(np.clip(1 - (1 + Q) * r ** 2 / R ** 2, 0, None))))  # how far a dome falls away at r
share = np.sqrt(1 - (limbus / half[0]) ** 2)
half[2] = (S['length'] - rise(limbus, S['cornea radius'])) / (1 + share)     # so that front to back comes out right
EDGE = half[2] * share                                                      # how far forward the edge of the cornea lies
TIP = EDGE + rise(limbus, S['cornea radius'])                               # and its tip
reach = lambda d: 1 / np.sqrt(((d / half) ** 2).sum(-1, keepdims=True))      # from the middle to the outside, along d
MM = float(half.mean())                                                     # millimetres on the outside for one radian
INNER = MM - S['sclera back'] - S['choroid back'] - S['retina back']         # and on the retina
at_front = np.arctan2(limbus, EDGE)                                         # the cornea's edge at the sides, as an angle from the front
rim_at = lambda t: 1 / np.hypot(np.cos(t) / (S['cornea width'] / 2), np.sin(t) / (S['cornea height'] / 2))  # its radius: an ellipse, for the white reaches in from above and below
forward = lambda r, t: half[2] * np.sqrt(1 - r ** 2 * ((np.cos(t) / half[0]) ** 2 + (np.sin(t) / half[1]) ** 2))    # how far forward the eyeball lies, so far out from the line of sight
rim_angle = lambda t: np.arctan2(rim_at(t), forward(rim_at(t), t))
seat = lambda t, deep: np.stack([(rim_at(t) + .03) * (1 - .015 * deep / S['cornea edge']), forward(rim_at(t) + .03, t) + .015 - deep])    # a spot on the cut edge of the cornea, so deep beneath its rim: how far out, how far forward
fovea = unit(np.array([S['disc from fovea'] * .22 / INNER, -.03, -1.]))         # a little to the temple side of the back pole
smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
angle = lambda d, e: np.arccos(np.clip(d @ e, -1, 1))
AHEAD = np.array([0., 0, 1])
MAP_BACK, MAP_FRONT, MAP_FOLDS = np.radians(128), np.radians(125), np.radians(68)   # how far the images reach
CILIARY = at_front + .085                                                    # where the ciliary body begins, as an angle from the front
off_crest = lambda turn: np.arccos(np.cos(S['processes'] * turn + .5 * np.sin(3 * turn))) / np.pi    # its folds: 0 on the crest of one, 1 half way to the next


def crowd(x):
    """Images give the middle more room than the rim: where a share x of the way out lies in the picture."""
    return 2 * x / (1 + x)


def frame(pole):
    """Two directions at right angles to a pole: toward the temple and up."""
    e1 = unit(np.array([1., 0, 0]) - pole * pole[0])
    e2 = np.cross(pole, e1)
    return e1, e2 if e2[1] > 0 else -e2


def chart(d, pole, far):
    """A direction's place in an image centred on a pole (0 to 1 from the lower left, the temple side on the right)."""
    e1, e2 = frame(pole)
    a, x, y = angle(d, pole), d @ e1, d @ e2
    r = np.hypot(x, y).clip(1e-9)
    return .5 + .5 * (crowd((a / far).clip(0, 1)) / r)[..., None] * np.stack([x, y], -1)


def rays(pole, a, turn):
    """Directions at an angle a from a pole, for each row and column, and the pole itself at the end."""
    e1, e2 = frame(pole)
    d = np.cos(a)[..., None] * pole + np.sin(a)[..., None] * (np.cos(turn)[:, None] * e1 + np.sin(turn)[:, None] * e2)
    return np.concatenate([d.reshape(-1, 3), pole[None]])


def until(pole, edge, turn):
    """How far from a pole, in each direction, a layer reaches before it meets the edge: an angle from the front."""
    low, high = np.full(len(turn), .3), np.full(len(turn), np.pi)
    for _ in range(40):
        mid = (low + high) / 2
        d = rays(pole, mid[None], turn)[:-1]
        behind = angle(d, AHEAD) > edge(d)
        low, high = np.where(behind, mid, low), np.where(behind, high, mid)
    return low


def ora(d, teeth=1):
    """The scalloped front edge of the retina, as an angle from the front."""
    way = np.arctan2(d[:, 1], d[:, 0])
    behind = (S['ora nasal'] + S['ora temporal']) / 2 + (S['ora temporal'] - S['ora nasal']) / 2 * np.cos(way)
    saw = abs(((way * S['ora teeth'] / 2 / np.pi + .15 * np.sin(5 * way)) % 1) * 2 - 1) ** 1.6
    uneven = .62 + .25 * np.sin(7 * way + 1) + .2 * np.sin(13 * way + 2) + .16 * np.sin(23 * way)     # no two bays alike, deepest toward the nose
    return at_front + (behind + teeth * uneven * (.75 - .35 * np.cos(way)) * (saw - .5)) / MM


front_angle = lambda d: angle(d, AHEAD)
scl = lambda d: np.interp(front_angle(d), [at_front, 1.0, np.pi / 2, 2.36, np.pi], [S['sclera front'], .44, S['sclera middle'], S['sclera half way'], S['sclera back']])[:, None]
cho = lambda d: np.interp(front_angle(d), [1.0, np.pi], [S['choroid front'], S['choroid back']])[:, None]
apart = np.hypot(S['disc from fovea'], S['disc above fovea'])
to_disc = np.cos(apart / INNER) * fovea + np.sin(apart / INNER) * (frame(fovea)[1] * S['disc above fovea'] - frame(fovea)[0] * S['disc from fovea']) / apart


def off_disc(d):
    """Distance from the middle of the optic disc, in disc radii."""
    e1, e2 = frame(to_disc)
    k = angle(d, to_disc) / np.hypot(d @ e1, d @ e2).clip(1e-9) * INNER
    return np.hypot(d @ e1 * k / (S['disc width'] / 2), d @ e2 * k / (S['disc height'] / 2))


def snap(d, f, size):
    """Move the points nearest to a ring round the optic disc onto it, so that a hole cut there has a clean edge."""
    far = off_disc(d)
    e = np.unique(np.sort(np.concatenate([f[:, :2], f[:, 1:], f[:, [2, 0]]]), 1), axis=0)
    step = np.zeros(len(d))
    np.maximum.at(step, e.ravel(), np.repeat(abs(far[e[:, 0]] - far[e[:, 1]]), 2))
    close = abs(far - size) < .55 * step
    out = d.copy()
    for _ in range(12):
        out[close] = unit(to_disc + (out[close] - to_disc) * (size / off_disc(out[close]))[:, None])
    return out, (off_disc(out)[f] < size + 1e-3).all(1)


def carve(d, f, w, row):
    """Cut the faces along the line on which w is 0, so that a row of points runs there: old ones that lie close by move onto it, new ones
    come in between. Gives back points, faces, from which face each one comes, the points' rows, and w."""
    ends, at = np.unique(np.sort(f[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), 1), axis=0, return_inverse=True)

    def crossing():
        cut = np.flatnonzero(w[ends[:, 0]] * w[ends[:, 1]] < 0)
        a, b = ends[cut].T
        t = w[a] / (w[a] - w[b])
        return cut, a, b, t, unit(d[a] * (1 - t)[:, None] + d[b] * t[:, None])

    d, w = d.copy(), w.copy()
    _, a, b, t, p = crossing()
    order = [i for i in np.argsort(-np.minimum(t, 1 - t)) if min(t[i], 1 - t[i]) < .28]     # the closest last, for that one counts
    who = np.where(t < .5, a, b)[order]
    d[who], w[who] = p[order], 0
    cut, a, b, t, p = crossing()
    new = np.full(len(ends), -1)
    new[cut] = len(d) + np.arange(len(cut))
    new = new[at.reshape(-1, 3)]                                            # for each corner the point on the edge across from it
    faces, of = [f[(new < 0).all(1)]], [np.flatnonzero((new < 0).all(1))]
    for cuts, first, parts in ((2, np.argmin(new, 1), ((0, 5, 4), (5, 1, 2), (5, 2, 4))), (1, np.argmax(new, 1), ((0, 1, 3), (0, 3, 2)))):
        mine = np.flatnonzero((new >= 0).sum(1) == cuts)
        turned = (first[mine, None] + np.arange(3)) % 3                     # first the corner cut off alone, or the one that lies on the line
        six = np.concatenate([np.take_along_axis(f[mine], turned, 1), np.take_along_axis(new[mine], turned, 1)], 1)
        faces += [six[:, list(part)] for part in parts]
        of += [mine] * len(parts)
    return np.concatenate([d, p]), np.concatenate(faces), np.concatenate(of), np.concatenate([row, np.maximum(row[a], row[b])]), np.concatenate([w, 0 * t])


def back_layer(edge, rows, cols, rings, pole=fovea):
    """Directions and triangles for a layer of the wall, laid out in rings round a pole, first at fixed angles."""
    turn = np.arange(cols) / cols * 2 * np.pi
    end = until(pole, edge, turn)
    s = np.linspace(0, 1, rows + 1)[1:, None]
    a = np.concatenate([np.repeat(np.array(rings)[:, None], cols, 1), rings[-1] + s ** .92 * (end - rings[-1])])
    return rays(pole, a, turn), polar(len(a), cols)


def run(p):
    """How far along a path each of its points lies."""
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def curve(x, xs, ys):
    """A smooth line through some points, level at both ends."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    slope = np.concatenate([[0], (ys[2:] - ys[:-2]) / (xs[2:] - xs[:-2]), [0]])
    i = np.clip(np.searchsorted(xs, x, 'right') - 1, 0, len(xs) - 2)
    h = xs[i + 1] - xs[i]
    t = np.clip((x - xs[i]) / h, 0, 1)
    return (1 + 2 * t) * (1 - t) ** 2 * ys[i] + t * (1 - t) ** 2 * h * slope[i] + t * t * (3 - 2 * t) * ys[i + 1] - t * t * (1 - t) * h * slope[i + 1]


def spot(turn, mm):
    """The direction of a spot on the white: so many mm behind the edge of the cornea, measured along the white."""
    a = np.linspace(rim_angle(turn), np.pi, 4000)[:, None]
    d = np.sin(a) * [np.cos(turn), np.sin(turn), 0] + np.cos(a) * AHEAD
    return d[np.searchsorted(run(d * reach(d)), mm)]


def make(add):
    def put(key, name, group, tissue, v, f, second=None, fibre=None, uv=None, normal=None):
        turn = lambda p: None if p is None else np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)
        add(key, name, group, tissue, turn(v) / 1000, f[:, ::-1] if swap else f, second, turn(fibre), uv, turn(normal))

    def wall(key, name, outer, inner, b, group=WALL):
        """A layer whose two faces are made of different stuff. The rim goes with the inner one."""
        count, sheet = len(b['v']) // 2, len(b['f'])
        side = (b['f'] >= count).any(1)
        for tissue, mine in ((outer, ~side), (inner, side)):
            used, f = np.unique(b['f'][mine], return_inverse=True)
            put(key, name, group, tissue, b['v'][used], f.reshape(-1, 3), second=b['second'][used] if 'second' in b else None, uv=b['uv'][used], normal=b['normal'][used])

    swap = False
    # x, z, w to X, -Y, Z keeps right-handedness only one way round: find out once which
    if np.linalg.det(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])) < 0:
        swap = True

    # ---- optic nerve: from the disc through the ring of tendon and out of the socket
    level = lambda p: np.linalg.norm(p, axis=-1) - reach(unit(p))[..., 0]   # height above the white
    hub, opening = np.array(S['ring']), np.array(S['ring opening']) / 2
    ahead = unit(-hub)                                                      # the ring faces the eye
    side, above = frame(ahead)
    start, mid = to_disc * reach(to_disc[None])[0], hub - 1.3 * side        # it keeps to the nose side of the ring
    nerve = smooth_path([start * .95, start * 1.12, start * 1.4 + [-.4, .5, 0], (start + mid) / 2 + [.3, .6, 0], mid * .9 + start * .1 + [0, -.2, 0], mid, mid + (mid - start) * .16], 160)
    stout = S['nerve'] / 2 * curve(run(nerve), [0, 10, run(nerve)[-1]], [1, .95, .78]) * (1 + .38 * np.exp(-run(nerve) / .8))   # its sheath flares into the white
    foot = np.arcsin(np.interp(.15, run(nerve), stout) / np.linalg.norm(start))             # how far from its middle, as an angle
    v, f = tube(nerve, stout, sides=40)
    v[:-2] -= to_disc * (np.tile(level(v[:40]) + .08, len(nerve)) * np.repeat(1 - smooth(run(nerve), 0, 2), 40))[:, None]   # its front edge lies .08 mm deep in the white all the way round, the next points just above it
    put('optic-nerve', 'Optic nerve', AROUND, 'sheath', v[:-2], f[:-80], normal=normals(v[:-2], f[:-80]))
    a = np.arange(40) / 40 * 2 * np.pi
    for row, middle, f, out in ((slice(0, 40), .25, f[-80:-40], -along(nerve)[0]), (slice(-42, -2), .75, f[-40:], along(nerve)[-1])):    # its cut ends, each with its half of the picture
        used, f = np.unique(f, return_inverse=True)
        put('optic-nerve', 'Optic nerve', AROUND, 'nerve end', v[used], f.reshape(-1, 3), uv=np.concatenate([np.stack([middle + .245 * np.cos(a), .5 + .49 * np.sin(a)], 1), [[middle, .5]]]), normal=np.tile(out, (41, 1)))

    # ---- the ring of tendon round the nerve
    def on_ring(turn, out):
        """A point so far outside the rim of the ring's opening (0 the temple side, a quarter turn the top), and which way is outward there."""
        c, s = np.cos(turn)[..., None], np.sin(turn)[..., None]
        return hub + (opening[0] + out) * c * side + (opening[1] + out) * s * above, unit(c / opening[0] * side + s / opening[1] * above)

    t, c = np.arange(96) / 96 * 2 * np.pi, np.arange(20) / 20 * 2 * np.pi
    rim, outward = on_ring(t, .55)
    x, y = (np.sign(g) * abs(g) ** .6 for g in (np.cos(c), np.sin(c)))
    p = rim[:, None] + .6 * x[None, :, None] * outward[:, None] + ((1.7 + .5 * np.cos(4 * t))[:, None] * y + .5)[..., None] * ahead   # longer where a muscle starts
    v, f = grid(np.concatenate([p, p[:1]]), wrap=True, flip=True)
    put('tendon-ring', 'Ring of tendon (common tendinous ring)', AROUND, 'tendon', v[:len(t) * len(c)], f % (len(t) * len(c)), second=np.zeros(len(t) * len(c)), fibre=np.repeat(unit(np.cross(outward, ahead)), len(c), 0))

    # ---- muscles
    laid = {}
    fill = lambda p, k: np.stack([np.interp(k, run(p), p[:, i]) for i in range(3)], 1)     # a path's points at these distances along it
    shallow = lambda x, left, slant: (.6 * x ** 2 + slant * x) * (1 - smooth(left, 0, 5))   # how far the edge that grows into the white lies back, for x from side to side: a shallow bow
    corner = lambda left: 1.8 * (1 - np.sqrt(1 - (.9 - left).clip(0) ** 2))     # and how much narrower a strap is there, for its corners are round; they start steeper than the bow, or the strap would fold over there
    edge = lambda left: .025 + .275 * np.sin(np.pi / 2 * (left / 2.6).clip(0, 1))     # and how thick

    def lay(key, name, path, up, wide, thick, bend, pale, end=0, slant=0, fine=1.5):
        """A strap along its middle line. bend: 1 / the radius it is bent round from side to side; pale: tendon 1, muscle 0; end: 1 or -1 when
        its first or its last end grows into the white, with one corner `slant` mm behind the middle and the other as far before it. Over the first `fine` mm its upper side keeps every point."""
        left = run(path) if end > 0 else run(path)[-1] - run(path)          # how far a cross section is from that end
        if end:
            path = path - unit(path) * ((1 - smooth(left, .3, 3)) * level(path))[:, None]   # there its middle sinks until it is level with the white: so it rises out of the white without a step
        way = along(path)
        up = unit(up - way * (up * way).sum(1, keepdims=True))
        v, f, _, fibre = strap(path, up, wide, thick, sides=44, hug=1 / np.maximum(bend, 1e-4))
        across, each = np.cross(up, way), lambda a: np.repeat(a, 44, 0)     # each: from one value for a cross section to one for each of its points
        x = ((v - each(path)) * each(across)).sum(1) / each(wide) * 2       # -1 to 1 from side to side
        tip = (each(wide * bend) / 2 * x)[:, None]
        upper = np.tile(np.arange(44) < 23, len(path))                      # the upper side, its two edges included
        sheet = np.cos(tip) * each(up) + np.sin(tip) * each(across)         # which way the upper side of a flat sheet faces there
        d, ball = unit(v), each(reach(unit(path)))
        high = np.linalg.norm(v, axis=1, keepdims=True) - ball - (reach(d) - ball) * each(smooth(level(path) - thick / 2, .4, 2))[:, None]     # above the white, for the eyeball is no perfect ball
        if end:
            gap = each(wide) / 2 * np.maximum(abs(x - np.roll(x, 1)), abs(x - np.roll(x, -1)))      # from a point to its farther neighbor beside it
            low = np.where(upper, .006 + gap ** 2 / 8 / MM, 0)[:, None]     # it runs out right on the white, only so high that the straight edge between two points clears the ball
            high = low + (np.where(upper[:, None], high.clip(low), high) - low) * each(smooth(left, 0, .3))[:, None]
            d = unit(d * (reach(d) + high) + each(way) * (end * shallow(x, each(left), slant))[:, None])
        v = d * (reach(d) + high)
        assert (np.diff(v.reshape(len(path), 44, 3), axis=0) * way[:-1, None]).sum(-1).min() > 0, f'{key} runs backward'
        assert level(v[each((left > 3) | (end == 0))]).min() > -.02, f'{key} cuts into the eyeball'
        assert (np.linalg.norm(v[:, None] - nerve[None], axis=2) - stout).min() > .3, f'{key} cuts into the optic nerve'
        laid[key] = v, path, way, up, across, wide, thick, bend, end
        k = np.argsort(left)
        COURSE[key] = wide.mean(), left[k], pale[k], abs(end)
        flat = each((1 - smooth(thick, .3, .9)) * (1 - smooth(left, 4, 8)))[:, None]    # the thin end is shaded like a sheet
        rim = np.flatnonzero(np.isin(np.arange(len(v)) % 44, (0, 22)) & (flat[:, 0] > 0))
        last = np.arange(len(v) - 44, len(v))[:0 if end > 0 else 44]
        own = np.concatenate([np.arange(len(v)), np.arange(44), last, rim])     # its cut ends get points of their own, or light would break up along their edges (but not the end that lies in the ring), and so does the underside of a sheet along its rim
        normal = normals(v, f) * (1 - flat)
        normal = unit(np.concatenate([normal + sheet * np.where(upper[:, None], flat, -flat), sheet[:44] * (end > 0) - way[0], (sheet * (end < 0) + way[-1])[last], (normal - sheet * flat)[rim]]))    # a thin end is shaded as if its cut were beveled
        f = np.concatenate([np.where(~upper[f[:-84]].all(1, keepdims=True) & np.isin(f[:-84], rim), len(v) + 44 + len(last) + np.searchsorted(rim, f[:-84]), f[:-84]), np.where(f[-84:] < 44, f[-84:] + len(v), f[-84:] + 2 * len(last))])
        steps = (np.arange(len(v)) // 44 + np.arange(len(v)) % 44) % 2 * upper     # too small to see, but they keep the build from thinning
        put(key, name, AROUND, 'muscle', v[own], f, second=(each(pale) - .13 * abs(end) * each(left < fine) * steps)[own], fibre=fibre[own], normal=normal,
            uv=np.stack([(len(laid) - .5 + .47 * x.clip(-1, 1)) / 7, each(left) / left.max()], 1)[own])

    def straight(key, name, turn, lift=0, roll=0, flat=None):
        """A rectus: from its line on the white round the ball, off it at a tangent, and in one curve that only straightens to its place on the ring.
        lift, roll, flat: how the superior one climbs onto the tendon beneath it: mm, radians, and mm behind its line where it no longer bends round the ball."""
        where, wide, lies, tendon, thick, belly = S[key.split('-')[0]]
        first, (goal, face) = spot(turn, where), on_ring(np.array(turn), .1)
        e = unit(goal - first * (first @ goal))
        a = np.linspace(0, 1.3, 1300)[:, None]
        d = np.cos(a) * first + np.sin(a) * e
        ball = (d * (reach(d) + .02 + lift * np.sin(a)))[:np.searchsorted(run(d * reach(d)), lies)]     # the underside
        p1 = ball[-1] + .30 * np.linalg.norm(goal - ball[-1]) * unit(ball[-1] - ball[-2])
        p2, u = p1 + .38 * (goal - p1), np.linspace(0, 1, 500)[1:, None]
        whole = np.concatenate([ball, (1 - u) ** 3 * ball[-1] + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u * u * p2 + u ** 3 * goal])
        k = np.linspace(0, 1, 110) ** 1.25 * run(whole)[-1]
        under, L, aside = fill(whole, k), k[-1], np.cross(first, e)
        to_ring = smooth(k, lies + 5, L - 1)[:, None]
        up = unit(np.cross(along(under), aside)) * (1 - to_ring) + face * to_ring + aside * (roll * smooth(k, .8, 5) * (1 - smooth(k, 9, 20)))[:, None]
        turning = np.linalg.norm(np.diff(along(under), axis=0), axis=1) / np.diff(k)
        assert 1 / turning[2:-2].max() > 11, f'{key} bends more tightly than the eyeball'
        h = edge(k) + (thick - .3) * smooth(k, tendon * .5, L * .5) - (thick - .7) * smooth(k, L * .5, L)
        w = curve(k, [0, tendon, L * .42, L * .75, L], [wide, wide * .94, belly, belly * .8, 4.4]) - corner(k)
        bend = curve(k, [0, 1, flat, lies + 6, L - 7, L], [1 / 12, 1 / 12, 1 / 60, 1 / 60, 1 / 40, 1 / 3]) if flat else curve(k, [0, lies * .6, lies + 6, L - 7, L], [1 / 12, 1 / 12, 1 / 40, 1 / 40, 1 / 3])
        lay(key, name, under + unit(up) * h[:, None] / 2, up, w, h, bend, 1 - smooth(k, tendon * .55, tendon * 1.35) * (1 - smooth(k, L - 7, L - 3)), end=1, fine=tendon * .55 if lift else 1.5)   # the superior one lies in the shade of the lid lifter
        print('CHECK', key, round(float(L), 1), 'mm long,', round(float(w[k < 3].max()), 2), 'wide at the eye,', round(float(k[level(under) > .022 + lift * np.sin(lies / MM)][0]), 1), 'on the eyeball,', where, 'behind the cornea')

    straight('superior-rectus', 'Superior rectus', np.pi / 2, lift=1.3, roll=-.13, flat=3.2)
    straight('inferior-rectus', 'Inferior rectus', -np.pi / 2)
    straight('medial-rectus', 'Medial rectus', np.pi)
    straight('lateral-rectus', 'Lateral rectus', 0)

    def wind(P, M, over):
        """From a point straight to the eyeball and round it to a direction M, `over(mm still to go)` above the white: the path, and its length on the ball."""
        u = unit(P)
        e, g = unit(M - u * (u @ M)), angle(u, M)
        a = np.linspace(0, g, 2000)[:, None]
        d = np.cos(a) * u + np.sin(a) * e
        p = d * (reach(d) + over((g - a) * MM))
        i = np.argmax(np.arctan2((p - P) @ e, (P - p) @ u))                 # where the straight way touches it
        return np.concatenate([P + (p[i] - P) * np.linspace(0, 1, 300)[:-1, None], p[i:]]), run(p[i:])[-1]

    # ---- superior oblique: from beside the ring to the pulley, round the bend in it, and under the superior rectus to the white
    pulley, r = np.array(S['pulley']), 1.7
    where, wide, thick = S['superior oblique']
    M, begin = spot(np.radians(79), where), on_ring(np.array(np.radians(125)), 1.25)[0] - 1.2 * ahead
    before = begin * .35 + pulley * .65 + [-.7, 1.2, 0]
    came, went = unit(pulley - [0, .6, 0] - before), unit(M * 4 - pulley)   # the way it comes in, and the way it goes out
    for _ in range(3):
        inward = np.cross(unit(np.cross(came, went)), came)
        a = np.linspace(0, angle(came, went), 60)[:, None]
        bow = r * (inward * (1 - np.cos(a)) + came * np.sin(a))
        bow = bow + pulley - bow[30]
        tail, lies = wind(bow[-1], M, lambda left: .02 + 0 * left)
        went = unit(tail[1] - tail[0])
    belly = np.concatenate([smooth_path([begin, begin * .72 + pulley * .28 + [-.5, 1.3, 0], before, bow[0] - 3 * came, bow[0]], 300), bow[1:]])
    whole, A = np.concatenate([belly[:-1], tail]), run(belly)[-1]
    L = run(whole)[-1]
    k = np.concatenate([np.linspace(0, A - 7, 50)[:-1], np.linspace(A - 7, A + 2, 46)[:-1], np.linspace(A + 2, L, 60)])
    under, on = fill(whole, k), smooth(k, A - 4, A + 1)[:, None]
    h = curve(k, [0, 6, 18, 28, A - 5, A, A + 6, L - 5, L], [.25, 1.6, thick, 2.4, 1.5, 1.3, .5, .3, .3]) - .3 + edge(L - k)
    w = curve(k, [0, .9, 6, 18, 28, A - 5, A, A + 6, L - 5, L - 1.2, L], [1.2, 2.2, 3.2, 4.6, 4.2, 1.9, 1.6, 2.6, 6.0, wide, wide]).clip(0, wide) - corner(L - k)
    up = np.array([-1, .8, 0]) * (1 - on) + unit(under) * on
    up = unit(up - along(under) * (up * along(under)).sum(1, keepdims=True))
    lay('superior-oblique', 'Superior oblique and its pulley', under + up * h[:, None] / 2 * smooth(k, A - 1, A + 3)[:, None], up, w, h, curve(k, [0, A, A + 8, L], [0, 0, 1 / 12, 1 / 12]), 1 - smooth(k, 2, 6) * (1 - smooth(k, A - 14, A - 6)), end=-1, slant=.8)
    edges = sorted((run(laid['superior-oblique'][0].reshape(len(k), 44, 3)[(k >= A) & (L - k > .9), c])[-1] + .9 for c in (0, 22)), reverse=True)
    print('CHECK superior-oblique', round(float(A - r * angle(came, went) / 2), 1), 'mm to the pulley, from there', np.round(edges, 1), 'to the white,', round(float(lies), 1), 'on the eyeball,', round(float(w[L - k < 3].max()), 2), 'wide there,', where, 'behind the cornea')
    way = unit(came + went)                                                 # the pulley: a loop round the bend, open toward the bone it is fixed to
    away = unit(np.array([-.6, .5, .6]) - way * (way @ np.array([-.6, .5, .6])))
    a = np.linspace(-.25, np.pi + .25, 40)[:, None]
    put('superior-oblique', 'Superior oblique and its pulley', AROUND, 'pulley', *strap(pulley + 1.55 * (np.cos(a) * np.cross(way, away) - np.sin(a) * away), np.tile(way, (40, 1)), .8, 3.0, sides=20)[:2])

    # ---- inferior oblique: from the floor of the socket under the inferior rectus and round to the macula, at which its line on the white points
    where, wide, thick = S['inferior oblique']
    a = np.radians(-20)
    out = unit([np.cos(a), np.sin(a), 0] - fovea * (fovea[:2] @ [np.cos(a), np.sin(a)]))
    a = S['macula'] / 2 / INNER + (where + wide / 2) / MM
    whole, _ = wind(np.array(S['inferior oblique from']), np.cos(a) * fovea + np.sin(a) * out, lambda left: .02 + 5.4 * (1 - np.cos(((left - 4.5) / MM).clip(0, 1.6))))
    L = run(whole)[-1]
    k = np.linspace(0, L, 110)
    under = fill(whole, k)
    h = curve(k, [0, 8, L * .45, L - 6, L - 1.5, L], [1.39, 2.2, thick, 1.2, .3, .3]) - .3 + edge(L - k)
    w = curve(k, [0, 8, L * .45, L - 6, L - 1.2, L], [3.3, 5.0, 6.6, 7.4, wide, wide]) - corner(L - k)
    up = unit(unit(under) - np.cross(along(under), unit(under)) * (.24 * smooth(L - k, 6, 14) * (1 - smooth(L - k, 20, 28)))[:, None])   # tilted where it passes under its neighbor
    lay('inferior-oblique', 'Inferior oblique', under + up * h[:, None] / 2, up, w, h, curve(k, [0, 6, 16, L], [0, 1 / 30, 1 / 13, 1 / 12]), 1 - smooth(k, .8, 2.5) * (1 - smooth(k, L - 4, L - 1.5)), end=-1)
    near = angle(unit(laid['inferior-oblique'][0]), fovea).min() * MM - S['macula'] / 2 / INNER * MM
    print('CHECK inferior-oblique', round(float(L), 1), 'mm long,', round(float(w[L - k < 3].max()), 2), 'wide at the eye,', round(float(L - k[level(under) < .1][0]), 1), 'on the eyeball, ends', round(float(near), 1), 'from the macula')

    # ---- lifter of the upper lid
    begin = on_ring(np.array(np.radians(80)), 1.25)[0] - .8 * ahead
    path = smooth_path([begin, begin * .7 + np.array([-5.4, 16.4, -11]) * .3 + [0, 1.2, 0], [-5.6, 15.6, -11], [-3.2, 16.8, -2], [-1.7, 16.6, 6], [-1.0, 14.6, 11.4]], 100)
    u = np.linspace(0, 1, 100)
    lay('levator', 'Lifter of the upper lid (levator palpebrae superioris)', path, np.stack([0 * u, 1 + 0 * u, np.interp(u, [0, .33, .67, 1], [0, 0, .35, .8])], 1), curve(u, [0, .02, .3, .6, .82, .96, 1], [1.4, 2.8, 6.0, 9.5, 15, 20, 17]), curve(u, [0, .4, .65, .85, 1], [.8, S['levator thick'], 1.3, .5, .2]) * np.interp(u, [0, .12], [.35, 1]),
        curve(u, [0, .4, .75, 1], [0, 0, 1 / 17, 1 / 17]), 1 - smooth(u, .05, .12) * (1 - smooth(u, .62, .8)))

    def rises(low, high):
        """How far one muscle comes up through the underside of another that covers it, in mm: below 0 it lies beneath it everywhere."""
        p, (_, path, way, up, across, wide, thick, bend, *_) = laid[low][0], laid[high]
        i = np.argmin(((p[:, None] - path[None]) ** 2).sum(2), 1)
        q, R = p - path[i], 1 / np.maximum(bend[i], 1e-4)
        x, y = (q * across[i]).sum(1), (q * up[i]).sum(1) + R               # undo the bend from side to side
        covered = (abs((q * way[i]).sum(1)) < .6) & (abs(np.arctan2(x, y) * R) < wide[i] / 2) & (np.hypot(x, y) - R < thick[i] / 2 + 1)
        return (np.hypot(x, y) - R + thick[i] / 2)[covered].max()

    for low, high in (('superior-oblique', 'superior-rectus'), ('superior-rectus', 'levator'), ('inferior-rectus', 'inferior-oblique'), ('inferior-oblique', 'lateral-rectus')):
        print('CHECK', low, 'lies', round(-float(rises(low, high)), 2), 'mm or more beneath', high)
        assert rises(low, high) < 0, f'{low} comes up through {high}'

    def inside(d, key):
        """For directions on the white: how many mm they lie inside the outline of a muscle's end (negative: outside), and how high its upper side is there."""
        v, path, *_, thick, _, end = laid[key]
        v, path, thick = v.reshape(-1, 44, 3)[::end], path[::end], thick[::end]
        n = np.argmax(level(path) - thick / 2 > 1)                          # from here on it has left the eyeball
        line, p = unit(np.concatenate([v[n::-1, 0], v[0, 1:22], v[:n + 1, 22]])) * MM, d * MM
        far = np.full(len(d), np.inf)
        for a, b in zip(line, np.roll(line, -1, 0) - line):
            off = p - a - ((p - a) @ b / (b @ b)).clip(0, 1)[:, None] * b
            size = np.linalg.norm(off, axis=1)
            far = np.where(size < abs(far), size * end * np.sign((np.cross(b, off) * d).sum(1)), far)
        i = np.argmin(((p[:, None] - path[None]) ** 2).sum(2), 1)
        return far, level(path[i]) + thick[i] / 2

    # ---- the wall: sclera, choroid, retina
    limb = lambda d: rim_angle(np.arctan2(d[:, 1], d[:, 0]))
    canal = 1.02
    cols = 240
    d, f = back_layer(limb, 90, cols, np.linspace(.02, .55, 26))
    q = len(f) // 2 - cols // 2                                             # every other square is cut the other way, or the shade would look combed
    (a, low, c), b_ = f[:q].T.copy(), f[q:2 * q, 2].copy()
    odd = (a // cols + a) % 2 == 1
    f[:q][odd], f[q:2 * q][odd] = np.stack([a, low, b_], 1)[odd], np.stack([b_, low, c], 1)[odd]
    d, hole = snap(d, f, canal)
    within = lambda d: np.max([*(inside(d, key)[0] for key in laid if key != 'levator'), (foot - angle(d, to_disc)) * MM], 0)
    row = np.append(np.repeat(np.arange(len(d) // cols), cols), -1)         # counted from the back pole
    check = (row + np.arange(len(d))) % 2 * .5
    d, f, of, row, w = carve(d, f, within(d), row)                          # cut along the outlines of the tendons and of the nerve
    hole = hole[of]
    ends = [inside(d, key) for key in laid if key != 'levator']
    thin = np.max([*(np.where(top < .32, deep, -9) for deep, top in ends), (foot - angle(d, to_disc)) * MM], 0)
    under = (w[f].sum(1) > 0) & (thin[f].min(1) > -.02)                     # beneath the thin end of a tendon, or the foot of the nerve
    check = np.where(w > 0, 0, np.where(w == 0, .25, np.append(check, np.zeros(len(d) - len(check)))))
    check[np.intersect1d(f[under], f[~under])] = .25
    turn, out = np.arctan2(d[:, 1], d[:, 0]), d * reach(d)
    far, high = seat(turn, 0) + np.array([[-.006], [.002]])
    out = np.where((row == row.max())[:, None], np.stack([far * np.cos(turn), far * np.sin(turn), high], 1), out)     # it begins under the rim of the cornea
    lean = np.arctan2(*seat(turn, S['sclera front'])) + .003 - limb(d)      # and its front edge is cut at a slant, so that it lies against the cut edge of the cornea, a hair behind it
    slope = unit(d + (lean / d[:, 2] * (1 - smooth(front_angle(d) - limb(d), 0, .16)))[:, None] * unit(d * [1, 1, 0]))
    b = layer(f[~hole], out, slope * (reach(slope) - scl(slope)), whole=f, uv=chart(d, AHEAD, MAP_FRONT), row=row, check=check)
    sheet, seam, last = len(b['v']) // 2, np.searchsorted(angle(d[:-1:cols], fovea), .95), row.max()      # its picture closes in a point behind: from the seam on it gets one plain color instead
    outer, plain = (b['f'] < sheet).all(1), (b['row'][b['f']] <= seam).all(1)
    under = np.append(under[~hole], np.zeros(len(b['f']) - (~hole).sum(), bool))
    cut = ~outer & (b['row'][b['f']] == last).all(1)                        # the front edge, against which the cornea lies: white too, and lit as the face it is
    above = np.arange(2 * sheet) < sheet
    b['second'] = np.where(b['row'] == seam, .5, np.where(b['row'] == last, np.arange(2 * sheet) % 2 * .5, b['check'])) * (above | (b['row'] == last))     # keeps the build from thinning the points where the muscles throw their shade, and those of edge and seam
    for tissue, mine in (('white', outer & ~plain & ~under), ('white', outer & ~plain & under), ('plain white', outer & plain & ~under), ('plain white', outer & plain & under), ('white', cut), ('fusca', ~outer & ~cut)):    # what lies beneath a muscle's end has points of its own, or its dark would leak out beside the muscle
        used, g = np.unique(b['f'][mine], return_inverse=True)
        put('sclera', 'White of the eye (sclera)', WALL, tissue, b['v'][used], g.reshape(-1, 3), second=b['second'][used], uv=b['uv'][used], normal=None if mine is cut else b['normal'][used])
    d, f = back_layer(lambda d: ora(d, .6), 110, 220, np.linspace(.02, .55, 34))
    d, hole = snap(d, f, canal)
    skin = reach(d) - scl(d) - .02
    wall('choroid', 'Choroid', 'choroid', 'choroid lining', layer(f[~hole], d * skin, d * (skin - cho(d)), whole=f, uv=chart(d, fovea, MAP_BACK)))
    half_macula = S['macula'] / 2 / INNER
    d, f = back_layer(ora, 130, 330, np.concatenate([np.linspace(.004, half_macula, 26), np.linspace(half_macula, .62, 34)[1:]]))
    d, hole = snap(d, f, .98)
    r = angle(d, fovea) * INNER
    thick = np.interp(front_angle(d), [1.0, np.pi - 9 / INNER, np.pi], [S['retina front'], S['retina half way'], S['retina back']])
    pit = S['fovea'] / 2
    thick = thick + .09 * np.exp(-((r - pit * 1.35) / (pit * .6)) ** 2) - .12 * np.exp(-(r / (pit * .55)) ** 2)
    far = off_disc(d)
    cup = S['cup wide'] / S['disc width']
    dish = S['cup'] * (1 - smooth(far, cup * .35, cup * 1.35)) - .10 * np.exp(-((far - .85) / .22) ** 2)  # the cup, and the rim round it
    outer = reach(d) - scl(d) - cho(d) - .05
    inner = outer - thick[:, None] + (dish * (far < 1.8))[:, None]
    uv = chart(d, fovea, MAP_BACK)
    middle = (r[f] < S['macula'] / 2 + 1e-3).all(1)
    for key, name, mine in (('retina', 'Retina', ~hole & ~middle), ('macula', 'Macula', middle), ('optic-disc', 'Optic disc', hole)):
        wall(key, name, 'sheath' if key == 'optic-disc' else 'pigment', 'retina', layer(f[mine], d * (outer + (.6 if key == 'optic-disc' else 0)), d * inner, whole=f, uv=uv))

    # ---- cornea, and the thin film over the white
    cols = 96
    turn = np.arange(cols) / cols * 2 * np.pi
    rim = rim_at(turn) + .03
    k = np.append(np.linspace(0, 1 - 1 / limbus, 41), np.linspace(1 - 1 / limbus, 1, len(FADE) + 1)[1:])[1:, None]
    r = (k * rim).ravel()
    ring = lambda r, w: np.stack([r * np.tile(np.cos(turn), len(r) // cols), r * np.tile(np.sin(turn), len(r) // cols), w], 1)
    disc = lambda r, w, mid: np.concatenate([ring(r, w), [[0, 0, mid]]])
    f = polar(len(k), cols)
    drop = np.repeat((forward(rim, turn) - (TIP - rise(rim, S['cornea radius'])))[None], len(k), 0).ravel() * np.repeat(k ** 6, cols, 1).ravel()
    top = TIP - rise(r, S['cornea radius']) + drop + .015 * smooth(np.repeat(k, cols, 1).ravel(), .94, 1)  # its rim lies on the white
    deep = S['cornea middle'] + (S['cornea edge'] - S['cornea middle']) * np.repeat(k ** 2, cols, 1).ravel()
    b = layer(f, disc(r, top, TIP), disc(r * .985, top - deep, TIP - S['cornea middle']))
    row = np.append(np.arange(len(r)) // cols, 0)[np.arange(len(b['v'])) % (len(r) + 1)]
    ring_of = np.where(np.arange(len(b['f'])) < len(f), row[b['f']].min(1) - 39, -1).clip(-1)    # over its outermost mm, from row 39 on, the front turns white, ring by ring
    ring_of[len(f):] = -2                                                   # its back and its cut edge
    for i in range(-2, len(FADE)):
        used, g = np.unique(b['f'][ring_of == i], return_inverse=True)
        put('cornea', 'Cornea', FRONT, f'cornea edge {i}' if i >= 0 else ('cornea back', 'cornea')[i], b['v'][used], g.reshape(-1, 3), second=row[used] % 2. * (row[used] >= 39), normal=b['normal'][used])   # `second` keeps the build from moving the points of the rings
    cols = 192
    turn = np.arange(cols) / cols * 2 * np.pi
    a = rim_angle(turn) + np.append(np.linspace(-.01, .59, 40), [.633, .677, .72])[:, None]
    d = rays(AHEAD, a, turn)[:-1]
    f = polar(len(a), cols)[:-cols]
    lift = np.interp((a - rim_angle(turn)).ravel(), [-.01, .03, .3, .70, .72], [.03, .08, .10, .10, -.02])[:, None]     # behind it dips into the white
    for key in laid:                                                        # it passes over the thin first mm of the tendons; where they grow thicker they come out of it
        if 'rectus' in key:
            within, top = inside(d, key)
            lift = np.maximum(lift, (np.minimum(top + .05, .15) * smooth(within, -.6, 0) * (lift[:, 0] > .09))[:, None])
    b = layer(f, d * (reach(d) + lift), d * (reach(d) + lift - np.interp((a - rim_angle(turn)).ravel(), [-.01, .04], [0, .05])[:, None]), uv=chart(d, AHEAD, MAP_FRONT))      # thinned to nothing in front, where its cut edge would shine
    b['f'] = b['f'][(b['f'] % len(d) // cols).max(1) > 0]                     # so it needs no wall there: its two sides meet in one line
    ring_of = ((b['f'] % len(d) // cols).min(1) - (len(a) - 1 - len(THIN))).clip(-1, len(THIN) - 1)
    for i in range(-1, len(THIN)):
        used, g = np.unique(b['f'][ring_of == i], return_inverse=True)
        put('conjunctiva', 'Conjunctiva', FRONT, f'film edge {i}' if i >= 0 else 'film', b['v'][used], g.reshape(-1, 3), uv=b['uv'][used] if i < 0 else None, normal=b['normal'][used])

    # ---- iris: a disc with a wavy ridge, strands and pits (the same relief as in its picture), lying on the lens
    relief = np.load(f'{HERE}/tmp/iris-relief.npy')                         # [out from the pupil, around]
    pupil, root = S['pupil'] / 2, S['iris width'] / 2 - .1
    lens_top = TIP - S['cornea middle'] - S['chamber depth']
    cols = 512
    turn = np.arange(cols) / cols * 2 * np.pi
    k = np.linspace(0, 1, 97)[:, None]
    r = (pupil + k * (root - pupil)).repeat(cols, 1)
    slope = lens_top - rise(np.array(pupil), S['lens front radius'], 0) + .07
    lie = slope + (EDGE - 1.25 - slope) * k ** 1.25 + .16 * np.sin(np.pi * k)
    rows = relief[np.rint(k[:, 0] * (len(relief) - 1)).astype(int)][:, np.rint(turn / 2 / np.pi * relief.shape[1]).astype(int) % relief.shape[1]]
    body = S['iris thick'] * np.interp(k, [0, .04, .28, .75, 1], [.45, .8, 1.2, .9, .5])
    lip = .5 * body * np.interp(k, [0, .05], [1, 0])                        # the rounded lip of the pupil
    ax, ay = S['pupil aside']
    at = lambda r, w: np.stack([r * np.cos(turn) + ax * (1 - k), r * np.sin(turn) + ay * (1 - k), np.broadcast_to(w, r.shape)], -1).reshape(-1, 3)
    f = polar(len(k), cols)[:-cols]
    folds = .045 * np.cos(turn * 88 + .6 * np.sin(5 * turn)) * smooth(k, .1, .8)   # its back is black, with shallow folds that run outward
    wall('iris', 'Iris', 'iris', 'pigment', layer(f, at(r, lie + body - lip + rows), at(r, lie + lip + folds), uv=at(r, 0)[:, :2] / 2 / 6.3 + .5), FRONT)

    # ---- drainage ring: the sieve in the corner between cornea and iris, and the canal behind it
    cols = 192
    turn = np.arange(cols + 4) / cols * 2 * np.pi                           # a little more than once round, so that the ends lie in each other
    loop = lambda r, w: np.stack([r * np.cos(turn), r * np.sin(turn) * .985, np.full(len(turn), w)], 1)
    for tissue, r, w, wide, thick in (('mesh', limbus + .10, EDGE - .86, .6, .14), ('drain', limbus + .42, EDGE - .82, .3, .2)):
        p = loop(r, w)
        out = unit(p * [1, 1, 0])
        v, f, _, _ = strap(p, out + [0, 0, .55], wide, thick, sides=14, power=2.2)
        across = np.cos(np.arange(14) / 14 * 2 * np.pi)
        put('drainage-ring', 'Drainage ring', FRONT, tissue, v, f, uv=np.stack([np.repeat(turn / 2 / np.pi * 15, 14), np.tile(.5 + .5 * np.sign(across) * abs(across) ** (2 / 2.2), len(p))], 1))

    # ---- ciliary body: a dark ring whose front half is thrown into folds
    n = S['processes']
    cols = n * 20
    turn = np.arange(cols) / cols * 2 * np.pi
    start = CILIARY
    end = ora(rays(AHEAD, np.full((1, cols), 1.), turn)[:-1], .6)
    k = np.linspace(0, 1, 84)[:, None]
    a = start + k * (end - start)
    d = rays(AHEAD, a, turn)[:-1]
    s = ((a - start) * MM).ravel()                                          # mm back from its front edge
    long, short = S['folds long'], S['small folds long']
    off = np.tile(off_crest(turn), len(a))
    large = (1 - off ** np.interp(s, [.7, long * 1.2], [4, 1.4])) * np.tile(.91 + .09 * np.sin(17 * turn), len(a))    # side by side like a ruff; they narrow behind
    small = (1 - ((1 - off) / .4) ** 2).clip(0) * np.tile(.34 + .1 * np.sin(13 * turn), len(a))     # one between every two
    fold = smooth(s, .02, .3) * (1 - smooth(s, long * .55, long * 1.25))    # highest in front, beside the lens
    base = S['ciliary thick'] * np.interp(s, [0, .25, 1.0, long, long * 1.7, 7], [1.15, 1.3, 1, .68, .24, .12])
    skin = reach(d) - scl(d) - .02
    crest = np.maximum(fold * large, smooth(s, .5, .9) * (1 - smooth(s, .5 + short, .8 + short)) * small)
    streak = .03 * (1 - fold) * (.5 + .5 * np.cos(n * np.tile(turn, len(a))))
    f = polar(len(a), cols)[:-cols]
    inward = unit(-unit(d * [1, 1, 0]) - .25 * AHEAD)                       # the folds point in, toward the lens, and a little back
    back = d * (skin - (base + streak)[:, None]) + inward * (S['folds high'] * crest)[:, None]
    tip = np.stack([(root - .1) * np.cos(turn), (root - .1) * np.sin(turn), np.full(cols, EDGE - 1.25 + S['iris thick'] / 4)], 1)
    back = back + np.tile(tip - back[:cols], (len(a), 1)) * (1 - smooth(s, 0, .4))[:, None]     # in front it reaches in to the root of the iris, which it overlaps
    print('CHECK from the lens to the folds', round(float(np.linalg.norm(back[:, :2], axis=1)[crest > .8].min() - S['lens width'] / 2), 2), 'mm; about 0.75 in Rathaur 2026')
    way = unit(np.gradient(back.reshape(len(a), cols, 3), axis=0)).reshape(-1, 3)
    b = layer(f, d * skin, back, second=0 * s, fibre=way, uv=chart(d, AHEAD, MAP_FOLDS))
    b['uv'][:len(b['v']) // 2] = .5                                         # its outer face is plain, like the middle of its picture
    put('ciliary-body', 'Ciliary body', FRONT, 'ciliary', **pick(b))

    # ---- lens, and the threads that hold it
    cols = 160
    turn = np.arange(cols) / cols * 2 * np.pi
    R = S['lens width'] / 2
    k = np.sin(np.linspace(0, np.pi / 2, 57))[1:, None]
    r = (R * k).repeat(cols, 1).ravel()
    front, behind = rise(np.array(R), S['lens front radius'], -4), rise(np.array(R), S['lens back radius'], -2.5)
    soft = np.sqrt((1 - (r / R) ** 6).clip(0))
    room = S['lens thick'] - 0
    split = room * .42                                                      # the front half is the flatter one
    waist = lens_top - split
    top = waist + split * (1 - rise(r, S['lens front radius'], -4) / front * .55) * soft
    low = waist - (room - split) * (1 - rise(r, S['lens back radius'], -2.5) / behind * .72) * soft
    disc = lambda r, w, mid: np.concatenate([np.stack([r * np.tile(np.cos(turn), len(k)), r * np.tile(np.sin(turn), len(k)), w], 1), [[0, 0, mid]]])
    put('lens', 'Lens', BACK, 'lens', **pick(layer(polar(len(k), cols), disc(r, top, lens_top), disc(r, low, lens_top - room))))
    rng = np.random.default_rng(3)
    threads = []
    lanes = [0, 2, 0, 2, 1, 2, 0, 2, 0]                                     # to the front of the lens, its edge, its back: about 45, 10 and 45 in a hundred
    for i in range(n * S['threads']):
        lane = lanes[i % len(lanes)]
        t = (i / S['threads'] + rng.uniform(-.25, .25)) / n * 2 * np.pi
        q = rays(AHEAD, np.array([[start + (.9 + 1.5 * lane / 2 + rng.uniform(-.25, .25)) / MM]]), np.array([t]))[:1]
        far_end = (q * (reach(q) - scl(q) - 1.0))[0]
        t2 = t + rng.uniform(-.03, .03)
        hold = [(R - .32 - rng.uniform(0, .25), .62), (R - .02, rng.uniform(-.2, .2)), (R - .32 - rng.uniform(0, .25), -.72)][lane]
        fork = rng.uniform(.38, .62)
        middle = None
        for spread in (-1, 0, 1):
            t3, back_a_bit = t2 + spread * rng.uniform(.010, .026), rng.uniform(0, .16)
            near_end = np.array([(hold[0] - back_a_bit) * np.cos(t3), (hold[0] - back_a_bit) * np.sin(t3), waist + hold[1] * (1 + .10 * back_a_bit)])
            middle = far_end + (near_end - far_end) * fork if middle is None else middle
            threads.append(tube(np.linspace(middle, near_end, 3), np.array([.62, .5, .42]) * S['thread'] / 2, sides=3))
        threads.append(tube(np.linspace(far_end, middle, 3), np.array([1, .85, .6]) * S['thread'] / 2, sides=4))
    put('lens-fibers', 'Threads that hold the lens (zonular fibers)', FRONT, 'thread', *join(*threads))
    turn = np.arange(120) / 120 * 2 * np.pi
    for mm, rise_ in ((.9, .62), (2.4, -.72)):                              # a faint veil, so that from afar they do not break up into dots
        q = rays(AHEAD, np.full((1, 120), start + mm / MM), turn)[:-1]
        p = np.stack([q * (reach(q) - scl(q) - 1.0), np.stack([(R - .4) * np.cos(turn), (R - .4) * np.sin(turn), np.full(120, waist + rise_)], 1)])
        put('lens-fibers', 'Threads that hold the lens (zonular fibers)', FRONT, 'thread veil', *join(grid(p, wrap=True), grid(p, wrap=True, flip=True)))

    # ---- vitreous: the clear filling, dented in front where the lens sits
    cols = 128
    turn = np.arange(cols) / cols * 2 * np.pi
    rows = []
    for r in np.linspace(.15, R * .93, 22):                                 # the dent
        rows.append(np.stack([r * np.cos(turn), r * np.sin(turn), np.full(cols, lens_top - room - .12 + (room - split) * (1 - np.sqrt(1 - (r / R) ** 2)) * .8)], 1))
    for a in np.concatenate([np.linspace(at_front + .30, 1.2, 12), np.linspace(1.24, np.pi - .02, 60)]):
        d = rays(AHEAD, np.full((1, cols), a), turn)[:-1]
        rows.append(d * (reach(d) - scl(d) - cho(d) - np.interp(a, [.8, 1.0, 1.25, 1.4], [1.9, .8, .45, .5])[()]))
    put('vitreous', 'Vitreous body', BACK, 'gel', *solid(np.array(rows[::-1])))

    # ---- tear gland: a large lobe above the outer edge of the lid lifter's tendon and a small one below it, grown together beyond that edge
    long, broad, *high = S['tear gland']
    way = np.radians(S['tear gland at'])
    cols, rng = 160, np.random.default_rng(5)
    k = np.linspace(0, 1, 49)[1:, None]
    turn = np.arange(cols) / cols * 2 * np.pi
    p, q = np.append(k * np.cos(turn), 0), np.append(k * np.sin(turn), 0)
    lumps = np.stack(np.meshgrid(np.arange(-7, 8) * 1.45, np.arange(-5, 6) * 1.3), -1).reshape(-1, 2) + rng.uniform(-.55, .55, (165, 2))
    for size, high, floor, r in ((1, high[0], [14.9, 17.4], 19.5), (.74, high[1], [12.9, 12.9], 14.4)):   # above the tendon, below it; r: how far out its middle lies
        x, y = p * long / 2 * size, q * broad / 2 * size                    # mm along it and across it
        around, off = way[0] + x / r, way[1] - y / r * (1 - .22 * p)
        d = np.stack([np.sin(off) * np.cos(around), np.sin(off) * np.sin(around), np.cos(off)], 1)
        near = np.sqrt((((np.stack([x, y], 1)[:, None] - lumps) ** 2).sum(2)).min(1))
        body = high / 2 * (1 - np.hypot(p, q) ** 2.4).clip(0) ** .55
        middle = np.interp(around, np.radians([38, 58]), floor) + high / 2   # the large lobe dips down to the small one beyond the edge of the tendon
        top = body * (.90 + .16 * np.sqrt((1 - (near / 1.05) ** 2).clip(0)))
        b = layer(polar(len(k), cols), d * (middle + top)[:, None], d * (middle - body)[:, None])
        put('tear-gland', 'Tear gland', AROUND, 'tear gland', b['v'], b['f'])


def pick(b):
    return {k: b[k] for k in ('v', 'f', 'second', 'fibre', 'uv', 'normal') if k in b}
