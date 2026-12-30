"""The human ear, a right one, from the shell to the hair cells, in life size and in its true places: x inward to the middle of the head, -y forward, z up, in mm.
The bone, the ear bones, the drum and the hollow of the inner ear come from the scan of one donor (OpenEar, specimen ZETA), the shell from the head of the FABIAN
data base; muscles, tubes, cartilage, nerves, soft canals and everything inside the cochlea are drawn along lines read in that scan, with measured sizes.
Each kind of shape has a module of its own that writes tmp/*.npz. Before models/inside/build.sh ear run them from the project folder, each with
python3 models/inside/ear/..., in this order: inner.py .1, soft.py, middle.py, canal.py, bone.py .2, nerves.py, outer.py .34, corti.py, paint.py."""
import json, os
import numpy as np

from frame import AX, BONE_FACE, O, SECTION, SIDE_LOW, SIDE_SIZE, SIDES, SPLIT, U, W

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES, RULES = [], []
# simplify.mjs thins by the name of a tissue and knows only its own names, so what must stay finer borrows one of those
FINE = {'capsule': 'brainstem', 'hollow': 'hypothalamus', 'cut capsule': 'iris', 'cut rim': 'sclera', 'upper duct': 'lung', 'middle duct': 'thymus', 'lower duct': 'gland', 'canal cut': 'airway', 'ear bone': 'cornea', 'tall cell': 'tooth', 'low cell': 'cartilage'}
CREDIT = "Bone, ear bones, eardrum and inner ear: D. Sieber and others, The OpenEar library of 3D models of the human temporal bone based on computed tomography and micro-slicing, Scientific Data 2019;6:180297, specimen ZETA, https://zenodo.org/records/1473724, CC BY 4.0, repacked by geemod01/temporal-bone-atlas; turned to the position of the head and changed for this project. Shell: F. Brinkmann and others, The FABIAN head-related transfer function data base, TU Berlin 2017, https://doi.org/10.14279/depositonce-5718.5, CC BY 4.0; right ear cut out, given a thickness and changed. Soft canals and sacs after S.-A. Ahmadi and others, IE-Map, Scientific Reports 2021;11:3293, https://github.com/pydsgz/IEMap, and R. David and others, Scientific Reports 2016;6:32772, https://pmc.ncbi.nlm.nih.gov/articles/PMC5015051/, both CC BY 4.0; turned, scaled and bent to fit. Outline of the oval window and cells of the spiral organ drawn after plates in Gray's Anatomy, 20th edition, 1918."
PIC = lambda name: f'{HERE}/tmp/{name}.png'
TISSUE = {  # sRGB color, roughness, opacity, picture. Colors measured in photographs (research/inside/ear/swatches.json) unless the page says otherwise
    'shell skin': ['#ffffff', .50, 1, PIC('skin')], 'ear cartilage': ['#c9b7b3', .38], 'canal skin': ['#ffffff', .32, 1, PIC('skin')], 'canal back': ['#b98a78', .42], 'canal cut': ['#d9a793', .40],
    'drum': ['#ffffff', .22, .5, PIC('drum')], 'light': ['#fbf7ee', .4, .3], 'light edge': ['#f7f0e6', .4, .3], 'drum rim': ['#cdb5a5', .36], 'ear bone': ['#dfc2a6', .32], 'ear muscle': ['#7d352d', .40],
    'tube lining': ['#ab6a58', .28], 'tube wall': ['#d3b9aa', .36], 'cut bone': ['#ffffff', .48, 1, PIC('bone-face')], **{t: ['#ffffff', .50, 1, PIC('bone-sides')] for t in SIDES}, 'outer bone': ['#dfc6ae', .48], 'lined bone': ['#b58673', .38], 'lining vessel': ['#8a3230', .34], 'canal bone': ['#dcc2a8', .45], 'dense bone': ['#e6cfb6', .42],
    'capsule': ['#e4cfb8', .42], 'hollow': ['#c5b0a0', .40], 'window skin': ['#cda695', .28], 'cut capsule': ['#ffffff', .48, 1, PIC('cochlea-section')], 'cut rim': ['#ead6bf', .48],
    'upper duct': ['#7f9fb4', .34], 'middle duct': ['#b98fa3', .34], 'lower duct': ['#8fa57f', .34], 'organ strip': ['#d08a50', .40], 'soft wall': ['#7ba6bf', .24], 'sense': ['#d98f4c', .38], 'jelly': ['#cfe0ea', .2, .5], 'crystals': ['#f1efe6', .55],
    'ear nerve': ['#e8cf82', .42], 'nerve ends': ['#f0dfa6', .45],
    'shelf bone': ['#e2ccb0', .48], 'cushion': ['#cfa596', .40], 'floor': ['#c9cda6', .36], 'inner hair cell': ['#dc9447', .34], 'outer hair cell': ['#c4604f', .34], 'hairs': ['#f3ead4', .40], 'pillar': ['#8aa2b6', .36], 'holding cell': ['#ad98a6', .38],
    'tall cell': ['#a596ab', .38], 'low cell': ['#b5a2aa', .38], 'plate': ['#cbbfc2', .36], 'nerve fiber': ['#e8cf82', .42], 'flap': ['#d5e6ec', .16, .4],
}
TISSUE = {FINE.get(k, k): v for k, v in TISSUE.items()}
CORTI, INSIDE, INNER, MIDDLE, BONE, OUTER = 'Organ of Corti', 'Inside the inner ear', 'Inner ear', 'Middle ear', 'Bone', 'Outer ear'
NAMES = {k: v['name'] for k, v in json.load(open('research/inside/parts-to-describe.json'))['ear'].items()}
FACTS = json.load(open('research/inside/ear.json'))['parts']
fact = lambda part, label: next(f for f in FACTS[part]['facts'] if f['label'] == label)
FRONTS = ['temporal-bone', 'ear-canal', 'ear-cartilage', 'cochlea', 'vestibule', 'semicircular-canals', 'cochlear-ducts', 'hearing-organ']      # these come in two halves
GROUP = {**dict.fromkeys(['outer-ear', 'ear-cartilage'], OUTER), **dict.fromkeys(['temporal-bone-front', 'ear-canal-front', 'ear-cartilage-front'], BONE),
         **dict.fromkeys(['ear-canal', 'eardrum', 'hammer', 'anvil', 'stirrup', 'tensor-tympani', 'stapedius', 'hearing-tube'], MIDDLE),
         **dict.fromkeys(['temporal-bone', 'cochlea', 'vestibule', 'semicircular-canals', 'soft-canals', 'utricle-saccule', 'cochlear-ducts', 'hearing-organ', 'hearing-nerve', 'balance-nerve', 'facial-nerve', 'chorda-tympani'], INNER),
         **dict.fromkeys(['cochlea-front', 'vestibule-front', 'semicircular-canals-front', 'cochlear-ducts-front', 'hearing-organ-front'], INSIDE),
         **dict.fromkeys(['inner-hair-cells', 'outer-hair-cells', 'supporting-cells', 'basilar-membrane', 'covering-membrane', 'hearing-fibers', 'hearing-organ-slice'], CORTI)}
UP_CLOSE = ['inner-hair-cells', 'outer-hair-cells', 'supporting-cells', 'basilar-membrane', 'covering-membrane', 'hearing-fibers', 'hearing-organ-slice']
LABYRINTH = ['cochlea', 'vestibule', 'semicircular-canals', 'soft-canals', 'utricle-saccule', 'cochlear-ducts', 'hearing-organ']
with_fronts = lambda parts: parts + [f'{p}-front' for p in parts if p in FRONTS]
LID = (SPLIT, 13.6)                                                          # the front half of the bone folds up about this line (y, z), like a lid
STAY = [0, 0, 0]
from_side = lambda az: np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0])      # to the viewer's right, seen from there
move = lambda *q: [round(float(x), 2) for x in np.sum(q, axis=0)]
OPEN = -U * [1, 1, 0]                                                        # the way the cut face of the cochlea looks
LEAF = [AX[0], AX[1], 0]                                                     # the line it folds down about

PAGE = {
    'order': 12.5, 'title': 'The human ear', 'kicker': 'A right ear', 'blurb': 'A right ear, from the shell to the hair cells.',
    'camera': {'azimuth': -30, 'elevation': 8, 'fov': 24}, 'context': .05,
    'groups': [CORTI, INSIDE, INNER, MIDDLE, BONE, OUTER],
    'label': ['outer-ear', 'eardrum', 'cochlea', 'ear-canal', 'hammer', 'anvil', 'stirrup', 'semicircular-canals', 'hearing-tube', 'hearing-nerve', 'temporal-bone', 'ear-cartilage', 'facial-nerve', 'balance-nerve', 'vestibule', 'chorda-tympani', 'tensor-tympani', 'stapedius',
              'soft-canals', 'utricle-saccule', 'cochlear-ducts', 'hearing-organ', 'inner-hair-cells', 'outer-hair-cells', 'covering-membrane', 'basilar-membrane', 'supporting-cells', 'hearing-fibers'],
    'short': {'chorda-tympani': 'Taste branch', 'ear-cartilage': 'Cartilage', 'tensor-tympani': 'Hammer muscle', 'stapedius': 'Stirrup muscle', 'temporal-bone': 'Temporal bone', 'cochlear-ducts': 'Three ducts', 'hearing-fibers': 'Nerve fibers'},
    'appears': {CORTI: True, BONE: True}, 'clears': {BONE: MIDDLE},
    'explode': {
        'outer-ear': [-30, 0, 4], 'ear-cartilage': [-13, 0, 2],
        'ear-canal': [-32, -10, -60], 'eardrum': [0, -4, 66.5], 'hammer': [-2.5, -4, 72], 'tensor-tympani': [-2.5, -4, 72], 'anvil': [5.4, -4, 72.5], 'stirrup': [9.5, -4, 73], 'stapedius': [9.5, -4, 73], 'hearing-tube': [42, -8, -45],
        **dict.fromkeys(LABYRINTH + ['hearing-nerve', 'balance-nerve', 'facial-nerve', 'chorda-tympani'], STAY), 'temporal-bone': [140, 40, -95],
        **dict.fromkeys(['cochlea-front', 'cochlear-ducts-front', 'hearing-organ-front'], [0, 0, -1.6]), **dict.fromkeys(['semicircular-canals-front', 'vestibule-front'], move(-2.5 * from_side(32)))},
    'wide': {'eardrum': [-9.5, -4, 75], 'outer-ear': [-76, 0, 4], 'ear-cartilage': [-44, 0, 2]},
    'turn': {**dict.fromkeys(['cochlea-front', 'cochlear-ducts-front', 'hearing-organ-front'], [LEAF, -180, [O[0], O[1], O[2] - 5.6]]),
             **dict.fromkeys(['semicircular-canals-front', 'vestibule-front'], [[0, 0, 1], 180, [-7.6, 0, 0]])},
    'view': {OUTER: {'azimuth': -30, 'elevation': 8, 'on': ['outer-ear', 'ear-cartilage', 'ear-canal', 'temporal-bone']}, BONE: {'azimuth': -4, 'elevation': 3, 'on': ['temporal-bone', 'temporal-bone-front']},
             MIDDLE: {'azimuth': -14, 'elevation': 6, 'on': ['eardrum', 'hammer', 'anvil', 'stirrup', 'tensor-tympani', 'stapedius'], 'names': ['hammer', 'anvil', 'stirrup', 'eardrum', 'tensor-tympani', 'stapedius', 'cochlea', 'hearing-tube']},
             INNER: {'azimuth': 20, 'elevation': 12, 'on': ['cochlea', 'semicircular-canals', 'vestibule', 'hearing-nerve', 'facial-nerve'], 'names': ['cochlea', 'semicircular-canals', 'vestibule', 'hearing-nerve', 'balance-nerve', 'facial-nerve', 'chorda-tympani']},
             INSIDE: {'azimuth': 32, 'elevation': 18, 'on': ['cochlea', 'semicircular-canals', 'cochlea-front', 'semicircular-canals-front'], 'names': ['cochlear-ducts', 'utricle-saccule', 'cochlea']},
             CORTI: {'azimuth': -12, 'elevation': 16, 'on': UP_CLOSE, 'names': ['inner-hair-cells', 'outer-hair-cells', 'covering-membrane', 'basilar-membrane', 'supporting-cells', 'hearing-fibers']},
             'temporal-bone': {'azimuth': -8, 'elevation': 10}, 'hearing-organ-slice': {'azimuth': -12, 'elevation': 16}},      # parts whose best side is not the freest one
    'chips': {'Outer ear': {'parts': with_fronts(['outer-ear', 'ear-cartilage', 'ear-canal', 'eardrum', 'temporal-bone']) + ['hearing-tube'], 'detail': 'With the temporal bone and the tube'},
              'Ear bones': {'parts': ['hammer', 'anvil', 'stirrup', 'tensor-tympani', 'stapedius'], 'detail': 'With their two muscles', 'view': {'azimuth': -14, 'elevation': 6}},
              'Inner ear': {'parts': with_fronts(['cochlea', 'vestibule', 'semicircular-canals', 'cochlear-ducts', 'hearing-organ']) + ['soft-canals', 'utricle-saccule'], 'detail': 'For hearing and balance', 'view': {'azimuth': 32, 'elevation': 18}},
              'Nerves': {'parts': ['hearing-nerve', 'balance-nerve', 'facial-nerve', 'chorda-tympani'], 'detail': 'Hearing, balance, face, taste'},
              'Up close': {'parts': UP_CLOSE, 'detail': '200 times as large'}},
    'same': {**{f'{p}-front': f'left-{p}' for p in FRONTS}, 'hearing-organ-slice': 'left-hearing-organ'},
    'status': {'all': 'reconstruction', **dict.fromkeys(['ear-cartilage', 'ear-cartilage-front', 'tensor-tympani', 'stapedius', 'hearing-tube', 'soft-canals', 'utricle-saccule', 'hearing-nerve', 'balance-nerve', 'facial-nerve', 'chorda-tympani'], 'approximate'),
               **dict.fromkeys(UP_CLOSE + ['cochlear-ducts', 'cochlear-ducts-front', 'hearing-organ', 'hearing-organ-front'], 'schematic')},
    'tissue': {
        'shell skin': dict(mottle=.10, over=6, relief=.22, fine=.22), 'ear cartilage': dict(mottle=.08, over=3, relief=.06, fine=.5),
        'canal skin': dict(mottle=.14, over=1.6, relief=.05, fine=.25), 'canal back': dict(mottle=.12, over=1.6, relief=.10, fine=.3), 'canal cut': dict(mottle=.08, over=.7, relief=.05, fine=.2),
        'drum': {'clear': [.34, .80], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'light': {'clear': [.86, .86], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'light edge': {'clear': [.6, .7], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'drum rim': dict(mottle=.06, over=1, relief=.05, fine=.2), 'ear bone': dict(mottle=.10, over=1.3, relief=.035, fine=.22),
        'ear muscle': {'strands': [.34, .11], 'second': '#d8c2b2', 'glint': [.05, .03, .03]}, 'tube lining': dict(mottle=.12, over=1.5, relief=.06, fine=.25), 'tube wall': {'strands': [.5, .12], 'second': '#d3b9aa', 'glint': [.012, .010, .008]},
        'cut bone': dict(mottle=0, over=1, relief=.04, fine=.16, shine=.4), **{t: dict(mottle=0, over=1, relief=.04, fine=.2, shine=.4) for t in SIDES}, 'outer bone': dict(mottle=.12, over=3, relief=.08, fine=.4), 'lined bone': dict(mottle=.16, over=1.4, relief=.03, fine=.3), 'lining vessel': dict(mottle=0, over=1, relief=0, fine=1),
        'canal bone': dict(mottle=.08, over=1.5, relief=.05, fine=.3), 'dense bone': dict(mottle=.06, over=1.5, relief=.04, fine=.3), 'capsule': dict(mottle=.08, over=1.8, relief=.04, fine=.25), 'hollow': dict(mottle=.08, over=1.2, relief=.03, fine=.2), 'window skin': dict(mottle=.10, over=.8, relief=.02, fine=.2),
        'cut capsule': dict(mottle=0, over=1, relief=.04, fine=.12), 'cut rim': dict(mottle=.05, over=.6, relief=.04, fine=.15),
        **{t: dict(mottle=.05, over=.8, relief=.02, fine=.15) for t in ('upper duct', 'middle duct', 'lower duct', 'organ strip', 'sense', 'soft wall')}, 'jelly': {'clear': [.25, .7], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'crystals': dict(mottle=.06, over=.15, relief=.3, fine=.05),
        'ear nerve': {'strands': [.30, .10], 'second': '#f3e3ab', 'glint': [.04, .04, .03]}, 'nerve ends': dict(mottle=.08, over=.2, relief=.1, fine=.08),
        'shelf bone': dict(mottle=.08, over=5, relief=.05, fine=.8), 'cushion': dict(mottle=.10, over=3, relief=.05, fine=.7), 'floor': dict(mottle=.04, over=4, relief=.02, fine=.5), 'hairs': dict(mottle=0, over=1, relief=0, fine=1), 'plate': dict(mottle=.05, over=1.5, relief=.02, fine=.3),
        **{t: dict(mottle=.10, over=.9, relief=.03, fine=.35) for t in ('inner hair cell', 'outer hair cell', 'pillar', 'holding cell', 'tall cell', 'low cell')}, 'nerve fiber': dict(mottle=.05, over=1, relief=0, fine=1), 'flap': {'clear': [.10, .50], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}},
    'notes': [
        'This ear is put together from several people. The temporal bone, the malleus, the incus and the hollow of the inner ear come from a CT scan of one donor. The auricle comes from a model of a head made for sound measurements. The semicircular ducts, the utricle and the saccule follow a scan of another donor, scaled and bent to fit.',
        'The temporal bone is shown as a block of 4.2 by 3.7 by 2.6 cm (1.7 by 1.5 by 1 in), cut out of a larger bone and cut in two along the external acoustic meatus. The front half is left out at first, so that you can look in. When you take the ear apart, it appears above the back half, folded up like a lid, and then clears away.',
        'Nobody knows what color the soft parts inside the inner ear have in life. Their colors here are a code. In the opened cochlea, the upper duct (scala vestibuli) is blue, the wedge (cochlear duct) violet and the lower duct (scala tympani) green. The nerves are yellow, as on the map of the whole body. For the cartilage, the two muscles and the auditory tube no photograph from life was found, so their colors are approximate.',
        'The cochlea lies on its side in the head, its tip pointing forward and outward (J49). The upper duct is the one toward the tip, the lower duct the one toward the base. Sources count two and three quarter turns (J50) or two and a half (J35). This one has two and three quarters.',
        'Built for this page along lines read in the scan, with measured sizes: the tympanic membrane, the stapes, the two muscles, the auditory tube and the nerves.',
        'Drawn by rule: the cartilage, everything inside the cochlea, the crests of the ducts, the patches of the two sacs, the lining of the hollows in the bone and all fine vessels. The deeper air cells of the bone are filled in.',
        'Drawn by eye: the color of the thin skin over the round window, and how much redder the skin gets toward the rim, the lobe and the meatus. The bright wedge on the tympanic membrane is the reflection of a lamp in life. Here it is laid on.',
        'Left out: the ligaments that hold the malleus, the incus and the stapes, the knot of the facial nerve at its first bend (geniculate ganglion), and the endolymphatic duct.',
        'The slice of the spiral organ at the last stop is 0.1 mm (0.004 in) long in life and stands here 200 times as large. Its three rows of outer hair cells stand for the lower part of the spiral. Toward the tip two patchy rows are added (J75). That the hair cells sit on top of other cells is described in mice (J78).',
        'It is debated whether the hairs of the inner hair cells touch the tectorial membrane (J82). The small gap left here is not meant to settle it.',
    ],
    'note': {
        'outer-ear': 'This one is 61 mm (2.4 in) long. It is cut off where it joins the head.',
        'ear-cartilage': 'Drawn by rule under the skin of this auricle. The membrane that closes its gap in the meatus is not shown.',
        'ear-canal': 'Here it is 2.7 cm (1.1 in) long, measured along its middle. Its hairs and glands are not shown.',
        'eardrum': 'That of this donor is larger than most: 11.2 by 9.8 mm (0.44 by 0.39 in). It is drawn as an even sheet 0.1 mm thick, and its vessels follow a rule.',
        'hammer': 'This one is 8.6 mm (0.34 in) long.',
        'anvil': 'This one is 6.7 mm (0.26 in) long.',
        'stirrup': 'The scan shows it too thick, so it was built anew from measured sizes. It is 3.4 mm (0.13 in) tall.',
        'tensor-tympani': 'With its tendon it is 25 mm (1 in) long here.',
        'hearing-tube': 'Here about 11 mm (0.4 in) in bone and 27 mm (1.1 in) in cartilage. It is drawn open, though it is shut at rest. On this outer and lower side the cartilage leaves a gap, and the pale sheet is the membrane that closes it.',
        'temporal-bone': 'Only a block of it, not the whole bone. Its top is the floor of the skull; most of its other sides are cuts. Walls too thin for the scan were closed.',
        'semicircular-canals': 'In the head these are tunnels, not tubes. A layer of bone 0.4 mm (0.016 in) thick stands here for the dense bone around them. In this donor the tunnels are 1.1 to 1.6 mm (0.04 to 0.06 in) wide. The back one is 17 mm, the front one 14.7 mm and the side one 11.3 mm long.',
        'vestibule': 'A layer of bone 0.4 mm (0.016 in) thick stands here for the dense bone around it.',
        'cochlea': 'A layer of bone 0.4 mm (0.016 in) thick stands here for the dense bone around the tunnel. The round window is closed by a thin skin, drawn here by rule.',
        'soft-canals': 'In the thin parts they are 0.36 mm (0.014 in) wide here, from the cross section measured in 31 ears (J41).',
        'utricle-saccule': 'Fitted to the bone of this donor, the two hold about 8.5 cubic mm together. The bands of fiber around them are not shown.',
        'cochlear-ducts': 'Each duct is shown as the lining of its space. The thin walls between them are drawn by rule.',
        'hearing-organ': 'Drawn as a plain strip in the opened cochlea. The last stop shows a slice of it 200 times as large.',
        'hearing-nerve': 'Cut short at the inner side of the bone.',
        'balance-nerve': 'Cut short at the inner side of the bone.',
        'facial-nerve': 'Cut short at both ends. In this donor the middle one of its three parts is longer, about 13 mm (0.5 in). The twig to the stapedius is not shown.',
        'chorda-tympani': 'Cut short where it leaves the middle ear.',
        'inner-hair-cells': 'Eleven cells in this slice, each with 45 hairs in three rows.',
        'outer-hair-cells': 'Three rows of twelve cells in this slice, each with 39 hairs set in a V.',
        'supporting-cells': 'The pillars are blue here, the other cells violet and pink. The slice has 20 inner and 13 outer pillars.',
        'basilar-membrane': 'In this slice it is 0.25 mm (0.01 in) wide, between the two widths given.',
        'covering-membrane': 'Drawn with its free edge lifted a little, so that you can see the hairs beneath it.',
        'hearing-fibers': 'Ten for each inner hair cell in this slice. The fibers that come from the brain are not shown.',
    },
    'lenses': [{'id': 'sound', 'name': 'Path of sound', 'icon': 'route', 'series': 4, 'reachTitle': 'Its place on the path', 'partsTitle': 'Passes through', 'checked': '2026-12-27',
                'intro': 'On its way in, sound is first trembling air, then moving bones, then a wave in fluid, and at last a signal in a nerve. The sense of balance shares the inner ear.',
                'options': [
                    {'id': 'air', 'name': 'Air', 'detail': 'Auricle to tympanic membrane', 'color': '#9cc3d4', 'source': 'J1',
                     'summary': 'The auricle sends sound into the external acoustic meatus, and at the far end the trembling air shakes the tympanic membrane.',
                     'parts': ['outer-ear', 'ear-cartilage', 'ear-canal', 'ear-canal-front', 'eardrum'], 'facts': [fact('ear-canal', 'Boost'), fact('eardrum', 'Faintest sound')]},
                    {'id': 'bones', 'name': 'Bones', 'detail': 'Malleus to stapes', 'color': '#d8b48c', 'source': 'J13',
                     'summary': 'Malleus, incus and stapes pass the movement on, and the footplate of the stapes pushes into the oval window.',
                     'parts': ['hammer', 'anvil', 'stirrup'], 'facts': [fact('stirrup', 'Gain'), fact('stirrup', 'Without them')]},
                    {'id': 'fluid', 'name': 'Fluid', 'detail': 'Vestibule to cochlea', 'color': '#5f97c9', 'source': 'J35',
                     'summary': 'The push becomes a wave in the fluid of the cochlea, and each tone shakes one place on the basilar membrane most.',
                     'parts': ['vestibule', 'vestibule-front', 'cochlea', 'cochlea-front', 'cochlear-ducts', 'cochlear-ducts-front', 'basilar-membrane'], 'facts': [fact('basilar-membrane', 'Wave'), fact('hearing-organ', 'Range')]},
                    {'id': 'nerve', 'name': 'Nerve', 'detail': 'Hair cells to brain', 'color': '#e8cf82', 'source': 'J35',
                     'summary': 'There the hairs of the inner hair cells bend, and the cells pass a signal to the cochlear nerve, which carries it to the brainstem.',
                     'parts': ['hearing-organ', 'hearing-organ-front', 'hearing-organ-slice', 'inner-hair-cells', 'hearing-fibers', 'hearing-nerve'], 'facts': [fact('hearing-nerve', 'Fibers'), fact('inner-hair-cells', 'Share')]},
                    {'id': 'balance', 'name': 'Balance', 'detail': 'A sense of its own', 'color': '#8fbf95', 'source': 'J40',
                     'summary': 'The semicircular ducts feel turns of the head, the utricle and the saccule feel tilt and straight motion, and the vestibular nerve carries it all to the brain.',
                     'parts': ['semicircular-canals', 'semicircular-canals-front', 'soft-canals', 'utricle-saccule', 'balance-nerve'], 'facts': [fact('utricle-saccule', 'Division of labor'), fact('soft-canals', 'Reacts to')]},
                ]}],
    'credits': ['Lighting: Sergej Majboroda, Poly Haven (CC0)'],
}


PAGE['tissue'] = {FINE.get(k, k): v for k, v in PAGE['tissue'].items()}


def make(add):
    """All shapes, as the modules left them."""
    B = {n: np.load(f'{HERE}/tmp/{n}.npz') for n in ('inner-bone', 'soft', 'middle', 'nerves', 'outer', 'corti')}
    TISSUES = {'nerve': 'ear nerve', 'nerve cut': 'nerve ends', 'muscle': 'ear muscle', 'ring': 'drum rim', 'cartilage': 'ear cartilage', 'cut': 'cut capsule', 'rim': 'cut rim', 'seam': 'capsule', 'section': 'cut capsule', 'organ': 'organ strip', 'floor fibers': 'floor'}
    put = lambda pid, tissue, v, f, **more: add(pid, NAMES[pid.replace('-front', '').replace('-slice', '')], GROUP[pid], FINE.get(tissue, tissue), np.asarray(v, float) / 1000, np.asarray(f, np.int64), **more)
    for name, z in B.items():
        for key in z.files:
            if not key.endswith('|v'):
                continue
            pid, kind = key[:-2].split('|')
            kind = kind.rstrip('+')
            v, f, n = z[key], z[key[:-1] + 'f'], z[key[:-1] + 'n']
            more = {'normal': n.astype(float)}
            if key[:-1] + 'd' in z.files:
                more['fibre'] = z[key[:-1] + 'd'].astype(float)
                more['second'] = np.zeros(len(v))
            if key[:-1] + 's' in z.files:
                more['second'] = z[key[:-1] + 's'].astype(float)
            tissue = TISSUES.get(kind, kind)
            if kind == 'cut' and not pid.startswith('cochlea'):
                tissue = 'cut rim'
            if tissue == 'cut capsule':
                r = v - O
                p = np.stack([r @ W, r @ AX], 1)
                more['uv'] = np.stack([(p[:, 0] - SECTION[0]) / (SECTION[1] - SECTION[0]), (p[:, 1] - SECTION[2]) / (SECTION[3] - SECTION[2])], 1)
            if tissue in ('drum', 'shell skin', 'canal skin'):
                more['uv'] = z[key[:-1] + 'u'].astype(float)
            if name == 'corti' and pid == 'hearing-organ':
                pid = 'hearing-organ-slice'
            if pid in ('ear-canal-front', 'ear-cartilage-front'):
                v, more['normal'] = lid(v), more['normal'] * [1, -1, -1]
            put(pid, tissue, v, f, **more)
    z = np.load(f'{HERE}/tmp/bone.npz')
    KIND = {0: 'outer bone', 1: 'lined bone', 2: 'canal bone', 3: 'dense bone', 4: 'cut bone', 5: 'cut lateral', 6: 'cut back', 7: 'cut below', 8: 'cut medial'}
    for half, pid in (('front', 'temporal-bone-front'), ('back', 'temporal-bone')):
        v, f, kind = z[f'{half}/v'].astype(float), z[f'{half}/f'], z[f'{half}/kind']
        for k, tissue in KIND.items():
            some = f[kind == k]
            if not len(some):
                continue
            used, back = np.unique(some, return_inverse=True)
            w, back = v[used], back.reshape(-1, 3)
            n = z[f'{half}/n'][used].astype(float)
            if tissue.startswith('cut'):                                     # a flat face, so it shall look flat
                c = np.cross(w[back[:, 1]] - w[back[:, 0]], w[back[:, 2]] - w[back[:, 0]]).sum(0)
                n = np.tile(c / np.linalg.norm(c), (len(w), 1))
            more = {'second': z[f'{half}/lock'][used].astype(float)}
            if tissue == 'cut bone':
                x0, x1, z0, z1 = BONE_FACE
                more['uv'] = np.stack([(w[:, 0] - x0) / (x1 - x0), (w[:, 2] - z0) / (z1 - z0)], 1)
            if tissue in SIDES:
                corner, a, b = SIDES[tissue]
                more['uv'] = (w[:, [a, b]] - SIDE_LOW[[a, b]] + corner) / SIDE_SIZE
            put(pid, tissue, lid(w) if half == 'front' else w, back, normal=n * [1, -1, -1] if half == 'front' else n, **more)
        w, n = z[f'{half}/vessel v'].astype(float), z[f'{half}/vessel n'].astype(float)
        put(pid, 'lining vessel', lid(w) if half == 'front' else w, z[f'{half}/vessel f'], normal=n * [1, -1, -1] if half == 'front' else n)


def lid(v):
    """The front half stands folded up above the back half, its cut face to the viewer, the way the two came apart."""
    return np.stack([v[:, 0], 2 * LID[0] - v[:, 1], 2 * LID[1] - v[:, 2]], 1)
