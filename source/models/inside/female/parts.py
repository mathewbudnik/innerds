"""A woman's reproductive organs, spread out and upright, cut open and taken apart.

The bones, the bladder's outline and the places of everything come from the Human Reference Atlas's woman; the organs
themselves are built here from published sizes: walls along a center line (walls.py), laid out by plan.py. Millimetres in
the body's axes, x from the midline of the bones; put() turns them into the atlas's metres.
"""
import glob, os, time
import numpy as np
import plan, walls
from cut import Box, beyond, branches, chain, distance, end_ring, fill, follow, halves, joined, lifted, measured, opened as open_end, ringed, settle, split, stays, stump, trim, without_crumbs
from plan import LINE, at_wall
from walls import NECK_TOP, OS, Way, curve, knife, least, most, noise, smooth, unit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SOURCES, RULES = [], []
CREDIT = 'Bones: Browne, Kristen, and Heidi Schlehlein. 2024. "3D Reference Organ for Pelvis, Female v1.3." https://doi.org/10.48539/HBM853.VCFM.778 Outline of the bladder: Browne, Kristen, and Heidi Schlehlein. 2024. "3D Reference Organ for Urinary Bladder, Female v1.2." https://doi.org/10.48539/HBM595.LMKX.573 Both HuBMAP CCF 3D Reference Object Library, CC BY 4.0. Made from the Visible Human data, courtesy of the U.S. National Library of Medicine. Changed: bones cut, thinned and painted; the bladder modeled anew inside its outline. Uterus, tubes, ovaries, vagina, clitoris, ligaments and vessels modeled from published measurements, the fringes of the tubes after a plate in Human Anatomy, edited by G. A. Piersol, 1907.'
ROUGH = float(os.environ.get('FEMALE_ROUGH', 1))                             # 2 builds on grids twice as coarse, for a quick look
MIDLINE = -8.8                                                               # of the bones, in the atlas's body
FLAT = .8                                                                    # how thick a vein is from front to back, as a share of its width

GRAIN = dict(mottle=0, over=1, relief=0, fine=1)
TISSUE = {  # sRGB color, roughness, opacity, picture
    'outside': ['#ffffff', .24, 1, f'{HERE}/tmp/outside.png'], 'cut': ['#ffffff', .34, 1, f'{HERE}/tmp/face.png'], 'lining': ['#ffffff', .30, 1, f'{HERE}/tmp/face.png'],
    'vagina lining': ['#ffffff', .28, 1, f'{HERE}/tmp/face.png'], 'vagina': ['#cf9189', .36],
    'tube': ['#be7074', .24], 'tube cut': ['#c38784', .46], 'fringe': ['#97423e', .32],
    'left ovary': ['#ffffff', .55, 1, f'{HERE}/tmp/ovary-left.png'], 'right ovary': ['#ffffff', .55, 1, f'{HERE}/tmp/ovary-right.png'], 'ovary cut': ['#ffffff', .30, 1, f'{HERE}/tmp/ovary-face.png'], 'follicle wall': ['#ecc9ba', .30], 'follicle fluid': ['#ecd7b4', .10, .3],
    'clitoris': ['#cfa597', .34], 'clitoris tip': ['#c4827c', .32], 'bulbs': ['#94595f', .34], 'gland tissue': ['#bd8566', .42],
    'sheet': ['#ffffff', .36, .5, f'{HERE}/tmp/sheet.png'], 'ovarian ligament': ['#cd868c', .28], 'round ligament': ['#c98a86', .30], 'sinew': ['#c08880', .42],
    'uterine artery': ['#b8362f', .34], 'uterine vein': ['#3c66a6', .36],
    'bladder wall': ['#c08573', .34], 'urethra': ['#c78f80', .36], 'ureter': ['#c9a795', .36], 'bowel wall': ['#cfa493', .36], 'floor': ['#a2625c', .50],
    'glass bone': ['#e6dcc4', .42, .4], 'glass disc': ['#b4c6cb', .34, .4],
}
STAY, LOW, SIDES, FRONT, CORDS, NEAR = 'Uterus and vagina', 'Clitoris, bulbs and glands', 'Tubes and ovaries', 'Front half', 'Ligaments and vessels', 'Neighbors'
to_body = lambda v: (np.asarray(v, float) + [MIDLINE, 0, 0]) / 1000

# ------------------------------------------------------------------ how it comes apart, in mm
hinge = lambda x, y, z: [round(float(q), 2) for q in (x + MIDLINE, y, z)]
OPEN = ['left-ovary', 'corpus-luteum', 'follicles']                          # the halves of the ovary that is cut, and what lies in them
_edge = hinge(*plan.ovary_point(1, 0, 0, 10.8))                              # the attached edge, on which it opens like a book
_long = plan.ovary_axes(1)[0].round(5).tolist()
both = lambda key, text: {f'{side}-{key}': text for side in ('left', 'right')}
opened = lambda key, text: {key: text, f'{key}-front': text}
paper = lambda id, title, url, licence, credit: {'id': id, 'title': title, 'url': url, 'licence': licence, 'credit': credit, 'accessed': '2026-12-24'}
ABSTRACT = 'No licence stated in the record; only the abstract was read, through Europe PMC; used for facts only, no text copied'
CORD_PARTS = ('broad-ligament', 'ovarian-ligament', 'round-ligament', 'suspensory-ligament', 'uterosacral-ligament', 'cardinal-ligament', 'uterine-artery', 'ovarian-artery', 'ovarian-vein', 'uterine-veins', 'female-ureters')

PAGE = {
    'credits': ['Terms: Medical Subject Headings (MeSH), 2027 version, courtesy of the U.S. National Library of Medicine, which has not reviewed or endorsed this page.'],
    'order': 15, 'title': 'Female reproductive organs',
    'camera': {'azimuth': 0, 'elevation': 8, 'fov': 24}, 'apartView': {'azimuth': 0, 'elevation': 0},
    'view': {NEAR: {'azimuth': -14, 'elevation': 12}, CORDS: {'azimuth': 0, 'elevation': 4, 'names': ['left-round-ligament', 'right-ovarian-ligament', 'left-uterine-artery', 'right-broad-ligament', 'left-cardinal-ligament', 'right-ovarian-vein', 'right-female-ureters']},
             FRONT: {'azimuth': 0, 'elevation': 2, 'names': ['uterine-lining', 'cervix', 'vagina']}, SIDES: {'azimuth': 0, 'elevation': 0, 'names': ['corpus-luteum-front', 'follicles', 'right-fallopian-tube-front', 'left-fimbriae', 'right-ovary']},
             LOW: {'azimuth': 0, 'elevation': 0, 'names': ['clitoris', 'left-vestibular-bulbs', 'right-vestibular-glands']}},
    'groups': [STAY, LOW, SIDES, FRONT, CORDS, NEAR], 'fade': [NEAR],
    'label': ['uterus-front', 'clitoris', 'left-vestibular-glands', 'left-fallopian-tube', 'right-ovary', 'vagina-front', 'corpus-luteum-front', 'uterine-lining-front', 'cervix-front', 'bladder', 'left-fimbriae', 'follicles-front'],
    'short': {'uterus': 'Uterus', 'uterine-lining': 'Uterine lining', 'cervix': 'Cervix', 'vagina': 'Vagina', 'follicles': 'Follicles'},      # the halves that stay, for the names on the model
    'explode': {STAY: [0, 0, 0], CORDS: [0, 0, 142], FRONT: [-13, 0, -38], SIDES: [0, 0, 0], 'right-fallopian-tube-front': [0, 0, 4], **{f'{k}{t}': [14, -18, -42] for k in OPEN for t in ('', '-front')}, LOW: [70, 0, 16], **both('vestibular-bulbs', [70, 0, 5]), **both('vestibular-glands', [70, 0, -5])},
    'wide': {**{f'left-{k}': [112, 0, -55] for k in CORD_PARTS}, **{f'right-{k}': [-112, 0, -55] for k in CORD_PARTS}},
    'turn': {FRONT: [[0, 0, 1], -176, hinge(-27.5, 64, 0)], 'right-fallopian-tube-front': [[1, 0, 0], -176, hinge(0, 60, 133)],
             LOW: [[1, 0, 0], -68, hinge(0, 55, -30)],                            # its underside comes to the front, or the glands would lie hidden
             **{k: [_long, -46, _edge] for k in OPEN}, **{f'{k}-front': [_long, 134, _edge] for k in OPEN}},
    'status': {'all': 'reconstruction'},
    'same': {**{f'{k}{t}': f'left-{k}' for k in ('uterus', 'uterine-lining', 'cervix', 'vagina', 'corpus-luteum', 'follicles') for t in ('', '-front')}, 'right-fallopian-tube-front': 'right-fallopian-tube', 'left-ovary-front': 'left-ovary'},      # so all of them go by the names given below
    'on': {f'{k}{t}': f'left-ovary{t}' for k in ('corpus-luteum', 'follicles') for t in ('', '-front')},
    'tissue': {
        'outside': {**GRAIN, 'relief': .17, 'fine': 1.5}, 'cut': {**GRAIN, 'relief': .20, 'fine': .5, 'shine': .7}, 'lining': {**GRAIN, 'relief': .22, 'fine': .5}, 'vagina lining': {**GRAIN, 'relief': .12, 'fine': .5},
        'vagina': {'strands': [1.1, .24], 'second': '#dfa99c', 'glint': [.05, .03, .03]}, 'tube': {'strands': [1.6, .5], 'second': '#d98a86', 'glint': [.05, .02, .02]}, 'tube cut': dict(mottle=.1, over=2, relief=.1, fine=.5),
        'fringe': {'strands': [1.0, .35], 'second': '#d47a80', 'glint': [.05, .02, .02]}, 'left ovary': {**GRAIN, 'relief': .22, 'fine': .8}, 'right ovary': {**GRAIN, 'relief': .22, 'fine': .8}, 'ovary cut': {**GRAIN, 'relief': .20, 'fine': .4, 'shine': .8}, 'follicle wall': dict(mottle=.12, over=1.5, relief=.08, fine=.5), 'follicle fluid': {**GRAIN, 'clear': [.26, .5]},
        'clitoris': {'strands': [1.6, .5], 'second': '#dccfb6', 'glint': [.04, .03, .03]}, 'clitoris tip': dict(mottle=.12, over=1.5, relief=.12, fine=.5), 'bulbs': dict(mottle=.42, over=2.2, relief=.34, fine=.9), 'gland tissue': dict(mottle=.3, over=1.0, relief=.5, fine=.6),
        'sheet': {'strands': [18, 9], 'second': '#f2a797', 'glint': [.03, .02, .02], 'clear': [.34, .74]}, 'ovarian ligament': {'strands': [1.4, .45], 'second': '#e0b2a8', 'glint': [.05, .03, .03]}, 'round ligament': {'strands': [1.4, .45], 'second': '#dfb0a6', 'glint': [.05, .03, .03]},
        'sinew': {'strands': [1.8, .6], 'second': '#dcb2a8', 'glint': [.03, .02, .02]},
        'uterine artery': dict(mottle=.08, over=3, relief=.06, fine=1), 'uterine vein': dict(mottle=.08, over=3, relief=.08, fine=1.2),
        'bladder wall': {'strands': [3.2, .9], 'second': '#d9aa94', 'glint': [.05, .03, .02]}, 'bowel wall': dict(mottle=.12, over=5, relief=.1, fine=1.4), 'floor': {'strands': [2.6, .8], 'second': '#cf9f92', 'glint': [.06, .03, .03]},
        'glass bone': {'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1, 'clear': [.02, .34]}, 'glass disc': {'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1, 'clear': [.06, .5]},
    },
    'notes': ['Spread out for display, as anatomy books draw these organs. In life the uterus is bent forward and lies on the bladder, so that from the front one sees little more than its top.',
              'Left out: the outer skin and the labia, the folds of skin around the opening of the vagina. The clitoris, its bulbs and the glands are shown as the bodies that lie under that skin.',
              'The model stands for a woman of about 30 who has not given birth, in the second half of her cycle: the endometrium is 1 cm (0.4 in) thick, and the left ovary holds a corpus luteum. A ripe follicle, about 2.4 cm (0.9 in) wide, belongs to an earlier week, so there is none.',
              'Sizes come from published measurements of many women, not from a scan of one. The bones, the outline of the bladder and the places of the parts follow the Human Reference Atlas; the bladder was moved, tilted and squeezed, so that it leans on the upright vagina.',
              'The pelvis is a backdrop, not a fit: spread out like this, the organs are wider than the opening they lie in. The bones are trimmed at the top and at the sides. The disc of the pubic symphysis, missing in the atlas, was added.',
              'Most colors follow photographs of living or just removed organs. We found none we could use for clitoris, vestibular bulbs and glands, bladder and levator ani, so their colors are set by eye. Red for arteries and blue for veins is a code, as in most anatomy books.',
              'Drawn by rule, not from a photograph: the fine vessels in skin, sheet and wall, the folds in uterine tubes, cervix and vagina, the windings of the artery, the net of veins, the strands of the ligaments, the fimbriae, and where each follicle lies. The finest vessels are drawn thicker than they are.',
              'Walls that touch in life stand a little apart here, so that one can see in. Vessels, ureters and rectum are cut short.'],
    'note': {**opened('uterus', 'This one is 7.6 by 4.8 by 3.7 cm (3 by 1.9 by 1.5 in), cervix included: close to the 7.3 by 4.3 by 3.2 cm found in women who have not given birth (M1), and a little smaller than the average above. The red arcs in its cut wall are drawn by rule.'),
             **opened('uterine-lining', 'Here 1 cm (0.4 in) thick, front and back layer together, as scans find it in the second half of the cycle (M2). In life the two layers touch.'),
             **opened('cervix', 'The folds of its canal, laid like a palm leaf, are drawn by rule.'),
             **both('fallopian-tube', 'About 11.5 cm (4.5 in) along its curve here, from the corner of the uterus to its mouth. Its windings and the folds inside are drawn by rule.'), 'right-fallopian-tube-front': 'The folds inside are drawn by rule.',
             **both('fimbriae', 'How many fingers there are, how long and how curled, is drawn by rule after a plate of 1907 (M6). The one that reaches the ovary is about 1.8 cm (0.7 in) long.'),
             **{k: 'About 3.6 by 2 by 1.8 cm (1.4 by 0.8 by 0.7 in) here, 6 to 7 mL. Scans of women in their thirties find 6.1 mL on average (M3), so it is thicker than the textbook size above. Its vessels and the places of its follicles are drawn by rule.' for k in ('left-ovary', 'left-ovary-front', 'right-ovary')},
             **opened('follicles', 'Twelve in this ovary, 2.6 to 9 mm (0.1 to 0.35 in) wide, about as many as scans find in young women (M4). The thousands of smaller ones are left out, and so is a ripe one, which belongs to an earlier week of the cycle.'),
             **opened('corpus-luteum', 'Here 1.6 cm (0.6 in) wide, not much more than the 1.4 cm that scans find in the second half of the cycle (M2). Its folded wall and dark core are drawn by rule.'),
             **opened('vagina', 'Stretched straight here: the front wall is about 7.6 cm (3 in) long and the back wall 8.4 cm (3.3 in), both within the ranges above. In life the walls touch. They are 3 to 5 mm (0.1 to 0.2 in) thick here, a little more than the 2 to 3 mm of an anatomy book of 1907 (M6). The cross folds are spaced as on one of its plates, and how high they stand is set by eye.'),
             'clitoris': 'Its colors are set by eye: we found no photograph of the organ itself that we could use.', **both('vestibular-bulbs', 'This is one of the two. How thin its front end is, is a guess, and its colors are set by eye.'),
             **both('vestibular-glands', 'This is one of the two. The width of its duct, about 1 mm, is a guess, and its color is set by eye.'), **both('clitoral-nerves', 'This is one of the two. Only its main stem is shown, without the branches.'),
             **both('broad-ligament', 'Shown as a clear sheet, so that the ovary on its back can be seen from the front. Its thickness, about 1 mm, is set by eye, and its fine vessels are drawn by rule.'),
             **both('round-ligament', 'It ends here where it enters the inguinal canal.'), **both('suspensory-ligament', 'Cut short at the brim of the pelvis. We found no measured size; here it is about 8 mm (0.3 in) wide, and clear like the broad ligament, so that its vessels show.'),
             **both('uterosacral-ligament', 'Only about 7 cm (2.8 in) long here: in this upright pose there is no more room between the cervix and the sacrum.'),
             **both('cardinal-ligament', 'Only about 6 cm (2.4 in) long here, since the side wall of the pelvis is no farther off in this pose. It is also looser than in life, so that artery, veins and ureter can be seen: most of it lies behind the ureter, which in life runs through its middle, and only a few strands pass in front. The strands are drawn by rule.'),
             **both('uterine-artery', 'Cut short at the side of the pelvis. How many windings it has is drawn by rule.'), **both('uterine-veins', 'We found no measured width for these veins in healthy young women, so their size is a guess. The net is drawn by rule, and blue is a code.'),
             **both('ovarian-artery', 'Cut short at the brim of the pelvis. We found no measured width, so its size is a guess.'), **both('ovarian-vein', 'Cut short at the brim of the pelvis. Blue is a code.'),
             **both('female-ureters', 'Cut short above. Here it passes about 2 cm (0.8 in) beside the cervix.'),
             'bladder': 'Shown almost empty and as a closed shape of about 40 cubic cm (1.4 fl oz). In this upright pose there is no room for it behind the pubic bones, where it lies in life: here it stands above and behind them, squeezed against the vagina.', 'urethra': 'Here it is 1.1 cm (0.4 in) wide, because the muscle around it is included, as on ultrasound (M5).',
             'rectum': 'Cut off at both ends, so that about 11 cm (4.4 in) of it show; the anal canal below it is left out. Its course between levator ani and sacrum is drawn by eye.', 'pelvic-floor': 'Simplified to one sheet on each side with a thicker sling around the gap, which measures about 12 square cm (1.9 square in) here.',
             'pelvis': 'These are the bones of the woman in the atlas, so her angles can differ from the averages above. Trimmed at the top and at the sides, and shown as if made of glass.'},
    'sources': [
        paper('M1', 'Normal uterine size in women of reproductive age in northern Islamic Republic of Iran (Eastern Mediterranean Health Journal, 2004, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/16212222/', ABSTRACT, 'S. Esmaelzadeh, N. Rezaei, M. HajiAhmadi; doi 10.26719/2004.10.3.437'),
        paper('M2', 'Ultrasonographic Assessment of Uterine and Ovarian Structural Changes during the Menstrual Cycle in Relation to Hormonal Variations (Journal of Pharmacy and Bioallied Sciences, 2025)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12244600/', 'CC BY-NC-SA; used for facts only, no text copied', 'S. Soni, A. Bansal, A. Srivastava, A. K. Srivastava; doi 10.4103/jpbs.jpbs_191_25; read through Europe PMC'),
        paper('M3', 'Ovarian volume related to age (Gynecologic Oncology, 2000, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/10831351/', ABSTRACT, 'E. J. Pavlik and others; doi 10.1006/gyno.2000.5783'),
        paper('M4', 'The functional ovarian anatomy of 492 women aged 18 to 22 years: a population-based study in Norway (Human Reproduction Open, 2025)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12478698/', 'CC BY; used for facts only, no text copied', 'M. L. Warp and others; doi 10.1093/hropen/hoaf057; read through Europe PMC'),
        paper('M5', 'Three-dimensional ultrasound of the female urethra: comparing transvaginal and transrectal scanning (Ultrasound in Obstetrics and Gynecology, 2001, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/11380968/', ABSTRACT, 'W. H. Umek and others; doi 10.1046/j.1469-0705.2001.00416.x'),
        paper('M6', 'Human Anatomy, Including Structure and Development and Practical Considerations (1907), pages 1997 to 2026: tubes and vagina', 'https://archive.org/details/humananatomyincl00pierrich', 'Public domain in the United States; used for facts and as a model for drawing', 'G. A. Piersol (ed.); J. B. Lippincott, Philadelphia')],
    'chips': {
        'Uterus': {'parts': [f'{k}{t}' for k in ('uterus', 'uterine-lining', 'cervix') for t in ('', '-front')], 'detail': 'Wall, lining and neck'},
        'Tubes and ovaries': {'parts': [SIDES], 'detail': 'Egg cells'},
        'Vagina and clitoris': {'parts': ['vagina', 'vagina-front', LOW], 'detail': 'And glands'},
        'Ligaments': {'parts': [f'{s}-{k}' for s in ('left', 'right') for k in ('broad-ligament', 'ovarian-ligament', 'round-ligament', 'suspensory-ligament', 'uterosacral-ligament', 'cardinal-ligament')], 'detail': 'What holds them', 'through': ['uterus', 'uterus-front', 'cervix', 'cervix-front']},
        'Vessels': {'parts': [f'{s}-{k}' for s in ('left', 'right') for k in ('uterine-artery', 'uterine-veins', 'ovarian-artery', 'ovarian-vein')], 'detail': 'Red in, blue out'},
        'Neighbors': {'parts': [NEAR, 'left-female-ureters', 'right-female-ureters'], 'detail': 'Bladder to bone'},
    },
}

# ------------------------------------------------------------------ where a point lies in its picture
FACE = np.array([-34., -2, 68, 147])                                         # the cut face: from u, from s, wide, high
face_uv = lambda v: (v[:, [0, 2]] - FACE[:2]) / FACE[2:]


def wet_uv(v):
    """The vagina's lining: its side walls keep off the painted cut rim and take the picture beside it, a strip as wide as they are deep; behind the
    neck it borrows the wall below."""
    half = walls.half_gap(v[:, 2]) - .5
    deep = np.maximum(abs(v[:, 1]) - 2.2, 0) * smooth(abs(v[:, 0]) - half, -2.5, -.5)
    behind = np.maximum(v[:, 2] - OS + 3, 0) * (1 - smooth(abs(v[:, 0]), 13.4, 17))
    return face_uv(np.stack([np.sign(v[:, 0]) * (np.minimum(abs(v[:, 0]), half) - .9 * deep).clip(0), v[:, 1], v[:, 2] - 2 * behind], 1))


def outer_uv(v, side):
    """The outside of the uterus: its back in the left half of the picture, its front in the right, each unrolled from its middle."""
    d = unit((v - [0, 0, OS + 38]) / [25, 20, 41])
    a = np.arccos((side * d[:, 1]).clip(-1, 1)) / (np.pi / 2) / 1.06
    q = d[:, [0, 2]] / np.linalg.norm(d[:, [0, 2]], axis=1, keepdims=True).clip(1e-9) * a.clip(0, 1)[:, None]
    return np.stack([(.25 if side > 0 else .75) + q[:, 0] * .25, .5 + q[:, 1] * .5], 1)


SHEET = np.array([5., 28, 115, 100])                                         # the broad ligament: from x, from z, wide, high


def sheet_uv(v):
    return (np.stack([abs(v[:, 0]), v[:, 2]], 1) - SHEET[:2]) / SHEET[2:]


def ovary_uv(v, side):
    """The skin of an ovary, one half beside the other: side 1 is its back."""
    d = unit(v / plan.HALF_OVARY)
    a = np.arccos((side * d[:, 1]).clip(-1, 1)) / (np.pi / 2) / 1.06
    q = d[:, [0, 2]] / np.linalg.norm(d[:, [0, 2]], axis=1, keepdims=True).clip(1e-9) * a.clip(0, 1)[:, None]
    return np.stack([(.25 if side > 0 else .75) + q[:, 0] * .25, .5 + q[:, 1] * .5], 1)


OVARY_FACE = np.array([-21., -13, 42, 26])
ovary_face_uv = lambda v: (v[:, [0, 2]] - OVARY_FACE[:2]) / OVARY_FACE[2:]


def make(add):
    from arrays import meshes, weld
    from shapes import along, grid, join, layer, solid, tube
    t0 = time.time()
    say = lambda *a: print(f'FEMALE {time.time() - t0:5.1f} s', *a, flush=True)
    volume = lambda q, b: round(float((q < 0).sum()) * b.step ** 3 / 1000, 1)

    def put(key, name, group, tissue, v, f, n=None, way=None, uv=None, second=None, fibre=None):
        if n is not None:                                                    # light and tapping both go wrong where a triangle faces one way and its light the other
            c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            against, area = (np.linalg.norm(c[m], axis=1).sum() / 2 for m in (np.einsum('ij,ij->i', c, n[f].sum(1)) < 0, slice(None)))
            if against > max(5, .02 * area):
                say(f'  !! {key} ({tissue}): {against:.0f} of {area:.0f} mm2 face against their light')
        if second is None or not np.any(second):
            second = stays(v, f)
        if way is not None:
            n, fibre = (None if q is None else way.turn(v, q) for q in (n, fibre))
            v = way.bend(v)
        add(key, name, group, tissue, to_body(v), f, second, fibre, uv, n)

    word = {1: 'Left', -1: 'Right'}
    name_of = lambda side, name: (f'{word[side].lower()}-{name.lower().replace(" ", "-")}', f'{word[side]} {name[0].lower() + name[1:]}')

    # ================================================================ uterus and neck: one body, parted on the cut face
    box = Box((-36, -23, OS - 4), (36, 25, OS + 78), .5 * ROUGH)
    u, n, s = box.xyz
    depth = distance(*solid(walls.pear()), box, 8, 26) + walls.dents(u, n, s)
    flesh, tubes, START, stubs = depth, {side: plan.tube_way(side) for side in (1, -1)}, 9., {}
    for side, way in tubes.items():                                          # out of each corner grows a root that narrows, until the tube goes on from it
        p = LINE.straight(way.bend(np.array([[0, 0, l] for l in (-7., -3, 0, 3, 6, START, START + .5, 14)])))
        flesh = least(flesh, chain(u, n, s, [(*q, r) for q, r in zip(p, (2.8, 3.0, 2.9, 2.45, 2.0, 1.78, 1.78, 1.78))], 1.0, .3), 5)
        stubs['tube', side] = p[5], unit(p[6] - p[5])
    for side in (1, -1):                                                     # so do the ligaments: each goes on from a root of the wall
        for key, cord in (('round', plan.round_ligament), ('own', plan.ovarian_ligament)):
            c = curve(cord(side), 240)
            p = LINE.straight(c[:, :3])
            k = int(np.argmax(box.at(depth, p) > 5))                         # 5 mm out of the wall it ends
            flesh = least(flesh, chain(u, n, s, [(*q, .92 * r) for q, r in zip(p[:k + 1:4], c[::4, 3])] + [(*(p[k] + unit(p[k + 3] - p[k - 3]) * 4), .92 * c[k, 3])], 1.0, .3), 5)
            stubs[key, side] = p[k], unit(p[k + 3] - p[k - 3])
    past = lambda p: np.max([np.where(np.linalg.norm(p - e, axis=1) < 9, (p - e) @ d, -9) for e, d in stubs.values()], 0)       # beyond the end of a root
    flesh = most(flesh, -chain(u, n, s, [(0, 0, OS - 3, 2.6), (0, 0, OS - .3, 1.9), (0, 0, OS + 1.6, 1.0)]), 1.2)
    border = lambda p: LINE.bend(p)[:, 2] - LINE.bend(np.array([0, 0, NECK_TOP]))[2]        # level in the end: the lowest of one skin and the highest of the other, which the file keeps exactly. Elsewhere it rounds them apart, and dark dots show
    sheets = [lambda x, z, k=k: knife(x, z) + k * walls.hollow(x, z) for k in (1, -1)]
    pad = most(walls.lining(u, n, s), NECK_TOP - s, .4)
    say('uterus with neck, cm3', volume(flesh, box), '; lining', volume(pad, box))
    # ---- the wall of the vagina round an H, which grips the neck: worked out now, since neck and vagina each keep a row of points along the rim where they meet
    vbox = Box((-31, -21, -10), (31, 21, OS + 24), .33 * ROUGH)
    u, n, s = vbox.xyz
    at = np.stack(np.broadcast_arrays(u, n, s), -1)
    neck = np.concatenate([box.at(flesh, q) + np.maximum(OS - 4 - q[..., 2], 0) for q in np.array_split(at, 24, 2)], 2).astype(np.float32)
    plain = walls.inside(u, n, s, neck, relief=False)
    roof = s - (walls.VAULT[0] + (walls.VAULT[1] - walls.VAULT[0]) * smooth(n, -11, 11))
    whole = least(plain, most(neck, roof, 1), 1.5)
    swollen = measured(whole, vbox, 9, 5) - (walls.WALL + 2.7)  # swell by 5.7, shrink by 3: the wall, and the grooves outside half filled; at its sides the next shape melts into it and adds the rest
    outer = walls.outside(u, n, s, measured(swollen, vbox, 9, 12) + 3)
    space = walls.inside(u, n, s, neck)
    wall = most(most(least(outer, neck + 1.0, 3), -(neck + 1.3), .1), -s, 4.5)  # its rim dips into the neck, so that the two meet in a clean line; at the opening it ends in a round cushion
    wall = most(wall, -space, .9)

    cushion, body = box.surface(pad), box.surface(flesh)
    body = split(body, -past(body[0]))[0]
    rings, faces = {}, {}
    for key, (at, way) in stubs.items():                                      # each root ends in a ring, on which tube or ligament goes on
        i, ring_ = end_ring(body[0], at, way)
        rings[key], body = LINE.bend(ring_), lifted(*body, i, .012 * way)
        faces[key] = ring_, way, .5 if key[0] == 'tube' else .01                 # taken off, tubes and cords leave a cut face behind, and show one: they are no hollow sleeves
    for (own, face), tail, group, side in zip(halves(body, lambda p: np.maximum(box.at(flesh, p), past(p)), sheets[0], .75 * ROUGH, sheets[1]), ('', '-front'), (STAY, FRONT), (1, -1)):
        above, below = split(face, border(face[0]))
        soft, rest = split(above, -walls.outline(walls.LINING, above[0][:, 0], above[0][:, 2]))
        for key, name, skin, cut in zip(('uterus', 'cervix'), ('Uterus', 'Cervix'), split(own, border(own[0])), (rest, below)):
            name += ', back half' if side > 0 else ''            # the front half is what one sees while all is closed: it has the plain name
            if key == 'cervix':
                for off in (2, 5, 9):                                        # rows of points above the grip of the vagina, so that the shade there and behind the bladder fades evenly
                    skin = ringed(skin, vbox.at(outer, skin[0]) - off, whole=True)
                skin = ringed(skin, vbox.at(wall, skin[0]) - .15)
            put(key + tail, name, group, 'outside', *skin, way=LINE, uv=outer_uv(skin[0], side))
            put(key + tail, name, group, 'cut', *cut, way=LINE, uv=face_uv(cut[0]))
        name = 'Uterine lining' + (', back half' if side > 0 else '')
        put('uterine-lining' + tail, name, group, 'lining', *soft, way=LINE, uv=face_uv(soft[0]))
        back = trim(*cushion, side * (cushion[0][:, 1] - knife(cushion[0][:, 0], cushion[0][:, 2])))[:3]
        put('uterine-lining' + tail, name, group, 'lining', *back, way=LINE, uv=face_uv(back[0]))
        for face_ in (stump(*q) for q in faces.values()):
            here = side * (face_[0][:, 1] - knife(face_[0][:, 0], face_[0][:, 2]))
            if here.max() > .05:
                put('uterus' + tail, 'Uterus' + (', back half' if side > 0 else ''), group, 'tube cut', *trim(*face_, here)[:3], way=LINE)
    say('uterus done')

    # ================================================================ vagina
    held = lambda q, pale: np.where(stays(*q[:2]) != -2, stays(*q[:2]), pale)     # the corners of its edges stay, as in stays()
    body = vbox.surface(wall)
    say('vagina, cm3', volume(wall, vbox))
    for (own, face), tail, group, side in zip(halves(body, lambda p: vbox.at(wall, p), knife, .9 * ROUGH), ('', '-front'), (STAY, FRONT), (1, -1)):
        name = 'Vagina' + (', back half' if side > 0 else '')
        wet, coat = (ringed(q, box.at(flesh, q[0]) + np.maximum(OS - 4 - q[0][:, 2], 0) - .15) for q in split(own, 1.0 - vbox.at(space, own[0])))
        put('vagina' + tail, name, group, 'vagina lining', *wet, way=LINE, uv=wet_uv(wet[0]))
        put('vagina' + tail, name, group, 'vagina', *coat, way=LINE, fibre=unit(np.stack([.45 * noise(*(coat[0] / [1, 1, 2]).T, 9, 86), .45 * noise(*(coat[0] / [1, 1, 2]).T, 9, 87), 0 * coat[0][:, 0] + 1], 1)), second=held(coat, (.45 + .10 * noise(*(coat[0] / [1, 1, 3]).T, 6, 16)) * smooth(abs(coat[0][:, 1]), .8, 5)))
        put('vagina' + tail, name, group, 'cut', *face, way=LINE, uv=face_uv(face[0]))
    say('vagina done')

    # a coarse map of how far everything is from uterus and vagina, in the body's axes, for what must not run into them
    room = Box((-46, 20, -34), (46, 104, 136), 1.0)
    at = np.stack(np.meshgrid(room.x, room.y, room.z, indexing='ij'), -1).reshape(-1, 3)
    q = LINE.straight(at)
    lift = lambda b, a, q: b.at(a, q) + np.linalg.norm(q - np.clip(q, b.low, b.low + (np.array(b.shape) - 1) * b.step), axis=1)
    organ = np.minimum(lift(box, flesh, q), lift(vbox, outer, q)).reshape(room.shape).astype(np.float32)
    clear_of = lambda p: room.at(organ, p) + np.linalg.norm(p - np.clip(p, room.low, room.low + (np.array(room.shape) - 1) * room.step), axis=-1)

    # ================================================================ tubes
    tbox = Box((-11, -11, -1), (11, 11, 117), .25 * ROUGH)
    a, b, l = np.broadcast_arrays(*tbox.xyz)
    R = np.interp(l, *np.transpose(walls.TUBE))
    r = np.sqrt(a * a + b * b)
    for side, way in tubes.items():
        pid, name = name_of(side, 'Fallopian tube')
        near = r < R + 1
        outer, shell = (np.where(near, 9, r - R).astype(np.float32) for _ in range(2))
        o, space = walls.tube(a[near], b[near], l[near], 100 + side, cut=side < 0)
        root = l[near] < START + 6                                           # it goes on from the root exactly as that ends, and a little deeper inside it
        at = np.concatenate([box.at(flesh, LINE.straight(way.bend(q))) for q in np.array_split(np.stack([a[near], b[near], l[near]], 1)[root], 8)])
        o[root] = at + (o[root] - at) * smooth(l[near][root], START + .5, START + 5)
        outer[near], shell[near] = o, most(o, -space, .2)
        v, f, m = tbox.surface(shell)
        p0, *axes = (q[0] for q in way.frame(np.array([START])))
        v, f, m = joined((v, f, m), lambda p: p[:, 2] - START, (rings['tube', side] - p0) @ np.transpose(axes) + [0, 0, START])
        if side > 0:                                                         # stays closed: only its mouth shows the folds
            inner = tbox.at(outer, v) < -.45
            keep = np.where(inner, v[:, 2] - 88, 1.0)
            v, f, m = trim(v, f, m, keep)[:3]
        both = [((v, f, m), None)] if side > 0 else halves((v, f, m), lambda p: tbox.at(shell, p), lambda x, z: .10 * noise(x, 0 * x, z, 5, 77), .5 * ROUGH)
        for (own, face), tail, more in zip(both, ('', '-front'), ('' if side > 0 else ', back half', '')):
            skin, folds = split(own, .35 + tbox.at(outer, own[0]))
            run = np.tile([0., 0, 1], (len(skin[0]), 1))
            put(pid + tail, name + more, SIDES, 'tube', *skin, way=way, fibre=run, second=held(skin, (.25 + .25 * noise(*skin[0].T, 3, 5)) * smooth(skin[0][:, 2], START, START + 8)))
            put(pid + tail, name + more, SIDES, 'fringe', *folds, way=way, fibre=np.tile([0., 0, 1], (len(folds[0]), 1)), second=1 - .28 * smooth(folds[0][:, 2] + 4 * noise(*folds[0].T, 4, 8), 101, 113))      # toward the mouth they take on the red of the fringe
            if face:
                put(pid + tail, name + more, SIDES, 'tube cut', *face, way=way)
            ring_, _, hole = faces['tube', side]
            end = stump((LINE.bend(ring_) - p0) @ np.transpose(axes) + [0, 0, START], [0, 0, -1.], hole)
            put(pid + tail, name + more, SIDES, 'tube cut', *(end if side > 0 else trim(*end, end[0][:, 1] * (-1 if tail else 1))[:3]), way=way)
        # ---- the fringe: fingers that grow on from the folds at the rim of the funnel, slender and tapering, and curl back
        rng = np.random.default_rng(7 + side)
        rim, end = 113.0, plan.ovary_point(side, 17.6, .4, .5)
        p0, A, B, T = (q[0] for q in way.frame(np.array([rim])))
        round_rim = np.interp(rim, *np.transpose(walls.TUBE))
        toward = np.arctan2((end - p0) @ B, (end - p0) @ A)
        shapes, spines = [], []

        def finger(axis, up, half, long, thick):
            """One finger: a soft strap along `axis`, `half` as wide, with a furrow along its middle and an uneven, wavy edge."""
            V, W = np.linspace(0, 1, len(axis)), np.linspace(-1, 1, 13)
            across = np.cross(up, along(axis))
            a, b, c = rng.uniform(0, 2 * np.pi, 3)
            wave = lambda size, k: np.sin(2 * np.pi * V[:, None] * long / size + k)
            wide = half[:, None] * W * (1 + .24 * np.where(W > 0, wave(3.6, a), wave(3.0, b)) * abs(W))
            high = half[:, None] * (.34 * np.where(W > 0, wave(5.4, b), wave(4.6, c)) * abs(W) ** 1.5 - .40 * np.cos(np.pi * W / 2) + .16 * np.cos(2.6 * np.pi * W + c))
            m = axis[:, None] + across[:, None] * wide[..., None] + up[:, None] * high[..., None]
            nn = unit(np.cross(np.gradient(m, axis=0), np.gradient(m, axis=1))).reshape(-1, 3)
            h = (thick * (1 - .35 * V)[:, None] * np.sqrt(1.05 - W ** 6)).reshape(-1, 1)
            d = layer(grid(m)[1], m.reshape(-1, 3) + nn * h, m.reshape(-1, 3) - nn * h)
            shapes.append((d['v'], d['f']))
            spines.append((axis, along(axis), V * long))

        for inward, count, size, first, last in ((0, 15, (11, 17), (24, 44), (62, 128)), (1.7, 13, (8.5, 14), (8, 28), (45, 105)), (3.5, 9, (6, 10.5), (-4, 12), (20, 70))):
            for k in range(count):
                turn = 2 * np.pi * (k + .37 * inward + rng.uniform(-.24, .24)) / count + toward + np.pi / 15
                e = np.cos(turn) * A + np.sin(turn) * B
                size_, V = rng.uniform(*size), np.linspace(0, 1, 26)
                bend = np.radians(rng.uniform(*first)) + np.radians(rng.uniform(*last) - 30) * V ** 1.2
                axis = p0 + e * (round_rim - .5 - inward) - T * (2.2 + inward) + np.cumsum(size_ / 25 * (np.sin(bend)[:, None] * e + np.cos(bend)[:, None] * T), 0)
                axis = axis + np.cross(T, e) * (rng.uniform(-3, 3) * V ** 2 + .7 * np.sin(2 * np.pi * (V * size_ / 8 + rng.random())) * V)[:, None]
                half = (.55 + 1.85 * (1 - V) ** .75) * rng.uniform(.80, 1.10) * (1 - .07 * inward) * np.sqrt(1.02 - np.clip((V - .9) / .1, 0, 1) ** 2)
                finger(axis, np.cos(bend)[:, None] * e - np.sin(bend)[:, None] * T, half, size_, .46)
        # the one long finger that reaches the ovary
        root = p0 + (np.cos(toward) * A + np.sin(toward) * B) * 6.2 - T * 1.5
        spine = curve([root, root * .66 + end * .34 + [0, 2.2, -2.6], root * .3 + end * .7 + [0, 2.0, -2.0], end], 34)
        up = unit(np.cross(np.cross(along(spine), [0, 1, .3]), along(spine)))
        finger(spine, up, np.linspace(2.3, .9, 34), 19, .5)
        v, f = join(*shapes)
        fbox = Box(v.min(0) - 1.5, v.max(0) + 1.5, .27 * ROUGH)
        q = distance(v, f, fbox, 1.5, 1.5)                                   # melted together where they touch, their edges rounded
        for k in range(3):
            q = (np.roll(q, 1, k) + 2 * q + np.roll(q, -1, k)) / 4
        at = np.stack(np.broadcast_arrays(*fbox.xyz), -1) - p0
        ahead = at @ T
        off = np.linalg.norm(at - ahead[..., None] * T, axis=-1) - np.interp(rim + ahead, *np.transpose(walls.TUBE))
        q = most(q, np.min([-ahead, off + .4, .8 - off], 0), .3)             # none of them comes out through the wall of the funnel above its rim
        v, f, m = without_crumbs(*fbox.surface(q))
        spots, runs, deep = (np.concatenate(k) for k in zip(*spines))
        near = np.concatenate([((part[:, None] - spots[None]) ** 2).sum(-1).argmin(1) for part in np.array_split(v, max(1, len(v) // 4000))])
        put(*name_of(side, 'Fimbriae'), SIDES, 'fringe', v, f, m, fibre=runs[near], second=.72 - .34 * smooth(deep[near] + 3 * noise(*v.T, 4, 9), 0, 12) + .10 * noise(*v.T, 1.8, 39))
    say('tubes and fringes', {side: round(w.long, 1) for side, w in tubes.items()})

    # ================================================================ ovaries
    obox = Box((-21, -12, -13), (21, 12, 13), .3 * ROUGH)
    x, y, z = obox.xyz
    ball = lambda c, r: np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) - r
    for side in (1, -1):
        pid, name = name_of(side, 'Ovary')
        centre, axes = plan.ovary_place(side)
        out = lambda p: p @ axes + centre
        turned = lambda q: q @ axes
        spots = plan.FOLLICLES if side > 0 else [(-c[0] * .9 + (3 if i % 2 else -1), -c[1] * .9 + 2 * (-1) ** i, c[2] * .8, w) for i, (*c, w) in enumerate(plan.FOLLICLES)]
        sacs = [plan.sac(x, y, z, c, w, i) for i, (*c, w) in enumerate(spots)]
        skin = plan.egg(x, y, z) + .50 * noise(x, y, z, 7, 60 + side) + .30 * noise(x, y, z, 3.4, 62 + side) + .12 * noise(x, y, z, 1.7, 64 + side)
        for q in sacs:                                                       # they push the skin out a little
            skin = least(skin, q - .75, 2.0)
        if side > 0:
            skin = least(skin, ball(plan.YELLOW, plan.YELLOW_WIDE / 2) - .9, 2.5)
        say(name, 'cm3', volume(skin, obox))
        body = obox.surface(skin)
        if side < 0:
            for part, k in zip(split(body, body[0][:, 1]), (1, -1)):         # in two shapes, since its picture is one half beside the other
                put(pid, name, SIDES, 'right ovary', out(part[0]), part[1], turned(part[2]), uv=ovary_uv(part[0], k))
            continue
        # the left one is cut from its attached to its free edge
        sacs = np.min(sacs, 0)
        solid_ = most(skin, -sacs, .1)
        knife_ = lambda p, q: .22 * noise(p, 0 * p, q, 6, 66)

        def swell(p, q):
            """How far the cut surface stands out: the yellow body swells, with creases between its folds and a sunken middle; the rest is a little uneven."""
            outer, inner, lobe = plan.folded(p, q)
            band = smooth(outer, 0, .7) * (.18 + .42 * lobe) * (1 - smooth(inner, -.5, .4)) - .55 * smooth(inner, -.3, .7) * (1 + .5 * noise(p, 0 * p, q, 1.5, 743))
            rest = .13 * noise(p, 0 * p, q, 2.4, 741) + .08 * noise(p, 0 * p, q, 1.1, 742)
            return (band + rest) * smooth(-obox.at(solid_, np.stack([p, 0 * p, q], -1)), .1, .8)
        ov = halves(obox.surface(solid_), lambda p: obox.at(solid_, p), lambda p, q: knife_(p, q) - swell(p, q), .5 * ROUGH, lambda p, q: knife_(p, q) + swell(p, q))
        dome = lambda p, q: .05 - .75 * smooth(-obox.at(sacs, np.stack([p, 0 * p, q], -1)), 0, 1.8)       # the clear fluid left in them creeps up at the rim
        wet = halves(obox.surface(sacs - .08), lambda p: obox.at(sacs, p) - .08, lambda p, q: knife_(p, q) - dome(p, q), .4, lambda p, q: knife_(p, q) + dome(p, q))
        for k, (tail, more) in enumerate((('', ', back half'), ('-front', ''))):
            own, face = ov[k]
            own = split(own, obox.at(sacs, own[0]) - .12)         # its skin, and the lining of the follicles
            put(pid + tail, name + more, SIDES, 'left ovary', out(own[0][0]), own[0][1], turned(own[0][2]), uv=ovary_uv(own[0][0], 1 - 2 * k), second=stays(*own[0][:2]))
            gold, rest = split(face, plan.folded(face[0][:, 0], face[0][:, 2])[0])
            put(pid + tail, name + more, SIDES, 'ovary cut', out(rest[0]), rest[1], turned(rest[2]), uv=ovary_face_uv(rest[0]), second=stays(*rest[:2]))
            put('corpus-luteum' + tail, 'Corpus luteum' + more, SIDES, 'ovary cut', out(gold[0]), gold[1], turned(gold[2]), uv=ovary_face_uv(gold[0]), second=stays(*gold[:2]))
            put('follicles' + tail, 'Follicles' + more, SIDES, 'follicle wall', out(own[1][0]), own[1][1], turned(own[1][2]), second=stays(*own[1][:2]))
            put('follicles' + tail, 'Follicles' + more, SIDES, 'follicle fluid', out(wet[k][1][0]), wet[k][1][1], turned(wet[k][1][2]))
    say('ovaries done')

    # ================================================================ the sheet, the cords and the vessels of each side
    for side in (1, -1):
        way = tubes[side]
        # ---- vessels first: their middle lines give way to one another, to the ureter, and to walls, ovary and tube
        pipe = plan.even(plan.ureter(side), [2.3, 2.3])
        centre, axes = plan.ovary_place(side)
        mid = way.bend(np.stack([0 * np.arange(0, 104, 2.), 0 * np.arange(0, 104, 2.), np.arange(0, 104, 2.)], 1))
        def beside(line, r):
            def field(p):
                d = np.linalg.norm(p[:, None] - line[None], axis=2)
                return (d - r).min(1)
            return field
        egg_at = lambda p: (lambda q: ((abs(q[:, 0] / 18.4) ** 2.1 + abs(q[:, 1] / 8.4) ** 2.1 + abs(q[:, 2] / 10.4) ** 2.1) ** (1 / 2.1) - 1) * 8.6)((p - centre) @ axes.T)
        def free(field):
            def room_(p):
                g = np.stack([field(p + .3 * e) - field(p - .3 * e) for e in np.eye(3)], 1)
                return field(p), g / np.linalg.norm(g, axis=1, keepdims=True).clip(1e-6)
            return room_
        own_ = curve(plan.ovarian_ligament(side), 60)
        in_way = [clear_of, beside(pipe[0], pipe[1][0]), beside(own_[:, :3], own_[None, :, 3]), egg_at, beside(mid, np.interp(np.arange(0, 104, 2.), *np.transpose(walls.TUBE))[None])]
        uneven = lambda p, r, by, k: r * (1 + by * noise(*p.T, 5, 160 + k) + .5 * by * noise(*p.T, 2.2, 180 + k))       # no vessel is equally wide all along, least of all a vein
        lines = settle({'red': [(p, uneven(p, r, .10, k), 1.) for k, (p, r) in enumerate(plan.arteries(side))], 'blue': [(p, uneven(p, r, .24, 9 + k), FLAT) for k, (p, r) in enumerate(plan.veins(side))]}, [free(q) for q in in_way], gap=.45, rounds=240)
        red, blue = ([(p, r) for p, r, _ in lines[k]] for k in ('red', 'blue'))
        for tree in (red, blue):                                             # the branch of the vagina ends inside its wall
            p, r = tree[-1]
            space, way_ = free(clear_of)(p)
            tree[-1] = p - way_ * ((space + r + 1.4) * smooth(np.arange(len(p)) - len(p), -13, 0))[:, None], r
        near = lambda A, B: min(float((np.linalg.norm(p[:, None] - q[None], axis=2) - r[:, None] - w[None]).min()) for p, r in A for q, w in B)
        say(f'gaps, mm: artery to vein {near(red, blue):.2f}, artery to ureter {near(red, [pipe]):.2f}, vein to ureter {near(blue, [pipe]):.2f}, to walls {min(float((clear_of(p) - r).min()) for p, r in red + blue):.2f}, to ovary {min(float((egg_at(p) - r).min()) for p, r in red + blue):.2f}')

        cords = {k: curve(g(side), 90) for k, g in (('round', plan.round_ligament), ('own', plan.ovarian_ligament), ('sacral', plan.uterosacral_ligament))}
        # ---- the sheet: a middle surface, and how far its two layers part around what runs between them
        top = way.bend(np.stack([0 * np.arange(0, 92, 6.), 0 * np.arange(0, 92, 6.), np.arange(0, 92, 6.)], 1))
        by_wall = np.array([at_wall(side, w, 1, h) for w, h in ((22, 58), (19, 50), (15, 42), (11, 33), (10, 26), (11, 16), (22, 6))])
        far = np.array([[side * 104, 65, 103], [side * 98, 65, 87], [side * 88, 67, 75], [side * 74, 72, 60], [side * 60, 73, 49], [side * 45, 71, 41.5]])
        known = np.concatenate([top, by_wall, far, [[side * 60, 60, 90], [side * 60, 64, 74], [side * 42, 62, 81], [side * 40, 68, 63]]])
        kernel = lambda p, q: (lambda d: d * d * np.log(d + 1e-9))(np.linalg.norm(p[:, None] - q[None], axis=-1) / 40)
        P = known[:, [0, 2]]
        M = np.block([[kernel(P, P) + .02 * np.eye(len(P)), np.ones((len(P), 1)), P / 40], [np.ones((1, len(P))), np.zeros((1, 3))], [P.T / 40, np.zeros((2, 3))]])
        w = np.linalg.solve(M, np.concatenate([known[:, 1], np.zeros(3)]))
        middle = lambda p: kernel(p, P) @ w[:len(P)] + w[len(P)] + p / 40 @ w[-2:] + .5 * noise(p[:, 0], 0 * p[:, 0], p[:, 1], 16, 80 + side)
        edge = np.concatenate([top[:, [0, 2]], [[side * 95, 105], [side * 97, 100.5], [side * 103, 100], [side * 102, 92], [side * 97, 85], [side * 91.5, 74.5], [side * 82, 68], [side * 75.5, 56.5], [side * 66, 52], [side * 58, 44], [side * 45, 39.5], [side * 31, 39.5]], by_wall[::-1][:, [0, 2]] - [side * .8, 0]])
        edge = curve(np.concatenate([edge, edge[:1]]), 420)[:-1]
        p2, f = fill(edge, 1.5 * ROUGH)
        base = middle(p2)

        def drape(paths, way_, reach):
            out = np.full(len(p2), 99.)
            for p, r in paths:
                if len(p):
                    d2 = (p2[:, None, 0] - p[None, :, 0]) ** 2 + (p2[:, None, 1] - p[None, :, 2]) ** 2
                    out = np.minimum(out, (way_ * p[None, :, 1] - r - .5 + d2 / (2 * (r + reach))).min(1))
            return way_ * out
        only = lambda line, test: tuple(q[test(line[0])] for q in line)
        cord = lambda k: (cords[k][:, :3], cords[k][:, 3])
        within = lambda p: abs(p[:, 0]) < 88                                 # what runs on beyond it lies in the suspensory ligament
        hilum = np.array([plan.ovary_point(side, a, 0, plan.attached_edge(a)) for a in np.linspace(-13, 12, 24)])
        inside_ = np.clip(-walls.ring(p2[:, 0], p2[:, 1], edge), 0, None)
        skirt = smooth(inside_, 0, 3.5)
        leaves_at = lambda near, far: skirt * (1 - smooth(abs(p2[:, 0]), near, far))         # each cord leaves the sheet little by little
        run_in = [only(q, within) for q in red + blue]
        front = base - .5 + np.minimum((least(base - .5, drape([cord('round')], 1, 2.5), 3) - base + .5) * leaves_at(42, 60), (least(base - .5, drape(run_in, 1, 2.5), 3) - base + .5) * leaves_at(66, 84))
        back = base + .5 + (most(base + .5, drape([cord('own'), only(pipe, lambda p: (abs(p[:, 0]) < 56) & (p[:, 2] > 49)), (hilum, np.full(24, .1))] + run_in, -1, 2.0), 3) - base - .5) * leaves_at(66, 84)
        d = layer(f, np.stack([p2[:, 0], front, p2[:, 1]], 1), np.stack([p2[:, 0], back, p2[:, 1]], 1))
        put(*name_of(side, 'Broad ligament'), CORDS, 'sheet', d['v'], d['f'], d['normal'], uv=sheet_uv(d['v']), fibre=unit(d['v'] - [side * 5, 60, 48]), second=np.full(len(d['v']), .95))

        # ---- cords
        def rooted(c, r):
            """A fine cord that starts within the wall: only from just under its surface on. What lies deeper gets no light, and that would show at its foot."""
            deep = -1.2 * r[0] - .1
            space, i = clear_of(c), np.arange(len(c))
            k = max(1, int(np.argmax(space > .15)))
            at = np.interp([deep, .15], space[:k + 1], i[:k + 1])
            i_ = np.concatenate([at, i[i > at[1] + .4]])
            return np.stack([np.interp(i_, i, q) for q in c.T], 1), np.interp(i_, i, r)

        def rope(q, box_, line, seed, rough_=.22, root=None):
            """The surface of a cord, with low ridges along it, and the way its fibres run. From a root in the wall of the uterus (its end, its way, and
            the ring there) it goes on exactly as that ends."""
            on = lambda p: (p - root[0]) @ root[1]
            if root:
                at = np.stack(np.broadcast_arrays(*box_.xyz), -1)
                near = (on(at) > -2) & (on(at) < 6) & (np.linalg.norm(at - root[0] - on(at)[..., None] * root[1], axis=-1) < 4.6)
                l, wall_ = on(at[near]), box.at(flesh, LINE.straight(at[near]))
                q = q.copy()
                q[near] = wall_ + (q[near] - wall_) * smooth(l, .3, 6)
            v, f, m = box_.surface(q)
            if root:
                v, f, m = joined((v, f, m), on, root[2])
            fine = curve(line, 700)
            i = np.concatenate([((part[:, None] - fine[None]) ** 2).sum(-1).argmin(1) for part in np.array_split(v, max(1, len(v) // 4000))])
            t = along(fine)[i]
            d = (v - fine[i]) - np.einsum('ij,ij->i', v - fine[i], t)[:, None] * t
            v = v + m * ((rough_ * noise(*(d * 1.0).T, 1.7, seed) + .5 * rough_ * noise(*v.T, 5, seed + 1)) * (smooth(on(v), 0, 5) if root else 1))[:, None]
            return v, f, follow(v, line, along(line))
        fibres = lambda v, seed, base_=.25: np.clip(base_ + .3 * noise(*v.T, 4, seed), 0, 1)
        def root_of(key):
            at, way_ = stubs[key, side]
            at, on_ = LINE.bend(np.stack([at, at + .1 * way_]))
            return at, unit(on_ - at), rings[key, side]
        cbox = Box((min(side * 14, side * 120), 26, 60), (max(side * 14, side * 120), 100, 130), .5 * ROUGH)
        gx, gy, gz = cbox.xyz
        p, root = cords['own'], root_of('own')
        v, f, run = rope(branches([(p[:, :3], p[:, 3], None, 1.)], cbox, 1), cbox, p[:, :3], 90, root=root)
        for key, name in (('own', 'Ovarian ligament'), ('round', 'Round ligament')):
            ring_, out, hole = faces[key, side]
            put(*name_of(side, name), CORDS, 'tube cut', *stump(ring_, -out, hole), way=LINE)
        put(*name_of(side, 'Ovarian ligament'), CORDS, 'ovarian ligament', v, f, fibre=run, second=held((v, f), fibres(v, 9) * smooth((v - root[0]) @ root[1], 1, 9)))
        # the suspensory ligament: a thin flat fold round the vessels of the ovary, which spreads out onto its pole. Clear like the sheet, so that they show
        over = [(p[k], r[k]) for p, r in (red[1], blue[-2]) for k in [abs(p[:, 0]) > 80]]
        at_x = np.linspace(82, 117, 47)
        a_, v_ = (np.stack([np.interp(at_x, abs(p[:, 0]), c) for c in p.T], 1) for p, _ in over)
        line, across = (a_ + v_) / 2, unit(v_ - a_)
        strands = []
        for k in np.linspace(-1, 1, 15):                                     # threads side by side, melted into one fold 8 mm wide
            foot = [plan.ovary_point(side, a, -.6 * k, 1.5 - 7.2 * k) for a in (13.5 - 5 * k * k, 17.6 - 4.5 * k * k)]
            c = curve(np.concatenate([foot, [line[6] + across[6] * 4.6 * k], line[12::4] + across[12::4] * 3.9 * k]), 60)
            strands.append((c, np.interp(np.linspace(0, 1, 60), [0, .1, 1], [.45, .6, .6]), None, 1.))
        q = least(branches(strands, cbox, 1.0), branches([(p, r + .5, None, 1.) for p, r in over], cbox, 2), 2.5)
        q = most(q, abs(gx) - 115.5 + .5 * noise(0 * gx, gy, gz, 3, 93), .5)
        v, f, m = cbox.surface(q)
        put(*name_of(side, 'Suspensory ligament'), CORDS, 'sheet', v, f, m, uv=sheet_uv(v), fibre=follow(v, *(np.concatenate([g(c[0]) for c in strands]) for g in (lambda c: c, along))), second=np.full(len(v), .95))
        p, root = cords['round'], root_of('round')
        rbox = Box((min(side * 9, side * 84), -6, 58), (max(side * 9, side * 84), 64, 106), .4 * ROUGH)
        c, r = p[:, :3], p[:, 3]
        up = unit(np.cross(along(c), np.cross([0, 0, 1.], along(c))))        # a band, higher than thick: two strands side by side, melted into one
        ends = np.interp(np.arange(90), [0, 78, 89], [1, 1, 1.5])
        strands = [(c + up * (k * .28 * r * ends)[:, None] + .5 * (ends - 1)[:, None] * np.stack([noise(*c.T, 5, 150 + j) for j in range(3)], 1), r * (.70 - .55 * (ends - 1)), None, 1.) for k in (-1.7, -.9, 0, .8, 1.6)]
        v, f, run = rope(branches(strands, rbox, 1.2), rbox, c, 96, .28, root)
        put(*name_of(side, 'Round ligament'), CORDS, 'round ligament', v, f, fibre=run, second=held((v, f), fibres(v, 10) * smooth((v - root[0]) @ root[1], 1, 14)))
        p = cords['sacral']
        rng = np.random.default_rng(100 + side)
        sbox = Box((min(side * 3, side * 44), 70, 34), (max(side * 3, side * 44), 146, 80), .5 * ROUGH)
        t = np.linspace(0, 1, 90)
        strands = [(p + np.stack([side * k * .35 * (1 - .4 * t), 0 * t, k * (3.0 - 1.9 * smooth(t, .1, .8)) + .5 * np.sin(5 * t + k)], 1), (2.3 - .9 * t) * (1 - .55 * smooth(t, .92, 1)), None, 1.) for k in (-2, -1, 0, 1, 2)]
        v, f, run = rope(branches(strands, sbox, 1.6), sbox, p, 98, .3)
        put(*name_of(side, 'Uterosacral ligament'), CORDS, 'sinew', v, f, fibre=run, second=fibres(v, 11, .35))
        # the cardinal ligament: a loose bed of strands from neck and vault to the side wall, about equally high all along. Most lie behind vessels and
        # ureter; a few below the artery pass in front of the ureter, which so runs through the bed
        kbox = Box((min(side * 8, side * 79), 58, 30), (max(side * 8, side * 79), 112, 84), .7 * ROUGH)
        strands, t = [], np.linspace(0, 1, 60)
        others, crossing = [beside(pipe[0], pipe[1][0])] + [beside(p, r) for p, r in red + blue], 9.
        for k in range(52):
            low, deep, ahead = rng.uniform(0, 1), rng.uniform(0, 1), k >= 42
            foot = 70 - 25 * np.clip(low + rng.normal(0, .20), 0, 1) if not ahead else rng.uniform(44, 56)      # they cross on the way
            b = np.array([side * (np.interp(foot, [45, 51, 57, 63, 70], [71, 73, 73, 72, 67]) - rng.uniform(.5, 7)), (92 + 9 * deep if not ahead else rng.uniform(87, 92)), foot])
            if ahead:
                wide, up_ = rng.uniform(11, 16), rng.uniform(0, 9)
                a, on = (q[np.flatnonzero(clear_of(q) < gap)[0]] for q, gap in ((np.array([at_wall(side, u, back, up_) for back in np.linspace(-26, 0, 131)]), gap) for u, gap in ((wide, -.8), (wide + 5, .3))))
                q = pipe[0][abs(pipe[0][:, 2] - a[2] - 1).argmin()]           # there the ureter crosses behind it
                c = [a, on, q + [0, -4.0 - rng.uniform(0, 1), 0], [side * 44, 73 + rng.uniform(-2, 2), a[2] * .45 + foot * .55], b]     # it comes out of the front wall so gently that no end shows
            else:
                a = at_wall(side, rng.uniform(10.4, 12), rng.uniform(4, 8), 24 - 18 * low)
                c = [a, a * .66 + b * .34 + [0, 3.0 + 7 * deep, rng.uniform(-2.5, 2.5)], a * .33 + b * .67 + [0, 1.2 + 4 * deep, rng.uniform(-2.5, 2.5)], b]
            c = curve(c, 60)
            c = c + (np.sin(np.pi * t) ** .5 * (smooth(t, .15, .4) if ahead else 1))[:, None] * np.stack([1.7 * noise(*c.T, 9, 120 + 3 * k + j) + .6 * noise(*c.T, 4, 420 + 3 * k + j) for j in range(3)], 1)
            if ahead:                                                        # thin ones, each by itself, clear of the ureter and the vessels
                for _ in range(16):
                    for field in others:
                        space, out_ = free(field)(c)
                        c = c + (np.maximum(.7 - space, 0) * smooth(t, .02, .08) * smooth(-t, -1, -.94))[:, None] * out_
                    c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
                crossing = min(crossing, float(others[0](c).min()))
                v, f = tube(*rooted(c, np.interp(t, [0, .12, .7, 1], [.12, .42, .36, .2]) * rng.uniform(.55, 1.2)), 6)
                put(*name_of(side, 'Cardinal ligament'), CORDS, 'sinew', v, f, fibre=follow(v, c, along(c)), second=fibres(v, 12, .55))
            else:
                strands.append((c, np.interp(t, [0, .15, .7, 1], [1.15, 1.05, .90, .45]) * rng.uniform(.65, 1.25), None, .75))
        say(f'thin strands in front of the ureter, mm from it: {crossing:.2f}')
        spots = np.concatenate([q[0] for q in strands])
        v, f, m = kbox.surface(branches(strands, kbox, 1.3))
        put(*name_of(side, 'Cardinal ligament'), CORDS, 'sinew', v, f, m, fibre=follow(v, spots, np.concatenate([along(q[0]) for q in strands])), second=fibres(v, 12, .45))

        # ---- vessels as they lie now, each kind melted into one tree, and their twigs
        nbox = Box((min(side * 14, side * 119), 52, 18), (max(side * 14, side * 119), 100, 127), .4 * ROUGH)
        trees = [('uterine-artery', 'Uterine artery', 'uterine artery', [red[0], red[2]]), ('ovarian-artery', 'Ovarian artery', 'uterine artery', [red[1]]),
                 ('uterine-veins', 'Uterine veins', 'uterine vein', blue[:-3] + blue[-1:]), ('ovarian-vein', 'Ovarian vein', 'uterine vein', blue[-3:-1])]
        for key, title, tissue, paths in trees:
            q = branches([(p, r, None, FLAT if tissue == 'uterine vein' else 1.) for p, r in paths], nbox, .8)
            end = {'uterine-artery': (paths[0][0][::-1], paths[0][1][0]), 'uterine-veins': (paths[0][0], paths[0][1][-1])}.get(key, (paths[-1][0], paths[-1][1][-1]))
            v, f, m = nbox.surface(open_end(q, nbox, *end, FLAT if tissue == 'uterine vein' else 1.))                    # where it is cut short, one sees into it
            put(f'{word[side].lower()}-{key}', f'{word[side]} {title[0].lower() + title[1:]}', CORDS, tissue, v, f, m)
        rng = np.random.default_rng(130 + side)

        def twig(key, title, tissue, stem, at, end, r, bow=(0, 0, 0), wavy=.8, into_wall=False):
            start = stem[0][int(at * (len(stem[0]) - 1))]
            p, r = plan.even(np.array([start, (start + end) / 2 + bow, end]), [r, r * .8, r * .6], side, wavy)
            p, r = rooted(p[::-1], r[::-1]) if into_wall else (p, r)
            put(f'{word[side].lower()}-{key}', f'{word[side]} {title[0].lower() + title[1:]}', CORDS, tissue, *tube(p, r, 7))
        climb = red[0]
        for k, at in enumerate(np.linspace(.60, .97, 8) + rng.uniform(-.018, .018, 8)):          # into the wall of the uterus, in front and behind, unevenly spaced
            h = LINE.straight(climb[0][int(at * (len(climb[0]) - 1))][None])[0, 2] - OS + rng.uniform(.5, 5)
            wide, r = np.interp(h, *np.array(walls.PEAR)[6:14].T[::-1]), rng.uniform(.36, .62)
            end = at_wall(side, wide - 1.6, (-6, 4.5, -2.5, 6.5)[k % 4] + rng.uniform(-1, 1), h)[None]
            for _ in range(6):                                               # its end lies in the wall, 1.6 mm deep
                gap, out_ = free(clear_of)(end)
                end = end - out_ * np.maximum(gap + 1.6, 0)[:, None]
            twig('uterine-artery', 'Uterine artery', 'uterine artery', climb, at, end[0], r, rng.uniform(-1.2, 1.2, 3), .9, True)
        for l in (30, 41, 48, 60, 72, 79):                                   # to the tube
            end = way.bend(np.array([[0, 0, float(l)]]))[0]
            i = np.linalg.norm(red[1][0] - end - [0, 0, -6], axis=1).argmin()
            at, end = i / (len(red[1][0]) - 1), end + unit(red[1][0][i] - end) * (np.interp(l, *np.transpose(walls.TUBE)) - .7)
            twig('ovarian-artery', 'Ovarian artery', 'uterine artery', red[1], at, end, rng.uniform(.32, .48), (side * rng.uniform(-3.5, 3.5), 0, rng.uniform(-1, 1)), 1.8)
        for a in (-11.5, -7, -4.5, 1.5, 7.5):                                # to the ovary
            end = plan.ovary_point(side, a, 0, plan.attached_edge(a) - 1)
            twig('ovarian-artery', 'Ovarian artery', 'uterine artery', red[1], (np.linalg.norm(red[1][0] - end, axis=1).argmin() + rng.uniform(-5, 5)) / (len(red[1][0]) - 1), end, rng.uniform(.34, .52), (side * rng.uniform(-1.5, 1.5), .4, .8), 1.2)
        for a in (-9, -5, 2.5, 6):
            end = plan.ovary_point(side, a, -2.2, 7.8)
            twig('ovarian-vein', 'Ovarian vein', 'uterine vein', blue[-3], (np.linalg.norm(blue[-3][0] - end, axis=1).argmin() + rng.uniform(-5, 5)).clip(0, len(blue[-3][0]) - 1) / (len(blue[-3][0]) - 1), end, rng.uniform(.5, .8), (side * rng.uniform(-1.5, 1.5), 0, -.8), 1.0)
        ubox = Box((min(side * 8, side * 63), 48, 18), (max(side * 8, side * 63), 93, 128), .4 * ROUGH)
        v, f, m = ubox.surface(open_end(branches([(*pipe, None, 1.)], ubox, 1), ubox, pipe[0][::-1], pipe[1][0]))
        put(f'{word[side].lower()}-female-ureters', f'{word[side]} ureter, lower end', CORDS, 'ureter', v, f, m)
    say('ligaments and vessels done')

    # ================================================================ clitoris, bulbs, glands, nerves
    lbox = Box((-48, 12, -50), (48, 100, -8), .45 * ROUGH)
    gx, gy, gz = lbox.xyz
    body = curve(plan.BODY, 60)
    legs = [curve(plan.leg(side), 90) for side in (1, -1)]
    shaft = branches([(body[:, :3], body[:, 3], None, 1.)] + [(p[:, :3], p[:, 3], None, 1.) for p in legs], lbox, 2.0)
    shaft = shaft + .16 * noise(gx, gy, gz, 6, 20) + .5 * np.exp(-(gx / .7) ** 2) * smooth(gz, -29, -22) * smooth(-gy, -40, -34)        # two bodies side by side, a shallow furrow on top
    tip = (np.sqrt((gx / 2.5) ** 2 + ((gy - plan.TIP[0]) / 2.6) ** 2 + ((gz - plan.TIP[1]) / 3.0) ** 2) - 1) * 2.6
    q = least(shaft, tip, .5)
    v, f, m = lbox.surface(q)
    lines = np.concatenate([body[:, :3]] + [p[:, :3] for p in legs])
    runs = np.concatenate([along(body[:, :3])] + [along(p[:, :3]) for p in legs])
    for tissue, part in zip(('clitoris', 'clitoris tip'), split((v, f, m), lbox.at(tip - shaft, v) - .3)):
        put('clitoris', 'Clitoris', LOW, tissue, *part, fibre=follow(part[0], lines, runs), second=np.where(stays(*part[:2]) != -2, stays(*part[:2]), np.clip(.55 + .35 * noise(*part[0].T, 5, 13), 0, 1)))
    for side in (1, -1):
        p = curve(plan.bulb(side), 70)
        v, f, m = lbox.surface(branches([(p[:, :3], p[:, 3], None, 1.)], lbox, 1) + .55 * noise(gx, gy, gz, 5, 15) + .30 * noise(gx, gy, gz, 2.4, 19))
        put(f'{word[side].lower()}-vestibular-bulbs', f'{word[side]} vestibular bulb', LOW, 'bulbs', v, f, m)
        c, duct = plan.gland(side)
        v, f, m = lbox.surface((np.sqrt(((gx - c[0]) / 2.6) ** 2 + ((gy - c[1]) / 3.3) ** 2 + ((gz - c[2]) / 2.6) ** 2) - 1) * 2.7 + .55 * noise(gx, gy, gz, 2.1, 16))
        put(f'{word[side].lower()}-vestibular-glands', f'{word[side]} vestibular gland', LOW, 'gland tissue', v, f, m)
        put(f'{word[side].lower()}-vestibular-glands', f'{word[side]} vestibular gland', LOW, 'gland tissue', *tube(curve(duct, 30), .5, 8))
        p = curve(plan.nerve(side), 110)                                     # the nerve lies on the leg and the body: half sunk in their coat
        hold = smooth(np.arange(110), 8, 34)[:, None]
        for _ in range(30):
            p = p + hold * .7 * lbox.slope(q, p) * (.35 - lbox.at(q, p))[:, None]
            p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        put(f'{word[side].lower()}-clitoral-nerves', f'{word[side]} clitoral nerve', LOW, 'nerve', *tube(p, np.interp(np.arange(110), [0, 55, 109], [1.5, 1.2, .5]), 10))
    say('clitoris, bulbs, glands, nerves done')

    # ================================================================ neighbors
    # ---- bladder: the outside of the atlas's, moved to where scans of young women have it, and then leaned against the upright neck and vagina
    cloud = []
    for ob, v, f in meshes(glob.glob(f'{ROOT}/research/body/atlas/urinary-bladder-female/*.glb')[0]):
        if 'fundus' in ob.name or 'trigone' in ob.name:
            cloud.append(v * 1000 - [MIDLINE, 0, 0] + [6, 8.5, 22.7])
    cloud = np.concatenate(cloud)
    c = np.array([cloud[:, 0].mean() * 0, 37, 29.])
    d, far = unit(cloud - c), np.linalg.norm(cloud - c, axis=1)
    lat, lon = np.linspace(-np.pi / 2, np.pi / 2, 73)[1:-1], np.arange(120) / 120 * 2 * np.pi
    ways = np.stack([np.cos(lat)[:, None] * np.cos(lon), np.cos(lat)[:, None] * np.sin(lon), np.repeat(np.sin(lat)[:, None], 120, 1)], -1)
    ways = np.concatenate([ways, ways * [-1, 1, 1]])                        # both sides alike
    near = np.arccos((ways.reshape(-1, 3) @ d.T).clip(-1, 1))
    top_ = np.array([np.quantile(far[k < np.radians(7)], .9) if (k < np.radians(7)).any() else np.nan for k in near]).reshape(2, 71, 120)
    top_ = np.nanmean(top_, 0)
    top_ = np.where(np.isnan(top_), np.nanmedian(top_), top_)
    for _ in range(24):
        top_ = (np.roll(top_, 1, 1) + np.roll(top_, -1, 1) + np.concatenate([top_[:1], top_[:-1]]) + np.concatenate([top_[1:], top_[-1:]]) + 2 * top_) / 6
    bbox = Box((-32, 12, -32), (32, 72, 64), .6 * ROUGH)
    gx, gy, gz = bbox.xyz
    bag = ways[:71] * top_[..., None] + c
    y = 61.8 - .72 * (61 - bag[..., 1])                                      # shorter from front to back, its front end down behind the bones, its back end up
    bag = distance(*solid(np.stack([bag[..., 0], y, 12.5 + 1.15 * (bag[..., 2] - 6) + 1.15 * (y - 57)], -1)), bbox, 40, 30)
    pipe = curve(plan.URETHRA, 60)
    away = clear_of(np.stack(np.broadcast_arrays(gx, gy, gz), -1).reshape(-1, 3)).reshape(bbox.shape).astype(np.float32)
    bag = most(least(bag, chain(gx, gy, gz, [(0, 41, 15, 9), (0, 53, 13, 7.5), (0, 57.6, 7.5, 5.4)]), 8), .4 - away, 5)
    v, f, m = bbox.surface(bag)
    say('bladder, cm3', volume(bag, bbox), v.min(0).round(1), v.max(0).round(1))
    run = np.cross(m, [1, 0, 0]) + .4 * np.array([1, 0, 0])
    put('bladder', 'Bladder', NEAR, 'bladder wall', v, f, m, fibre=unit(run), second=np.clip(.2 + .5 * noise(*v.T, 9, 17), 0, 1))
    q = branches([(pipe, np.full(60, 5.5), None, 1.)], bbox, 1)
    q = most(most(most(q, .3 - away, 1), gz - 7.5, .3), -28 - gz, 2)
    q = most(q, -chain(gx, gy, gz, [(0, 53.3, -28.4, 1.7), (0, 54, -24, .5)], 1.0), .5)
    v, f, m = bbox.surface(q)
    put('urethra', 'Urethra', NEAR, 'urethra', v, f, m)

    # ---- rectum: from its bend on the pelvic floor up along the sacrum
    way = Way([(0, 84.5, -6), (0, 91, 9), (0, 105, 24), (0, 121, 38), (0, 131, 54), (0, 129.5, 71), (0, 117, 84)])
    rb = Box((-22, -20, -4), (22, 20, way.long + 4), .7 * ROUGH)
    a, b, l = rb.xyz
    side_ = 2.4 * np.sin(l / 13.5)
    R = np.interp(l, [0, 8, 24, 48, 80, way.long], [7.3, 8.6, 14.2, 16.5, 14, 12.5]) + smooth(l, 6, 24) * (2.0 * np.sin(l / 7.3) * (a / 12).clip(-1, 1) + .7 * np.sin(l / 4.6 + 1))      # shallow bulges, by turns on the left and on the right
    q = np.sqrt((a - side_) ** 2 + (b / .86) ** 2) - R + .9 * noise(a, b, l, 11, 18)
    q = most(most(q, -(q + 3.2), .5), abs(l - way.long / 2) - way.long / 2, .6)
    v, f, m = rb.surface(q)
    put('rectum', 'Rectum', NEAR, 'bowel wall', v, f, m, way=way)

    # ---- pelvic floor: from the pubic bones and the side walls back and in, round the gap, to the tailbone
    n_, k_ = 72, 30
    t, w = np.linspace(0, 1, n_), np.linspace(0, 1, k_)
    rise = curve([(8, 43.5, -4), (16, 46.5, 1), (27, 54, 8), (40, 68, 14), (49, 88, 18), (53, 108, 20.5), (46, 123, 20), (30, 134, 19), (15, 141, 19), (5, 144.5, 19)], n_)
    seam = curve([(7.8, 45, -9), (12.4, 53.5, -12), (14.5, 64, -13.5), (14, 75, -12.5), (10.9, 85, -10), (5.5, 92, -8), (0, 95, -6.4), (0, 108, 0), (0, 124, 8.5), (0, 143.6, 18.2)], n_)
    seam[:, 0] = seam[:, 0].clip(0)
    as_one = np.arange(n_) >= np.flatnonzero(seam[:, 0] == 0)[0]             # from there back the two sides are one
    m = rise[:, None] * (1 - w)[None, :, None] + seam[:, None] * w[None, :, None]
    m[..., 2] -= 5.0 * np.sin(np.pi * w)[None] * np.linspace(.6, 1.2, n_)[:, None] * smooth(np.linalg.norm(rise - seam, axis=1), 2, 30)[:, None]
    sling = smooth(t, .02, .16) * smooth(-t, -.70, -.56)                     # its inner edge is a thicker sling, from the pubic bones round behind the bowel
    h = (1.9 + 1.5 * sling[:, None] * smooth(w, .66, .9)[None]) * ((.15 + .85 * smooth(t, 0, .10)) * (.15 + .85 * smooth(-t, -1, -.93)))[:, None] * (.4 + .6 * smooth(w, 0, .10))[None] * np.where(as_one[:, None], 1, np.sqrt(1.02 - smooth(w, .93, 1) ** 2)[None])
    h = h + .25 * noise(*m.reshape(-1, 3).T, 7, 24).reshape(n_, k_)
    for _ in range(16):                                                      # its inner edge gives way to the vagina, and the sheet follows softly
        gap, out_ = (q.reshape(n_, k_, -1) for q in free(clear_of)(m.reshape(-1, 3)))
        need = np.clip(.8 * h + .2 - gap[..., 0], 0, .5)
        worst = need.argmax(1)
        push = out_[np.arange(n_), worst] * need[np.arange(n_), worst][:, None]
        for _ in range(4):
            push[1:-1] = (push[:-2] + 2 * push[1:-1] + push[2:]) / 4
        m = m + push[:, None] * (w ** 1.6)[None, :, None]
    m[as_one, -1, 0] = 0
    half = m[:int(.6 * n_), -1]
    ring_ = np.concatenate([half, (half * [-1, 1, 1])[::-1]])
    say('gap in the pelvic floor, square cm', round(float(np.linalg.norm(np.cross(ring_ - ring_.mean(0), np.roll(ring_, -1, 0) - ring_.mean(0)).sum(0)) / 200), 1), '; wide', round(2 * float(half[:, 0].max()), 1), '; long', round(float(np.linalg.norm((half[0] - half[-1])[1:])), 1))
    both_ = np.concatenate([m, (m * [-1, 1, 1])[:, ::-1]], 1)                # from the left wall to the middle and on to the right wall
    nn = np.cross(np.gradient(m, axis=0), np.gradient(m, axis=1))
    nn[as_one, -1, 0] = 0
    nn = unit(np.concatenate([nn, (nn * [-1, 1, 1])[:, ::-1]], 1))
    h = np.concatenate([h, h[:, ::-1]], 1)
    f = grid(both_, flip=True)[1]
    f = f[~((f % (2 * k_) == k_ - 1).any(1) & (f % (2 * k_) == k_).any(1))]      # the two middle columns: a gap between them in front, the same points behind
    same = np.arange(both_.size // 3)
    same[np.flatnonzero(as_one) * 2 * k_ + k_] = np.flatnonzero(as_one) * 2 * k_ + k_ - 1
    d = layer(same[f], (both_ + nn * h[..., None]).reshape(-1, 3), (both_ - nn * h[..., None]).reshape(-1, 3))
    run = np.gradient(m, axis=0) * (.5 + 1.2 * w[None, :, None]) + np.gradient(m, axis=1) * 1.1 * (1 - .6 * w[None, :, None])
    run = unit(np.concatenate([run, (run * [-1, 1, 1])[:, ::-1]], 1)).reshape(-1, 3)
    pale = np.maximum(.8 * (1 - smooth(w, .0, .14))[None], .45 * as_one[:, None] * smooth(w, .90, 1)[None])                # tendon where it springs from the wall, along the seam, and at the tailbone
    pale = np.maximum(pale, .8 * smooth(t, .94, .985)[:, None])
    pale = np.concatenate([pale, pale[:, ::-1]], 1).reshape(-1)
    used = np.unique(same[f])
    put('pelvic-floor', 'Pelvic floor', NEAR, 'floor', d['v'], d['f'], d['normal'], fibre=np.concatenate([run[used]] * 2), second=np.concatenate([pale[used]] * 2))

    # ---- the bones as one pale shell, with the disc between the pubic bones
    pbox = Box((-166, -4, -54), (166, 186, 168), 1.5 * ROUGH)
    q = np.full(pbox.shape, 9., np.float32)
    for ob, v, f in meshes(glob.glob(f'{ROOT}/research/body/atlas/pelvis-female/*.glb')[0]):
        if 'spongy' in ob.name or not any(k in ob.name for k in ('ilium', 'ischium', 'pubis', 'sacrum', 'coccyx')):
            continue
        v, f = weld(v, f)
        one = abs(distance(v * 1000 - [MIDLINE, 0, 0], f, pbox, 9, 9))
        if 'pubis' in ob.name:                                               # the atlas's overlap by 2 mm; here they stop 2 mm from the midline
            one = most(one, 2.0 - (1 if '_L' in ob.name else -1) * pbox.xyz[0], .5)
        q = np.minimum(q, one)
    seal = .8 * pbox.step                                                    # thin shells there: closed up to so much, filled, and taken back by as much
    q = np.where(beyond(q < seal) | (q < seal), q - seal, -1)
    q = measured(q, pbox, 5, 9) + seal
    for k in (0, 1, 2) * 2:
        q = (np.roll(q, 1, k) + 2 * q + np.roll(q, -1, k)) / 4
    disc = lambda y, z: np.max([pbox.at(q, np.stack([0 * y + x, y, z], -1)) for x in (-5., 5.)], 0) + .3           # the outline of both bones beside their joint
    dbox = Box((-4, 4, -30), (4, 62, 10), .5 * ROUGH)
    gx, gy, gz = dbox.xyz
    v, f, m = dbox.surface(most(disc(*np.broadcast_arrays(gy, gz)), abs(gx) - 1.9, 1.2))       # the disc fills the gap between them and reaches no farther than they do
    put('pelvis', 'Pelvis', NEAR, 'glass disc', v, f, m)
    q = np.where(pbox.xyz[1] < 66, most(q, 2.1 - abs(pbox.xyz[0]), .8), q)
    gbox = Box((-122, -4, -54), (122, 186, 168), 2.6 * ROUGH)                 # smooth as they are, a coarser grid holds them
    q = np.stack([pbox.at(q, np.stack(np.broadcast_arrays(x, gbox.y[:, None], gbox.z[None]), -1)) for x in gbox.x])
    v, f, m = gbox.surface(q, .4)                                            # by a hair thicker, so that thin places do not break up on it
    v, f, m = trim(v, f, m, 119 - np.sqrt(v[:, 0] ** 2 + (v[:, 1] - 92) ** 2))[:3]
    put('pelvis', 'Pelvis', NEAR, 'glass bone', v, f, m)
    say('neighbors done')
