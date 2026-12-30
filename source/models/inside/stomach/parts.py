"""The stomach page: what the kit is given (models/inside/prepare.py), and what the page says about it (models/inside/make_manifest.py).
The shapes are made beforehand by make.sh in this folder; see the first lines of outline.py, skin.py, fields.py, wall.py, folds.py, bodies.py, vessels.py, gland.py."""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = f'{HERE}/tmp'
SOURCES, RULES = [], []
CREDIT = 'Outline after BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html); remodeled and painted. Everything else modeled for this page.'
AHEAD = np.array([-.18, -.68, .71]) / np.linalg.norm([-.18, -.68, .71])      # the way the front wall faces
UP = np.array([0, 0, 1.]) - AHEAD * AHEAD[2]
UP /= np.linalg.norm(UP)
RIGHT = np.cross(UP, AHEAD)
MIDDLE = np.array([54., -141, 1100])
GLAND, LINING, OBLIQUE, CIRCULAR, LONG, OUT = GROUPS = ['Gland', 'Lining', 'Oblique muscle', 'Circular muscle', 'Lengthwise muscle', 'Outside']
UPWARD = .5 * np.array([0, 0, 1 / UP[2]]) + .5 * UP                          # up the picture, halfway between straight up and along the front wall
lay = lambda r, h, a=0: (RIGHT * r + UPWARD * h + AHEAD * a).round(1).tolist()       # mm to the viewer's right, up and nearer, seen square on

BACK = {'serosa': OUT, 'long-muscle': LONG, 'circular-muscle': CIRCULAR, 'pyloric-sphincter': CIRCULAR, 'oblique-muscle': OBLIQUE, 'submucosa': LINING, 'lining': LINING, 'esophagus-end': LINING, 'duodenum-start': LINING}
GREATER, LESSER = ('curve-fat', 'stomach-arteries', 'stomach-veins'), ('lesser-fat', 'lesser-arteries', 'lesser-veins')
CELLS = ('pit-cells', 'neck-cells', 'parietal-cells', 'chief-cells', 'hormone-cells')
GROUP = {**BACK, **{f'{k}-front': g for k, g in BACK.items()}, **dict.fromkeys((*GREATER, *LESSER, 'vagus-branches'), OUT), **dict.fromkeys(('gastric-gland', *CELLS), GLAND)}
NAME = {'serosa': 'Outer coat', 'long-muscle': 'Lengthwise muscle', 'circular-muscle': 'Circular muscle', 'pyloric-sphincter': 'Pyloric sphincter', 'oblique-muscle': 'Oblique muscle', 'submucosa': 'Submucosa', 'lining': 'Lining with its folds',
        'esophagus-end': 'End of the esophagus', 'duodenum-start': 'Start of the duodenum', 'curve-fat': 'Fat along the outer curve', 'lesser-fat': 'Fat along the inner curve', 'stomach-arteries': 'Arteries of the outer curve and dome', 'lesser-arteries': 'Arteries of the inner curve',
        'stomach-veins': 'Veins of the outer curve and dome', 'lesser-veins': 'Veins of the inner curve', 'vagus-branches': 'Vagus nerve on the stomach',
        'gastric-gland': 'A gastric gland, enlarged', 'pit-cells': 'Pit cells', 'neck-cells': 'Mucous neck cells', 'parietal-cells': 'Parietal cells', 'chief-cells': 'Chief cells', 'hormone-cells': 'Hormone cells'}
NAME.update({f'{k}-front': f'{NAME[k]}, front half' for k in BACK} | {'oblique-muscle-front': 'Oblique muscle, front band'})
SKIN = {  # shape: the tissue of its outer face, inner face and cut face
    'serosa': ('coat', 'coat', 'coat'), 'long-muscle': ('lengthwise', 'lengthwise', 'lengthwise cut'), 'circular-muscle': ('circular', 'circular', 'circular cut'), 'pyloric-sphincter': ('circular', 'circular', 'ring cut'),
    'oblique-muscle': ('oblique', 'oblique', 'oblique cut'), 'submucosa': ('under', 'under', 'under'), 'lining': ('lining', 'lining', 'lining'),
    'esophagus-end:long': ('lengthwise', 'lengthwise', 'lengthwise cut'), 'esophagus-end:ring': ('circular', 'circular', 'circular cut'), 'esophagus-end:submucosa': ('loose', 'loose', 'loose'), 'esophagus-end:pale': ('gullet', 'gullet', 'gullet'), 'esophagus-end:red': ('gullet red', 'gullet red', 'gullet red'),
    'duodenum-start:coat': ('coat', 'coat', 'coat'), 'duodenum-start:long': ('lengthwise', 'lengthwise', 'lengthwise cut'), 'duodenum-start:ring': ('circular', 'circular', 'circular cut'), 'duodenum-start:submucosa': ('loose', 'loose', 'loose'), 'duodenum-start:lining': ('gut', 'gut', 'gut')}
PICTURED = {'coat', 'under', 'lining'}
STRANDED = {'lengthwise', 'lengthwise cut', 'circular', 'circular cut', 'ring cut', 'oblique', 'oblique cut', 'gullet'}


TREES = {'stomach-arteries': ('red', 'artery', 'greater'), 'lesser-arteries': ('red', 'artery', 'lesser'), 'stomach-veins': ('violet', 'vein', 'greater'), 'lesser-veins': ('violet', 'vein', 'lesser'), 'vagus-branches': ('yellow', 'nerve', 'nerve')}
SPECK = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * .00002, np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
GLAND_AT = np.array(lay(104, -236, 0))                                       # where it is modeled: its place on a phone, but for the last few mm


def clear(add, pid, at):
    """The kit bakes the shade that parts throw on each other point by point, and on wide triangles that leaves black smears beside vessels and along the edges
    of the coat. A part with clear stuff in it throws no such shade: hence a speck of it hidden inside. The shade beside the vessels is painted (paint.py)."""
    add(pid, NAME[pid], GROUP[pid], 'speck', SPECK[0] + at.astype(float) / 1000, SPECK[1])


def make(add):
    B = np.load(f'{TMP}/bodies.npz')
    sheet = np.array([1, 2048 / (np.ceil(2048 * float(np.load(f'{TMP}/charts.npz')['high']) / 4) * 4)])      # places in a picture count from 0 to 1 both ways; ours are in shares of its width
    for shape in sorted({k.split('/')[0] for k in B.files}):
        v, n, f, u, g, kind = (B[f'{shape}/{k}'] for k in 'vnfugk')
        pid, _, layer = shape.partition(':')
        base = pid.removesuffix('-front')
        tissues = SKIN[f"{base}:{layer}" if layer else base]
        for t in dict.fromkeys(tissues):
            some = np.isin(kind, [i for i, x in enumerate(tissues) if x == t])
            keep, h = np.unique(f[some], return_inverse=True)
            add(pid, NAME[pid], GROUP[pid], t, v[keep].astype(float) / 1000, h.reshape(-1, 3), None, g[keep] if t in STRANDED else None, u[keep] * sheet if t in PICTURED else None, n[keep])
    for shape in ('serosa', 'serosa-front', 'duodenum-start:coat', 'duodenum-start-front:coat'):
        clear(add, shape.split(':')[0], B[f'{shape}/v'][0] - .07 * B[f'{shape}/n'][0])      # in the middle of the coat's thickness, or it shows as a dark dot
    V = np.load(f'{TMP}/vessels.npz')
    for pid, (t, kind, where) in TREES.items():
        add(pid, NAME[pid], OUT, t, V[f'{pid}/v'].astype(float) / 1000, V[f'{pid}/f'], V[f'{pid}/s'].astype(float) * .5, V[f'{pid}/g'], normal=V[f'{pid}/n'])
        way = max((V[f'path{i}'] for i, k, w in zip(V['ids'], V['kinds'], V['wheres']) if (k, w) == (kind, where)), key=lambda q: q[:, 3].max())
        clear(add, pid, way[len(way) // 3, :3])
    F = np.load(f'{TMP}/fat.npz')
    for shape in sorted({k.split('/')[0] for k in F.files}):
        pid, _, film = shape.partition(':')
        add(pid, NAME[pid], OUT, film or 'fat', F[f'{shape}/v'].astype(float) / 1000, F[f'{shape}/f'], uv=F[f'{shape}/u'], normal=F[f'{shape}/n'])
    G = np.load(f'{TMP}/gland.npz')
    frame = np.stack([RIGHT, UP, AHEAD])
    for shape in sorted({k.split('/')[0] for k in G.files}):
        kind = shape.removesuffix(' cut')
        pid = kind if kind in CELLS else 'gastric-gland'
        add(pid, NAME[pid], GLAND, shape, (G[f'{shape}/v'].astype(float) @ frame + MIDDLE + GLAND_AT) / 1000, G[f'{shape}/f'], normal=G[f'{shape}/n'].astype(float) @ frame)


CELL = 'Part of the enlarged gland. Its color is a code, and the cells are drawn fewer and larger than they are.'
NOTE = {  # what each sheet needs beside it; the numbers of this model come from check.py
    'serosa': 'In this model the lesser curvature measures 12 cm (4.6 in) and the greater curvature 31 cm (12 in). Their length depends on the stomach and on the method: in men after death they measured 28 and 34 cm on average (N1). The serosa covers the front and the left side of the esophagus too (N14). It is left off there, so that the muscle shows.',
    'long-muscle': 'Its bundles and the gaps between them are drawn by rule, after drawings of dissected stomachs. It is strong along both curvatures and before the outlet, and leaves much of the front and back walls free, where the circular muscle shows.',
    'circular-muscle': 'In this model all the muscle together is 1 mm thick in the dome and 2 mm before the outlet, as in nine donor stomachs (N3). The numbers on this sheet come from people with obesity.',
    'oblique-muscle': 'It leaves the lesser curvature and the part before the outlet free. So its edge shows only in the upper part of the opened stomach.',
    'submucosa': 'Here it is 0.6 mm thick between the folds, as in old microscope sections (N4), and it fills the folds as well. Ultrasound in living people gives twice that near the outlet. Its net of vessels is drawn by rule.',
    'lining': 'Here it is 0.8 mm thick in the dome and 1 to 1.1 mm further down. The folds are drawn by rule, and how high they stand is approximate.',
    'pyloric-sphincter': 'Shown half closed, 8 mm (0.3 in) wide. Its muscle is 4.6 mm (0.2 in) thick here, and the lip of mucosa that points into the duodenum is 5 mm long, as in a specimen cut open (D45).',
    'esophagus-end': 'About 4 cm (1.7 in) are shown. The upper end lies above the diaphragm, which is left out. In life it is kept shut between swallows. Here it is drawn open, 6 by 12 mm wide inside, so that one can look in. The teeth of the jagged line are drawn by rule.',
    'duodenum-start': 'Cut off about 4.8 cm (1.9 in) past the outlet, just behind its first folds. The wall is 1.6 mm thick here, about as on MRI (N10). At its widest it measures 3.2 cm (1.3 in) across, more than the 2.5 cm that the whole duodenum measured on average in the same study. Which fold stands where is drawn by rule.',
    'stomach-arteries': 'The left gastric artery is as wide here as it measured on average in 385 people, 2.7 mm (N11). Five short arteries to the dome are drawn. The branches on the wall are drawn by rule.',
    'stomach-veins': 'Violet is a code. The left gastric vein is as wide here as it measured on average in 223 adults, 4.7 mm (N12). Five short veins from the dome are drawn. The branches on the wall are drawn by rule.',
    'vagus-branches': 'One common pattern of several (N13). Both trunks are cut off above, and so are their branches to the liver and to the nerves around the celiac trunk. Yellow is a code.',
    'curve-fat': 'Only a strip is shown, cut off toward the spleen and the intestines. It is 6 to 9 mm thick here, and its arteries run about 1.5 cm (0.6 in) from the wall. Its upper part, over the dome, belongs to another fold, the one to the spleen, in which the short vessels to the dome run. How much fat the folds hold differs from person to person.',
    'gastric-gland': 'Drawn about 75 times enlarged, and shortened. This kind makes acid and lies in the dome and the body of the stomach. Three tubes share the pit here. Real pits lead into as many as seven.',
    **dict.fromkeys(CELLS, CELL)}
NOTE |= {f'{k}-front': NOTE[k] for k in BACK} | {
    'lesser-fat': 'Only a strip is shown, cut off toward the liver. How much fat it holds differs from person to person.',
    'lesser-arteries': 'The left one is as wide here as it measured on average in 385 people, 2.7 mm (N11). The branches on the wall are drawn by rule.',
    'lesser-veins': 'Violet is a code. The left one is as wide here as it measured on average in 223 adults, 4.7 mm (N12). The branches on the wall are drawn by rule.'}
SIZES, COLORS = 'used for sizes and courses only, no text or picture copied', 'used for colors only, no picture copied'
ARCHIVE, PMC, PUBMED = 'https://archive.org/details/', 'https://pmc.ncbi.nlm.nih.gov/articles/', 'https://pubmed.ncbi.nlm.nih.gov/'
BOOKS = [
    ('A Study of Variations of the Stomach in Adults and Growth of the Fetal Stomach (Cureus, 2022)', f'{PMC}PMC9515405/', f'CC BY; {SIZES}', 'A. M. Karnul, C. K. Murthy: length, curvatures and volume of the stomachs of 50 bodies'),
    ('Text-book of Anatomy (1902), page 1003', f'{ARCHIVE}b21458856', f'The archive page says that its copyright has not been evaluated; {SIZES}', 'D. J. Cunningham (ed.) (Edinburgh: Young J. Pentland, 1902): distance from the inlet to the top of the dome'),
    ('Comparison of the Biomechanical Properties between Healthy and Whole Human and Porcine Stomachs (Bioengineering, 2024)', f'{PMC}PMC10968203/', f'CC BY; {SIZES}', 'F. Li and others: thickness of the wall and its muscle in healthy donor stomachs'),
    ('Human Anatomy, Including Structure and Development and Practical Considerations (1907), Figs. 1375 and 1377', f'{ARCHIVE}humananatomyincl00pierrich', f'Public domain in the United States; {SIZES}', 'G. A. Piersol (ed.) (Philadelphia: J. B. Lippincott, 1907): layers and folds measured in two drawn sections'),
    ('Biomechanical properties of the stomach: A comprehensive comparative analysis of human and porcine gastric tissue (2023)', 'https://doi.org/10.1016/j.jmbbm.2022.105614', f'CC BY 4.0; {SIZES}', 'S. J. Friis and others, Journal of the Mechanical Behavior of Biomedical Materials 138: distance between the folds, measured in a photograph'),
    ('Vagus nerve preservation and double-flap technique in laparoscopic proximal gastrectomy (2025), Figs. 1 and 2', f'{PMC}PMC12678358/', f'CC BY 4.0; {COLORS}', 'K. K. Sun and others, Frontiers in Surgery: outer coat, fat, esophagus, vessels and vagus nerve of a living person'),
    ('First report of gastric muscle-retracting sign identification and endoscopic intermuscular dissection (2026), Fig. 4', f'{PMC}PMC13002318/', f'CC BY 4.0; {COLORS}', 'A. Sorge and others, Endoscopy: circular and oblique muscle of a living person'),
    ('Superior gastrointestinal visualization and safety of detachable string magnetically controlled capsule endoscopy in patients on antithrombotic agents (2025), Fig. 1', f'{PMC}PMC12075128/', f'CC BY 4.0; {COLORS}', 'G. Bai and others, Frontiers in Medicine: lining of the esophagus and the stomach of living people'),
    ('Late Diagnosis of Familial Adenomatous Polyposis After Acute Lower Gastrointestinal Bleeding: A Case Report (2024), Figure 1', f'{PMC}PMC11767535/', f'CC BY 4.0; {COLORS}', 'I. Logetto Caetité Gomes and others, Cureus: lining of the duodenum of a living person'),
    ('Normal small bowel wall characteristics on MR enterography (European Journal of Radiology, 2010), abstract', f'{PUBMED}19500930/', f'No open licence; {SIZES}', 'C. G. Cronin and others: width of the duodenum and thickness of its wall, 65 people'),
    ('Computed Tomography-Based Anatomical and Morphometric Analysis of the Left and Right Gastric Arteries in a Vietnamese Population (Anatomia, Histologia, Embryologia, 2026), abstract', f'{PMC}PMC13440139/', f'No open licence; {SIZES}', 'H. N. A. Tuan and others: width of both arteries, 385 people'),
    ('Evaluation of left gastric vein in Chinese healthy adults with multi-detector computed tomography (Postgraduate Medicine, 2016), abstract', f'{PUBMED}27336836/', f'No open licence; {SIZES}', 'C. Y. Li and others: width of the vein, 223 adults'),
    ('Anatomy and function of efferent and afferent vagal innervation of the stomach (Autonomic Neuroscience, 2026)', f'{PMC}PMC13624939/', f'CC BY-NC; {SIZES}', 'H. R. Berthoud and others: courses of the trunks and their branches'),
    ("Gray's Anatomy, 1918 edition, page 1146: The Esophagus", f'{ARCHIVE}anatomyofhumanbo1918gray/page/1146/mode/1up', f'Public domain in the United States; {SIZES}', 'Henry Gray, Anatomy of the Human Body, 20th ed., edited by Warren H. Lewis (Lea & Febiger, 1918): outer coat of the esophagus')]

front = lambda *k: [f'{x}-front' for x in k]
LEAF = front('submucosa', 'lining', 'esophagus-end', 'duodenum-start')
INSIDE = [*BACK]                                                             # what stays: the back halves
LAYERS = ['long-muscle', 'circular-muscle', 'oblique-muscle', 'pyloric-sphincter']
stop = lambda layer, names, el: {'azimuth': -15, 'elevation': el, 'on': [*INSIDE, *layer], 'names': names}      # each stop frames the layer it names beside the opened stomach
LIFTED = ['serosa-front', *GREATER, *LESSER]                                 # what came off first and stays in the picture: else the search field or the list of layers would lie over it
RING = front('circular-muscle', 'pyloric-sphincter')
# a phone: outside above, the muscle layers in a column on the right, the leaf below, so that it opens as large as the stomach
APART = {**dict.fromkeys(BACK, [0, 0, 0]), **dict.fromkeys(LEAF, lay(-113, -152)), 'serosa-front': lay(-18, 176), **dict.fromkeys(GREATER, lay(-4, 170, 14)), **dict.fromkeys(LESSER, lay(-32, 176, 14)), 'vagus-branches': lay(-32, 180, 22),
         'long-muscle-front': lay(116, 0), **dict.fromkeys(RING, lay(134, 146)), 'oblique-muscle-front': lay(104, -126), GLAND: lay(0, 0, 6)}
# a wide screen: outside, opened stomach, leaf and lengthwise muscle in a row, the rest below
WIDE = {**APART, **dict.fromkeys(LEAF, lay(2, 0)), 'serosa-front': lay(-182, 2), **dict.fromkeys(GREATER, lay(-168, -4, 14)), **dict.fromkeys(LESSER, lay(-196, 2, 14)), 'vagus-branches': lay(-196, 6, 22),
        'long-muscle-front': lay(252, 0), **dict.fromkeys(RING, lay(6, -146)), 'oblique-muscle-front': lay(92, -146), GLAND: (np.array(lay(172, -146)) - GLAND_AT).round(1).tolist()}
PAGE = {
    'order': 13.7, 'title': 'The human stomach', 'kicker': 'Half full',
    'context': .08, 'camera': {'azimuth': -22, 'elevation': 18, 'fov': 24}, 'apartView': {'azimuth': -15, 'elevation': 42},
    'groups': GROUPS, 'appears': {GLAND: GLAND},                              # it comes in its own stage, and may go to another place on a wide screen
    'label': ['serosa-front', 'stomach-arteries', 'stomach-veins', 'curve-fat', 'vagus-branches', 'esophagus-end', 'duodenum-start', 'long-muscle-front', 'circular-muscle-front', 'oblique-muscle-front', 'submucosa-front', 'lining', 'pyloric-sphincter', 'lining-front', 'gastric-gland', *CELLS,
              'serosa', 'long-muscle', 'circular-muscle', 'oblique-muscle', 'submucosa'],
    'short': {'esophagus-end-front': 'Esophagus', 'duodenum-start-front': 'Duodenum', 'pyloric-sphincter-front': 'Pyloric sphincter', 'stomach-arteries': 'Arteries', 'stomach-veins': 'Veins', 'curve-fat': 'Fat', 'vagus-branches': 'Vagus nerve', 'serosa-front': 'Outer coat', 'esophagus-end': 'Esophagus', 'duodenum-start': 'Duodenum', 'long-muscle-front': 'Lengthwise muscle', 'circular-muscle-front': 'Circular muscle',
              'oblique-muscle-front': 'Oblique muscle', 'submucosa-front': 'Submucosa', 'lining': 'Lining', 'lining-front': 'Lining of the front wall', 'gastric-gland': 'Gastric gland, enlarged', 'neck-cells': 'Neck cells',
              'serosa': 'Outer coat', 'long-muscle': 'Lengthwise muscle', 'circular-muscle': 'Circular muscle', 'oblique-muscle': 'Oblique muscle'},
    'explode': APART, 'wide': WIDE,
    'turn': dict.fromkeys(LEAF, [UP.round(5).tolist(), 170, (MIDDLE + RIGHT * 44 + AHEAD * 6).round(1).tolist()]),
    'view': {**dict.fromkeys(('gastric-gland', *CELLS), {'azimuth': -15, 'elevation': 42}),      # the gland is cut open toward the viewer: tools/sides.py would go round to its back
             OUT: stop(['serosa-front'], ['serosa-front', 'long-muscle-front', 'curve-fat', 'stomach-arteries', 'stomach-veins', 'vagus-branches'], 34),
             LONG: stop([*LIFTED, 'long-muscle-front'], ['long-muscle-front', 'circular-muscle-front', 'pyloric-sphincter-front', 'esophagus-end', 'duodenum-start'], 34),
             CIRCULAR: stop([*LIFTED, *RING, 'long-muscle-front'], ['circular-muscle-front', 'pyloric-sphincter-front', 'oblique-muscle-front', 'submucosa-front', 'long-muscle-front'], 36),
             OBLIQUE: stop([*LIFTED, *RING, 'long-muscle-front', 'oblique-muscle-front'], ['oblique-muscle-front', 'submucosa-front', 'circular-muscle-front', 'long-muscle-front', 'esophagus-end'], 38),
             LINING: stop(LEAF, ['lining', 'esophagus-end', 'pyloric-sphincter', 'duodenum-start', 'submucosa-front', 'submucosa', 'oblique-muscle-front', 'circular-muscle-front', 'long-muscle-front', 'serosa-front'], 42),
             GLAND: {'azimuth': -15, 'elevation': 42, 'on': ['gastric-gland', *CELLS], 'names': [*CELLS, 'gastric-gland']}},
    'chips': {'Muscle layers': {'parts': [*LAYERS, *front(*LAYERS)]}, 'Inside': {'parts': [k + s for k in ('lining', 'submucosa', 'esophagus-end', 'duodenum-start') for s in ('', '-front')], 'through': LEAF, 'view': {'azimuth': -15, 'elevation': 30}},
              'Vessels and nerves': {'parts': [*GREATER, *LESSER, 'vagus-branches', 'serosa', 'serosa-front']}, 'Gland': {'parts': ['gastric-gland', *CELLS]}},
    'status': {'all': 'reconstruction', **dict.fromkeys(('gastric-gland', *CELLS), 'schematic')},
    'same': {**{f'{k}-front': f'left-{k}' for k in BACK}},
    'on': {'oblique-muscle': 'circular-muscle'},                              # or its dark back half would stand before the lining, chosen in the closed stomach
    'unlined': ['stomach-arteries', 'lesser-arteries', 'stomach-veins', 'lesser-veins', 'vagus-branches'],
    'tissue': {
        'coat': dict(mottle=0, over=3, relief=.12, fine=.8), 'under': dict(mottle=0, over=3, relief=.14, fine=.9), 'lining': dict(mottle=0, over=2, relief=.28, fine=1.0),
        'lengthwise': {'strands': [1.5, .4], 'second': '#f0c4b8', 'glint': [.055, .03, .025]}, 'circular': {'strands': [1.3, .35], 'second': '#e6cfd0', 'glint': [.09, .06, .06]}, 'oblique': {'strands': [1.7, .45], 'second': '#a85f62', 'glint': [.09, .06, .06]},
        **{f'{k} cut': {'strands': [.6, .2], 'second': '#f0d4cc', 'glint': [.05, .04, .04]} for k in ('lengthwise', 'circular', 'oblique', 'ring')},
        'loose': dict(mottle=.10, over=2, relief=.12, fine=.6), 'gullet': {'strands': [2.2, .6], 'second': '#f2dcdc', 'glint': [.10, .08, .08]}, 'gullet red': dict(mottle=.14, over=2, relief=.16, fine=.5), 'gut': dict(mottle=.12, over=1.6, relief=.10, fine=.45),
        'red': {'strands': [3, .9], 'second': '#c97a78', 'glint': [.02, .015, .015]}, 'violet': {'strands': [3, .9], 'second': '#b07f98', 'glint': [.02, .015, .02]}, 'yellow': {'strands': [1.2, .4], 'second': '#e2bd97', 'glint': [.05, .05, .04]}, 'fat': dict(mottle=0, over=2.6, relief=.10, fine=.8), 'speck': {'clear': [0, 0]}, 'membrane': {'clear': [.26, .66], 'mottle': 0, 'over': 3, 'relief': .06, 'fine': 1.2},
        **{k: dict(mottle=.10, over=1.4, relief=.10, fine=.5) for k in CELLS}, 'chief-cells': dict(mottle=.34, over=.30, relief=.12, fine=.3), **{f'{k} cut': dict(mottle=.12, over=.5, relief=.02, fine=.4) for k in CELLS}, 'chief-cells cut': dict(mottle=.40, over=.26, relief=.02, fine=.3),
        'nucleus': dict(mottle=.2, over=.3, relief=0, fine=1), 'bed': dict(mottle=.14, over=2.2, relief=.16, fine=.6), 'band': dict(mottle=.14, over=2, relief=.2, fine=.7), 'capillary': dict(mottle=.08, over=2, relief=.04, fine=.6)},
    'note': NOTE,
    'notes': ['The outline, the size and the place are those of the stomach of BodyParts3D, the man whom the whole body map shows. That shape is a closed bag without a wall. The wall, the folds, the outlet, the vessels, the nerves and the fat are built for this page from published measurements, drawings and photographs.',
              'This stomach is smaller than most. It is about 15 cm (5.9 in) long, against 19 cm (7.5 in) on average in men (N1). The top of its dome lies 5.4 cm (2.1 in) from the inlet, where a textbook of 1902 gives about 6 to 10 cm (N2). It is shown partly filled and holds about 400 ml (14 fl oz).',
              'The wall is 2.5 mm thick in the dome, 3 mm in the middle and 3.8 mm before the outlet. Measurements differ: in nine donor stomachs it was 1.9, 2.4 and 3.2 mm on average (N3), and ultrasound from inside gave 2.8 to 4.2 mm in living people (D4). How the layers share it follows these studies and two old microscope sections (N4).',
              'Each layer is cut a little further in than the one around it, so that the edge of the opened stomach shows them side by side. A real cut would go straight through the wall.',
              'Drawn by rule, not taken from one person: the bundles of the muscle layers and the gaps between them, the folds of the mucosa, the jagged line, the branches of the vessels and nerves, and the lumps of the fat. No two stomachs are alike.',
              'The folds lie 10 to 11 mm apart here and stand about 3 mm high. In slack, empty stomachs they lie closer, 4.5 to 6.6 mm apart (N5), so a real one has more of them. Two old sections show them 1 to 2 mm high (N4). How high they stand in life is not well measured.',
              'Red, violet and yellow are a code, the same as on the body map: red for arteries, yellow for nerves, and violet for veins whose blood passes through the liver before it returns to the heart. In life these arteries are a lighter red, the veins a dull purple and the nerves a pale pink (N6).',
              'The colors of the serosa, the fat, the circular muscle and the mucosa were measured in photographs of living people (N6, N7, N8, N9). The longitudinal muscle borrows its color from the esophagus, whose fibers run on in it. The submucosa is colored by eye. The oblique muscle is a little stronger in color than in the photograph, so that it stands out.',
              'The enlarged gland is a drawing, about 75 times as tall as a real one. A real gland is about 30 times as long as it is wide (D41). This one is shortened to about 10 times, so that its cells can be told apart. The colors of the cells are a code.',
              'The enlarged gland is out of sight until the last step of taking apart. The outlet is shown half closed and the esophagus open. The vagus nerve follows one common pattern of several.',
              'Left out: the liver, the spleen, the pancreas, the rest of both omenta, the lymph nodes, and the nets of nerve cells in the wall. The vessels are cut short where they come from larger ones or lead to them.'],
    'sources': [{'id': f'N{i}', 'title': title, 'url': url, 'licence': licence, 'credit': credit, 'accessed': '2026-12-27'} for i, (title, url, licence, credit) in enumerate(BOOKS, 1)],
}
TISSUE = {  # sRGB color, roughness, opacity, picture. Colors: research/inside/stomach/look.md, section 1
    'coat': ['#ffffff', .24, 1, f'{TMP}/coat.png'], 'under': ['#ffffff', .34, 1, f'{TMP}/submucosa.png'], 'lining': ['#ffffff', .27, 1, f'{TMP}/lining.png'],
    'lengthwise': ['#d27c78', .44], 'lengthwise cut': ['#dd9a92', .36], 'circular': ['#bf8f98', .33], 'circular cut': ['#cfa9ab', .36], 'ring cut': ['#cf948f', .36], 'oblique': ['#cb9490', .33], 'oblique cut': ['#d8bcbb', .36],
    'loose': ['#dcc0be', .36], 'gullet': ['#cf97a0', .28], 'gullet red': ['#b0594e', .27], 'gut': ['#d98a78', .40],
    'red': ['#b8362f', .28], 'violet': ['#7b5ea3', .30], 'yellow': ['#e8cf82', .38], 'fat': ['#ffffff', .24, 1, f'{TMP}/fat.png'], 'membrane': ['#ffffff', .3, .3, f'{TMP}/film.png'], 'speck': ['#ffffff', .3, .3],
    'pit-cells': ['#e9a9c3', .36], 'neck-cells': ['#6fb09c', .36], 'parietal-cells': ['#dc5f7a', .34], 'chief-cells': ['#8a66bd', .36], 'hormone-cells': ['#efb233', .34],
    'pit-cells cut': ['#f5d3e0', .55], 'neck-cells cut': ['#bfe0d5', .55], 'parietal-cells cut': ['#f4b9c4', .55], 'chief-cells cut': ['#cdb9e6', .55], 'hormone-cells cut': ['#f8dc9c', .55],
    'nucleus': ['#4b2f6b', .5], 'bed': ['#efc3cb', .42], 'band': ['#cf7f86', .38], 'capillary': ['#c23a34', .3]}
