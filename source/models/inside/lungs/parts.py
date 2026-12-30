"""Both lungs of the man on the body map, with trachea, bronchi and lung vessels.

Lobes from models/body/organs (those of the Human Reference Atlas, fitted into this body), bronchi, arteries and veins from
BodyParts3D. make.sh builds the skins in seven steps; this file sorts them into parts and writes the page. Lengths in mm.
"""
import atexit, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES, RULES = [], []
CREDIT = 'Bronchi, lung arteries and lung veins after BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html); rebuilt as smooth tubes and painted. Lobes: Browne, Kristen, and Heidi Schlehlein. 2024. "3D Reference Organ for Lung, Male v1.4." https://doi.org/10.48539/HBM532.KLZD.394 HuBMAP CCF 3D Reference Object Library, CC BY 4.0. Made from the Visible Human Male, courtesy of the U.S. National Library of Medicine. Changed: scaled and bent to fit this chest, the fissures moved, painted. Trachea, cartilage, the pleura round the root and the finest twigs modeled from published measurements.'
AIR, TWIGS, CARTILAGE, ARTERIES, VEINS, SEGMENTS, LOBES = 'Airways', 'Bronchial tree', 'Cartilage', 'Arteries', 'Veins', 'Segments', 'Lobes'

NUMBER = {'apical': 'S1', 'posterior': 'S2', 'anterior': 'S3', 'lateral': 'S4', 'medial': 'S5', 'superior-lingular': 'S4', 'inferior-lingular': 'S5', 'superior': 'S6', 'medial-basal': 'S7', 'anterior-basal': 'S8', 'lateral-basal': 'S9', 'posterior-basal': 'S10',
          'left-apical': 'S1+2', 'left-posterior': 'S1+2', 'left-medial-basal': 'S7+8', 'left-anterior-basal': 'S7+8'}
LOWER = ['superior', 'medial-basal', 'anterior-basal', 'lateral-basal', 'posterior-basal']
IN = {'right': {'upper': ['apical', 'posterior', 'anterior'], 'middle': ['lateral', 'medial'], 'lower': LOWER}, 'left': {'upper': ['apical', 'posterior', 'anterior', 'superior-lingular', 'inferior-lingular'], 'lower': LOWER}}
LOBE = [f'{side}-{l}-lobe' for side in IN for l in IN[side]]
SEG = {f'{side}-{s}-segment': f'{side}-{l}-lobe' for side in IN for l in IN[side] for s in IN[side][l]}

painted = lambda name: f'{HERE}/tmp/paint-{name}.png'
TISSUE = {  # sRGB colour, roughness, opacity, picture. Colours from research/inside/lungs/swatches.json, or by eye
    'lung outside': ['#ffffff', .17, 1, painted('lobes')], 'fissure wall': ['#ffffff', .25, 1, painted('lobes')], 'opening': ['#8a4a48', .55],
    'segment outside': ['#ffffff', .22, 1, painted('segments')], **{f'sponge {i}': ['#ffffff', .8, 1, painted(f'sponge-{i}')] for i in range(1, 11)}, 'cut tube': ['#ffffff', .4, 1, painted('palette')],
    'airway coat': ['#ffffff', .4, 1, painted('windpipe')], 'airway lining': ['#ffffff', .22, 1, painted('windpipe')], 'pleura': ['#ffffff', .17, 1, painted('windpipe')], 'pleura inside': ['#c79a90', .45], 'pleura cut': ['#d9a79c', .4],
    'airway cut': ['#ffffff', .5, 1, painted('rim')], 'bronchus': ['#dcae9a', .42], 'gristle': ['#c2ced1', .3],
    'lung artery': ['#3c66a6', .34], 'lung vein': ['#b8362f', .34], 'artery inside': ['#27457a', .45], 'vein inside': ['#7d2420', .45], 'artery cut': ['#8ea3c4', .5], 'vein cut': ['#d99088', .5],
}
NAME = {
    'trachea': ('Trachea', AIR), 'windpipe-foot': ('Foot of the trachea', AIR), 'carina': ('Carina', AIR), 'main-bronchus': ('main bronchus', AIR),
    'lobar-bronchi': ('lobar bronchi', TWIGS), 'segmental-bronchi': ('segmental bronchi and their branches', TWIGS),
    'windpipe-rings': ('Rings of the trachea', CARTILAGE), 'bronchus-rings': ('main bronchus, rings of cartilage', CARTILAGE), 'plates': ('bronchi, plates of cartilage', CARTILAGE),
    'lung-trunk': ('Pulmonary trunk', ARTERIES), 'lung-arteries': ('pulmonary artery and its branches', ARTERIES), 'lung-veins': ('pulmonary veins', VEINS), 'hilum': ('hilum', VEINS)}


def named(pid):
    side, k = pid.split('-', 1) if pid.startswith(('left-', 'right-')) else ('', pid)
    if k.endswith('-lobe'):
        return f'{k.split("-")[0].capitalize()} lobe of the {side} lung', LOBES
    if k.endswith('-segment'):
        s = k.replace('-segment', '')
        return f'{side.capitalize()} {k.replace("-", " ")} ({NUMBER.get(f"{side}-{s}", NUMBER[s])})', SEGMENTS
    name, group = NAME[k]
    return (f'{side.capitalize()} {name}' if side else name), group


PMC, PUBMED = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC', 'https://pubmed.ncbi.nlm.nih.gov/'
MEASURED = [  # where the sizes come from that the shapes do not give; on the page they are S1, S2 and so on, in this order
    ('Measurement and analysis of the tracheobronchial tree in Chinese population using computed tomography (PLoS ONE, 2015)', PMC + '4404098/', 'W. Mi and others: length and width of the trachea and the first bronchi, slant of the main bronchi, 2,107 adults'),
    ('Morphometric characterisation of human tracheas: focus on cartilaginous ring variation (BMC Research Notes, 2018)', PMC + '5771073/', 'Y. Premakumar and others: number, height, thickness and kinds of rings, gaps between them, 10 bodies'),
    ('Anatomy and variations of the carina and its cartilaginous makeup: a cadaveric study (Surgical and Radiologic Anatomy, 2025)', PMC + '11794330/', 'C. Y. Kim and others: length, thickness and place of the ridge at the fork'),
    ('Understanding the contribution of native tracheobronchial structure to lung function (Respiratory Research, 2015)', PMC + '4335784/', 'A. A. Diaz and others: walls of the main bronchi'),
    ('Structural and Functional Features on Quantitative Chest Computed Tomography in the Korean Asian versus the White American Healthy Non-Smokers (Korean Journal of Radiology, 2019)', PMC + '6609438/', 'H. B. Cho and others: width of the lobar and segmental bronchi'),
    ('Normative values for lung, bronchial sizes, and bronchus-artery ratios in chest CT scans (European Radiology, 2025)', PMC + '12226683/', 'Q. Lv and others: width of the next bronchi and of the arteries beside them'),
    ('Pulmonary artery diameters measured by multidetector-row computed tomography in healthy adults (Acta Radiologica, 2007)', PUBMED + '17963079/', 'U. Bozlar and others: width of the trunk and of the right and left pulmonary artery'),
    ('Normal distal pulmonary vein anatomy (PeerJ, 2016)', PMC + '4715466/', 'W. Klimek-Piotrowska and others: width of the veins where they meet the heart'),
    ('Impact of segmental location, fibrosis, and emphysema on predicting volume loss during lung resection (JTCVS Open, 2026)', PMC + '13131158/', 'H. Kumeda and others: dividing a lobe by the nearest branch, shares of the segments'),
    ('Morphological variations of fissures, lobes, and hilar pattern of the lung in a select South African sample (Surgical and Radiologic Anatomy, 2024)', PMC + '11579097/', 'R. Seleka and others: how often the fissures are complete, order of vessels and bronchi at the root'),
    ('Assessing socioeconomic bias of exposure to urban air pollution: an autopsy-based study in Sao Paulo, Brazil (The Lancet Regional Health Americas, 2023)', PMC + '10176049/', 'J. da Motta Singer and others: how much of the surface is black with carbon'),
    ("Anatomy of the Human Body, 20th edition (1918)", 'https://archive.org/details/anatomyofhumanbo1918gray', 'Henry Gray, edited by Warren H. Lewis: course of the fissures, grooves on the inner sides, order at the root, number of rings, layers of the trachea, the pulmonary ligament'),
    ('Template Creation for High Resolution Computed Tomography Scans of the Lung in R Software (Academic Radiology, 2020)', PMC + '7292778/', 'S. M. Ryan and others: length, depth, width and volume of the lungs after a full breath in, 62 healthy adults'),
]
RINGS = {'summary': 'Bands of cartilage in the wall of the main bronchus, like those of the trachea but shorter and narrower. The left bronchus, the longer of the two, has more of them.', 'sources': ['R23', 'R25'],
         'facts': [{'label': 'Number', 'value': '6 to 8 on the right, 9 to 12 on the left', 'source': 'R23'}, {'label': 'Bronchus', 'value': '1.6 to 2.5 cm long on the right, depending on where it is said to end; 4.5 cm on the left', 'source': 'R25'}]}
PLATES = {'summary': 'Pieces of cartilage in the walls of the bronchi inside the lung, where rings give way to loose plates. They grow fewer farther down, and the smallest tubes have none.', 'sources': ['R11', 'R6'],
          'facts': [{'label': 'Shape', 'value': 'Plates, where the trachea has C-shaped rings', 'source': 'R11'}, {'label': 'Where', 'value': 'Scattered along the sides, clearest where a tube forks', 'source': 'R6'}, {'label': 'Farther down', 'value': 'Cartilage dwindles and muscle increases as the tubes get smaller', 'source': 'R11'}]}
TEXT = {  # for the pieces that research/inside has no text for
    'windpipe-foot': {'summary': 'The lowest stretch of the trachea, where it meets the two main bronchi. It is cut from the rest here so that you can look down on the ridge where the air parts.', 'sources': ['R21', 'R23'],
                      'facts': [{'label': 'Level with', 'value': 'The 4th to 5th thoracic vertebrae', 'source': 'R21'}, {'label': 'Last ring', 'value': 'Runs out in a beak that curves down and back between the two bronchi', 'source': 'R23'}]},
    'windpipe-rings': {'summary': 'C-shaped bands of cartilage in the wall of the trachea. They hold it open, and end at the back, where the wall is soft.', 'sources': ['R21', 'R23'],
                       'facts': [{'label': 'Number', 'value': '16 to 20', 'source': 'R23'}, {'label': 'Size', 'value': 'Each about 4.5 mm tall and 1.8 mm thick, with gaps of 1.4 mm, on average in 10 bodies', 'source': 'S2'}, {'label': 'Older figure', 'value': 'About 4 mm tall and 1 mm thick', 'source': 'R23'},
                                 {'label': 'Not all alike', 'value': 'Of 147 rings, 14% forked at one end and 4% were joined to the next', 'source': 'S2'}]},
    'left-bronchus-rings': RINGS, 'right-bronchus-rings': RINGS, 'left-plates': PLATES, 'right-plates': PLATES,
}
placed = json.load(open(f'{HERE}/apart.json')) if os.path.exists(f'{HERE}/apart.json') else {'explode': {}, 'wide': {}, 'turn': {}, 'groups': {}}
still = {AIR: [0, 0, 0], TWIGS: [0, 0, 0]}
GRAIN = dict(mottle=.03, over=5, relief=.08, fine=2.6)                       # frays the borders of the lamp's reflections; how large those are comes from the sway in skins.py
SMOOTH = dict(mottle=.05, over=4, relief=.05, fine=.8)

PAGE = {
    'title': 'The human lungs', 'order': 13, 'kicker': 'Both lungs', 'blurb': 'Both lungs with trachea, bronchi and vessels.',
    'camera': {'azimuth': 0, 'elevation': 6, 'fov': 24}, 'apartView': {'azimuth': 0, 'elevation': 6}, 'context': .1,
    'groups': [AIR, TWIGS, CARTILAGE, ARTERIES, VEINS, SEGMENTS, LOBES],
    'view': {**{g: {'azimuth': 0, 'elevation': 6} for g in (TWIGS, CARTILAGE, ARTERIES, VEINS)}, LOBES: {'azimuth': 0, 'elevation': 6, 'names': LOBE}, AIR: {'azimuth': 0, 'elevation': 74}, 'right-main-bronchus': {'azimuth': 0, 'elevation': 10}, 'left-main-bronchus': {'azimuth': 25, 'elevation': 10}, SEGMENTS: {'azimuth': 0, 'elevation': 6, 'names': [f'{k}-segment' for k in ('right-apical', 'left-anterior', 'right-medial', 'left-posterior-basal', 'right-anterior-basal', 'left-superior', 'left-superior-lingular', 'right-medial-basal', 'right-lateral-basal',
                                                                    'left-apical', 'right-posterior', 'right-lateral', 'left-inferior-lingular', 'left-medial-basal', 'right-superior', 'left-lateral-basal', 'right-anterior', 'right-posterior-basal')]}},
    'label': ['right-upper-lobe', 'left-upper-lobe', 'trachea', 'right-lower-lobe', 'left-lower-lobe', 'right-middle-lobe', 'lung-trunk', 'left-lung-veins', 'windpipe-rings', 'right-lung-arteries', 'left-segmental-bronchi', 'carina', 'left-main-bronchus', 'right-main-bronchus'],
    'unlined': [f'{side}-{k}' for side in IN for k in ('segmental-bronchi', 'lung-arteries', 'lung-veins')],  # the light line round a chosen part would run round every twig, and blue is a code here
    'short': {'trachea': 'Trachea', **{k: k.replace('-', ' ').capitalize() for k in LOBE}, **{k: NUMBER.get(k.replace('-segment', ''), NUMBER[k.split('-', 1)[1].replace('-segment', '')]) for k in SEG},
              **{f'{x}-{k}': name.format(x).capitalize() for x in IN for k, name in (('lung-arteries', '{} pulmonary artery'), ('segmental-bronchi', '{} segmental bronchi'), ('plates', 'plates of the {} bronchi'), ('bronchus-rings', 'rings of the {} bronchus'))}},
    'explode': {**still, **placed['explode'], **{g: p[0] for g, p in placed['groups'].items()}, 'trachea': [0, 44, 8]},
    'wide': {**still, **placed['wide'], **{g: p[1] for g, p in placed['groups'].items()}, 'trachea': [0, 44, 8]},
    'turn': placed['turn'],
    'rides': SEG, 'within': {k: [v] for k, v in SEG.items()}, 'clears': {LOBES: SEGMENTS, SEGMENTS: VEINS, VEINS: CARTILAGE, ARTERIES: CARTILAGE, CARTILAGE: AIR, TWIGS: AIR},
    'chips': {'Lobes': {'parts': [LOBES], 'detail': 'Three right, two left'}, 'Segments': {'parts': [SEGMENTS], 'detail': 'Ten right, eight left'},
              'Airways': {'parts': [AIR, TWIGS, CARTILAGE], 'detail': 'Trachea to twigs'}, 'Vessels': {'parts': [ARTERIES, VEINS], 'detail': 'Blue in, red out'}},
    'same': {'windpipe-foot': 'left-trachea', 'windpipe-rings': 'left-trachea', 'left-bronchus-rings': 'left-main-bronchus', 'right-bronchus-rings': 'right-main-bronchus', 'left-plates': 'left-segmental-bronchi', 'right-plates': 'right-segmental-bronchi', 'lung-trunk': 'left-lung-arteries'},
    'status': {'all': 'approximate', **{k: 'false-colour' for k in [*SEG, 'lung-trunk', 'left-lung-arteries', 'right-lung-arteries', 'left-lung-veins', 'right-lung-veins']}, **{k: 'schematic' for k in ('left-hilum', 'right-hilum', 'left-plates', 'right-plates')}},
    'tissue': {'lung outside': GRAIN, 'fissure wall': SMOOTH, 'segment outside': GRAIN, 'opening': SMOOTH, **{f'sponge {i}': dict(mottle=.1, over=9, relief=.4, fine=.5, shine=.35) for i in range(1, 11)}, 'cut tube': dict(mottle=0, over=1, relief=.03, fine=.4),
               'airway lining': dict(mottle=.03, over=3, relief=.06, fine=.6, shine=.4), 'airway coat': dict(mottle=.03, over=3, relief=.06, fine=.6), 'pleura': GRAIN, **{k: SMOOTH for k in ('pleura inside', 'pleura cut', 'airway cut', 'gristle', 'lung artery', 'lung vein', 'artery inside', 'vein inside', 'artery cut', 'vein cut')},
               'bronchus': {**SMOOTH, 'fields': [3.2, .3], 'ink': '#a8604c'}},
    'notes': [
        'The bronchi, arteries and veins are those of BodyParts3D, the man the whole body map shows. The lobes come from the Human Reference Atlas; the body map scaled and bent them to fit this chest, and moved the fissures between them by up to 7 mm (0.3 in) until each branch lay in its own lobe.',
        'The lungs stand here at the end of a quiet breath out. The two take up about 2.5 liters, tissue and blood included. That is small for their outline, which is about that of lungs after a full breath in (S13). The volumes on the sheets are for a full breath in: there the lobes are more than twice as large, the segments nearly twice.',
        'The segments lie inside the lobes. When they come apart here, the lobes clear away, so that nothing is shown twice.',
        'The segments were cut by rule: every spot in a lobe goes to the branch that lies nearest, as is done with CT scans (S9), with a head start for some, so that each takes the share of its lobe that its sheet gives. Right segments 4 and 5 still come out large, because the middle lobe itself is large in this model.',
        'In the left lung segments 1 and 2, and segments 7 and 8, usually share a stem and count as one. Each pair moves as one block here, parted by a hairline. Where that line runs is a choice: segments 1 and 2 are equally large, and segment 7 is the inner part of its block, as large a share of it as on the right.',
        'The tint of each segment is a code for its number, the same on both sides, and is washed over its cut faces too. In a real lung no color marks the segments.',
        'Blue and red are a code as well: blue for blood that is short of oxygen, red for blood that is rich in it. In the body neither kind of vessel has these colors.',
        'Drawn by rule, not taken from one person: the fine twigs of all three trees. They fork toward evenly spread points until every tree fills its lobe, each bronchus with an artery beside it and the veins in between; the ends of this man\'s own branches were narrowed to meet them. Each tree ends in about 5,000 tips here. Real ones go on forking down to tubes far thinner than a millimeter.',
        'The large tubes were set to measured widths: the first bronchi (S1, S4, S5), the next ones and the arteries beside them (S6), the pulmonary trunk (S7), and the veins where they meet the heart (S8). For the right and left pulmonary arteries that study gives only the upper limits in healthy adults, 19.8 and 22.1 mm (S7). The 16 and 18 mm (0.6 and 0.7 in) here are worked out: the same share of those limits as the average trunk, 24 mm, is of its own, 29.5 mm.',
        'The lengths of the large vessels are this man\'s own: the trunk measures 34 mm (1.3 in) up to the middle of its fork, and each large vein forks within 1 cm (0.4 in) of the heart, sooner than the averages on the sheets.',
        'The trachea was built anew along this man\'s own: 108 mm (4.3 in) long down to the carina, the ridge at its fork, 17 mm (0.7 in) wide and deep inside (S2), with 18 rings 4 to 5.5 mm tall. Three of them fork at one end, one is slit and one is joined to the next, much as counted in ten bodies (S2). They are 1.8 mm thick, as in that count; an older book says 1 mm. The carina is 15 mm (0.6 in) long and widens downward from a thin edge (S3).',
        'The rings lie in the wall, under a thin coat that shows them as pale bands. When they are taken off here, they slide out through it. In the cut trachea the order of the layers is that of S12: a thin coat, the cartilage ring, the trachealis muscle across the gap at the back, and the mucosa. How thick each looks is by eye.',
        'The right main bronchus is about 14 mm (0.6 in) long from the carina to the edge of its first branch, the average in 2,107 people (S1). So it has room for 4 rings and not for the 6 to 8 that the sheet gives. The left one is about 48 mm (1.9 in) long and has 11. Both slope alike in this man; in most people the right one is steeper.',
        'The plates of cartilage on the smaller bronchi are made up, each one. They show that rings give way to loose plates, and that the plates grow fewer farther down.',
        'The pleura round the root of each lung, and the pulmonary ligament, the fold that runs down from it, are drawn by rule and by eye, half a millimeter thick so that they can be seen. They are cut open toward the heart and stay with the veins when those leave.',
        'The heart is left out. The hollow between the lungs is its place; the pulmonary trunk and the four pulmonary veins end in clean cuts where they meet it.',
        'The grooves that the aorta, the left subclavian artery, the azygos vein and the superior vena cava leave on the inner sides (S12) were pressed in by rule along this man\'s own vessels. How deep they are, 1 to 4 mm, is by eye. The thin front edge of the left lung, beside the heart, was made about 4 mm thick so that it holds together.',
        'The fissures between the lobes are shown complete. In many people the lobes are partly grown together there (S10).',
        'How much soot a lung holds differs widely: black covered from 0.1 to 70 percent of the surface in 604 autopsies (S11). The thin gray net here is a choice.',
        'By eye, after photographs of living and of preserved lungs: the colors, the wet shine, the many-sided fields and fine vessels on the surface, and the pores and small tubes on the cut faces. The large tubes there are real: each stands where a branch crosses the cut.',
    ],
    'sources': [{'id': f'S{i}', 'title': title, 'url': url, 'licence': 'Used for sizes and courses only; no text or picture copied', 'credit': credit, 'accessed': '2026-12-24' if i in (7, 9, 13) else '2026-12-23'} for i, (title, url, credit) in enumerate(MEASURED, 1)],
}


def make(add):
    def put(pid, tissue, v, n, f, uv=None):
        if len(f):
            keep, g = np.unique(f, return_inverse=True)
            name, group = named(pid)
            add(pid, name, group, tissue, v[keep].astype(float) / 1000, g.reshape(-1, 3), normal=n[keep].astype(float), uv=None if uv is None else uv[keep].astype(float))

    s, t, p = (np.load(f'{HERE}/tmp/{k}.npz') for k in ('skins', 'tubes', 'paint'))
    get = lambda z, k, what='vnfc': [z[f'{k}|{x}'] for x in what]
    for k in LOBE:
        v, n, f, u, c = get(p, k, 'vnfuc')
        for i, tissue in enumerate(('lung outside', 'fissure wall')):
            put(k, tissue, v, n, f[c == i], u)
        v, n, f, c = get(s, k)
        put(k, 'opening', v, n, f[c[f[:, 0]] == 2])
    for k in SEG:
        v, n, f, u, _ = get(p, k, 'vnfuc')
        put(k, 'segment outside', v, n, f, u)
        v, n, f, c = get(s, k)
        put(k, 'opening', v, n, f[c[f[:, 0]] == 1])
        u = np.zeros((len(v), 2))
        for i in np.unique(c[c > 1]):                                        # each cut face is papered flat, along the way it faces
            m = f[c[f[:, 0]] == i]
            a = np.cross(v[m[:, 1]] - v[m[:, 0]], v[m[:, 2]] - v[m[:, 0]]).sum(0)
            a = a / np.linalg.norm(a)
            e = np.cross(a, [0, 0, 1.] if abs(a[2]) < .8 else [0, 1., 0])
            e /= np.linalg.norm(e)
            u[c == i] = np.stack([v[c == i] @ e, v[c == i] @ np.cross(a, e)], 1) / 24 + .37 * i
        put(k, f'sponge {NUMBER[k.split("-", 1)[1].replace("-segment", "")][1:]}', v, n, f[c[f[:, 0]] > 1], u)
        if f'{k}-tubes|v' in s:
            v, n, f, c = get(s, f'{k}-tubes')
            put(k, 'cut tube', v, n, f, np.stack([(c + .5) / 9, np.full(len(c), .5)], 1))
    left = lambda v, f: v[f].mean(1)[:, 0] > 0
    where = lambda c: np.select([c & 16 > 0, c & 8 > 0, c & 4 > 0, c & 2 > 0, c & 1 > 0], ['carina', 'segmental-bronchi', 'lobar-bronchi', 'main-bronchus', 'trachea'], 'windpipe-foot')

    def airway(tissues, v, n, f, c, u=None):
        part, side = where(c // 3), left(v, f)
        for q in np.unique(part):
            for x in (True, False) if q.endswith(('bronchi', 'bronchus')) else (None,):
                m = (part == q) if x is None else (part == q) & (side == x)
                for i, tissue in tissues.items():
                    put(q if x is None else f'{"left" if x else "right"}-{q}', tissue, v, n, f[m & (c % 3 == i)], u)
    for shape in ('air', 'lining'):
        v, n, f, u, c = get(p, shape, 'vnfuc')
        airway({0: 'airway coat', 1: 'airway lining'}, v, n, f, c, u)
    v, n, f, c = get(t, 'rims')                                              # each has 65 points on its outside, then 65 on its inside
    i = np.arange(len(v)) % 130
    airway({2: 'airway cut'}, v, n, f, c[f[:, 0]], np.stack([i % 65 / 64, i < 65], 1))
    for shape in ('rings-pipe', 'rings-left'):
        v, n, f, c = get(t, shape)
        for i, pid in enumerate(('windpipe-rings', 'right-bronchus-rings', 'left-bronchus-rings')):
            put(pid, 'gristle', v, n, f[c[f[:, 0]] == i])
    v, n, f, _ = get(t, 'plates')
    for x in (True, False):
        put(f'{"left" if x else "right"}-plates', 'gristle', v, n, f[left(v, f) == x])
    for shape, kind in (('artery0', 'artery'), ('vein-1', 'vein'), ('vein1', 'vein')):
        v, n, f, c = get(t, shape)
        c = c[f[:, 0]]
        for w in np.unique(c // 3):
            pid = ('lung-trunk', 'right-lung-arteries', 'left-lung-arteries')[w] if kind == 'artery' else ('right' if shape == 'vein-1' else 'left') + '-lung-veins'
            for i, tissue in enumerate((f'lung {kind}', f'{kind} inside', f'{kind} cut')):
                put(pid, tissue, v, n, f[(c // 3 == w) & (c % 3 == i)])
    for shape, tissue, part in (('air-thin', 'bronchus', 'segmental-bronchi'), ('artery-thin', 'lung artery', 'lung-arteries'), ('vein-thin', 'lung vein', 'lung-veins')):
        v, n, f = get(t, shape, 'vnf')
        for x in (True, False):
            put(f'{"left" if x else "right"}-{part}', tissue, v, n, f[left(v, f) == x])
    for side in IN:
        v, n, f, u, _ = get(p, f'{side}-hilum', 'vnfuc')
        put(f'{side}-hilum', 'pleura', v, n, f, u)
        v, n, f, c = get(s, f'{side}-hilum')
        put(f'{side}-hilum', 'pleura inside', v, n, f[c[f[:, 0]] == 1])
        put(f'{side}-hilum', 'pleura cut', v, n, f[c[f[:, 0]] == 2])


def own_texts():
    path = f'{HERE}/../../../web/lungs/manifest.json'
    page = json.load(open(path))
    for p in page['parts']:
        p.update(TEXT.get(p['id'], {}))
    json.dump(page, open(path, 'w'), indent=1, ensure_ascii=False)


if os.path.basename(sys.argv[0]) == 'make_manifest.py':                      # it reads texts from research/inside only: ours go in once it has written the page
    atexit.register(own_texts)
