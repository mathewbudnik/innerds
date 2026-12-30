"""One human lymph node, 12 times as large as in life, cut in two through its long axis and its hilum; and two enlarged steps, a follicle and a valve.

    models/inside/lymph-node/make.sh          places, ways of the vessels, shapes, pictures (plan.py, vessels.py, shape.py, steps.py, paint.py)
    models/inside/build.sh lymph-node         then the kit; this file lays out the page and hands over tmp/shape-*.npz

Nothing is scanned. Sizes are in plan.py, shape.py and valve.py in real millimeters; where each comes from: research/inside/lymph-node/look.md, sections 2 and 4."""
import atexit, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = f'{HERE}/tmp'
SOURCES, RULES = [], []
CREDIT = 'Modeled for this page from published measurements of human lymph nodes.'
LARGER = 12
VALVE, CENTER, TISSUES, CAPS, FRONT, FAT = 'Lymphatic valve', 'Germinal center', 'Cortex and medulla', 'Capsule and sinuses', 'Front half', 'Fat and lymph vessels'

NAMES = {'afferent-vessels': ('Afferent lymphatic vessels', FAT), 'efferent-vessel': ('Efferent lymphatic vessel', FAT), 'fat': ('Fat around the lymph node', FAT),
         'capsule': ('Capsule of the lymph node', CAPS), 'trabeculae': ('Trabeculae of the lymph node', CAPS),
         'subcapsular-sinus': ('Subcapsular sinus', CAPS), 'trabecular-sinuses': ('Trabecular sinuses', CAPS), 'medullary-sinuses': ('Medullary sinuses', CAPS),
         'follicles': ('Lymphoid follicles', TISSUES), 'cortex': ('Cortex between the follicles', TISSUES), 'paracortex': ('Paracortex', TISSUES), 'medullary-cords': ('Medullary cords', TISSUES),
         'node-artery': ('Artery of the lymph node', TISSUES), 'node-vein': ('Vein of the lymph node', TISSUES), 'high-endothelial-venules': ('High endothelial venules', TISSUES),
         'mantle-zone': ('Mantle zone', CENTER), 'light-zone': ('Light zone of the germinal center', CENTER), 'dark-zone': ('Dark zone of the germinal center', CENTER), 'dendritic-cells': ('Follicular dendritic cells', CENTER),
         'valve-cusps': ('Cusps of the lymphatic valve', VALVE), 'valve-wall': ('Wall of the lymphatic vessel', VALVE)}
TWINS = ['capsule', 'trabeculae', 'subcapsular-sinus', 'trabecular-sinuses', 'medullary-sinuses', 'follicles', 'cortex', 'paracortex', 'medullary-cords']
NAMES.update({f'{k}-front': (NAMES[k][0], FRONT) for k in TWINS})
PIECES = {f'{k}-front': k for k in TWINS}                                   # a piece: the part it belongs to
for piece, whole, group in (('subcapsular-sinus-floor', 'subcapsular-sinus', CAPS), ('trabecular-sinuses-floor', 'trabecular-sinuses', CAPS), ('medullary-sinuses-floor', 'medullary-sinuses', CAPS),     # the dark floor of the spaces on the cut
                            ('high-endothelial-venules-more', 'high-endothelial-venules', TISSUES), ('valve-cusps-shut', 'valve-cusps', VALVE),
                            ('efferent-roots', 'efferent-vessel', TISSUES), ('efferent-roots-front', 'efferent-vessel', FRONT), ('hilum-fat', 'fat', TISSUES), ('hilum-fat-front', 'fat', FRONT)):    # what stays in the notch when the fat falls away
    PIECES[piece], NAMES[piece] = whole, (NAMES[whole][0], group)
both = lambda *parts: [q for p in parts for q in (p, *(k for k, whole in PIECES.items() if whole == p))]
tell = lambda part, text: dict.fromkeys(both(part), text)
CORE = ['medullary-cords', 'efferent-roots', 'hilum-fat']                    # what sinks together at the fourth stop
SINUS, BLOOD, SOLID = ['subcapsular-sinus', 'trabecular-sinuses', 'medullary-sinuses'], ['node-artery', 'node-vein', 'high-endothelial-venules', 'high-endothelial-venules-more'], ['follicles', 'cortex', 'paracortex', 'medullary-cords']

TISSUE = {  # sRGB color, roughness, opacity, picture. From research/inside/lymph-node/swatches.json or look.md, section 1, unless it says code or by eye
    'skin': ['#ffffff', .24, 1, f'{TMP}/skin.png'], 'cut': ['#ffffff', .44, 1, f'{TMP}/cut.png'], 'sinus cut': ['#572d27', .30],
    'capsule': ['#ecd3b6', .40], 'trabecula': ['#efdcc2', .42],              # by eye
    'follicle': ['#b9766a', .42], 'cortex': ['#d9ae95', .44], 'paracortex': ['#d29a82', .44], 'cord': ['#a4655a', .40],     # code
    'sinus': ['#ffdcb4', .32, .4],                                            # by eye
    'lymph vessel': ['#f7c8ba', .20, .5], 'flap': ['#f6e6d6', .4],             # the swatch of a widened, diseased vessel, made paler
    'vessel cut': ['#e8b3a2', .36], 'plug cut': ['#e4b288', .46], 'fat vessel': ['#c4524a', .34],     # by eye
    'venule': ['#eda02c', .34], 'fat': ['#ffffff', .20, 1, f'{TMP}/fat.png'],
    'mantle': ['#74413c', .6], 'mantle cell': ['#a4605a', .46], 'dark zone': ['#8a4a3c', .6], 'dark cell': ['#cf8a6c', .44], 'light zone': ['#cda288', .55], 'light cell': ['#f3d9bd', .42], 'net': ['#dfa03c', .34],   # code
    'lining': ['#f0cdbd', .26], 'vessel wall': ['#cf9388', .36], 'wall cut': ['#b8716a', .42], 'cusp': ['#f8ecdc', .24],     # by eye
    'speck': ['#808080', .5, .5]}
soft = lambda mottle, over, relief, fine: {'mottle': mottle, 'over': over, 'relief': relief, 'fine': fine}
LOOK = {'skin': soft(0, 1, .22, 1.1), 'cut': {**soft(0, 1, .05, .5), 'shine': .35}, 'sinus cut': {**soft(.22, .9, .10, .5), 'shine': .6}, 'capsule': soft(.08, 6, .10, .8), 'trabecula': soft(.08, 3, .10, .5),
        'follicle': soft(.10, 2, .10, .5), 'cortex': soft(.09, 4, .10, .6), 'paracortex': soft(.09, 3, .10, .6), 'cord': soft(.12, 2, .10, .5),
        'sinus': {**soft(0, 1, .02, 1), 'clear': [.30, .80], 'sunk': .5}, 'lymph vessel': {**soft(0, 1, .02, 1), 'clear': [.52, .92]}, 'flap': soft(0, 1, 0, 1),
        'venule': soft(.06, 1, .04, .4), 'fat': soft(0, 1, .16, 1.5), 'fat vessel': soft(.04, 1, .02, .4), 'vessel cut': soft(.06, 1, .06, .4), 'plug cut': {'strands': [1.3, .45], 'second': '#f3e2c6', 'glint': [.05, .04, .03]}, 'artery': soft(.05, 3, .04, .5), 'vein': soft(.05, 3, .04, .5),
        'mantle': soft(.1, 4, .2, 2), 'dark zone': soft(.1, 4, .2, 2), 'light zone': soft(.1, 6, .16, 2), 'mantle cell': soft(.16, 5, .05, .7), 'dark cell': soft(.14, 6, .05, .8), 'light cell': soft(.08, 7, .05, .8), 'net': soft(.06, 3, .05, .6),
        'lining': soft(.05, 6, .05, 1), 'vessel wall': {'strands': [2.6, .8], 'second': '#e6bcae', 'glint': [.05, .03, .03]}, 'wall cut': soft(.10, 2, .10, .5), 'cusp': soft(.04, 5, .04, .8)}

PAGE = {
    'order': 13.6, 'title': 'A human lymph node', 'kicker': 'Enlarged', 'scale': 'Enlarged 12 times',
    'blurb': 'A lymph node about 12 mm long, cut in two along its length. Lymph comes in over the round side, seeps through the sinuses past crowds of immune cells, and leaves at the hilum.',
    'environmentIntensity': .9, 'keyLight': {'azimuth': -32, 'elevation': 40, 'intensity': 1.9, 'color': '#fff3e6', 'follow': True},
    'camera': {'azimuth': -8, 'elevation': 16, 'fov': 24}, 'apartView': {'azimuth': 0, 'elevation': 8}, 'context': .06,
    'groups': [VALVE, CENTER, TISSUES, CAPS, FRONT, FAT],
    'appears': [VALVE, CENTER], 'clears': {FAT: FRONT, FRONT: CAPS, CAPS: TISSUES, TISSUES: CENTER, CENTER: VALVE},
    'label': ['capsule', 'afferent-vessels', 'efferent-vessel', 'fat', 'follicles', 'cortex', 'paracortex', 'medullary-cords', 'subcapsular-sinus', 'medullary-sinuses', 'trabeculae', 'trabecular-sinuses', *BLOOD,
              'light-zone', 'dark-zone', 'mantle-zone', 'dendritic-cells', 'valve-cusps', 'valve-wall'],
    'same': PIECES, 'unlined': both('high-endothelial-venules'),
    'explode': {'fat': [0, 50, -105], 'afferent-vessels': [0, 0, 17], 'efferent-vessel': [0, 0, -17], FRONT: [0, 0, 106],
                'capsule': [0, 30, 106], 'trabeculae': [0, 30, 106], **dict.fromkeys(SINUS, [0, -12, -120]), **{f'{k}-floor': [0, 0, 0] for k in SINUS},
                'follicles': [-38, 0, 176], 'cortex': [38, 0, 90], **dict.fromkeys(['paracortex', *BLOOD], [-38, 0, 0]), **dict.fromkeys(CORE, [38, 0, -92])},
    'wide': {FRONT: [-160, 0, 0], 'capsule': [-160, 0, 0], 'trabeculae': [-160, 0, 0], **dict.fromkeys(SINUS, [160, 0, 0]),
             'follicles': [0, 0, 108], 'cortex': [158, 0, 108], **dict.fromkeys(['paracortex', *BLOOD], [0, 0, 0]), **dict.fromkeys(CORE, [158, 0, 0])},
    'turn': {FRONT: [[0, 0, 1], 180, [0, 0, 0]]},
    'view': {
        'mantle-zone': {'azimuth': -6, 'elevation': 6}, 'fat': {'azimuth': 30, 'elevation': -8},
        FAT: {'azimuth': -8, 'elevation': 12, 'on': ['afferent-vessels', 'efferent-vessel', 'capsule', 'fat'], 'names': ['afferent-vessels', 'efferent-vessel', 'fat', 'capsule']},
        FRONT: {'azimuth': 0, 'elevation': 8, 'on': ['capsule', 'capsule-front', 'node-artery'], 'names': ['follicles', 'paracortex', 'medullary-cords', 'capsule', 'cortex']},
        CAPS: {'azimuth': 0, 'elevation': 10, 'on': ['capsule', 'subcapsular-sinus', 'cortex'], 'names': ['capsule', 'trabeculae', 'subcapsular-sinus', 'medullary-sinuses', 'trabecular-sinuses']},
        TISSUES: {'azimuth': 0, 'elevation': 10, 'on': SOLID + ['node-artery', 'node-vein', 'efferent-roots'], 'names': ['follicles', 'cortex', 'high-endothelial-venules', 'high-endothelial-venules-more', 'medullary-cords', 'paracortex', 'node-artery', 'node-vein']},
        CENTER: {'azimuth': -6, 'elevation': 6, 'on': ['mantle-zone'], 'names': ['light-zone', 'dark-zone', 'mantle-zone', 'dendritic-cells']},
        VALVE: {'azimuth': 0, 'elevation': 54, 'on': ['valve-wall'], 'names': ['valve-cusps', 'valve-cusps-shut', 'valve-wall']}},
    'chips': {'Lymph vessels': {'parts': both('afferent-vessels', 'efferent-vessel', 'valve-cusps', 'valve-wall'), 'detail': 'What brings the lymph, and what takes it on'},
              'Tissue': {'parts': both('capsule', 'trabeculae', 'follicles', 'cortex', 'paracortex', 'medullary-cords', 'fat'), 'detail': 'What the node is made of'},
              'Sinuses': {'parts': both(*SINUS), 'detail': 'The spaces the lymph seeps through'},
              'Blood vessels': {'parts': BLOOD, 'detail': 'Drawn in the back half only'},
              'Follicle': {'parts': ['mantle-zone', 'light-zone', 'dark-zone', 'dendritic-cells'], 'detail': 'Where B cells gather and are tested'}},
    'status': {'all': 'reconstruction', **dict.fromkeys(BLOOD + both('afferent-vessels', 'efferent-vessel'), 'approximate'), **dict.fromkeys(['mantle-zone', 'light-zone', 'dark-zone', 'dendritic-cells', *both('valve-cusps', 'valve-wall')], 'schematic')},
    'tissue': LOOK,
    'notes': ['This node is drawn from published measurements and pictures of human lymph nodes, not scanned from one person. Every shape follows a rule, so no lump, follicle or vessel is a copy of a real one.',
              'In life it would be 12 mm long, 8 mm high and 6 mm thick (0.5 by 0.3 by 0.2 in), a node of ordinary size. The page shows it 12 times larger.',
              'Two layers are drawn twice as thick as in life, or you would hardly see them: the capsule and the sinus under it. The finest blood vessels are about twice too thick as well, and the high endothelial venules two to three times. The rest keeps its true proportions.',
              'Nodes point every way in the body. That the notch faces down here is our choice.',
              'The outside takes its color from a photograph of a living node, and its fine red vessels are painted by rule. We found no photograph of a living node cut open. So the colors inside are a gentle code that tells the tissues apart, not what a surgeon would see.',
              'Red marks the artery and blue the vein, as in most anatomy books. Amber marks the high endothelial venules.',
              'About one follicle in three has a germinal center here. That is a choice: it shows a node at work.',
              'The front half is only a lid. Its medulla is worked out just behind the cut, and it holds no blood vessels.',
              'The last two steps leave the 12 times scale. The follicle is shown about 200 times larger than life, the piece of lymph vessel about 100 times.'],
    'note': {
        'afferent-vessels': 'How many reach one node has not been counted, so the five here are approximate. A valve sits every 2 mm (0.08 in), behind each narrow spot. The dense net they form inside the capsule is left out. The vessels are cut short, and their paths are drawn by rule. In life they are paler and clearer, and their wall is thinner.',
        **tell('efferent-vessel', 'Two roots join into one vessel here, a little wider than the afferent ones. One root lies in the cut, which opens it, so that one sees the lymph leave the medullary sinuses. The number of roots, and the order of the vessels at the hilum, are approximate. The vessel is cut short.'),
        **tell('capsule', 'Drawn 0.1 mm (0.004 in) thick, twice what we measured in pictures of human nodes (LN19, M2, M3). It is thicker at the hilum, as in life.'),
        **tell('trabeculae', 'In pictures they measured 0.03 to 0.07 mm thick and 0.4 to 0.9 mm long (LN19, M2). Here they are 0.07 mm thick, with a broad foot at the capsule, and up to 1.25 mm long, to reach a quarter to a third of the way in. Where each one stands follows a rule.'),
        **tell('fat', 'Only the fat next to the node is shown. Its lobules and fine vessels are drawn by rule, and it reaches higher in life. The plug that stays in the notch stands for fat and fibrous tissue together.'),
        **tell('follicles', 'This node has 150, and 22 of them lie on the cut. The first number is our estimate from the surface of the node, since we found no count. They measure about 0.4 to 0.8 mm (0.02 to 0.03 in) across. Their sizes and the gaps between them are drawn by rule.'),
        **tell('cortex', 'The color is a code. The line between this tissue and the paracortex is less sharp in life.'),
        **tell('paracortex', 'The lumps are drawn after pictures of normal human nodes, where one measured 0.7 by 0.57 mm (0.03 by 0.02 in) (LN19). Ours are a little larger. Where they join and where they stand apart is drawn by rule.'),
        **tell('medullary-cords', 'On the cut most cords are near 0.14 mm (0.006 in) wide, wider than in a printed section (M2), where they are near 0.08 mm (0.003 in). The sinuses between them take up about two fifths of the cut, as they do there. Deeper in, the cords are drawn coarser and fewer.'),
        **tell('subcapsular-sinus', 'Drawn 0.08 mm (0.003 in) wide, twice as wide as in a printed section (M2), and wider still between the follicles. It is a space, so the dark color is a code, and when taken apart it is shown as a clear cast. The fine fibers that cross it are left out.'),
        **tell('trabecular-sinuses', 'A space, shown as a clear cast when taken apart. Drawn a little wider than in life. How it runs on from the tip of each trabecula to the medullary sinuses is drawn by rule.'),
        **tell('medullary-sinuses', 'A space, shown as a clear cast when taken apart. The way the channels wind is drawn by rule, coarser deep in the node than on the cut.'),
        'node-artery': 'About 0.14 mm (0.006 in) wide at the hilum. The branching is drawn by rule. Two fine extra arteries come in through the capsule, as some nodes have. The fine cages where artery and vein meet lie around follicles (M1). Only 18 are drawn.',
        'node-vein': 'About 0.2 mm (0.008 in) wide at the hilum: a choice, since we found no measure for people. The branching is drawn by rule.',
        **tell('high-endothelial-venules', 'Drawn two to three times as thick as in life, and there are far fewer than in life: 194 here. Their amber color is a code.'),
        'mantle-zone': 'Not every cell is drawn, and those shown are two to three times too large. The colors are a code. The mantle is drawn thicker on the side of the capsule, which is our choice.',
        'light-zone': 'That it lies on the side of the capsule, away from the T cells, is known from the spleens of mice (M5). Not every cell is drawn. The pale color is a code.',
        'dark-zone': 'That it lies on the side of the T cells is known from the spleens of mice (M5). The cells crowd far more in life. The colors are a code.',
        'dendritic-cells': 'Thirteen are drawn, and thicker than they are, in a color that is a code. In life their arms make a much denser net.',
        **tell('valve-cusps', 'The same valve twice: open on the left, with a slot between the cusps, and shut on the right. Lymph flows upward here. The proportions are those measured in lymph vessels of rats (M4). The cusps are drawn thicker than they are.'),
        'valve-wall': 'In front the wall is cut away above the line where the cusp grows into it. Behind the valve it widens to 1.65 times its width, as measured in rats (M4). Its thickness is drawn by eye.'},
    'sources': [
        {'id': 'M2', 'title': 'Human Anatomy, 1907, pages 935 to 939, with Figs. 789 to 791: sizes measured by us', 'url': 'https://archive.org/details/humananatomyincl00pierrich', 'licence': 'Public domain', 'credit': 'George A. Piersol (editor); scan: Internet Archive', 'accessed': '2026-12-28'},
        {'id': 'M3', 'title': 'Atlas and Epitome of Human Histology, 1903, Plate 23: a human node from the neck, sizes measured by us', 'url': 'https://archive.org/details/cu31924001036429', 'licence': 'Public domain', 'credit': 'Johannes Sobotta; scan: Cornell University Library, Internet Archive', 'accessed': '2026-12-28'},
        {'id': 'M4', 'title': 'Determining the combined effect of the lymphatic valve leaflets and sinus on resistance to forward flow (Journal of Biomechanics, 2015): the proportions of the valve, from rats', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4600660/', 'licence': 'Used for facts only', 'credit': 'John T. Wilson and others; doi 10.1016/j.jbiomech.2015.07.045', 'accessed': '2026-12-28'},
        {'id': 'M5', 'title': 'IL-21 shapes germinal center polarization via light zone B cell selection and cyclin D3 upregulation (Journal of Experimental Medicine, 2023): which way the light zone points, in mice', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10355162/', 'licence': 'CC BY 4.0; used for facts only', 'credit': 'Lina Petersone and others; doi 10.1084/jem.20221653', 'accessed': '2026-12-28'},
        {'id': 'M1', 'title': 'Microvascular architecture of human epicolic and paracolic lymph nodes (Pathology, Research and Practice, 2012, abstract): capillary cages around the follicles', 'url': 'https://pubmed.ncbi.nlm.nih.gov/22296861/', 'licence': 'Used for facts only', 'credit': 'K. Pitynski and others; doi 10.1016/j.prp.2011.12.008', 'accessed': '2026-12-28'}],
}


def place(p, side):
    """Where points of the outside lie in its picture (paint.py, spots): the front half (side -1) on the left, the back half on the right."""
    q = p / [6, 3, 4]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    a = np.arccos((q[:, 1] * side).clip(-1, 1)) / (np.pi / 2)
    r = np.hypot(q[:, 0], q[:, 2]).clip(1e-9)
    return np.stack([.25 + .235 * q[:, 0] / r * a + (.5 if side > 0 else 0), .5 + .47 * q[:, 2] / r * a], 1)


def make(add):
    seen = set()
    for step in ('back', 'front', 'vessels', 'lymph', 'fat', 'steps'):
        z = np.load(f'{TMP}/shape-{step}.npz')
        scale = 1 / 1000 if step == 'steps' else LARGER / 1000
        for i, (part, tissue) in enumerate(json.loads(str(z['index']))):
            get = lambda k: z[f'{i}/{k}'].astype(float) if f'{i}/{k}' in z.files else None
            v, f, n = get('v'), z[f'{i}/f'].astype(int), get('n')
            uv = get('uv')
            if tissue == 'skin':
                uv = place(v, -1 if step == 'front' else 1)
            add(part, *NAMES[part], tissue, v * scale, f, get('second'), get('fibre'), uv, n)
            if (step == 'steps' or part == 'node-artery') and part not in seen:                         # a speck of clear stuff: the enlarged steps, not there at first, throw no shade on the node, nor the fine arteries on the capsule
                seen.add(part)
                k = f[len(f) // 2]
                q = v[k].mean(0) - n[k].mean(0) * .01
                add(part, *NAMES[part], 'speck', (q + (v[k] - v[k].mean(0)) / np.ptp(v[k], axis=0).max() * .01) * scale, np.array([[0, 1, 2]]), None, None, None, n[k])


@atexit.register
def two_valves():
    """After make_manifest.py: the open and the shut valve are pieces of one part, but each has its own name on the model."""
    if not sys.argv[0].endswith('make_manifest.py'):
        return
    path = f'{os.path.dirname(os.path.abspath(__file__))}/../../../web/lymph-node/manifest.json'
    page = json.load(open(path))
    for p in page['parts']:
        if p['id'] in ('valve-cusps', 'valve-cusps-shut'):
            p['short'], p['label'] = 'Valve shut' if p['id'].endswith('shut') else 'Valve open', True
    with open(path, 'w') as f:
        json.dump(page, f, indent=1, ensure_ascii=False)
