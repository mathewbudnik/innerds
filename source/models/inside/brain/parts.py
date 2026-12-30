"""The brain, both halves, with cerebellum and brain stem.

This file only hands over what the steps before it have made and laid down in tmp/ (they need numpy, scipy and numba, which
Blender's own Python lacks). All of them, in order, and then the kit's build:

    models/inside/brain/make.sh

  voxels.py      the atlas's shapes as signed distances, straightened, with left and right and the wrong names put right
  folds.py       one half of the cerebrum: grooves opened along the middle of the gray, crowns rounded, gray told from white
  cerebellum.py  the cerebellum with leaves; stem.py: the brain stem in one piece; leaves.py: which way the leaves run
  skin.py        surfaces for those three, whose parts share their edges; charts.py lays the folds flat for their pictures
  vessels.py     arteries, veins and the membrane over the grooves; trees.py: how they branch; base.py: arteries and nerve roots at the base
  paint.py       the pictures on the folds and on the cerebellum
  deep.py        everything under the cortex
  blocks.py, mesh.py, thin.mjs: what they share
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../../../research/inside']
import leaves  # noqa: E402
from make_lists import ORGANS  # noqa: E402

SOURCES, RULES = [], []
CREDIT = 'Shapes: Browne, Kristen, and Heidi Schlehlein. 2024. "3D Reference Organ for Brain, Male v1.4." https://doi.org/10.48539/HBM538.NKCT.649 HuBMAP CCF 3D Reference Object Library, CC BY 4.0. Based on the Allen Human Reference Atlas – 3D, 2020, © 2019 Allen Institute for Brain Science, S.-L. Ding and others, RRID:SCR_017764, CC BY 4.0, https://community.brain-map.org/t/allen-human-reference-atlas-3d-2020-new/405. Changed: set straight, grooves opened, some names put right, cut, painted. Arteries at the base and some details of the brainstem and cerebellum drawn by rule after Gray\'s Anatomy, 20th edition, 1918, and Cunningham\'s Manual of Practical Anatomy, 1920.'
VESSELS, CORTEX, WHITE, FLUID, DEEP, HIND = 'Vessels and membranes', 'Cerebral cortex', 'White matter', 'Fluid spaces', 'Inner parts', 'Stem and cerebellum'
PLACE = {'Frontal lobe': CORTEX, 'Parietal lobe': CORTEX, 'Temporal lobe': CORTEX, 'Occipital lobe': CORTEX, 'Hidden cortex': CORTEX,
         'Deep gray matter': DEEP, 'White matter': DEEP, 'Fluid spaces': FLUID, 'Brain stem': HIND, 'Cerebellum': HIND}
LOBE, NAME, GROUP = {}, {}, {}
for _, key, name, group in ORGANS['brain'][1]:
    LOBE[key], NAME[key], GROUP[key] = group, name, PLACE[group]
GROUP |= {'white-matter': WHITE, 'hippocampus': DEEP, 'surface-arteries': VESSELS, 'surface-veins': VESSELS, 'arachnoid': VESSELS, 'base-arteries': VESSELS, 'pituitary-gland': DEEP, 'nerve-roots': HIND}
NAME |= {'surface-arteries': 'Surface arteries', 'surface-veins': 'Surface veins', 'arachnoid': 'Arachnoid membrane', 'base-arteries': 'Arteries at the base', 'pituitary-gland': 'Pituitary gland', 'nerve-roots': 'Cranial nerve stumps (III, V, VI)',
         'white-matter': 'White matter (of the cerebrum)', 'fornix': 'Fornix (and mammillothalamic tract)', 'cerebellar-peduncles': 'Cerebellar white matter (and peduncles)', 'pineal-gland': 'Pineal gland (and habenula)', 'optic-chiasm': 'Optic chiasm (and tracts)',
         'basal-forebrain': 'Basal forebrain (and septal nuclei)', 'subthalamic-nucleus': 'Subthalamic nucleus (and zona incerta)', 'olfactory-bulb': 'Olfactory bulb (and tract)'}   # the bar over the model leaves out what is in brackets, so that it fits on a phone
SHORT = ('fornix', 'cerebellar-peduncles', 'pineal-gland', 'optic-chiasm')   # of the single parts

TISSUE = {  # sRGB colour, roughness, opacity, image
    'folds left': ['#ffffff', .26, 1, f'{HERE}/tmp/cortex-left.png'], 'folds right': ['#ffffff', .26, 1, f'{HERE}/tmp/cortex-right.png'],
    'cut gray': ['#d5a9ab', .4], 'cut white': ['#ecdcdc', .42], 'white core': ['#e6d3cd', .4], 'cables': ['#e3cfc8', .4],
    'putamen': ['#b47669', .42], 'pallidum': ['#cfa88f', .42], 'caudate': ['#c0917f', .42], 'thalamus': ['#b98b8a', .42], 'claustrum': ['#c99a8e', .42], 'small nuclei': ['#c48f86', .42], 'pineal': ['#b07a72', .42], 'pituitary': ['#b98076', .42],
    'hippocampus': ['#d3a898', .4], 'smell': ['#d8b3a6', .4], 'fluid': ['#8fbbe0', .06, .3],
    'leaves': ['#ffffff', .4, 1, f'{HERE}/tmp/cortex-cerebellum.png'], 'tegmentum': ['#d9bcae', .42], 'pons': ['#dfc4b8', .42], 'medulla': ['#dfc6bb', .42], 'peduncle': ['#e4cfc0', .42], 'colliculi': ['#d6b3a6', .42], 'nigra': ['#4b352f', .45], 'red nucleus': ['#cc8272', .42], 'olive': ['#d8b9a8', .42], 'nerve': ['#dfd0c3', .4],
    'artery': ['#a8323c', .36], 'vein': ['#4f3a5e', .36], 'membrane': ['#ffffff', .3, .995, f'{HERE}/tmp/membrane.png'],   # a hair under 1: so it throws no shade on the folds, and a tap goes through it to them
}
LOOK = {'putamen': 'putamen', 'globus-pallidus': 'pallidum', 'caudate-nucleus': 'caudate', 'thalamus': 'thalamus', 'claustrum': 'claustrum', 'pineal-gland': 'pineal', 'pituitary-gland': 'pituitary', 'hippocampus': 'hippocampus', 'olfactory-bulb': 'smell', 'white-matter': 'white core',
        'cerebellar-peduncles': 'cables', 'corpus-callosum': 'cables', 'fornix': 'cables', 'anterior-commissure': 'cables', 'optic-radiation': 'cables', 'optic-chiasm': 'cables',
        'midbrain': 'tegmentum', 'pons': 'pons', 'medulla': 'medulla', 'cerebral-peduncle': 'peduncle', 'colliculi': 'colliculi', 'substantia-nigra': 'nigra', 'red-nucleus': 'red nucleus', 'inferior-olive': 'olive'}
FLOW = {'pons': [1, 0, 0], 'medulla': [0, 0, 1], 'midbrain': [0, 0, 1], 'cerebral-peduncle': [0, .3, -1], 'corpus-callosum': [1, 0, 0], 'fornix': [0, 1, 0], 'anterior-commissure': [1, 0, 0], 'optic-radiation': [0, 1, .15], 'optic-chiasm': [.6, 1, 0], 'cerebellar-peduncles': [1, 1, 0],
        'caudate-nucleus': [-.5, 0, 1], 'putamen': [-.5, 0, 1], 'globus-pallidus': [1, 0, .4], 'thalamus': [0, 1, 0], 'hippocampus': [0, 1, 0]}  # the way their fibers run, roughly; in the white middle they fan out from between the nuclei
STREAKS = {'caudate-nucleus': .3, 'putamen': .22, 'globus-pallidus': .4}   # white fibers that cross the gray (Gray 1918, 833 to 835), how many: by eye
PLAIN = {'mottle': 0, 'over': 1, 'relief': .02, 'fine': .5}
SOLID = {'mottle': .1, 'over': 2.2, 'relief': .05, 'fine': .6}
CLEAR = {'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}


LOOKING = 20       # degrees: the plates below face someone who looks from here (apartView)
PLATES = {  # taken apart, each group lies on a plate of its own, as in an anatomy book. The middle of each: right and up as one looks at it, in mm, on a phone and on a wide screen
    'left': ((-66, 254), (-216, 54)), 'right': ((-66, 134), (216, 54)), 'fluid': ((86, 254), (-216, -64)), 'stem': ((82, 134), (216, -64)), 'deep': ((0, -12), (0, -4))}
PLACES = {  # where a part lies on its plate: right, up and toward the viewer from the middle. The left one of a pair; the right one stands across from it
    'deep': {'corpus-callosum': (0, 62, 0), 'caudate-nucleus': (52, 56, 0), 'insula': (104, 56, 0), 'pineal-gland': (30, 36, 0),
             'thalamus': (20, 14, 0), 'globus-pallidus': (48, 14, 0), 'putamen': (76, 14, 0), 'heschls-gyrus': (112, 22, 0),
             'fornix': (0, -26, 0), 'hippocampus': (44, -28, 0), 'amygdala': (74, -26, 0), 'claustrum': (106, -16, 0),
             'anterior-commissure': (0, -52, 0), 'hypothalamus': (42, -58, 0), 'subthalamic-nucleus': (61, -52, 0), 'nucleus-accumbens': (62, -70, 0), 'basal-forebrain': (86, -62, 0), 'optic-radiation': (112, -60, 0),
             'optic-chiasm': (0, -70, 0), 'pituitary-gland': (0, -92, 0)},
    'stem': {'colliculi': (0, 52, 0), 'midbrain': (0, 28, 0), 'pons': (0, 0, 0), 'medulla': (0, -30, 0), 'cerebral-peduncle': (32, 22, 0), 'substantia-nigra': (28, 42, 0), 'red-nucleus': (42, 42, 0), 'inferior-olive': (18, -30, 0),
             'cerebellar-hemisphere': (46, -14, -26), 'deep-cerebellar-nuclei': (30, -50, 0), 'vermis': (0, -10, -60), 'cerebellar-peduncles': (0, -8, -34), 'nerve-roots': (20, 4, 14)}}
SWING = -64        # degrees: the halves of the cortex turn on their way, so that the left one shows its outer side and the right one its inner side


def apart():
    """Where the pieces go, in mm (left, back, up): on a phone, on a wide screen, and which way they turn on the way. Empty before the first build, which measures the parts."""
    if not os.path.exists(f'{HERE}/measure.json'):
        return {}, {}, {}
    size = json.load(open(f'{HERE}/measure.json'))['parts']
    a = np.radians(LOOKING)
    right, near, up = np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a), -np.cos(a), 0]), np.array([0, 0, 1.])
    middle = lambda ids: (np.min([size[i]['min_mm'] for i in ids], 0) + np.max([size[i]['max_mm'] for i in ids], 0)) / 2
    moves, turns = {}, {}

    def lay(ids, plate, at=(0, 0, 0), swing=None):
        c = middle([i for i in ids if 'olfactory' not in i])
        for i in ids:
            moves[i] = [((x + at[0]) * right + (z + at[1]) * up + at[2] * near - c).round(2).tolist() for x, z in PLATES[plate]]
            if swing:
                turns[i] = [[0, 0, 1], swing, c.round(2).tolist()]

    key = lambda i: i.split('-', 1)[1] if i.startswith(('left-', 'right-')) else i
    for side in ('left', 'right'):
        lay([i for i in size if i.startswith(side) and GROUP[key(i)] == CORTEX and key(i) not in PLACES['deep']], side, swing=SWING)
    lay([i for i in size if GROUP[key(i)] == FLUID], 'fluid')
    for plate, places in PLACES.items():
        for i in size:
            if key(i) in places:
                x, z, d = places[key(i)]
                lay([i], plate, (-x if i.startswith('right-') else x, z, d))
    return {i: m[0] for i, m in moves.items()}, {i: m[1] for i, m in moves.items()}, turns


PMC, PUBMED = 'https://pmc.ncbi.nlm.nih.gov/articles/', 'https://pubmed.ncbi.nlm.nih.gov/'
MEASURED = [  # where the sizes come from that the atlas does not give; on the page they are S1, S2 and so on, in this order
    ('Relationship Between Sulcal Characteristics and Brain Aging (Frontiers in Aging Neuroscience, 2018)', PMC + 'PMC6240579/', 'K. Jin and others: width of the grooves'),
    ('BigBrain 3D atlas of cortical layers (PLoS Biology, 2020)', PMC + 'PMC7159250/', 'K. Wagstyl and others: thickness of the cortex'),
    ('Microsurgical Anatomy of Middle Cerebral Artery in Northwest Indian Population (Asian Journal of Neurosurgery, 2021)', PMC + 'PMC8751500/', 'R. Srinivasa and others: width of the arteries'),
    ('Basilar Artery Diameter: Establishing a Reference Range for a Selected Black African Population (Ethiopian Journal of Health Sciences, 2024)', PMC + 'PMC11811384/', 'A. C. Anakwue and others: width of the basilar artery'),
    ('Anatomical Configurations of Dominant Anastomotic Veins of the Superficial Cortical Venous System (preprint, 2021)', 'https://doi.org/10.21203/rs.3.rs-779736/v1', 'Naidoo and others: width of the veins'),
    ('Three-Dimensional Digital Reconstruction of the Cerebellar Cortex (Cerebellum, 2023)', PMC + 'PMC9470778/', 'J. Zheng and others: width of a leaf'),
    ('The human cerebellum has almost 80% of the surface area of the neocortex (Proceedings of the National Academy of Sciences, 2020)', PMC + 'PMC7431020/', 'M. I. Sereno and others: which way the leaves run'),
    ('Exploring the Correlation Between Sleep Chronotype and the Volumes of Subcortical Structures and Hippocampal Subfields in Young Healthy Population (Brain Sciences, 2025)', PMC + 'PMC11940034/', 'F. H. Alhazmi and others: volumes of the deep parts'),
    ('The MR findings on the corpus callosum of normal young volunteers (Nippon Acta Radiologica, 1990)', PUBMED + '2235343/', 'K. Okamoto and others: size of the corpus callosum'),
    ('Abnormalities of the oculomotor nerve in congenital fibrosis of the extraocular muscles and congenital oculomotor palsy (Investigative Ophthalmology & Visual Science, 2007)', PMC + 'PMC2262868/', 'K. H. Lim and others: width of the third nerve'),
    ('Significance of the Cerebellopontine Cistern Cross-Sectional Area and Trigeminal Nerve Anatomy in Trigeminal Neuralgia (Turkish Neurosurgery, 2020)', PUBMED + '32091126/', 'A. Gunesli and others: width of the fifth nerve'),
    ('Microanatomical study of the intracranial abducens nerve (Turkish Neurosurgery, 2010)', PUBMED + '20963693/', 'E. Ozer and others: width of the sixth nerve'),
    ('The determination of the pituitary gland, optic chiasm, and intercavernous distance measurements in healthy subjects according to age and gender (Folia Morphologica, 2020)', PUBMED + '31106844/', 'S. O. Polat and others: size of the pituitary gland'),
    ('Anatomy of the Human Body, 20th edition (1918)', 'https://archive.org/details/anatomyofhumanbo00grayrich', 'Henry Gray, edited by Warren H. Lewis: courses of the arteries and nerve roots, length of the medulla'),
    ("Cunningham's Manual of Practical Anatomy, volume 3 (1920)", 'https://archive.org/details/manualofpractica03cunn', 'D. J. Cunningham, edited by Arthur Robinson: courses of the arteries and veins, teeth of the dentate nucleus'),
    ('Quantification of fluid flow in magnetic resonance tomography, with measurements in the cerebral aqueduct in volunteers (RoFo, 2000)', PUBMED + '11199433/', 'G. Brinkmann and others: width of the aqueduct'),
]
both = lambda key: (f'left-{key}', f'right-{key}')
RULED = [p for key in ('surface-arteries', 'surface-veins', 'arachnoid', 'nerve-roots', 'olfactory-bulb') for p in both(key)] + ['base-arteries', 'pituitary-gland']
FLUIDS = [*both('lateral-ventricle'), 'third-ventricle', 'fourth-ventricle', 'cerebral-aqueduct']
NOTE = {  # a part's own page lists only the sources of its facts, so these are named in words
    **dict.fromkeys(both('surface-arteries'), 'Only the larger branches, each drawn by rule along the grooves. The widths follow measured ones, 0.3 to 1.5 mm (0.01 to 0.06 in) across (Srinivasa and others, 2021).'),
    **dict.fromkeys(both('surface-veins'), 'Each course is drawn by rule along the grooves. The widest are a little over 2 mm (0.09 in) across, as measured (Naidoo and others, 2021).'),
    **dict.fromkeys(both('arachnoid'), 'Drawn by rule, and only where it bridges a groove. On the folds it lies so close that you could not tell it apart (Gray, 1918).'),
    **dict.fromkeys(both('nerve-roots'), 'The oculomotor, trigeminal and abducens nerves (III, V and VI), drawn by rule and cut short. Their widths are measured ones (Lim and others, 2007; Gunesli and others, 2020; Ozer and others, 2010).'),
    **dict.fromkeys(both('olfactory-bulb'), 'The bulb and its tract are drawn by rule. The atlas has little more than a hint of them.'),
    **dict.fromkeys((*both('cerebellar-hemisphere'), 'vermis'), 'The fine lines between the folia, two fissures underneath and the vessels are drawn by rule. The folia run mostly from side to side (Sereno and others, 2020). The lines are about 1 mm apart, every second one fainter; a folium measures about 0.9 mm (0.04 in) (Zheng and others, 2023). The cortex is thicker here than in life.'),
    **dict.fromkeys(both('claustrum'), 'The amount is about right, but here the sheet is thicker and smaller across: 39 by 36 mm (1.5 by 1.4 in).'),
    **dict.fromkeys(both('substantia-nigra'), 'Smaller here, at about 0.2 cubic cm, than the measured average.'),
    **dict.fromkeys(both('hypothalamus'), 'Larger here, at about 1 cubic cm with the mammillary body, than the measured average. The mammillary body, the round white bump at its back, is drawn by rule (Gray, 1918).'),
    **dict.fromkeys(both('amygdala'), 'Larger here, at about 1.7 cubic cm, than one measured average, 1.1 (Alhazmi and others, 2025).'),
    **dict.fromkeys(both('hippocampus'), 'Smaller here, at about 3.3 cubic cm, than one measured average, 3.7 to 3.8 (Alhazmi and others, 2025).'),
    **dict.fromkeys(both('thalamus'), 'In the atlas the left and right thalamus run together over a wide patch. Here a slit parts them, and one bridge of 7 by 4 mm (0.3 by 0.2 in) is left between them, the interthalamic adhesion, about as large as measured (Vidal and others, 2026).'),
    **dict.fromkeys(both('precuneus'), 'It ends at the upper edge of the hemisphere here. In the atlas it takes in a strip of the top as well.'),
    **dict.fromkeys(both('optic-radiation'), 'Its last stretch, up to the cortex at the back, is drawn by rule. The atlas stops short of it.'),
    **dict.fromkeys(both('deep-cerebellar-nuclei'), 'The four nuclei of one side are a single lump here, as in the atlas. The teeth of the dentate are drawn by rule after an anatomy book (Cunningham, 1920).'),
    **dict.fromkeys(FLUIDS, 'The blue is false color. The fluid is clear.'),
    'third-ventricle': 'The blue is false color. The fluid is clear. The upper part of the slit is drawn by rule, and so is the hole for the interthalamic adhesion. In the atlas the two are fused there.',
    'fourth-ventricle': 'The blue is false color. The fluid is clear. The central canal below it is drawn 1 mm wide so that you can see it. In life it is thinner.',
    'cerebral-aqueduct': 'The blue is false color. The fluid is clear. The channel is drawn about 2 mm (0.08 in) wide, as measured (Brinkmann and others, 2000).',
    'colliculi': 'The groove in the shape of a cross that parts the four bumps is drawn by rule after an anatomy book (Gray, 1918). The surface of the atlas is smooth there.',
    'fornix': 'The ends of the fornix, up to the parts they run to, are drawn by rule. The atlas stops short of them.',
    'optic-chiasm': 'The last stretch of the tracts and 10 mm (0.4 in) of the optic nerves are drawn by rule. The nerves go on to the eyes.',
    'base-arteries': 'Courses after drawings in two anatomy books (Gray, 1918; Cunningham, 1920). The basilar artery is 4.2 mm (0.17 in) wide, as measured (Anakwue and others, 2024); some of the smaller ones are set by eye. All are cut short. The arterial circle is drawn complete here. In most people at least one link is narrower than 1 mm (0.04 in), or missing.',
    'pituitary-gland': 'Drawn by rule, 13 mm wide and 5 mm high (0.5 by 0.2 in), as measured in healthy people (Polat and others, 2020).',
    'pons': 'The basilar sulcus, the shallow groove for the artery down its front, is drawn by rule after an anatomy book (Gray, 1918). At its sides, where it runs on into the middle cerebellar peduncles, the atlas has a sharp crease that is smoothed out here.',
    'medulla': 'The atlas cuts it short. Its last 4 mm (0.16 in) are drawn by rule, up to the length in an anatomy book (Gray, 1918). From front to back it is about 3 mm (0.12 in) thicker than in that book.',
}

PAGE = {
    'order': 11, 'title': 'The human brain', 'kicker': 'Both halves', 'blurb': 'The brain.',
    'camera': {'azimuth': 48, 'elevation': 18, 'fov': 24}, 'apartView': {'azimuth': LOOKING, 'elevation': 9}, 'context': .15,
    'groups': [DEEP, FLUID, HIND, WHITE, CORTEX, VESSELS], 'fade': [WHITE, VESSELS],
    'label': ['left-precentral-gyrus', 'corpus-callosum', 'left-thalamus', 'left-cerebellar-hemisphere', 'left-superior-temporal-gyrus', 'pons', 'left-lateral-ventricle', 'left-inferior-frontal-gyrus', 'left-caudate-nucleus', 'left-postcentral-gyrus', 'left-putamen', 'medulla', 'left-hippocampus', 'left-outer-occipital-gyri', 'vermis', 'midbrain', 'left-insula', 'left-amygdala', 'fornix', 'pituitary-gland',
              *(f'left-{k}' for k in ('middle-frontal-gyrus', 'middle-temporal-gyrus', 'supramarginal-gyrus', 'superior-frontal-gyrus', 'angular-gyrus', 'superior-parietal-lobule', 'temporal-pole', 'orbital-gyri'))],   # enough folds that no place is left for the vessels, whose dots would sit on a fold
    **dict(zip(('explode', 'wide', 'turn'), apart())),
    'view': {g: {'azimuth': LOOKING, 'elevation': 9, **more} for g, more in (  # small pieces fill the picture at their own stop, and are named first
        (CORTEX, {'names': ['left-inferior-frontal-gyrus', 'left-superior-temporal-gyrus', 'left-postcentral-gyrus', 'left-outer-occipital-gyri', 'left-insula']}), (WHITE, {'names': ['corpus-callosum', 'left-thalamus', 'left-cerebellar-hemisphere', 'pons']}),
        (HIND, {'on': [*both('cerebellar-hemisphere'), *both('deep-cerebellar-nuclei'), *both('inferior-olive'), *both('red-nucleus'), 'pons', 'medulla', 'vermis', 'midbrain'], 'names': ['pons', 'medulla', 'left-cerebellar-hemisphere', 'midbrain', 'vermis']}),
        (FLUID, {'on': FLUIDS, 'names': ['left-lateral-ventricle', 'third-ventricle', 'fourth-ventricle', 'cerebral-aqueduct', 'right-lateral-ventricle']}),
        (DEEP, {'names': ['corpus-callosum', 'left-thalamus', 'left-hippocampus', 'left-caudate-nucleus', 'left-putamen', 'fornix']}))},
    'chips': {  # the vessels and the white matter fade when the model comes apart, so they stand with something that stays
        'Cortex': {'parts': [CORTEX, WHITE, *both('surface-arteries'), *both('surface-veins'), *both('arachnoid')], 'detail': 'Folds and vessels', 'view': {'azimuth': 48, 'elevation': 18}},
        'Deep parts': {'parts': [DEEP], 'detail': 'Cores and cables', 'view': {'azimuth': 30, 'elevation': 20}},
        'Fluid spaces': {'parts': [FLUID], 'detail': 'Four chambers', 'view': {'azimuth': 60, 'elevation': 12}},
        'Stem and cerebellum': {'parts': [HIND, 'base-arteries'], 'view': {'azimuth': 48, 'elevation': 4}}},
    'tissue': {'folds left': PLAIN, 'folds right': PLAIN, 'artery': PLAIN, 'vein': PLAIN, 'cut gray': SOLID, 'cut white': SOLID, 'white core': {'strands': [2.6, .7], 'second': '#c9aaa0', 'glint': [.03, .03, .03]},
               **{k: SOLID for k in ('claustrum', 'small nuclei', 'pineal', 'pituitary', 'smell', 'colliculi', 'nigra', 'red nucleus', 'olive')},
               **{k: {'strands': [1.5, .5], 'second': pale, 'glint': [.02, .02, .02]} for k, pale in (('putamen', '#d3a898'), ('pallidum', '#e8d2be'), ('caudate', '#dcbfae'), ('thalamus', '#dccbc2'), ('hippocampus', '#eadbd0'))}, 'nerve': {'strands': [.7, .25], 'second': '#c9aaa0', 'glint': [.03, .03, .03]},
               'cables': {'strands': [1.6, .5], 'second': '#c9aaa0', 'glint': [.03, .03, .03]}, 'pons': {'strands': [2.2, .6], 'second': '#c9aaa0', 'glint': [.03, .03, .03]},
               **{k: {'strands': [1.8, .5], 'second': '#c9aaa0', 'glint': [.03, .03, .03]} for k in ('medulla', 'tegmentum', 'peduncle')},
               'leaves': {'strands': [1.9, .6], 'second': '#8a4453', 'glint': [.02, .015, .015], 'shine': .6},
               'fluid': {'clear': [.16, .7], **CLEAR}, 'membrane': {'clear': [.32, .32], **CLEAR, 'relief': .02, 'fine': .5, 'shine': .6}},
    'same': {k: f'left-{k}' for k in SHORT},   # a prefix here makes the kit take the name from this file and leaves the description as it is
    'on': {f'{side}-surface-{k}': f'{side}-arachnoid' for side in ('left', 'right') for k in ('arteries', 'veins')},   # they turn to glass together
    'unlined': [*both('surface-arteries'), *both('surface-veins'), *both('arachnoid')],
    'status': {'all': 'approximate', **{p: 'schematic' for p in RULED}, **{p: 'false-colour' for p in FLUIDS}},
    'note': NOTE,
    'notes': [
        'The shapes come from the brain of the Human Reference Atlas. They go back to the brain of a 34-year-old woman (Allen Human Reference Atlas); the Human Reference Atlas resized it to fit a man and calls its model male. It was set straight, names that sat on the wrong pieces were put right, and grooves that had run shut were opened to about 1.4 mm (0.06 in), the width measured in living people (S1).',
        'Drawn by rule, not taken from one person: the vessels, the arachnoid mater over the grooves, the lines between the folia of the cerebellum, the roots of the nerves, the olfactory bulbs, the pituitary gland, the interthalamic adhesion between the two thalami, and the ends of some fiber tracts that the atlas cuts short. The smallest vessels are only color on the surface. Real courses vary from brain to brain.',
        'The two halves of the atlas are mirror images. Here the right one is pushed about by a few millimeters, so that the two are not exact copies. That difference is made up.',
        'Outside, the colors follow photographs of fresh and living brains. Of the deep parts there were only photographs of preserved ones, so their colors are set by eye. The blue of the ventricles is false color: the fluid is clear.',
        'What the atlas lacks follows measured sizes: the arteries (S3, S4), the veins (S5), the folia of the cerebellum and the way they run (S6, S7), the nerves (S10, S11, S12), the pituitary gland (S13) and the cerebral aqueduct (S16). Courses follow two old anatomy books (S14, S15).',
        'The thickness of the cerebral cortex (S2), the deep parts (S8) and the corpus callosum (S9) were checked against measured sizes. Where a part is clearly off, its own page says so.',
        'A brain does not come apart like this. Some borders between the folds are lines that anatomists agreed on, not grooves, and the pieces are moved only so that you can see them.',
        'Of the twelve pairs of cranial nerves, five are shown, cut short. Left out are the skull, the dura mater and the pia mater, the choroid plexus in the ventricles and the spinal cord.'],
    'sources': [{'id': f'S{i}', 'title': title, 'url': url, 'licence': 'Used for sizes and courses only; no text or picture copied', 'credit': credit, 'accessed': '2026-12-24' if '11199433' in url else '2026-12-23'} for i, (title, url, credit) in enumerate(MEASURED, 1)],
}


def normal(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(v)) for k in range(3)], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)


def used(f, *more):
    keep, g = np.unique(f, return_inverse=True)
    return g.reshape(-1, 3), *(m[keep].astype(float) for m in more)


def make(add):
    def put(key, tissue, v, f, n=None, side=0, mirror=False, second=None, fibre=None, uv=None):
        """side: 1 the left one, -1 the right one, 0 what lies across the middle. mirror: it was made as if it were a left one."""
        n = normal(v, f) if n is None else n
        if 'strands' in PAGE['tissue'].get(tissue, {}):
            way = v - [18, -5, -12] if key == 'white-matter' else np.array(FLOW.get(key, [0, 0, 1]), float) * [np.sign(v[:, 0].mean()) or 1, 1, 1]
            fibre = way - n * (n * way).sum(1)[:, None] + 1e-4 if fibre is None else fibre
            if key in ('thalamus', 'hippocampus'):                  # a thin white layer lies on top (Gray 1918, 808 and 833)
                t = np.clip((n[:, 2] - .1) / .85, 0, 1)
                second = .75 * t * t * (3 - 2 * t)
            second = np.full(len(v), STREAKS.get(key, 0.)) if second is None else second
        pid, name = key, NAME[key]
        if side:
            word = 'left' if side > 0 else 'right'
            pid, name = f'{word}-{key}', f'{word.capitalize()} {name if name.startswith("Heschl") else name[0].lower() + name[1:]}'
        if mirror:
            v, n, f, fibre = v * [-1, 1, 1], n * [-1, 1, 1], f[:, ::-1], None if fibre is None else fibre * [-1, 1, 1]
        add(pid, name, GROUP[key], tissue, v / 1000, f, normal=n, second=second, fibre=fibre, uv=uv)

    def cuts(z, i, *kinds):
        """The faces with which part i joins its neighbours, for each kind of matter in it: (tissue, label)."""
        a, b, f, fold = z['cut_sheet'] // 256, z['cut_sheet'] % 256, z['cut_f'], lambda x: np.where((x > 100) & (x < 255), x - 100, x)
        for tissue, k in kinds:
            g = np.concatenate([f[(a == k) & (fold(b) != i)], f[(b == k) & (fold(a) != i)][:, ::-1]])
            if len(g):
                g, v = used(g, z['cut_v'])
                yield tissue, v, g

    parts = lambda key: (key.split('-', 1)[1], 1 if key.startswith('left-') else -1) if key.startswith(('left-', 'right-')) else (key, 0)
    for word, side in (('left', 1), ('right', -1)):
        z = dict(np.load(f'{HERE}/tmp/skin-{word}.npz'))
        for i, key in enumerate(z['keys'].tolist(), 1):
            f, v, n, uv = used(z['f'][z['of'] == i], z['v'], z['n'], z['uv'])
            put(key, f'folds {word}', v, f, n, side, side < 0, uv=uv)
            for tissue, v, f in cuts(z, i, ('cut gray', i), ('cut white', i + 100)):
                put(key, tissue, v, f, None, side, side < 0)
        z = np.load(f'{HERE}/tmp/vessels-{word}.npz')
        for key, a in (('surface-arteries', 'artery'), ('surface-veins', 'vein')):
            put(key, a, z[f'{a}.v'].astype(float), z[f'{a}.f'], None, side, side < 0)
        u = z['film.u'].astype(float)
        put('arachnoid', 'membrane', z['film.v'].astype(float), z['film.f'], z['film.n'].astype(float), side, side < 0, uv=np.stack([.02 + .96 * u, np.full(len(u), .5)], 1))

    z = dict(np.load(f'{HERE}/tmp/skin-cerebellum.npz'))
    for i, key in enumerate(z['keys'].tolist(), 1):
        f, v, n, uv = used(z['f'][z['of'] == i], z['v'], z['n'], z['uv'])
        put(parts(key)[0], 'leaves', v, f, n, parts(key)[1], fibre=leaves.along(v, n), uv=uv)
        for tissue, v, f in cuts(z, i, ('cut gray', i), ('cut white', i + 100)):
            put(parts(key)[0], tissue, v, f, None, parts(key)[1])
    z = dict(np.load(f'{HERE}/tmp/skin-stem.npz'))
    for i, key in enumerate(z['keys'].tolist(), 1):
        key, side = parts(key)
        f, v, n = used(z['f'][z['of'] == i], z['v'], z['n'])
        if len(f):
            put(key, LOOK[key], v, f, n, side)
        for tissue, v, f in cuts(z, i, (LOOK[key], i)):
            put(key, tissue, v, f, None, side)

    z = np.load(f'{HERE}/tmp/deep.npz')
    get = lambda k: (z[f'{k}.v'].astype(float), z[f'{k}.f'], z[f'{k}.n'].astype(float))
    for key in (*z['one'], *z['pair'], *z['own']):
        tissue = LOOK.get(key, 'fluid' if LOBE.get(key) == 'Fluid spaces' else 'small nuclei')
        for side in (0,) if key in z['one'] else (1, -1):
            put(key, tissue, *get(f"{'left' if side > 0 else 'right'}-{key}" if key in z['own'] else key), side, side < 0)
            if key == 'hypothalamus':
                put(key, 'cables', *get('mammillary-body'), side, side < 0)
    z = np.load(f'{HERE}/tmp/base.npz')
    put('base-arteries', 'artery', *get('arteries'))
    put('nerve-roots', 'nerve', *get('left'), 1, fibre=z['left.way'])
    put('nerve-roots', 'nerve', *get('right'), -1, fibre=z['right.way'])
