"""Human skin as two small blocks, 50 times enlarged: the back of the forearm (left on the screen) and the pad of the index finger (right).

    models/inside/skin/make.sh        shapes and pictures from the tables: plan.py, route.py, shape.py, paint.py (system python)
    models/inside/build.sh skin       then the kit; this file only lays out the page and hands over tmp/shapes.npz

No shape is taken from a scan. Sizes are in plan.py and route.py in real millimetres; where each comes from is in research/inside/skin/look.md, sections 3 and 5,
and on the page. Block A is the arm, block B the finger; the parts of B carry "-finger"."""
import atexit, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{HERE}/../../../tools')
from names import names  # noqa: E402  the one list of names that all pages share
TMP = f'{HERE}/tmp'
SOURCES, RULES = [], []
CREDIT = 'Modeled for this page from published measurements of human skin.'
LARGER = 50                                                                  # 3 mm become 150
SINGLE, FAT, DEEP, UPPER, LIVING, HORN = 'Single parts', 'Fat', 'Deep dermis', 'Upper dermis', 'Living epidermis', 'Horny layer'

NAMES = {  # part: name, group. Twins of the finger share the text of the arm
    'horny-layer': ('Horny layer', HORN), 'living-epidermis': ('Living epidermis', LIVING), 'pigment-cells': ('Pigment cells', LIVING), 'papillary-dermis': ('Upper dermis', UPPER),
    'reticular-dermis': ('Deep dermis', DEEP), 'fat-layer': ('Fat layer', FAT), 'fat-sheets': ('Sheets in the fat', FAT),
    'hair': ('Hair', SINGLE), 'follicle': ('Hair follicle', SINGLE), 'oil-gland': ('Oil gland', SINGLE), 'hair-muscle': ('Goosebump muscle', SINGLE), 'nerve-ring': ('Nerve endings of the hair follicle', SINGLE),
    'follicle-cut': ('Hair follicles, cut open', SINGLE), 'hair-cut': ('Hairs at the sides', SINGLE), 'sweat-gland': ('Sweat gland', SINGLE), 'sweat-glands-more': ('More eccrine sweat glands', SINGLE), 'sweat-gland-finger': ('Eccrine sweat glands, finger pad', SINGLE),
    'skin-arteries': ('Arteries of the skin', SINGLE), 'skin-veins': ('Veins of the skin', SINGLE), 'skin-nerves': ('Nerves of the skin', SINGLE), 'bare-endings': ('Bare nerve endings', SINGLE),
    'touch-corpuscles': ('Touch corpuscles', SINGLE), 'touch-corpuscles-more': ('More tactile corpuscles', SINGLE), 'pressure-corpuscles': ('Pressure corpuscle', SINGLE)}
TWINS = ['horny-layer', 'living-epidermis', 'pigment-cells', 'papillary-dermis', 'reticular-dermis', 'fat-layer', 'fat-sheets', 'skin-arteries', 'skin-veins', 'skin-nerves', 'bare-endings']
CALLED = {p: more.get('short', name) for p, (name, more) in names('skin')['parts'].items()}
FULL = {p: name for p, (name, _) in names('skin')['parts'].items()}
NAMES.update({f'{p}-finger': (f'{FULL.get(p, NAMES[p][0])}, finger pad', NAMES[p][1]) for p in TWINS})
SHORT = {**{f'{p}-finger': f'{CALLED[p]}, finger pad' for p in TWINS if CALLED.get(p) != FULL.get(p)}, 'nerve-ring': 'Hair nerve endings'}      # on the model
SAME = {**{f'{p}-finger': f'left-{p}' for p in TWINS}, 'follicle-cut': 'left-follicle', 'hair-cut': 'left-hair', 'nerve-ring': 'left-skin-nerves',      # "left-" only keeps the name given here
        'sweat-glands-more': 'left-sweat-gland', 'sweat-gland-finger': 'left-sweat-gland', 'touch-corpuscles-more': 'left-touch-corpuscles'}
# The kit takes every text from research/inside/skin.json, where the nerve endings of the follicle have none of their own: they are put in once it has written the page.
OWN = {'nerve-ring': {
    'summary': 'Fibers of the cutaneous nerves that wind around the follicle of a hair. When the hair is bent, even lightly, they notice.',
    'facts': [{'label': 'Where', 'value': 'Two nets of fibers, one around the neck of the follicle and one around its middle', 'source': 'Q56'},
              {'label': 'What you feel', 'value': 'A touch on the hair alone, one that never meets the skin', 'source': 'Q15'}], 'sources': ['Q15', 'Q56']}}


@atexit.register
def own_texts():
    if not sys.argv[0].endswith('make_manifest.py'):
        return
    path = f'{HERE}/../../../web/skin/manifest.json'
    page = json.load(open(path))
    for p in page['parts']:
        p.update(OWN.get(p['id'], {}))
    with open(path, 'w') as f:
        json.dump(page, f, indent=1, ensure_ascii=False)


both = lambda *ids: [q for p in ids for q in ((p, f'{p}-finger') if p in TWINS else (p,))]

MORE = [  # where the measured colors come from (research/inside/skin/swatches.json and look.md, section 2), and the width of the ridges and one thickness of their horn
    ("Pacinian hyperplasia presenting with Raynaud's phenomenon (Case Reports in Plastic Surgery & Hand Surgery, 2019), Figure 2", 'https://doi.org/10.1080/23320885.2019.1698958', 'CC BY 4.0', 'Pickrell B. B. et al., CC BY 4.0. Colors measured in the photograph.'),
    ('Development of new 3D human ex vivo models to study sebaceous gland lipid metabolism and modulations (Cell Proliferation, 2019), Figure 1', 'https://doi.org/10.1111/cpr.12524', 'CC BY 4.0', 'de Bengy A.-F. et al., CC BY 4.0. Colors measured in the photograph.'),
    ('Innervation of human superficial fascia (Frontiers in Neuroanatomy, 2022), Figure 1', 'https://doi.org/10.3389/fnana.2022.981426', 'CC BY 4.0', 'Fede C. et al., CC BY 4.0. Color measured in the photograph.'),
    ('Skin Colour Does Not Define Ethnicity: Quantifying Variation and Overlap Across Diverse Populations (Skin Research and Technology, 2026)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC13097458/', 'Facts only', 'Lu Y. et al.'),
    ('Sub-surface deformation of individual fingerprint ridges during tactile interactions (eLife, 2025)', 'https://doi.org/10.7554/eLife.93554', 'Facts only', 'Corniani G. et al.'),
    ('Human Anatomy (1907), figures 1147, 1148 and 1164: arrangement and approximate sizes', 'https://archive.org/details/humananatomyincl00pierrich', 'Public domain', 'Piersol G. A. (editor)')]
PICTURE = lambda name: f'{TMP}/{name}.png'
TISSUE = {  # sRGB color, roughness, opacity, picture. Colors: research/inside/skin/swatches.json and look.md, section 1; the pictures are painted by paint.py
    'arm': ['#ffffff', .56, 1, PICTURE('arm')], 'pad': ['#ffffff', .46, 1, PICTURE('pad')], 'horn under': ['#d9b395', .5], 'horn cut': ['#ffffff', .5, 1, PICTURE('cuts-top')],
    'living': ['#d8a57c', .36], 'living pad': ['#eebd98', .34], 'living cut': ['#ffffff', .42, 1, PICTURE('cuts-top')], 'pits': ['#ffffff', .40, 1, PICTURE('pits')], 'pits pad': ['#ffffff', .40, 1, PICTURE('pits-pad')],
    'papillae': ['#ffffff', .30, 1, PICTURE('papillae')], 'papillae pad': ['#ffffff', .30, 1, PICTURE('papillae-pad')], 'felt': ['#e9cdb6', .42], 'bundles': ['#fbe7c6', .40],
    'upper cut': ['#ffffff', .42, 1, PICTURE('cuts-top')], 'deep cut': ['#ffffff', .42, 1, PICTURE('cuts-deep')], 'fat cut': ['#ffffff', .27, 1, PICTURE('cuts-deep')], 'sheet cut': ['#ffffff', .42, 1, PICTURE('cuts-deep')],
    'root cut': ['#ffffff', .42, 1, PICTURE('cuts-deep')], 'unit cut': ['#ffffff', .40, 1, PICTURE('unit')], 'onion cut': ['#ffffff', .26, 1, PICTURE('cuts-deep')], 'fat': ['#ffffff', .22, 1, PICTURE('beads')],
    'sheet': ['#dccdb4', .38], 'sheath': ['#e6bd8c', .34], 'oil gland': ['#efe2c6', .28], 'papilla': ['#d4705f', .30], 'hair': ['#3a2a20', .34], 'hair muscle': ['#c58d97', .34],
    'sweat tube': ['#d98d62', .28], 'sweat duct': ['#e7b48c', .30], 'sweat cut': ['#c98a68', .4], 'hollow': ['#3a1512', .6], 'duct hollow': ['#8a4c36', .5], 'nerve bundle': ['#f8ecc4', .4], 'corpuscle': ['#f2c0ae', .28], 'onion': ['#eab3a2', .22], 'pigment cell': ['#4b2c1b', .45],
    'speck': ['#808080', .5, .5]}

flat = {'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}
cut = lambda shine=.35: {'mottle': 0, 'over': 1, 'relief': .03, 'fine': .35, 'shine': shine}
soft = lambda mottle, over, relief, fine: {'mottle': mottle, 'over': over, 'relief': relief, 'fine': fine}
LOOK = {
    'arm': soft(.04, 9, .10, .55), 'pad': soft(.03, 9, .06, .7), 'horn under': soft(.08, 6, .10, .5), 'living': soft(.10, 5, .10, .45), 'living pad': soft(.08, 6, .08, .5), 'pits': soft(.04, 5, .10, .5), 'pits pad': soft(.04, 6, .09, .5),
    'papillae': soft(.03, 5, .07, .5), 'papillae pad': soft(.03, 6, .07, .6), 'felt': {'strands': [1.0, .35], 'second': '#ffffff', 'glint': [.05, .04, .03]}, 'bundles': {'strands': [3.4, .7], 'second': '#ffffff', 'glint': [.06, .06, .05]},
    'horn cut': cut(), 'living cut': cut(), 'upper cut': cut(), 'deep cut': cut(), 'fat cut': {**cut(.7), 'relief': .12, 'fine': .9}, 'sheet cut': cut(), 'root cut': cut(), 'unit cut': cut(), 'onion cut': cut(.6),
    'fat': soft(0, 1, .09, .9), 'sheet': {'strands': [2.2, .7], 'second': '#ffffff', 'glint': [.06, .05, .04]}, 'sheath': {'strands': [1.3, .45], 'second': '#f0d2a4', 'glint': [.06, .045, .03]}, 'oil gland': soft(.10, 1.6, .22, .9), 'papilla': soft(.10, 1, .10, .3),
    'hair': {'strands': [.5, .18], 'second': '#ffffff', 'glint': [.05, .035, .02]}, 'hair muscle': {'strands': [1.1, .4], 'second': '#ffffff', 'glint': [.07, .04, .04]}, 'sweat tube': soft(.10, 1.2, .14, .4), 'sweat duct': soft(.06, 1, .08, .3), 'sweat cut': flat, 'hollow': flat, 'duct hollow': flat, 'nerve bundle': flat,
    'corpuscle': soft(.06, .6, .08, .2), 'onion': soft(.05, 4, .05, .8), 'pigment cell': flat, 'speck': flat, 'vein': soft(.05, 3, .05, .5), 'artery': soft(.05, 3, .05, .5), 'nerve': soft(.06, 2, .08, .4)}

FEEL = lambda i, name, detail, color, summary, parts, facts, source: {'id': i, 'name': name, 'detail': detail, 'color': color, 'summary': summary, 'parts': parts, 'facts': [{'label': a, 'value': b, 'source': c} for a, b, c in facts], 'source': source}
UNIT = ['follicle', 'hair', 'oil-gland', 'hair-muscle', 'nerve-ring']
STANDS = [p for p, (_, g) in NAMES.items() if g == SINGLE]
# The last step: the layers clear away, and what stood in them lies on a plate of its own. The vessels, nerves and other glands of both blocks stay where they are; the single things
# go up in front of nothing, the hair unit with its muscle, gland and nerve endings a little off the follicle. On a wide screen they go to the sides.
APARTS = {'hair-muscle': (19, 0, -33), 'oil-gland': (13, 0, -22), 'nerve-ring': (-20, 0, 18)}
unit_at = lambda x, z: {p: [x + APARTS.get(p, (0, 0, 0))[0], 0, z + APARTS.get(p, (0, 0, 0))[2]] for p in UNIT}
AHEAD = {**unit_at(0, 152), 'sweat-gland': [170, 43, 165], 'touch-corpuscles': [60, 75, 150], 'pressure-corpuscles': [-85, 0, 193]}
AHEAD_WIDE = {**unit_at(-178, 0), 'sweat-gland': [340, 43, 10], 'touch-corpuscles': [205, 75, 0], 'pressure-corpuscles': [125, 0, 20]}
# The same on a wide screen: every layer goes to its own side of the two blocks. `aside` takes millimeters to the right of the screen and up, seen from azimuth 22.
aside = lambda right, up: [round(right * .927, 1), round(right * .375, 1), up]
pair = lambda part, right, up: {part: aside(-right, up), f'{part}-finger': aside(right, up)}
WIDE = {**pair('horny-layer', 206, 135), **pair('living-epidermis', 206, -10), **pair('pigment-cells', 206, -10), **pair('papillary-dermis', 0, 95), **pair('reticular-dermis', 206, -15), **pair('fat-layer', 206, -80), **AHEAD_WIDE}

PAGE = {
    'order': 13.8, 'title': 'Human skin', 'kicker': 'Arm and finger', 'scale': 'Enlarged 50 times',
    'short': SHORT, 'wide': WIDE, 'clears': dict.fromkeys((FAT, DEEP, UPPER, LIVING, HORN), SINGLE),
    'environmentIntensity': 1.05, 'keyLight': {'azimuth': -30, 'elevation': 38, 'intensity': 1.75, 'color': '#fff3e6', 'follow': True},      # softer than the kit's: half of the picture is cut sides that face away from the lamp
    'camera': {'azimuth': 26, 'elevation': 28, 'fov': 24}, 'context': .03,
    'groups': [SINGLE, FAT, DEEP, UPPER, LIVING, HORN],
    # carriers stand before what rides on them, for the viewer adds up the ways in this order
    'label': ['reticular-dermis', 'reticular-dermis-finger', 'papillary-dermis', 'papillary-dermis-finger', 'living-epidermis', 'living-epidermis-finger', 'horny-layer', 'horny-layer-finger', 'hair', 'fat-layer', 'fat-layer-finger', 'fat-sheets', 'fat-sheets-finger', 'follicle', 'oil-gland', 'hair-muscle', 'sweat-gland',
              'pressure-corpuscles', 'touch-corpuscles', 'skin-veins', 'skin-arteries', 'skin-nerves', 'sweat-gland-finger', 'bare-endings', 'pigment-cells', 'nerve-ring'],
    'same': SAME, 'unlined': [*both('skin-arteries', 'skin-veins', 'skin-nerves', 'bare-endings'), 'sweat-glands-more', 'sweat-gland-finger'],      # the light line round a chosen net would cover it, and blue is a code here
    'explode': {HORN: [0, 0, 300], LIVING: [0, 0, 152], UPPER: [0, 0, 96], DEEP: [0, 0, 168], FAT: [0, 0, -235], 'fat-sheets': [0, 0, -112], 'fat-sheets-finger': [0, 0, -112], **{p: [0, 0, 0] for p in STANDS}, **AHEAD},
    'turn': {**{p: [[1, 0, 0], -152, [0, 0, -2]] for p in both('living-epidermis', 'pigment-cells')}, 'pressure-corpuscles': [[0, 0, 1], -90, [175, 0, -130]]},
    'rides': {**{f'{p}{b}': f'papillary-dermis{b}' for p in ('horny-layer', 'living-epidermis', 'pigment-cells') for b in ('', '-finger')}, **{f'papillary-dermis{b}': f'reticular-dermis{b}' for b in ('', '-finger')}},
    'view': {HORN: {'azimuth': 26, 'elevation': 28, 'names': both('horny-layer', 'living-epidermis')}, LIVING: {'azimuth': 20, 'elevation': 34, 'on': both('living-epidermis', 'papillary-dermis'), 'names': both('living-epidermis', 'papillary-dermis')},
             UPPER: {'azimuth': 22, 'elevation': 36, 'on': both('papillary-dermis', 'living-epidermis', 'reticular-dermis'), 'names': both('papillary-dermis')},
             DEEP: {'azimuth': 22, 'elevation': 22, 'on': both('skin-arteries', 'skin-veins', 'reticular-dermis') + UNIT, 'names': ['follicle', 'skin-veins', 'skin-arteries', 'sweat-gland', 'skin-nerves', 'sweat-gland-finger']},
             FAT: {'azimuth': 24, 'elevation': 26, 'on': both('fat-layer', 'fat-sheets'), 'names': both('fat-layer', 'fat-sheets')},
             SINGLE: {'azimuth': 6, 'elevation': 8, 'names': ['hair-muscle', 'oil-gland', 'nerve-ring', 'follicle', 'sweat-gland', 'pressure-corpuscles', 'touch-corpuscles', 'hair', 'skin-veins', 'skin-nerves-finger']}},
    'chips': {'Epidermis': {'parts': both('horny-layer', 'living-epidermis', 'pigment-cells'), 'detail': 'The outer skin: dead on top, living below'},
              'Dermis': {'parts': both('papillary-dermis', 'reticular-dermis', 'fat-layer', 'fat-sheets'), 'detail': 'The tough layer, and the fat under it'},
              'Hair and glands': {'parts': ['follicle', 'hair', 'oil-gland', 'hair-muscle', 'sweat-gland', 'sweat-glands-more', 'sweat-gland-finger', 'follicle-cut', 'hair-cut'], 'detail': 'Hairs only on the arm, sweat glands in both'},
              'Vessels': {'parts': both('skin-arteries', 'skin-veins'), 'detail': 'Two flat nets; loops drawn in the front rows'},
              'Nerves': {'parts': [*both('skin-nerves', 'bare-endings'), 'nerve-ring', 'touch-corpuscles', 'touch-corpuscles-more', 'pressure-corpuscles'], 'detail': 'What feels touch, heat, cold and pain'}},
    'lenses': [
        {'id': 'feeling', 'name': 'Feeling', 'icon': 'route', 'reachTitle': 'Feeling in this part', 'partsTitle': 'Felt with', 'checked': '2026-12-27',
         'intro': 'Four of the things skin can feel, and the nerve ending behind each. The list is not complete.',
         'options': [
             FEEL('light-touch', 'Light touch', 'Finger pad', '#f0a68f', 'A flutter, or a finger gliding over something, stirs the tactile corpuscles in the papillae just under the epidermis.', ['touch-corpuscles', 'touch-corpuscles-more'],
                  [('Best at', 'Vibrations of 10 to 50 a second', 'Q62'), ('Smallest dent', 'They react to dents under 0.01 mm deep', 'Q62')], 'Q62'),
             FEEL('vibration', 'Vibration', 'Finger pad', '#e7a1c0', 'Fast vibration, even one that starts some way off, reaches the lamellar corpuscle, layered like an onion, deep in the fat.', ['pressure-corpuscles'],
                  [('Reports', 'Thought to report vibrations of 50 to 300 a second', 'Q66'), ('Number', '24 to 41 in the end of the index finger, on scans of two volunteers', 'Q68')], 'Q65'),
             FEEL('pain-and-heat', 'Pain and heat', 'Arm and finger', '#f2c14e', 'Free nerve endings run up between the cells of the epidermis and warn of harm.', both('bare-endings'),
                  [('Two pains', 'A sharp one arrives at 5 to 40 m a second, a dull one follows at 0.5 to 2', 'Q58'), ('Painful heat', 'Opens gates in the endings, some at 40 to 43 °C, others at 52 °C', 'Q58')], 'Q58'),
             FEEL('bent-hair', 'A bent hair', 'Arm', '#9fd0c0', 'Nerve endings around the root notice the hair move, so you feel a touch that never meets the skin.', ['nerve-ring'],
                  [('Around a hair', 'Two nets of fibers, one around the neck of the follicle and one around its middle', 'Q56')], 'Q15')]},
        {'id': 'skin-tone', 'name': 'Skin tone', 'icon': 'layers', 'reachTitle': 'Tone of this part', 'partsTitle': 'Colored by it', 'checked': '2026-12-27', 'tone': 'middle',
         'intro': 'Everyone has about the same number of melanocytes, the pigment cells. What differs is how much pigment they make, and where it ends up.',
         'options': [
             FEEL('light', 'Light', 'Less pigment', '#b6937c', 'Little pigment, mostly in clusters low down in the epidermis.', ['horny-layer', 'living-epidermis'], [('Melanocytes', 'About the same number in everyone', 'Q11'), ('How it is packed', 'Mostly clusters, low down', 'Q12')], 'Q12'),
             FEEL('middle', 'Middle', 'The tone of this model', '#a3806b', 'The tone the arm has in this model, between the lighter and the darker one.', ['horny-layer', 'living-epidermis'], [('Melanocytes', 'About the same number in everyone', 'Q11')], 'Q11'),
             FEEL('dark', 'Dark', 'More pigment', '#755746', 'Much pigment, mostly as single grains at every level of the epidermis.', ['horny-layer', 'living-epidermis'], [('Melanocytes', 'About the same number in everyone', 'Q11'), ('How it is packed', 'Mostly single grains, at every level', 'Q12')], 'Q12')]}],
    'status': {'all': 'reconstruction', **dict.fromkeys(['hair', 'hair-cut', 'follicle', 'follicle-cut', 'oil-gland', 'sweat-gland', 'sweat-glands-more', 'sweat-gland-finger', 'papillary-dermis-finger', 'reticular-dermis-finger', *both('skin-arteries', 'skin-veins')], 'approximate')},
    'note': {
        'horny-layer': 'In the finger pad it is drawn 0.25 mm thick under the ridges, as in one study (Q48). Others found 0.13 to 0.19 mm (Q3) and 0.38 mm (N5).',
        'horny-layer-finger': 'Drawn 0.25 mm thick under the ridges, as in one study (Q48). Others found 0.13 to 0.19 mm (Q3) and 0.38 mm (N5).',
        'pigment-cells': 'Drawn only in one small patch at the front edge. In real skin they sit all over.', 'pigment-cells-finger': 'Drawn only in one small patch at the front edge. In real skin they sit all over.',
        'papillary-dermis': 'Its border with the reticular dermis is drawn as a cut. In real skin one passes slowly into the other.', 'living-epidermis': 'It is about 0.057 mm thick over the papillae of the dermis, as measured, and thicker between them, where its pegs reach down.',
        'living-epidermis-finger': 'Its border with the stratum corneum arches up under every ridge, as in living fingers (N5); how far, about 0.08 mm, is read by eye from their picture. Here it is about 0.09 mm thick over the papillae; one study of living fingers found 0.12 mm (N5). The thickness on the sheet is from the forearm.',
        'papillary-dermis-finger': 'Its border with the reticular dermis is drawn as a cut. In real skin one passes slowly into the other. The count on the sheet is from the forearm: here about 27 per mm² stand in two rows under each ridge, placed by rule.',
        'reticular-dermis-finger': 'Its thickness is approximate: no measurement from the fingertip was found.',
        'reticular-dermis': 'Skin is 1.6 mm thick in this block, a little more than the average on the sheet.',
        'fat-layer': 'Cut off below: the model shows the top 2 mm.', 'fat-layer-finger': 'Cut off below. In a real finger pad it goes on down to the bone.',
        'fat-sheets': 'Cut off below, like the fat.', 'fat-sheets-finger': 'Cut off below. In a real finger pad the cords go on down to the bone.',
        'hair': 'Cut short here. Its thickness, 0.04 mm, is worked out from the weight of arm hair, not measured. The brown is by eye.', 'hair-cut': 'Cut short here. Its thickness, 0.04 mm, is worked out from the weight of arm hair, not measured. The brown is by eye.',
        'follicle': 'Length, width and depth are approximate, read by eye from a drawn section (N6): no measurement from the forearm was found.',
        'oil-gland': 'Its size is approximate: no measurement from the forearm was found.',
        **dict.fromkeys(('sweat-gland', 'sweat-glands-more', 'sweat-gland-finger'), 'The number of glands is measured. How deep the coil lies and how large it is are approximate, read by eye from drawings and pictures.'),
        'follicle-cut': 'Three more hair follicles, opened by the sides of the block, with what lies beside them. Length, width and depth are approximate.',
        'skin-arteries': 'Red is a code, as on the body map. The loops are drawn only in the front rows of papillae. How wide the lower arteries are is approximate.', 'skin-arteries-finger': 'Red is a code, as on the body map. The loops are drawn only in the front rows of papillae. How wide the lower arteries are is approximate.',
        'skin-veins': 'Blue is a code, as on the body map. The loops are drawn only in the front rows of papillae. The course of the lower net is drawn by rule.', 'skin-veins-finger': 'Blue is a code, as on the body map. The loops are drawn only in the front rows of papillae. The course of the lower net is drawn by rule.',
        'bare-endings': 'Drawn only along the front edge, and thicker than they are, so that they can be seen.', 'bare-endings-finger': 'Drawn only along the front edge, and thicker than they are, so that they can be seen.',
        'nerve-ring': 'Drawn thicker than they are, so that they can be seen.',
        'touch-corpuscles': 'The model has 20 per mm², between the two counts on this sheet.', 'touch-corpuscles-more': 'The model has 20 per mm², between the two counts on this sheet.',
        'pressure-corpuscles': 'Cut open lengthwise by the side of the block, 1.3 mm long and 0.5 mm thick.'},
    'tissue': LOOK, 'sources': [{'id': f'N{i}', 'title': t, 'url': u, 'licence': l, 'credit': c, 'accessed': '2026-12-27'} for i, (t, u, l, c) in enumerate(MORE, 1)],
    'notes': [
        'Two blocks of skin at one scale, each 3 by 3 mm on top: the back of the forearm on the left, the pad of the index finger on the right. Everything is 50 times as large as in life.',
        'Why two blocks: no one place on the body has all of these parts. Hairs, arrector pili and sebaceous glands are missing on the finger pad; ridges and lamellar corpuscles are shown there only.',
        'Nothing here was scanned. The model is built by rule from published numbers. Measured: the thickness of the stratum corneum and of the living epidermis, of the skin and of the flat sheet in the fat of the forearm; the numbers per area of hairs, sweat glands and, on the forearm, papillae; the width of the ridges; the size of the arrector pili (on the abdomen), of the tactile corpuscles and of the lamellar corpuscle; the width of the lower veins.',
        'Approximate, read by eye from drawings or chosen between sources: the length, width and depth of the hair follicles, the thickness of the hairs, the size of the sebaceous gland, the depth and size of the sweat coils, the thickness of the dermis in the finger, the number of papillae there, the width of the lower arteries, and the size of the fat lobules. The place of each single piece is not measured.',
        'Drawn by rule: the net of furrows, the run of the ridges, the papillae of the dermis and the pegs of the epidermis between them, the bundles and cells on the cut sides, the lobules of fat, the bends of the sweat glands, and the course of all vessels and nerves.',
        'Red, blue and yellow are a code, the same as on the body map: red for arteries, blue for veins, yellow for nerves.',
        'The tone of the arm is the average of readings from eight groups of people (N4). Measured in photographs: the finger pad, the fat and the lamellar corpuscle (N1), the living epidermis, the dermis and the sebaceous gland (N2), the fibrous septa in the fat (N3). The papillary dermis is made a little pinker, for the blood in it.',
        'The ridges of the finger pad are 0.47 mm apart, as measured in living fingers (N5).',
        'Colored by eye: the hair and its follicle, the sweat glands, the arrector pili, the melanocytes and the tactile corpuscles.',
        'Single nerve threads are far finer than drawn. They are thickened so that they can be seen.',
        'The hairs are cut short, and the blocks are cut off in the fat. Left out: lymph vessels, the nerve threads to the glands and vessels, the elastic fibers, and all cells of the dermis.',
        'Also left out: the nerve endings that answer steady pressure (Merkel) and stretch (Ruffini), and the stratum lucidum, a thin clear layer under the stratum corneum of the finger pad.']}


ALONE = {'hair', 'follicle', 'oil-gland', 'hair-muscle', 'sweat-gland', 'nerve-ring'}    # these lie whole inside the block


def make(add):
    shapes, seen = np.load(f'{TMP}/shapes.npz'), set()
    for i, (part, tissue) in enumerate(json.loads(str(shapes['index']))):
        get = lambda k: shapes[f'{i}/{k}'] if f'{i}/{k}' in shapes else None
        v, f, n = shapes[f'{i}/v'].astype(float), shapes[f'{i}/f'].astype(int), shapes[f'{i}/n'].astype(float)
        add(part, *NAMES[part], tissue, v * LARGER / 1000, f, get('second'), get('fibre'), get('uv'), n)
        if part not in ALONE | seen:
            # The cut faces of neighbors lie in one plane, where the kit's baked shade comes out black. Only parts that are solid all through throw it:
            # a speck of clear stuff, hidden inside, takes a part out of that.
            seen.add(part)
            k = f[len(f) // 2]
            q = v[k].mean(0) - n[k].mean(0) * .003
            add(part, *NAMES[part], 'speck', (q + (v[k] - v[k].mean(0)) / np.ptp(v[k], axis=0).max() * .002) * LARGER / 1000, np.array([[0, 1, 2]]), None, None, None, n[k])
