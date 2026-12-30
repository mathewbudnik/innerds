"""A woman's inner reproductive organs in place, as they lie in the pelvis when she stands, cut in the middle and taken apart.

The bones come from the Human Reference Atlas's woman. The organs are those of the spread page (models/inside/female), built from
published sizes and bent into the pose of research/inside/female/look.md, section 4: pose.py says where everything lies. Millimetres in the
body's axes, x from the midline of the bones; put() turns them into the atlas's metres.
"""
import glob, os, shutil, subprocess, time
import numpy as np
import pose
import plan, walls                                                           # of the spread page: pose.py adds its folder
import cut
from cut import CORNERS, Box, beyond, branches, chain, distance, end_ring, follow, halves, joined, lifted, measured, opened as open_end, ringed, settle, split, stays, stump, trim, without_crumbs
from pose import LIFE, at_wall, flat
from walls import NECK_TOP, OS, Way, curve, least, most, noise, ring, smooth, unit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SOURCES, RULES = [], []
CREDIT = 'Bones: Browne, Kristen, and Heidi Schlehlein. 2024. "3D Reference Organ for Pelvis, Female v1.3." https://doi.org/10.48539/HBM853.VCFM.778 HuBMAP CCF 3D Reference Object Library, CC BY 4.0. Made from the Visible Human data, courtesy of the U.S. National Library of Medicine. Changed: tilted upright, cut, thinned and painted. All organs modeled from published measurements, the fringes of the tubes after a plate in Human Anatomy, edited by G. A. Piersol, 1907.'
ROUGH = float(os.environ.get('PELVIS_ROUGH', 1))                             # 2 builds on grids twice as coarse, for a quick look
MIDLINE = -8.8                                                               # of the bones, in the atlas's body
SKINS = ('outside', 'vagina', 'bladder wall', 'urethra', 'bowel wall', 'floor', 'clitoris', 'clitoris tip', 'vagina lining', 'bladder lining', 'bowel lining')      # of the organs in the middle
GLASS = ('glass bone', 'glass disc', 'wet skin', 'under skin')
APART = .03                                                                  # how far each half stands from the cut: where the two touched, neither would get any light
FLAT = .8                                                                    # how thick a vein is from front to back, as a share of its width

GRAIN = dict(mottle=0, over=1, relief=0, fine=1)
PICTURE = lambda name: f'{HERE}/tmp/{name}.png'
TISSUE = {  # sRGB color, roughness, opacity, picture. Colors as on the spread page
    'outside': ['#ffffff', .20, 1, PICTURE('outside')], 'cut': ['#ffffff', .34, 1, PICTURE('middle')], 'lining': ['#ffffff', .30, 1, PICTURE('middle')], 'bone cut': ['#ffffff', .52, .99, PICTURE('bone')], 'disc cut': ['#ffffff', .40, .99, PICTURE('middle')],
    'vagina lining': ['#de9798', .28], 'vagina': ['#cf9189', .36], 'tube': ['#be7074', .24], 'tube cut': ['#c38784', .46], 'fringe': ['#9c4a44', .52],
    'left ovary': ['#ffffff', .55, 1, PICTURE('ovary-left')], 'right ovary': ['#ffffff', .55, 1, PICTURE('ovary-right')],
    'clitoris': ['#cda99d', .46], 'clitoris tip': ['#c4827c', .52], 'bulbs': ['#94595f', .34], 'gland tissue': ['#bd8566', .42],
    'wet skin': ['#ffffff', .26, .4, PICTURE('skin')], 'under skin': ['#e2bdb4', .40, .4], 'clear skin': ['#e6c0b6', .32, .4], 'web': ['#ffffff', .50, .4, PICTURE('web')], 'skin edge': ['#f7e9dd', .30], 'sheet edge': ['#d9a9a0', .40, .5], 'ovarian ligament': ['#cd868c', .28], 'round ligament': ['#c98a86', .30], 'sinew': ['#c18b80', .48],
    'uterine artery': ['#b8362f', .34], 'uterine vein': ['#3c66a6', .36],
    'bladder wall': ['#ffffff', .30, 1, PICTURE('bladder')], 'bladder lining': ['#f3cac0', .30], 'urethra': ['#c78f80', .36], 'ureter': ['#dcc592', .36], 'bowel wall': ['#cfa493', .36], 'bowel lining': ['#c9736a', .26], 'floor': ['#a2625c', .50],
    'glass bone': ['#e6dcc4', .42, .4], 'glass disc': ['#b4c6cb', .34, .4],
}
STAY, SIDES, NEAR, LEFT = 'Uterus and vagina', 'Right side', 'Surroundings', 'Left half'
to_body = lambda v: (np.asarray(v, float) + [MIDLINE, 0, 0]) / 1000

# ------------------------------------------------------------------ how it comes apart, in mm: all of it lies in the plane of the cut, seen from the body's left
MIDST = ('uterus', 'uterine-lining', 'cervix', 'vagina', 'bladder', 'urethra', 'rectum', 'peritoneum', 'clitoris', 'pelvic-floor', 'pelvis')      # cut in two by the midline
FRAME = ('pelvis', 'pelvic-floor', 'clitoris', 'right-vestibular-bulbs', 'right-vestibular-glands', 'right-clitoral-nerves')      # they stay together
WATER, OWN, VESSELS = ('bladder', 'urethra'), ('fallopian-tube', 'fimbriae', 'ovary', 'ovarian-ligament', 'broad-ligament', 'suspensory-ligament', 'ovarian-artery', 'ovarian-vein'), ('uterine-artery', 'uterine-veins', 'female-ureters')
CORDS = ('round-ligament', 'ovarian-ligament', 'broad-ligament', 'suspensory-ligament', 'uterosacral-ligament', 'cardinal-ligament')
both = lambda key, text: {f'{side}-{key}': text for side in ('left', 'right')}
halved = lambda key, text: {key: text, f'{key}-left': text}
right = lambda *keys: [f'right-{k}' for k in keys]
paper = lambda id, title, url, licence, credit: {'id': id, 'title': title, 'url': url, 'licence': licence, 'credit': credit, 'accessed': '2026-12-27'}
ABSTRACT = 'No licence stated in the record; only the abstract was read, through Europe PMC; used for facts only, no text copied'

PAGE = {
    'credits': ['Terms: Medical Subject Headings (MeSH), 2027 version, courtesy of the U.S. National Library of Medicine, which has not reviewed or endorsed this page.'],
    'order': 15.5, 'context': .08, 'title': 'Female pelvis', 'kicker': 'Organs in place', 'texts': 'female',
    'camera': {'azimuth': 22, 'elevation': 16, 'fov': 24}, 'apartView': {'azimuth': 90, 'elevation': 0},
    'groups': [STAY, SIDES, NEAR, LEFT],
    'view': {LEFT: {'azimuth': 80, 'elevation': 4, 'on': ['uterus', 'bladder', 'rectum', 'pelvis', 'right-round-ligament'], 'names': ['uterus', 'bladder', 'vagina', 'rectum', 'peritoneum', 'uterine-lining', 'cervix', 'urethra', 'pelvis']},
             NEAR: {'azimuth': 42, 'elevation': 16, 'on': ['uterus', 'vagina', *right('ovary', 'fallopian-tube', 'fimbriae', 'round-ligament', *VESSELS)], 'names': [*right('ovary', 'female-ureters', 'fallopian-tube'), 'uterus', 'vagina', *right('uterine-artery', 'round-ligament', 'uterosacral-ligament')]},
             SIDES: {'azimuth': 90, 'elevation': 0, 'on': [*MIDST, 'urethra', *right(*OWN, *VESSELS, *CORDS), *FRAME],      # all but the left half, which would only show the same once more, and all of it smaller
                     'names': ['uterus', 'right-broad-ligament', 'peritoneum', 'right-fallopian-tube', 'bladder', 'rectum', *right('uterine-artery', 'round-ligament', 'cardinal-ligament')]}},
    'label': ['uterus', 'bladder', 'left-ovary', 'rectum', 'left-fallopian-tube', 'right-fallopian-tube', 'right-ovary', 'left-round-ligament', 'pelvis', 'vagina', 'uterine-lining', 'cervix', 'urethra', 'peritoneum', *right('round-ligament', 'uterine-artery', 'female-ureters', 'fimbriae', 'uterosacral-ligament', 'cardinal-ligament')],
    'explode': {STAY: [0, 0, 0], LEFT: [0, 200, -700], NEAR: [0, -9, -310], 'rectum': [0, 90, -298], **{k: [0, 157, -171] for k in WATER}, 'peritoneum': [0, -72, -240],
                SIDES: [0, 77, -39], 'right-broad-ligament': [0, 132, -137], **{k: [0, 126, -40] for k in right(*VESSELS)}, 'right-round-ligament': [0, 120, -75], 'right-uterosacral-ligament': [0, -110, -62], 'right-cardinal-ligament': [0, -90, 2]},
    'wide': {LEFT: [0, 260, -520], NEAR: [150, 466, -55], 'rectum': [150, 254, 0], **{k: [150, 389, 40] for k in WATER}, 'peritoneum': [150, 318, -134],        # also toward the viewer: so they are out of the picture while the camera looks from in front
             SIDES: [0, 88, -39], 'right-broad-ligament': [0, 207, -19], **{k: [0, 136, -40] for k in right(*VESSELS)}, 'right-round-ligament': [0, 135, -106], 'right-uterosacral-ligament': [0, 111, -90], 'right-cardinal-ligament': [0, -90, 2]},
    'turn': {LEFT: [[0, 0, 1], -180, [MIDLINE, 4, 0]],                       # like the cover of a book, on a hinge in front: so its cut face shows as well
             'right-cardinal-ligament': [[0, 0, 1], 90, [MIDLINE - 36, 102, 55]], 'right-broad-ligament': [[-.524, .524, -.671], 112.3, [MIDLINE - 37, 72, 60]]},       # they spread from side to side, so they turn a face to the viewer: this one its upper side, the tube's edge up
    'within': {f'{k}{a}': [f'{k}{b}'] for k in ('pelvis', 'peritoneum') for a, b in (('', '-left'), ('-left', ''))},       # their cut faces show through the clear outside only once the other half has gone, also with a chip chosen
    'status': {'all': 'reconstruction'},
    'same': {f'{k}{t}': f'{half}-{k}' for k in MIDST for t, half in (('-left', 'left'), ('', 'right'))},       # so they go by the names given below, which say which half
    'short': {**{f'{k}{half}': k.replace('-', ' ').capitalize() for k in MIDST for half in ('', '-left')}, **both('fallopian-tube', 'Fallopian tube')},       # one name on the model for both halves, so the page shows it once
    'tissue': {
        'outside': {**GRAIN, 'relief': .42, 'fine': .9}, 'cut': {**GRAIN, 'relief': .20, 'fine': .5, 'shine': .7}, 'lining': {**GRAIN, 'relief': .22, 'fine': .5},
        **{k: {**GRAIN, 'relief': .3, 'fine': .5, 'shine': .7, 'clear': [1, 1], 'sunk': .02} for k in ('bone cut', 'disc cut')},         # seen through the glass only once the halves have parted
        'vagina lining': dict(mottle=.2, over=2, relief=.2, fine=.6), 'vagina': {'strands': [1.1, .24], 'second': '#dfa99c', 'glint': [.05, .03, .03]}, 'tube': {'strands': [1.6, .5], 'second': '#d47a80', 'glint': [.05, .02, .02]}, 'tube cut': dict(mottle=.1, over=2, relief=.1, fine=.5),
        'fringe': {'strands': [1.0, .35], 'second': '#d47a80', 'glint': [.02, .01, .01]}, 'left ovary': {**GRAIN, 'relief': .22, 'fine': .8}, 'right ovary': {**GRAIN, 'relief': .22, 'fine': .8},
        'clitoris': {'strands': [1.4, .45], 'second': '#c4827c', 'glint': [.04, .03, .03]}, 'clitoris tip': dict(mottle=.2, over=1.5, relief=.3, fine=.6), 'bulbs': dict(mottle=.42, over=2.2, relief=.34, fine=.9), 'gland tissue': dict(mottle=.3, over=1.0, relief=.5, fine=.6),
        'wet skin': {**GRAIN, 'clear': [.05, .42]}, 'under skin': {**GRAIN, 'clear': [.02, .22]}, 'clear skin': {**GRAIN, 'clear': [.05, .42]}, 'web': {'mottle': 0, 'over': 1, 'relief': .5, 'fine': .9, 'clear': [.26, .70]}, 'skin edge': {**GRAIN, 'clear': [1, 1], 'sunk': .02}, 'sheet edge': {**GRAIN, 'clear': [.5, .5]}, 'ovarian ligament': {'strands': [1.4, .45], 'second': '#e0b2a8', 'glint': [.05, .03, .03]}, 'round ligament': {'strands': [1.4, .45], 'second': '#dfb0a6', 'glint': [.05, .03, .03]},
        'sinew': {'strands': [1.1, .34], 'second': '#dcb6aa', 'glint': [.03, .02, .02]},
        'uterine artery': dict(mottle=.08, over=3, relief=.06, fine=1), 'uterine vein': dict(mottle=.08, over=3, relief=.08, fine=1.2),
        'bladder wall': {**GRAIN, 'relief': .25, 'fine': .9}, 'bladder lining': {**dict(mottle=.14, over=4, relief=.16, fine=1.2), 'shine': .6}, 'bowel wall': {'strands': [2.6, .8], 'second': '#e2c0ae', 'glint': [.05, .03, .02]}, 'bowel lining': dict(mottle=.2, over=3, relief=.2, fine=1), 'floor': {'strands': [2.6, .8], 'second': '#cf9f92', 'glint': [.06, .03, .03]},
        'glass bone': {**GRAIN, 'clear': [.02, .34]}, 'glass disc': {**GRAIN, 'clear': [.06, .5]},
    },
    'notes': ['The organs as they lie in a standing woman whose bladder is moderately full, with about 90 mL (3 fl oz) in it: the uterus is bent forward over it, with 130 degrees between its body and the cervix. This differs from woman to woman, and from hour to hour. When the bladder empties, the uterus bends further forward, by 48 degrees on average in 212 women who had not given birth (M7).',
              'In some women the uterus tips backward instead: in 18 of 100 with an empty bladder and 13 of 100 with a full one, among 480 patients (M8).',
              'Left out: the loops of intestine that lie on the uterus in life, most of the fat and loose tissue that fills the gaps, the outer skin, and the labia, the folds of skin around the opening of the vagina. Left out as well: the muscles over the vestibular bulbs and the crura of the clitoris, those on the side walls of the pelvis, and the large vessels there. Urethra, vagina and anal canal end below in clean cut rims.',
              'The model stands for a woman of about 30 who has not given birth, in the second half of her cycle, when the endometrium is about 1 cm (0.4 in) thick.',
              'Sizes come from published measurements of many women, not from a scan of one. The openings of the vagina and of the cervix lie within 6 mm (0.2 in) of the averages of two MRI studies (F38, M9). The body of the uterus is bent farther forward here, so that its top lies about 3.3 cm (1.3 in) from the average there; its bend of 130 degrees follows another study (M7).',
              'Both MRI studies scanned women who were lying down. Only the tilt of the pelvis was turned upright here. The places of bladder, urethra, rectum, ovaries and clitoris are approximate.',
              'The cut runs through the midline of the bones, so every organ in the middle comes in two halves. Walls that touch in life stand up to 1 mm (0.04 in) apart. Vessels, ureters, rectum and some ligaments are cut short.',
              'The bones are those of the woman in the Human Reference Atlas, trimmed at the top and at the sides. The disc of the pubic symphysis, missing in the atlas, was added.',
              'Most colors follow photographs of living or just removed organs. We found none we could use for clitoris, vestibular bulbs and glands, bladder and levator ani, nor for the cut faces of rectum, disc and bone, so these colors are set by eye. Red for arteries and blue for veins is a code, as in most anatomy books.',
              'Drawn by rule, not from a photograph: the grain and the small vessels of the cut faces, the small vessels on uterus, bladder and peritoneum, the muscle bundles of the bladder, the spongy core of the bones, the folds in cervix, vagina and rectum, the windings of the artery, the net of veins, the fibers of the ligaments, the fimbriae, and how the peritoneum drapes from organ to organ.'],
    'note': {**halved('uterus', 'This one is 7.6 by 4.8 by 3.8 cm (3 by 1.9 by 1.5 in), cervix included and measured along its bend: close to the 7.3 by 4.3 by 3.2 cm found in women who have not given birth (M1), and a little smaller than the average above. The fibers and vessels in its cut wall are drawn by rule.'),
             **halved('uterine-lining', 'Here 1 cm (0.4 in) thick, front and back layer together, as scans find it in the second half of the cycle (M2). In life the two layers touch.'),
             **halved('cervix', 'About 2.5 cm (1 in) long here, a third of the whole uterus. The folds of its canal, laid like a palm leaf, are drawn by rule.'),
             **halved('vagina', 'The front wall is about 7 cm (2.8 in) long here and the back wall 9.8 cm (3.9 in): both near the averages above. In life the walls touch; here they stand about 1 mm apart, a little more at the opening. They are 3 mm (0.1 in) thick, as in an anatomy book of 1907 (M6). How high its folds stand is set by eye.'),
             **halved('peritoneum', 'In front it leaves the uterus 3 cm (1.2 in) above the front edge of the vagina, as three studies found (M10, M11, M12). The rectouterine pouch behind it is a shallow one, about 2 cm (0.8 in) down behind the vagina, as in an anatomy book of 1907 (M6) and close to the 1.3 cm of eight bodies (M13); its depth differs a lot from woman to woman. On its way there the peritoneum passes over the two uterosacral ligaments, which raise it into a fold on each side. How thick the peritoneum is drawn, up to 1 mm (0.04 in) at the cut, is set by eye, so that its line can be seen.'),
             **halved('bladder', 'Shown moderately full, with about 90 mL (3 fl oz) in it, much less than it can hold. Its shape is fitted to the space between pubic bones, uterus and vagina, and its colors are set by eye. The pubic symphysis lies rather flat in this woman, so the bladder stands a little higher behind it than in most anatomy plates. In life fat fills the wedge between the two.'),
             **halved('urethra', 'About 3.4 cm (1.3 in) long here, and 1.1 cm (0.4 in) wide, because the muscle around it is included, as on ultrasound (M5).'),
             **halved('rectum', 'Cut off at both ends: about 11 cm (4.4 in) of it show, and below its bend the first 2.8 cm (1.1 in) of the anal canal, whose two sphincters are only painted into its cut wall. Where its folds lie and how far they reach in is drawn by rule.'),
             **halved('pelvic-floor', 'Simplified to one sheet on each side with a thicker sling around the gap. The gap measures about 15 square cm (2.3 square in) here, more than the average above: urethra, vagina and anal canal leave no less room in this model. The wedge of firm tissue between vagina and anal canal, the perineal body, is shown with it, 2.3 cm (0.9 in) high as in eight bodies (M13). Its form is simplified.'),
             **halved('pelvis', 'These are the bones of the woman in the atlas, so her angles can differ from the averages above. Trimmed at the top and at the sides, and shown as if made of glass; only the cut faces look like bone. Their spongy core is drawn by rule.'),
             **halved('clitoris', 'Its place below the pubic bones is approximate, put together from several descriptions. The body is about 2.7 cm (1.1 in) long here, each crus about 5 cm (2 in). Its colors are set by eye: we found no photograph of the organ itself that we could use.'),
             **both('vestibular-bulbs', 'This is one of the two. How thin its front end is, is a guess, and its colors are set by eye.'),
             **both('vestibular-glands', 'This is one of the two. The width of its duct, a little over 1 mm, is a guess, and its color is set by eye.'), **both('clitoral-nerves', 'This is one of the two. Only its main stem is shown, without the branches.'),
             **both('fallopian-tube', 'About 11 cm (4.4 in) along its curve here. Its windings are drawn by rule.'),
             **both('fimbriae', 'Shown as broad lobes that hang together at their base. How many there are, how long and how curled, is drawn by rule after a plate of 1907 (M6). One of them reaches the ovary.'),
             **both('ovary', 'About 3.6 by 1.9 by 2 cm (1.4 by 0.7 by 0.8 in) here, 6 to 7 mL. Scans of women in their thirties find 6.1 mL on average (M3), so it is thicker than the textbook size above. Its place, 5 cm (2 in) from the midline, is our estimate: tube, ligament and ureter have to fit around it.'),
             **both('ovarian-ligament', 'About 2.5 cm (1 in) of it lie between uterus and ovary here.'),
             **both('broad-ligament', 'Shown clear, so that the vessels between its two layers can be seen. How it drapes from organ to organ is worked out from their places. Its thickness and the fine line along its edge are set by eye.'),
             **both('round-ligament', 'About 11 cm (4.2 in) long here. It ends where it enters the inguinal canal.'),
             **both('suspensory-ligament', 'Cut short at the brim of the pelvis. We found no measured size, so its width is set by eye. Clear like the broad ligament, so that its vessels show.'),
             **both('uterosacral-ligament', 'Shown as a flat band, about 5.5 cm (2.2 in) long, much less than the length above: beside the rectum it is cut off and shows a cut face. In life it goes on from there, mostly to the sacrospinous ligament. Its fibers are drawn by rule.'),
             **both('cardinal-ligament', 'In life this is loose tissue wrapped around the vessels. Here only two thin webs of it are shown, with a torn edge, so that artery, veins and ureter can be seen. They reach about 5 cm (2 in) to the side, since the side wall of the pelvis is no farther off in this model. Their shape and their fibers are drawn by rule.'),
             **both('uterine-artery', 'Cut short at the side of the pelvis. It crosses the ureter 2.1 cm (0.8 in) beside the cervix here. How many windings it has is drawn by rule.'),
             **both('uterine-veins', 'We found no measured width for these veins in healthy young women, so their size is a guess. The net is drawn by rule, and blue is a code.'),
             **both('ovarian-artery', 'Cut short at the brim of the pelvis. We found no measured width, so its size is a guess.'), **both('ovarian-vein', 'Cut short at the brim of the pelvis. Blue is a code.'),
             **both('female-ureters', 'Cut short above. It passes under the uterine artery 2.1 cm (0.8 in) beside the cervix here. Farther down, on its way to the bladder, it comes within 1.7 cm (0.7 in) of the cervix.')},
    'sources': [
        paper('M1', 'Normal uterine size in women of reproductive age in northern Islamic Republic of Iran (Eastern Mediterranean Health Journal, 2004, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/16212222/', ABSTRACT, 'S. Esmaelzadeh, N. Rezaei, M. HajiAhmadi; doi 10.26719/2004.10.3.437'),
        paper('M2', 'Ultrasonographic Assessment of Uterine and Ovarian Structural Changes during the Menstrual Cycle in Relation to Hormonal Variations (Journal of Pharmacy and Bioallied Sciences, 2025)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12244600/', 'CC BY-NC-SA; used for facts only, no text copied', 'S. Soni, A. Bansal, A. Srivastava, A. K. Srivastava; doi 10.4103/jpbs.jpbs_191_25; read through Europe PMC'),
        paper('M3', 'Ovarian volume related to age (Gynecologic Oncology, 2000, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/10831351/', ABSTRACT, 'E. J. Pavlik and others; doi 10.1006/gyno.2000.5783'),
        paper('M5', 'Three-dimensional ultrasound of the female urethra: comparing transvaginal and transrectal scanning (Ultrasound in Obstetrics and Gynecology, 2001, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/11380968/', ABSTRACT, 'W. H. Umek and others; doi 10.1046/j.1469-0705.2001.00416.x'),
        paper('M6', 'Human Anatomy, Including Structure and Development and Practical Considerations (1907), pages 1997 to 2026: tubes, lining and vagina', 'https://archive.org/details/humananatomyincl00pierrich', 'Public domain in the United States; used for facts and as a model for drawing', 'G. A. Piersol (ed.); J. B. Lippincott, Philadelphia'),
        paper('M7', "Variation of the uterine flexion angle before and after voiding in nulliparous women with anteverted uterus: FLEXIMIX study (BMC Women's Health, 2026)", 'https://pmc.ncbi.nlm.nih.gov/articles/PMC13761106/', 'CC BY; used for facts only, no text copied', 'B. Chiron, P. Aujoulat, L. Gergaud and others; doi 10.1186/s12905-026-04778-4; read through Europe PMC'),
        paper('M8', 'A standardised ultrasonic diagnosis and an accurate prevalence for the retroverted uterus in general gynaecology patients (Australian and New Zealand Journal of Obstetrics and Gynaecology, 2007, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/17627690/', ABSTRACT, 'B. T. Haylen, G. McNally, P. Ramsay and others; doi 10.1111/j.1479-828x.2007.00745.x'),
        paper('M9', 'Dynamic MRI of pelvic floor morphology in young, healthy Asian nulligravid women: an exploratory study across rest, Valsalva, and voluntary contraction (BMC Medical Imaging, 2026)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC13891239/', 'CC BY-NC-ND; used for facts only, no text copied', 'L. Li, D. Tian, Y. Zeng and others; doi 10.1186/s12880-026-02853-8; read through Europe PMC'),
        paper('M10', 'Anatomical Distance From the Cervicovaginal Junction to the Uterovesical Peritoneal Reflection (Female Pelvic Medicine and Reconstructive Surgery, 2021, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/33369967/', ABSTRACT, 'X. Liu, Z. Guo, B. Yu and others; doi 10.1097/spv.0000000000000878'),
        paper('M11', 'Evaluation of the distance from the anterior cervicovaginal junction to the anterior peritoneal reflection for anterior colpotomy during vaginal hysterectomy in Korean women (Medicine, 2021)', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8376323/', 'CC BY; used for facts only, no text copied', 'J. H. Lee, S. H. Chae, A. J. Lee and others; doi 10.1097/md.0000000000026941; read through Europe PMC'),
        paper('M12', 'Distance From Cervicovaginal Junction to Anterior Peritoneal Reflection Measured During Vaginal Hysterectomy (Obstetrics and Gynecology, 2016, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/27607872/', ABSTRACT, 'S. Balgobin, C. A. Hamid, K. S. Carrick and others; doi 10.1097/aog.0000000000001653'),
        paper('M13', 'Posterior Vaginal Compartment Anatomy: Implications for Surgical Repair (Female Pelvic Medicine and Reconstructive Surgery, 2020, abstract)', 'https://pubmed.ncbi.nlm.nih.gov/30865031/', ABSTRACT, 'P. A. Maldonado, K. S. Carrick, T. I. Montoya and others; doi 10.1097/spv.0000000000000707')],
    'chips': {
        'Uterus and vagina': {'parts': [f'{k}{t}' for k in ('uterus', 'uterine-lining', 'cervix', 'vagina', 'clitoris') for t in ('', '-left')] + [f'{s}-{k}' for s in ('left', 'right') for k in ('vestibular-bulbs', 'vestibular-glands', 'clitoral-nerves')], 'detail': 'And clitoris'},
        'Bladder and urethra': {'parts': [f'{k}{t}' for k in WATER for t in ('', '-left')] + ['left-female-ureters', 'right-female-ureters'], 'detail': 'Ureters'},
        'Tubes and ovaries': {'parts': [f'{s}-{k}' for s in ('left', 'right') for k in ('fallopian-tube', 'fimbriae', 'ovary')], 'detail': 'Egg cells'},
        'Ligaments and vessels': {'parts': [f'{s}-{k}' for s in ('left', 'right') for k in (*CORDS, 'uterine-artery', 'uterine-veins', 'ovarian-artery', 'ovarian-vein')] + ['peritoneum', 'peritoneum-left'], 'detail': 'Lining'},
        'Bowel and bones': {'parts': [f'{k}{t}' for k in ('rectum', 'pelvic-floor', 'pelvis') for t in ('', '-left')], 'detail': 'Pelvic floor'},
    },
}

# ------------------------------------------------------------------ where a point lies in its picture
MIDDLE = np.array([-4., -42, 156, 146])                                      # the cut in the middle, soft parts: from y, from z, wide, high
BONE = np.array([76., 14, 108, 122])                                         # sacrum and tail bone
middle_uv = lambda v: (v[:, 1:] - MIDDLE[:2]) / MIDDLE[2:]
bone_uv = lambda v: (v[:, 1:] - BONE[:2]) / BONE[2:]


def outer_uv(v, side):
    """The outside of the uterus, in its straight form: its back in the left half of the picture, its front in the right, each unrolled from its middle."""
    d = unit((v - [0, 0, OS + 38]) / [25, 20, 41])
    a = np.arccos((side * d[:, 1]).clip(-1, 1)) / (np.pi / 2) / 1.06
    q = d[:, [0, 2]] / np.linalg.norm(d[:, [0, 2]], axis=1, keepdims=True).clip(1e-9) * a.clip(0, 1)[:, None]
    return np.stack([(.25 if side > 0 else .75) + q[:, 0] * .25, .5 + q[:, 1] * .5], 1)


def bladder_uv(v, side):
    """The outside of the bladder, each half unrolled from its side: the left one in the left half of the picture."""
    d = unit((v - pose.BLADDER_MIDDLE) / pose.BLADDER_ROOM)
    a = np.arccos((side * d[:, 0]).clip(-1, 1)) / (np.pi / 2) / 1.06
    q = d[:, 1:] / np.linalg.norm(d[:, 1:], axis=1, keepdims=True).clip(1e-9) * a.clip(0, 1)[:, None]
    return np.stack([(.25 if side > 0 else .75) + q[:, 0] * .25, .5 + q[:, 1] * .5], 1)


def ovary_uv(v, side):
    """The skin of an ovary, one half beside the other: side 1 is its back."""
    d = unit(v / plan.HALF_OVARY)
    a = np.arccos((side * d[:, 1]).clip(-1, 1)) / (np.pi / 2) / 1.06
    q = d[:, [0, 2]] / np.linalg.norm(d[:, [0, 2]], axis=1, keepdims=True).clip(1e-9) * a.clip(0, 1)[:, None]
    return np.stack([(.25 if side > 0 else .75) + q[:, 0] * .25, .5 + q[:, 1] * .5], 1)


flip = lambda v: v[:, [1, 0, 2]]
knife = lambda p, q: .13 * noise(p, 0 * p, q, 13, 21) + .05 * noise(p, 0 * p, q, 5.5, 22)         # no cut face is quite flat


def parted(body, field, every, sheets=(knife, knife)):
    """A body parted in the middle: ((points, triangles, normals) of its own skin, the same of its cut face) of the left and of the right half.
    halves() parts into back and front: so sideways and front to back change places here, and change back."""
    out = []
    for half in halves((flip(body[0]), body[1][:, ::-1], flip(body[2])), lambda p: field(flip(p)), sheets[0], every, sheets[1]):
        out.append([])
        for v, f, n in half:
            w = flip(v)
            CORNERS.update(q.tobytes() for p, q in zip(v, w) if p.tobytes() in CORNERS)
            out[-1].append((w, f[:, ::-1], flip(n)))
    return out


def kept(v, f):
    """stays() as a small step in `second`, which leaves the color as it is: up at each corner, down at one neighbor of it. Only the two together make more than --tint."""
    return .065 * (stays(v, f) + 2)


def firm(v, f, second):
    """The same `second`, with a jump at every corner of a shared edge, so that thinning leaves it alone. The small steps of kept() do not do where the color itself runs the
    other way, nor where a corner has only corners round it: there slits opened between two pieces."""
    corner = np.array([c.tobytes() in CORNERS for c in v])
    t, fixed = np.array(second, float), np.zeros(len(v), bool)
    e = np.unique(np.concatenate([f[:, k] for k in ([0, 1], [1, 2], [2, 0], [1, 0], [2, 1], [0, 2])]), axis=0)
    e = e[corner[e[:, 0]]]

    def step(base, now):                                                     # a color stays between 0 and 1, and none stays none
        return min((q for q in (base - .125, base + .125) if base < 0 or 0 <= q <= max(1, base)), key=lambda q: abs(q - now))
    first = np.flatnonzero(np.diff(e[:, 0], prepend=-1))
    for a, near in zip(e[first, 0], np.split(e[:, 1], first[1:])):
        jumps, free = near[abs(t[near] - t[a]) > .121], near[~fixed[near]]
        if len(jumps):
            b = jumps[0]
        elif len(free):
            b = free[corner[free].argmin()]                                  # rather a neighbor that is no corner
            t[b] = step(t[a], t[b])
        elif not fixed[a]:
            b = near[0]
            t[a] = step(t[b], t[a])
        fixed[[a, b]] = True
    return t


def hem(v, f, n, strip, bare):
    """The cut edge of a half, made ready for thinning. It runs straight between its corners: with `bare` the points in between go, or they would stay behind in slivers that
    face sideways and get no light. With `strip` a strip goes on from it, across the hair's breadth between the two halves and up to the edge of the other one: without it one
    would look into the dark there. Any farther, or below that edge, and one of the two would shade the other. Gives back the mesh, for each point the point of the skin whose
    picture and colors it takes, and the steps of kept()."""
    e = np.concatenate([f[:, :2], f[:, 1:], f[:, [2, 0]]])
    key = lambda a, b: a.astype(np.int64) * len(v) + b
    e = e[~np.isin(key(*e.T), key(*e[:, ::-1].T)) & (abs(v[e, 0]) < .2).all(1)]
    after, quads, to = dict(e.tolist()), [], np.arange(len(v))
    starts = sorted(set(after) - set(after.values())) + sorted(after)
    for k in starts:
        path = [k]
        while path[-1] in after:
            path.append(after.pop(path[-1]))
        if len(path) < 2:                                                    # part of a path that is done
            continue
        path = np.array(path)
        corners = [i for i, q in enumerate(path) if i in (0, len(path) - 1) or v[q].tobytes() in CORNERS]
        quads += zip(path[corners[1:]], path[corners])
        run = np.append(0, np.cumsum(np.linalg.norm(np.diff(v[path], axis=0), axis=1)))
        to[path] = path[corners][abs(run[:, None] - run[corners]).argmin(1)]
    if bare:
        f = to[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    of, step = np.arange(len(v)), kept(v, f)
    if strip and quads:
        at, first = np.unique(np.array(quads), return_inverse=True)
        b, a = first.reshape(-1, 2).T
        b1, a1 = len(v) + b, len(v) + a
        f = np.concatenate([f, np.stack([at[b], at[a], a1], 1), np.stack([at[b], a1, b1], 1)])
        v, n, of = np.concatenate([v, v[at] + [2 * APART, 0, 0]]), np.concatenate([n, n[at]]), np.append(of, at)
        step = np.append(step, np.full(len(at), 2.))                         # the jump between its rows keeps thinning off it, and takes nothing from the color either
    return v, f, n, of, step


def rims(f):
    """The open edges of a surface, each as a line of its points, with the surface on the left."""
    e = np.concatenate([f[:, :2], f[:, 1:], f[:, [2, 0]]])
    key = lambda a, b: a.astype(np.int64) * (f.max() + 1) + b
    after, out = {}, []
    for a, b in e[~np.isin(key(*e.T), key(*e[:, ::-1].T))].tolist():
        after.setdefault(a, []).append(b)
    while after:
        ends = {b for q in after.values() for b in q}
        path = [next((a for a in after if a not in ends), next(iter(after)))]
        while path[-1] in after:
            q = after[path[-1]]
            path.append(q.pop())
            if not q:
                del after[path[-2]]
        out.append(np.array(path))
    return out


def islands_over(one, two, share=.02):
    """Two parts of a surface, after small islands of the first have gone over to the second."""
    v, f, n = one
    big = without_crumbs(v, f, n, share)
    kept = {q.tobytes() for q in big[0]}
    lost = np.array([v[a].tobytes() not in kept for a in f[:, 0]])
    w, g, m = two
    all_, first, at = np.unique(np.concatenate([w, v]), axis=0, return_index=True, return_inverse=True)
    f2 = at.ravel()[np.concatenate([g, f[lost] + len(w)])]
    used, back = np.unique(f2, return_inverse=True)
    return big, (all_[used], back.reshape(-1, 3), np.concatenate([m, n])[first][used])


def without_slivers(v, f, n, w):
    """A surface without its strips and teeth narrower than about twice w: only what lies within w of its broad parts stays, so its corners come out round."""
    e = np.unique(np.concatenate([f[:, :2], f[:, 1:], f[:, [2, 0]], f[:, [1, 0]], f[:, [2, 1]], f[:, [0, 2]]]), axis=0)
    a, b = e.T
    far = np.linalg.norm(v[a] - v[b], axis=1)

    def spread(d):                                                           # the way along the surface to where d is given
        for _ in range(16):
            np.minimum.at(d, a, d[b] + far)
        return d
    to_rim = np.full(len(v), 99.)
    to_rim[np.concatenate(rims(f))] = 0
    to_rim = spread(to_rim)
    across = (to_rim[a] < w) & (to_rim[b] >= w)
    to_core = np.where(to_rim >= w, 0, 99.)
    np.minimum.at(to_core, a[across], (far * (w - to_rim[a]) / (to_rim[b] - to_rim[a]).clip(1e-6))[across])
    return trim(v, f, n, 1.2 * w - spread(to_core))[:3]


def straight_end(q, box, p, r):
    """The distance from a tree of vessels, one of them cut off straight at the last of its points."""
    off = [a - b for a, b in zip(box.xyz, p[-1])]
    past = sum(a * b for a, b in zip(off, unit(p[-1] - p[-5])))
    return np.where(sum(a * a for a in off) < (3 * r + 1) ** 2, most(q, past, .25 * r), q)


def hollowed(body, p, r, step):
    """Such an end as a ring of wall round a hollow: the vessel without its flat end, the ring, and the inside of the hollow."""
    way = unit(p[-1] - p[-5])
    at = p[-1] - .8 * step * way                                             # a little before its end, where the grid has not rounded it yet
    body = split(body, np.where(np.linalg.norm(body[0] - at, axis=1) < 2.2 * r + .8, (at - body[0]) @ way, 9.))[0]
    edge = end_ring(body[0], at, way)[1]
    v, f, n = stump(edge, way, .62 * r)
    mouth, k = v[len(edge):], np.arange(len(edge))
    CORNERS.update(q.tobytes() for q in mouth)
    mid = mouth.mean(0)
    rows = np.stack([mouth + (mid - mouth) * a - way * r * b for a, b in ((0, 0), (.04, .7), (.12, 1.5), (.55, 1.9), (.98, 2.0))])
    f_ = np.concatenate([np.stack([a, b, c], 1) + i * len(k) for i in range(4) for a, b, c in ((k, np.roll(k, -1), k + len(k)), (np.roll(k, -1), np.roll(k, -1) + len(k), k + len(k)))])
    w = rows.reshape(-1, 3)
    inward = unit(np.concatenate([mid - mouth] * 3 + [mid - mouth + way * .6 * r] * 2))
    if np.einsum('ij,ij->', np.cross(w[f_[:, 1]] - w[f_[:, 0]], w[f_[:, 2]] - w[f_[:, 0]]), inward[f_[:, 0]]) < 0:
        f_ = f_[:, ::-1]
    return body, (v, f, n), (w, f_, inward)


def laid_flat(v, f):
    """Where each point of a sheet lies in the picture that is laid over it, in tiles of pose.TILE mm: one way of the picture runs from side to side of the
    body, the other across that, both as true to size as the bends of the sheet allow. Least squares over all triangles, solved step by step."""
    a, b, c = (v[f[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    twice = np.linalg.norm(n, axis=1).clip(1e-9)
    n = n / twice[:, None]
    g = np.stack([np.cross(n, c - b), np.cross(n, a - c), np.cross(n, b - a)], 1) / twice[:, None, None]       # how each corner's value tilts its triangle
    side = [1., 0, 0] - n[:, :1] * n
    level = np.linalg.norm(side, axis=1)                                     # 0 where the sheet faces sideways: there it has no say
    side = side / level.clip(1e-6)[:, None]
    want = np.stack([side, np.cross(n, side)], -1)
    w = twice * (.03 + level ** 2)
    gather = lambda q: np.stack([np.bincount(f.ravel(), q[..., k].ravel(), minlength=len(v)) for k in (0, 1)], 1)
    apply = lambda x: gather(np.einsum('tij,tjk->tik', g, np.einsum('tij,tik->tjk', g, x[f]) * w[:, None, None]))
    x = v[:, :2] * 1.
    scale = np.bincount(f.ravel(), ((g ** 2).sum(-1) * w[:, None]).ravel(), minlength=len(v)).clip(1e-9)[:, None]
    r = gather(np.einsum('tij,tjk->tik', g, want) * w[:, None, None]) - apply(x)
    d = q = r / scale
    size = first = (r * q).sum(0)
    for _ in range(1500):
        k = apply(d)
        step = size / (d * k).sum(0).clip(1e-12)
        x, r = x + step * d, r - step * k
        q = r / scale
        size, last = (r * q).sum(0), size
        if (size < 1e-7 * first).all():
            break
        d = q + size / last * d
    return x / pose.TILE


def evened(one, two, times, box, field):
    """Two neighboring parts of a surface with smooth edges: every point of an edge slides toward the middle between its neighbors there, what lies close
    behind makes room, all of it on the surface, and an edge that both share moves as one."""
    edges = [rims(f) for _, f, _ in (one, two)]
    shared = set.intersection(*({q.tobytes() for p in paths for q in v[p]} for (v, _, _), paths in zip((one, two), edges)))
    out, goal = [], {}
    for (v, f, n), paths in zip((one, two), edges):
        start, me, n = v.copy(), np.arange(len(v)), n.copy()
        e = np.unique(np.concatenate([f[:, :2], f[:, 1:], f[:, [2, 0]], f[:, [1, 0]], f[:, [2, 1]], f[:, [0, 2]]]), axis=0)
        near = lambda a: np.bincount(e[:, 0], a[e[:, 1]], minlength=len(v))
        before, after = me.copy(), me.copy()
        for p in paths:
            after[p[:-1]], before[p[1:]] = p[1:], p[:-1]
        rim = np.isin(me, np.concatenate(paths))
        free_end, close = rim & ((before == me) | (after == me)), rim.astype(float)
        for _ in range(4):
            close = np.maximum(close, near(close) > 0)
        led = np.array([i for i in np.flatnonzero(rim) if start[i].tobytes() in goal], int)
        to = np.array([goal[start[i].tobytes()] for i in led]).reshape(-1, 3)
        count = near(np.ones(len(v))).clip(1)
        for k in range(times):
            way = .5 * (np.stack([near(c) for c in v.T], 1) / count[:, None] - v) * close[:, None]
            way[rim] = .5 * ((v[before] + v[after]) / 2 - v)[rim]
            way[free_end] = 0
            v = v + way - np.einsum('ij,ij->i', way, n)[:, None] * n
            v[led] = start[led] + (to - start[led]) * (k + 1) / times
            moved = close > 0                                                # back onto the surface, which bends sharply in places
            n[moved] = box.slope(field, v[moved])
            v[moved] -= box.at(field, v[moved])[:, None] * n[moved]
        v[led] = to
        goal.update((start[i].tobytes(), v[i]) for i in np.flatnonzero(rim))
        CORNERS.update(v[i].tobytes() for p in paths for i in p[::3] if start[i].tobytes() in shared)
        out.append((v, f, n))
    return out


def make(add):
    from arrays import meshes, weld
    from shapes import along, grid, layer, normals as meshed, solid, tube
    t0 = time.time()
    say = lambda *a: print(f'PELVIS {time.time() - t0:5.1f} s', *a, flush=True)
    volume = lambda q, b: round(float((q < 0).sum()) * b.step ** 3 / 1000, 1)

    def put(key, name, group, tissue, v, f, n=None, way=None, uv=None, second=None, fibre=None, aside=0):
        if n is not None:                                                    # light and tapping both go wrong where a triangle faces one way and its light the other
            c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            against, area = (np.linalg.norm(c[m], axis=1).sum() / 2 for m in (np.einsum('ij,ij->i', c, n[f].sum(1)) < 0, slice(None)))
            if against > max(5, .02 * area):
                say(f'  !! {key} ({tissue}): {against:.0f} of {area:.0f} mm2 face against their light')
        if second is None or not np.any(second):
            second = kept(v, f) - 2                                          # below 0 there is no second color
        second = firm(v, f, second)
        if aside:
            v = v + np.outer(np.exp(-(v[:, 0] / 3) ** 2), [aside, 0, 0])
        if way is not None:
            n, fibre = (None if q is None else way.turn(v, q) for q in (n, fibre))
            v = way.bend(v)
        add(key, name, group, tissue, to_body(v), f, second, fibre, uv(v) if callable(uv) else uv, n)

    word = {1: 'Left', -1: 'Right'}
    mine = lambda side, group: LEFT if side > 0 else group                   # all that lies on the left goes with the left half

    def lay(side, key, name, group, tissue, *mesh, across=False, **more):
        """A piece of an organ in the middle: its left half is a part of its own. A cut face that lies across the middle is hemmed like a skin."""
        if across or tissue in SKINS + GLASS:
            v, f, n, of, step = hem(*mesh, strip=side < 0, bare=across or tissue in SKINS)
            more = {k: q[of] if isinstance(q, np.ndarray) and len(q) == len(mesh[0]) else q for k, q in more.items() if q is not None}
            more['second'] = more['second'] + step if 'second' in more else -2 - np.where(step == 2, 2, -step)
            mesh = v, f, n
        put(key + ('-left' if side > 0 else ''), name + (', left half' if side > 0 else ', right half'), mine(side, group), tissue, *mesh, **more, aside=side * APART)

    def pair(side, name, tissue, *mesh, key=None, **more):
        """A piece of a part that there is one of on each side."""
        put(f'{word[side].lower()}-{key or name.lower().replace(" ", "-")}', f'{word[side]} {name[0].lower() + name[1:]}', mine(side, SIDES), tissue, *mesh, **more)
    held = lambda q, pale: pale + kept(*q[:2])                               # the corners of its edges stay
    at_plane = {}                                                            # every field in the middle plane, for the pictures of the cut
    py, pz = np.meshgrid(MIDDLE[0] + np.arange(int(MIDDLE[2] / .25)) * .25, MIDDLE[1] + np.arange(int(MIDDLE[3] / .25)) * .25, indexing='ij')
    plane = np.stack([0 * py, py, pz], -1)

    def keep(name, box, a, p=None):
        at_plane[name] = box.at(a, plane if p is None else p).astype(np.float32)

    # ================================================================ the bones: one shell, with a cut face in the middle, and the disc between the pubic bones
    pbox = Box((-164, -8, -56), (164, 190, 170), 1.2 * ROUGH)
    shells, solid_ = np.full(pbox.shape, 9., np.float32), {}
    for ob, v, f in meshes(glob.glob(f'{ROOT}/research/body/atlas/pelvis-female/*.glb')[0]):
        kind = next((k for k in ('ilium', 'ischium', 'pubis', 'sacrum', 'coccyx') if k in ob.name), None)
        if 'spongy' in ob.name or not kind:
            continue
        v, f = weld(v, f)
        one = distance(v * 1000 - [MIDLINE, 0, 0], f, pbox, 9, 9)
        if kind in ('sacrum', 'coccyx'):                                     # these two are solid in the atlas, with the canal of the nerves open behind the sacrum
            solid_[kind] = one
        else:
            shells = np.minimum(shells, abs(one))
    seal = .95 * pbox.step                                                   # the hip bones are hollow shells there: closed up to so much, filled, and taken back by as much
    q = np.where(beyond(shells < seal) | (shells < seal), shells - seal, -1)
    bones = np.minimum(measured(q, pbox, 9, 9) + seal, least(solid_['sacrum'], solid_['coccyx'], 5))      # the thin joint above the tail bone is closed
    for k in (0, 1, 2) * (2 if ROUGH < 2 else 1):
        bones = (np.roll(bones, 1, k) + 2 * bones + np.roll(bones, -1, k)) / 4
    bone_at = lambda p: pbox.at(bones, p)
    disc = lambda y, z: np.max([pbox.at(bones, np.stack([0 * y + x, y, z], -1)) for x in (-5., 5.)], 0) + .3           # the outline of both bones beside their joint
    dbox = Box((-5, 6, -30), (5, 62, 14), .5 * ROUGH)
    gx, gy, gz = dbox.xyz
    joint = most(disc(*np.broadcast_arrays(gy, gz)), abs(gx) - 1.95, 1.0)
    keep('disc', dbox, np.broadcast_to(joint, dbox.shape))
    gx, gy, gz = pbox.xyz
    shell = np.where(gy < 66, most(bones, 2.1 - abs(gx), .8), bones)         # the atlas's pubic bones overlap by 2 mm; here they stop 2 mm from the midline
    shell = most(shell, ((np.sqrt((gx / 100) ** 2 + (np.maximum(gz - 20, 0) / 112) ** 2) - 1) * 100).astype(np.float32), 2.5)           # trimmed to the ring round the organs, with rounded ends
    for (own, face), side in zip(parted(without_crumbs(*pbox.surface(shell), share=.004), lambda p: pbox.at(shell, p), 1.6 * ROUGH), (1, -1)):
        lay(side, 'pelvis', 'Pelvis', NEAR, 'glass bone', *own)
        lay(side, 'pelvis', 'Pelvis', NEAR, 'bone cut', *face, uv=bone_uv)
    for (own, face), side in zip(parted(dbox.surface(joint), lambda p: dbox.at(joint, p), 1.2 * ROUGH), (1, -1)):
        lay(side, 'pelvis', 'Pelvis', NEAR, 'glass disc', *own)
        lay(side, 'pelvis', 'Pelvis', NEAR, 'disc cut', *face, uv=middle_uv)
    by, bz = np.meshgrid(BONE[0] + np.arange(int(BONE[2] / .25)) * .25, BONE[1] + np.arange(int(BONE[3] / .25)) * .25, indexing='ij')
    for name, field in (('bone', shell), ('sacrum', solid_['sacrum']), ('coccyx', solid_['coccyx'])):
        keep(name, pbox, field, np.stack([0 * by, by, bz], -1))
    say('bones done')

    # ================================================================ uterus and neck: one body, in its straight form (walls.py), bent by LIFE
    box = Box((-36, -23, OS - 4), (36, 25, OS + 78), .5 * ROUGH)
    u, n, s = box.xyz
    depth = distance(*solid(walls.pear()), box, 8, 26) + walls.dents(u, n, s) + (.15 * noise(u, n, s, 8.5, 14) + .05 * noise(u, n, s, 3.6, 15)) * smooth(s, NECK_TOP, NECK_TOP + 12)       # by eye: living walls are not as even as a ball
    flesh, tubes, START, stubs = depth, {side: pose.tube_way(side) for side in (1, -1)}, 9., {}
    for side, way in tubes.items():                                          # out of each corner grows a root that narrows, until the tube goes on from it
        p = LIFE.straight(way.bend(np.array([[0, 0, l] for l in (-7., -3, 0, 3, 6, START, START + .5, 14)])))
        flesh = least(flesh, chain(u, n, s, [(*q, r) for q, r in zip(p, (2.8, 3.0, 2.9, 2.45, 2.0, 1.78, 1.78, 1.78))], 1.0, .3), 5)
        stubs['tube', side] = p[5], unit(p[6] - p[5])
    for side in (1, -1):                                                     # so do the ligaments: each goes on from a root of the wall
        for key, cord in (('round', pose.round_ligament), ('own', pose.ovarian_ligament)):
            c = curve(cord(side), 240)
            p = LIFE.straight(c[:, :3])
            k = int(np.argmax(box.at(depth, p) > 5))                         # 5 mm out of the wall it ends
            flesh = least(flesh, chain(u, n, s, [(*q, .92 * r) for q, r in zip(p[:k + 1:4], c[::4, 3])] + [(*(p[k] + unit(p[k + 3] - p[k - 3]) * 4), .92 * c[k, 3])], 1.0, .3), 5)
            stubs[key, side] = p[k], unit(p[k + 3] - p[k - 3])
    beyond_ = lambda q, d: np.where((np.linalg.norm(q - np.outer(q @ d, d), axis=1) < 5) & (q @ d < 9), q @ d, -9)
    past = lambda p: np.max([beyond_(p - e, d) for e, d in stubs.values()], 0)       # beyond the end of a root, and no farther to its sides than the root is wide
    flesh = most(flesh, -chain(u, n, s, [(0, 0, OS - 3, 2.6), (0, 0, OS - .3, 1.9), (0, 0, OS + 1.6, 1.0)]), 1.2)
    border = lambda p: p[:, 2] - NECK_TOP                                    # neck from body
    thin = lambda s: .22 + .78 * smooth(s, NECK_TOP, NECK_TOP + 11)          # toward the neck the lining thins out, by eye; paint.py does the same
    pad = most(walls.lining(u, n, s) + 5 * (1 - thin(s)), NECK_TOP - s, .4)

    def hollow(n, s):
        """How deep the canal of the neck lies in each half of the cut."""
        c = walls.canal(s)
        return np.sqrt(np.clip(1 - (n / c) ** 2, 0, 1)) * .55 * c * smooth(-s, -(NECK_TOP + 3), -(NECK_TOP - 2))
    say('uterus with neck, cm3', volume(flesh, box), '; lining', volume(pad, box))

    cushion, body = box.surface(pad), box.surface(flesh)
    body = split(body, -past(body[0]))[0]
    rings, faces = {}, {}
    for key, (at, way) in stubs.items():                                     # each root ends in a ring, on which tube or ligament goes on
        i, ring_ = end_ring(body[0], at, way)
        rings[key], body = LIFE.bend(ring_), lifted(*body, i, .012 * way)
        faces[key] = ring_, way, .5 if key[0] == 'tube' else .01             # taken off, tubes and cords leave a cut face behind, and show one
    sheets = [lambda n, s, k=k: knife(n, s) + k * hollow(n, s) for k in (1, -1)]
    for (own, face), side in zip(parted(body, lambda p: np.maximum(box.at(flesh, p), past(p)), .75 * ROUGH, sheets), (1, -1)):
        above, below = split(face, border(face[0]))
        soft, rest = split(above, 5 * thin(above[0][:, 2]) - abs(above[0][:, 1]) - 5 * (1 - np.sqrt(np.clip(1 - np.clip((above[0][:, 2] - OS - 57) / 5.5, 0, 1) ** 2, 0, 1))))
        for key, name, skin, piece in zip(('uterus', 'cervix'), ('Uterus', 'Cervix'), split(own, border(own[0])), (rest, below)):
            for part, k in zip(split(skin, skin[0][:, 1]), (1, -1)):         # its picture is one half beside the other, back and front
                lay(side, key, name, STAY, 'outside', *part, way=LIFE, uv=outer_uv(part[0], k))
            lay(side, key, name, STAY, 'cut', *piece, way=LIFE, uv=middle_uv)
        lay(side, 'uterine-lining', 'Uterine lining', STAY, 'lining', *soft, way=LIFE, uv=middle_uv)
        back = trim(*cushion, side * cushion[0][:, 0])[:3]
        lay(side, 'uterine-lining', 'Uterine lining', STAY, 'lining', *back, way=LIFE, uv=middle_uv)
        for (key, which), face_ in faces.items():
            if which == side:
                lay(side, 'uterus', 'Uterus', STAY, 'tube cut', *stump(*face_), way=LIFE)
    ln, ls = (q for q in flat(LIFE, py, pz))
    keep('uterus', box, flesh, np.stack([0 * ln, ln, ls], -1))
    at_plane['uterus'] += np.maximum(np.maximum(OS - 4 - ls, ls - OS - 78), 0) + np.maximum(abs(ln) - 23, 0)
    at_plane['n'], at_plane['s'] = ln, ls
    say('uterus done')

    def neck_at(x, y, z):
        """How far points are from uterus and neck."""
        n, s = (q.astype(np.float32) for q in flat(LIFE, y, z))
        x, n, s = np.broadcast_arrays(x, n, s)
        out = np.empty(x.shape, np.float32)
        for i in range(0, len(x), 12):
            p = np.stack([x[i:i + 12], n[i:i + 12], s[i:i + 12]], -1)
            out[i:i + 12] = box.at(flesh, p) + np.linalg.norm(p - np.clip(p, box.low, box.low + (np.array(box.shape) - 1) * box.step), axis=-1)
        return out

    # ================================================================ vagina: a slit whose walls touch, which takes the neck in through its front wall
    vbox = Box((-36, 48, -33), (36, 124, 62), .4 * ROUGH)
    x, y, z = vbox.xyz
    mouth = LIFE.bend(np.array([[0, 0, OS + .6]]))[0]
    neck = np.minimum(neck_at(x, y, z), np.sqrt(x ** 2 + (y - mouth[1]) ** 2 + (z - mouth[2]) ** 2) - 2.5).astype(np.float32)          # the small pit of its opening counts as neck
    n, s = (q.astype(np.float32) for q in flat(pose.VAGINA, y, z))
    a = abs(x)
    half = np.interp(s, *pose.VAGINA_WIDE.T) / 2 * np.sqrt(1.03 - ((s - pose.VAGINA.long + 19) / 19).clip(0, 1) ** 2)             # its upper end is round, seen from in front
    n = n + 5.0 * smooth(s, 46, 66) * (a / 22) ** 2                          # beside the neck it curves forward, round it
    up = smooth(s, 26, 60)                                                   # across, an H: its arms long and curved outward below, short toward the top
    arm, bow = 5.0 - 2.6 * up, 2.0 - 1.4 * up + .45 * noise(0 * s, n, s, 4.5, 54) * (1 - up)
    w = (n / arm).clip(-1.25, 1.25)
    thin_ = (.55 + .5 * up) * (1 - .45 * w.clip(-1, 1) ** 2 * (1 - up))
    arms = np.sqrt(((a - half + thin_ + bow * (1 - w ** 2)) / np.sqrt(1 + (2 * bow * w / arm) ** 2)) ** 2 + np.maximum(abs(n) - arm, 0) ** 2) - thin_
    fold = pose.folds(x, s).astype(np.float32)                               # where one wall stands forward the other gives way, so that the slit between them wanders
    slope = np.sqrt(1 + sum(q * q for q in np.gradient(fold, vbox.step)))
    bar = np.maximum(abs(n - fold) / slope - .42 - .5 * (1 - smooth(s, -.5, 6)) ** 2, a - half + thin_ + bow)
    slit = least(bar, arms, 1.2)
    slit = np.maximum(slit, s - pose.VAGINA.long + 1)
    low, high = pose.VAULTS
    d = unit(high - low)
    roof = (z - low[1]) * d[0] - (y - low[0]) * d[1] + .035 * np.maximum(a - 12, 0) ** 2
    space = most(least(slit, neck - 1.1, 3), roof, 1.5).astype(np.float32)
    coat_of = lambda q: measured(q - 6, vbox, 3, 12) + 6                     # its outside is smooth: no crease between the vault and the edges that is narrower than 6 mm
    round_it = measured(space, vbox, 14, 9) - walls.WALL
    whole = coat_of(round_it)
    say('vagina, cm3 inside', volume(np.maximum(space, -neck), vbox))

    # ================================================================ bladder and urethra: one body with one hollow
    ubox = Box((-47, 12, -33), (47, 88, 58), .5 * ROUGH)
    x, y, z = ubox.xyz
    c = curve(pose.BLADDER + pose.BLADDER[:1], 600)[:-1]
    mid = c.mean(0)
    turn, far = np.arctan2(*(c - mid).T[::-1]), np.linalg.norm(c - mid, axis=1)
    i = np.argsort(turn)
    share = np.hypot(y - mid[0], z - mid[1]) / np.interp(np.arctan2(z - mid[1], y - mid[0]), turn[i], far[i], period=2 * np.pi)       # how far out from its middle toward its outline: rounded to the sides like a cushion
    bag = measured((np.sqrt((x / pose.BLADDER_WIDE) ** 2 + share ** 2) - 1).astype(np.float32), ubox, 9, 30)
    at = np.stack(np.broadcast_arrays(x, y, z), -1).astype(np.float32)
    bone = np.concatenate([bone_at(q) for q in np.array_split(at, 24)]).astype(np.float32)
    bag = most(bag, 2.6 - bone, 7)                                           # behind the bones, not on them, and dented by them only softly
    bag = most(bag, 3.4 - neck_at(x, y, z), 5)                               # the uterus lies on it and dents it
    by_vagina = np.concatenate([vbox.at(whole, q) + np.linalg.norm(q - np.clip(q, vbox.low, vbox.low + (np.array(vbox.shape) - 1) * vbox.step), axis=-1) for q in np.array_split(at, 24)]).astype(np.float32)
    bag = most(bag, .5 - by_vagina, 3)
    bag = measured(bag, ubox, 9, 12)
    pipe = curve(pose.URETHRA, 60)
    back_ = flat(pose.VAGINA, y, z)[0].astype(np.float32)
    pipe = most(branches([(pipe, np.full(60, 5.5), None, 1.)], ubox, 1), back_ + 3.2, 1.5)       # its back is one with the front wall of the vagina
    water = least(bag, pipe, 5)
    water = most(water, -27.2 - z, .4 + 2.0 * smooth(back_, -4.5, -9))       # below, both end in one rim, rounded all round but not between the two
    low = 1 - smooth(z, -28, -20)                                            # its hollow lies closed: a slit from side to side, below from front to back
    wide, deep = 2.4 - 1.7 * low, .75 + 1.95 * low
    dy = y - np.interp(z, *pose.URETHRA[::-1, 2:0:-1].T)
    k = np.sqrt((x / wide) ** 2 + (dy / deep) ** 2)
    canal = k * (k - 1) / np.sqrt((x / wide ** 2) ** 2 + (dy / deep ** 2) ** 2).clip(.05) + .22 * low * np.cos(9 * dy / deep)
    canal = np.maximum(canal, z - 14)
    bore = least(bag + 3.0 + .30 * noise(x, y, z, 7, 71) + .18 * noise(x, y, z, 2.8, 72), canal, 4)
    wall_ = most(water, -bore, .3 + .9 * (1 - smooth(z, -27, -22)))
    say('bladder, cm3 inside', volume(bag + 3.0, ubox), 'with its wall', volume(bag, ubox))
    foot = lambda p: ubox.at(pipe - bag, p)                                  # bladder and urethra part in the crease between the two
    for (own, face), side in zip(parted(ubox.surface(wall_), lambda p: ubox.at(wall_, p), .8 * ROUGH), (1, -1)):
        rim_, own = split(own, -25.6 - own[0][:, 2] + .3 * noise(*own[0].T, 3, 76))
        lay(side, 'urethra', 'Urethra', NEAR, 'vagina lining', *rim_)
        wet, coat = split(own, -ubox.at(water, own[0]) - ubox.at(bore, own[0]))     # inside or outside: whichever is nearer, however thin the wall between
        for key, name, tissue, piece in (('bladder', 'Bladder', 'bladder lining', split(wet, foot(wet[0]))[0]), ('urethra', 'Urethra', 'bladder lining', split(wet, foot(wet[0]))[1]),
                                         ('bladder', 'Bladder', 'bladder wall', split(coat, foot(coat[0]))[0]), ('urethra', 'Urethra', 'urethra', split(coat, foot(coat[0]))[1])):
            lay(side, key, name, NEAR, tissue, *piece, **(dict(uv=bladder_uv(piece[0], side)) if tissue == 'bladder wall' else {}))
        for key, name, piece in zip(('bladder', 'urethra'), ('Bladder', 'Urethra'), split(face, foot(face[0]))):
            lay(side, key, name, NEAR, 'cut', *piece, uv=middle_uv)
    for name, q in (('water', water), ('bore', bore), ('foot', pipe - bag)):
        keep(name, ubox, q)
        at_plane[name] += np.linalg.norm(plane - np.clip(plane, ubox.low, ubox.low + (np.array(ubox.shape) - 1) * ubox.step), axis=-1)
    # ---- the wall of the vagina, now that the urethra is there
    at = np.stack(np.broadcast_arrays(*vbox.xyz), -1).astype(np.float32)
    ahead = np.concatenate([ubox.at(water, q) + np.linalg.norm(q - np.clip(q, ubox.low, ubox.low + (np.array(ubox.shape) - 1) * ubox.step), axis=-1) for q in np.array_split(at, 24)]).astype(np.float32)
    beside_it = measured(branches([(curve(pose.URETHRA[1:], 60), np.full(60, 5.0), None, 1.)], vbox, 1), vbox, 14, 9)
    from_rim = flat(pose.VAGINA, *vbox.xyz[1:])[1].astype(np.float32)
    uneven = noise(*vbox.xyz, 4.5, 29) * smooth(ahead, 1, 5) * (1 - smooth(from_rim, 4, 14))
    whole = most(coat_of(np.minimum(round_it, beside_it)) + .35 * uneven, -from_rim - .55 * uneven, .4 + 2.6 * smooth(ahead, .3, 4.5))       # the urethra lies bedded in its front wall; it ends below in a clean rounded rim
    wall = most(most(most(whole, -space, .3 + 1.5 * (1 - smooth(from_rim, 1, 6))), -(neck + .4), .1), .1 - .3 * (1 - smooth(from_rim, 2, 8)) - ahead, .2)       # at the rim no seam opens between the two
    for (own, face), side in zip(parted(vbox.surface(wall), lambda p: vbox.at(wall, p), .8 * ROUGH), (1, -1)):
        wet, coat = split(own, np.maximum(1.0 - np.minimum(vbox.at(space, own[0]), 9), 1.4 - flat(pose.VAGINA, *own[0][:, 1:].T)[1] + .3 * noise(*own[0].T, 3, 76)))
        lay(side, 'vagina', 'Vagina', STAY, 'vagina lining', *wet)
        lay(side, 'vagina', 'Vagina', STAY, 'vagina', *coat, fibre=pose.VAGINA.turn(pose.VAGINA.straight(coat[0]), np.tile([0., 0, 1], (len(coat[0]), 1))), second=.45 + .10 * noise(*(coat[0] / [1, 1, 3]).T, 6, 16))
        lay(side, 'vagina', 'Vagina', STAY, 'cut', *face, uv=middle_uv)
    for name, q in (('vagina', whole), ('space', space)):
        keep(name, vbox, q)
        at_plane[name] += np.linalg.norm(plane - np.clip(plane, vbox.low, vbox.low + (np.array(vbox.shape) - 1) * vbox.step), axis=-1)
    say('vagina, bladder, urethra done')

    # ================================================================ rectum: from the anal canal up along the sacrum, inside it three folds that reach in from the sides
    way = pose.RECTUM
    rb = Box((-21, -20, -3), (21, 20, way.long + 3), .6 * ROUGH)
    a, b, l = rb.xyz
    R = np.interp(l, [0, 10, 16, 21, pose.BEND, 40, 60, 92, 122, way.long], [10.4, 10.6, 9.9, 9.2, 10.2, 13, 15.4, 16, 15, 13.6])       # the anal canal with both its ring muscles
    lean = 2.2 * np.sin((l - 30) / 14.5) * smooth(l, 28, 50)
    ahead_ = 7.5 * smooth(l, 21, 31) * smooth(-l, -60, -46) * smooth(-b, -2, 8)       # above the bend its front wall bulges forward, up to the vagina
    q = np.sqrt((a - lean) ** 2 + (b / .88) ** 2) - R - ahead_ + .8 * noise(a, b, l, 11, 18) * smooth(l, 20, 40)
    body_at = way.bend(np.stack(np.broadcast_arrays(0 * b, b, l), -1)[0].reshape(-1, 3)).reshape(1, len(rb.y), len(rb.z), 3)
    ahead = np.stack(np.broadcast_arrays(a, body_at[..., 1], body_at[..., 2]), -1)
    near = np.minimum(vbox.at(whole, ahead) + np.linalg.norm(ahead - np.clip(ahead, vbox.low, vbox.low + (np.array(vbox.shape) - 1) * vbox.step), axis=-1), neck_at(a, body_at[..., 1], body_at[..., 2]))
    say('rectum pressed by', round(float((2.6 - near)[q < 0].max()), 1))
    q = measured(most(q, 2.6 + 1.6 * smooth(body_at[..., 2], 21, 27) - near, 5), rb, 9, 20)       # a little more room where the back pouch lies between
    r_, turn = np.hypot(a - lean, b), np.arctan2(b, a - lean)                 # the anal canal is closed: its lining lies in folds round a slit with three arms
    star = .30 + 3.0 * (.5 + .5 * np.cos(3 * turn + .4 * noise(0 * l, 0 * l, l, 7, 74))) ** 4 + .5 * (.5 + .5 * np.cos(9 * turn + .9)) ** 2
    inner = np.maximum(q + 3.0 + .3 * noise(a, b, l, 4, 73), (r_ - star) / 1.6 - np.interp(l, [0, 20, 30, 46], [0, 0, 3.4, 30]))
    for at_, side in ((66, 1), (88, -1), (110, 1)):                          # each fold a crescent: broad where it springs from the wall, with a rounded free edge
        reach = np.hypot(a - lean + side * .56 * R, b / .88) - 1.04 * R      # how far behind its free edge
        off = l - at_ - 1.6 * np.sin(b / 7) - .8 * noise(a, b, 0 * l, 9, 75 + at_)
        inner = most(inner, 1.5 + .34 * np.maximum(reach - 1.5, 0) - np.hypot(np.minimum(reach - 1.5, 0), off), 3.0)
    bowel = most(q, -inner, .4)
    ends = np.maximum(-l, l - way.long)
    bowel = np.where(l < 40, most(bowel, ends, 1.6), most(bowel, ends, .4))
    for (own, face), side in zip(parted(rb.surface(bowel), lambda p: rb.at(bowel, p), .9 * ROUGH), (1, -1)):
        cut_off, own = split(own, np.maximum(-own[0][:, 2], own[0][:, 2] - way.long) - np.maximum(rb.at(q, own[0]), -rb.at(inner, own[0])))
        lay(side, 'rectum', 'Rectum', NEAR, 'cut', *cut_off, across=True, way=way, uv=middle_uv(np.where(cut_off[0][:, 2:] < 40, [0, *pose.LOW_END], [0, *pose.HIGH_END]) + cut_off[0][:, [2, 0, 1]] * [0, 1, 1]))      # across, both ends show the layers of its wall
        wet, coat = split(own, .35 - rb.at(inner, own[0]))
        lay(side, 'rectum', 'Rectum', NEAR, 'bowel lining', *wet, way=way)
        lay(side, 'rectum', 'Rectum', NEAR, 'bowel wall', *coat, way=way, fibre=np.tile([0., 0, 1], (len(coat[0]), 1)), second=np.clip(.35 + .45 * noise(*(coat[0] / [1, 1, 2.5]).T, 7, 19), 0, 1))
        lay(side, 'rectum', 'Rectum', NEAR, 'cut', *face, way=way, uv=middle_uv)
    rn, rl = flat(way, py, pz)
    for name, k in (('bowel', most(q, ends, .4)), ('gut', inner)):
        keep(name, rb, k, np.stack([0 * rn, rn, rl], -1))
        at_plane[name] += np.maximum(np.maximum(-3 - rl, rl - way.long - 3), 0) + np.maximum(abs(rn) - 20, 0)
    ea, eb = np.meshgrid(np.arange(-68, 69) * .25, np.arange(-68, 69) * .25, indexing='ij')
    for name, k in (('bowel', q), ('gut', inner)):
        for end, l_ in (('low', .4), ('high', way.long - .4)):
            keep(f'{end} {name}', rb, k, np.stack([ea, eb, 0 * ea + l_], -1))
    say('rectum done')

    # ================================================================ how far everything is from the organs in the middle, on a coarse map, for what must not run into them
    lift = lambda b, a, p: b.at(a, p) + np.linalg.norm(p - np.clip(p, b.low, b.low + (np.array(b.shape) - 1) * b.step), axis=-1)
    room = Box((-68, -10, -46), (68, 152, 112), 1.0)
    x, y, z = room.xyz
    at = np.stack(np.broadcast_arrays(x, y, z), -1).astype(np.float32)
    each = lambda b, a, p: np.concatenate([lift(b, a, q) for q in np.array_split(p, 24)]).astype(np.float32)
    n, l = flat(pose.RECTUM, y, z)
    womb, sheath, bag_, tail_ = neck_at(x, y, z), each(vbox, whole, at), each(ubox, water, at), each(rb, most(q, ends, .4), np.stack(np.broadcast_arrays(x, n, l), -1).astype(np.float32))
    organ = np.minimum(np.minimum(womb, sheath), np.minimum(bag_, tail_))
    clear_of = lambda p: lift(room, organ, p)
    say('map done')
    # ---- the perineal body: the wedge of firm tissue between vagina and anal canal, 23 high, simplified
    kb = Box((-14, 62, -31), (14, 106, 2), .5 * ROUGH)
    x, y, z = kb.xyz
    p = np.stack(np.broadcast_arrays(x, y, z), -1).astype(np.float32)
    n, l = flat(pose.RECTUM, y, z)
    by_bowel = each(rb, most(q, ends, .4), np.stack(np.broadcast_arrays(x, n, l), -1).astype(np.float32))
    knot = most(most(.12 - each(vbox, whole, p), .12 - by_bowel, .4), 9.4 * np.sqrt((x / 9.4) ** 2 + ((y - 79) / 12) ** 2) - 9.4 + 3.2 * smooth(z, -26, -4), 2.5)
    knot = most(most(most(knot, z + 4, 3), -27 - z, 7), np.maximum(n, 66 - y).astype(np.float32), .5) + .4 * noise(x, y, z, 6, 26)
    say('perineal body, cm3', volume(knot, kb))
    for (own, face), side in zip(parted(without_crumbs(*kb.surface(knot)), lambda p: kb.at(knot, p), .9 * ROUGH), (1, -1)):
        lay(side, 'pelvic-floor', 'Pelvic floor', NEAR, 'floor', *own, fibre=unit(np.cross(own[2], [0, .5, 1.])), second=np.clip(.35 + .4 * noise(*own[0].T, 5, 27), 0, 1))
        lay(side, 'pelvic-floor', 'Pelvic floor', NEAR, 'cut', *face, uv=middle_uv)
    keep('knot', kb, knot)
    at_plane['knot'] += np.linalg.norm(plane - np.clip(plane, kb.low, kb.low + (np.array(kb.shape) - 1) * kb.step), axis=-1)

    inside_it, under_it = {}, {}                                             # what the clear skin wraps on each side, and what else it passes over
    # ================================================================ tubes: closed, only the mouth shows the folds
    tbox = Box((-11, -11, -1), (11, 11, 117), .25 * ROUGH)
    for side, way in tubes.items():
        a, b, l = np.broadcast_arrays(*tbox.xyz)
        R, r = np.interp(l, *np.transpose(walls.TUBE)), np.sqrt(a * a + b * b)
        near = r < R + 1
        outer, shell = (np.where(near, 9, r - R).astype(np.float32) for _ in range(2))
        o, space_ = walls.tube(a[near], b[near], l[near], 100 + side)
        root = l[near] < START + 6                                           # it goes on from the root exactly as that ends, and a little deeper inside it
        p = np.concatenate([box.at(flesh, LIFE.straight(way.bend(k))) for k in np.array_split(np.stack([a[near], b[near], l[near]], 1)[root], 8)])
        o[root] = p + (o[root] - p) * smooth(l[near][root], START + .5, START + 5)
        outer[near], shell[near] = o, most(o, -space_, .2)
        shell = most(shell, ((l - 113.4 - 2 * outer) / 2.2).astype(np.float32), .15)      # its wall ends where the fringe begins, beveled inward, so that its outside runs on into the fingers
        p0, *axes = (k[0] for k in way.frame(np.array([START])))
        funnel_wall = tbox, outer, shell                                     # its last piece makes one surface with the fringe, below
        ring_, _, hole = faces['tube', side]
        pair(side, 'Fallopian tube', 'tube cut', *stump((LIFE.bend(ring_) - p0) @ np.transpose(axes) + [0, 0, START], [0, 0, -1.], hole), way=way)
        egg_at = lambda p, side=side: (lambda q: ((abs(q[..., 0] / 18.4) ** 2.1 + abs(q[..., 1] / 8.4) ** 2.1 + abs(q[..., 2] / 10.4) ** 2.1) ** (1 / 2.1) - 1) * 8.6)((p - pose.OVARY * [side, 1, 1]) @ pose.ovary_axes(side).T)

        def free(field):
            """How much space a field leaves, and the way to more of it."""
            def room_(p):
                g = np.stack([field(p + .3 * e) - field(p - .3 * e) for e in np.eye(3)], 1)
                return field(p), g / np.linalg.norm(g, axis=1, keepdims=True).clip(1e-6)
            return room_

        # ================================================================ ovary, whole: follicles and yellow body push its skin out a little
        obox = Box((-21, -12, -13), (21, 12, 13), .35 * ROUGH)
        x, y, z = obox.xyz
        centre, axes = pose.OVARY * [side, 1, 1], pose.ovary_axes(side)
        spots = plan.FOLLICLES if side > 0 else [(-c[0] * .9 + (3 if i % 2 else -1), -c[1] * .9 + 2 * (-1) ** i, c[2] * .8, w) for i, (*c, w) in enumerate(plan.FOLLICLES)]
        skin = plan.egg(x, y, z) + .50 * noise(x, y, z, 7, 60 + side) + .30 * noise(x, y, z, 3.4, 62 + side) + .12 * noise(x, y, z, 1.7, 64 + side)
        for i, (*c, w) in enumerate(spots):
            skin = least(skin, plan.sac(x, y, z, c, w, i) - .75, 2.0)
        if side > 0:
            skin = least(skin, np.sqrt(sum((k - c) ** 2 for k, c in zip((x, y, z), plan.YELLOW))) - plan.YELLOW_WIDE / 2 - .9, 2.5)
        say(word[side], 'ovary, cm3', volume(skin, obox), '; tube long', round(way.long, 1))
        def on_skin(a, turn, deep, skin=skin, centre=centre, axes=axes):
            """A point so deep under the skin of the ovary, `turn` degrees round from the middle of its attached edge."""
            q = np.array([[a, 8 * np.sin(np.radians(turn)), 9 * np.cos(np.radians(turn))]])
            for _ in range(12):
                q = q - obox.slope(skin, q) * (obox.at(skin, q) + deep)[:, None]
            return (q @ axes + centre)[0]
        body = obox.surface(skin)
        for part, k in zip(split(body, body[0][:, 1]), (1, -1)):             # in two shapes, since its picture is one half beside the other
            pair(side, 'Ovary', 'left ovary' if side > 0 else 'right ovary', part[0] @ axes + centre, part[1], part[2] @ axes, uv=ovary_uv(part[0], k), second=kept(*part[:2]) - 2)

        # ================================================================ vessels: their middle lines give way to one another, to the ureter, and to organs, tube, ovary and bone
        pipe = pose.even(pose.ureter(side), [2.3, 2.3])
        L_ = np.arange(0, 104, 2.)
        mid = way.bend(np.stack([0 * L_, 0 * L_, L_], 1))

        def beside(line, r):
            def field(p):
                return (np.linalg.norm(p[:, None] - line[None], axis=2) - r).min(1)
            return field
        last, l = np.arange(len(pipe[0])) - len(pipe[0]), np.arange(0, 114, 2.)
        pipe[1][:] = 2.3 - 1.0 * smooth(last, -16, -3)                       # its end runs through the wall of the bladder, and is narrower there
        funnel = beside(way.bend(np.stack([0 * l, 0 * l, l], 1)), np.interp(l, *np.transpose(walls.TUBE)))
        for _ in range(30):                                                  # the ureter itself keeps clear of tube and vault, and of the bladder until it goes into it
            for field, spare, hold in ((clear_of, .9, smooth(last, 0, -16)), (lambda p: lift(room, sheath, p), .3, 1), (funnel, .5, 1)):
                gap_, way_ = free(field)(pipe[0])
                pipe[0][:] += way_ * ((pipe[1] + spare - gap_).clip(0, 1) * hold)[:, None]
            pipe[0][1:-1] = (pipe[0][:-2] + 2 * pipe[0][1:-1] + pipe[0][2:]) / 4
        so_far = np.append(0, np.cumsum(np.linalg.norm(np.diff(pipe[0], axis=0), axis=1)))
        evenly = np.linspace(0, so_far[-1], int(so_far[-1] / .8))            # its points evenly spaced again: where two fell together its end would break
        pipe = np.stack([np.interp(evenly, so_far, c) for c in pipe[0].T], 1), np.interp(evenly, so_far, pipe[1])
        ends = int(np.append(lift(ubox, bore, pipe[0]) < pipe[1] + .3, True).argmax())       # it ends within the wall, just short of the hollow
        say(word[side], 'ureter shortened by', len(pipe[0]) - ends, 'points of', len(pipe[0]))
        pipe = tuple(q[:ends] for q in pipe)
        own_ = curve(pose.ovarian_ligament(side), 60)
        cord_ = curve(pose.round_ligament(side), 80)
        in_way = [clear_of, beside(pipe[0], pipe[1][0]), beside(own_[:, :3], own_[None, :, 3] + .4), beside(cord_[:, :3], cord_[None, :, 3]), egg_at, beside(mid, np.interp(L_, *np.transpose(walls.TUBE))[None]), lambda p: bone_at(p) - 1]
        uneven = lambda p, r, by, k: r * (1 + by * noise(*p.T, 5, 160 + k) + .5 * by * noise(*p.T, 2.2, 180 + k))       # no vessel is equally wide all along, least of all a vein
        lines = settle({'red': [(p, uneven(p, r, .10, k), 1.) for k, (p, r) in enumerate(pose.arteries(side))], 'blue': [(p, uneven(p, r, .24, 9 + k), FLAT) for k, (p, r) in enumerate(pose.veins(side))]}, [free(k) for k in in_way], gap=.45, rounds=240)
        red, blue = ([(p, r) for p, r, _ in lines[k]] for k in ('red', 'blue'))
        for tree in (red, blue):                                             # the branch of the vagina ends inside its wall
            p, r = tree[-1]
            gap_, way_ = free(lambda q: lift(room, sheath, q))(p)
            tree[-1] = p - way_ * ((gap_ + r + 1.4) * smooth(np.arange(len(p)) - len(p), -13, 0))[:, None], r
        near = lambda A, B: min(float((np.linalg.norm(p[:, None] - q[None], axis=2) - r[:, None] - w[None]).min()) for p, r in A for q, w in B)
        gap_of = lambda field: round(min(float((field(p) - r)[:-14 if tree[-1][0] is p else None].min()) for tree in (red, blue) for p, r in tree), 2)      # without the ends that go into the wall of the vagina
        say(f'gaps, mm: artery to vein {near(red, blue):.2f}, artery to ureter {near(red, [pipe]):.2f}, vein to ureter {near(blue, [pipe]):.2f}, to organs {gap_of(clear_of)}, to ovary {gap_of(egg_at)}, to tube {gap_of(in_way[5])}, to bone {gap_of(bone_at)}; ureter to organs {float((clear_of(pipe[0][:-12]) - 2.3).min()):.2f}, to bone {float((bone_at(pipe[0]) - 2.3).min()):.2f}')
        low = [(float((clear_of(p) - r).min()), kind, k, (clear_of(p) - r).argmin(), len(p), p[(clear_of(p) - r).argmin()].round(0).tolist()) for kind, tree in (('red', red), ('blue', blue)) for k, (p, r) in enumerate(tree)]
        say('   nearest to organs', [(round(a, 1), *q) for a, *q in sorted(low)[:5]])
        for kind, field in (('ovary', egg_at), ('tube', in_way[5])):
            k = min(((float((field(p) - r).min()), c, i, p[(field(p) - r).argmin()].round(0).tolist()) for c, tree in (('red', red), ('blue', blue)) for i, (p, r) in enumerate(tree)))
            say(f'   nearest to the {kind}', k)
        meet = []
        for i, (p, r) in enumerate(red):
            for j, (q, w) in enumerate(blue):
                far = np.linalg.norm(p[:, None] - q[None], axis=2) - r[:, None] - w[None]
                meet.append((round(float(far.min()), 2), i, j, p[far.argmin() // len(q)].round(0).tolist()))
        say('   artery nearest to vein', sorted(meet)[:3])

        # ---- the fringe: the folds of the funnel go on over its rim into two soft ruffled skirts of broad, blunt, notched lobes, which hang together and lean on the ovary
        rng = np.random.default_rng(7 + side)
        crowd = beside(np.concatenate([q[::2] for q, _ in (pipe, *red, *blue)]), np.concatenate([r[::2] for _, r in (pipe, *red, *blue)]))
        rim, end = 113.0, pose.ovary_point(side, 4.0, 0, -10.2)
        p0, A, B, T = (k[0] for k in way.frame(np.array([rim])))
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

        near_by = beside(*(np.concatenate(k) for k in zip(*[(q[::4], r[::4]) for q, r in (pipe, *red, *blue)])))
        for skirt, (count, long, first, last, deep_) in enumerate(((8, (10, 14), 27, (75, 125), .42), (6, (6.5, 9.5), 12, (40, 85), 2.0))):
            nv, nq = 34, 176
            turn = np.arange(nq) * 2 * np.pi / nq + toward
            cuts = np.append((np.arange(count) + .5 + rng.uniform(-.2, .2, count)) / count, 0)
            cuts[-1] = cuts[0] + 1                                           # where one lobe ends and the next begins; the first of them faces the ovary
            share = (np.arange(nq) / nq - cuts[0]) % 1 + cuts[0]
            k = np.searchsorted(cuts, share, side='right') - 1
            c = 2 * (share - cuts[k]) / (cuts[k + 1] - cuts[k]) - 1          # from -1 to 1 across each lobe
            size = rng.uniform(*long, count) * (1 + .30 * np.cos(np.pi * (np.arange(count) + 1) * 2 / count).clip(0))
            low_ = np.minimum(size, np.roll(size, 1)) * rng.uniform(.22, .55, count)
            foot_ = np.where(c < 0, low_[k], np.roll(low_, -1)[k])
            ring_x, ring_y = np.cos(turn), np.sin(turn)
            reach = foot_ + (size[k] - foot_) * (1 - abs(c) ** 4) ** .6 - 1.7 * smooth(noise(ring_x * 9, ring_y * 9, 0 * turn, 2.3, 140 + skirt + side), .12, .5) + .5 * noise(ring_x * 9, ring_y * 9, 0 * turn, 1.2, 143 + side)
            run = np.concatenate([np.linspace(-4.6, 0, 7)[:-1, None] * np.ones(nq), np.linspace(0, 1, nv - 6)[:, None] * reach])       # how far beyond the rim: it begins within the wall of the funnel
            at_l = rim + np.minimum(run, 0) * .88
            curl = np.radians(rng.uniform(*last, count))[k] * (1 - .35 * abs(c) ** 3)
            tilt = np.radians(first) + (curl - np.radians(first)) * (run.clip(0) / np.mean(long)) ** 1.25
            step_ = np.diff(run, axis=0, prepend=run[:1])
            outward, onward = (np.cumsum(np.where(run > 0, step_ * f(tilt), 0), 0) for f in (np.sin, np.cos))
            e = ring_x[:, None] * A + ring_y[:, None] * B
            free_end = run.clip(0) / 10
            up_ = np.cos(tilt)[..., None] * e - np.sin(tilt)[..., None] * T  # across the sheet: there it is thrown into folds, the more the nearer to its edge
            wave = 1.25 * np.sin(2 * np.pi * (2.0 * k + 1.0 * (c + 1)) + rng.uniform(0, 6, count)[k] + 1.2 * free_end) + 1.5 * noise(ring_x * 10, ring_y * 10, run, 5.5, 146 + skirt + side) + .7 * noise(ring_x * 10, ring_y * 10, run, 2.6, 148 + side)
            wave = wave * free_end ** 1.1 + rng.choice([-1.3, 1.5], count)[k] * abs(c) ** 3 * free_end ** 1.6
            m = p0 + e * (np.interp(at_l, *np.transpose(walls.TUBE)) - deep_ + outward)[..., None] + T * (at_l - rim - .9 * deep_ * (deep_ > 1) + onward)[..., None] + up_ * wave[..., None]
            way_off, hold = np.zeros_like(m), smooth(run, 0, 3)[..., None]
            for _ in range(20):                                              # they lie on the ovary, on vessels and ureter and at the side wall, not in them
                for field, spare, off_ in ((egg_at, .5, None), (near_by, .6, None), (bone_at, .8, [-side, 0, 0])):
                    gap_, out_ = free(field)((m + way_off).reshape(-1, 3))
                    way_off += hold * ((spare - gap_).clip(0, 1)[:, None] * (out_ if off_ is None else np.array(off_))).reshape(m.shape)
                way_off = (np.roll(way_off, 1, 1) + 2 * way_off + np.roll(way_off, -1, 1)) / 4
                way_off[1:-1] = (way_off[:-2] + 2 * way_off[1:-1] + way_off[2:]) / 4
            m = m + way_off
            nn = unit(np.cross(np.gradient(m, axis=0), np.roll(m, -1, 1) - np.roll(m, 1, 1))).reshape(-1, 3)
            h = (.36 - .06 * free_end.clip(0, 1)).reshape(-1, 1)
            d = layer(grid(m, wrap=True)[1], m.reshape(-1, 3) + nn * h, m.reshape(-1, 3) - nn * h)
            shapes.append((d['v'], d['f']))
            spines.append(tuple(q[::2, ::2].reshape(-1, *q.shape[2:]) for q in (m, unit(np.gradient(m, axis=0)), run.clip(0))))
        root = p0 + (np.cos(toward) * A + np.sin(toward) * B) * 6.2 - T * 1.5      # the one long finger that reaches the ovary
        spine = curve([root, root * .6 + end * .4 + 1.6 * unit(root - p0), end], 34)
        up = unit(np.cross(np.cross(along(spine), [0, 1, .3]), along(spine)))
        finger(spine, up, np.linspace(2.9, 1.9, 34) * np.sqrt(1.02 - np.clip((np.linspace(0, 1, 34) - .88) / .12, 0, 1) ** 2), 19, .42)
        v = np.concatenate([q for q, _ in shapes])
        SEAM = 100.                                                          # so far up the tube the two part
        turn = np.linspace(0, 2 * np.pi, 13)
        mouth_ = np.concatenate([way.bend(np.stack([r * np.cos(turn), r * np.sin(turn), 0 * turn + l], 1)) for l, r in ((SEAM - 1.5, 6), (106, 7), (rim + 1, 10))])
        fbox = Box(np.minimum(v.min(0) - 1.5, mouth_.min(0)), np.maximum(v.max(0) + 1.5, mouth_.max(0)), .27 * ROUGH)
        one, two, *rest = (distance(*q, fbox, 1.5, 1.5) for q in shapes)     # each measured by itself: where two cross, inside and outside would get mixed up

        def ended(k, a, b):
            """One skirt without the bits of its edge that just break through the other."""
            beside = np.maximum(a, -b - .15)
            main = distance(*without_crumbs(*fbox.surface(beside), share=.03)[:2], fbox, 1.5, 1.5)
            loose = (beside < .45) & (main > .45)
            if loose.any():
                spines[k] = tuple(q[fbox.at(main, spines[k][0]) < 0] for q in spines[k])
            return np.where(loose, 1.5, a)
        k_ = np.min([ended(0, one, two), ended(1, two, one), *rest], 0)            # melted together where they touch, their edges rounded
        for k in range(3):
            k_ = (np.roll(k_, 1, k) + 2 * k_ + np.roll(k_, -1, k)) / 4
        p = np.stack(np.broadcast_arrays(*fbox.xyz), -1) - p0
        before = p @ T
        off = np.linalg.norm(p - before[..., None] * T, axis=-1) - np.interp(rim + before, *np.transpose(walls.TUBE))
        k_ = most(k_, np.min([-before - .5, off - .05, 3 - off], 0), .3)     # none of them comes out through the wall of the funnel above its rim
        tbox_, outer, shell = funnel_wall
        middle_ = way.bend(np.array([[0, 0, 107.]]))[0]

        def in_tube(p):
            """Points on the funnel as they lie in the straight tube, and how far each is outside of it; all others far beyond its end."""
            q, out_ = np.tile([0., 0, 130], (len(p), 1)), np.full(len(p), 9.)
            i = np.flatnonzero(np.linalg.norm(p - middle_, axis=1) < 16)
            q[i] = pose.straight(way, p[i])
            out_[i] = tbox_.at(outer, q[i])
            q[out_ > 1.5, 2] = 130
            return q, out_
        close = np.linalg.norm(p + p0 - middle_, axis=-1) < 16
        funnel_ = np.full(fbox.shape, 9., np.float32)
        funnel_[close] = lift(tbox_, shell, pose.straight(way, p[close] + p0))
        whole_ = without_crumbs(*fbox.surface(least(k_, funnel_, .8)))
        from_seam = lambda p: in_tube(p)[0][:, 2] - SEAM
        v, f, m = trim(*whole_, from_seam(whole_[0]))[:3]
        edge_ = max(rims(f), key=lambda i: np.linalg.norm(v[i] - v[i].mean(0), axis=1).mean() * (len(i) > 20))
        ring_ = v[edge_[:-1:3]]
        whole_ = joined(whole_, from_seam, ring_)
        q, out_ = in_tube(whole_[0])
        cuff, lobes = split(whole_, np.minimum(112.4 + .7 * noise(*whole_[0].T, 3, 37) - q[:, 2], 1.2 - out_))
        start_, *axes = (k[0] for k in way.frame(np.array([START])))
        v, f, m = joined(tbox_.surface(shell), lambda p: p[:, 2] - START, (rings['tube', side] - start_) @ np.transpose(axes) + [0, 0, START])
        on_ring = pose.straight(way, ring_)
        for _ in range(8):                                                   # so that, bent back, it falls exactly on the ring: no crack between the two
            on_ring = on_ring + np.stack([(way.turn(on_ring, np.tile(e, (len(ring_), 1))) * (ring_ - way.bend(on_ring))).sum(1) for e in np.eye(3)], 1)
        say('tube and funnel meet within', round(float(np.linalg.norm(ring_ - way.bend(on_ring), axis=1).max()), 5), 'mm')
        v, f, m = joined((v, f, m), lambda p: SEAM - p[:, 2], on_ring)
        v, f, m = trim(v, f, m, np.where(tbox_.at(outer, v) < -.45, v[:, 2] - 88, 1.0))[:3]
        for piece, at_, way_ in ((split((v, f, m), .35 + tbox_.at(outer, v)), lambda q: q, way), (split(cuff, .35 + in_tube(cuff[0])[1]), lambda q: in_tube(q)[0], None)):
            for tissue, (v, f, m) in zip(('tube', 'fringe'), piece):
                q = at_(v)
                run, on_ = np.tile([0., 0, 1], (len(v), 1)), smooth(q[:, 2], 102, 111)         # toward the fringe the outside takes on its color and gloss, so that no line shows where the two meet
                pair(side, 'Fallopian tube', tissue, v, f, m, way=way_, fibre=run if way_ else way.turn(q, run),
                     second=held((v, f), (.25 + .25 * noise(*q.T, 3, 5)) * smooth(q[:, 2], START, START + 8) * (1 - on_) + on_) if tissue == 'tube' else 1 - .28 * smooth(q[:, 2] + 4 * noise(*q.T, 4, 8), 101, 113))      # toward the mouth the folds take on the red of the fringe
        v, f, m = lobes
        spots, runs, deep = (np.concatenate(k) for k in zip(*spines))
        fringe_ = beside(spots[::2], 1.4)
        near = np.concatenate([((part[:, None] - spots[None]) ** 2).sum(-1).argmin(1) for part in np.array_split(v, max(1, len(v) // 1000))])
        pair(side, 'Fimbriae', 'fringe', v, f, m, fibre=runs[near], second=.80 - .38 * smooth(deep[near] + 3 * noise(*v.T, 4, 9), 0, 12) + .12 * noise(*v.T, 1.8, 39))

        # ================================================================ cords
        def rooted(c, r):
            """A fine cord that starts within a wall: only from just under its surface on. What lies deeper gets no light, and that would show at its foot."""
            deep = -1.2 * r[0] - .1
            gap_, i = clear_of(c), np.arange(len(c))
            k = max(1, int(np.argmax(gap_ > .15)))
            at = np.interp([deep, .15], gap_[:k + 1], i[:k + 1])
            i_ = np.concatenate([at, i[i > at[1] + .4]])
            return np.stack([np.interp(i_, i, q) for q in c.T], 1), np.interp(i_, i, r)

        def rope(q, box_, line, seed, rough_=.22, root=None):
            """The surface of a cord, with low ridges along it, and the way its fibres run. From a root in the wall of the uterus (its end, its way, and
            the ring there) it goes on exactly as that ends."""
            on = lambda p: (p - root[0]) @ root[1]
            if root:
                at = np.stack(np.broadcast_arrays(*box_.xyz), -1)
                near = (on(at) > -2) & (on(at) < 6) & (np.linalg.norm(at - root[0] - on(at)[..., None] * root[1], axis=-1) < 4.6)
                l, wall_ = on(at[near]), box.at(flesh, LIFE.straight(at[near]))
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
            at, on_ = LIFE.bend(np.stack([at, at + .1 * way_]))
            return at, unit(on_ - at), rings[key, side]
        boxed = lambda low, high, step: Box((min(side * low[0], side * high[0]), *low[1:]), (max(side * low[0], side * high[0]), *high[1:]), step * ROUGH)
        for key, name in (('own', 'Ovarian ligament'), ('round', 'Round ligament')):
            ring_, out, hole = faces[key, side]
            pair(side, name, 'tube cut', *stump(ring_, -out, hole), way=LIFE)
        cords = {k: curve(g(side), 90) for k, g in (('round', pose.round_ligament), ('own', pose.ovarian_ligament), ('sacral', pose.uterosacral_ligament))}
        cbox = boxed((14, 44, 40), (70, 94, 128), .5)
        p, root = cords['own'], root_of('own')
        own_field = branches([(p[:, :3], p[:, 3], None, 1.)], cbox, 1)
        v, f, run = rope(own_field, cbox, p[:, :3], 90, root=root)
        pair(side, 'Ovarian ligament', 'ovarian ligament', v, f, fibre=run, second=held((v, f), fibres(v, 9) * smooth((v - root[0]) @ root[1], 1, 9)))
        p, root = cords['round'], root_of('round')
        rbox = boxed((9, -12, 40), (82, 70, 78), .4)
        c, r = p[:, :3], p[:, 3]
        up = unit(np.cross(along(c), np.cross([0, 0, 1.], along(c))))        # a band, higher than thick: strands side by side, melted into one
        ends_ = np.interp(np.arange(90), [0, 78, 89], [1, 1, 1.5])
        strands = [(c + up * (k * .26 * r * ends_)[:, None] + .5 * (ends_ - 1)[:, None] * np.stack([noise(*c.T, 5, 150 + j) for j in range(3)], 1), r * (.60 - .45 * (ends_ - 1)), None, 1.) for k in (-1.7, -.9, 0, .8, 1.6)]
        v, f, run = rope(branches(strands, rbox, 1.2), rbox, c, 96, .28, root)
        pair(side, 'Round ligament', 'round ligament', v, f, fibre=run, second=held((v, f), fibres(v, 10) * smooth((v - root[0]) @ root[1], 1, 14)))
        # the uterosacral ligament: a flat band, high and thin with soft edges, from the neck past the bowel; there it is cut off
        c = cords['sacral'][:, :3]
        run_, t = along(c), np.linspace(0, 1, 90)
        across = unit(np.cross(run_, [0, 0, 1.]))
        up = np.cross(across, run_)
        sbox = boxed((2, 94, 24), (46, 158, 66), .45)
        at = np.stack(np.broadcast_arrays(*sbox.xyz), -1).reshape(-1, 3).astype(np.float32)
        band = np.empty(len(at), np.float32)
        for part in np.array_split(np.arange(len(at)), 40):
            i = ((at[part][:, None] - c[None].astype(np.float32)) ** 2).sum(-1).argmin(1)
            d = at[part] - c[i]
            u_, w_, l_ = (np.einsum('ij,ij->i', d, k[i]) for k in (across, up, run_))
            high, thick = np.interp(t[i], [0, .12, .45, 1], [8.2, 7.6, 5.8, 4.6]) * (1 + .10 * noise(0 * u_, 0 * u_ + 40 * np.sign(w_), 60 * t[i], 11, 101 + side)), np.interp(t[i], [0, .15, .5, 1], [2.5, 2.2, 1.8, 1.5])
            u_ = u_ + .35 * noise(w_, 0 * w_, 60 * t[i] / 4, 2.0, 103 + side) + .16 * noise(w_, 0 * w_, 60 * t[i] / 8, .9, 105 + side)      # low ridges along it
            k = np.sqrt((u_ / thick) ** 2 + (w_ / high) ** 2) + 1e-6
            band[part] = np.maximum(k * (k - 1) / np.sqrt((u_ / thick ** 2) ** 2 + (w_ / high ** 2) ** 2 + 1e-6), np.where(i == 89, l_, -9))
        band = band.clip(-9, 9).reshape(sbox.shape)
        band = most(band, .12 - clear_of(at).reshape(sbox.shape).astype(np.float32), .3)       # it ends flush on the neck
        v, f, m = without_crumbs(*sbox.surface(band))
        at_end = (v - c[-1]) @ run_[-1]
        cut_off, band_ = split((v, f, m), np.maximum(at_end + .25, .30 - clear_of(v)))
        pair(side, 'Uterosacral ligament', 'tube cut', *cut_off)
        pair(side, 'Uterosacral ligament', 'sinew', *band_, fibre=follow(band_[0], c, run_), second=held(band_, fibres(band_[0] / [1, 1, .45], 11, .35)))
        # the cardinal ligament: loose tissue round the vessels, shown as two thin webs with a torn lower edge, one along the artery and one along the main vein; the ureter runs through them
        nt, nw = 80, 30
        T, W = np.meshgrid(np.linspace(0, 1, nt), np.linspace(0, 1, nw), indexing='ij')
        stem = red[0][0][:len(red[0][0]) // 2]
        inward = stem[:np.argmin(abs(stem[:, 0])) + 1][::-1]
        for which, (neck_, line, down, low_) in enumerate(((at_wall(side, 11.2, .5, 23), inward[3:], (0, .14, -1.), (7.5, 14, 21)), (at_wall(side, 9.6, 6.6, 16), blue[0][0][3:], (0, -.12, -1.), (6.5, 12, 18)))):
            c = curve(np.concatenate([[neck_], line[::4], line[-1:]]), nt)
            long_ = float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
            below = np.interp(T, [0, .4, 1], low_)
            top = -2.4 + 1.6 * (1 - smooth(T, 0, .16))
            deep = top + (below - top) * W                                   # from just above the vessel down
            m = c[:, None] + deep[..., None] * unit(np.array(down)) + ((1.5 * noise(T * long_, 0 * T, deep, 9, 120 + which) + .5 * noise(T * long_, 0 * T, deep, 3.4, 122 + which)) * smooth(deep, 0, 6))[..., None] * [0, 1, 0]
            for _ in range(40):                                              # it lies on the organs, not in them
                gap_, out_ = free(clear_of)(m.reshape(-1, 3))
                m = m + ((.45 - gap_).clip(0, .6)[:, None] * out_).reshape(m.shape) * smooth(T, 0, .05)[..., None]
                m[1:-1, 1:-1] = .4 * m[1:-1, 1:-1] + .15 * (m[:-2, 1:-1] + m[2:, 1:-1] + m[1:-1, :-2] + m[1:-1, 2:])
            flat_ = m.reshape(-1, 3)
            torn = below - deep - 1.5 - 4.2 * (.5 + .5 * noise(T * long_, 0 * T, 0 * T + 9 * which, 6, 124 + side)) - 1.3 * noise(T * long_, deep, 0 * T, 3.2, 126 + side)
            torn = np.minimum(torn, np.minimum((1 - T) * long_ - 7, T * long_ + .4 - .12 * abs(deep - 2) ** 1.3) - 1.2 * noise(deep, 0 * T, 0 * T + 9 * T.round(), 3.2, 128 + side))
            torn = np.minimum(torn, np.where(deep > 4, 5 * (.60 - noise(T * long_, deep, 0 * T + 5 * which, 5.5, 132 + side)), 9))      # and it has gaps
            v, f = grid(m)
            v, f, n = without_crumbs(*trim(np.concatenate([v, np.stack([T, W, 0 * T], -1).reshape(-1, 3)], 1), f, np.gradient(m, axis=0).reshape(-1, 3), torn.reshape(-1))[:3], share=.05)
            v, at = v[:, :3], v[:, 3:5]
            n = nn = meshed(v, f)
            d = layer(f, v + .16 * nn, v - .16 * nn, uv=np.stack([at[:, 0] * long_ / 64, (which + .04 + .92 * at[:, 1]) / 2], 1))
            pair(side, 'Cardinal ligament', 'web', d['v'], d['f'], d['normal'], uv=d['uv'])

        # ================================================================ vessels as they lie now, each kind melted into one tree, and their twigs
        nbox = boxed((14, 38, 14), (70, 116, 129), .42)
        trees = [('uterine-artery', 'Uterine artery', 'uterine artery', [red[0], red[2]]), ('ovarian-artery', 'Ovarian artery', 'uterine artery', [red[1]]),
                 ('uterine-veins', 'Uterine veins', 'uterine vein', blue[:-3] + blue[-1:]), ('ovarian-vein', 'Ovarian vein', 'uterine vein', blue[-3:-1])]
        for key, title, tissue, paths in trees:
            i, at_start = {'uterine-artery': (0, True), 'ovarian-artery': (0, False), 'uterine-veins': (0, False), 'ovarian-vein': (1, False)}[key]
            p, r = paths[i]
            p, r = (p[::-1], r[0]) if at_start else (p, r[-1])               # where it is cut short one sees into it; where it goes on in the next, the two run into one another
            k_ = branches([(*q, None, FLAT if tissue == 'uterine vein' else 1.) for q in paths], nbox, .8)
            body, *inside_ = hollowed(nbox.surface(straight_end(k_, nbox, p, r)), p, r, nbox.step)
            for piece in inside_:
                pair(side, title, tissue, *piece, key=key)
            pair(side, title, tissue, *body, key=key)
        rng = np.random.default_rng(130 + side)

        def twig(key, title, tissue, stem, at, end, r, bow=(0, 0, 0), wavy=.8, into_wall=False, others=()):
            start = stem[0][int(at * (len(stem[0]) - 1))]
            ends = np.atleast_2d(end)
            p, r = pose.even(np.array([start, (start + ends[0]) / 2 + bow, *ends]), [r, r * .8, r * .6] if len(ends) == 1 else [r, r * .8, r * .7, r * .6, r * .5, r * .2], side, wavy)
            run = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
            for q, w in [*others] * 3:                                       # what it crosses it goes round, on the side that is nearer
                far = np.linalg.norm(p[:, None] - q[None], axis=2) - r[:, None] - w[None]
                i, j = np.unravel_index(far.argmin(), far.shape)
                if far[i, j] < .15:
                    out_ = unit(np.cross(along(p)[i], along(q)[j]))
                    off = (p[i] - q[j]) @ out_
                    p = p + np.outer(((1 if off > 0 else -1) * (r[i] + w[j] + .15) - off) * np.exp(-((run - run[i]) / (1.2 * w[j] + .8)) ** 2) * smooth(np.minimum(run, run[-1] - run), 0, 1), out_)
            p, r = rooted(p[::-1], r[::-1]) if into_wall else (p, r)
            pair(side, title, tissue, *tube(p, r, 7), key=key)
        for k, at in enumerate(np.linspace(.60, .97, 8) + rng.uniform(-.018, .018, 8)):          # into the wall of the uterus, in front and behind, unevenly spaced
            h = LIFE.straight(red[0][0][int(at * (len(red[0][0]) - 1))][None])[0, 2] - OS + rng.uniform(.5, 5)
            wide, r = np.interp(h, *np.array(walls.PEAR)[6:14].T[::-1]), rng.uniform(.36, .62)
            end = at_wall(side, wide - 1.6, (-6, 4.5, -2.5, 6.5)[k % 4] + rng.uniform(-1, 1), h)[None]
            for _ in range(6):                                               # its end lies in the wall, 1.6 mm deep
                gap_, out_ = free(clear_of)(end)
                end = end - out_ * np.maximum(gap_ + 1.6, 0)[:, None]
            twig('uterine-artery', 'Uterine artery', 'uterine artery', red[0], at, end[0], r, rng.uniform(-1.2, 1.2, 3), .9, True, [*blue[:-3], (own_[:, :3], own_[:, 3] + .3)])
        for l in (24, 34, 44, 54, 64, 74):                                   # to the tube
            end = way.bend(np.array([[0, 0, float(l)]]))[0]
            i = np.linalg.norm(red[1][0] - end, axis=1).argmin()
            at, end = i / (len(red[1][0]) - 1), end + unit(red[1][0][i] - end) * (np.interp(l, *np.transpose(walls.TUBE)) - .7)
            twig('ovarian-artery', 'Ovarian artery', 'uterine artery', red[1], at, end, rng.uniform(.32, .48), rng.uniform(-1.5, 1.5, 3), 1.2, others=blue)
        # to and from the ovary: in at its attached edge, then under its skin
        for kind, title, tissue, stem, others, rows in (('ovarian-artery', 'Ovarian artery', 'uterine artery', red[1], blue, ((-11.5, 1), (-7, -1), (-2.5, 1), (1.5, -1), (7.5, 1))),
                                                        ('ovarian-vein', 'Ovarian vein', 'uterine vein', blue[-3], red, ((-9, 1), (-5, -1), (2.5, 1), (6, -1)))):
            for a_, way_ in rows:
                ends = [on_skin(a_ + .5 * k, way_ * side * turn, deep) for k, turn, deep in ((0, 3, -.7), (1, 14, -.25), (2, 26, .05), (3, 40, .7))]
                at = (np.linalg.norm(stem[0] - ends[0], axis=1).argmin() + rng.uniform(-5, 5)).clip(0, len(stem[0]) - 1) / (len(stem[0]) - 1)
                twig(kind, title, tissue, stem, at, ends, rng.uniform(.36, .52) if stem is red[1] else rng.uniform(.5, .75), rng.uniform(-.8, .8, 3), .3, others=others)
        wbox = boxed((8, 56, 14), (64, 110, 130), .42)
        v, f, m = wbox.surface(open_end(open_end(branches([(*pipe, None, 1.)], wbox, 1), wbox, pipe[0][::-1], pipe[1][0]), wbox, pipe[0], pipe[1][-1]))
        pair(side, 'Ureter, lower end', 'ureter', v, f, m, key='female-ureters')
        # the suspensory ligament: a thin flat fold round the vessels of the ovary, from its upper pole to the brim. Clear, so that they show
        over = [(p[k], r[k]) for p, r in (red[1], blue[-2]) for k in [(p[:, 2] > 82) & (np.arange(len(p)) > len(p) / 2)]]
        at_z = np.linspace(84, 123, 47)
        a_, v_ = (np.stack([np.interp(at_z, p[:, 2], c) for c in p.T], 1) for p, _ in over)
        line, across = (a_ + v_) / 2, unit(v_ - a_)
        strands = []
        for k in np.linspace(-1, 1, 15):                                     # threads side by side, melted into one fold 8 mm wide
            foot_ = [pose.ovary_point(side, a_, 0, 6.5 * k + 1.5) for a_ in (12.5 - 5 * k * k, 16.8 - 4.5 * k * k)]
            c = curve(np.concatenate([foot_, [line[6] + across[6] * 4.6 * k], line[12::4] + across[12::4] * 3.9 * k]), 60)
            strands.append((c, np.interp(np.linspace(0, 1, 60), [0, .1, 1], [.45, .6, .6]), None, 1.))
        hbox = boxed((44, 48, 72), (72, 84, 128), .5)
        k_ = least(branches(strands, hbox, 1.0), branches([(p, r + .5, None, 1.) for p, r in over], hbox, 2), 2.5)
        k_ = most(k_, hbox.xyz[2] - 122.5 + .5 * noise(hbox.xyz[0], hbox.xyz[1], 0 * hbox.xyz[2], 3, 93), .5)
        pair(side, 'Suspensory ligament', 'clear skin', *hbox.surface(k_))
        inside_it[side] = red + [q for i, q in enumerate(blue) if i not in (0, len(blue) - 1)], [(q[:, :3], q[:, 3]) for q in (cords['own'], cords['round'])], mid, egg_at
        under_it[side] = [pipe, red[0], red[-1], blue[0], blue[-1]], cords['sacral'][:, :3], fringe_
        say(word[side], 'side done')

    # ================================================================ clitoris, bulbs, glands, nerves
    lbox = Box((-48, 12, -50), (48, 100, -8), .45 * ROUGH)
    gx, gy, gz = lbox.xyz
    body = curve(pose.BODY, 60)
    legs = {side: curve(pose.leg(side), 90) for side in (1, -1)}
    hard = lambda p: np.minimum(bone_at(p), np.maximum(disc(p[:, 1], p[:, 2]), abs(p[:, 0]) - 1.95))

    def off_bone(c, r, spare=.15):
        """A line with so much around it, moved softly out of the bones and the disc where it runs into them."""
        way = np.zeros_like(c)
        for _ in range(40):
            gap_, out_ = free(hard)(c + way)
            way = way + out_ * (r + spare - gap_).clip(0, 1)[:, None]
            way[1:-1] = (way[:-2] + 2 * way[1:-1] + way[2:]) / 4
        gap_, out_ = free(hard)(c + way)
        return c + way + out_ * (r + spare - gap_).clip(0, 1)[:, None]
    body[:, :3] = off_bone(body[:, :3], body[:, 3], .9) * [0, 1, 1]          # with room for the nerves between it and the disc
    for c in legs.values():                                                  # each leg lies on the lower edge of its bone, not in it
        c[:, :3] = off_bone(c[:, :3], c[:, 3])
    flat_legs = []
    for c in legs.values():                                                  # each of them flat on its bone: strands side by side, melted into one
        t = np.linspace(0, 1, 90)
        out_ = free(hard)(c[:, :3])[1]
        beside_leg = np.cross(along(c[:, :3]), out_)
        for _ in range(12):
            beside_leg[1:-1] = (beside_leg[:-2] + 2 * beside_leg[1:-1] + beside_leg[2:]) / 4
        for k in (-1, -.34, .34, 1):
            spare = (np.interp(t, *pose.LEG_WIDE) - c[:, 3]) * k * smooth(t, 0, .10)
            flat_legs.append((off_bone(c[:, :3] + unit(beside_leg) * spare[:, None], c[:, 3], .5), c[:, 3], None, 1.))
    shaft = least(branches([(body[:, :3], body[:, 3], None, 1.)], lbox, 1.2), branches(flat_legs, lbox, 1.2), 3.5)        # the legs run on into the body
    way = unit(np.array([34.6, 28.2, -17.2]))
    far = .7 * (abs(gx) * way[0] + gy * way[1] + gz * way[2])
    shaft = shaft + .22 * noise(gx, gy, gz, 6, 20) + .36 * noise(abs(gx) - far * way[0] + 70 * (gx > 0), gy - far * way[1], gz - far * way[2], 2.2, 23) * smooth(gy, 33, 40)         # low ridges along the legs
    shaft = shaft + .5 * np.exp(-(gx / .7) ** 2) * smooth(gz, -29, -22) * smooth(-gy, -40, -34)        # two bodies side by side, a shallow furrow on top
    shaft = most(shaft, .25 - hard(np.stack(np.broadcast_arrays(gx, gy, gz), -1).reshape(-1, 3)).reshape(lbox.shape).astype(np.float32), .4)         # flat against bone and disc
    tip = (np.sqrt((gx / 2.5) ** 2 + ((gy - pose.TIP[0]) / 2.6) ** 2 + ((gz - pose.TIP[1]) / 3.0) ** 2) - 1) * 2.6
    tip = tip + .16 * noise(gx, gy, gz, 1.9, 28)
    glans = least(shaft, tip, 1.9)
    coat = distance(*lbox.surface(glans)[:2], lbox, 12, 6)                   # its true distance, also farther off, for the nerves to find it
    lines = np.concatenate([body[:, :3]] + [p[:, :3] for p in legs.values()])
    runs = np.concatenate([along(body[:, :3])] + [along(p[:, :3]) for p in legs.values()])
    nerves, wide_ = {}, np.interp(np.arange(110), [0, 55, 109], [1.5, 1.2, .5])
    for side in (1, -1):
        p = curve(pose.nerve(side), 110)                                     # the nerve lies on the leg and the body: half sunk in their coat
        hold = smooth(np.arange(110), 8, 34)[:, None]
        for _ in range(30):
            p = p + hold * .7 * lbox.slope(coat, p) * (.35 - lbox.at(coat, p))[:, None]
            p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        for _ in range(60):                                                  # where bone and leg meet it slips out between them, along the leg
            (gap_, out_), m_ = free(hard)(p), lbox.slope(coat, p)
            p = p + unit(out_ - np.einsum('ij,ij->i', out_, m_)[:, None] * m_) * (wide_ + .1 - gap_).clip(0, .5)[:, None] + hold * .7 * m_ * (.35 - lbox.at(coat, p))[:, None]
            p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        for _ in range(12):                                                  # and turns softly
            p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        nerves[side] = off_bone(p, wide_, .05)                               # below the joint it is pressed into the body a little
        r = (wide_ - .55).clip(.55)                                          # the coat rises softly on both sides of it, so that no dark crease runs along it
        bed = nerves[side] - lbox.slope(coat, nerves[side]) * (r - wide_ + .55 + 1 - smooth(np.arange(110), 26, 42))[:, None]
        glans = least(glans, branches([(bed[26:], r[26:], None, 1.)], lbox, 1), 1.3)
    between = off_bone((nerves[1] + nerves[-1]) / 2, np.full(110, .9), .1)                # and fills the groove between the two,
    between = between[36 + int((lbox.at(coat, between[36:]) < .3).argmax()):]             # from where the body lies under it, not in the air behind the fork
    say('groove between the nerves filled from', between[0].round(1), 'on,', len(between), 'points')
    between = between - lbox.slope(coat, between) * (.4 + 1.2 * (1 - smooth(np.arange(len(between)), 0, 12)))[:, None]
    glans = least(glans, branches([(between, np.full(len(between), .9), None, 1.)], lbox, 1), 1.2)
    for (own, face), side in zip(parted(lbox.surface(glans), lambda p: lbox.at(glans, p), .6 * ROUGH), (1, -1)):
        nerve_, by_tip = nerves[side], lambda p: lbox.at(tip - shaft, p) - .3
        for tissue, part in zip(('clitoris', 'clitoris tip'), split(own, by_tip(own[0]))):
            lay(side, 'clitoris', 'Clitoris', NEAR, tissue, *part, fibre=follow(part[0], lines, runs), second=np.maximum(np.clip(.42 - .36 * noise(*part[0].T, 5, 13), 0, 1) * smooth(abs(part[0][:, 0]), .5, 2.5), smooth(-by_tip(part[0]), -3.4, 0)))      # toward the tip it takes on the tip's color
        lay(side, 'clitoris', 'Clitoris', NEAR, 'cut', *face, uv=middle_uv)
        pair_ = lambda name, tissue, *mesh, key=None: put(f'{word[side].lower()}-{key or name.lower().replace(" ", "-") + "s"}', f'{word[side]} {name.lower()}', mine(side, NEAR), tissue, *mesh)
        p = curve(pose.bulb(side), 70)
        p[:, :3] = off_bone(p[:, :3], p[:, 3])
        bulb = branches([(p[:, :3], p[:, 3], None, 1.)], lbox, 1) + .55 * noise(gx, gy, gz, 5, 15) + .30 * noise(gx, gy, gz, 2.4, 19)
        pair_('Vestibular bulb', 'bulbs', *lbox.surface(bulb))
        c, duct = pose.gland(side)
        duct, by_sheath = curve(duct, 40), lambda p: lift(vbox, whole, p)
        for _ in range(40):                                                  # its duct lies along the wall of the vagina, down to the rim
            gap_, out_ = free(by_sheath)(duct)
            duct = duct + out_ * ((.35 - gap_).clip(-.5, .5) * smooth(np.arange(40), 8, 18))[:, None]
            duct[1:-1] = (duct[:-2] + 2 * duct[1:-1] + duct[2:]) / 4
        around_ = np.concatenate([[c], duct])
        gbox = Box(around_.min(0) - 5, around_.max(0) + 5, .28 * ROUGH)
        x, y, z = gbox.xyz
        lump = (np.sqrt(((x - c[0]) / 2.5) ** 2 + ((y - c[1]) / 3.2) ** 2 + ((z - c[2]) / 2.5) ** 2) - 1) * 2.7 + .60 * noise(x, y, z, 2.1, 16) + .28 * noise(x, y, z, 1.1, 17)
        neck_of = chain(x, y, z, [(*q, r) for q, r in zip(around_[::2], np.interp(np.arange(0, 41, 2), [0, 16, 40], [1.9, .75, .55]))], 1.0, .3)
        by_bulb = lift(lbox, bulb, np.stack(np.broadcast_arrays(x, y, z), -1).reshape(-1, 3)).reshape(gbox.shape).astype(np.float32)
        pair_('Vestibular gland', 'gland tissue', *gbox.surface(most(least(lump, neck_of, 1.6), .1 - by_bulb, .3)))       # it narrows into its duct, and lies against the bulb
        pair_('Clitoral nerve', 'nerve', *tube(nerve_, wide_, 10))
        say(word[side], 'gap to bone and disc, mm: clitoris', round(float(hard(own[0]).min()), 2), ', bulb', round(float(hard(lbox.surface(bulb)[0]).min()), 2), ', nerve', round(float((hard(nerve_) - wide_).min()), 2), '; its middle above the leg', round(float(lbox.at(coat, nerve_)[34:].min()), 2), '; sharpest bend, degrees', round(float(np.degrees(np.arccos((along(nerve_)[2:] * along(nerve_)[:-2]).sum(1).clip(-1, 1))).max())))
    keep('clitoris', lbox, glans)
    at_plane['clitoris'] += np.linalg.norm(plane - np.clip(plane, lbox.low, lbox.low + (np.array(lbox.shape) - 1) * lbox.step), axis=-1)
    say('clitoris, bulbs, glands, nerves done')

    # ================================================================ pelvic floor: from the pubic bones and the side walls back and in, round the gap, to the tail bone
    n_, k_ = 72, 30
    t, w = np.linspace(0, 1, n_), np.linspace(0, 1, k_)
    rise = curve([(8, 44.5, -6), (16, 46.5, 0), (27, 54, 7), (40, 68, 13), (49, 88, 17), (53, 108, 19.5), (46, 123, 19.5), (30, 134, 19), (15, 141, 19), (5, 144.5, 19)], n_)
    seam = curve([(7, 47, -11), (9.8, 55, -13), (13.2, 63, -13.5), (15.4, 71, -13.2), (16.4, 80, -12.2), (15.0, 89, -10.5), (10.4, 97, -8.5), (0, 102.4, -6.6), (0, 113, -1), (0, 126, 8.5), (0, 143.6, 18.2)], n_)
    seam[:, 0] = seam[:, 0].clip(0)
    as_one = np.arange(n_) >= np.flatnonzero(seam[:, 0] < .05)[0]            # from there back the two sides are one
    seam[as_one, 0] = 0
    m = rise[:, None] * (1 - w)[None, :, None] + seam[:, None] * w[None, :, None]
    m[..., 2] -= 5.0 * np.sin(np.pi * w)[None] * np.linspace(.6, 1.2, n_)[:, None] * smooth(np.linalg.norm(rise - seam, axis=1), 2, 30)[:, None]
    sling = smooth(t, .02, .16) * smooth(-t, -.76, -.62)                     # its inner edge is a thicker sling, from the pubic bones round behind the bowel
    h = (1.9 + 1.5 * sling[:, None] * smooth(w, .66, .9)[None]) * ((.15 + .85 * smooth(t, 0, .10)) * (.15 + .85 * smooth(-t, -1, -.93)))[:, None] * (.4 + .6 * smooth(w, 0, .10))[None] * np.where(as_one[:, None], 1, np.sqrt(1.02 - smooth(w, .93, 1) ** 2)[None])
    h = h + .25 * noise(*m.reshape(-1, 3).T, 7, 24).reshape(n_, k_)
    for _ in range(24):                                                      # each of its edges gives way to the organs, and the sheet follows softly
        gap_, out_ = (q.reshape(n_, k_, -1) for q in free(clear_of)(m.reshape(-1, 3)))
        need = np.clip(.8 * h + .2 - gap_[..., 0], 0, .5)
        for w_ in (w, 1 - w):                                                # the inner one, then the outer one
            worst = (need * (w_ > .5)).argmax(1)
            push = out_[np.arange(n_), worst] * (need * (w_ > .5))[np.arange(n_), worst][:, None]
            push[as_one, 0] = 0
            for _ in range(4):
                push[1:-1] = (push[:-2] + 2 * push[1:-1] + push[2:]) / 4
            m = m + push[:, None] * (w_ ** 1.6)[None, :, None]
    m[as_one, -1, 0] = 0
    half_ = m[~as_one, -1]
    ring_ = np.concatenate([half_, (half_ * [-1, 1, 1])[::-1]])
    say('gap in the pelvic floor, square cm', round(float(np.linalg.norm(np.cross(ring_ - ring_.mean(0), np.roll(ring_, -1, 0) - ring_.mean(0)).sum(0)) / 200), 1), '; wide', round(2 * float(half_[:, 0].max()), 1), '; long', round(float(np.linalg.norm((half_[0] - half_[-1])[1:])), 1))
    nn = np.cross(np.gradient(m, axis=0), np.gradient(m, axis=1))
    nn[as_one, -1, 0] = 0
    nn = unit(nn)
    run = unit(np.gradient(m, axis=0) * (.5 + 1.2 * w[None, :, None]) + np.gradient(m, axis=1) * 1.1 * (1 - .6 * w[None, :, None]))
    pale = np.maximum(.8 * (1 - smooth(w, .0, .14))[None], .45 * as_one[:, None] * smooth(w, .90, 1)[None])                # tendon where it springs from the wall, along the seam, and at the tail bone
    pale = np.maximum(pale, .8 * smooth(t, .94, .985)[:, None]).reshape(-1)
    back = np.stack([(m + k * nn * h[..., None])[as_one, -1] for k in np.linspace(1, -1, 5)], 1)          # where the midline cuts it, from top to bottom
    at_plane['floor'] = walls.ring(py, pz, np.concatenate([back[:, 0], back[::-1, -1]])[:, 1:]).astype(np.float32)
    over, under = (m + k * nn * h[..., None] for k in (1, -1))
    for q in (over, under):                                                  # where the sheet bends beside the seam, neither face may cross the middle: it would fold there
        q[as_one, :, 0] = np.maximum(q[as_one, :, 0], .7 * m[as_one, :, 0])
    for side in (1, -1):
        s_ = np.array([side, 1, 1])
        d = layer(grid(m, flip=side < 0)[1], (over * s_).reshape(-1, 3), (under * s_).reshape(-1, 3), fibre=(run * s_).reshape(-1, 3), second=pale)
        v, f = d['v'], d['f']
        in_middle = abs(v[:, 0]) < 1e-6
        d['normal'][in_middle] = unit(d['normal'][in_middle] * [0, 1, 1])    # the light runs on across the seam
        f = f[~in_middle[f].all(1)]                                          # in the middle it stays open: there it has a cut face of its own
        CORNERS.update(q.tobytes() for q in np.concatenate([v[in_middle], back[:, 0], back[:, -1]]))
        lay(side, 'pelvic-floor', 'Pelvic floor', NEAR, 'floor', v, f, d['normal'], fibre=d['fibre'], second=d['second'])
        v, f = grid(back)
        lay(side, 'pelvic-floor', 'Pelvic floor', NEAR, 'cut', v, f if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])[0] * side < 0 else f[:, ::-1], np.tile([-side, 0., 0], (len(v), 1)), uv=middle_uv)
    say('pelvic floor done')

    # ================================================================ the clear skin: the surface of all that lies under it. Over the organs in the middle it is a part of its own, on each side it
    # goes on into the two leaves of the broad ligament, round a middle sheet that hangs between tube, uterus and side wall
    cbox = Box((-74, -8, 4), (74, 162, 106), .8 * ROUGH)
    x, y, z = cbox.xyz
    at = np.stack(np.broadcast_arrays(x, y, z), -1).astype(np.float32)
    on_map = lambda a: np.concatenate([room.at(a, q) for q in np.array_split(at, 24)]).astype(np.float32)
    known = pose.FLOOR
    kernel = lambda p, q: (lambda d: d * d * np.log(d + 1e-9))(np.linalg.norm(p[..., None, :] - q, axis=-1) / 40)
    known = np.concatenate([known, known[known[:, 0] > 0] * [-1, 1, 1]])
    P = known[:, :2]
    M = np.block([[kernel(P, P) + .01 * np.eye(len(P)), np.ones((len(P), 1)), P / 40], [np.ones((1, len(P))), np.zeros((1, 3))], [P.T / 40, np.zeros((2, 3))]])
    w = np.linalg.solve(M, np.concatenate([known[:, 2], np.zeros(3)]))
    xy = np.stack(np.broadcast_arrays(x[..., 0], y[..., 0]), -1).reshape(-1, 2)
    ground = np.concatenate([kernel(q, P) @ w[:len(P)] + w[len(P)] + q / 40 @ w[-2:] for q in np.array_split(xy, 40)]).reshape(len(cbox.x), len(cbox.y))
    ground = ground + .8 * noise(x[..., 0], y[..., 0], 0 * y[..., 0], 14, 61)
    steep = np.sqrt(1 + sum(k * k for k in np.gradient(ground, cbox.step)))
    beside_ = ((z - ground[..., None]) / steep[..., None]).astype(np.float32)
    for side, (lines_, band_, _) in under_it.items():                        # it passes over the ureter, the vessels at the foot of the broad ligament, and the ligament behind the neck, which raises it into a crescent fold
        beside_ = least(beside_, branches([(p[p[:, 2] < 92], r[p[:, 2] < 92] + 1.5, None, 1.) for p, r in lines_], cbox, 2), 3)
        i = np.concatenate([((q[:, None] - band_[None, :, :2]) ** 2).sum(-1).argmin(1) for q in np.array_split(xy, 40)])
        off = (np.linalg.norm(xy - band_[i, :2], axis=1) - np.interp(i, [0, 13, 45, 89], [3.6, 3.4, 3.0, 2.6])).reshape(ground.shape)
        crest = (band_[i, 2] + np.interp(i, [0, 11, 40, 89], [8.2, 7.6, 5.8, 4.6]) + .9).reshape(ground.shape)
        beside_ = least(beside_, most(off[..., None], z - crest[..., None], 4).astype(np.float32), 5)
    beside_ = measured(measured(beside_, cbox, 8, 3) - 6, cbox, 3, 9) + 6    # it spans the hollows between them
    under = least(least(on_map(bag_) - 1.0, least(on_map(womb) - .5, on_map(sheath), 1.0) - 1.0, 1.5), on_map(tail_) - 1.0, 1.2)
    under = least(under, beside_ + .40 * noise(x, y, z, 9, 64) + .22 * noise(x, y, z, 5, 65), 4)       # nowhere as even as glass: so its shine breaks up
    for side, (*_, egg_at) in inside_it.items():                              # at the side wall the ovary lies in a shallow dip of it, with room for the broad ligament between them
        close = np.linalg.norm(at - pose.OVARY * [side, 1, 1], axis=-1) < 26
        q = 4.2 - egg_at(at[close])
        say(word[side], 'dip for the ovary in the lining, mm deep', round(float((q - under[close])[abs(under[close]) < .5].max()), 1))
        under[close] = most(most(under[close], q, 3), 1.0 - np.concatenate([under_it[side][2](q_) for q_ in np.array_split(at[close], 80)]), 2)      # and the fringe lies on it
    bridged = measured(measured(under, cbox, 8, 3) - 2, cbox, 3, 9) + 2
    under = under + (bridged - under) * smooth(y, 94, 86)                    # in front of the uterus it bridges what is narrower than 4 mm
    leaf = np.full(cbox.shape, 9., np.float32)
    for side in (1, -1):
        nt, nw = 64, 34
        by_wall, foot_ = pose.sheet_edges(side)
        l = np.linspace(-3, 92, nt)
        top_ = tubes[side].bend(np.stack([0 * l, 0 * l, l], 1))
        A, D = curve(by_wall, nw), curve(foot_, nt)
        A[0], D[0] = top_[0], A[-1]
        C_ = np.linspace(top_[-1], D[-1], nw)
        T, W = np.linspace(0, 1, nt)[:, None, None], np.linspace(0, 1, nw)[None, :, None]
        m = (1 - W) * top_[:, None] + W * D[:, None] + (1 - T) * A[None] + T * C_[None] - (1 - T) * (1 - W) * top_[0] - (1 - T) * W * D[0] - T * (1 - W) * top_[-1] - T * W * D[-1]
        m[..., 2] -= (9 * np.sin(np.pi * W) * smooth(T, .1, .3) * smooth(-T, -.75, -.5))[..., 0]
        vessels, cords_, mid, egg_at = inside_it[side]
        at_hilum = np.flatnonzero((l > 47) & (l < 85))
        hilum = np.array([pose.ovary_point(side, a_, 0, plan.attached_edge(a_) + .6) for a_ in np.interp(l[at_hilum], [47, 85], [-13, 13])])
        for _ in range(400):                                                 # it hangs like a cloth, held at its edges and where the ovary is attached, and gives way to the ovary
            m[1:-1, 1:-1] = .2 * m[1:-1, 1:-1] + .2 * (m[:-2, 1:-1] + m[2:, 1:-1] + m[1:-1, :-2] + m[1:-1, 2:])
            m[at_hilum, 12] += .5 * (hilum - m[at_hilum, 12])
            gap_, way_ = free(egg_at)(m.reshape(-1, 3))
            push = ((1.0 - gap_).clip(0)[:, None] * way_).reshape(m.shape)
            m[1:-1, 1:-1] += .6 * push[1:-1, 1:-1]
        nn = unit(np.cross(np.gradient(m, axis=0), np.gradient(m, axis=1)))
        d = layer(grid(m)[1], (m + .3 * nn).reshape(-1, 3), (m - .3 * nn).reshape(-1, 3))
        slab = distance(d['v'], d['f'], cbox, 6, 3) - .5
        inside_ = [(p[k], r[k] + .45, None, 1.) for p, r in vessels for k in [(p[:, 2] < 90) & ~((abs(p[:, 0]) > 50) & (p[:, 1] > 84))] if k.sum() > 3] + [(p[k], r[k] + .4, None, 1.) for p, r in cords_ for k in [np.arange(90) < 78]]
        own_ = least(slab, branches(inside_, cbox, 1.0), 2.5)
        leaf = np.minimum(leaf, measured(measured(own_, cbox, 6, 3) - 3.5, cbox, 3, 6) + 3.5)       # it spans the hollows between the vessels
        say(word[side], 'sheet: nearest to the middle of the ovary', round(float(egg_at(m.reshape(-1, 3)).min()), 1))
    both = least(under, leaf, 2.5)
    skin_ = cbox.surface(both)
    outline = lambda p: 1 - ((abs(p[:, 0]) / 62.5) ** 2.8 + (abs(p[:, 1] - 71) / np.where(p[:, 1] < 71, 84, 73)) ** 2.8) ** (1 / 2.8)
    v, f, m = trim(*skin_, np.min([outline(skin_[0]) * 60 + .8 * noise(*skin_[0].T, 9, 62), 96 - skin_[0][:, 2] + 1.0 * noise(*skin_[0].T, 7, 63), 61 + .7 * noise(*skin_[0].T, 11, 63) - skin_[0][:, 2] + 40 * smooth(skin_[0][:, 1], 19, 27), skin_[0][:, 1] - 11, 77 + .7 * noise(*skin_[0].T, 11, 66) - skin_[0][:, 2] + 40 * (1 - smooth(abs(skin_[0][:, 0]), 40, 50) * smooth(skin_[0][:, 1], 76, 86)), skin_[0][:, 2] - 12], 0))[:3]        # up the front wall it ends level, and so it does up the side walls behind the broad ligaments
    n, l = flat(pose.RECTUM, v[:, 1], v[:, 2])
    v, f, m = trim(v, f, m, np.max([pose.RECTUM.long - 1.2 - l, np.hypot(v[:, 0], n) - 21, l - pose.RECTUM.long - 6], 0))[:3]         # it ends with the wall of the rectum and does not close its mouth
    bare = np.min([np.minimum(e(v) - .3, np.concatenate([(np.linalg.norm(q[:, None] - mid[None], axis=-1) - np.interp(L_, *np.transpose(walls.TUBE))[None]).min(1) for q in np.array_split(v, 20)]) - .3) for *_, mid, e in inside_it.values()], 0)
    v, f, m = without_crumbs(*trim(v, f, m, bare)[:3], share=.02)            # ovary and tube stand free
    share_ = np.clip(under - leaf, -3, 3)                                    # evened out, so that lining and ligament part along a smooth line and not in shreds
    for k in (0, 1, 2) * (9 if ROUGH < 2 else 3):
        share_ = (np.roll(share_, 1, k) + 2 * share_ + np.roll(share_, -1, k)) / 4
    sheets_, rest = islands_over(*split((v, f, m), cbox.at(share_, v)))
    rest, sheets_ = evened(*(without_crumbs(*without_slivers(*q, 1.8), share=.02) for q in (rest, sheets_)), int(24 / ROUGH ** 2), cbox, both)
    on_picture = np.concatenate([rest[0], laid_flat(*rest[:2])], 1)
    for side in (1, -1):
        v, f, m = without_crumbs(*trim(*sheets_, side * sheets_[0][:, 0])[:3], share=.03)
        pair(side, 'Broad ligament', 'wet skin', v, f, m, uv=laid_flat(v, f))
        for path in rims(f):                                                 # its edge: a hairline beside the sheet, not round it, which would darken it
            c, n_ = v[path], m[path]
            c = c + .1 * unit(np.cross(along(c), n_))
            for _ in range(int(12 / ROUGH)):
                c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
            on_cord = (beside(*inside_it[side][1][1])(c) < 1.8) | (inside_it[side][3](c) < 7)       # round the round ligament or beside the ovary it would look like a loose thread
            for k in np.split(np.arange(len(c)), np.flatnonzero(np.diff(on_cord)) + 1):
                if not on_cord[k[0]] and len(k) > 5 and np.linalg.norm(np.diff(c[k], axis=0), axis=1).sum() > 20:       # nor round every small gap
                    pair(side, 'Broad ligament', 'sheet edge', *tube(c[k[np.unique(np.linspace(0, len(k) - 1, max(6, int(len(k) * ROUGH / 2.5))).astype(int))]], .10, 4))
        v, f, m, line = trim(on_picture, *rest[1:], side * rest[0][:, 0])
        v, uv_ = v[:, :3].copy(), v[:, 3:]
        v[line, 0] = 0
        flat_ = m * np.stack([1 - np.exp(-(v[:, 0] / 1.5) ** 2), np.ones(len(v)), np.ones(len(v))], 1)
        d = layer(f, v, v - (.5 + .4 * np.exp(-(v[:, 0] / 1.2) ** 2))[:, None] * unit(flat_), uv=uv_)       # toward the cut it is thicker, so that its edge shows: a fine bright line
        ways, k = {}, len(v)
        for a_, b_ in line.tolist():
            ways.setdefault(a_, []).append(b_)
            ways.setdefault(b_, []).append(a_)
        while any(ways.values()):
            start = min((q for q in ways if ways[q]), key=lambda q: len(ways[q]))
            path = [start]
            while ways[path[-1]]:
                path.append(ways[path[-1]].pop())
                ways[path[-1]].remove(path[-2])
            CORNERS.update(d['v'][q + j].tobytes() for q in path[::3] for j in (0, k))
        at_cut, below = np.isin(d['f'] % k, line).all(1) & (d['f'] < k).any(1) & (d['f'] >= k).any(1), (d['f'] >= k).all(1)
        for tissue, which, more in (('under skin', below, {}), ('wet skin', ~below & ~at_cut, {'uv': d['uv']}), ('skin edge', at_cut, {})):       # its underside is a shape of its own and comes first: clear stuff is drawn in the order it is written down
            used, f = np.unique(d['f'][which], return_inverse=True)
            lay(side, 'peritoneum', 'Peritoneum', NEAR, tissue, d['v'][used], f.reshape(-1, 3), np.tile([-side, 0., 0], (len(used), 1)) if tissue == 'skin edge' else d['normal'][used], **{q: a_[used] for q, a_ in more.items()})
    say('clear skin done')

    # ================================================================ how far the model is from the coordinates it is built on (pose.SEEN), measured on the model itself
    in_, n, s = {k: at_plane[k] < 0 for k in ('uterus', 'space', 'bore', 'gut')}, at_plane['n'], at_plane['s']
    spot = lambda mask, by: tuple(q[np.unravel_index(np.argmax(np.where(mask, by, -1e9)), py.shape)] for q in (py, pz))
    free_ = in_['space'] & ~in_['uterus'] & (flat(pose.VAGINA, py, pz)[1] >= 0)
    pipe_ = curve(np.concatenate([[(0, 60, 14)], pose.URETHRA]), 400)
    at_neck = pipe_[np.argmax(ubox.at(bag, pipe_) > -3)]
    bend = pose.RECTUM.bend(np.stack([0 * (l := np.linspace(14, 42, 200)), 0 * l, l], 1))
    slit_ = in_['bore'] & (at_plane['water'] < .1) & (pz < pz[in_['bore'] & (at_plane['water'] < .1)].min() + .6)
    got = {'opening of the vagina': spot(free_, -pz), 'front vault': spot(free_ & (n < 0) & (s > OS), pz), 'back vault': spot(free_ & (n > 0) & (s > OS), pz), 'outer opening of the neck': LIFE.bend(np.array([[0, 0, OS]]))[0, 1:],
           'inner opening of the neck': LIFE.bend(np.array([[0, 0, NECK_TOP]]))[0, 1:], 'top of the uterus': spot(in_['uterus'], s - .02 * abs(n)), 'neck of the bladder': at_neck[1:], 'opening of the urethra': (py[slit_].mean(), pz[slit_].mean()), 'bend of the rectum': bend[bend[:, 1].argmin(), 1:]}
    for name, (a, b) in pose.SEEN.items():
        say(f'  {name}: here ({got[name][0]:.0f}, {got[name][1]:.0f}), source ({a}, {b}), {np.hypot(got[name][0] - a, got[name][1] - b):.1f} mm apart')
    np.savez_compressed(f'{HERE}/tmp/middle.npz', **{k: q.astype(np.float16) for k, q in at_plane.items()}, first=MIDDLE[:2], step=.25)
    subprocess.run([shutil.which('python3') or '/usr/bin/python3', f'{HERE}/paint.py'] + os.environ.get('PELVIS_PAINT', '').split(), check=True, env={k: v for k, v in os.environ.items() if not k.startswith('PYTHON')})
    say('pictures painted')
