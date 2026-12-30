"""The pancreas page: what the kit is given (models/inside/prepare.py), and what the page says about it (models/inside/make_manifest.py)."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = f'{HERE}/tmp'
SOURCES, RULES = [], []
CREDIT = 'Outline of the gland, course of the duodenum, ducts and large vessels after BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html); remodeled and painted. Everything else modeled for this page.'
ISLET, ACINI, VESSELS, DUCTS, GLAND, BOWEL = 'Pancreatic islet', 'Pancreatic acini', 'Vessels', 'Ducts', 'Pancreas', 'Duodenum'
FIVE = ('head', 'uncinate-process', 'neck', 'body', 'tail')
FRONTS = [f'{k}-front' for k in FIVE if k != 'uncinate-process']
ARTERIES = ('splenic-artery', 'gastroduodenal-artery', 'pancreaticoduodenal-arteries', 'superior-mesenteric-artery', 'dorsal-pancreatic-artery', 'great-pancreatic-artery', 'tail-artery')
VEINS = ('portal-vein', 'splenic-vein', 'superior-mesenteric-vein', 'pancreaticoduodenal-veins')
IN_DUCTS = ('pancreatic-duct', 'accessory-duct', 'bile-duct', 'major-papilla', 'major-papilla-front', 'minor-papilla')
GROUPS = [ISLET, ACINI, VESSELS, DUCTS, GLAND, BOWEL]
GROUP = {**dict.fromkeys([*FIVE, *ARTERIES, *VEINS, 'duodenum'], VESSELS), **dict.fromkeys(FRONTS, GLAND), **dict.fromkeys(IN_DUCTS, DUCTS), 'duodenum-front': BOWEL}
GROUP |= {**dict.fromkeys(('acini', 'acinar-cells', 'zymogen-granules', 'intercalated-duct'), ACINI), **dict.fromkeys(('beta-cells', 'alpha-cells', 'delta-cells', 'islet-capillaries'), ISLET)}
LOBULE, ISLE = [k for k, g in GROUP.items() if g == ACINI], [k for k, g in GROUP.items() if g == ISLET]
NAME = {k: d['name'] for k, d in json.load(open(f'{HERE}/../../../research/inside/parts-to-describe.json'))['pancreas'].items()}
SHORT = {f'{k}-front': NAME[k].split(' of the ')[0].replace('duodenal ', '') for k in (*FIVE, 'duodenum', 'major-papilla')}
NAME.update({f'{k}-front': f'{NAME[k]}, front half' for k in (*FIVE, 'duodenum', 'major-papilla')})
TUBE = {'artery': ('artery red', 'artery cut', 'artery hollow'), 'vein': ('portal violet', 'vein cut', 'vein hollow'), 'duct': ('duct pale', 'duct cut', 'duct hollow'), 'bile': ('bile green', 'bile cut', 'bile hollow')}


MIDDLE = np.array([8., -118, 914])                                           # where the two enlarged views stand: well below the organ, or the kit would bake their shade onto it
BELOW = np.array([0., 0, -128])                                              # and the islet below the lobule, so that both can be seen together


def make(add):
    def put(pid, tissue, z, key, uv=False, at=0):
        add(pid, NAME[pid], GROUP[pid], tissue, (z[f'{key}/v'].astype(float) + at) / 1000, z[f'{key}/f'], uv=z[f'{key}/u'].astype(float) if uv else None, normal=z[f'{key}/n'].astype(float))
    z = np.load(f'{TMP}/skin.npz')
    for k in sorted({k.split('/')[0] for k in z.files}):
        put(k, 'gland skin', z, k, True)
    z = np.load(f'{TMP}/bowel.npz')
    for k in sorted({k.split('/')[0] for k in z.files}):
        put(*k.split(':'), z, k, True)
    z = np.load(f'{TMP}/tubes.npz')
    for k in sorted({k.split('/')[0] for k in z.files}):
        pid, kind, i = k.split(':')
        put(pid, TUBE[kind][int(i)], z, k)
    z = np.load(f'{TMP}/papilla.npz')
    for k in sorted({k.split('/')[0] for k in z.files}):
        put(k.split(':')[0], k.split(':')[1], z, k)
    z = np.load(f'{TMP}/cells.npz')
    for k in sorted({k.split('/')[0] for k in z.files}):
        put(k.split(':')[0], k.split(':')[1], z, k, f'{k}/u' in z.files, MIDDLE + BELOW * (GROUP[k.split(':')[0]] == ISLET))


TISSUE = {
    'gland skin': ['#ffffff', .30, 1, f'{TMP}/gland.png'], 'bowel wall': ['#ffffff', .30, 1, f'{TMP}/bowel.png'], 'bowel lining': ['#ffffff', .42, 1, f'{TMP}/bowel.png'],
    'cell skin': ['#ffffff', .36, 1, f'{TMP}/cells.png'], 'nucleus': ['#4b2f6b', .75], 'grain': ['#c4315f', .70], 'capillary': ['#c23a34', .30], 'capillary cut': ['#e2a294', .45], 'capillary hollow': ['#6e1d18', .5],
    'artery red': ['#b8362f', .32], 'artery cut': ['#e2a294', .45], 'artery hollow': ['#6e1d18', .5], 'portal violet': ['#7b5ea3', .32], 'vein cut': ['#c3a9d0', .45], 'vein hollow': ['#46325f', .5],
    'duct pale': ['#eadfce', .34], 'bile green': ['#6f7f3a', .32], 'bile cut': ['#c2c691', .45], 'bile hollow': ['#3c461d', .5],
    'papilla': ['#d9785f', .30], 'papilla rim': ['#c23a28', .28], 'papilla cut': ['#e9b79c', .42], 'channel': ['#c9a24a', .34], 'duct cut': ['#fbf5ea', .45], 'duct hollow': ['#7d6548', .5], 'duct lining': ['#d3bd9b', .42], 'bile lining': ['#8f9a4e', .42]}
GLANDS = 'The lobules, the fine vessels in the grooves and the fat are drawn by rule, 2 to 8 mm (0.1 to 0.3 in) wide. Real lobules measure 1 to 10 mm (PA3). '
KIND = 'Part of the enlarged islet. Its color is a code. 176 cells stand for about 1,560, so each is drawn about twice as wide as it is. '
LOB = 'Part of the enlarged wedge of a lobule, drawn about 700 times larger than life. Its color is a code. '
NOTE = {  # what each sheet needs beside it; the numbers of this model come from check.py
    'head': GLANDS + 'With the uncinate process the head is 5.7 cm (2.2 in) high here, a little more than the average on this sheet, and about 2 cm (0.8 in) from front to back.',
    'uncinate-process': GLANDS + 'It reaches behind the superior mesenteric vein and artery here. How far it reaches to the left differs from person to person.',
    'neck': GLANDS + 'The neck was thinned from behind for this page, to 11 to 14 mm (0.4 to 0.6 in), so that the portal vein lies in a groove. Where head, neck and body part is a convention: nothing in the gland marks it.',
    'body': GLANDS + 'It is 16 mm (0.6 in) from front to back here, more than the average on this sheet.',
    'tail': GLANDS + 'The tail was thickened for this page to about 15 mm (0.6 in). Averages differ: 21 mm in the study on this sheet, 13 mm in another (N1). The spleen, which it reaches, is left out.',
    'pancreatic-duct': 'It is 14.5 cm (5.7 in) long here, because this gland is shorter than most, and narrows from 3.4 to 1.6 mm. The side branches are drawn by rule, at 60 to 90 degrees to the duct. Real ones go on to every lobule.',
    'accessory-duct': 'Drawn open all the way to the minor papilla, 3.7 cm (1.5 in) long and 1.7 mm wide. In many people its end is closed.',
    'bile-duct': 'About 10 cm (3.9 in) of the way from the liver is shown, cut off above, so the piece counts in some of the duct before the bile duct proper. It is 6 mm (0.24 in) wide here. A scan study of 398 people found 6.7 mm on average (N2). Green is a code, the same as on the liver page.',
    'duodenum': 'Both ends are cut off, so about 18 cm (7 in) are shown. The wall is 3 mm thick, which is our choice: BodyParts3D has none. The folds are drawn by rule and stand up to 5 mm high here, lower than on this sheet, because this duodenum is narrow, about 2.1 cm (0.8 in) across. The outside borrows its color from a living stomach.',
    'major-papilla': 'It is 7.5 mm (0.3 in) across and stands about 6 mm above the lining. In a study of bodies it measured 7.6 mm (N3). The shared end of the two ducts is 5 mm long. When the ducts come forward, the front half of the papilla opens, with the last 7 mm of both ducts, so that you can see it. The ring of muscle is left out.',
    'minor-papilla': 'It lies 2 cm (0.8 in) from the major papilla here, higher and further to the front. In a study of bodies the distance was 2 cm on average and the papilla 4 mm across (N3).',
    'splenic-artery': 'Its four loops are our choice: how much it winds differs greatly. Between them it touches the upper edge of the gland. The short trunk it springs from, the celiac trunk, is counted in here, 7.2 mm wide as in a study of bodies (N12), and so are two of its last branches. All are cut off.',
    'gastroduodenal-artery': 'The hepatic artery it springs from is counted in here and cut off on its way to the liver. Its branch to the stomach is left out. The first part of the duodenum, which covers it from in front, is cut off just beside it here.',
    'pancreaticoduodenal-arteries': 'Two arches, the common pattern. They are about 1.6 mm wide in front and 1.4 mm behind. The small branches to the head and the duodenum are drawn by rule.',
    'superior-mesenteric-artery': 'Cut off behind, where it leaves the aorta, and below, before its branches to the intestine.',
    'dorsal-pancreatic-artery': 'One common pattern of several. It springs from the splenic artery here, 2 mm wide.',
    'great-pancreatic-artery': 'One common pattern: many people have no single large branch here.',
    'tail-artery': 'One is drawn. There are often several.',
    'portal-vein': 'It is 11.5 mm (0.45 in) wide here and cut off below the liver. Ultrasound gave the average on this sheet. Scans with contrast dye gave 15.5 mm (N4).',
    'splenic-vein': 'The inferior mesenteric vein, which opens into it, is counted in here and cut off below. Two of its first branches are drawn, not five or six.',
    'superior-mesenteric-vein': 'Cut off below. Its branches from the intestine, colon and stomach are left out.',
    'pancreaticoduodenal-veins': 'Two arches that follow those of the arteries. Their course and width, just under 2 mm, are approximate. The small branches are drawn by rule.',
    'acini': 'The wedge is drawn about 700 times larger than life. It holds 33 acini, three of them cut open. A lobule 3 mm wide would hold more than 100,000 by our reckoning. Each is about 0.035 mm wide in life, read off a photograph (N5). The purple and pink are a code.',
    'acinar-cells': LOB + 'The outer part of each cell is darker, as in stained sections.',
    'zymogen-granules': LOB + 'The grains are drawn larger and fewer than they are. In life they are about 0.0005 mm wide, read off a photograph taken with an electron microscope (N6).',
    'intercalated-duct': LOB + 'The wider ducts that it leads to are counted in here. The width of the ducts is our choice.',
    'beta-cells': KIND + 'They make up 60% of the cells here.',
    'alpha-cells': KIND + 'They make up 30% of the cells here, most of them along the capillaries.',
    'delta-cells': KIND + 'They make up 10% of the cells here, more than on this sheet, so that they can be found.',
    'islet-capillaries': 'Drawn about 700 times larger than life. Only a few of the many capillaries are drawn, 0.006 mm wide in life, and one small artery of 0.01 mm that feeds them. Their course is drawn by rule.'}
NOTE |= {f'{k}-front': NOTE[k] for k in (*FIVE, 'duodenum', 'major-papilla') if k != 'uncinate-process'}
SIZES, COLORS = 'used for sizes only, no text or picture copied', 'used for colors and forms only, no picture copied'
PUBMED, PMC, ARCHIVE = 'https://pubmed.ncbi.nlm.nih.gov/', 'https://pmc.ncbi.nlm.nih.gov/articles/', 'https://archive.org/details/'
BOOKS = [
    ('Comparative sonographic evaluation of the anteroposterior dimensions of the pancreas in diabetics and nondiabetics (Nigerian Journal of Clinical Practice, 2016), abstract', f'{PUBMED}26856277/', f'No open licence found; {SIZES}', 'J. O. Agabi and others: thickness of head, body and tail by ultrasound'),
    ('Determination of Diameter and Angulation of the Normal Common Bile Duct using Multidetector Computed Tomography (Gut and Liver, 2009), abstract', f'{PUBMED}20431765/', f'Licence not checked; {SIZES}', 'J. S. Park and others: width of the bile duct, 398 people'),
    ('Gross morphology of major and minor duodenal papilla: a cadaveric study (National Journal of Clinical Anatomy, 2013)', 'https://doi.org/10.1055/s-0039-3401708', f'CC BY-NC-ND 4.0; {SIZES}', 'Sulochana and others: size, place and distance of both papillae'),
    ('Normal main portal vein diameter measured on CT is larger than the widely referenced upper limit of 13 mm (Abdominal Radiology, 2016), abstract', f'{PUBMED}27251734/', f'No open licence found; {SIZES}', 'E. R. Stamm and others: width of the portal vein'),
    ('Quantitative analysis of human adult pancreatic histology reveals separate fatty and fibrotic phenotypes in type 2 diabetes (Diabetologia, 2025), Fig. 1', 'https://doi.org/10.1007/s00125-025-06547-8', f'CC BY 4.0; {COLORS}', 'N. J. Dyson and others: fat and cut face of a donor pancreas, width of the acini'),
    ('Development and validation of a quantitative electron microscopy score to assess acute cellular stress in the human exocrine pancreas (Journal of Pathology: Clinical Research, 2021), Fig. 1 B4', f'{PMC}PMC7869933/', f'Licence not checked; {SIZES}', 'N. Kattner and others: width of the grains, read off the scale bar'),
    ('Multifocal Insulinoma in Pancreas and Effect of Intraoperative Ultrasonography (Case Reports in Surgery, 2015), Fig. 4', 'https://doi.org/10.1155/2015/375124', f'CC BY 3.0; {COLORS}', 'E. Borazan and others: surface of the pancreas of a living person'),
    ('Impact of Duodenal Papilla Morphology on the Success of Transpancreatic Precut Sphincterotomy (Journal of Clinical Medicine, 2024), Fig. 1', 'https://doi.org/10.3390/jcm13226940', f'CC BY 4.0; {COLORS}', 'Y. P. Chen and others: papilla and lining of the duodenum of living people'),
    ('Atlas and Text-book of Human Anatomy, volume 2 (1906), Fig. 392', f'{ARCHIVE}atlasandtextboo01thomgoog', f'Public domain in the United States; {COLORS}', 'J. Sobotta, edited by J. P. McMurrich: ducts laid bare, duodenum opened'),
    ('Human Anatomy, Including Structure and Development and Practical Considerations (1907), Fig. 1461 and page 1735', f'{ARCHIVE}humananatomyincl00pierrich', f'Public domain in the United States; {COLORS}', 'G. A. Piersol (ed.) (Philadelphia: J. B. Lippincott, 1907): gland in place, lobules, acinar cells'),
    ('Quantitative analysis of cell composition and purity of human pancreatic islet preparations (Laboratory Investigation, 2010)', f'{PMC}PMC2966538/', f'Licence not checked; {SIZES}', 'A. Pisania and others: number of cells in an islet'),
    ('The Celiac Trunk and Its Anatomical Variations: A Cadaveric Study (Journal of Clinical Medicine Research, 2018)', f'{PMC}PMC5827917/', f'Licence not checked; {SIZES}', 'D. F. Pinal-Garcia and others: width of the celiac trunk')]
SMOOTH = dict(mottle=.05, over=2, relief=.03, fine=.6)
PAGE = {
    'order': 13.75, 'title': 'The human pancreas', 'kicker': 'In place', 'blurb': 'The gland behind the stomach, with its ducts and vessels, down to its cells.', 'short': SHORT,
    'context': .08, 'camera': {'azimuth': -8, 'elevation': 16, 'fov': 24}, 'apartView': {'azimuth': -8, 'elevation': 12},
    'appears': {ACINI: ACINI, ISLET: ISLET}, 'clears': {BOWEL: DUCTS, GLAND: VESSELS, DUCTS: VESSELS, VESSELS: ACINI, ACINI: ISLET},
    'groups': [g for g in GROUPS if g in GROUP.values()],
    'label': ['head-front', 'body-front', 'tail-front', 'duodenum-front', 'portal-vein', 'splenic-artery', 'bile-duct', 'splenic-vein', 'superior-mesenteric-vein', 'superior-mesenteric-artery', 'pancreatic-duct', 'accessory-duct', 'major-papilla', 'minor-papilla', 'gastroduodenal-artery', 'pancreaticoduodenal-arteries', 'pancreaticoduodenal-veins',
              'head', 'neck', 'body', 'tail', 'uncinate-process', 'duodenum', *LOBULE, *ISLE],
    'explode': {BOWEL: [-97, -20, -86], GLAND: [0, -10, 92], DUCTS: [0, -40, -290], 'major-papilla-front': [-13, -46, -293], VESSELS: [0, 0, 0], ACINI: [0, 0, 4], ISLET: [0, 0, 100],
                **dict.fromkeys(('head', 'uncinate-process', 'duodenum'), [-6, 0, -107]), 'neck': [65, 0, -75], 'body': [30, 0, -130], 'tail': [38, 0, -130]},      # below the vessels, or a phone would cut them off
    'wide': {BOWEL: [-134, -20, 0], DUCTS: [0, -40, -190], 'major-papilla-front': [-13, -46, -193],                                          # beside it, not below
             **dict.fromkeys(('head', 'uncinate-process', 'duodenum'), [-77, 0, 0]), 'neck': [36, 0, -46], 'body': [41, 0, -50], 'tail': [47, 0, -50]},
    'turn': {'major-papilla-front': [[.2, 0, 1], 150, [-46, -124, 1020]], 'duodenum-front': [[0, 0, 1], 180, [-18, -135, 1030]], **dict.fromkeys(FRONTS, [[1, 0, 0], 180, [0, -135, 1055]])},
    'same': {f'{k}-front': f'left-{k}' for k in (*FIVE, 'duodenum', 'major-papilla') if k != 'uncinate-process'},
    'status': {'all': 'reconstruction'},
    'chips': {'Gland': {'parts': [*FIVE, *FRONTS]}, 'Ducts': {'parts': [*IN_DUCTS]}, 'Duodenum': {'parts': ['duodenum', 'duodenum-front', 'major-papilla', 'major-papilla-front', 'minor-papilla'], 'through': ['duodenum-front'], 'view': {'azimuth': -34, 'elevation': 10}}, 'Vessels': {'parts': [*ARTERIES, *VEINS]}, 'Cells': {'parts': [*LOBULE, *ISLE]}},
    'tissue': {'gland skin': dict(mottle=0, over=2, relief=.16, fine=.5), 'bowel wall': dict(mottle=0, over=2, relief=.10, fine=.4), 'bowel lining': dict(mottle=0, over=2, relief=.07, fine=.3, shine=.45), **{k: dict(mottle=.10, over=5, relief=.10, fine=1.1) for k in ('artery red', 'portal violet', 'bile green')}, 'duct pale': dict(mottle=.08, over=2, relief=.08, fine=.5),
               **{k: SMOOTH for k in ('artery cut', 'artery hollow', 'vein cut', 'vein hollow', 'bile cut', 'bile hollow', 'papilla rim', 'channel', 'duct cut', 'duct hollow', 'duct lining', 'bile lining', 'nucleus', 'grain', 'capillary', 'capillary cut', 'capillary hollow')}, 'cell skin': dict(mottle=0, over=2, relief=.06, fine=.5), 'papilla': dict(mottle=.12, over=.8, relief=.12, fine=.25), 'papilla cut': dict(mottle=.10, over=.8, relief=.08, fine=.25)},
    'view': {BOWEL: {'azimuth': -34, 'elevation': 10, 'on': ['duodenum', 'duodenum-front', 'head', 'tail'], 'names': ['duodenum-front', 'major-papilla', 'minor-papilla', 'head', 'neck']},
             GLAND: {'azimuth': -5, 'elevation': 12, 'on': [*FIVE, *FRONTS], 'names': ['pancreatic-duct', 'accessory-duct', 'bile-duct', 'head-front', 'body-front', 'tail-front', 'body', 'splenic-artery']},
             DUCTS: {'azimuth': -5, 'elevation': 10, 'on': [*IN_DUCTS], 'names': ['pancreatic-duct', 'accessory-duct', 'bile-duct', 'major-papilla', 'minor-papilla']},
             VESSELS: {'azimuth': -5, 'elevation': 10, 'on': [*ARTERIES, *VEINS, *FIVE, 'duodenum'], 'names': ['portal-vein', 'splenic-vein', 'superior-mesenteric-vein', 'superior-mesenteric-artery', 'splenic-artery', 'gastroduodenal-artery', 'pancreaticoduodenal-arteries', 'pancreaticoduodenal-veins', 'dorsal-pancreatic-artery', 'great-pancreatic-artery']},
             ACINI: {'azimuth': 0, 'elevation': 10, 'on': LOBULE, 'names': LOBULE}, ISLET: {'azimuth': 0, 'elevation': 10, 'on': ISLE, 'names': ISLE}, **dict.fromkeys([*LOBULE, *ISLE], {'azimuth': 0, 'elevation': 10})},
    'note': NOTE,
    'notes': ['The outline and the place of the gland, and the courses of the duodenum, the ducts and the large vessels, are those of BodyParts3D, the man whom the whole body map shows. His gland is nearly smooth there, his bowel a solid body and his ducts and veins too thin. The lobules, the wall, the folds, the papillae, the small branches and the true widths are built for this page from published measurements, drawings and photographs.',
              'This gland is a little smaller than most. Its duct measures 14.5 cm (5.7 in), against 16.5 cm (6.5 in) on average (PA16).',
              'Drawn by rule, not taken from one person: the lobules, the fat, the fine red vessels, the folds of the duodenum, the side branches of the ducts, the loops of the splenic artery and all small branches of the vessels. No two glands are alike.',
              'The wall of the duodenum is 3 mm thick and its layers are colored by eye. That is our choice.',
              'Red, violet and green are a code, the same as on the pages of the liver and the stomach: red for arteries, green for the bile duct, and violet for veins whose blood passes through the liver before it returns to the heart. In life these vessels are paler.',
              'The color of the gland was measured in a photograph of a living person (N7), that of the papilla and the lining in views through an endoscope (N8). The outside of the duodenum borrows its color from the stomach. The cut faces are colored by eye. How the ducts lie follows an atlas of 1906 (N9), how the lobules look one of 1907 (N10).',
              'Each part of the gland but the uncinate process comes in two pieces, so that the front lifts off just before the ducts. A real gland has no such seam.',
              'The enlarged wedge and the enlarged islet are drawings, both about 700 times larger than life, so that they can be compared: the islet is about four times as wide as an acinus. Their colors are a code. They are out of sight until the last two steps of taking apart, and then stand below the place of the organ, one under the other.',
              'In the islet 176 cells stand for about 1,560 (N11). Those that lie wholly inside are left out. The kinds are mixed, as in studies of human islets (PA53, PA55). The often printed picture of a core of beta cells inside a shell of the others is that of a mouse. Two rarer kinds, which make pancreatic polypeptide and ghrelin, are left out.',
              'As the model comes apart, what has been shown makes room: the front of the duodenum clears away when the ducts come forward, and the front of the gland and the ducts when the vessels are freed. Slide back and they return.',
              'Left out: the stomach, the spleen, the liver, the aorta, the vena cava, the peritoneum, the lymph nodes and the nerves. The vessels are cut short where they come from larger ones or lead elsewhere.'],
    'sources': [{'id': f'N{i}', 'title': title, 'url': url, 'licence': licence, 'credit': credit, 'accessed': '2026-12-28'} for i, (title, url, licence, credit) in enumerate(BOOKS, 1)],
}
