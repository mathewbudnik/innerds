"""The liver of the man on the body map, with gallbladder, bile ducts and the vena cava behind it, and one lobule enlarged.

The outside, the course of the large vessels and the gallbladder are BodyParts3D's; the rest is drawn by rule and by eye to measured sizes (research/inside/liver/look.md).
make.sh runs the steps that build the shapes (room, trees, tubes, skins, bile, cover, lobule, each writes tmp/<step>.npz); apart.py lays the pieces out; here they
are only sorted into parts and tissues. Lengths in mm, turned into metres on the way out.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES, RULES = [], []
CREDIT = 'Liver, gallbladder, ducts and large vessels after BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html); cut, smoothed, rebuilt in part and painted. The lobule drawn by rule after figure 1444 of Human Anatomy, edited by G. A. Piersol, 1907.'
LOBULE, PORTAL, ARTERY, VEINS, SEGMENTS, GALL, OUTER = 'Lobule', 'Portal vein', 'Artery and ducts', 'Hepatic veins', 'Segments', 'Gallbladder', 'Capsule and ligaments'
PIECES = ['', 'caudate-lobe', 'segment-2', 'segment-3', 'segment-4a', 'segment-4b', 'segment-5', 'segment-6', 'segment-7', 'segment-8']
NAME = {
    'caudate-lobe': ('Caudate lobe (segment 1)', VEINS), 'segment-4b': ('Segment 4b (quadrate lobe)', SEGMENTS), 'bare-area': ('Bare area', SEGMENTS), **{k: (k.capitalize().replace('-', ' '), SEGMENTS) for k in PIECES[2:] if k != 'segment-4b'},
    'portal-vein': ('Portal vein and its branches', PORTAL), 'hepatic-artery': ('Hepatic artery and its branches', ARTERY), 'bile-ducts': ('Bile ducts', ARTERY), 'hepatic-veins': ('Hepatic veins', VEINS), 'vena-cava': ('Inferior vena cava', VEINS),
    'gallbladder': ('Gallbladder', GALL), 'gallbladder-front': ('Gallbladder, the half that swings open', GALL),
    'capsule': ('Capsule', OUTER), 'falciform-ligament': ('Falciform ligament', OUTER), 'round-ligament': ('Round ligament', OUTER), 'coronary-ligament': ('Coronary and triangular ligaments', OUTER),
    'lobule': ('A liver lobule, enlarged', LOBULE), 'liver-cells': ('Plates of liver cells', LOBULE), 'sinusoids': ('Sinusoids', LOBULE), 'central-vein': ('Central vein', LOBULE), 'portal-triads': ('Portal triads', LOBULE), 'bile-canaliculi': ('Bile canaliculi', LOBULE),
}
CODE = {'portal': '#7b5ea3', 'artery': '#b8362f', 'duct': '#6f7f3a', 'vein': '#3c66a6'}      # as on the body map
TISSUE = {
    'liver skin': ['#833f3f', .3], 'bare skin': ['#a88781', .72], 'shred': ['#bb9c94', .66], 'liver cut': ['#99584a', .34], 'liver rim': ['#bd8570', .45], 'sheath': ['#d3ab8c', .5], 'pinhole': ['#4a1812', .6],
    'vein bed': ['#6e3329', .45], 'portal bed': ['#33244f', .45], 'artery bed': ['#54130f', .45], 'duct bed': ['#36421a', .45],
    **{f'{k} tube': [c, .35] for k, c in CODE.items()}, 'cut wall': ['#f0d3b4', .42], 'portal hollow': ['#5d467c', .5], 'artery hollow': ['#8a2a25', .5], 'duct hollow': ['#5c6a30', .5], 'vein hollow': ['#2f5082', .5],
    'gall skin': ['#ffffff', .27, 1, f'{HERE}/tmp/gall.png'], 'gall lining': ['#ffffff', .3, 1, f'{HERE}/tmp/lining.png'], 'gall cut': ['#ecc9b4', .42], 'gall vessel': ['#93405a', .4],      # painted by bile.py
    'film': ['#d3aab0', .2, .3], 'fold': ['#e2ccc8', .5, .5], 'fold edge': ['#dfc4bf', .5], 'cord': ['#cd8a78', .42], 'cord cut': ['#e9c6a6', .5],
    'cell': ['#c77858', .5], 'nucleus': ['#6b3148', .45], 'blood': ['#7a2c1c', .34], 'blood floor': ['#4a170f', .55], 'bile net': ['#8fa23f', .4], 'lobule side': ['#b06c50', .6], 'fibers': ['#f2d3a3', .6],
}
PMC, PUBMED = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC', 'https://pubmed.ncbi.nlm.nih.gov/'
MEASURED = [  # where the sizes come from that the shapes do not give; on the page they are S1, S2 and so on, in this order
    ('Reference values of liver volume in Caucasian population and factors influencing liver size (European Journal of Radiology, 2018)', PUBMED + '30150048/', 'M. L. Kromrey and others: volume of the liver in healthy adults (abstract read)'),
    ('Anatomical study on the morphology and blood supply of the falciform ligament and its clinical significance (Surgical and Radiologic Anatomy, 2004)', PUBMED + '14586564/', 'X. P. Li and others: length and width of the falciform ligament (abstract read)'),
    ('All about portal vein: a pictorial display to anatomy, variants and physiopathology (Insights into Imaging, 2019)', PMC + '6428891/', 'C. Carneiro and others: width and length of the portal vein on CT scans'),
    ('The anatomy of the common hepatic artery: computed tomography angiography analysis (Folia Morphologica, 2026)', PUBMED + '41257503/', 'J. Gliwa and others: width of the common hepatic artery (abstract read)'),
    ('Cystic Artery: Morphological Study and Surgical Significance (Anatomy Research International, 2016)', PMC + '5086348/', 'U. Dandekar and K. Dandekar: length and width of the artery of the gallbladder'),
    ('Relationship of the Presence of the Inferior Right Hepatic Vein with the Right Hepatic Vein Diameter and CT Liver Volumetry (Indian Journal of Radiology and Imaging, 2023)', PMC + '10289848/', 'E. Gundogdu and others: width of the right hepatic vein'),
    ('Anatomy of retrohepatic segment of inferior vena cava and termination of hepatic veins (Indian Journal of Gastroenterology, 2009)', PUBMED + '20177869/', 'S. D. Joshi and others: width of the vena cava behind the liver and of the mouths of the hepatic veins (abstract read)'),
    ('Surgical Considerations of the Cystic Duct and Heister Valves (Surgery Journal, 2015)', PMC + '5530626/', 'L. N. Pina and others: length, width and folds of the cystic duct'),
    ('Anatomical Variations of the Gallbladder and Bile Ducts: An MRI Study (International Journal of Hepatology, 2024)', PMC + '11512644/', 'K. Yason and others: width of the common bile duct'),
    ('Relationship of gallbladder contour, fasting volume and emptying to body size indices in normal subjects and patients with gallstones (Digestion, 1995)', PUBMED + '8549883/', 'N. C. Gourtsoyiannis and others: volume of the gallbladder in living people who had not eaten (abstract read)'),
    ('Ultrasonographic Measurements of the Liver, Gallbladder, and Hepatic Vessels among University-aged Youth in Baghdad, Iraq (Journal of Medical Ultrasound, 2025)', PMC + '12758875/', 'A. S. A. Khammas and others: thickness of the wall of the gallbladder'),
    ('Mapping the true 3D architecture: Quantitative morphological diversity of human hepatic functional unit revealed by fluorescence micro-optical section tomography (Tissue and Cell, 2027)', PUBMED + '42721758/', 'N. Chen and others: length of a lobule (abstract read)'),
    ('Histological and Molecular Evaluation of Liver Biopsies: A Practical and Updated Review (International Journal of Molecular Sciences, 2025)', PMC + '12387026/', 'J. H. Choi and others: plates one cell thick, width of the bile canaliculi'),
    ('Human Anatomy (1907)', 'https://archive.org/details/humananatomyincl00pierrich', 'Edited by George A. Piersol: the drawing the lobule follows (figure 1444), the start of its central vein, width of the first branches of the portal vein, meshes of the lining of the gallbladder, the folds round the bare area'),
    ('Text-book of Anatomy (1902)', 'https://archive.org/details/b21458856', 'Edited by D. J. Cunningham: depth of the cleft of the round ligament, size of the bare area'),
]
# ------------------------------------------------------------------ the page
placed = json.load(open(f'{HERE}/apart.json')) if os.path.exists(f'{HERE}/apart.json') else {'explode': {}, 'wide': {}, 'turn': {}}
SMOOTH = dict(mottle=.05, over=4, relief=.05, fine=.8)
CLEAR = dict(mottle=0, over=1, relief=0, fine=1)
TINT = {'caudate-lobe': '#8a5878', 'segment-2': '#f0b48c', 'segment-3': '#a8607c', 'segment-4a': '#e88a80', 'segment-4b': '#f3cdb0', 'segment-5': '#9e5c50', 'segment-6': '#d9b0d0', 'segment-7': '#d07a48', 'segment-8': '#f0d9a0'}      # washed over them in their own layer only, by eye: neighbors differ in how light they are
CUT = ['segment-2', 'segment-3', 'segment-4a', 'segment-4b', 'segment-5', 'segment-6', 'segment-7', 'segment-8']
PAGE = {
    'title': 'The human liver', 'order': 13.4, 'kicker': 'With gallbladder', 'blurb': 'The liver with its gallbladder, vessels and ducts.',
    'camera': {'azimuth': -8, 'elevation': 14, 'fov': 24}, 'apartView': {'azimuth': 0, 'elevation': 8}, 'context': .1,
    'groups': [LOBULE, PORTAL, ARTERY, VEINS, SEGMENTS, GALL, OUTER],
    'view': {
        OUTER: {'azimuth': 172, 'elevation': 30, 'on': [*CUT, 'caudate-lobe', 'vena-cava'], 'names': ['bare-area', 'vena-cava', 'caudate-lobe', 'segment-7', 'segment-2']},
        GALL: {'azimuth': 0, 'elevation': -58, 'on': [*CUT, 'gallbladder', 'gallbladder-front'], 'names': ['gallbladder', 'bile-ducts', 'segment-4b', 'segment-6', 'segment-3', 'hepatic-artery', 'portal-vein', 'caudate-lobe']},
        SEGMENTS: {'azimuth': 0, 'elevation': 8, 'on': [*CUT, 'portal-vein'], 'names': CUT},
        VEINS: {'azimuth': 0, 'elevation': 8, 'on': ['hepatic-veins', 'vena-cava', 'caudate-lobe', 'portal-vein'], 'names': ['hepatic-veins', 'vena-cava', 'caudate-lobe', 'portal-vein']},
        ARTERY: {'azimuth': 0, 'elevation': 8, 'on': ['hepatic-artery', 'bile-ducts', 'portal-vein'], 'names': ['hepatic-artery', 'bile-ducts', 'portal-vein']},
        **dict.fromkeys(('portal-vein', 'hepatic-artery', 'bile-ducts', 'hepatic-veins'), {'azimuth': -8, 'elevation': 14, 'through': ['segments']}),      # chosen, a tree shows whole: no segment stays solid before its main fork
        LOBULE: {'azimuth': 0, 'elevation': 8, 'on': ['lobule'], 'names': ['central-vein', 'portal-triads', 'liver-cells', 'sinusoids', 'bile-canaliculi']},
    },
    'label': ['falciform-ligament', 'gallbladder', 'round-ligament', 'segment-8', 'vena-cava', 'lobule', 'portal-vein', 'hepatic-veins', 'bile-ducts', 'hepatic-artery', 'segment-5', 'segment-6', 'segment-2', 'segment-7', 'segment-4a', 'segment-4b', 'segment-3', 'caudate-lobe', 'bare-area', 'coronary-ligament', 'capsule',
              'central-vein', 'portal-triads', 'liver-cells', 'sinusoids', 'bile-canaliculi'],
    'short': {'caudate-lobe': 'Caudate lobe', 'segment-4b': 'Segment 4b', 'portal-vein': 'Portal vein', 'hepatic-artery': 'Hepatic artery', 'coronary-ligament': 'Coronary ligament', 'vena-cava': 'Vena cava', 'lobule': 'Lobule, enlarged', 'liver-cells': 'Liver cells'},
    # 'unlined': a line round every twig would cover the color of a chosen tree; in the lens the line is drawn all the same, because the trees lie inside the closed liver
    'explode': {PORTAL: [0, 0, 0], **placed['explode']}, 'wide': placed['wide'], 'turn': placed['turn'],
    'appears': [LOBULE], 'on': {'bare-area': 'segment-7', **dict.fromkeys(('liver-cells', 'sinusoids', 'central-vein', 'portal-triads', 'bile-canaliculi'), 'lobule')}, 'unlined': ['bile-canaliculi', 'portal-vein', 'hepatic-artery', 'bile-ducts', 'hepatic-veins'], 'same': {'gallbladder-front': 'gallbladder'},
    'chips': {'Segments': {'parts': [*CUT, 'caudate-lobe'], 'detail': 'Nine pieces, eight segments', 'tints': TINT, 'view': {'azimuth': -8, 'elevation': 30}}, 'Vessels': {'parts': ['portal-vein', 'hepatic-artery', 'hepatic-veins', 'vena-cava'], 'detail': 'Two in, one out'},
              'Bile': {'parts': ['bile-ducts', GALL], 'detail': 'Ducts and gallbladder'}, 'Ligaments': {'parts': ['falciform-ligament', 'round-ligament', 'coronary-ligament', 'capsule', 'bare-area'], 'detail': 'Folds, a cord and the film'}, 'Lobule': {'parts': [LOBULE], 'detail': 'One unit, enlarged'}},
    'tissue': {
        'liver skin': dict(mottle=.17, over=7, relief=.12, fine=1.1, fields=[1.7, .25], ink='#54221f', shine=.8), 'liver cut': dict(mottle=.26, over=4, relief=.5, fine=.7, fields=[1.7, .85], ink='#581e10', shine=.8), 'bare skin': dict(strands=[3.4, 1.1], second='#833f3f', glint=[.10, .08, .07], shine=.45),
        'gall skin': dict(mottle=0, over=6, relief=.06, fine=.8), 'gall lining': dict(mottle=0, over=3, relief=.16, fine=.35), 'gall cut': dict(mottle=.06, over=1.5, relief=.08, fine=.3),
        'film': {**CLEAR, 'clear': [.24, .62], 'sunk': .28, 'relief': .1, 'fine': 1.3}, 'fold': {**CLEAR, 'clear': [.58, .9], 'mottle': .14, 'over': 3, 'relief': .12}, 'fold edge': SMOOTH, 'cord': dict(mottle=.16, over=2.4, relief=.16, fine=.8), 'cord cut': dict(mottle=.08, over=.5, relief=.15, fine=.35, fields=[.7, .4], ink='#c08a72'),
        'cell': dict(mottle=.10, over=1.6, relief=.10, fine=.35), 'lobule side': dict(mottle=.08, over=3, relief=.16, fine=.6, fields=[3.6, .5], ink='#6d3322'), 'fibers': dict(mottle=.12, over=1.2, relief=.3, fine=.35),
        'sheath': dict(mottle=.14, over=1.4, relief=.22, fine=.35),
        **{f'{k} bed': dict(strands=[60, 45], second=pale, glint=[0, 0, 0], shine=.35) for k, pale in (('vein', '#e2ab96'), ('portal', '#8468ad'), ('artery', '#b03a32'), ('duct', '#7b8c42'))},
        **{f'{k} tube': dict(mottle=.10, over=5, relief=.10, fine=1.1) for k in CODE},
        **{k: SMOOTH for k in ('liver rim', 'pinhole', 'shred', 'cut wall', 'portal hollow', 'artery hollow', 'duct hollow', 'vein hollow', 'gall vessel', 'nucleus', 'blood', 'blood floor', 'bile net')},
    },
    'status': {'all': 'approximate', **dict.fromkeys(('portal-vein', 'hepatic-artery', 'hepatic-veins', 'vena-cava', 'bile-ducts'), 'false-colour'), **dict.fromkeys(('lobule', 'liver-cells', 'sinusoids', 'central-vein', 'portal-triads', 'bile-canaliculi'), 'schematic')},
    'note': {
        'segment-8': 'In this liver it is the largest too, with 24% of the whole.',
        'segment-7': 'Here it makes up 21% of the liver.',
        'segment-2': 'Here it makes up 7% of the liver, about as much as segment 3 and segment 5. In this model the left hepatic vein lies between it and segment 3: its open bed runs along the cut face. The line toward segment 4 follows the falciform ligament, not that vein.',
        'caudate-lobe': 'Here it makes up about 2% of the liver. The strip of liver behind the porta hepatis, the gate of the liver, was counted to it.',
        'bare-area': 'In this model it is about 7 cm (2.8 in) wide and 8 cm (3.1 in) high at most. Its outline follows drawings in old textbooks and is approximate. The shreds of loose tissue are drawn by eye.',
        'coronary-ligament': 'The lines along which these folds leave the liver follow drawings in old textbooks and are approximate. The folds are cut short, about 1 cm from the liver.',
        'falciform-ligament': 'Drawn to measured sizes (S2): up to 5 cm wide in front, about 1 cm over the top. Its line on the liver is approximate. The long curved edge is where it was cut from the abdominal wall and the diaphragm.',
        'round-ligament': 'The thin cord behind it, in the cleft beside the caudate lobe, is the ligamentum venosum. Both go into the liver and meet at the end of the left portal vein; the way inside is drawn by eye. They leave together here.',
        'capsule': 'Far thicker here than in life, where it is about 0.07 mm (0.003 in) thin (GD1): this film floats half a millimeter above the liver, so that it can be seen. It is shown over the front and the top only, with the sheath that goes in at the porta hepatis, the gate of the liver.',
        'gallbladder': 'This one is about 7 cm (2.8 in) long along its curve and 6 cm (2.4 in) straight, a little short, and takes up about 22 mL, wall and all; its hollow holds about 14 mL. The figures on this sheet are for a full one; in living people who had not eaten, 22 mL was the average (S10). It is cut in two lengthwise. Its inside is drawn yellowish brown, stained by bile, as books show it.',
        'bile-ducts': 'Green is a code. The common bile duct is cut off 6 cm (2.4 in) below the place where the cystic duct joins it; in the body it runs on to the small intestine.',
        'portal-vein': 'Violet is a code, as on the body map. The trunk was widened to 12 mm (S3); beyond the first forks the branches are drawn by rule.',
        'hepatic-artery': 'Red is a code, as on the body map. The thicker first stretch is the common hepatic artery. Beyond the first forks the branches are drawn by rule, each beside a branch of the portal vein.',
        'hepatic-veins': 'Blue is a code, as on the body map. The large veins were widened to about 9 mm (S6), and the left one was drawn anew, because in the scan it lay outside the liver. Here it soon turns into the border between segments 2 and 3 and runs along it, and no large vein lies on the border with segment 4. Some sources draw the border with segment 4 along the left vein itself (G6), others along a smaller one, the umbilical fissure vein (G7). The thin branches are drawn by rule.',
        'vena-cava': 'The piece shown is 12 cm (4.7 in) long, since it goes on a little above and below the liver.',
        'lobule': 'Enlarged about 80 times and simplified. In people lobules are irregular and have no walls of their own; a sharp hexagon is the shape in pigs. The colors are a code. Far fewer cells are drawn than there are.',
        'liver-cells': 'Drawn twice as large as the lobule around them, so that they can be told apart: about 10 from a corner to the middle, not 20.',
        'sinusoids': 'Drawn wider than they are, like the cells beside them. Where the cut runs along a plate of cells, the plate hides them.',
        'bile-canaliculi': 'Drawn about three times wider than they are. Green is a code; the real gaps have no color and no wall of their own.',
        'central-vein': 'It begins about halfway up, as drawn in Piersol\'s anatomy of 1907. Measured against the lobule, it widens from about 0.04 to 0.09 mm on its way down. Blue is a code for blood on its way out. The wide vein below is the one it opens into.',
        'portal-triads': 'Four corners have one vein, one artery and one duct. At the back, one corner has two arteries and two ducts and another has no vein, because corners are uneven in people too. All are about twice as wide as measured, so that you can see that they are hollow. Violet, red and green are the code of the whole page: portal vein, artery and duct.',
    },
    'lenses': [{
        'id': 'flow', 'name': 'Flow', 'icon': 'route', 'reachTitle': 'Flow in this part', 'partsTitle': 'Runs through', 'checked': '2026-12-27',      # its statements are those of liver.json, gone over that day (liver.check.json)
        'intro': 'Blood comes in by two ways and leaves by one. Bile runs the other way, out to the gallbladder and the small intestine.',
        'options': [
            {'id': 'from-the-gut', 'name': 'From the gut', 'detail': 'Portal vein', 'color': '#8f6fc0', 'summary': 'The portal vein brings most of the blood, which has already passed through the stomach, intestines, spleen and pancreas.', 'parts': ['portal-vein'], 'source': 'G24',
             'facts': [{'label': 'Share of blood', 'value': 'About 75% of what the liver receives, but only half of its oxygen', 'source': 'G5'}, {'label': 'Flow', 'value': '13.5 mL a minute per kg (10 people, fasting), so about 945 mL (1 quart) at 70 kg (154 lb)', 'source': 'G25'}]},
            {'id': 'fresh-blood', 'name': 'Fresh blood', 'detail': 'Hepatic artery', 'color': '#d2473d', 'summary': 'The hepatic artery brings oxygen-rich blood from the aorta, about a quarter of all the blood but about half of the oxygen.', 'parts': ['hepatic-artery'], 'source': 'G5',
             'facts': [{'label': 'Comes from', 'value': 'The aorta, by way of the celiac trunk and the common hepatic artery', 'source': 'G1'}, {'label': 'Flow', 'value': '3.5 mL a minute per kg (10 people, fasting), so about 245 mL (8 fl oz) at 70 kg (154 lb)', 'source': 'G25'}]},
            {'id': 'back-to-the-heart', 'name': 'Back to the heart', 'detail': 'Hepatic veins, inferior vena cava', 'color': '#4a78c8', 'summary': 'Three large hepatic veins carry the blood out of the liver into the inferior vena cava, the great vein to the heart.', 'parts': ['hepatic-veins', 'vena-cava'], 'source': 'G5',
             'facts': [{'label': 'Share of outflow', 'value': 'Right about 40%, middle 33%, left 21%', 'source': 'G4'}, {'label': 'Where they end', 'value': 'The left and middle shared one opening into the vena cava in 144 of 160 livers', 'source': 'G27'}]},
            {'id': 'bile', 'name': 'Bile', 'detail': 'Ducts, gallbladder', 'color': '#93a546', 'summary': 'Ducts gather the bile from both halves of the liver and lead it to the small intestine; the gallbladder stores some of it between meals.', 'parts': ['bile-ducts', 'gallbladder', 'gallbladder-front'], 'source': 'G21',
             'facts': [{'label': 'Made each day', 'value': '600 to 1,000 mL (20 to 34 fl oz) of bile', 'source': 'G22'}, {'label': 'Gallbladder', 'value': 'Holds 30 to 50 mL (1 to 1.7 fl oz) of bile in a sac 7 to 10 cm (2.8 to 3.9 in) long', 'source': 'G20'}]}]}],
    'notes': [
        "This is the liver of BodyParts3D, the man the whole body map shows: its outline, size and place, the course of its large vessels and its gallbladder. It takes up 1.4 liters; in healthy adults the average is about that (S1). The liver is cut into pieces here so that you can look inside. It does not come apart like this.",
        'In life no line and no color marks the segments. In the layer of the segments, shown by itself, each has a color of its own to tell them apart: that is a code. The borders were drawn by rule: along the hepatic veins, at the level of the fork of the portal vein, and at the falciform ligament. The planes bend where the vein in them bends. Nine pieces make eight segments, because 4a and 4b are the two halves of segment 4.',
        'Violet, red, blue and green are a code: portal vein, artery, hepatic veins with the inferior vena cava, and bile ducts. In life the walls of all these vessels are pale. That shows where they are cut.',
        'Drawn by rule, not taken from one person: every branch beyond the first forks. The trees grow toward evenly spread points until they fill each segment, the portal vein with an artery and a duct at its side into the middle of the segments, the hepatic veins in the borders between them. They end at about 0.7 mm (0.03 in) wide; real ones go on to far thinner twigs.',
        'The large vessels and ducts were set to measured widths: portal vein 12 mm (S3) with branches of 10 and 9 mm (S14), common hepatic artery 5.5 mm (S4), cystic artery 1.6 mm (S5), hepatic veins about 9 mm (S6) with mouths of 15 and 12 mm (S7), cystic duct 4.5 mm (S8), common bile duct 5 mm (S9).',
        'On the cut faces a hepatic vein is a bare hole that stays open, and a branch of the portal vein lies in a pale sheath with an artery and a duct (G36). They lie where the trees cross the cut. Where a large vessel runs along the cut, each piece keeps half of its bed.',
        'The gallbladder was enlarged 1.1 times and turned a little, so that it lies between segments 4b and 5 and takes up about 22 mL, the average measured in living people who had not eaten (S10). Its wall, 2 mm thick, its lining with meshes of 1 to 2 mm, the folds in its neck and the six crescent folds in the cystic duct were built after measurements and drawings (S8, S11, S14, G38). The scan has none of them.',
        'The cleft of the round ligament, up to 2 cm deep (S15), was carved into the model, because in the scan its sides lie flush. The ligaments, the capsule and the bare area were drawn by eye along lines from old textbooks (G34, S14).',
        'The lobule follows a drawing of 1907 (S14) with sizes measured since: 1.2 mm from corner to corner (G28), 1.4 mm tall (S12), and a central vein that begins halfway up. Its plates are one cell thick (S13). It is drawn about 80 times larger than that, cells and channels about 160 times.',
        'Left out: the diaphragm, the stomach, the right kidney and the intestine, which press the dents into the underside.',
    ],
    'sources': [{'id': f'S{i}', 'title': title, 'url': url, 'licence': 'Used for sizes and courses only; no text or picture copied', 'credit': credit, 'accessed': '2026-12-27'} for i, (title, url, credit) in enumerate(MEASURED, 1)],
}


# ------------------------------------------------------------------ the shapes
def make(add):
    def put(pid, tissue, v, n, f, second=None, fibre=None, uv=None):
        if len(f):
            q = v[f]
            wide = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / np.linalg.norm(q - q[:, [1, 2, 0]], axis=2).max(1).clip(1e-9)
            f = f[np.argsort(-wide, kind='stable')]                          # a point is shaded as its first triangle lies: let that never be a sliver
            keep, g = np.unique(f, return_inverse=True)
            add(pid, *NAME[pid], tissue, v[keep].astype(float) / 1000, g.reshape(-1, 3), normal=n[keep].astype(float), **({} if second is None else {'second': second[keep], 'fibre': fibre[keep]}), **({} if uv is None else {'uv': uv[keep]}))

    def both(pid, tissue, v, n, f):                                          # a clear sheet shows only the side that faces the viewer: it needs two, a hair apart, or they darken each other
        if tissue != 'fold':
            return put(pid, tissue, v, n, f)
        put(pid, tissue, v + .06 * n, n, f)
        put(pid, tissue, v - .06 * n, -n, f[:, ::-1])

    skins, tubes, bile, cover, lobule = (np.load(f'{HERE}/tmp/{k}.npz') for k in ('skins', 'tubes', 'bile', 'cover', 'lobule'))
    vnf = lambda z, name: tuple(z[f'{name}|{x}'] for x in 'vnf')

    # the nine pieces: skin, cut faces, and the channels in them
    for k in range(1, 10):
        pid = PIECES[k]
        put(pid, 'liver skin', *vnf(skins, f'{k}|skin'))
        if f'{k}|cuff|v' in skins:
            put(pid, 'sheath', *vnf(skins, f'{k}|cuff'))
        if f'{k}|bare|v' in skins:
            put('bare-area' if pid == 'segment-7' else pid, 'bare skin', *vnf(skins, f'{k}|bare'), skins[f'{k}|bare|t'], skins[f'{k}|bare|w'])
        for key in sorted({x.split('|')[0] for x in skins.files if '|face|' in x}):
            a, b = map(int, key.split('-'))
            if k in (a, b):
                v, n, f = vnf(skins, f'{key}|face')
                if k == a:                                                   # the net looks out of the second piece into the first
                    n, f = -n, f[:, ::-1]
                for i, tissue in enumerate(('liver cut', 'liver rim', 'sheath', 'pinhole')):
                    put(pid, tissue, v, n, f[skins[f'{key}|face|c'] == i])
        if f'{k}|lining|v' in skins:
            v, n, f = vnf(skins, f'{k}|lining')
            pale = .8 - .6 * np.clip(skins[f'{k}|lining|d'] / 4.2, 0, 1)       # light at the cut, dark in the depth
            for i, tissue in ((0, 'portal bed'), (1, 'artery bed'), (2, 'duct bed'), (3, 'vein bed')):
                put(pid, tissue, v, n, f[skins[f'{k}|lining|k'][f[:, 0]] == i], pale, np.tile([0., 0, 1], (len(v), 1)))      # the pattern has no grain here: one way for all
    put('bare-area', 'shred', *vnf(cover, 'shreds'))

    # the trees
    for shape, pid in (('portal', 'portal-vein'), ('artery', 'hepatic-artery'), ('duct', 'bile-ducts'), ('vein', 'hepatic-veins')):
        v, n, f = vnf(tubes, shape)
        c = tubes[f'{shape}|c'][f[:, 0]]
        for part, m in ((pid, c < 3), ('vena-cava', c >= 3)):
            for i, tissue in enumerate((f'{shape} tube', f'{shape} hollow', 'cut wall')):
                put(part, tissue, v, n, f[m & (c % 3 == i)])
        put(pid, f'{shape} tube', *vnf(tubes, f'{shape}-thin'))

    # the gallbladder in its two halves
    for k, pid in ((0, 'gallbladder'), (1, 'gallbladder-front')):
        v, n, f = vnf(bile, str(k))
        c = bile[f'{k}|c'][f[:, 0]]
        for i, tissue in enumerate(('gall skin', 'gall lining', 'gall cut', 'gall cut')):
            put(pid, tissue, v, n, f[c == i], uv=bile[f'{k}|u'] if i < 2 else None)
        put(pid, 'gall vessel', *vnf(bile, f'{k}-vessels'))

    # capsule and ligaments
    for name in sorted({x.split('|')[0] for x in cover.files}):
        v, n, f = vnf(cover, name)
        if name in ('round', 'venosum'):
            c = cover[f'{name}|c']
            put('round-ligament', 'cord', v, n, f[~c])
            put('round-ligament', 'cord cut', v, n, f[c])
        elif name.startswith(('falciform', 'coronary')):
            both(name.split('-')[0] + '-ligament', 'fold edge' if name.endswith('edge') else 'fold', v, n, f)
        elif name.startswith('capsule'):
            put('capsule', 'film', v, n, f)
        elif name.startswith('sheath'):
            both('capsule', 'fold edge' if 'edge' in name else 'fold', v, n, f)

    # the lobule, leaning toward the viewer
    a, at = np.radians(LEAN), np.array(LOBULE_AT, float)
    turn = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    for name, pid, tissue in (('block', 'lobule', 'lobule side'), ('cells', 'liver-cells', 'cell'), ('nuclei', 'liver-cells', 'nucleus'), ('blood', 'sinusoids', 'blood'), ('floor', 'sinusoids', 'blood floor'), ('bile', 'bile-canaliculi', 'bile net'),
                              ('vein', 'central-vein', 'vein tube'), ('vein-cut', 'central-vein', 'cut wall'), ('vein-hollow', 'central-vein', 'vein hollow'), ('bed', 'portal-triads', 'fibers'),
                              *((f'{k}{x}', 'portal-triads', y.format(k)) for k in ('portal', 'artery', 'duct') for x, y in (('', '{} tube'), ('-cut', 'cut wall'), ('-hollow', '{} hollow')))):
        v, n, f = vnf(lobule, name)
        put(pid, tissue, (v - [0, 0, 52]) @ turn + at, n @ turn, f)


LEAN, LOBULE_AT = 20, (-8, -122, 938)                                        # degrees it leans; where its middle stands in the last picture
