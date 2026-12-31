"""The knee page: what the kit is given (models/inside/prepare.py), and what the page says about it (models/inside/make_manifest.py).
The shapes are made before by the numbered steps of make.sh; this file only hands them over."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = f'{HERE}/tmp'
sys.path.append(f'{HERE}/../../../tools')
sys.path.append(HERE)
from names import called, names as names_of  # noqa: E402
from window import CUT, cut  # noqa: E402
SOURCES, RULES = [], []
CREDIT = 'Femur, tibia, fibula and the courses of ligaments, vessels and nerve after BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html). Patella and the outlines of the joint surfaces after Browne, Kristen. 2024. "3D Reference Organ for Knee, Male, Right v1.2." https://doi.org/10.48539/HBM984.JRHT.838 HuBMAP CCF 3D Reference Object Library, CC BY 4.0. Made from the Visible Human Male, courtesy of the U.S. National Library of Medicine. Both changed: reshaped, scaled to fit each other, painted. A few outlines at the ends of the bones after Gray\'s Anatomy, 20th edition, 1918. Everything else modeled for this page.'
PLUG, CROSS, FEMUR, CAPSULE, STRAP, VESSELS = 'Cartilage plug', 'Menisci and ligaments', 'Femur', 'Joint capsule', 'Patella and tendons', 'Vessels and nerve'
GROUPS = [PLUG, CROSS, FEMUR, CAPSULE, STRAP, VESSELS]
IN = {
    VESSELS: ['popliteal-artery', 'popliteal-vein', 'tibial-nerve'],
    STRAP: ['quadriceps-tendon', 'patella', 'patellar-cartilage', 'patellar-ligament', 'patellar-retinacula'],
    CAPSULE: ['fibrous-capsule', 'synovial-membrane', 'fat-pad', 'oblique-popliteal-ligament'],
    FEMUR: ['femur', 'femoral-cartilage', 'tibial-collateral', 'fibular-collateral', 'popliteus-tendon'],
    CROSS: ['anterior-cruciate', 'posterior-cruciate', 'medial-meniscus', 'lateral-meniscus', 'meniscofemoral-ligament', 'transverse-ligament', 'medial-tibial-cartilage', 'lateral-tibial-cartilage', 'tibia', 'fibula'],
    PLUG: ['superficial-zone', 'middle-zone', 'deep-zone', 'calcified-cartilage', 'subchondral-bone', 'chondrocytes', 'collagen-fibers']}
GROUP = {k: g for g, l in IN.items() for k in l}
PLACE = np.array([-75., -85, 238])                                            # the enlarged plug stands well below the joint, or the kit would bake its shade onto it


def make(add):
    names = names_of('knee')
    z = np.load(f'{TMP}/final.npz')
    for key in sorted({k.split('/')[0] for k in z.files}):
        pid, tissue, _ = key.split(':')
        get = lambda k: z[f'{key}/{k}'].astype(float) if f'{key}/{k}' in z.files else None
        v, f, more = get('v') + (PLACE if GROUP[pid] == PLUG else 0), z[f'{key}/f'].astype(int), {k: x for k in ('second', 'way', 'uv', 'n') if (x := get(k)) is not None}
        if pid in CUT:                                                       # laid open on the lateral side in front
            more, f = cut(v, f, more, CUT[pid], cap=pid != 'synovial-membrane')
            v = more['v']
        add(pid, called(names, pid)[0], GROUP[pid], tissue, v / 1000, f, second=more.get('second'), fibre=more.get('way'), uv=more.get('uv'), normal=more.get('n'))


PIC = lambda k: f'{TMP}/{k}.png'
TISSUE = {
    'femur': ['#ffffff', .54, 1, PIC('femur')], 'tibia': ['#ffffff', .54, 1, PIC('tibia')], 'bone cut': ['#ffffff', .55, 1, PIC('cut')], 'patella': ['#ffffff', .14, 1, PIC('tendon')],
    'cartilage': ['#ffffff', .13, 1, PIC('cartilage')], 'meniscus': ['#ffffff', .24, 1, PIC('meniscus')], 'cruciate': ['#ffffff', .28, 1, PIC('cruciate')], 'link': ['#ffffff', .28, 1, PIC('link')],
    'tendon strap': ['#ffffff', .12, 1, PIC('tendon')], 'collateral': ['#ffffff', .32, 1, PIC('collateral')], 'capsule': ['#ffffff', .16, 1, PIC('capsule')],
    'synovial film': ['#efcfc6', .36, .5, PIC('synovial')], 'fat': ['#ffffff', .26, 1, PIC('fat')],
    'artery wall': ['#ffffff', .30, 1, PIC('artery')], 'vein wall': ['#ffffff', .30, 1, PIC('vein')], 'nerve cord': ['#e8cf82', .36],
    'superficial-zone': ['#ffffff', .16, 1, PIC('superficial')], 'middle-zone': ['#ffffff', .22, 1, PIC('middle')], 'deep-zone': ['#ffffff', .26, 1, PIC('deep')],
    'calcified-cartilage': ['#ffffff', .40, 1, PIC('calcified')], 'plug bone': ['#ffffff', .44, 1, PIC('plugbone')], 'collagen': ['#f4ecd2', .34], 'cells': ['#6f4a8c', .34]}
SMOOTH = dict(mottle=.05, over=2, relief=.03, fine=.6)
BIG = 'Part of the enlarged plug, drawn 15 times larger than life. '
FEET = 'Its ends run a few millimeters into the bone here, so that no gap shows. '
CODE = 'The color is a code. '
NOTE = {  # what each sheet needs beside it; the numbers of this model come from check.py and from the steps that make the shapes
    'femur': 'Cut off 10 cm (3.9 in) above the joint. It sits 1 mm higher here than on the body map, to make room for the cartilage. The color, the small holes and the marrow are drawn by eye and by rule.',
    'tibia': 'Cut off 10 cm (3.9 in) below the joint. Its upper face was reshaped for this page: the medial field fell backward too steeply in the source, and the two fields had to make room for cartilage and menisci. The tuberosity was worn away in the source and is shaped here after an atlas of 1918. The color, the small holes and the marrow are drawn by eye and by rule.',
    'fibula': 'Cut off at the same height as the tibia. The ligaments between the two bones are left out.',
    'patella': 'About 45 mm (1.8 in) wide and high here. The patella of the body map is too small, so this one comes from another man, scaled to fit, and stands 5.2 mm clear of the bone behind it. It also sits about 7 mm (0.3 in) higher than there. Even so it stands fairly low, though within the range of healthy knees (N15).',
    'femoral-cartilage': 'Up to 2.2 mm (0.09 in) thick here and thinning to its rim. It is 2.0 mm where the condyles bear weight, between the 1.8 mm of the scans on this sheet and the 2.4 mm measured under the microscope (KN58). Its outline follows the second man, but in front its upper edge is drawn by eye after an atlas of 1918.',
    'medial-tibial-cartilage': 'It is 2.0 mm (0.08 in) thick in the middle here and 1.4 mm on average, thinning to its rim. The meniscus covers 54 percent of it here.',
    'lateral-tibial-cartilage': 'It is 2.0 mm (0.08 in) thick in the middle here and 1.4 mm on average, thinning to its rim. The meniscus covers only two thirds of it here.',
    'patellar-cartilage': 'It is 2.7 mm thick on average here and 4.8 mm (0.19 in) at the ridge, a little less than the thickest spot on this sheet. It covers an oval 42 by 34 mm (1.7 by 1.3 in), in proportion as in a study of knees under surgery (N3).',
    'medial-meniscus': 'It is 32 by 48 mm (1.3 by 1.9 in) here, as in a study of 280 menisci (N5). The fine vessels in its rim are drawn by rule, most of them at the ends, after scans of real ones (N16). Its back end was placed by a study of its own (N4), its look follows a photograph (N9).',
    'lateral-meniscus': 'It is 33 by 36 mm (1.3 by 1.4 in) here, as in a study of 280 menisci (N5). The fine vessels in its rim are drawn by rule (N16). Its front end lies partly under the foot of the anterior cruciate ligament and is joined to it here. The shallow groove for the popliteus tendon is drawn by eye.',
    'transverse-ligament': 'Drawn 33 mm (1.3 in) long. Its course is approximate.',
    'meniscofemoral-ligament': 'Drawn 28 mm (1.1 in) long, as on this sheet. The anterior one is left out.',
    'anterior-cruciate': FEET + 'It is about 34 mm (1.4 in) long and drawn as one band, although it has two bundles. It stands at 65 degrees seen from the front and 47 from the side; the averages of a study of 50 people are 61 and 55 (N8).',
    'posterior-cruciate': FEET + 'It is about 36 mm (1.4 in) long from end to end and drawn as one band, although it has two bundles.',
    'tibial-collateral': 'The long part ends 61 mm (2.4 in) below the joint here. The deep part is drawn as one patch, 22 mm (0.9 in) wide, that runs out into the capsule. The tendons that cross it are left out.',
    'fibular-collateral': 'It is 54 mm (2.1 in) long here. Averages differ from study to study, between 48 mm (N1) and 70 mm (KN28). Its upper end was placed by measurements of its own (N2). The tendon of biceps femoris is left out.',
    'quadriceps-tendon': 'Cut off at the height of the femur, so 49 mm (1.9 in) of it are shown. A whole one would be longer here. The muscles and the layers of the tendon are left out.',
    'patellar-ligament': 'The free part is 49 mm (1.9 in) long here, up to 28 mm (1.1 in) wide and 23 mm (0.9 in) at its foot. The bursa behind it is left out.',
    'patellar-retinacula': 'They are 1 mm (0.04 in) thick beside the patella here and thin out to nothing toward the back, where they go over into the capsule. How far they reach follows an atlas of 1918 (KN30), their look a photograph (N13). Their thickness and exact outline are drawn by eye, their strands by rule. The muscles and the fascia they spring from are left out. The lateral one is cut open here in front, so that you can see into the joint.',
    'popliteus-tendon': 'Cut off where the muscle begins, about 55 mm (2.2 in) from its start. It runs under the fibrous membrane and comes out through a gap behind.',
    'fibrous-capsule': 'It is 1.5 mm (0.06 in) thick here, which is our choice: we found no measurement. Its bundles are drawn by rule. In front it is left open where the patella, its tendons and the retinacula close the joint. A window is cut into it here in front on the lateral side, so that you can see into the joint.',
    'oblique-popliteal-ligament': 'About 58 mm (2.3 in) long here and drawn as one band that fans out into the capsule. The tendon it springs from is left out.',
    'synovial-membrane': 'It is 0.3 mm thick here, which is our choice: we found no measurement. It is drawn partly clear, so that you can look through it. Above the patella it is a closed pouch that lies against the back of the quadriceps tendon. How high it reaches follows a study of 2021 (N7), but on the medial side it is drawn about 1 cm (0.4 in) higher, so that it meets the patella. The round hole in front was cut where the patella sits. Its vessels are drawn by rule. Its folds and its lining of the fat pad are left out. It is cut open here in front on the lateral side, as the capsule is.',
    'fat-pad': 'It holds about 18 ml (0.6 fl oz) here and is 49 mm (1.9 in) wide. A study of 41 knees found an average width of 75 mm (3.0 in) for this shape (KN45). The tongue on its medial side is short. The lumps and the pale films are drawn by rule.',
    'popliteal-artery': CODE + 'The first piece of its two main branches is counted in here. The small branches to the joint are left out. At the joint its wall is 9.4 mm (0.4 in) from the nearest point of the tibia.',
    'popliteal-vein': CODE + 'It is 7.8 mm (0.3 in) wide here, about 1.2 times the artery next to it (N6). The first piece of the veins that form it is counted in here.',
    'tibial-nerve': CODE + 'It is 6 mm (0.2 in) wide here, which is our choice. Its branches are left out.',
    'superficial-zone': BIG + 'It has 15 percent of the thickness of the cartilage here. Its tint is a code. In life all zones look alike, white and glassy.',
    'middle-zone': BIG + 'It has 55 percent of the thickness of the cartilage here. Its tint is a code.',
    'deep-zone': BIG + 'It has 30 percent of the thickness of the cartilage here. Its tint is a code.',
    'calcified-cartilage': BIG + 'The layer has its true share here, 0.1 mm in life. The tidemark is the dark line along its top, drawn thicker than it is. Its color is a code.',
    'subchondral-bone': BIG + 'The dense plate stands for 0.5 mm in life, read off a photograph. The wavy border above it follows another (N14). The spongy bone below it is drawn by rule and cut off after 2.6 mm. Red marrow fills it.',
    'chondrocytes': BIG + 'The cells are drawn about 10 times too large beside the rest, and far fewer than there are. They are shown on one cut face only. Violet is a code.',
    'collagen-fibers': BIG + 'The fibers are drawn much too thick and far fewer than there are. They are shown on the other cut face only. The arches are a model that not every study bears out.'}
SIZES, COLORS = 'used for sizes only, no text or picture copied', 'used for colors and forms only, no picture copied'
PUBMED, PMC, DOI = 'https://pubmed.ncbi.nlm.nih.gov/', 'https://pmc.ncbi.nlm.nih.gov/articles/', 'https://doi.org/'
NOLIC = f'No licence stated in the record; {SIZES}'
BOOKS = [
    ('Morphometry of the fibular collateral ligament: anatomic study with comprehensive review of the literature (Clinical Anatomy, 2014), abstract', f'{PUBMED}24840861/', NOLIC, 'T. M. Chappell and others: length and width of the fibular collateral ligament'),
    ('The posterolateral attachments of the knee (American Journal of Sports Medicine, 2003), abstract', f'{PUBMED}14623649/', NOLIC, 'R. F. LaPrade and others: where the fibular collateral ligament and the popliteus tendon attach'),
    ('Anatomic dimensions of the patella measured during total knee arthroplasty (Journal of Arthroplasty, 2005), abstract', f'{PUBMED}15902866/', NOLIC, 'J. L. Baldwin and others: joint surface of the patella'),
    ('Qualitative and quantitative anatomic analysis of the posterior root attachments of the medial and lateral menisci (American Journal of Sports Medicine, 2012), abstract', f'{PUBMED}22962297/', NOLIC, 'A. M. Johannsen and others: where the back ends of the menisci attach'),
    ('Three-dimensional meniscus allograft sizing: a study of 280 healthy menisci (Journal of Orthopaedic Surgery and Research, 2020)', f'{PMC}PMC7041285/', f'Licence not checked; {SIZES}', 'S. Beeler and others: outline of the menisci'),
    ('Sonographic assessment of lower limb vein diameters (American Journal of Roentgenology, 1997), abstract', f'{PUBMED}9129422/', NOLIC, 'B. S. Hertzberg and others: width of the veins beside their arteries, measured in the thigh'),
    ('Knee Capsule Anatomy: An MR Imaging and Cadaveric Study (Diagnostics, 2021)', f'{PMC}PMC8618804/', f'Licence not checked; {SIZES}', 'A. H. Zibis and others: how high the joint space reaches'),
    ('Comparison of bilateral ligaments after unilateral anterior cruciate ligament reconstruction: Based on magnetic resonance imaging analysis (PLoS One, 2024)', f'{PMC}PMC11500921/', f'Licence not checked; {SIZES}', 'Z. Huang and others: angle of the ligament from the side and from the front, on the healthy side'),
    ('Anatomical Insights into the Lateral Meniscus and Anterolateral Ligament: A Cadaveric Study (Diagnostics, 2025), Figure 2', f'{DOI}10.3390/diagnostics15232987', f'CC BY 4.0; {COLORS}', 'J. Lobo and others: menisci in place on the tibia'),
    ('Single-Stage Medial Meniscus Ramp Repair and others (Arthroscopy Techniques, 2025), Figure 5', f'{DOI}10.1016/j.eats.2025.103578', f'CC BY 4.0; {COLORS}', 'S. Saseendar and others: cartilage and meniscus of a living person'),
    ('Arthroscopic Resection of Infrapatellar Fat Pad Impingement Syndrome (Medicina, 2025), Figure 1', f'{DOI}10.3390/medicina61060997', f'CC BY 4.0; {COLORS}', 'Y. C. Park and others: fat pad and synovial membrane of a living person'),
    ('Case report: unusual posteromedial capsular lesion (Journal of Experimental Orthopaedics, 2023), Figure 2', f'{DOI}10.1186/s40634-023-00684-y', f'CC BY 4.0; {COLORS}', 'G. Vittone and others: capsule of a living person seen from inside'),
    ('Are Patellofemoral Ligaments and Retinacula Distinct Structures of the Knee Joint? (International Journal of Environmental Research and Public Health, 2022), Figure 1', f'{DOI}10.3390/ijerph19031110', f'CC BY 4.0; {COLORS}', 'C. Biz and others: patella, its ligament and the retinacula from in front'),
    ('Morphological characteristics of cartilage-bone transitional structures in the human knee joint (BioMedical Engineering OnLine, 2016), Figure 4', f'{DOI}10.1186/s12938-016-0200-3', f'CC BY 4.0; {COLORS}', 'W. Bian and others: cartilage on its bone, cut through'),
    ('Patellofemoral evaluation with radiographs and computed tomography scans in 60 knees of asymptomatic subjects (Arthroscopy, 2007), abstract', f'{PUBMED}17276225/', NOLIC, 'J. Alemparte and others: height of the patella above the tibia in healthy knees'),
    ('Revealing the complexity of meniscus microvasculature through 3D visualization and analysis (Scientific Reports, 2024), Figure 4', f'{DOI}10.1038/s41598-024-61497-2', f'CC BY 4.0; {COLORS}', 'F. Orellana and others: vessels of the menisci')]
PAGE = {
    'order': 13.85, 'title': 'The human knee', 'kicker': 'A right knee', 'blurb': 'The joint with its ligaments, menisci and cartilage, opened step by step.',
    'context': .05, 'camera': {'azimuth': -34, 'elevation': 10, 'fov': 24}, 'apartView': {'azimuth': -14, 'elevation': 12},
    'groups': GROUPS, 'appears': [PLUG], 'clears': {VESSELS: STRAP, STRAP: CAPSULE, CAPSULE: FEMUR, FEMUR: CROSS, CROSS: PLUG},
    'label': ['patella', 'quadriceps-tendon', 'patellar-ligament', 'femoral-cartilage', 'lateral-meniscus', 'femur', 'tibia', 'fibula', 'fibular-collateral', 'patellar-retinacula', 'fibrous-capsule', 'tibial-collateral', 'anterior-cruciate', 'posterior-cruciate', 'medial-meniscus',
              'patellar-cartilage', 'medial-tibial-cartilage', 'lateral-tibial-cartilage', 'fat-pad', 'synovial-membrane', 'popliteal-artery', 'popliteal-vein', 'tibial-nerve', 'oblique-popliteal-ligament', 'popliteus-tendon', 'meniscofemoral-ligament', 'transverse-ligament', *IN[PLUG]],
    'explode': {VESSELS: [0, 75, 0], STRAP: [76, -70, -40],
                'fibrous-capsule': [-76, 0, 64], 'oblique-popliteal-ligament': [-76, 45, 64], 'synovial-membrane': [78, 0, 50], 'fat-pad': [62, -20, -42],
                FEMUR: [0, 0, 62], 'tibial-collateral': [38, 0, 20], 'fibular-collateral': [-34, 0, 20], 'popliteus-tendon': [-30, 8, 0],
                CROSS: [0, 0, 0], **dict.fromkeys(('tibia', 'fibula'), [0, 0, -190]), 'anterior-cruciate': [-16, 0, 78], 'posterior-cruciate': [18, 0, 78], **dict.fromkeys(('medial-meniscus', 'lateral-meniscus', 'transverse-ligament'), [0, 0, 42]), 'meniscofemoral-ligament': [0, 14, 42],
                **dict.fromkeys(('medial-tibial-cartilage', 'lateral-tibial-cartilage'), [0, 0, 4]), PLUG: [0, 0, 4]},
    'wide': {VESSELS: [0, 105, 0], STRAP: [118, -30, -10], 'fibrous-capsule': [-128, 0, 0], 'oblique-popliteal-ligament': [-128, 45, 0], 'synovial-membrane': [126, 0, 28], 'fat-pad': [122, -10, -50],
             'tibial-collateral': [98, 0, 0], 'fibular-collateral': [-92, 0, 0], 'popliteus-tendon': [-62, 8, 0],
             'anterior-cruciate': [-66, 0, 10], 'posterior-cruciate': [66, 0, 10], **dict.fromkeys(('medial-meniscus', 'lateral-meniscus', 'transverse-ligament'), [0, 0, 44]), 'meniscofemoral-ligament': [0, 14, 44]},      # beside the joint, not above it
    'turn': {STRAP: [[0, 0, 1], 160, [-78, -122, 390]]},
    'status': {'all': 'reconstruction', **dict.fromkeys(IN[PLUG], 'schematic')},
    'chips': {'Bones': {'parts': ['femur', 'tibia', 'fibula', 'patella']}, 'Cartilage': {'parts': ['femoral-cartilage', 'medial-tibial-cartilage', 'lateral-tibial-cartilage', 'patellar-cartilage', 'medial-meniscus', 'lateral-meniscus', *IN[PLUG]], 'through': ['bones']},
              'Ligaments': {'parts': ['anterior-cruciate', 'posterior-cruciate', 'tibial-collateral', 'fibular-collateral', 'medial-meniscus', 'lateral-meniscus', 'meniscofemoral-ligament', 'transverse-ligament', 'popliteus-tendon', 'oblique-popliteal-ligament'], 'through': ['bones']},
              STRAP: {'parts': IN[STRAP]},
              'Capsule': {'parts': ['fibrous-capsule', 'synovial-membrane', 'fat-pad', 'oblique-popliteal-ligament', 'patellar-retinacula']}, 'Vessels': {'parts': IN[VESSELS]}},
    'tissue': {'femur': dict(mottle=.05, over=6, relief=.14, fine=.7), 'tibia': dict(mottle=.05, over=6, relief=.14, fine=.7), 'bone cut': dict(mottle=.06, over=2, relief=.35, fine=.5), 'patella': dict(strands=[1.0, .32], second='#e3c9a8', glint=[.07, .07, .06]),
               'cartilage': dict(mottle=.03, over=6, relief=.015, fine=.9), 'meniscus': dict(strands=[1.2, .35], second='#e4d6c2', glint=[.025, .025, .02]), 'link': dict(strands=[.9, .3], second='#e6d8d2', glint=[.05, .05, .045]), 'cruciate': dict(strands=[.9, .3], second='#e6d8d2', glint=[.07, .07, .06]),
               'tendon strap': dict(strands=[1.0, .32], second='#e8dec9', glint=[.09, .09, .08]), 'collateral': dict(strands=[.9, .3], second='#dfd0b8', glint=[.07, .065, .05]), 'capsule': dict(strands=[1.5, .42], second='#d1b7a8', glint=[.08, .08, .075]),
               'synovial film': {'clear': [.78, .94], 'mottle': .05, 'over': 4, 'relief': .05, 'fine': .8, 'shine': .55}, 'fat': dict(mottle=.08, over=4, relief=.06, fine=.8),
               'artery wall': SMOOTH, 'vein wall': SMOOTH, 'nerve cord': dict(strands=[1.0, .35], second='#e8cf82', glint=[.06, .055, .03]),
               **{k: SMOOTH for k in ('superficial-zone', 'middle-zone', 'deep-zone', 'calcified-cartilage', 'collagen', 'cells')}, 'plug bone': dict(mottle=.08, over=5, relief=.12, fine=1.2)},
    'view': {VESSELS: {'azimuth': 125, 'elevation': 8, 'on': [*IN[VESSELS], 'tibia', 'femur', 'fibrous-capsule', 'tibial-collateral'], 'names': ['popliteal-artery', 'popliteal-vein', 'tibial-nerve', 'oblique-popliteal-ligament', 'popliteus-tendon', 'fibrous-capsule']},
             STRAP: {'azimuth': -8, 'elevation': 8, 'on': [*IN[STRAP], 'femur', 'tibia', 'fibula'], 'names': ['patellar-cartilage', 'patella', 'quadriceps-tendon', 'patellar-ligament', 'patellar-retinacula', 'fat-pad', 'femoral-cartilage']},
             CAPSULE: {'azimuth': -8, 'elevation': 8, 'on': [*IN[CAPSULE], 'femur', 'tibia', 'fibula'], 'names': ['fibrous-capsule', 'synovial-membrane', 'fat-pad', 'femoral-cartilage', 'medial-meniscus', 'lateral-meniscus']},
             FEMUR: {'azimuth': -14, 'elevation': 14, 'on': ['femur', 'tibia', 'fibula', 'tibial-collateral', 'fibular-collateral'], 'names': ['anterior-cruciate', 'posterior-cruciate', 'femoral-cartilage', 'tibial-collateral', 'fibular-collateral', 'medial-meniscus', 'lateral-meniscus', 'transverse-ligament']},
             CROSS: {'azimuth': -14, 'elevation': 28, 'on': [k for k in IN[CROSS] if k not in ('tibia', 'fibula')], 'names': ['medial-meniscus', 'lateral-meniscus', 'anterior-cruciate', 'posterior-cruciate', 'transverse-ligament', 'meniscofemoral-ligament', 'medial-tibial-cartilage', 'lateral-tibial-cartilage']},
             PLUG: {'azimuth': 0, 'elevation': 16, 'on': IN[PLUG], 'names': IN[PLUG]}, **dict.fromkeys(IN[PLUG], {'azimuth': 0, 'elevation': 14})},
    'note': NOTE,
    'notes': ['This is a right knee, straight, with skin and muscles gone. The words medial (toward the other leg) and lateral (toward the outside) name its two sides. Seen from the front, medial is on your right.',
              'Femur, tibia and fibula, and the courses of the vessels, are those of BodyParts3D, the man whom the whole body map shows, and stand where they stand there. He has no cartilage, so the femur was raised by 1 mm, the top of the tibia reshaped, and the patella, which touched the femur, replaced by that of a second man, scaled to fit (Human Reference Atlas). It also sat too low, so the patella, its tendons and the foot of the patellar ligament stand higher here than on the body map.',
              'Cartilage, tendon of quadriceps, capsule, synovial membrane, fat pad and the enlarged plug are in neither man. They are built for this page from published measurements, drawings and photographs. The other ligaments and the menisci were built the same way. This knee is about 6 percent smaller than the average of those studies, so its sizes are too.',
              'Drawn by rule, not taken from one person: the strands of the ligaments, the bundles of the capsule, the lumps of the fat pad, the vessels of the synovial membrane and of the menisci, the small holes in the bones and everything in the plug.',
              'Red for the artery, blue for the vein and yellow for the nerve are a code, the same as on the body map. In life the vein is a pale mauve, and the nerve is whitish.',
              'Colors of cartilage, menisci, cruciate ligaments, capsule and fat start from photographs taken inside living knees (N10, N11, N12), those of the strap in front from a fresh specimen (N13). They were then evened out by eye, because the lamp of an arthroscope changes them. We found no free picture of living bone, collateral ligaments or quadriceps tendon, so their colors are chosen by eye.',
              'The plug is a cylinder 8 mm (0.3 in) wide from the medial condyle of the femur, drawn 15 times larger than life with a quarter cut away. Fibers are shown on one cut face and cells on the other. In life both fill the whole of the cartilage. Tints and violet are a code: living cartilage is white and glassy through and through.',
              'The patella comes forward with its tendons and turns around to show its back. In a dissection it is turned down instead.',
              'As the model comes apart, what has been shown makes room: the vessels clear away when the patella comes forward, the patella when the capsule opens, the capsule when the femur rises, and the femur when the ligaments and menisci lift off. Slide back and they return.',
              'The tibial collateral ligament comes in two pieces, the long part and the deep part. The deep part is tied to the medial meniscus, as in life, and lets go of it when the pieces part.',
              'Left out: the muscles and their tendons but for two, the iliotibial band, the bursae, the genicular arteries, the common fibular nerve, the anterolateral and popliteofibular ligaments, and the fluid of the joint.'],
    'sources': [{'id': f'N{i}', 'title': title, 'url': url, 'licence': licence, 'credit': credit, 'accessed': '2026-12-28'} for i, (title, url, licence, credit) in enumerate(BOOKS, 1)],
}
