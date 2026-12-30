"""Writes parts.json (what each part is, with facts and their sources) and sources.json, with the numbers of this body taken from measure.json.

    python3 models/body/organs/parts.py            after measure.py
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); M = json.load(open(f'{HERE}/measure.json')); LUNG, GLAND, LYMPH = M['lungs'], M['glands'], M['lymph']['parts']; P = []
ABSTRACT = 'Publisher\'s copyright; only the abstract was read, facts used'


def part(pid, name, system, kind, status, note, *facts, also=()):
    """facts: (label, value, source id); also: ids of further sources behind the shape."""
    P.append({'id': pid, 'name': name, 'systems': [system], 'kind': kind, 'status': status, 'note': note, 'facts': [dict(zip(('label', 'value', 'source'), f)) for f in facts], 'sources': sorted({f[2] for f in facts} | set(BUILT.get(kind, ())) | set(also))})


BUILT = {'lung': ('bodyparts3d', 'hra-lung-male', 'model'), 'gland': ('bodyparts3d', 'gray-1918', 'model'), 'lymph': ('bodyparts3d', 'gray-1918', 'model')}

# ---- lungs
MOVED = [round(LUNG['fit_of_the_atlas_lung'][s]['fissures_moved_to_fit_the_bronchi_mm']['mean']) for s in ('right', 'left')]
FITTED = f'Fitted from another man\'s lung: scaled, turned and bent to fill this chest, with its fissures moved by {MOVED[0]} to {MOVED[1]} mm on average so that this body\'s own bronchi and vessels lie in the lobes they belong to.'
for pid, name, i, e, last in (
        ('right-upper-lobe', 'Right upper lobe of the lung', 786, 538, ('Lower edge', 'The level fissure, which meets the 4th rib cartilage in front', 'gray-1918')),
        ('right-middle-lobe', 'Right middle lobe of the lung', 383, 283, ('Only on the right', 'It lies between the two fissures of the right lung; the left lung has one fissure and no middle lobe', 'gray-1918')),
        ('right-lower-lobe', 'Right lower lobe of the lung', 1117, 640, ('Upper edge', 'The slanting fissure, which starts at the back about 6 cm below the top of the lung', 'gray-1918')),
        ('left-upper-lobe', 'Left upper lobe of the lung', 1009, 685, ('Notch for the heart', 'At the 4th rib cartilage its front edge swings out about 3.5 cm round the heart; the small tongue below the notch is called the lingula', 'complete-anatomy')),
        ('left-lower-lobe', 'Left lower lobe of the lung', 991, 543, ('Upper edge', 'The slanting fissure, which starts at the back about 6 cm below the top of the lung', 'gray-1918'))):
    part(pid, name, 'respiratory', 'lung', 'approximate', FITTED, ('Volume in this body', f'{LUNG["volume_ml"][pid]:.0f} ml, after a quiet breath out', 'model'), ('Average lying down', f'{i} ml breathed in, {e} ml breathed out', 'yamada-2020'), last, also=('kim-2017',))

# ---- glands
DRAWN = 'Drawn from published size and position into the room this body leaves for it, not copied from a scan, '
t = GLAND['thyroid-gland']
part('thyroid-gland', 'Thyroid gland', 'endocrine', 'gland', 'schematic', DRAWN + 'so its exact outline is a guess; the great neck vessels of this body lie in front of its lower ends, where they usually lie behind them.', ('Volume in this body', f'{t["volume_ml"]:.1f} ml', 'model'), ('Typical volume in men', '9 ml by ultrasound, from 4 to 19', 'lin-2023'), ('Where it sits', 'Its bridge crosses the 2nd and 3rd rings of the windpipe; its lobes reach down to the 5th or 6th', 'gray-1918'), also=('gurleyik-2012', 'morna-2020'))
for s in ('left', 'right'):
    part(f'{s}-parotid-gland', f'{s.capitalize()} parotid gland', 'digestive', 'gland', 'schematic', DRAWN + 'and only about a third of the average size, because there is little of that room between the jaw, the ear and the neck muscle.', ('Volume in this body', f'{GLAND[f"{s}-parotid-gland"]["volume_ml"]:.0f} ml', 'model'), ('Average in men', '28 ml by MRI', 'brzoska-2022'), ('Its duct', 'Runs forward over the chewing muscle and opens into the mouth beside the second upper molar tooth', 'gray-1918'), also=('chason-2024', 'erbil-2007'))
    part(f'{s}-palatine-tonsil', f'{s.capitalize()} palatine tonsil', 'lymphatic', 'gland', 'schematic', DRAWN + 'so its exact outline and its pits are a guess.', ('Volume in this body', f'{GLAND[f"{s}-palatine-tonsil"]["volume_ml"]:.1f} ml', 'model'), ('Average in adults', '3.0 ml by MRI', 'mao-2025'), ('Longest side', 'About 20 mm', 'fenech-2026'))

# ---- lymph
part('thoracic-duct', 'Thoracic duct', 'lymphatic', 'lymph', 'schematic', 'Laid along the published course between this body\'s own vessels and spine, with its many side branches reduced to the six main trunks; it starts one vertebra higher than Gray describes and so is only ' + f'{M["thoracic_duct"]["length_mm"] / 10:.0f} cm long' + ', because the root of the right kidney artery is sunk into this spine.', ('Usual length', '38 to 45 cm', 'gray-1918'),
     ('Where it starts', 'As a small sac in front of the spine in about half of people, mostly between the 12th chest vertebra and the 2nd one below the ribs', 'plutecki-2024'), ('Where it ends', 'In the angle between the left neck and arm veins in 45% of people', 'plutecki-2024'), also=('padberg-2026',))
part('right-lymphatic-duct', 'Right lymphatic duct', 'lymphatic', 'lymph', 'schematic', 'Drawn from published descriptions as one short duct with three trunks, although these trunks often open into the veins separately.', ('Length', 'About 1.25 cm', 'gray-1918'), ('Width at its end', '4.0 mm on average', 'kammerer-2016'), also=('kanavaros-2024',))
SEATED = 'The number and size of the nodes follow published counts, but their exact places were chosen to fit this body and are not from a scan'
size = lambda pid: (lambda q: f'{q["nodes"]} nodes, {q["length_mm (least, mean, most)"][0]:.0f} to {q["length_mm (least, mean, most)"][2]:.0f} mm long')(LYMPH[pid])
part('aortic-lymph-nodes', 'Lymph nodes along the belly aorta', 'lymphatic', 'lymph', 'schematic', SEATED + '.', ('In this body', size('aortic-lymph-nodes'), 'model'), ('Usual number', '26, from 15 to 48, in a surgical study of women', 'panici-1992'), ('Greatest normal width', '9 mm high up, 11 mm lower down', 'dorfman-1991'), also=('donners-2021', 'takiar-2013'))
GROUPS = (('neck', 'neck lymph nodes', SEATED + ', and the few nodes in front of and behind the ear are left out.', (('Usual number', 'About 24 on each side, counted in cadavers', 'friedman-1999'), ('Shape', 'Oval and flat, about a third as thick as long', 'okumus-2017'))),
          ('armpit', 'armpit lymph nodes', SEATED + '.', (('Usual number', '20 to 30', 'gray-1918'), ('Longest side', '16 mm on average for those that ultrasound shows', 'igual-rouilleault-2026'))),
          ('elbow', 'elbow lymph nodes', 'The number of nodes follows published descriptions, but their size is a guess because no published one was found.', (('Usual number', 'One or two, just above the inner knob of the elbow', 'gray-1918'), ('What they drain', 'In 21% of 1,400 patients, lymph from a spot on the hand or forearm reached them first', 'fanning-2024'))),
          ('chest', 'chest lymph nodes', SEATED + ', and only those round the windpipe, its branches and the aorta are shown.', (('Usual number', '23 on both sides together, from 11 to 54', 'ziyade-2013'), ('Largest', 'The ones under the fork of the windpipe, with a median length of 27 mm', 'ziyade-2013'))),
          ('iliac', 'pelvic lymph nodes', SEATED + ', and they are drawn larger than most real ones, half of which are under about 4 mm, so that they can be seen.', (('Usual number', '46 on both sides together', 'tunksakul-2025'), ('Normal thickness', 'Mostly 5 mm or less, seldom more than 10', 'vinnicombe-1995'))),
          ('groin', 'groin lymph nodes', SEATED + '.', (('Usual number', '14 under the skin and 2 deep on each side', 'de-carvalho-2011'), ('Where they lie', '99% are within 6 cm of the point where the great saphenous vein ends', 'marshall-2020'))),
          ('knee', 'knee lymph nodes', SEATED + '.', (('Usual number', 'Six or seven', 'gray-1918'), ('Size', 'About 8 x 7 x 6 mm where MRI shows them, which is in 37% of knees', 'musters-2011'))))
for key, name, note, facts in GROUPS:
    for s in ('left', 'right'): pid = f'{s}-{key}-lymph-nodes'; part(pid, f'{s.capitalize()} {name}', 'lymphatic', 'lymph', 'schematic', note, ('In this body', size(pid), 'model'), *facts, also=('donners-2021',) if key in ('neck', 'armpit', 'iliac', 'groin') else ())
FEW = 'Only {} main collecting vessels are drawn where a real {} has many more, and their beads, the stretches from valve to valve, are longer than the 1 to 3 mm measured in the head and neck; no figure for a limb was found.'
for s in ('left', 'right'):
    part(f'{s}-arm-lymph-vessels', f'{s.capitalize()} arm lymph vessels', 'lymphatic', 'lymph', 'schematic', FEW.format('five', 'arm'), ('Course', 'They follow the thumb-side, middle and little-finger-side veins of the arm', 'gray-1918'), ('Where they join', 'More than 90% of the forearm channels run on to the inner side of the upper arm', 'granoff-2022'), ('In this body', f'The longest is {max(LYMPH[f"{s}-arm-lymph-vessels"]["lengths_mm"]) / 10:.0f} cm', 'model'), also=('chang-2026', 'suami-2007'))
    part(f'{s}-leg-lymph-vessels', f'{s.capitalize()} leg lymph vessels', 'lymphatic', 'lymph', 'schematic', FEW.format('five', 'leg'), ('Width', '0.2 to 2.2 mm', 'pan-2013'), ('Two ways up', 'Only the vessels behind the outer ankle pass through the nodes behind the knee; the others go straight to the groin', 'shinaoka-2020'), ('In this body', f'The longest is {max(LYMPH[f"{s}-leg-lymph-vessels"]["lengths_mm"]) / 10:.0f} cm', 'model'), also=('chang-2026', 'hasselhof-2016', 'shinaoka-2023'))
json.dump(P, open(f'{HERE}/parts.json', 'w'), indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- sources
doi = lambda d: f'https://doi.org/{d}'; CC = lambda k='': f'CC BY{k} 4.0'
S = [('model', 'Measured on this model', 'models/body/organs/measure.json', 'CC BY 4.0, like the two bodies it is made from', 'Volumes, lengths and counts of the parts as they are modelled here'),
     ('bodyparts3d', 'BodyParts3D 4.0, is-a element set. Credit: BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International', 'https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html', 'CC BY 4.0', 'The body itself: every bone, vessel, muscle and organ the parts were fitted between'),
     ('hra-lung-male', '3D Reference Organ for Lung, Male v1.4 (Browne, Schlehlein, 2024), HuBMAP CCF 3D Reference Object Library', doi('10.48539/HBM532.KLZD.394'), 'CC BY 4.0', 'The shape of the five lobes, before they were fitted to this chest'),
     ('gray-1918', 'Anatomy of the Human Body, 20th edition (Henry Gray, 1918)', 'https://archive.org/details/anatomyofhumanbo1918gray', 'Public domain', 'Borders and fissures of the lungs; place and size of the glands; course of the thoracic duct; groups of nodes and courses of the lymph vessels'),
     ('complete-anatomy', 'Left Lung (Complete Anatomy, Elsevier)', 'https://www.elsevier.com/resources/anatomy/respiratory-system/lower-respiratory-system/left-lung/18965', 'Publisher\'s copyright; facts used', 'Depth of the notch for the heart and place of the lingula'),
     ('kim-2017', 'CT Quantification of Lungs and Airways in Normal Korean Subjects (Korean J Radiol 2017)', doi('10.3348/kjr.2017.18.4.739'), CC('-NC'), 'Lung volumes of men, breathed in and out, to compare with'),
     ('yamada-2020', 'Comparison of inspiratory and expiratory lung and lobe volumes among supine, standing, and sitting positions using conventional and upright CT (Sci Rep 2020)', doi('10.1038/s41598-020-73240-8'), CC(), 'Volume of each lobe and its share of the lungs'),
     ('lin-2023', 'Influencing Factors and New Reference Intervals of Adult Thyroid Volume in Iodine-Sufficient Areas of China (Biol Trace Elem Res 2023)', doi('10.1007/s12011-023-03635-x'), CC(), 'Thyroid volume of men'),
     ('morna-2020', 'A community-based ultrasound determination of normal thyroid volumes in the adult population, Assin North District, Ghana (Pan Afr Med J 2020)', doi('10.11604/pamj.2020.37.251.20778'), CC(), 'Length, width and depth of the thyroid lobes and the thickness of the isthmus'),
     ('gurleyik-2012', 'Incidence and Surgical Importance of Zuckerkandl\'s Tubercle of the Thyroid and Its Relations with Recurrent Laryngeal Nerve (ISRN Surg 2012)', doi('10.5402/2012/450589'), 'CC BY 3.0', 'That the recurrent nerve climbs in the groove behind the lobe and not through it'),
     ('brzoska-2022', 'Population Based Average Parotid Gland Volume and Prevalence of Incidental Tumors in T1-MRI (Healthcare 2022)', doi('10.3390/healthcare10112310'), CC(), 'Parotid volume of men'),
     ('chason-2024', 'Anatomy, Head and Neck, Parotid Gland (StatPearls 2024)', 'https://pubmed.ncbi.nlm.nih.gov/30480958/', ABSTRACT, 'That the parotid lies under the cheek arch and laps over the jaw and the back of the chewing muscle'),
     ('erbil-2007', 'The relationship of the parotid duct to the buccal and zygomatic branches of the facial nerve; an anatomical study with parameters of clinical interest (Folia Morphol 2007)', 'https://journals.viamedica.pl/folia_morphologica/article/download/16036/12674', 'Free to read, no licence given; facts used', 'How far below the cheek arch the parotid duct starts'),
     ('mao-2025', 'MRI Detection of Unknown Primary Tumours in the Head and Neck: What Is the Expected Normal Asymmetry in the Size of the Palatine Tonsils? (Diagnostics 2025)', doi('10.3390/diagnostics15060788'), CC(), 'Tonsil volume'),
     ('fenech-2026', 'Trans-Cervical Ultrasound Imaging of the Adult Palatine Tonsils (J Med Radiat Sci 2026)', doi('10.1002/jmrs.70139'), CC(), 'Tonsil length and shape'),
     ('plutecki-2024', 'The Anatomy of the Thoracic Duct and Cisterna Chyli: A Meta-Analysis with Surgical Implications (J Clin Med 2024)', doi('10.3390/jcm13154285'), CC(), 'Where the thoracic duct starts and ends, its width at the end and the height of its loop in the neck'),
     ('padberg-2026', 'Impact of fat content of oral nutritional intake on visibility and diameter of the thoracic duct: a prospective study (Sci Rep 2026)', doi('10.1038/s41598-026-62725-7'), CC(), 'Width of the thoracic duct at three levels'),
     ('kammerer-2016', 'Morphology of the distal thoracic duct and the right lymphatic duct in different head and neck pathologies: an imaging based study (Head Face Med 2016)', doi('10.1186/s13005-016-0108-y'), CC(), 'Width of the right lymphatic duct'),
     ('kanavaros-2024', 'The right lymphatic duct: basic anatomy and clinical relevance (Vasa 2024)', doi('10.1024/0301-1526/a001146'), ABSTRACT, 'How variable the right lymphatic duct is'),
     ('friedman-1999', 'Quantification of lymph nodes in selective neck dissection (Laryngoscope 1999)', doi('10.1097/00005537-199903000-00005'), ABSTRACT, 'Number of neck nodes on each side'),
     ('okumus-2017', 'Ultrasonographic Appearances of Cervical Lymph Nodes in Healthy Turkish Adults Subpopulation: Preliminary Study (Open Dent J 2017)', doi('10.2174/1874210601711010404'), CC(), 'Shape of healthy neck nodes'),
     ('donners-2021', 'Whole-body diffusion-weighted MRI of normal lymph nodes: prospective apparent diffusion coefficient histogram and nodal distribution analysis in a healthy cohort (Cancer Imaging 2021)', doi('10.1186/s40644-021-00432-4'), CC(), 'Mean volume of the nodes of each region that MRI shows, to compare with'),
     ('igual-rouilleault-2026', 'Ultrasound imaging of the normal axilla: Anatomical characteristics of lymph nodes and age-related variations (Radiologia 2026)', doi('10.1016/j.rxeng.2025.101653'), ABSTRACT, 'Length of armpit nodes'),
     ('ziyade-2013', 'Determination of standard number, size and weight of mediastinal lymph nodes in postmortem examinations: reflection on lung cancer surgery (J Cardiothorac Surg 2013)', doi('10.1186/1749-8090-8-94'), 'CC BY 2.0', 'Number and size of the chest nodes at each station'),
     ('tunksakul-2025', 'Cadaveric evidence on lymph node counts and grossing accuracy in pelvic lymph node dissection for prostate cancer staging (Sci Rep 2025)', doi('10.1038/s41598-025-29196-8'), CC('-NC-ND'), 'Number of iliac nodes along each vessel, and their usual size'),
     ('vinnicombe-1995', 'Normal pelvic lymph nodes: evaluation with CT after bipedal lymphangiography (Radiology 1995)', doi('10.1148/radiology.194.2.7824709'), ABSTRACT, 'Thickness of iliac nodes in men'),
     ('panici-1992', 'Anatomical study of para-aortic and pelvic lymph nodes in gynecologic malignancies (Obstet Gynecol 1992)', 'https://pubmed.ncbi.nlm.nih.gov/1553165/', ABSTRACT, 'Number of nodes along the aorta'),
     ('takiar-2013', 'Anatomic distribution of fluorodeoxyglucose-avid para-aortic lymph nodes in patients with cervical cancer (Int J Radiat Oncol Biol Phys 2013)', doi('10.1016/j.ijrobp.2012.11.032'), ABSTRACT, 'On which side of the aorta most nodes lie'),
     ('dorfman-1991', 'Upper abdominal lymph nodes: criteria for normal size determined with CT (Radiology 1991)', 'https://pubmed.ncbi.nlm.nih.gov/2068292/', ABSTRACT, 'Greatest normal width of the nodes along the aorta'),
     ('de-carvalho-2011', 'Anatomic aspects of inguinal lymph nodes applied to lymphadenectomy in penile cancer (Adv Urol 2011)', doi('10.1155/2011/952532'), 'CC BY', 'Number of groin nodes, near the skin and deep'),
     ('marshall-2020', 'Anatomical characterization of the inguinal lymph nodes using microcomputed tomography to inform radical inguinal lymph node dissections in penile cancer (J Surg Oncol 2020)', 'https://pubmed.ncbi.nlm.nih.gov/32914446/', ABSTRACT, 'How far the groin nodes lie from the end of the great saphenous vein'),
     ('musters-2011', 'Features of the popliteal lymph nodes seen on musculoskeletal MRI in a Western population (Skeletal Radiol 2011)', doi('10.1007/s00256-010-1093-z'), 'CC BY-NC', 'Size and height of the nodes behind the knee'),
     ('suami-2007', 'The lymphatic territories of the upper limb: anatomical study and clinical implications (Plast Reconstr Surg 2007)', doi('10.1097/01.prs.0000246516.64780.61'), ABSTRACT, 'Main courses of the arm vessels'),
     ('granoff-2022', 'Superficial and Functional Lymphatic Anatomy of the Upper Extremity (Plast Reconstr Surg 2022)', doi('10.1097/prs.0000000000009555'), ABSTRACT, 'How the forearm channels join those of the upper arm'),
     ('fanning-2024', 'Patterns of forearm lymphatic drainage to the epitrochlear lymph nodes in 1400 cutaneous melanoma patients (J Surg Oncol)', doi('10.1002/jso.27811'), CC('-NC-ND'), 'How often the elbow nodes take part'),
     ('pan-2013', 'Superficial lymphatic drainage of the lower extremity: anatomical study and clinical implications (Plast Reconstr Surg 2013)', doi('10.1097/prs.0b013e31829ad12e'), ABSTRACT, 'Width and course of the leg vessels'),
     ('hasselhof-2016', 'Morphological and Molecular Characterization of Human Dermal Lymphatic Collectors (PLoS One 2016)', doi('10.1371/journal.pone.0164964'), CC(), 'Width of the great lymph vessels of the thigh'),
     ('shinaoka-2020', 'Lower-Limb Lymphatic Drainage Pathways and Lymph Nodes: A CT Lymphangiography Cadaver Study (Radiology 2020)', doi('10.1148/radiol.2019191169'), ABSTRACT, 'Which leg vessels reach the nodes behind the knee'),
     ('shinaoka-2023', 'A new lymphography protocol and interpretation principles based on functional lymphatic anatomy in lower limb lymphedema (Anat Sci Int)', doi('10.1007/s12565-023-00754-2'), CC(), 'The four groups of leg vessels'),
     ('chang-2026', 'An anatomically grounded human-scale steady hydraulic model of the lymphatic network (arXiv 2026, preprint)', 'https://arxiv.org/abs/2610.12750', 'arXiv preprint; facts used', 'How close together the valves of lymph vessels are, in the head and neck')]
AGAIN = ('plutecki-2024', 'donners-2021', 'tunksakul-2025', 'vinnicombe-1995')      # opened once more on the second day
assert {s for p in P for s in p['sources']} <= {s[0] for s in S}; assert len({p['id'] for p in P}) == len(P) == 31
json.dump([dict(zip(('id', 'title', 'url', 'licence', 'used_for'), s), checked='2026-12-24' if s[0] in AGAIN else '2026-12-23') for s in S], open(f'{HERE}/sources.json', 'w'), indent=1, ensure_ascii=False); print(len(P), 'parts,', len(S), 'sources')
