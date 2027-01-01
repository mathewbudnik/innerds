"""Write web/body/manifest.json from the part list, the measurements of the built model and the sourced facts.

    python3 models/body/make_manifest.py
"""
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, f'{ROOT}/tools']
from names import called, names  # noqa: E402
from parts import SYSTEMS  # noqa: E402

NAMES = names('body')

info = json.load(open(f'{HERE}/tmp/parts.json'))
measure = json.load(open(f'{HERE}/measure.json'))['parts']
facts = {'parts': {}, 'sources': []}
logs = [f'{ROOT}/research/inside/lungs.json', f'{ROOT}/research/inside/brain.json', f'{ROOT}/research/release/points.json']  # texts whose second reading is logged: <name>.check.json
for path in sorted(glob.glob(f'{ROOT}/research/body/facts/*.json')):
    batch = json.load(open(path))
    if 'sources' in batch:  # one of the sourced batches, not a list or a checker's log
        facts['parts'].update(batch['parts'])
        facts['sources'] += batch['sources']
        logs.append(path)

# The lobes of the lungs were described, and checked, for the lungs one can look into: left and right each have their own text.
own_lungs = json.load(open(f'{ROOT}/research/inside/lungs.json'))
lobes = {k: p for k, p in own_lungs['parts'].items() if k in info and k.endswith('-lobe')}
for f in lobes.get('left-upper-lobe', {}).get('facts', []):
    f['value'] = f['value'].replace(', shown apart here,', '')  # the segments stand on the page of the lungs only
facts['parts'].update(lobes)
facts['sources'] += [s for s in own_lungs['sources'] if any(s['id'] in p['sources'] + [f['source'] for f in p['facts']] for p in lobes.values())]

# So was the floor of the brain, for the brain one can look into. Its source ids get a letter of their own here.
own_brain = json.load(open(f'{ROOT}/research/inside/brain.json'))
floor = own_brain['parts']['hypothalamus']
renamed = lambda i: 'I' + i[1:]
facts['parts']['hypothalamus'] = {**floor, 'sources': [renamed(i) for i in floor['sources']], 'facts': [{**f, 'source': renamed(f['source'])} for f in floor['facts']]}
facts['sources'] += [{**s, 'id': renamed(s['id'])} for s in own_brain['sources'] if s['id'] in floor['sources'] + [f['source'] for f in floor['facts']]]


def taken_in(listed, letters=None):
    """Add sources to the list and tell {id there: id here}. One that is listed already keeps the id it has; two places of Gray's
    book on one page stay two, since the title says what was read there. With letters, the ids become letters and a number."""
    alike = lambda s: (re.sub(r'^https?://(www\.)?', '', s['url']).rstrip('/').lower(), s['title'].lower() if 'graysanatomy' in re.sub(r'\W', '', s['title'].lower())[:12] else '')
    have, ids = {}, {}
    for s in facts['sources']:
        have.setdefault(alike(s), s['id'])
    for s in listed:
        if alike(s) not in have:
            have[alike(s)] = f'{letters}{sum(x["id"].startswith(letters) for x in facts["sources"]) + 1}' if letters else s['id']
            facts['sources'].append({**s, 'id': have[alike(s)]})
        ids[s['id']] = have[alike(s)]
    return ids


def with_ids(p, ids):
    return {**p, 'facts': [{**f, 'source': ids[f['source']]} for f in p.get('facts', [])], **({'sources': list(dict.fromkeys(ids[i] for i in p['sources']))} if 'sources' in p else {})}


# The texts written for the students' release (research/body/facts-new). A batch with "replaces" holds single rows for parts that have a text
# already: a row takes the place of the old one with its label, and the old rows named there go. The others hold whole texts.
more_rows, told_now, cards = {}, {}, []
for path in sorted(glob.glob(f'{ROOT}/research/body/facts-new/*.json')):
    batch = json.load(open(path))
    if 'sources' not in batch:
        continue
    logs.append(path)
    ids = taken_in(batch['sources'])
    new_texts = {k: with_ids(p, ids) for k, p in batch['parts'].items()}
    if 'replaces' in batch:
        assert not set(new_texts) & set(more_rows), 'two batches add rows to one part'
        more_rows.update(new_texts)
        told_now.update(batch['replaces'])
        cards += [with_ids({'id': i, **g}, ids) for i, g in batch.get('groups', {}).items() if i != 'thigh-back']  # the same three muscles as the hamstrings
    else:
        assert not set(new_texts) & set(facts['parts']), 'described twice'
        facts['parts'].update(new_texts)

# The cards of the word groups that are no muscle groups; the sources there also serve the words for position and movement ("terms" in study.json).
study = json.load(open(f'{ROOT}/research/body/study.json'))
more_cards = json.load(open(f'{ROOT}/research/body/cards-more.json'))
ids = taken_in(more_cards['sources'])
cards += [with_ids({'id': i, **g}, ids) for i, g in more_cards['groups'].items()]

# Joints, landmarks and spaces: names and texts without a shape (models/body/points/build.py).
points_at = f'{HERE}/points'
ids = taken_in(json.load(open(f'{points_at}/sources.json')), 'PT')
points = [with_ids(p, ids) for p in json.load(open(f'{points_at}/points.json'))]
# A joint leads to the word group of its bones and ligaments, a space to that of its borders and contents (research/body/study.json), if there is one.
word_groups = {g['id'] for g in study['groups']}
for p in points:
    stem = re.sub(r'^(left|right)-', '', p['id'])
    if group := next((g for g in (stem, stem + 's', {'temporomandibular-joint': 'jaw-joint', 'anterior-triangle-of-neck': 'anterior-triangle', 'posterior-triangle-of-neck': 'posterior-triangle'}.get(stem)) if g in word_groups), None):
        p['shows'] = group
    if held := {'carpal-tunnel': ['flexor-digitorum-superficialis', 'flexor-digitorum-profundus', 'flexor-pollicis-longus'], 'cubital-fossa': ['biceps-brachii']}.get(stem):
        p['holds'] = held  # muscles that lie in the space; the others of its group are its borders

# What the pieces modelled for this body say about their own parts (models/body/<piece>/parts.json), under source ids of
# their own letter. It stands until a part has a description that was checked, and its status and caveat stay.
pieces, piece_sources, joined = {}, {}, []
for folder, letter in (('nerves', 'N'), ('nerve-net', 'T'), ('organs', 'G'), ('muscles', 'K'), ('head-vessels', 'C'), ('pelvis-vessels', 'D'), ('rib-cartilages', 'Q'), ('joints-lower', 'J'), ('joints-upper', 'H'), ('muscle-mends', 'Z'), ('vessel-mends', 'E'), ('belly', 'F'), ('head-mends', 'HN')):
    if not any(p.get('from') == folder or folder in p.get('completed_by', []) for p in info.values()):
        continue
    joined.append(folder)
    logs.append(f'{ROOT}/research/body/facts/{folder}.json')
    listed = [s for s in json.load(open(f'{HERE}/{folder}/sources.json')) if not s.get('used_for', '').startswith('Read for comparison')]
    new = {source['id']: f'{letter}{i}' for i, source in enumerate(listed, 1)}
    for source in listed:
        piece_sources[new[source['id']]] = {'id': new[source['id']], 'title': source['title'], 'url': source['url'], 'licence': source['licence'], 'credit': source.get('credit') or source.get('used_for', ''), 'accessed': source.get('checked')}
    for p in json.load(open(f'{HERE}/{folder}/parts.json')):
        if p['id'] in pieces:  # two pieces have worked on it: both say what they did
            p['note'] = ' '.join(filter(None, (pieces[p['id']]['note'], p.get('note'))))
        pieces[p['id']] = {'summary': p.get('summary'), 'status': None if 'in_place_of' in p else p['status'], 'note': p.get('note'), 'facts': [{**f, 'source': new[f['source']]} for f in p.get('facts', [])], 'sources': [new[x] for x in p.get('sources', [])]}

# Names on the model, the most telling first; the rest get theirs as one comes closer.
LABELS = ['heart', 'liver', 'left-rectus-femoris', 'right-femur', 'left-pectoralis-major', 'right-humerus', 'left-deltoid', 'right-tibia', 'left-external-oblique', 'stomach', 'left-gastrocnemius', 'frontal-bone',
          'transverse-colon', 'right-upper-lobe', 'right-lower-lobe', 'left-biceps-brachii', 'left-tibialis-anterior', 'right-clavicle', 'sternum', 'mandible', 'left-sartorius', 'left-gluteus-maximus', 'left-trapezius', 'left-latissimus-dorsi',
          'cerebrum', 'cerebellum', 'spinal-cord', 'right-sciatic-nerve', 'left-sciatic-nerve', 'aorta', 'inferior-vena-cava', 'right-femoral-artery', 'left-femoral-artery', 'right-brachial-artery', 'left-carotid-artery', 'right-external-carotid-artery', 'right-facial-artery', 'right-jugular-vein', 'venous-sinuses', 'trachea', 'diaphragm', 'larynx',
          'jejunum', 'ileum', 'esophagus', 'pancreas', 'gallbladder', 'left-kidney', 'right-kidney', 'bladder', 'spleen', 'thymus', 'thyroid-gland', 'pituitary-gland', 'hypothalamus', 'left-adrenal-gland', 'prostate', 'right-hip-bone', 'sacrum', 'right-scapula', 'right-radius', 'right-ulna', 'right-fibula',
          'right-brachial-plexus', 'right-median-nerve', 'right-femoral-nerve', 'right-tibial-nerve', 'right-ulnar-nerve', 'right-vagus-nerve', 'cauda-equina', 'right-middle-lobe', 'left-upper-lobe', 'left-lower-lobe',
          'thoracic-duct', 'right-armpit-lymph-nodes', 'left-groin-lymph-nodes', 'right-neck-lymph-nodes', 'left-leg-lymph-vessels', 'left-palatine-tonsil', 'right-parotid-gland']


def at_home(pid, systems):
    """The opening view: muscles on the body's left, and on its right what lies beneath them."""
    if pid in ('skin', 'urethra', 'venous-sinuses', 'brain-veins') or systems[0] == 'reproductive':
        return False
    if systems[0] == 'muscular':
        return pid == 'right-orbicularis-oris' or not pid.startswith('right-') and pid != 'pelvic-floor'  # the lips are closed
    if systems[0] == 'circulatory' or info[pid].get('from') == 'nerves' or systems[0] == 'nervous' and info[pid].get('from') == 'head-mends':
        return not pid.startswith('left-')
    if pid.endswith(('lymph-nodes', 'lymph-vessels')) or pid in ('thoracic-duct', 'right-lymphatic-duct') or info[pid].get('from') == 'nerve-net':
        return False  # too fine to be told from the vessels and nerves around them
    return True


def name_of(pid, name):
    """(name, other names) of a part, by the list all pages share; what is not in it has its proper name from the source, put into our way of writing."""
    if known := called(NAMES, pid):
        return known
    name = re.sub(r'\bof (left|right) ', r'of the \1 ', re.sub(r'(metacarpal|metatarsal) bone', r'\1', name))
    return name.replace('big toe', 'great toe'), {'find': ['big toe']} if 'big toe' in name else {}


def short(name):
    name = re.sub(r' \(.*?\)', '', re.sub(r'^(Left|Right) ', '', re.sub(r' of the (left|right)\b', ' of the', name)))
    return name[:1].upper() + name[1:]


GROUPS = r'muscles|nerves|teeth|gums|cartilages|discs|sesamoids|lumbricals|interossei|pelvic-floor|bands|ducts|flexors|scalenes|ears|optic|testes|sperm|seminal|nodes|lymph|bronchial|skin'  # several things under one name: a size would say little


def size_of(pid, m):
    w, d, h = m['size_mm']
    if pid in pieces or 'half_of' in info[pid] or re.search(GROUPS, pid) or info[pid]['systems'][0] == 'circulatory' and pid not in ('heart', 'aorta'):
        return None
    if m['length_mm'] > 2.2 * sorted(m['size_mm'])[0] and info[pid]['systems'][0] in ('skeletal', 'muscular'):
        return {'label': 'Length in this body', 'value': f"{m['length_mm']:.0f} mm", 'source': 'A1'}
    return {'label': 'Size in this body', 'value': f'{h:.0f} mm high, {w:.0f} mm wide, {d:.0f} mm deep', 'source': 'A1'}


# How this body differs from what its description says of most.
DIFFERS = {'deep-arm-veins': 'Drawn as one vein beside each artery, not two', 'shoulder-veins': 'The suprascapular vein ends in the subclavian vein', 'superior-vena-cava': 'Shorter, about 3.5 cm (1.4 in)'}

# Shapes with a known error of place: their note stands on the sheet at once, not under "More facts" ("wrong" in web/kit/MANIFEST.md).
WRONG = {'femoral-nerve', 'sphenomandibular-ligament', 'hypoglossal-nerve', 'olfactory-nerve', 'azygos-veins', 'carotid-artery', 'adductor-magnus'}
# A piece of these was added or redrawn, as their notes say.
PARTIAL = set('''aorta femoral-artery carotid-artery jugular-vein eye-socket-nerves linea-alba inner-intercostal-muscles adductor-pollicis extensor-digitorum erector-spinae vertebral-arteries small-aorta-branches
    chest-wall-veins femoral-vein ulnar-artery hand-veins anal-sphincter rectum coronary-arteries heart-veins submandibular-gland portal-vein celiac-arteries urethra rib-cartilages superior-mesenteric-artery iliac-arteries
    sympathetic-trunk ears skin'''.split())
# What the notes of the pieces do not say.
MORE_NOTE = {'azygos-veins': 'In this body the azygos vein lies up to 5 mm inside some thoracic vertebrae; in life it runs on their front.',
             'carotid-artery': 'In this body it lies in front of the lower end of the thyroid gland; in life the gland lies in front of it.',
             'femoral-nerve': 'Above the groin the nerve runs through the intestine of this body; in life it lies behind the intestine, first in the psoas major, then between that muscle and the iliacus.',
             'popliteal-artery': 'In this body it forks lower than usual: the anterior tibial artery leaves it about 5 cm (2 in) below the head of the fibula.',
             'anterior-tibial-artery': 'In this body it starts lower than usual, about 5 cm (2 in) below the head of the fibula.',
             **dict.fromkeys(['inferior-vena-cava', 'iliac-veins'], 'In this body the two common iliac veins join in front of the fourth lumbar vertebra, one higher than usual.'),
             'ears': "Shown as bare cartilage, so without the earlobe, which belongs to the skin. The lower edge is approximate, drawn after figures in Gray's Anatomy of 1918.",
             'skin': 'Not as measured everywhere: the groin is smoothed over, a deep fold in the left thigh is replaced by the shape of the right one, and both calves are pushed outward by up to 14 mm, because the calf muscles came through.',
             'adductor-magnus': 'In this body its lowest tendon ends about 7 mm short of the adductor tubercle, which it reaches in life.'}

NOT_SHOWN = {'ethmoid': 'Not shown: the sinuses, hollows full of air in this and other bones around the nose.',
             'right-maxilla': 'Breathing shows this half only: it is the floor and one side wall of the nose, and from the open side one can look in.'}
# What the sheet says where only a stretch of a great vessel is shown.
COPY_NOTE = {**dict.fromkeys(['aorta-of-the-belly', 'vena-cava-of-the-kidneys', 'vena-cava-of-the-liver'], 'Only its stretch in the abdomen is shown here. All of it stands under Circulatory.'),
             'aorta-of-the-testes': 'Only the stretch the testicular arteries come from is shown here. All of it stands under Circulatory.',
             'vena-cava-of-the-testes': 'Only the stretch the testicular veins run to is shown here, with the start of the left renal vein. All of it stands under Circulatory.',
             **dict.fromkeys(['aorta-of-the-chest', 'vena-cava-of-the-chest'], 'Only its end at the heart is shown here. All of it stands under Circulatory.')}

drafts = open(f'{ROOT}/models/drafts.txt').read().split()  # pages that were not audited yet
finished = lambda organ: organ not in drafts and os.path.exists(f'{ROOT}/web/{organ}/poster.jpg')


def bounds(page):
    """{part: (lowest, highest corner)} in mm, body axes, of the model a page shows."""
    data = open(f'{ROOT}/web/{page}/model.glb', 'rb').read()
    gltf = json.loads(data[20:20 + int.from_bytes(data[12:16], 'little')])
    out = {}
    for node in gltf['nodes']:
        if 'mesh' not in node or 'part' not in node.get('extras', {}):
            continue
        assert not {'rotation', 'scale', 'matrix'} & set(node), node
        x, y, z = node.get('translation', (0, 0, 0))
        for primitive in gltf['meshes'][node['mesh']]['primitives']:
            a = gltf['accessors'][primitive['attributes']['POSITION']]
            lo, hi = ([1000 * (v[0] + x), -1000 * (v[2] + z), 1000 * (v[1] + y)] for v in (a['min'], a['max']))
            old = out.get(node['extras']['part'], (lo, hi))
            out[node['extras']['part']] = [min(q) for q in zip(lo, hi, old[0])], [max(q) for q in zip(lo, hi, old[1])]
    return out


IN_PLACE = {'male', 'lungs', 'stomach', 'liver', 'muscle', 'pancreas', 'knee'}  # modeled where they lie in this body


def organ_fit(organ, theirs, here):
    """How an organ of its own fits where this body has it: matched by the size and place of some of its parts, or of one of its groups."""
    if organ in IN_PLACE:
        return {'scale': 1, 'offset': [0, 0, 0]}
    own = bounds(organ)
    if organ in AT:
        return {'scale': 1, 'offset': [x / 1000 for x in AT[organ]]}
    if organ == 'lymph-node':  # one node stands for all: it opens where the chosen group lies
        return {'scale': 1, 'offset': [round((measure[here]['min_mm'][k] + measure[here]['max_mm'][k]) / 2000, 5) for k in range(3)]}
    if isinstance(theirs, str):
        theirs = [p['id'] for p in json.load(open(f'{ROOT}/web/{organ}/manifest.json'))['parts'] if p['group'] == theirs]
    a, b = [min(own[i][0][k] for i in theirs) for k in range(3)], [max(own[i][1][k] for i in theirs) for k in range(3)]
    if organ == 'ear':  # the body's part holds both ears, the page shows the right one
        c, d = RIGHT_EAR
    else:
        c, d = [min(measure[i]['min_mm'][k] for i in here) for k in range(3)], [max(measure[i]['max_mm'][k] for i in here) for k in range(3)]
    scale = 1
    for k in range(3):
        scale *= ((d[k] - c[k]) / (b[k] - a[k])) ** (1 / 3)
    return {'scale': round(scale, 4), 'offset': [round(((c[k] + d[k]) / 2 - scale * (a[k] + b[k]) / 2) / 1000, 5) for k in range(3)]}


PELVIS = ['left-hip-bone', 'right-hip-bone', 'sacrum']
RIGHT_EAR = (-84.4, -103.8, 1479.8), (-57.9, -66.6, 1536.6)  # mm, the right half of FJ2811
AT = {'skin': (-226, -66, 1000)}  # mm: an enlarged block has no place of its own, so the way in leads to the right forearm
# Parts that have a model of their own: part of the body: (organ, words on the button, its parts that match (or their group), the body's parts they match)
INSIDE = {  # the heart by its walls and chambers, without the great vessels, which the body has as parts of their own
          'heart': ('heart', 'Look inside the heart', ['left-ventricle', 'right-ventricle', 'left-atrium', 'right-atrium-front', 'right-atrium-back', 'interventricular-septum'], ['heart']),
          'left-eye': ('eye', 'Look inside the eye', ['sclera'], ['left-eye']), 'right-eye': ('eye', 'Look inside the left eye', ['sclera'], ['left-eye']),
          'left-kidney': ('kidney', 'Look inside the kidney', ['cortex', 'cortex-front'], ['left-kidney']), 'right-kidney': ('kidney', 'Look inside the left kidney', ['cortex', 'cortex-front'], ['left-kidney']),
          **{pid: ('brain', 'Look inside the brain', 'cerebral-cortex', ['cerebrum']) for pid in ('cerebrum', 'cerebellum', 'brain-stem')},
          **{pid: ('lungs', 'Look inside the lungs', None, None) for pid in ('left-upper-lobe', 'left-lower-lobe', 'right-upper-lobe', 'right-middle-lobe', 'right-lower-lobe', 'trachea',
                                                                             *(f'{side}-{tree}' for side in ('left', 'right') for tree in ('bronchial-tree', 'lung-arteries', 'lung-veins')))},
          'ears': ('ear', 'Look inside the right ear', ['outer-ear'], None), 'skin': ('skin', 'Look inside the skin', None, None),
          'stomach': ('stomach', 'Look inside the stomach', None, None), 'pancreas': ('pancreas', 'Look inside the pancreas', None, None),
          **{pid: ('lymph-node', 'Look inside a lymph node', None, pid) for pid in measure if pid.endswith('-lymph-nodes')}, 'liver': ('liver', 'Look inside the liver', None, None),
          'right-biceps-brachii': ('muscle', 'Look inside the muscle', None, None), 'left-biceps-brachii': ('muscle', 'Look inside the right biceps', None, None),
          **{f'{side}-{pid}': ('knee', 'Look inside the knee' if side == 'right' else 'Look inside the right knee', None, None) for side in ('left', 'right')
             for pid in ('patella', 'patellar-ligament', 'medial-meniscus', 'lateral-meniscus', 'anterior-cruciate-ligament', 'posterior-cruciate-ligament', 'tibial-collateral-ligament', 'fibular-collateral-ligament')},
          **{pid: ('male', 'Look inside the male organs', None, None) for pid in ('testes', 'sperm-ducts', 'seminal-vesicles', 'prostate', 'penis')}}

sides = json.load(open(f'{HERE}/sides.json')) if os.path.exists(f'{HERE}/sides.json') else {}  # from tools/sides.py: the side a part lies free on
parts = []
for pid, p in info.items():
    if pid not in measure:
        continue
    copy, pid = pid, p.get('copy_of', pid)  # a great vessel shown a second time, only as far as a system needs it (prepare.py)
    # Left and right share one description, written for the pair.
    key = re.sub(r'-of-(left|right)-', '-of-', re.sub(r'^(left|right)-', '', pid))
    f = lobes.get(pid) or facts['parts'].get(key, {})
    name, also = name_of(copy if called(NAMES, copy) else pid, p['name'])  # a stretch of a vessel may have a name of its own
    entry = {'id': pid, 'name': name, 'short': short(name), **also, 'systems': p['systems'] + (['whole'] if at_home(pid, p['systems']) else [])}
    piece = pieces.get(p.get('half_of', pid), {})
    more, gone = more_rows.get(pid) or more_rows.get(key, {}), told_now.get(key, [])
    fresh = {r['label']: r for r in more.get('facts', [])}
    old_rows = f.get('facts') or piece.get('facts', [])
    rows = [fresh.pop(r['label'], r) for r in old_rows if r['label'] not in gone] + list(fresh.values()) + [r for r in [size_of(pid, measure[pid])] if r] + ([{'label': 'In this body', 'value': DIFFERS[key], 'source': 'A1'}] if key in DIFFERS else [])
    if rows:
        entry['facts'] = rows
    if pid in LABELS:
        entry['label'] = True
    if f.get('summary'):
        entry.update(summary=f['summary'], sources=f.get('sources', []))
    elif piece.get('sources'):
        entry.update({'summary': piece['summary']} if piece.get('summary') else {}, sources=piece['sources'])
    if copy == 'vena-cava-of-the-chest':  # the two side veins are not drawn there
        entry['summary'] = entry['summary'].replace(' Both are shown with it.', '')
    if more.get('sources'):
        entry['sources'] = list(dict.fromkeys(entry.get('sources', []) + more['sources']))
    for k in ('note', 'status'):
        if piece.get(k) or p.get(k):
            entry[k] = piece.get(k) or p[k]
    if key in MORE_NOTE:
        entry['note'] = ' '.join(filter(None, (entry.get('note'), MORE_NOTE[key])))
    if key in WRONG:
        assert entry.get('note'), key
        entry['wrong'] = True
    if key in PARTIAL and not entry.get('status'):
        entry['status'] = 'partial'
    if pid in NOT_SHOWN:
        entry['note'] = NOT_SHOWN[pid]
    if pid == 'skin':
        entry['ghost'] = True
    if pid in ('superior-mesenteric-artery', 'portal-vein'):
        entry['unlined'] = True  # the line would cover their fine arches
    if copy != pid:
        entry.update(id=copy, systems=p['systems'], standsFor=pid, note=COPY_NOTE[copy])
        if 'respiratory' in p['systems']:
            entry.pop('label', None)
    if copy in sides:
        entry['view'] = sides[copy]
    if pid in INSIDE and finished(INSIDE[pid][0]):
        organ, words, theirs, here = INSIDE[pid]
        entry.update(open=f'../{organ}/manifest.json', openLabel=words, openAt=organ_fit(organ, theirs, here))
    parts.append(entry)
parts.sort(key=lambda p: LABELS.index(p['id']) if p['id'] in LABELS else 99)

SEE_BONES = {'nervous', 'circulatory', 'respiratory', 'digestive', 'urinary', 'endocrine', 'lymphatic', 'reproductive'}  # systems that show the skeleton around them as glass
PLAIN = {'skeletal': 'skeleton and joints', 'nervous': 'brain and nerves', 'circulatory': 'heart and vessels', 'respiratory': 'breathing', 'digestive': 'food and digestion', 'urinary': 'kidneys, bladder', 'endocrine': 'hormone glands', 'lymphatic': 'lymph and defense', 'skin': 'skin'}  # everyday words for the systems list
systems = [{'id': 'whole', 'name': 'Whole body', 'detail': 'Muscles on one side, what they cover on the other', 'view': {'azimuth': 24, 'elevation': 3}}]  # turned a little, so that he does not stare at who opens the page
for k, (name, detail, also) in SYSTEMS.items():
    if any(k in p['systems'] for p in parts):
        name = NAMES['chip'].get(name, (name,))[0]
        systems.append({'id': k, 'name': name, 'title': f'{name} system', 'detail': detail, **({'plain': PLAIN[k]} if k in PLAIN else {}), **({'also': also} if also else {}), **({'through': ['skeletal', *(['jejunum', 'ileum'] if k == 'circulatory' else [])]} if k in SEE_BONES else {})})
    if k == 'reproductive':  # this body is a man's: a woman's organs have a page of their own, and so have his
        doors = [{'id': o, 'name': n, 'open': f'../{o}/manifest.json', 'openAt': organ_fit(o, theirs, PELVIS)} for o, n, theirs in (('female', 'Female', ['pelvis']), ('female-pelvis', 'Female, in place', ['pelvis', 'pelvis-left']), ('male', 'Male', ['pelvis'])) if finished(o)]
        if doors:
            systems[-1]['doors'] = doors

FINE = os.path.exists(f'{ROOT}/web/body/threads.glb')  # the fine branches of the nerves (models/body/nerve-net)
checked = max(json.load(open(log))['checked_on'] for log in (path.replace('.json', '.check.json') for path in logs) if os.path.exists(log))  # the newest second reading
cited = {x for p in parts + points + cards for x in p.get('sources', []) + [f['source'] for f in p.get('facts', [])]} | {t['source'] for t in study['terms']} | ({i for i in piece_sources if i[0] == 'T'} if FINE else set())
manifest = {
    'id': 'body', 'order': 1, 'title': 'The human body', 'kicker': 'Life size', 'category': 'The body', 'checked': checked,
    'blurb': 'A whole man, system by system. Choose a system, zoom in, tap any bone, muscle, vessel or organ to see what it is, and look inside the parts that have a model of their own.',
    'model': 'model.glb', 'tissue': {'lung': {'mottle': .2, 'over': 6, 'relief': .12, 'fine': 1.2, 'fields': [15, .7], 'ink': '#885860'}, 'cornea': {'clear': [.03, .42], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'bursa': {'clear': [.06, .5], 'mottle': 0, 'over': 1, 'relief': 0, 'fine': 1}, 'hypothalamus': {'mottle': .12, 'over': 5, 'relief': .14, 'fine': 1}, 'ligament': {'strands': [1, .32], 'glint': [.06, .06, .06]}}, 'environment': '../env/studio_small_08_1k.hdr', 'environmentIntensity': 0.55, 'autoRotate': False, 'context': 0.07,
    'keyLight': {'azimuth': -34, 'elevation': 38, 'intensity': 2.4, 'color': '#fff3e6', 'follow': True},
    'camera': {'azimuth': 0, 'elevation': 3, 'fov': 24}, 'scale': 'Life size: this body stands 1.72 m tall',
    'home': 'whole', 'systems': systems, 'parts': parts, 'points': points, 'cards': cards, **({'threads': {'file': 'threads.glb', 'system': 'nervous'}} if FINE else {}),
    'notes': [
        'The body is built on MRI scans of one man, taken 2 mm apart. Medical illustrators sculpted the detail the scans do not show, after textbooks and atlases (source A3). Colors are approximate.',
        'Where the source has a vessel or a small muscle on one side only, the mirror image of it stands on the other. Pieces of one organ were joined where they met in cracks.',
        'The fine fibers and the pale tendon ends of the muscles are drawn by rule, along the shortest way to where the muscle ends. They are not measured. The pale middle of the diaphragm was outlined after a plate in Gray’s Anatomy of 1918.',
        *(['The spinal cord and the nerves were modeled for this page from textbooks and published measurements: the common courses, not those of this man.'] if 'nerves' in joined else []),
        *(['The fine branches show which nerve reaches which skin, muscle or organ. Their exact paths are drawn by rule, since every person’s differ, and they are drawn thicker than they are. Which nerve goes where was taken from sources T1 to T' + str(sum(i[0] == 'T' for i in piece_sources)) + '. From afar the branches to the organs and to the walls of the trunk are held back; come closer to see them.'] if FINE else []),
        *(['The lungs come from another man’s scan (the Human Reference Atlas), bent to fit this chest. The dark lines on them are soot, as in many adults; how much there is differs a lot. Thyroid, parotid glands, tonsils and the lymph system were modeled from published sizes and courses.'] if 'organs' in joined else []),
        *(['Latissimus dorsi, the muscles of the abdominal wall, the muscles of mastication, those of the face and the cartilages of the lower ribs are missing in the source. They were modeled between their attachments on these bones, after textbooks and measurements. So were the arteries and veins of the face, the great veins of the brain, the missing stretches of the neck vessels and the branches of the arteries of the pelvis, after their published courses and widths. Nearly all ligaments, the joint capsules, the bursae, the menisci and the discs of jaw, wrist and pubis are new too; some small ligaments and the joint cartilage are left out.'] if 'muscles' in joined else []),
        'Joints, landmarks and spaces have no shape of their own: a dot marks where each lies on this body. The middle of a space was judged by eye, halfway between its borders.',
        'Red, blue and violet on the vessels are a code, not their real color: oxygen-rich blood, oxygen-poor blood, and blood on its way from the intestines to the liver.',
        'The organs one can look into are models of their own, built from other people’s scans and published sizes, and scaled to fit this body.',
        'The descriptions were written from named sources with help from AI tools, and most were compared with those sources a second time, also with AI. No physician or teacher has reviewed this page yet. Where no newer source was free to use, lengths and counts come from Gray’s Anatomy of 1918 and may differ a little from today’s figures. This is for learning, not for medical decisions.',
    ],
    'sources': [{'id': 'A1', 'title': 'BodyParts3D 4.0: 2,234 modelled parts of an adult man', 'url': 'https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html', 'licence': 'CC BY 4.0', 'credit': 'BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International'},
                {'id': 'A2', 'title': '3D Reference Organ for Lung, Male v1.4 (Human Reference Atlas)', 'url': 'https://doi.org/10.48539/HBM532.KLZD.394', 'licence': 'CC BY 4.0', 'credit': 'Kristen Browne and Heidi Schlehlein, 2024; HuBMAP CCF 3D Reference Object Library'},
                {'id': 'A3', 'title': 'BodyParts3D: 3D structure database for anatomical concepts (Nucleic Acids Research, 2009)', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC2686534/', 'licence': 'CC BY-NC 2.0 UK; read for facts only', 'credit': 'Nobutaka Mitsuhashi and others'}] + [source for source in facts['sources'] + list(piece_sources.values()) if source['id'] in cited],
    'credits': ['Shapes: BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html). Joined, thinned, smoothed at the groin and painted for this page.',
                'Lungs: Browne, Kristen, and Heidi Schlehlein. 2024. "3D Reference Organ for Lung, Male v1.4." https://doi.org/10.48539/HBM532.KLZD.394 HuBMAP CCF 3D Reference Object Library, CC BY 4.0. Made from the Visible Human Male, courtesy of the U.S. National Library of Medicine. Changed: bent to fit this chest, painted.',
                'Ears: F. Brinkmann and others, The FABIAN head-related transfer function data base, TU Berlin 2017, https://doi.org/10.14279/depositonce-5718.5, CC BY 4.0. Changed: right ear cut out, given a thickness, reduced, scaled and mirrored for the left.',
                "Skin areas of the nerves and the pale middle of the diaphragm drawn after plates in Gray's Anatomy, 20th edition, 1918.",
                'Terms: Medical Subject Headings (MeSH), 2027 version, courtesy of the U.S. National Library of Medicine, which has not reviewed or endorsed this page.'],
}
# The wording of the licences, looked up once more for the release (research/release/licences.json).
licences = {(r['id'], r['old']): r['new'] for r in json.load(open(f'{ROOT}/research/release/licences.json'))['rows'] if r['file'] == 'web/body/manifest.json'}
for source in manifest['sources']:
    source['licence'] = licences.get((source['id'], source.get('licence')), source.get('licence'))
json.dump(manifest, open(f'{ROOT}/web/body/manifest.json', 'w'), indent=1, ensure_ascii=False)
for p in points:
    assert p['on'] in {q['id'] for q in parts} and p['id'] not in {q['id'] for q in parts}, p['id']
print(len(parts), 'parts;', len(points), 'points;', sum('whole' in p['systems'] for p in parts), 'in the opening view;', sum('summary' in p for p in parts), 'with a sourced description; labels without a part:', [x for x in LABELS if x not in info])
