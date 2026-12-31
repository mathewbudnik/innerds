"""Puts places.py and texts.py together into points.json and sources.json, and checks them:
    python3 -B models/body/points/build.py
It reads the snapshot models/body/now (tools/body_now.py) and web/body/manifest.json, and writes only in this folder."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, f'{ROOT}/tools']
os.chdir(ROOT)
import numpy as np
import body_now as now
from places import places, view
from texts import TEXTS, CHAPTERS

SEEN = '2026-12-29'
LATER = dict.fromkeys(['G181', 'G931', 'S538507', 'S535432', 'S541026', 'G902', 'S531473'], '2026-12-30')
ORDER = ['joint', 'landmark', 'space']
SYSTEM = {'mediastinum': 'skeletal', 'pleural-cavity': 'respiratory', 'pericardial-cavity': 'circulatory', 'peritoneal-cavity': 'digestive', **dict.fromkeys(['superior-trunk', 'middle-trunk', 'inferior-trunk', 'lateral-cord', 'posterior-cord', 'medial-cord'], 'nervous')}
# an opening is marked in its middle: how far, in mm, the nearest bone may lie
OPEN = {'foramen-magnum': 20, 'obturator-foramen': 20, 'vertebral-foramen': 14, 'intervertebral-foramen': 9, 'foramen-ovale': 2,
        'superior-orbital-fissure': 5, 'optic-canal': 5, 'foramen-rotundum': 5, 'hypoglossal-canal': 5, 'internal-acoustic-meatus': 5, 'mental-foramen': 5, 'jugular-foramen': 7, 'carotid-canal': 4, 'stylomastoid-foramen': 4, 'foramen-spinosum': 3, 'foramen-lacerum': 2}
P = places()


def source(key):
    n = key[1:]
    if key[0] == 'G':
        return dict(id=f'gray-1918-p{n}', title=f"Gray's Anatomy, 1918 edition, page {n}", url=f'https://archive.org/details/anatomyofhumanbo1918gray/page/{n}/mode/1up',
                    licence='Public domain', credit='Henry Gray, Warren H. Lewis; Lea and Febiger, 1918; read in full text through the Internet Archive', accessed=LATER.get(key, SEEN))
    title, who, year = CHAPTERS[n]
    return dict(id=f'statpearls-nbk{n}', title=f'StatPearls: {title}', url=f'https://www.ncbi.nlm.nih.gov/books/NBK{n}/',
                licence='CC BY-NC-ND 4.0; used for facts only, no text copied', credit=f'{who}; StatPearls Publishing LLC, {year}' + ('; read through Europe PMC' if key in LATER else ''), accessed=LATER.get(key, SEEN))


points, cited = [], {}
for i, (kind, name, short, also, find, summary, facts, note) in sorted(TEXTS.items(), key=lambda kv: ORDER.index(kv[1][0])):
    sides = ['left', 'right'] if f'left-{i}' in P else [None]
    for side in sides:
        k = f'{side}-{i}' if side else i
        put = lambda t: re.sub('^SIDE', side.capitalize(), t).replace('SIDE', side) if side else t
        on, at, _ = P[k]
        az, el = view(k)
        p = dict(id=k, name=put(name), **({'short': put(short)} if short else {}), kind=kind, on=on, at=[round(float(v) / 1000, 5) for v in at],
                 system=SYSTEM.get(i, 'muscular' if kind == 'space' else 'skeletal'), summary=summary,
                 facts=[dict(label=a, value=put(b), source=source(c)['id']) for a, b, c in facts],
                 **({'also': also} if also else {}), **({'find': find} if find else {}), **({'note': note} if note else {}),
                 sources=list(dict.fromkeys(source(c)['id'] for _, _, c in facts)), view=dict(azimuth=az, elevation=el))
        points.append(p)
        cited |= {source(c)['id']: source(c) for _, _, c in facts}

# ---- checks
bad, off = [], []
if set(P) != {p['id'] for p in points}: bad.append(f"places without a text or the other way round: {set(P) ^ {p['id'] for p in points}}")
body = json.load(open('web/body/manifest.json'))
names = {p['name'].lower(): p['id'] for p in body['parts']}
ids = {p['id'] for p in body['parts']}
mine = {p['id'] for p in points}
for p in points:
    k, n = p['id'], len(p['summary'].split())
    if not 8 <= n <= 45: bad.append(f'{k}: summary has {n} words')
    if not 1 <= len(p['facts']) <= 5: bad.append(f"{k}: {len(p['facts'])} facts")
    for f in p['facts']:
        if len(f['label']) > 18 or len(f['value']) > 90: bad.append(f"{k}: too long: {f['label']}: {f['value']} ({len(f['value'])})")
    text = ' '.join([p['name'], p['summary'], p.get('note', '')] + [f['value'] for f in p['facts']])
    if re.search(r'[—–]| - ', text): bad.append(f'{k}: a dash')
    if 'SIDE' in json.dumps(p): bad.append(f'{k}: SIDE left in')
    if k in ids: bad.append(f'{k}: a part of the body has this id')
    if p['on'] not in ids: bad.append(f"{k}: no part {p['on']}")
    if p['name'].lower() in names: print(f"  note: {k} has the name of the part {names[p['name'].lower()]}: {p['name']}")
    want = {'joint': ['Type', 'Bones', 'Moves', 'Held by'], 'space': ['Borders', 'Holds'], 'landmark': []}[p['kind']]
    miss = [w for w in want if w not in {f['label'] for f in p['facts']}]
    if miss: bad.append(f'{k}: no fact {miss}')
    if p['kind'] == 'landmark':
        V, F = now.part([p['on']])[:2]
        V = np.asarray(V, float)
        at, T = np.array(p['at']), V[F]
        T = T[np.argsort(((T.mean(1) - at) ** 2).sum(1))[:300]]  # the nearest triangles, each at 231 places
        u = np.array([(i, j, 20 - i - j) for i in range(21) for j in range(21 - i)]) / 20
        d = np.sqrt((((u @ T) - at) ** 2).sum(-1)).min() * 1000
        off.append(d)
        if d > OPEN.get(re.sub('^(left|right)-', '', k), 1):
            bad.append(f'{k}: {d:.1f} mm from the surface of {p["on"]}')
if len(mine) < len(points): bad.append('two points share an id')
sides = {re.sub(r'^(left|right)-', '', k) for k in mine if re.match('left-|right-', k)}
for s in sides:
    if not {f'left-{s}', f'right-{s}'} <= mine: bad.append(f'{s}: one side only')

for name, data in ('points', points), ('sources', sorted(cited.values(), key=lambda s: (s['id'].split('-')[0], int(re.sub(r'\D', '', s['id'].split('-')[-1]))))):
    json.dump(data, open(f'{HERE}/{name}.json', 'w'), ensure_ascii=False, indent=1)
kinds = {k: (sum(v[0] == k for v in TEXTS.values()), sum(p['kind'] == k for p in points)) for k in ORDER}
print(', '.join(f'{b} {k}s of {a} kinds' for k, (a, b) in kinds.items()), f'; {len(points)} points, {len(cited)} sources, {len(bad)} problems; the landmarks lie at most {max(off):.2f} mm from the surface of their bone')
print('\n'.join(bad))
sys.exit(bool(bad))
