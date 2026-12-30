"""Measures nerves.glb, as written to disk, against the body it was made for, and writes measure.json. All lengths in mm.

    python3 models/body/nerves/check.py            (build.py runs it at the end)

The meshes are read from the file; the centre lines come from tmp/routes.pkl, which build.py writes in the same run.
"""
import struct
from collections import defaultdict

from build import SEEN
from geom import tube
from routes import *

r1 = lambda x, k=1: round(float(x), k)
SIDES = (('left', 1), ('right', -1))
KEEP = pickle.load(open(f'{HERE}/tmp/routes.pkl', 'rb')); T = KEEP['tubes']
PID = lambda t: t['part'] if t['part'] in ('spinal-cord', 'cauda-equina') else f"{t['side']}-{t['part']}"
N = Nerves(); BONE, SKIN = N.BONE, N.SKIN; out = {}


def read_glb(path):
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; j, data = json.loads(raw[20:20 + n]), raw[28 + n:]
    def array(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; kind = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a['componentType']]; k = {'SCALAR': 1, 'VEC3': 3}[a['type']]
        return np.frombuffer(data, kind, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    up = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1).astype(float)      # glTF has Y up
    return j, len(raw), {q['name']: dict(v=up(array(m['attributes']['POSITION'])) * 1000, n=up(array(m['attributes']['NORMAL'])), f=array(m['indices']).reshape(-1, 3).astype(int), has=sorted(m['attributes']), extras=q.get('extras', {}))
                         for q in j['nodes'] for m in [j['meshes'][q['mesh']]['primitives'][0]]}


# ---------------------------------------------------------------- the file and its meshes
doc, size, PART = read_glb(f'{HERE}/nerves.glb'); tubes_of = defaultdict(list)
for t in T: tubes_of[PID(t)].append(t)
faults = []; least = 1e9; shortest = 1e9
for pid, m in PART.items():
    v, f = m['v'], m['f']; e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); key = e[:, 0] * len(v) + e[:, 1]; back = e[:, 1] * len(v) + e[:, 0]
    if len(np.unique(key)) != len(key) or not np.isin(back, key).all(): faults.append(f'{pid}: not closed')
    if len(np.unique(np.round(v, 3), axis=0)) != len(v) or len(np.unique(f)) != len(v): faults.append(f'{pid}: doubled or loose points')
    n, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v),) * 2), directed=False)
    if n != len(tubes_of[pid]): faults.append(f'{pid}: {n} pieces for {len(tubes_of[pid])} nerves')
    if min(volume(v, f[l[f[:, 0]] == k]) for k in range(n)) <= 0: faults.append(f'{pid}: turned inside out')
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar = np.linalg.norm(c, axis=1) / 2; least = min(least, ar.min()); shortest = min(shortest, np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1).min())
    if ((m['n'][f] * c[:, None]).sum(2) <= 0).mean() > .001: faults.append(f'{pid}: normals')
    if m['extras'].get('part') != pid or m['extras'].get('kind') != 'nerve': faults.append(f'{pid}: properties')
total = sum(len(m['f']) for m in PART.values())
out['file'] = {'parts': len(PART), 'triangles': total, 'triangles allowed': 60000, 'megabytes': r1(size / 1e6, 2), 'extensions': doc.get('extensionsUsed', []), 'textures': len(doc.get('textures', [])), 'materials': len(doc.get('materials', [])),
               'nodes with a transform': sum(bool({'matrix', 'translation', 'rotation', 'scale'} & set(q)) for q in doc['nodes']), 'attributes': sorted({a for m in PART.values() for a in m['has']}), 'single nerves (closed tubes)': len(T),
               'faults (not closed, loose, doubled, inside out, wrong normals or properties)': faults, 'smallest face, mm2': r1(least, 4), 'shortest edge': r1(shortest, 3)}

# ---------------------------------------------------------------- the same tubes built again from the stored lines, so that every point of the file has its nerve
skin_of = [tube(t['p'], t['a'], t['b'], t['wide'], t['sides'], t['u'], [.3 if t[k] == 'hid' else 1.4 for k in ('start', 'end')], t.get('first')) for t in T]; tri = np.concatenate([v[f] for v, f in skin_of]); own = np.repeat(np.arange(len(T)), [len(f) for v, f in skin_of])
PT = np.concatenate([v for v, f in skin_of] + [v[f].mean(1) for v, f in skin_of]); TI = np.concatenate([np.repeat(np.arange(len(T)), [len(x[k]) for x in skin_of]) for k in (0, 1)])                # corners and middles of all faces, and the nerve of each
out['file']['largest distance of a point of the file from the stored nerves'] = r1(max(cKDTree(np.concatenate([skin_of[i][0] for i, t in enumerate(T) if PID(t) == pid])).query(m['v'])[0].max() for pid, m in PART.items()), 4)

# ---------------------------------------------------------------- bends, forks, and where branches begin
bend = []; radius = []; middle = []; mid = np.vstack([t['p'] for t in T]); thin_ = np.concatenate([np.minimum(t['a'], t['b']) for t in T]); of = np.repeat(np.arange(len(T)), [len(t['p']) for t in T]); tree = cKDTree(mid)
for i, t in enumerate(T):
    k = arc(t['p']) / arc(t['p'])[-1]; q = np.stack([np.interp(t['u'], k, t['p'][:, j]) for j in range(3)], 1); w = np.interp(t['u'], k, np.maximum(t['a'], t['b'])); group = 'face, scalp, neck, hands and feet' if SEEN.search(f"{t['part']}: {t['name']}") else 'all others'
    middle.append(q); d = np.diff(q, axis=0); l = np.linalg.norm(d, axis=1); d /= l[:, None]; a = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1)))
    bend += [(x, min(l[j], l[j + 1]), group, t['name'], t['side']) for j, x in enumerate(a) if not any(of[h] != i and np.linalg.norm(mid[h] - q[j + 1]) + .8 * w[j + 1] < thin_[h] for h in tree.query_ball_point(q[j + 1], 6))]                 # joints buried in another nerve are left out
    q = resample(t['p'], 1.0); s = arc(q); g = np.linalg.norm(np.gradient(tangent(q), axis=0), axis=1) / np.gradient(s); i = 2 + g[2:-2].argmax() if len(g) > 5 else 0; radius.append((1 / max(g[i], 1e-6) / np.interp(s[i] / s[-1], k, t['b']), t['name'], t['side']))
def spread(rows): x = np.array([b[0] for b in rows]); return {'joints': len(x), **{f'{n} are below': r1(np.percentile(x, k)) for n, k in (('half', 50), ('90 %', 90), ('99 %', 99))}, 'largest': [r1(max(rows)[0]), *max(rows)[3:]], 'over 20 degrees': int((x > 20).sum()), 'over 20 degrees between two pieces longer than 8 mm (these show as corners)': sum(b[0] > 20 and b[1] > 8 for b in rows)}
stump = []
for i, t in enumerate(T):
    kids = [o for c in T for e, k, o in c['links'] if k == i and e == 0]; L = arc(t['p'])[-1]
    if t['end'] == 'tip' and kids and t['name'] != 'cord' and L - max(kids) < 15: stump.append([t['name'], t['side'], r1(L - max(kids))])
out['bends'] = {'turn at a joint between two pieces of a tube, degrees (joints buried inside another nerve are left out)': {g: spread([b for b in bend if b[2] == g]) for g in ('face, scalp, neck, hands and feet', 'all others')},
                'tightest curve of a centre line, as a multiple of the nerve\'s half-width there (under 1 it would fold)': [r1(min(radius)[0], 2), *min(radius)[1:]], 'nerves that end in a stump less than 15 mm beyond their last branch': stump, 'sides of the tubes': {str(k): sum(t['sides'] == k for t in T) for k in sorted({t['sides'] for t in T})}}


def winding(q, a, b, c):
    """how many closed surfaces a point lies in, and which triangles count for it (sum of the solid angles of all triangles)"""
    a, b, c = a - q, b - q, c - q; la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    return np.arctan2(np.einsum('ij,ij->i', a, np.cross(b, c)), la * lb * lc + np.einsum('ij,ij->i', a, b) * lc + np.einsum('ij,ij->i', b, c) * la + np.einsum('ij,ij->i', c, a) * lb) / (2 * np.pi)


stem = Field(shapes('^(medulla oblongata|pons)$'), 1.0); loose = []; ends = 0
for i, t in enumerate(T):
    for e, how in ((0, t['start']), (-1, t['end'])):
        if how == 'hid': ends += 1; q = t['p'][e]; w = winding(q, tri[:, 0], tri[:, 1], tri[:, 2]); m = w[own != i].sum(); m = max(m, float(stem(q + A([1, 0, 0], [-1, 0, 0]))[0].min() < 0)); loose += [[t['name'], t['side'], r1(m, 2)]] if m < .5 else []
out['joints'] = {'branch ends that must lie inside another nerve, the cord or the brain stem': ends, 'of these, outside': loose}

# ---------------------------------------------------------------- bones and skin
CANALS = {('sacral-spinal-nerves', 'Sacrum'): 'canal and front holes of the sacrum (the sacrum of this body has no canal inside)', ('cauda-equina', 'Sacrum'): 'canal of the sacrum (not hollow in this body)', ('cauda-equina', 'Coccyx'): 'the thread that ties the cord to the coccyx',
          ('sympathetic-trunk', 'Sacrum'): 'front holes of the sacrum, where the short ties reach the nerves', ('sympathetic-trunk', 'temporal'): 'mouth of the carotid canal', ('pudendal-nerve', 'Sacrum'): 'fourth front hole of the sacrum', ('sacral-plexus', 'Sacrum'): 'front holes of the sacrum',
          ('facial-nerve', 'temporal'): 'inner ear canal and facial canal (closed in this body)', ('trigeminal-nerve', 'Mandible'): 'canal of the lower jaw', ('trigeminal-nerve', 'maxilla'): 'canal under the eye socket', ('trigeminal-nerve', 'phenoid'): 'oval and round holes of the skull base',
          ('trigeminal-nerve', 'temporal'): 'hollow for the trigeminal ganglion', ('vagus-nerve', 'ccipital'): 'jugular opening', ('vagus-nerve', 'temporal'): 'jugular opening', ('accessory-nerve', 'ccipital'): 'jugular opening', ('accessory-nerve', 'temporal'): 'jugular opening'}
JUST_BENEATH = {'transverse cervical': 'divides beneath the platysma, a thin muscle in the layer right under the skin [gray, 65266 and 29438]', 'back of': 'has pierced the deep fascia and runs under the skin of the back of the hand [gray, 66201 and 66335]', 'finger|thumb': 'the nerves of a finger run nearer to the skin than its arteries [gray, 66015]',
                'auriculotemporal': 'comes out from beneath the parotid gland and climbs over the zygomatic arch to the skin of the temple [gray, 63047]'}
bones, skin, parts, thin = defaultdict(lambda: [0, 0., None]), {}, {}, {}
for pid, m in PART.items():
    v, f = m['v'], m['f']; q = np.vstack([v, v[f].mean(1), (v[f[:, 0]] + v[f[:, 1]]) / 2, (v[f[:, 1]] + v[f[:, 2]]) / 2]); sd, _, who = union(N.bones, q, 30); mine = tubes_of[pid]
    line = np.vstack([t['p'] for t in mine]); free = np.concatenate([t['free'] for t in mine]); no = np.concatenate([np.full(len(t['p']), i) for i, t in enumerate(mine)]); at_ = cKDTree(line).query(q)[1]; hole = free[at_]
    if hole.any(): hole = hole | (cKDTree(line[free]).query(q)[0] < 3.5)
    for i in np.nonzero(sd < -.1)[0]:
        name = BONE.names[who[i]]; base = pid.replace('left-', '').replace('right-', ''); canal = next((c for (a, b), c in CANALS.items() if a == base and b in name), None) if hole[i] else None
        r = bones[(pid, name, canal or 'NOT IN A CANAL')]; r[0] += 1
        if -sd[i] > r[1]: r[1] = -sd[i]; r[2] = q[i].round(0).astype(int).tolist()
    d = -SKIN(v)[0]; at_ = no[cKDTree(line).query(v)[1]]; low = {}
    for i, t in enumerate(mine):
        if (at_ == i).any() and d[at_ == i].min() < 2: low[t['name']] = r1(d[at_ == i].min())
    if low: thin[pid] = low
    main = max(mine, key=lambda t: arc(t['p'])[-1]); parts[pid] = {'triangles': len(f), 'nerves': len(mine), 'length of all together': r1(sum(arc(t['p'])[-1] for t in mine), 0), 'longest single run': [main['name'], r1(arc(main['p'])[-1], 0)],
                                                               'nearest to bone outside its canals': r1(sd[~hole].min(), 2) if (~hole).any() else None, 'least depth under the skin': r1(d.min())}
rows = [{'part': a, 'bone': b, 'where': c, 'points inside': n, 'deepest': r1(x, 2), 'at': q} for (a, b, c), (n, x, q) in sorted(bones.items(), key=lambda r: (r[0][2] != 'NOT IN A CANAL', -r[1][1]))]
out['bones'] = {'points of the meshes tested': int(sum(len(m['v']) + 3 * len(m['f']) for m in PART.values())), 'inside a bone by more than .1 mm but not in a canal, groove or hole that it uses': [r for r in rows if r['where'] == 'NOT IN A CANAL'], 'in a canal or hole': [r for r in rows if r['where'] != 'NOT IN A CANAL']}
shallow = sorted({n for low in thin.values() for n in low}); why = {n: next((w for k, w in JUST_BENEATH.items() if re.search(k, n)), None) for n in shallow}; art = {}
for e in shapes('proper palmar digital artery'): x = -SKIN(mesh(e)[0])[0]; art[e['name']] = [r1(np.percentile(x, 5)), r1(np.median(x))]
out['skin'] = {'rule': 'at least 2 mm of cover, except where a source says that the nerve lies just beneath the skin', 'nerves with less than 2 mm somewhere, and why that is right': why, 'their least cover': thin,
               'for comparison: cover of the finger arteries that the body came with (5 % of the points have less than the first number, half less than the second)': art, 'outside the skin': [p for p, r in parts.items() if r['least depth under the skin'] < 0]}
FOR_SKIN = '^musculocutaneous|cutaneous|skin (branch|nerve)|supraclavicular|auricular|occipital|transverse cervical|iliohypogastric|ilio-inguinal|to the thigh|saphenous|superficial fibular, |^(radial|ulnar), back|^sural|heel branch'      # nerves that end in the skin
shallow_ends = sorted(((r1(-SKIN(t['p'][-1:])[0][0]), t['name'], t['side']) for t in T if re.search(FOR_SKIN, t['name']) and -1 not in [e for e, *_ in t['links']] + list(t.get('fork', {}))), reverse=True)
out['skin'].update({'free ends of nerves of the skin': len(shallow_ends), 'the five that end deepest under it, mm (passed up to 10)': shallow_ends[:5]})


# ---------------------------------------------------------------- vessels, organs and muscles, each shape looked at alone: the nearest one would hide those behind it
really = lambda f, q: inside(f.c.reshape(-1, 3).astype(float), np.arange(3 * len(f.c)).reshape(-1, 3), q)              # a second, independent test by rays: a distance may take its sign from a wrong face at a sharp fold


def pressed(F):
    """what the surface of the nerves presses into: {(nerve, side, shape): [points inside, greatest depth, where]}"""
    hits = {}
    for f in (F.single(k) for k in range(len(F.names))):
        i = np.nonzero(((PT > f.box[0]) & (PT < f.box[1])).all(1))[0]
        if not len(i): continue
        sd = f(PT[i], reach=60)[0]; in_ = sd < -.1; in_[in_] = really(f, PT[i[in_]])
        for t in np.unique(TI[i[in_]]): m = (TI[i] == t) & in_; j = np.where(m, sd, 9).argmin(); hits[T[t]['name'], T[t]['side'], f.names[0]] = [int(m.sum()), float(-sd[j]), PT[i[j]].round(0).astype(int).tolist()]
    return hits


rank = lambda hits, n: [[*k, r1(x[1], 2), x[2]] for k, x in sorted(hits.items(), key=lambda h: -h[1][1])[:n]]
ORGANS = '(wall|cavity) of .*(atrium|ventricle)|esophagus|stomach|duodenum|jejunum|part of ileum|ileocecal|appendix|(?<!meso)colon$|taenia|rectum|liver$|hepatovenous|gallbladder|parenchyma of pancreas|spleen|kidney|ureter|urinary|prostate|vesicle|testis|epididymis|adrenal|thymus|(submandibular|sublingual|lacrimal) gland|tongue'
CLEAR = 'atrium|ventricle|trachea|bronch|esophagus|stomach'                       # heart, airways, gullet and stomach: no nerve may lie in them; the left vagus, 1.5 mm thick, still presses about half a millimetre in
WHY = {'Tongue': 'the nerve of the tongue ends in it', 'colon$|taenia|jejunum|ileum': 'the bowel of this body fills the hollow of the hip bone and lies in the front of iliacus and psoas and against the belly wall, where these nerves run', 'Rectum': 'the rectum of this body lies on the sacrum without a gap',
       'Hepatovenous': 'the left lobe of the liver of this body lies on the end of the gullet without a gap', 'kidney': 'the kidney of this body touches the muscles behind it', 'gland|thymus|ureter|testis|epididymis': 'they touch'}
out['vessels'] = {'points of the meshes tested': len(PT)}
for kind, F in (('arteries', N.ART), ('veins', N.VEN)): h = pressed(F); out['vessels'][kind] = {'nerves that press more than .5 mm into one': sum(x[1] > .5 for x in h.values()), 'deepest eight': rank(h, 8)}
ORG = Field(shapes(kinds=['airways']) + shapes(ORGANS, exclude='artery|vein|valve'), 1.5, 'organs'); h = pressed(ORG); bad = {k: x for k, x in h.items() if re.search(CLEAR, k[2], re.I) and x[1] > .3}; h = {k: x for k, x in h.items() if x[1] > .5 and k not in bad}
out['organs'] = {'in the heart, windpipe, bronchi, gullet or stomach by more than .3 mm (passed up to .6 mm)': rank(bad, 20), 'why not nothing': 'behind the heart the left atrium and the aorta of this body touch (less than .3 mm apart at heights 1224 to 1236 mm), so the left vagus, which passes between them, presses into both', 'in other organs by more than .5 mm': {w: rank({k: x for k, x in h.items() if next((v for a, v in WHY.items() if re.search(a, k[2], re.I)), 'NOT EXPLAINED') == w}, 9) for w in [*WHY.values(), 'NOT EXPLAINED']}}
Q = [resample(q, 1.0) for q in middle]; may = np.concatenate([N.may(t, arc(q) / arc(q)[-1]) for t, q in zip(T, Q)], 1); QI = np.repeat(np.arange(len(T)), [len(q) for q in Q]); Q = np.vstack(Q); deep = np.zeros(len(Q), bool); rows = []
for k, f in enumerate(N.each):
    i = np.nonzero(((Q > f.box[0]) & (Q < f.box[1])).all(1) & ~may[k])[0]
    if not len(i): continue
    sd = f(Q[i], reach=60)[0]; m = sd < -1; m[m] = really(f, Q[i[m]]); deep[i[m]] = True
    for t in np.unique(QI[i[m]]): x = m & (QI[i] == t); rows.append((r1(-sd[x].min()), int(x.sum()), T[t]['name'], T[t]['side'], f.names[0]))
long, wrong = len(Q), int(deep.sum())
out['muscles'] = {'places tested along the middle of the finished nerves, one per mm': long, 'of these more than 1 mm inside a muscle that the nerve does not pass through': wrong, 'share, %': r1(100 * wrong / long),
                  'deepest twenty: depth, length in mm, nerve, side, muscle': sorted(rows, reverse=True)[:20], 'muscles that nerves do pass through': 'table THROUGH in routes.py'}


# ---------------------------------------------------------------- the places each nerve must pass
def line(name, side):
    t = next(t for t in T if t['name'] == name and t['side'] == side); return t, t['p'], (t['a'] + t['b']) / 2


def bone(name, side): return mesh(bp3d.find(name.replace('Left', side.capitalize()).replace('left', side)))


def gap(name, side, p, r): return Field(bp3d.find(name.replace('Left', side.capitalize()).replace('left', side)), .8)(p)[0] - r


def cut(v, f, z, g=1):
    """the outline of a shape at height z (points where its edges cross it), and the middle of that outline; g = -1 turns the right side into a left one"""
    a, b = v[f].reshape(-1, 3), v[f[:, [1, 2, 0]]].reshape(-1, 3); m = (a[:, 2] < z) != (b[:, 2] < z); a, b = a[m], b[m]
    if not len(a): return None, a
    s = (a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]) * A(g, 1, 1); return (s.min(0) + s.max(0)) / 2, s


passes = out['passes'] = defaultdict(dict)
for side, g in SIDES:
    f = A(g, 1, 1); say = lambda k, **x: passes[k].__setitem__(side, {a.replace('_', ' '): b for a, b in x.items()})
    # ulnar nerve behind the inner epicondyle
    hu, hf = bone('Left humerus', side); w = hu * f; top, bottom = w[:, 2].max(), w[:, 2].min(); z = w[(w[:, 2] > 1035) & (w[:, 2] < 1062)]; tip = z[z[:, 0].argmin()]; t, p, r = line('ulnar', side); q = p * f; i = np.abs(q[:, 2] - tip[2]).argmin(); d = gap('Left humerus', side, p, r)
    say('ulnar nerve behind the inner (medial) epicondyle', behind_its_tip=r1(q[i, 1] - tip[1]), clear_of_the_bone=r1(d[i]), under_the_skin=r1(-SKIN(p[[i]])[0][0] - r[i]), passed=bool(q[i, 1] > tip[1] + 2 and 0 <= d[i] < 5))
    # median nerve under the flexor retinaculum
    rv, rf = mesh(bp3d.find(f'Flexor retinaculum of {side} wrist')); t, p, r = line('median', side); lo, hi = rv[:, 2].min(), rv[:, 2].max(); k = np.nonzero((p[:, 2] > lo) & (p[:, 2] < hi))[0]; hit = rays(rv, rf, p[k], (0, -1, 0))[1]; k = k[hit < 20]; hit = hit[hit < 20]
    say('median nerve under the flexor retinaculum of the wrist', covered_by_it_for=r1(np.ptp(p[k, 2])), behind_its_inner_face=[r1((hit - t['b'][k]).min()), r1((hit - t['b'][k]).max())], clear_of_the_wrist_bones=r1((BONE(p[k])[0] - t['b'][k]).min()), passed=bool(len(k) and (hit - t['b'][k]).min() > 0 and np.ptp(p[k, 2]) > 10))
    # radial nerve behind the shaft of the humerus
    t, p, r = line('radial and its superficial branch', side); q = p * f; d = gap('Left humerus', side, p, r); k = np.nonzero((q[:, 2] < 1250) & (q[:, 2] > 1070))[0]; c = np.array([cut(hu, hf, z, g)[0] for z in q[k, 2]]); beside = q[k, 0] - c[:, 0]; x = k[np.nonzero((beside[:-1] < 0) & (beside[1:] >= 0))[0][0]]; near = k[(d[k] < 3) & (q[k, 1] > c[:, 1])]; ang = np.degrees(np.arctan2(q[k, 1] - c[:, 1], beside)) % 360; le = w[(w[:, 2] < 1062) & (w[:, 2] > 1035)]; le = le[le[:, 0].argmax(), 2]; way = lambda a: (top - q[k[np.nonzero(ang < a)[0][0]], 2]) / (top - le) * 100
    say('radial nerve in its groove behind the humerus', comes_behind_the_bone_and_leaves_it_on_the_outer_side_at_percent_of_the_way_from_its_top_to_the_outer_epicondyle=[r1(way(150)), r1(way(30))], clear_of_the_bone_in_the_middle_of_the_back=r1(d[x], 2), lies_within_3_mm_of_the_back_of_the_bone_for=r1(arc(p[near])[-1], 0),
        published='enters the groove at 40.5 % and leaves it at 57 % [radial-humerus]', passed=bool(q[x, 1] > cut(hu, hf, q[x, 2], g)[0][1] and -.1 < d[x] < 3))
    # axillary nerve round the surgical neck
    t, p, r = line('axillary', side); q = p * f; d = gap('Left humerus', side, p, r); c = cut(hu, hf, 1293, g)[0]; k = np.nonzero(d < 8)[0]; ang = np.degrees(np.unwrap(np.arctan2(q[k, 1] - c[1], q[k, 0] - c[0]))); acr = (bone('Left scapula', side)[0] * f); acr = acr[acr[:, 0].argmax()]
    say('axillary nerve round the surgical neck of the humerus', turns_round_the_bone_by_degrees=r1(abs(ang[-1] - ang[0]), 0), behind_it=bool(q[k, 1].max() > c[1]), clear_of_the_bone=[r1(d[k].min(), 2), r1(np.median(d[k]))], from_the_outer_tip_of_the_acromion_to_the_nerve_on_the_outer_side=r1(np.linalg.norm(q[q[:, 0].argmax()] - acr), 0),
        published='71 (52 to 90) from the tip of the acromion [axillary-mri]', passed=bool(abs(ang[-1] - ang[0]) > 90 and d[k].min() > -.1 and q[k, 1].max() > c[1]))
    # phrenic nerve in front of the front scalene muscle
    sv, sf = bone('Left scalenus anterior', side); t, p, r = line(f'phrenic {side}', side); z = [z for z in range(1396, 1350, -4)]; row = []
    for h in z:
        i = np.abs(p[:, 2] - h).argmin(); hit = rays(sv, sf, p[[i]], (0, 1, 0))[1][0]; s = cut(sv, sf, h, g)[1]
        if hit < 15 and len(s) > 4: row.append((h, r1(hit - r[i]), r1((p[i, 0] * g - s[:, 0].min()) / np.ptp(s[:, 0]), 2)))
    say('phrenic nerve in front of the front (anterior) scalene muscle', height_and_gap_in_front_of_the_muscle_and_place_across_it_from_inner_0_to_outer_border_1=row, passed=bool(len(row) >= 4 and min(x[1] for x in row) > -.5 and row[0][2] > row[-1][2]))
    # vagus nerve between carotid artery and jugular vein
    av, jv = mesh(bp3d.find(f'{side.capitalize()} common carotid artery')), mesh(bp3d.find(f'{side.capitalize()} internal jugular vein')); t, p, r = line(f'vagus {side}', side); da, dv = gap('Left common carotid artery', side, p, r), gap('Left internal jugular vein', side, p, r); row = []
    for h in range(1372, 1351, -5):
        (a, sa), (b, sb) = cut(*av, h), cut(*jv, h); i = np.abs(p[:, 2] - h).argmin()
        if len(sa) > 4 and len(sb) > 4: u = (b - a)[:2]; m = (p[i] - a)[:2]; row.append((h, r1(m @ u / (u @ u), 2), r1(p[i, 1] - (a + (b - a) * np.clip(m @ u / (u @ u), 0, 1))[1]), r1(da[i]), r1(dv[i])))
    say('vagus nerve between carotid artery and jugular vein', height_and_place_from_artery_0_to_vein_1_and_mm_behind_the_line_between_them_and_gaps_to_artery_and_vein=row, passed=bool(row and all(0 < x[1] < 1 and x[2] > -1 and x[3] > -.5 and x[4] > -.5 for x in row)))
    # femoral nerve beside the femoral artery at the groin
    av = mesh(bp3d.find(f'{side.capitalize()} femoral artery')); t, p, r = line('femoral', side); d = Field(bp3d.find(f'{side.capitalize()} femoral artery'), .8)(p)[0] - t['a']; row = []
    for h in (820, 811, 802): a, s = cut(*av, h); i = np.abs(p[:, 2] - h).argmin(); row.append((h, r1((p[i, 0] - a[0]) * g), r1(d[i])))
    say('femoral nerve on the outer side of the femoral artery at the groin', height_and_mm_to_the_outer_side_centre_to_centre_and_gap=row, passed=all(x[1] > 5 and x[2] > -.3 for x in row))
    # sciatic nerve below piriformis, between the seat bone and the greater trochanter
    main, sc = line('sacral plexus, main band', side), line('sciatic', side); p = np.vstack([main[1], sc[1]]); a = np.r_[main[0]['a'], sc[0]['a']]; pv, pf = bone('Left piriformis', side); q = p * f; over = rays(pv, pf, p, (0, 0, 1))[1]; under = np.nonzero(over < 40)[0]; through = Field(bp3d.find(f'{side.capitalize()} piriformis'), .8)(p)[0]; both = np.vstack([PART[f'{side}-sacral-plexus']['v'], PART[f'{side}-sciatic-nerve']['v']]); both = both[(both[:, 2] < 830) & (both[:, 2] > 740)]
    hv, fv = bone('Left hip bone', side)[0] * f, bone('Left femur', side)[0] * f; h = 783; s = hv[(np.abs(hv[:, 2] - h) < 5) & (hv[:, 1] > -60)]; seat = s[s[:, 1].argmax()]; s = fv[np.abs(fv[:, 2] - h) < 5]; tro = s[s[:, 0].argmax()]; x = at(q, 2, h); u = tro - seat; share = ((x - seat) @ u) / (u @ u)
    say('sciatic nerve below piriformis, between the seat bone (ischial tuberosity) and the greater trochanter', passes_under_the_muscle_from_front_to_back_with_its_centre_at_least_this_far_below_it=r1(over[under].min()), nowhere_nearer_to_the_muscle_than=r1(through.min()), place_from_the_seat_bone_0_to_the_trochanter_1=r1(share, 2), surface_clear_of_all_bones=r1(BONE(both)[0].min()),
        published='.1 to .6, on average a third of the way [sciatic-loc]', passed=bool(len(under) and through.min() > 0 and p[under[0], 1] < p[under[-1], 1] and .1 < share < .6 and BONE(both)[0].min() > 0))
    # common fibular nerve round the neck of the fibula
    (t, p, _), (u, e, _) = line('common fibular', side), line('deep fibular', side); i = nearest(p, e[0])[0]; p, b = np.vstack([p[:i], e]), np.r_[t['b'][:i], u['b']]; q = p * f; d = gap('Left fibula', side, p, b); bv, bf = bone('Left fibula', side); tip = bv[:, 2].max(); k = np.nonzero((q[:, 2] < tip - 8) & (d < 7))[0]; c = np.array([cut(bv, bf, z, g)[0] for z in q[k, 2]]); ang = np.degrees(np.unwrap(np.arctan2(q[k, 1] - c[:, 1], q[k, 0] - c[:, 0]))); o = k[np.abs(ang).argmin()]
    say('common fibular nerve and its deep branch round the neck of the fibula', turns_round_the_bone_by_degrees_from_behind_to_the_front=r1(abs(ang[-1] - ang[0]), 0), clear_of_the_bone=[r1(d[k].min()), r1(np.median(d[k]))], on_the_outer_side_at_mm_below_the_tip_of_the_fibula=r1(tip - q[o, 2]), under_the_skin=r1((-SKIN(p[k])[0] - b[k]).min()), published='29.4 (sd 4.5) below the tip [cfn-landmark]', passed=bool(abs(ang[-1] - ang[0]) > 80 and d[k].min() > -.1))
    # tibial nerve behind the inner malleolus
    t, p, r = line('tibial', side); q = p * f; bv, bf = bone('Left tibia', side); s = (bv * f)[bv[:, 2] < 14]; tip = s[s[:, 2].argmin()]; back = cut(bv, bf, 6, g)[1]; back = back[back[:, 0] < back[:, 0].min() + 9]; back = back[back[:, 1].argmax()]; x = at(q, 2, 6); s = np.linalg.norm(q - tip, axis=1).min()
    say('tibial nerve behind the inner (medial) malleolus', behind_its_back_edge=r1(x[1] - back[1]), from_its_tip=r1(s), published='21.7 (10.3 to 32.8) from the malleolus [tibial-retromal]', under_the_skin=r1(-SKIN(x[None] * f)[0][0] - 2), passed=bool(x[1] > back[1] and 10 < s < 33))
    # intercostal nerves under their ribs, below the arteries
    names = 'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split(); table = {}
    for n in range(1, 13):
        t, p, r = line(f'T{n} {side}', side); q = p * f; v = bone(f'Left {names[n - 1]} rib', side)[0] * f; art = KEEP['rib_arteries'][side][n] * f; u = tangent(q); row = []
        reach = v[np.argsort(v[:, 1])[:5]].mean(0)                                 # where the bony rib ends in front
        for i in range(0, len(q), 6):
            if q[i, 0] < 48 or q[i, 1] < reach[1] + 6 or (n > 10 and q[i, 0] > v[:, 0].max() - 6): continue
            dn = A(0, 0, -1) + u[i] * u[i, 2]; dn /= np.linalg.norm(dn); s = v[np.abs((v - q[i]) @ u[i]) < 2.5]; s = s[np.linalg.norm(s - q[i], axis=1) < 25]; b = art[np.abs((art - q[i]) @ u[i]).argsort()[:3]]; b = b[np.linalg.norm(b - q[i], axis=1) < 14]
            if len(s) > 3: row.append((-((s - q[i]) @ dn).max(), -((b - q[i]) @ dn).mean() if len(b) else np.nan))
        row = np.array(row); table[f'T{n}'] = [r1(np.median(row[:, 0])), r1(np.nanmedian(row[:, 1])) if np.isfinite(row[:, 1]).any() else None, r1(np.nanmin(row[:, 1])) if np.isfinite(row[:, 1]).any() else None]
    say('each intercostal nerve under its rib, below the artery', per_nerve_mm_below_the_lower_edge_of_the_rib_and_mm_below_the_artery_median_and_least=table, passed=bool(all(-4 < x[0] < 9 and (x[1] is None or x[1] > .8) for x in table.values())))

# ---------------------------------------------------------------- cord, widths, symmetry
cord = next(t for t in T if t['name'] == 'cord'); c = KEEP['canal']; p = cord['p']; ok = np.isfinite(c[:, 1:]).all(1); front = p[:, 1] - cord['b'] - np.interp(-p[:, 2], -c[ok, 0], c[ok, 1]); back = np.interp(-p[:, 2], -c[ok, 0], c[ok, 2]) - p[:, 1] - cord['b']; k = (p[:, 2] < 1474)
body = [(n, mesh(bp3d.find(l))[0]) for n, l in zip(SHORT, LEVELS)]; tip = p[-1, 2]; level = min(body[:-1], key=lambda b: abs(np.median(b[1][b[1][:, 1] < np.percentile(b[1][:, 1], 45), 2]) - tip))[0]
out['cord'] = {'length from the first nerve to the tip': r1(KEEP['cord_length'], 0), 'tip at the height of the body of': level, 'greatest width': [r1(2 * cord['a'][p[:, 2] < 1478].max()), 'in the neck'], 'width at the lumbar swelling': r1(2 * cord['a'][(p[:, 2] < 1120) & (p[:, 2] > 1060)].max()),
               'thinnest between them': r1(2 * cord['a'][(p[:, 2] < 1400) & (p[:, 2] > 1100)].min()), 'nearest to a vertebra': r1((BONE(p[k])[0] - cord['b'][k]).min(), 2), 'room in front, median': r1(np.median(front[k])), 'room behind, median': r1(np.median(back[k]))}
W = [('median', 1150, 10.39, 'bae-upper'), ('median', 930, 7.0, 'bae-upper'), ('median', 795, 9.73, 'bae-upper'), ('ulnar', 1150, 7.08, 'bae-upper'), ('ulnar', 1048, 8.0, 'bae-upper'), ('ulnar', 850, 5.73, 'bae-upper'), ('radial and its superficial branch', 1157, 7.16, 'bae-upper'), ('musculocutaneous', 1200, 4.18, 'bae-upper'),
     ('femoral', 835, 32.37, 'bae-lower'), ('sciatic', 570, 57.2, 'bae-lower'), ('tibial', 390, 27.39, 'bae-lower'), ('tibial', 20, 16.78, 'bae-lower'), ('common fibular', 352, 13.16, 'bae-lower'), ('sural', 60, 4.2, 'bae-lower'), ('vagus left', 1366, 1.9, 'vagus-csa'), ('vagus right', 1366, 2.1, 'vagus-csa'), ('phrenic left', 1240, 2.69, 'phrenic-diam'), ('great auricular', 1440, .8, 'gan-us')]
def section(t, o):
    """area of the finished tube, cut square to its line at the place o (mm along it)"""
    i = next(i for i, x in enumerate(T) if x is t); v, f = skin_of[i]; s = arc(t['p']); u = t['u'] * s[-1]; c = np.stack([np.interp(u, s, t['p'][:, k]) for k in range(3)], 1); k = int(np.clip(np.searchsorted(u, o), 1, len(u) - 1)); n = c[k] - c[k - 1]; n /= np.linalg.norm(n); q = c[k - 1] + n * (o - u[k - 1])
    f = f[(np.abs(f // t['sides'] - k + .5) <= 1.5).all(1)]; x = (v[f] - q) @ n; up = x > 0; f, x, up = (y[up.any(1) & ~up.all(1)] for y in (f, x, up)); ends_ = np.zeros((len(f), 2, 3))
    for a, b in ((0, 1), (1, 2), (2, 0)): m = up[:, a] != up[:, b]; w = (x[m, a] / (x[m, a] - x[m, b]))[:, None]; ends_[m, up[m, a].astype(int)] = v[f[m, a]] * (1 - w) + v[f[m, b]] * w - q
    return abs(np.cross(ends_[:, 0], ends_[:, 1]).sum(0) @ n) / 2


def width(t, u): s = arc(t['p']); o = s[t['a'].argmax()] if u == 'max' else u * s[-1]; o = np.clip(o, .5, s[-1] - .5); return 2 * (section(t, o) / np.pi * np.interp(o, s, t['a']) / np.interp(o, s, t['b'])) ** .5


out['widths'] = {'how measured': 'on the finished meshes, cut square to the nerve', 'cross-section in mm2, here and as published': {f'{n} at height {z} mm': [r1(section(t, arc(t['p'])[np.abs(t['p'][:, 2] - z).argmin()]), 2), a, s] for n, z, a, s in W for t in [line(n, n.split()[-1] if n.split()[-1] in ('left', 'right') else 'left')[0]]}}
# (nerve, place from 0 = start to 1 = end or 'max', published width in mm (d = 2 x root of area / pi where an area is published), source)
D = [('C7', 'max', 3.4, 'bp-mri'), ('L2', 'max', 4.3, 'drg-loc'), ('L5', 'max', 6.5, 'drg-loc'), ('S2 to plexus', .5, 3.3, 's2-pudendal'), ('axillary', .1, 3.0, 'axillary-transfer'), ('medial cutaneous of forearm', .1, 2.19, 'bae-upper'), ('deep branch (posterior interosseous)', .1, 1.69, 'bae-upper'),
     ('lateral femoral cutaneous', .25, 1.95, 'bae-lower'), ('superficial fibular', .5, 1.89, 'bae-lower'), ('deep fibular', .75, 1.78, 'bae-lower'), ('sural', .5, 2.48, 'sural-diam'), ('sural, communicating branch of the common fibular', .5, 2.11, 'sural-diam'), ('inner sole nerve', 'max', 5.2, 'tibial-ankle'), ('outer sole nerve', 'max', 3.7, 'tibial-ankle'),
     ('pudendal', .25, 2.94, 'pudendal-diam'), ('T5 left', .5, 1.3, 'intercostal-diam'), ('long thoracic', .1, 1.6, 'intercostal-diam'), ('greater occipital', .5, 1.52, 'crani-mrn'), ('facial, trunk', .8, 1.92, 'crani-mrn'), ('mandibular and inferior alveolar', .02, 4.42, 'crani-mrn'), ('mandibular and inferior alveolar', .5, 2.64, 'lingual-ian'),
     ('lingual', .25, 2.17, 'crani-mrn'), ('long nerve of the cheek (buccal)', .5, 1.66, 'crani-mrn'), ('nerve of the ear and temple (auriculotemporal)', .25, 1.5, 'crani-mrn'), ('trigeminal root, ganglion and maxillary nerve', .5, 2.48, 'crani-mrn'), ('recurrent laryngeal left', .1, 1.47, 'rln-diam'), ('phrenic left', .03, .83, 'phrenic-scalene'), ('sympathetic trunk', 'max', 7.7, 'scg-mri')]
out['widths']['greatest width in mm at one place, here and as published'] = {f'{n}, {u}': [r1(width(t, u), 2), d, s] for n, u, d, s in D for t in [line(n, 'left')[0]]}
# distances to landmarks, left side
P = lambda n: line(n, 'left')[1]; hip, fem, tem, hum, sca = (bone(n, 'left')[0] for n in ('Left hip bone', 'Left femur', 'Left temporal bone', 'Left humerus', 'Left scapula'))
s = hip[(hip[:, 0] > 95) & (hip[:, 2] > 850) & (hip[:, 2] < 940)]; asis = s[s[:, 1].argmin()]; s = tem[(tem[:, 1] > -78) & (tem[:, 0] > 52)]; mast = s[s[:, 2].argmin()]; s = sca[sca[:, 0] < 150]; cor = s[s[:, 1].argmin()]; s = hum[(hum[:, 2] > 1035) & (hum[:, 2] < 1062)]; epi = s[s[:, 0].argmin()]
top = max(mesh(e)[0][:, 2].max() for e in shapes('Descending part of left trapezius')); near = lambda n, q: r1(np.linalg.norm(P(n) - q, axis=1).min()); within = lambda n, m, d: P(n)[Field(bp3d.find(m), .8)(P(n), reach=30)[0] < -d]
out['landmarks'] = {'mm, here and as published': {
    'lateral femoral cutaneous nerve to the front upper spine of the hip bone': [near('lateral femoral cutaneous', asis), '15.6 (sd 4.2)', 'lfcn-us'],
    'sciatic nerve divides this far above the backs of the knee knuckles of the femur': [r1(P('tibial')[0, 2] - fem[fem[:, 2] < 460][fem[fem[:, 2] < 460][:, 1].argmax(), 2]), '86.7 (sd 48.9)', 'sciatic-bif'],
    'anterior interosseous nerve leaves the median nerve below the inner epicondyle': [r1(epi[2] - P('anterior interosseous')[0, 2]), '40 to 60', 'sp-ain'],
    'musculocutaneous nerve enters the coracobrachialis from the tip of the coracoid process': [r1(np.linalg.norm(within('musculocutaneous', 'Left coracobrachialis', 1)[0] - cor)), '56', 'sp-musculocut'],
    'accessory nerve leaves the sternocleidomastoid below the mastoid tip': [r1(mast[2] - within('accessory', 'Left sternocleidomastoid', .3)[-1, 2]), '40 to 90', 'sp-cn11'],
    'trunk of the facial nerve to the mastoid tip': [near('facial, trunk', mast), '12.5 (sd 2.3)', 'facial-trunk'],
    'greater occipital nerve from the midline, 20 mm below the top of the trapezius (outer occipital protuberance)': [r1(at(P('greater occipital'), 2, top - 20)[0] - MID), '20', 'gon-loc'],
    'length of the phrenic nerve, left and right': [[r1(arc(line(f'phrenic {s}', s)[1])[-1], 0) for s in ('left', 'right')], '330 and 300', 'phrenic-diam']}}
far = []
for a, b in zip([t for t in T if t['side'] == 'left'], [t for t in T if t['side'] == 'right']):
    if a['name'] == b['name'] and a['part'] not in ('intercostal-nerves', 'phrenic-nerve', 'vagus-nerve'): m = cKDTree(resample(mirror(a['p']), .5)).query(b['p'])[0].max(); far.append((r1(m), a['name']))
out['symmetry'] = {'nerves mirrored from left to right': len(far), 'moved by the right side\'s own vessels and bones, at most': sorted(far, reverse=True)[:5], 'half moved less than': r1(np.median([x[0] for x in far]), 2),
                   'built on each side for itself': ['intercostal nerves', 'phrenic nerve', 'vagus nerve']}
out['parts'] = parts
out['all passed'] = {'mesh': not faults, 'joints': not loose, 'bones': not out['bones']['inside a bone by more than .1 mm but not in a canal, groove or hole that it uses'], 'skin': not out['skin']['outside the skin'] and all(why.values()) and shallow_ends[0][0] <= 10, 'vessels': out['vessels']['arteries']['deepest eight'][0][3] < 1.2, 'organs': all(x[1] < .6 for x in bad.values()) and not out['organs']['in other organs by more than .5 mm']['NOT EXPLAINED'], 'forks': not stump, 'muscles': wrong / long < .05, 'places': all(s['passed'] for q in passes.values() for s in q.values())}
json.dump(out, open(f'{HERE}/measure.json', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else dict(x))
for k in ('file', 'bends', 'joints', 'cord', 'symmetry'): print(k, json.dumps(out[k], default=str))
print('bones', json.dumps(out['bones'], default=str)); print('skin', json.dumps(out['skin'], default=str)); print('vessels', json.dumps(out['vessels'], default=str)); print('organs', json.dumps(out['organs'], default=str)); print('muscles', json.dumps(out['muscles'], default=str)); print('widths', out['widths']); print('landmarks', out['landmarks'])
for k, v in passes.items(): print('--', k); [print('    ', s, json.dumps(q, default=str)) for s, q in v.items()]
print(out['all passed'])
