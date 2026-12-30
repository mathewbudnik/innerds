"""Measures the finished files on disk (head-mends.glb, reshaped.npz) and writes measure.json.   python3 check.py
Sizes against published ones, how each end meets what it belongs to, the free end of each branch, every overlap over 0.5 mm with any other part (worst first), closed and clean meshes, nothing outside the skin."""
import struct
from shapes import *
from scipy.sparse.csgraph import dijkstra
out = {}


def glb(path):
    """{object name: (points mm in the body's frame, triangles, properties, normals)}"""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); D = b[28 + n:]
    def acc(i):
        a = J['accessors'][i]; w = J['bufferViews'][a['bufferView']]; t = {5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1'}[a['componentType']]; k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]; return np.frombuffer(D, t, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    R_ = {}
    for q in J['nodes']:
        assert not {'matrix', 'translation', 'rotation', 'scale'} & set(q), q
        p = J['meshes'][q['mesh']]['primitives']; assert len(p) == 1; f = acc(p[0]['indices']).reshape(-1, 3).astype(np.int64); turn = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1).astype(float); R_[q['name']] = turn(acc(p[0]['attributes']['POSITION'])) * 1000, f, q['extras'], turn(acc(p[0]['attributes']['NORMAL']))
    return R_


def pieces(v, f):
    lab = connected_components(coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False)[1]
    for c in np.unique(lab[f[:, 0]]): m = lab == c; yield v[m], (np.cumsum(m) - 1)[f[m[f[:, 0]]]]


def clean(v, f):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); d = {}
    n1 = len(np.unique(e, axis=0)); both = np.unique(np.sort(e, 1), axis=0, return_counts=True)[1]; ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1).reshape(3, -1).max(0)
    return dict(closed=bool((both == 2).all() and n1 == len(e)), outward=volume(v, f) > 0, smallest_face_mm2=float(ar.min()), thinnest=float((2 * ar / L ** 2).min()))


@nb.njit(cache=True)
def _cross(A, B, C, n):
    """for pairs of triangles (A, B): does an edge of one pierce the inside of the other?"""
    hit = 0
    for r in range(n):
        for s in range(2):
            P, Q = (A[r], B[r]) if s == 0 else (B[r], A[r])
            for k in range(3):
                o, d = P[k], P[(k + 1) % 3] - P[k]; e1, e2 = Q[1] - Q[0], Q[2] - Q[0]; h = np.cross(d, e2); a = (e1 * h).sum()
                if abs(a) < 1e-12: continue
                t = o - Q[0]; u = (t * h).sum() / a; q = np.cross(t, e1); v = (d * q).sum() / a; w = (e2 * q).sum() / a
                if u > 1e-6 and v > 1e-6 and u + v < 1 - 1e-6 and w > 1e-6 and w < 1 - 1e-6: hit += 1
    return hit


def self_crossing(v, f):
    c = v[f].mean(1); r = np.linalg.norm(v[f] - c[:, None], axis=2).max(1); T = cKDTree(c); I = np.array(sorted(T.query_pairs(2 * r.max())))
    if not len(I): return 0
    I = I[(np.linalg.norm(c[I[:, 0]] - c[I[:, 1]], axis=1) < r[I[:, 0]] + r[I[:, 1]])]; I = I[~(f[I[:, 0]][:, :, None] == f[I[:, 1]][:, None, :]).any((1, 2))]; return int(_cross(v[f[I[:, 0]]], v[f[I[:, 1]]], v, len(I))) if len(I) else 0


G = glb(HERE + '/head-mends.glb'); Z = np.load(HERE + '/reshaped.npz'); S = Scene(); keys = sorted({k.split('|')[0] for k in Z.files}); parts = {p['id']: p for p in json.load(open(HERE + '/parts.json'))}; old = {}
assert set(parts) == {q[2]['part'] for q in G.values()} and len(parts) == len(G) and all(parts[q[2]['part']]['kind'] == q[2]['kind'] for q in G.values())
for k in keys: i = next(i for i in S.all if i == k or i.rsplit(':', 1)[0] == k); old[k] = S.all[i]; S.all[i] = Solid(i, S.all[i].part, Z[k + '|v'] * 1000, Z[k + '|f'].astype(np.int64)); S.all[i].key = k
NEW = {}
for n, (v, f, x, _n) in G.items(): w, g = weld(v, f); NEW[n] = w, g
n1, n2 = sum(len(f) for v, f in NEW.values()), sum(len(Z[k + '|f']) for k in keys); CUT = ('FJ1321', 'FJ1293', 'FJ1372', 'FJ1344'); cut = sum(len(Z[k + '|f']) for k in CUT); out['triangles'] = dict(new=n1, reshaped=n2, all=n1 + n2, of_these_in_four_branches_of_the_source_that_were_only_shortened=cut, the_same_four_before=sum(len(old[k].f) for k in CUT), parts={n: len(q[1]) for n, q in NEW.items()}, keys={k: len(Z[k + '|f']) for k in keys}); assert n1 + n2 - cut <= 20000

# clean meshes
out['meshes'] = {}
for n, (v, f) in [*NEW.items(), *((k, (Z[k + '|v'] * 1000, Z[k + '|f'].astype(np.int64))) for k in keys)]:
    P = list(pieces(v, f)); c = [clean(*p) for p in P]; out['meshes'][n] = dict(pieces=len(P), closed=all(x['closed'] for x in c), outward=all(x['outward'] for x in c), smallest_face_mm2=round(min(x['smallest_face_mm2'] for x in c), 4), thinnest_face=round(min(x['thinnest'] for x in c), 3), self_crossings=sum(self_crossing(*p) for p in P))

# lengths and widths of the tubes
def measure(v, f): p, r = centre_line((v, f), step=1., radius=True); return arc(p)[-1], r
def tubes(n): return sorted(((round(float(x[0]), 1), round(float(2 * x[1]), 2)) for x in (measure(v, f) for v, f in pieces(*NEW[n]))), reverse=True)
out['tubes'] = {n: [dict(length_mm=a, width_mm=b) for a, b in tubes(n)] for n in NEW if 'olfactory' not in n and 'parathyroid' not in n}

# ends: how deep the nearest point of a part reaches into what it belongs to
ends = []
def end(n, what, words): v = NEW[n][0] if n in NEW else S.all[n].v; d, g, who = S.sd(v, what, 30); i = d.argmin(); ends.append(dict(part=n, meets=words, depth_mm=round(float(-d[i]), 2), at=v[i].round(1).tolist()))
def free_ends(n, targets):
    """the branches of a nerve one by one: the end of each that lies farthest from the trunk, how deep it is in what it goes to, and how much of the branch shows outside the trunk"""
    P = sorted(pieces(*NEW[n]), key=lambda p: -len(p[1])); T = Solid('t', 't', *P[0]); tips = []
    for v, f in P[1:]:
        w = np.linalg.norm(v[f[:, [0, 1, 2]]] - v[f[:, [1, 2, 0]]], axis=2); D = dijkstra(coo_matrix((w.ravel(), (f[:, [0, 1, 2]].ravel(), f[:, [1, 2, 0]].ravel())), (len(v),) * 2), directed=False, indices=0); a = D.argmax(); D = dijkstra(coo_matrix((w.ravel(), (f[:, [0, 1, 2]].ravel(), f[:, [1, 2, 0]].ravel())), (len(v),) * 2), directed=False, indices=a)
        t = max((v[D < 1.], v[D > D.max() - 1.]), key=lambda q: T(q, 60)[0].mean()); tips.append((t, float((T(v)[0] > 0).mean())))
    for what, words in targets:
        d = [S.sd(t, what, 60)[0].min() for t, _x in tips]; i = int(np.argmin(d)); ends.append(dict(part=n, meets=words, depth_mm=round(float(-d[i]), 2), at=tips[i][0].mean(0).round(1).tolist(), share_of_branch_outside_the_trunk=round(tips[i][1], 2)))
for s in ('left', 'right'):
    L2 = lambda a, b: a if s == 'left' else b
    for q in ('abducens', 'vestibulocochlear', 'glossopharyngeal', 'hypoglossal'): end(f'{s}-{q}-nerve', 'brain-stem', 'brain stem')
    end(f'{s}-eye-socket-nerves', 'brain-stem', 'brain stem (oculomotor nerve)'); end('FJ1330' if s == 'left' else 'FJ1381', 'brain-stem', 'brain stem (trochlear nerve)')
    for b in (('FJ1321', 'FJ1293') if s == 'left' else ('FJ1372', 'FJ1344')): end(f'{s}-eye-socket-nerves', b, f'{"upper" if b in ("FJ1321", "FJ1372") else "lower"} branch of the oculomotor nerve in the eye socket')
    end(f'{s}-abducens-nerve', 'FJ1304' if s == 'left' else 'FJ1355', 'lateral rectus muscle'); end(f'{s}-olfactory-nerve', 'ethmoid', 'cribriform plate of the ethmoid bone'); end(f'{s}-olfactory-nerve', 'cerebrum', 'frontal lobe'); end(f'{s}-vestibulocochlear-nerve', f'{s}-temporal', 'temporal bone')
    free_ends(f'{s}-glossopharyngeal-nerve', ((L2('FJ2746', 'FJ2758'), 'stylopharyngeus muscle'), (f'{s}-carotid-artery', 'carotid artery at its fork'), (f'{s}-palatine-tonsil', 'palatine tonsil'), ('^tongue$', 'side of the tongue'), (L2('FJ2742', 'FJ2754'), 'middle constrictor of the pharynx')))
    end(f'{s}-hypoglossal-nerve', 'FJ2738' if s == 'left' else 'FJ2750', 'genioglossus muscle')
    end(f'{s}-submandibular-gland', 'FJ2766' if s == 'left' else 'FJ2768', 'submandibular gland (duct)')
    for v, f in pieces(*NEW[f'{s}-sympathetic-trunk']):
        a, b = S.sd(v, f'{s}-sympathetic-trunk', 30)[0].min(), S.sd(v, f'{s}-cervical-plexus|{s}-brachial-plexus|{s}-cervical-spinal', 30)[0].min(); ends.append(dict(part=f'{s}-sympathetic-trunk', meets='ganglion, cervical nerve', depth_mm=[round(float(-a), 2), round(float(-b), 2)], at=v.mean(0).round(1).tolist()))
out['ends'] = ends; end_bad = [e for e in ends if np.min(e['depth_mm']) < .1]; print('ends that do not reach:', end_bad)

# overlaps
WANTED = [('olfactory', 'cerebrum', 'the tract lies in its groove on the frontal lobe'), ('olfactory', 'ethmoid', 'the bulb rests on the cribriform plate'), ('nerve|FJ1330|FJ1381|eye-socket', 'brain-stem', 'root'), ('vestibulocochlear', 'temporal-bone', 'runs into the temporal bone; no inner ear in this body'), ('hypoglossal', 'occipital-bone', 'the hypoglossal canal is closed in this skull'),
          ('abducens|eye-socket|FJ1330|FJ1381', 'venous-sinuses', 'runs in the cavernous sinus or its wall'), ('abducens', 'eye-muscles', 'enters its muscle'), ('hypoglossal|glossopharyngeal', 'tongue', 'enters the tongue'), ('glossopharyngeal', 'tonsil|FJ2742|FJ2754', 'small branches enter them'), ('sympathetic-trunk', 'sympathetic-trunk|cervical-plexus|cervical-spinal|brachial-plexus', 'joined to them'), ('eye-socket', 'eye-socket', 'joined to them'),
          ('submandibular', 'submandibular', 'the duct begins in the gland'), ('parathyroid', 'thyroid-gland', 'half sunk into its back'), ('spinal-cord', 'spinal-nerves|accessory|brain-stem', 'roots; the stem runs into the cord')]
def depth(v, f, k, me):
    P = np.vstack([v, v[f].mean(1), (v[f] + v[f[:, [1, 2, 0]]]).reshape(-1, 3) / 2]); near = ((P > k.box[0] - .1) & (P < k.box[1] + .1)).all(1); a = -k(P[near])[0].min() if near.any() else -9; q = k.v[((k.v > me.box[0]) & (k.v < me.box[1])).all(1)]; b = -me(q)[0].min() if len(q) else -9
    at = P[near][k(P[near])[0].argmin()] if a >= b and near.any() else q[me(q)[0].argmin()] if len(q) else v[0]; return max(a, b), at
rows = []; mine = [(n, v, f, Solid('n:' + n, n, v, f)) for n, (v, f) in NEW.items()] + [(e.key, e.v, e.f, e) for e in S.all.values() if hasattr(e, 'key')]; keyed = {e.key for e in S.all.values() if hasattr(e, 'key')}
def before(k, o):
    e = old[k]; me = Solid('o', 'o', e.v, e.f); return round(float(depth(e.v, e.f, o, me)[0]), 2)
for i, (n, v, f, me) in enumerate(mine):
    for o in [*S.all.values(), *(m[3] for m in mine[i + 1:] if m[0] not in keyed)]:
        if o is me or getattr(o, 'key', None) == n or (o.box[1] < me.box[0]).any() or (o.box[0] > me.box[1]).any(): continue
        if hasattr(o, 'key') and n in keyed and o.key < n: continue
        d, at = depth(v, f, o, me)
        if d > .5:
            why = next((w for a, b, w in WANTED if re.search(a, n) and (re.search(b, o.part) or re.search(b, o.id))), None); r = dict(part=n, other=o.part + ('' if o.part == o.id else f' ({o.id})'), depth_mm=round(float(d), 2), at=at.round(1).tolist())
            if why: r['meant'] = why
            if n in keyed and not hasattr(o, 'key'): r['before_mm'] = max(before(n, o), 0.)
            rows.append(r)
rows.sort(key=lambda r: ('meant' in r, -r['depth_mm'])); out['overlaps_over_half_mm'] = rows

# the openings of the skull: distance from the axis of the nerve to the nearest bone where it passes, and the widest ball that has room within 6 mm of it in the same cross-section
op = {}
for s, sg in (('left', 1), ('right', -1)):
    for name, n, q in (('superior orbital fissure', 'abducens-nerve', (17.4, -120.4, 1526.4)), ('internal acoustic opening', 'vestibulocochlear-nerve', (22.6, -75.4, 1508.4)), ('jugular foramen', 'glossopharyngeal-nerve', (25., -79., 1495.4)), ('hypoglossal canal', 'hypoglossal-nerve', (16., -76.2, 1489.7))):
        big = max(pieces(*NEW[f'{s}-{n}']), key=lambda p: len(p[1])); p = centre_line(big, step=1.); i = nearest(p, side_of(q, sg))[0]; t = tangent(p)[i]; u = np.cross(t, [0, 0, 1.]); u /= np.linalg.norm(u); w = np.cross(t, u); a = np.arange(-6, 6.01, .25); A, B = (x.ravel() for x in np.meshgrid(a, a, indexing='ij')); A, B = A[A ** 2 + B ** 2 <= 36], B[A ** 2 + B ** 2 <= 36]
        bone = lambda X: S.sd(X, 'bone$|ethmoid', 12)[0]; d = float(bone(p[i][None])[0]); op[f'{s} {name}'] = dict(axis_of_nerve_to_bone_mm=round(d, 2), widest_ball_mm=round(2 * float(bone(p[i] + A[:, None] * u + B[:, None] * w).max()), 1)) if d > 0 else 'closed in this skull: the nerve lies %.1f mm deep in bone' % -d
out['openings'] = op; print('openings', op)

# on which side of its neighbours each line passes. 'side': how far a neighbour begins to the outer (+) or inner (-) side of the centre line, along the line from the midline outward
big = lambda n: centre_line(max(pieces(*NEW[n]), key=lambda p: len(p[1])), step=.7); co = {}
def beside(P, what, sg):
    r = []
    for k in S.of(what):
        for e in (1, -1):
            c, d = rays(k.v, k.f, P, np.array([sg * e, 0, 0.])); r += [(i, e * round(float(d[i]), 1)) for i in np.nonzero(c > 0)[0]]
    return r
for s, sg, m in (('left', 1, ('FJ2746', 'FJ1578', 'FJ1576', 'FJ2765', 'FJ1330', 'FJ1793')), ('right', -1, ('FJ2758', 'FJ1579', 'FJ1598', 'FJ2767', 'FJ1381', 'FJ1794'))):
    p = big(f'{s}-glossopharyngeal-nerve'); d = S.sd(p, m[0])[0]; co[f'{s} glossopharyngeal trunk and stylopharyngeus'] = dict(deepest_centre_mm=round(float(max(-d.min(), 0)), 2), mm_of_centre_line_inside=round(float((d < 0).sum() * .7), 1), mm_deeper_than_its_half_width=round(float((d < -.6).sum() * .7), 1), at=p[d.argmin()].round(1).tolist())
    p = big(f'{s}-hypoglossal-nerve')
    for a, b in ((m[1], 'digastric'), (m[2], 'stylohyoid')): x = beside(p[(p[:, 1] < -110.5) & (p[:, 1] > -122)], a, sg); co[f'{s} hypoglossal nerve and {b}'] = dict(places_with_it_on_the_outer_side=len({i for i, e in x if e > 0}), places_with_it_only_on_the_inner_side=len({i for i, e in x if e < 0} - {i for i, e in x if e > 0}), deepest_centre_mm=round(float(max(-S.sd(p[p[:, 1] < -105], a)[0].min(), 0)), 2))
    p = big(f'{s}-submandibular-gland'); g = S.all[m[3]]; row = []
    for y in (-138, -142, -146, -150, -154):
        c = p[abs(p[:, 1] - y).argmin()]; v = g.v[abs(g.v[:, 1] - y) < 1.2]; q = np.array([v[:, 0].min() + v[:, 0].max(), 0, v[:, 2].min() + v[:, 2].max()]) / 2; q[1] = y; j = beside(q[None], 'mandible|gums', sg); row.append(dict(y=y, duct_x=round(float(c[0]), 1), gland_middle_x=round(float(q[0]), 1), jaw_x=round(float(q[0] + sg * min([e for i, e in j if e > 0], default=99)), 1), gland_to_jaw_mm=round(float(S.sd(v, 'mandible|gums')[0].min()), 1)))
    co[f'{s} duct, sublingual gland, jaw'] = row
    e = S.all[m[4]]; p = centre_line((e.v, e.f), step=.7); w = p[(p[:, 1] < -76) & (p[:, 1] > -100)]; d = S.sd(w, 'brain-stem')[0]; co[f'{s} trochlear nerve and brain stem'] = dict(least_distance_of_centre_mm=round(float(d.min()), 2), half_width_mm=.44, deepest_centre_in_temporal_lobe_mm=round(float(-S.sd(w, 'cerebrum')[0].min()), 2))
    v, f = NEW[f'{s}-olfactory-nerve']; p = centre_line((v, f), step=.7); d = S.sd(p, m[5], 25)[0]; a = np.degrees(np.arcsin(np.abs(tangent(soften(p, 3))[:, 2]))); co[f'{s} olfactory tract and frontal lobe'] = dict(centre_to_lobe_mm={str(y): round(float(d[abs(p[:, 1] - y).argmin()]), 1) for y in (-153, -148, -142, -137, -132, -128, -124, -119, -114)}, steepest_degrees=round(float(a[5:-5].max())))
out['courses'] = co; print(json.dumps(co, indent=0))

# joins of the oculomotor nerve: does anything of the source's old back ends still stick out of the new trunk?
for s, B in (('left', ('FJ1321', 'FJ1293')), ('right', ('FJ1372', 'FJ1344'))):
    T = [Solid('t', 't', *p) for p in pieces(*NEW[f'{s}-eye-socket-nerves'])]
    for b, y0 in zip(B, R.OCULOMOTOR_CUT):
        v = S.all[b].v; v = v[abs(v[:, 0]) < 19.5]; back = v[v[:, 1] > v[:, 1].max() - .5]; d = np.min([t(back)[0] for t in T], 0); was = old[b].v; co[f'{s} oculomotor nerve and {b}'] = dict(back_end_y=round(float(v[:, 1].max()), 1), was_y=round(float(was[:, 1].max()), 1), back_end_outside_the_new_trunk_mm=round(float(max(d.max(), 0)), 2))
# the hypoglossal nerve on the outer side of the tongue
for s in ('left', 'right'):
    p = big(f'{s}-hypoglossal-nerve'); q = p[(p[:, 1] < -118) & (p[:, 1] > -128)]; v = NEW[f'{s}-hypoglossal-nerve'][0]; v = v[(v[:, 1] < -118) & (v[:, 1] > -128)]; d = S.sd(q, 'FJ2761')[0]; co[f'{s} hypoglossal nerve on the tongue, y -118 to -128'] = dict(centre_to_tongue_mm=[round(float(d.min()), 2), round(float(d.max()), 2)], share_of_surface_free=round(float((S.sd(v, 'tongue|mylohyoid|stylohyoid|digastric')[0] > 0).mean()), 2))
print(json.dumps({k: v for k, v in co.items() if 'oculomotor' in k or 'on the tongue' in k}, indent=0))

# the solids and the skin
v, f = {k: (Z[k + '|v'] * 1000, Z[k + '|f']) for k in keys}['FJ2766']; sizes = {}
for a, b in (('left', 'FJ2766'), ('right', 'FJ2768')):
    v, f = Z[b + '|v'] * 1000, Z[b + '|f']; e = old[b]; g = S.sd(v, 'mandible|gums')[0].min(); sizes[f'{a} submandibular gland'] = dict(volume_cm3=round(volume(v, f) / 1000, 2), was_cm3=round(abs(volume(e.v, e.f)) / 1000, 2), published_cm3='11.55 (2.41); 70 to 82 % of it on CT', middle_moved_mm=(v.mean(0) - e.v.mean(0)).round(1).tolist(), into_jaw_mm=round(float(max(-g, 0)), 2), was_into_jaw_mm=round(float(-S.sd(e.v, 'mandible')[0].min()), 2))
for a, b in (('left', 'FJ2765'), ('right', 'FJ2767')): v = Z[b + '|v'] * 1000; e = old[b]; sizes[f'{a} sublingual gland'] = dict(moved_mm=(v.mean(0) - e.v.mean(0)).round(1).tolist(), into_jaw_or_gums_mm=round(float(max(-S.sd(v, 'mandible|gums')[0].min(), 0)), 2), was_mm=round(float(-S.sd(e.v, 'mandible|gums')[0].min()), 2))
def across(v, f, z): t = v[f]; s = t[..., 2] - z; h = (s.min(1) < 0) & (s.max(1) >= 0); q = np.concatenate([(t[h][:, i] + (t[h][:, j] - t[h][:, i]) * (s[h][:, i] / np.where(s[h][:, i] == s[h][:, j], 1, s[h][:, i] - s[h][:, j]))[:, None])[(s[h][:, i] < 0) != (s[h][:, j] < 0)] for i, j in ((0, 1), (1, 2), (2, 0))]); return np.ptp(q[:, 0]), np.ptp(q[:, 1])
v, f = Z['nerves:spinal-cord|v'] * 1000, Z['nerves:spinal-cord|f']; stem = S.of('^brain-stem$')[0]; e = old['nerves:spinal-cord']
sizes['spinal cord, width by depth at heights in mm'] = {str(z): [round(float(x), 1) for x in across(v, f, z)] for z in (1420, 1435, 1445, 1450, 1455, 1460, 1465, 1466.3)}; sizes['brain stem at 1467 and 1470'] = [[round(float(x), 1) for x in across(stem.v, stem.f, z)] for z in (1467, 1470)]; sizes['spinal cord before at 1465'] = [round(float(x), 1) for x in across(e.v, e.f, 1465)]; sizes['published at the second cervical vertebra'] = [12.4, 8.8]
for s in ('left', 'right'):
    v, f = NEW[f'{s}-olfactory-nerve']; b = v[v[:, 1] < -142.5]; t = across(v[:, [0, 2, 1]], f, -124.); sizes[f'{s} olfactory bulb and tract'] = dict(bulb_mm=[round(float(x), 1) for x in (np.ptp(b[:, 1]), *across(v[:, [0, 2, 1]], f, -148.5))], published_bulb_mm=[10, 3.5, 2.4], tract_width_by_thickness_mm=[round(float(x), 1) for x in t])
sizes['parathyroid glands'] = [dict(volume_mm3=round(volume(v, f), 1), size_mm=np.sort(np.ptp((v - v.mean(0)) @ np.linalg.svd(v - v.mean(0), full_matrices=False)[2].T, 0))[::-1].round(1).tolist(), at=v.mean(0).round(1).tolist()) for v, f in pieces(*NEW['parathyroid-glands'])]
out['sizes'] = sizes; # the skin is a double sheet: a point is inside when a ray meets it to the left, right, front, back and above
sv, sf = now.shape('FJ2810'); sv = sv * 1000; bad = {}
for n, v, f, me in mine:
    if n in CUT: v = v[(v[:, 1] > -124) & (abs(v[:, 0]) < 19.5)]                                       # only the end that was changed; the rest is the source's own
    if not n.startswith('nerves:'): c = np.zeros(len(v), bool); c |= sum((rays(sv, sf, v, d)[0] == 0).astype(int) for d in np.vstack([np.eye(3)[:2], -np.eye(3)[:2], [[0, 0, 1]]])) > 0; bad.update({n: int(c.sum())} if c.any() else {})
out['points_outside_the_skin'] = bad
json.dump(out, open(HERE + '/measure.json', 'w'), indent=1); print(json.dumps({k: out[k] for k in ('triangles', 'sizes', 'points_outside_the_skin')}, indent=0)[:5000]); print('unclean:', {n: m for n, m in out['meshes'].items() if not (m['closed'] and m['outward']) or m['self_crossings'] or m['thinnest_face'] < .05})
for r in rows: print(r['depth_mm'], r['part'], '|', r['other'], r['at'], r.get('meant', ''), r.get('before_mm', ''))
for e in ends: print(e['part'], '->', e['meets'], e['depth_mm'])
print(json.dumps(out['tubes']))
