"""Measures the finished files on disk against the body and against published sizes, and writes measure.json (mm unless said). Nothing is taken from what build.py thought it did."""
import time
from kit import *
from s_ribs import tubes_of
T0 = time.time(); say = lambda *a: print(f'{time.time() - T0:5.0f} s', *a, flush=True)
D = np.load(HERE + '/reshaped.npz'); MINE = {k.split('|')[0]: (D[k.split('|')[0] + '|v'].astype(float) * 1000, D[k.split('|')[0] + '|f'].astype(int)) for k in D.files}; OBJ = read_glb(HERE + '/vessel-mends.glb'); PARTS = json.load(open(HERE + '/parts.json')); SRC = json.load(open(HERE + '/sources.json')); OUT = {'piece': 'vessel-mends', 'measured': '2026-12-28', 'units': 'mm; widths are diameters', 'tested_against': 'all that the page draws in snapshot now-2, with joints-lower, joints-upper and muscle-mends as they stand on disk', 'not_as_it_should_be': []}; wrong = OUT['not_as_it_should_be']


def worlds():
    """the body before and after, both with source shapes in place of the joined trunks they belong to"""
    W0 = world(); P = bp3d_parts(); gone = {i for p in PARTS for i in p['in_place_of']}; a, b = dict(W0), dict(W0)
    for k, (v, f) in MINE.items():
        if ':' in k: q = next(x for x in W0 if x.startswith(k + ':')); b[q] = Shape(q, W0[q].part, W0[q].kind, (lambda v, f: lambda: (v, f))(v, f), v.min(0), v.max(0)); continue
        part, kind = where(k)
        if k not in W0:
            for W in (a, b): W.pop(part + ':trunk', None)
            for s, _ in P[part]['shapes']:
                if s not in a and s not in GONE and not (held_by(s) and not len(source(s)[1])):
                    x, y = source(s)
                    for W in (a, b): W[s] = Shape(s, part, kind, (lambda x, y: lambda: (x, y))(x, y), x.min(0), x.max(0))
        b[k] = Shape(k, part, kind, (lambda v, f: lambda: (v, f))(v, f), v.min(0), v.max(0))
    for i in gone: b.pop(i, None)
    for n, (v, f, x) in OBJ.items(): v, f = weld(v, f); b['new:' + n] = Shape('new:' + n, x['part'], x['kind'], (lambda v, f: lambda: (v, f))(v, f), v.min(0), v.max(0))
    return a, b


def key_of(W, k): return k if k in W else next((x for x in W if x.startswith(k + ':')), None)


def depth(s, P, reach=14.):
    """how deep points lie in a shape (outside: 0)"""
    m = np.nonzero(((P > s.lo) & (P < s.hi)).all(1))[0]; out = np.zeros(len(P))
    if not len(m): return out
    v, f = s.vf; F = field(v, f, P[m].min(0), P[m].max(0))
    if F is None: return out
    d = F(P[m], reach)[0]; w = np.nonzero(d < -.3)[0]
    if len(w): d[w[~G.inside(v, f, P[m][w])]] = 0
    out[m] = np.maximum(-d, 0); return out


def dense(v, f):
    """points of a mesh with the middles of its triangles and of their longer edges: a long face can lie in a bone while its corners do not"""
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); e = e[np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) > .8]; return np.vstack([v, v[f].mean(1), v[e].mean(1)])


TEAM = {k[:-2]: (z[k].astype(float) * 1000, z[k[:-2] + '|f'].astype(int)) for z in [np.load(HERE + '/for-the-team.npz')] for k in z.files if k.endswith('|v')}


def meshes():
    raw = open(HERE + '/vessel-mends.glb', 'rb').read(); j = json.loads(raw[20:20 + struct.unpack('<I', raw[12:16])[0]]); n = sum(len(f) for _, f, _ in OBJ.values()); used = {s for p in PARTS for s in p['sources']}
    OUT['file'] = {'triangles': n, 'most_allowed': 26000, 'objects': len(OBJ), 'transforms': any({'matrix', 'translation', 'rotation', 'scale'} & set(q) for q in j['nodes']), 'textures': len(j.get('textures', [])), 'extensions': j.get('extensionsUsed', []), 'parts_match': sorted(OBJ) == sorted(p['id'] for p in PARTS), 'sources_listed': len(SRC), 'sources_not_listed': sorted(used - {s['id'] for s in SRC})}; rows = OUT['meshes'] = {}
    for k, (v, f) in [*((n, (v, f)) for n, (v, f, _) in OBJ.items()), *MINE.items()]:
        v, f = weld(v, f) if k in OBJ else (v, f); q = sound(v, f); b = bodies(v, f)[f[:, 0]]; own = sum(crossings(*compact(v, f[b == u])) for u in np.unique(b)); r = rows[k] = dict(triangles=len(f), pieces=q['bodies'], open_edges=q['open'], turned=q['turned'], flat=q['flat'], volume_mm3=q['volume'], crossings_within_a_piece=own)
        if k in MINE: x = source(k); b = bodies(*x)[x[1][:, 0]]; r['crossings_before'] = sum(crossings(*compact(x[0], x[1][b == u])) for u in np.unique(b)) if own else 0; r['open_edges_before'] = sound(*x)['open'] if q['open'] else 0
        if q['volume'] <= 0 or q['flat'] or q['open'] > r.get('open_edges_before', 0) or q['turned'] or own > r.get('crossings_before', 0): wrong.append(['mesh', k, r])
    if n > 26000: wrong.append('too many triangles')
    held = {k: held_by(k) for k in MINE if held_by(k)}; OUT['shapes_that_another_piece_holds_too'] = held
    if held: wrong.append(['held twice', held])


def skin(a, b):
    v, f = cover(); rows = OUT['skin'] = {'least_depth_of_any_point_under_the_outer_face': {}, 'outside': []}
    for k, s in [(k, b[key_of(b, k)]) for k in MINE] + [(k, s) for k, s in b.items() if k.startswith('new:')]:
        P = s.vf[0]; lo, hi = P.min(0), P.max(0); F = field(v, f, lo, hi)
        if F is None: continue
        d = -F(P, 12.)[0]; far = d < -11.9; d[far] = np.where(G.inside(v, f, P[far]), 12, -12)      # further than 12 mm from the skin: only whether inside
        if d.min() < 4: x = rows['least_depth_of_any_point_under_the_outer_face'][k] = {'now': round(float(d.min()), 2)}
        if d.min() < 4 and k in MINE: x['before'] = round(float((lambda d: d[d > -11.9].min())(-F(source(k)[0], 12.)[0])), 2)
        if d.min() < 0: rows['outside'].append(k); wrong.append(['outside the skin', k, x])


def overlaps(a, b):
    """every point of a new object and of a reshaped one, moved or not, and the middles of its faces and edges, against all other shapes, and theirs against it; what the vessel opens into is named apart. unmoved: the deepest place was not touched here"""
    sets, still = [], {}
    for k in MINE:
        s = b[key_of(b, k)]; P = dense(*s.vf); old = dense(*source(k)); d = cKDTree(old).query(P)[0]; sets.append((k, s, P, old)); still[k] = d <= .1
    sets += [(k, s, dense(*s.vf), None) for k, s in b.items() if k.startswith('new:')]; rows, joins = [], []; mine = {id(s) for _, s, _, _ in sets}
    for n, o in enumerate(b.values()):
        for k, s, P, old in sets:
            if o is s or not len(P) or (P.max(0) < o.lo).any() or (P.min(0) > o.hi).any(): continue
            x = depth(o, P); i = int(x.argmax())
            if x[i] < .5: continue
            vessel = s.kind == o.kind and s.kind in (*VESSEL, 'nerve'); p = a.get(o.key); was = float(depth(p, old).max()) if old is not None and p is not None else None
            (joins if vessel else rows).append(dict(what=k, part=s.part, in_part=o.part, in_shape=o.key, kind=o.kind, depth=round(float(x[i]), 2), at=P[i].round(0).astype(int).tolist(), points=int((x > .5).sum()), before=None if was is None else round(was, 2), **({'unmoved': True} if k in still and still[k][i] else {})))
        if n % 200 == 0: say('overlaps', n, 'of', len(b))
    OUT['overlaps_over_half_a_mm'] = sorted(rows, key=lambda r: -r['depth']); OUT['vessels_of_the_same_kind_within_one_another'] = sorted(joins, key=lambda r: -r['depth'])
    # the other way round: an artery inside a vein shows by the points of either
    hard = [r for r in rows if r['kind'] in ('bone', 'cartilage') and r['depth'] > 1.]; OUT['deepest_in_bone_or_cartilage'] = sorted(hard, key=lambda r: -r['depth'])[:20]
    if hard: wrong.append(['more than 1 mm in bone or cartilage', [(r['what'], r['in_part'], r['depth'], r['before'], r['at']) for r in OUT['deepest_in_bone_or_cartilage']]])
    other = sorted([r for r in rows if r['kind'] in ('artery', 'vein', 'portal', 'nerve', 'duct', 'airway', 'heart') or any(n in r['in_part'] for n in ('esophagus', 'ileum', 'jejunum', 'duodenum', 'colon', 'stomach', 'ureter', 'bladder'))], key=lambda r: -r['depth']); OUT['in_vessels_of_the_other_kind_nerves_ducts_airways_and_gut'] = [r for r in other if r['depth'] > 1.]
    if OUT['in_vessels_of_the_other_kind_nerves_ducts_airways_and_gut']: wrong.append(['more than 1 mm in another vessel, nerve, duct, airway or the gut', [(r['what'], r['in_part'], r['depth'], r['before'], r['at']) for r in OUT['in_vessels_of_the_other_kind_nerves_ducts_airways_and_gut']]])


def contacts(a, b):
    """what touched a reshaped vessel before must touch it now; and how deep the ends of the new vessels lie in others"""
    rows = OUT['contacts_lost'] = []; kept = 0
    for k in MINE:
        s = b[key_of(b, k)]
        if s.kind not in VESSEL: continue
        old = cKDTree(source(k)[0]); v0, f0 = source(k)
        for q, o in a.items():
            if q == k or o.kind != s.kind or o.part.endswith('lung-arteries') or (o.lo > v0.max(0) + 1).any() or (o.hi < v0.min(0) - 1).any(): continue
            P = o.vf[0]; d = old.query(P, distance_upper_bound=1.)[0]; touch = (d < .3).any() or depth(Shape(k, '', '', lambda: (v0, f0), v0.min(0), v0.max(0)), P).max() > .1
            if not touch: continue
            n = b.get(q)
            if n is None: continue
            Q = n.vf[0]; g = float(cKDTree(s.vf[0]).query(Q)[0].min())
            if g > .5 and depth(s, Q).max() == 0 and depth(n, s.vf[0]).max() == 0: rows.append([k, q, round(g, 2)])
            else: kept += 1
    OUT['contacts_kept'] = kept; ends = OUT['ends_of_the_new_vessels'] = []
    for k, s in b.items():
        if not k.startswith('new:'): continue
        L = tubes_of(*s.vf, least=20)
        for i, (_, P, r) in enumerate(L):
            for e, w in ((P[0], r[2]), (P[-1], r[-3])):
                best = ('free end', 0., 'none')                                              # as the measured middle lines stop a little short of the true ends
                for q, o in b.items():
                    if o.kind != s.kind or q == k or (e < o.lo - 1).any() or (e > o.hi + 1).any(): continue
                    F = field(*o.vf, e - 1, e + 1); d = float(F(e[None], 9.)[0][0]) if F is not None else 9.; inside = d < 0 and G.inside(*o.vf, e[None])[0]
                    if inside and -d > best[1]: best = (o.part, -d, q)
                if best[0] == 'free end': best = min((('comes within ' + str(round(float(cKDTree(o.vf[0]).query(e)[0]), 1)) + ' of ' + o.part, 0., q) for q, o in b.items() if o.kind == s.kind and q != k and not (e < o.lo - 1).any() and not (e > o.hi + 1).any() and cKDTree(o.vf[0]).query(e)[0] < 1), default=best)
                for j, (_, Q, u) in enumerate(L):
                    if j != i: d, m = cKDTree(Q).query(e); best = (s.part, u[m] - d, 'its own trunk') if u[m] - d > best[1] else best
                ends.append(dict(part=s.part, at=e.round(1).tolist(), width_there=round(float(2 * w), 2), lies_in=best[0], shape=best[2], middle_inside_by=round(best[1], 2)))
    if rows: wrong.append(['contacts lost', rows])


def tips(v, f):
    """the middles of both ends of every tube of a shape, 1 mm inside the end"""
    out = []; b = bodies(v, f)
    for u in np.unique(b[f[:, 0]]):
        q = compact(v, f[b[f[:, 0]] == u])
        if len(q[0]) < 20: continue
        P = G.soften(G.centre_line(q, step=1.), 3)
        if len(P) < 14 or np.linalg.norm(P[0] - P[-1]) < 6: continue
        for Q in (P, P[::-1]): e, t = end_of(Q, q[0]); out.append(e - t)
    return out


def ends_joined(a, b):
    """an end counts as joined only if its middle lies inside another vessel of its kind: every such end near a vessel that was reshaped, before and now"""
    rows, kept = [], 0; mine = {key_of(b, k) for k in MINE}; V = [k for k, s in a.items() if s.kind in VESSEL and not k.endswith(':trunk') and k in b and not s.part.endswith('lung-arteries') and len(s.vf[1]) < 60000]
    lies = lambda W, kind, own, p: next((q for q, o in W.items() if o.kind == kind and q != own and (p > o.lo).all() and (p < o.hi).all() and G.inside(*o.vf, p[None])[0]), None)
    before = {k: source(k) for k in MINE if ':' not in k}; old = {k: (Shape(k, s.part, s.kind, (lambda x: lambda: x)(before[k]), before[k][0].min(0), before[k][0].max(0)) if k in before else s) for k, s in a.items()}; boxes = [(np.minimum(old[k].lo, b[k].lo) - 3, np.maximum(old[k].hi, b[k].hi) + 3) for k in mine if b[k].kind in VESSEL]
    for k in V:
        if not any((old[k].lo < h).all() and (old[k].hi > l).all() for l, h in boxes): continue
        T = tips(*old[k].vf); N = tips(*b[k].vf) if k in mine else T
        for e in T:
            q = lies(old, a[k].kind, k, e)
            if q is None or (k not in mine and q not in mine): continue
            n = min(N, key=lambda x: np.linalg.norm(x - e)); now_ = lies(b, a[k].kind, k, n)
            if now_: kept += 1
            else: rows.append(dict(what=k, part=a[k].part, end=n.round(1).tolist(), lay_in=q, nearest_wall_now=round(float(min(cKDTree(o.vf[0]).query(n)[0] for x, o in b.items() if o.kind == a[k].kind and x != k and (n > o.lo - 9).all() and (n < o.hi + 9).all())), 2) if any(o.kind == a[k].kind and x != k and (n > o.lo - 9).all() and (n < o.hi + 9).all() for x, o in b.items()) else None))
    OUT['ends_whose_middle_lies_in_another_vessel_still'] = kept; OUT['ends_set_free'] = rows
    if rows: wrong.append(['ends set free', [(r['what'], r['end'], r['lay_in'], r['nearest_wall_now']) for r in rows]])


def for_the_team(b):
    """the shapes that other pieces hold: how deep they lie in what is round them, as held there and as they lie ready here"""
    rows = OUT['shapes_for_the_team'] = []
    for k, (v, f) in TEAM.items():
        P, old = dense(v, f), dense(*source(k)); q = sound(v, f); r = dict(shape=k, held_by=held_by(k), open=q['open'], flat=q['flat'], crossings=crossings(v, f), in_others=[])
        for o in b.values():
            if o.key == k or o.kind == 'muscle' or (P.max(0) < o.lo).any() or (P.min(0) > o.hi).any(): continue
            x, y = depth(o, P), depth(o, old)
            if max(x.max(), y.max()) > 1: r['in_others'].append(dict(part=o.part, shape=o.key, depth=round(float(x.max()), 2), at=P[x.argmax()].round(0).astype(int).tolist(), as_held_there=round(float(y.max()), 2)))
        rows.append(r)


def joins(b):
    """step in middle line and width where one tube passes end to end into the next: both cut by the same planes in the stretch in which they overlap"""
    rows = OUT['joins'] = []; b = {**b, **{k: Shape(k, '', '', (lambda v, f: lambda: (v, f))(v, f), v.min(0), v.max(0)) for k, (v, f) in [*TEAM.items(), *((k, source(k)) for k in ('FJ2074', 'FJ2143'))]}}      # the inferior epigastric arteries as they lie ready for pelvis-vessels, the femoral ones as pelvis-vessels has them
    for name, k, q, p, t in JOINS:
        for side in (1, -1):
            if side < 0 and (k in ('FJ3493', 'FJ2649') or q == 'FJ2654'): continue           # one side only
            x, y = [key_of(b, (i if side > 0 else TWINS.get(i, '' if i.startswith('FJ') else i)).replace('left-', 'left-' if side > 0 else 'right-')) for i in (k, q)]
            if not x or not y: wrong.append(['join: shape missing', name, side, k, q]); continue
            o, u = A(*p) * (side, 1, 1), unit(A(*t) * (side, 1, 1)); L = []
            for s in (b[x], b[y]): w, P, r = min(tubes_of(*s.vf, least=20), key=lambda c: min(np.linalg.norm(c[1][0] - o), np.linalg.norm(c[1][-1] - o))); L.append((P, r, s.vf[0][w]))
            (P, r, vp), (Q, h, vq) = L; P, r = (P, r) if np.linalg.norm(P[-1] - o) < np.linalg.norm(P[0] - o) else (P[::-1], r[::-1]); Q, h = (Q, h) if np.linalg.norm(Q[0] - o) < np.linalg.norm(Q[-1] - o) else (Q[::-1], h[::-1])
            u = unit(end_of(P, vp)[1] - end_of(Q[::-1], vq)[1]); h1, h2 = [x[np.linalg.norm(x - o, axis=1) < 16] - o for x in (vp, vq)]; h1, h2 = (h1 @ u).max(), (h2 @ u).min(); o = o + u * (h1 + h2) / 2; half = (h1 - h2) / 2; got = []
            for d in np.linspace(-.8, .8, 5) * max(half - .6, .2):
                c = [min(cuts(*s.vf, o + u * d, u), key=lambda c: np.linalg.norm(c[1] - o - u * d), default=None) for s in (b[x], b[y])]
                if None not in c: got.append((np.linalg.norm(c[0][1] - c[1][1]), *[(z[0] / np.pi) ** .5 for z in c]))
            if not got: rows.append(dict(join=name, side='left' if side > 0 else 'right', measured=False)); wrong.append(['join not measured', name, side]); continue
            m = np.median(got, 0); r = dict(join=name, side='left' if side > 0 and k != 'FJ3493' else 'right', overlap=round(float(2 * half), 1), step_in_middle=round(float(m[0]), 2), width_before=round(float(2 * m[1]), 2), width_after=round(float(2 * m[2]), 2), step_in_half_width=round(float(abs(m[1] - m[2])), 2)); rows.append(r)
            if m[0] > .2 or r['step_in_half_width'] > .2: wrong.append(['join', r])


def widths(b):
    rows = OUT['widths_against_published'] = []
    def row(name, k, lo, hi, published, source_, least=60, pick=0):
        s = b[key_of(b, k)]; L = [(P, r) for _, P, r in tubes_of(*s.vf, least=least)]; L = [(P, r) for P, r in L if ((P > A(*lo)) & (P < A(*hi))).all(1).sum() > 4]; P, r = max(L, key=lambda q: G.arc(q[0])[-1]) if pick == 0 else L[pick]; m = ((P > A(*lo)) & (P < A(*hi))).all(1); rows.append(dict(vessel=name, shape=k, width_mean=round(float(2 * r[m].mean()), 2), width_from=round(float(2 * r[m].max()), 2), width_to=round(float(2 * r[m].min()), 2), length=round(float(G.arc(P)[-1]), 0), published=published, source=source_))
    every = ((-400, -300, -100), (400, 200, 1800))
    row('posterior interosseous artery', 'new:left-ulnar-artery', *every, '0.8 (0.6 to 1.2)', 'pia'); row('left internal thoracic vein, 2nd to 4th intercostal space', 'new:left-chest-wall-veins', (0, -210, 1200), (40, -100, 1300), 'left 2.7 and 2.48', 'itv-left, itv-both'); row('right internal thoracic vein, same stretch', 'FJ1993', (-40, -210, 1200), (0, -100, 1300), 'right 3.0 and 2.64', 'itv-left, itv-both')
    row('superior epigastric vein', 'new:right-chest-wall-veins', *every, 'none found for it; estimated from its artery', 'gray'); row('superior epigastric artery behind the 7th costal cartilage', 'FJ1971', (0, -220, 1130), (40, -150, 1170), '1.6; 1.87', 'sea-width, sea-artery'); row('veins on the back of the fingers', 'new:left-hand-veins', *every, 'network they open into 1.27', 'hand-veins'); row('perforating arteries', 'new:left-femoral-artery', *every, 'none found; 2 to 7 of them, here 4', 'perforating')
    row('left marginal artery', 'new:coronary-arteries', (45, -150, 1180), (90, -80, 1230), 'none found for it alone; circumflex artery 3.4 to 4.2 at its start, branches less', 'coronary-width', 20); row('right marginal vein', 'new:heart-veins', *every, 'none found', 'heart-veins', 20); row('right ascending lumbar vein', 'FJ3493', *every, 'right 2.75', 'ascending-lumbar'); row('azygos vein', 'FJ3416', *every, 'about 6', 'Gray; the original body')
    row('subclavian vein', 'FJ3486', *every, '9.47', 'subclavian-vein', 30); row('anterior tibial vein', 'FJ2183', (40, -170, 40), (130, -40, 280), '5.22', 'anterior-tibial-vein'); row('dorsalis pedis artery', 'FJ2073', *every, '3.25', 'dorsalis-pedis'); row('suprascapular artery', 'FJ2251', *every, '2.47', 'suprascapular'); row('thoracodorsal artery', 'FJ2253', *every, '2.0', 'thoracodorsal')
    row('popliteal artery behind the knee joint', 'FJ2086', (40, -120, 345), (120, 0, 440), 'largest normal value in men 6.9', 'popliteal-width'); row('popliteal vein, same stretch', 'FJ2117', (40, -120, 345), (120, 0, 440), 'none found; wider than the artery', 'gray')
    v, f = b['new:left-femoral-artery'].vf; top = b[next(k for k in b if b[k].part == 'left-femur' and b[k].kind == 'bone')].vf[0]; tip = float(top[top[:, 0] > 120][:, 2].max()); OUT['greater_trochanter_top_z'] = round(tip, 1); got = OUT['perforating_arteries_first_within_5_mm_of_the_femur_mm_below_the_trochanter'] = []; tree = cKDTree(top)
    for _, P, r in tubes_of(v, f, least=20):
        P, r = (P, r) if P[0, 1] < P[-1, 1] else (P[::-1], r[::-1]); m = tree.query(P)[0] - r < 5
        if np.linalg.norm(P[0] - P[-1]) > 50 and m.any(): got.append(round(tip - float(P[np.argmax(m), 2]), 1))
    got.sort(); OUT['published_for_the_first_two'] = '123.4 and 178.9 in men (perforating-levels)'
    # popliteal vein and artery: where the vein lies, level by level (to the inner side: positive), and their widths
    A_, V_ = [tubes_of(*b[key_of(b, k)].vf, least=60)[0][1:] for k in ('FJ2086', 'FJ2117')]; OUT['popliteal_vein_relative_to_the_artery'] = [dict(z=z, to_the_inner_side=round(float(p[0] - q[0]), 1), behind=round(float(q[1] - p[1]), 1), wall_to_wall=round(float((cKDTree(V_[0]).query(p[None])[0][0] - A_[1][i] - V_[1][cKDTree(V_[0]).query(p[None])[1][0]])), 1), artery_width=round(float(2 * A_[1][i]), 1), vein_width=round(float(2 * V_[1][j]), 1)) for z in (460, 440, 420, 400, 380, 360, 345, 330, 320) for i, j in [(int(np.abs(A_[0][:, 2] - z).argmin()), int(np.abs(V_[0][:, 2] - z).argmin()))] for p, q in [(A_[0][i], V_[0][j])]]
    # the epigastric vessels behind the rectus abdominis, wall to wall
    rows2 = OUT['epigastric_vessels_to_the_rectus_abdominis'] = {}; team = np.load(HERE + '/for-the-team.npz'); M_ = [s for s in b.values() if s.part.endswith('-rectus-abdominis')]
    for k in ('FJ1971', 'FJ1936', 'new:left-chest-wall-veins', 'new:right-chest-wall-veins', 'FJ3512', 'FJ3605', 'FJ3511', 'FJ3604'):
        v, f = (team[k + '|v'].astype(float) * 1000, team[k + '|f'].astype(int)) if k + '|v' in team.files else b[key_of(b, k)].vf; P = v[(v[:, 2] > 900) & (v[:, 2] < 1100) & (v[:, 1] < -150)]; d = np.min([F(P, 40.)[0] for s in M_ for F in [field(*s.vf, P.min(0), P.max(0), 1.5)] if F is not None], 0); rows2[k] = dict(from_z=900 if k[:3] == 'FJ3' else 1020, nearest=round(float(d.min()), 1), median=round(float(np.median(d)), 1), farthest=round(float(d.max()), 1), **({'in': 'for-the-team.npz'} if k + '|v' in team.files else {}))


# joins that this piece made or moved: name, shape before, shape after, place, direction (left side)
TWINS = {'FJ2074': 'FJ2143', 'FJ2086': 'FJ2170', 'FJ2117': 'FJ2171', 'FJ2183': 'FJ2193', 'FJ2065': 'FJ2130', 'FJ2073': 'FJ2055', 'FJ3486': 'FJ3587', 'FJ2217': 'FJ2269', 'FJ3479': 'FJ3579', 'FJ2216': 'FJ2268', 'FJ1988': 'FJ1996', 'FJ1971': 'FJ1936', 'FJ3511': 'FJ3604', 'FJ3512': 'FJ3605'}
JOINS = [('popliteal vein to anterior tibial vein', 'FJ2117', 'FJ2183', (85.7, -60.9, 315), (-.05, -.65, -.75)), ('anterior tibial artery to dorsalis pedis artery', 'FJ2065', 'FJ2073', (78, -95.6, 9.6), (0, -.4, -.9)), ('subclavian to axillary artery', 'FJ3479', 'FJ2216', (78.4, -97.6, 1334.3), (.82, .1, -.5)), ('axillary to subclavian vein', 'FJ2217', 'FJ3486', (95.3, -106.4, 1326.2), (-.97, .15, .2)),
         ('right ascending lumbar vein to azygos vein', 'FJ3493', 'FJ3416', (-14.3, -102, 1076), (0, .1, 1)), 
         ('circumflex branch to left marginal artery', 'FJ2649', 'new:coronary-arteries', (50.3, -88, 1221.4), (.3, .2, -.93)), ('left marginal artery to its last branch', 'new:coronary-arteries', 'FJ2654', (75.8, -133.2, 1191), (-.18, -.83, -.53)),
         ('femoral to popliteal artery', 'FJ2074', 'FJ2086', (60.4, -91.6, 476), (.25, .38, -.89)), ('superior to inferior epigastric vein', 'new:left-chest-wall-veins', 'FJ3512', (18.8, -195.2, 1020), (.2, 0, -.98)), ('superior to inferior epigastric artery, from for-the-team.npz', 'FJ1971', 'FJ3511', (22.4, -195, 1020), (.25, 0, -.97))]
if __name__ == '__main__':
    a, b = worlds(); say('worlds', len(a), len(b)); meshes(); say('meshes'); skin(a, b); say('skin'); joins(b); widths(b); say('joins, widths'); contacts(a, b); say('contacts', OUT['contacts_kept'], OUT['contacts_lost']); ends_joined(a, b); say('ends', len(OUT['ends_set_free'])); for_the_team(b); say('team'); overlaps(a, b)
    json.dump(OUT, open(HERE + '/measure.json', 'w'), indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x)); say('done'); print(json.dumps(OUT['file'])); [print(json.dumps(w, default=str)[:600]) for w in wrong]
