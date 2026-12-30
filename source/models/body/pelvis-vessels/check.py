"""Measures pelvis-vessels.glb as it lies on disk, against the body and against published numbers, and writes measure.json: python3 check.py (about a minute).

Every vessel is cut square to its course every 2 mm; the middle of each cut and the half-width of the circle with the same area are what is compared here.
lines.json only says where to cut. Lengths in mm, angles in degrees, body frame."""
import json
import re
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree
import body as B
import mends
from body import G

unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
rnd = lambda x, n=2: [rnd(y, n) for y in x] if isinstance(x, (list, tuple, np.ndarray)) else None if np.isnan(x) else round(float(x), n)  # null where a neighbor has no wall at that station
angle = lambda a, b: float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1))))
SIDES = ('left', 'right'); GLB = B.read_glb(B.HERE + '/pelvis-vessels.glb'); LINES = json.load(open(B.HERE + '/lines.json')); PARTS = json.load(open(B.HERE + '/parts.json')); SOURCES = json.load(open(B.HERE + '/sources.json')); W = B.shapes(replaced=True, late=True)
GONE = {i for k in B.REPLACED.values() for i in k}; OUT, WRONG = {}, []
IDS = dict(left=dict(hip='FJ3288', femur='FJ3259', piriformis='FJ1428M', obturator_internus='FJ1426M', obturator_externus='FJ1425M', pectineus='FJ1427M', psoas='FJ1431M', iliacus='FJ1422M', coccygeus='FJ1449M', quadratus='FJ1432M', femoral='FJ2074', deep='FJ2094', common='FJ3464', external='FJ3466', vein='FJ3484', dorsal='FJ3496', obturator_vein='FJ3527', circ_named='FJ2078', circ_calcaneal='FJ2091', seminal='FJ3137'),
           right=dict(hip='FJ3152', femur='FJ3365', piriformis='FJ1428', obturator_internus='FJ1426', obturator_externus='FJ1425', pectineus='FJ1427', psoas='FJ1431', iliacus='FJ1422', coccygeus='FJ2547', quadratus='FJ1432', femoral='FJ2143', deep='FJ2203', common='FJ3565', external='FJ3567', vein='FJ3568', dorsal='FJ3592', obturator_vein='FJ3612', circ_named='FJ2158', circ_calcaneal='FJ2195', seminal='FJ3143'))


def must(ok, what):
    if not ok: WRONG.append(what)
    return bool(ok)


def dist(key, p):
    """distance of points to the wall of a shape of the body (inside negative) and the direction away from it"""
    return W[key].F(np.atleast_2d(p), reach=60.)


class Vessel:
    """one vessel, measured on the finished mesh: p middles, r half-widths, s place along it from the parent's centre line, seen: cuts that show it alone. Beside a fork, where a cut goes
    through both vessels, the line it was laid on stands in"""
    def __init__(s, key):
        g = LINES[key]; s.key, s.side, s.name = key, *key.split(': '); s.parent = g['parent']; q, r = np.array(g['p']), np.array(g['r']); a = G.arc(q); t = unit(np.gradient(q, axis=0)); s.p, s.r, s.seen = q.copy(), r.copy(), np.zeros(len(q), bool); s.t = t
        s.alone = np.ones(len(q), bool)
        for c in LINES.values():
            if c['parent'] == key: d, j = cKDTree(q).query(c['p']); w = np.array(c['r']); n = int(np.nonzero(np.r_[d > r[j] + w + 1.2, True])[0][0]); n = max(n, 1); s.alone &= (a < a[j[:n]].min() - 1.3 * w.max() - 1) | (a > a[j[:n]].max() + w.max() + .5)
        for x, _ in g['parts'][1:]: s.alone &= np.abs(a - x) > 1.4 * r                 # nor beside a border between two parts, where a cut may run through both
        for i in np.nonzero(s.alone)[0]:
            L = [o for part in {n for _, n in g['parts']} for o in B.loops(*GLB[part][:2], q[i], t[i]) if np.linalg.norm(o[1] - q[i]) < max(r[i], .5)]
            if L:
                o = max(L, key=lambda o: o[0]); w = (o[0] / np.pi) ** .5            # the largest is the skin
                if .7 * r[i] < w < 1.25 * r[i]: s.p[i], s.r[i], s.seen[i] = o[1], w, True
        s.s = G.arc(s.p); s.L = float(s.s[-1])
    def wide(s, a, b=None):
        """width between two places, over the cuts that show the vessel alone"""
        m = s.seen & (s.s >= a) & (s.s <= (a if b is None else b) + 2.1); return float(2 * np.median(s.r[m])) if m.any() else float(2 * np.interp(a, s.s, s.r))
    def free(s):
        """how far from its start it has left its parent"""
        if not s.parent: return 0.
        q = V[s.parent]; d = cKDTree(q.p).query(s.p); return float(s.s[np.nonzero(d[0] > q.r[d[1]] + s.r)[0][0]])
    def at(s, x): return np.array([np.interp(x, s.s, s.p[:, k]) for k in range(3)])
    def place(s, q): return float(s.s[np.linalg.norm(s.p - q, axis=1).argmin()])


V = {k: Vessel(k) for k in LINES}
vessel = lambda side, name: V[f'{side}: {name}']


# ---------------------------------------------------------------- the file and its meshes
def crossings(v, f):
    """pairs of triangles without a common corner that run through each other"""
    c = v[f].mean(1); rad = np.linalg.norm(v[f] - c[:, None], axis=2).max(1); pairs = cKDTree(c).query_pairs(2 * rad.max(), output_type='ndarray'); pairs = pairs[np.linalg.norm(c[pairs[:, 0]] - c[pairs[:, 1]], axis=1) < rad[pairs].sum(1)]
    pairs = pairs[~(f[pairs[:, 0]][:, :, None] == f[pairs[:, 1]][:, None, :]).any((1, 2))]; hit = np.zeros(len(pairs), bool)
    for x, y in ((0, 1), (1, 0)):
        T = v[f[pairs[:, y]]]; e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        for k in range(3):
            o = v[f[pairs[:, x], k]]; d = v[f[pairs[:, x], (k + 1) % 3]] - o; h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-12; inv = np.where(ok, 1 / np.where(ok, det, 1), 0); s = o - T[:, 0]; u = (s * h).sum(1) * inv; q = np.cross(s, e1); w = (d * q).sum(1) * inv; t = (e2 * q).sum(1) * inv
            hit |= ok & (u > 0) & (w > 0) & (u + w < 1) & (t > 0) & (t < 1)
    return pairs[hit]


raw = open(B.HERE + '/pelvis-vessels.glb', 'rb').read(); head = json.loads(raw[20:20 + int.from_bytes(raw[12:16], 'little')]); mesh = {}
for k, (v, f, x) in GLB.items():
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); d = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); u, c = np.unique(e, axis=0, return_counts=True); ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    near = {}; [near.setdefault(int(a), []).append(int(b)) for a, b in np.vstack([u, u[:, ::-1]])]; todo, bodies = set(near), 0
    while todo:
        bodies += 1; heap = [todo.pop()]
        while heap: heap += [b for b in near[heap.pop()] if b in todo and not todo.remove(b)]
    X = crossings(v, f)
    mesh[k] = dict(triangles=len(f), pieces=bodies, open_edges=int((c != 2).sum()), edges_run_twice_the_same_way=int((np.unique(d, axis=0, return_counts=True)[1] > 1).sum()), volume_mm3=rnd(G.volume(v, f), 0), smallest_face_mm2=rnd(ar.min(), 4), unused_corners=len(v) - len(np.unique(f)), crossing_faces=len(X), crossing_at=rnd(v[f[X[:3, 0]]].mean(1), 1) if len(X) else [])
    must(mesh[k]['open_edges'] == 0 and mesh[k]['edges_run_twice_the_same_way'] == 0 and mesh[k]['volume_mm3'] > 0 and ar.min() > 1e-4 and mesh[k]['unused_corners'] == 0, f'{k}: mesh is not clean'); must(x.get('part') == k and x.get('kind') == 'artery', f'{k}: properties')
total = sum(m['triangles'] for m in mesh.values()); must(total <= 26000, 'too many triangles'); must(sorted(GLB) == sorted(p['id'] for p in PARTS) and len(GLB) == 14, 'parts.json and the file differ')
known = {s['id'] for s in SOURCES}; used = {i for p in PARTS for i in p['sources']}; must(used <= known, f'sources missing: {used - known}')
OUT['file'] = dict(triangles=total, most_allowed=26000, objects=len(GLB), transforms=any(k in n for n in head['nodes'] for k in ('matrix', 'translation', 'rotation', 'scale')), textures=len(head.get('images', [])), extensions=head.get('extensionsUsed', []), sources_listed=len(known), sources_not_named_by_a_part=sorted(known - used)); OUT['meshes'] = mesh

# ---------------------------------------------------------------- joins with the source
J = OUT['joins'] = {}
def through(new, old, line, lo, hi):
    """where the new skin passes through the wall of a vessel of the source: square cuts every .5 mm along that vessel's line from height lo to hi, and at each of 72 angles the outer one of the two walls,
    which is the one that is seen. How far the middle and the width of what is seen jump from cut to cut"""
    a = G.arc(line); x = np.arange(0, a[-1], .5); P = np.stack([np.interp(x, a, line[:, k]) for k in range(3)], 1); t = unit(np.gradient(P, axis=0)); th = np.arange(72) * np.pi / 36; ray = np.c_[np.cos(th), np.sin(th)]; rows = []
    for p, n in zip(P, t):
        if not lo < p[2] < hi: continue
        u = unit(np.cross(n, [0, 1, 0])); w = np.cross(n, u); R = np.zeros((2, 72))
        for k, (v, f) in enumerate((new, old)):
            L = [o for o in B.loops(v, f, p, n) if np.linalg.norm(o[1] - p) < 4]
            if not L: continue
            q = max(L, key=lambda o: o[0])[2] - p; q = np.c_[q @ u, q @ w]; e = np.roll(q, -1, 0)
            for j, d in enumerate(ray): y, z = q @ (-d[1], d[0]), e @ (-d[1], d[0]); m = (y * z <= 0) & (y != z); R[k, j] = ((q[m] + (e[m] - q[m]) * (y[m] / (y[m] - z[m]))[:, None]) @ d).max(initial=0)
        q = R.max(0)[:, None] * ray; e = np.roll(q, -1, 0); c = q[:, 0] * e[:, 1] - e[:, 0] * q[:, 1]; rows.append((p[2], *(((q + e) * c[:, None]).sum(0) / 3 / c.sum()), 2 * (c.sum() / 2 / np.pi) ** .5, (R[0] > R[1]).mean()))
    rows = np.array(sorted(rows)); k = np.nonzero(np.abs(np.diff(rows[:, 4])) > .05)[0]; a, b = k[0], k[-1] + 1; near = rows[max(a - 2, 0):b + 3]      # from the last cut that shows one wall all round to the first that shows the other
    return dict(walls_cross_between_z=rnd(rows[[a, b], 0], 1), centre_line_step=rnd(np.linalg.norm(np.diff(near[:, 1:3], axis=0), axis=1).max()), width_step=rnd(np.abs(np.diff(near[:, 3])).max()), widths_seen=rnd(near[:, 3]), at_z=rnd(near[:, 0], 1))
laid = lambda side: np.array(LINES[f'{side}: external']['p'])      # the line both were given: their ends, which draw in under each other, have none of their own to follow
def turn(p, over):
    """the most a line of points about 2 mm apart turns within `over` mm"""
    a = G.arc(p); t = unit(np.diff(p, axis=0)); mid = (a[1:] + a[:-1]) / 2; return rnd(max(angle(t[i], t[j]) for i in range(len(t)) for j in range(i, len(t)) if mid[j] - mid[i] <= over + .5), 0)
for side in SIDES:
    I = IDS[side]; m = 1 if side == 'left' else -1; X = vessel(side, 'external'); T = cKDTree(X.p)
    c, rc = B.follow(W[I['common']].v, W[I['common']].f, (5.4, -125.4, 961.5) if m > 0 else (5.1, -125.3, 961.3), (.3, .3, -1) if m > 0 else (-.5, .2, -.9)); e, rx = B.follow(W[I['external']].v, W[I['external']].f, (32.6, -94.4, 903.7) if m > 0 else (-34.8, -106.6, 905.4), (.4, .4, -.8) if m > 0 else (-.4, .5, -.7))
    fork, crotch = vessel(side, 'internal').p[0], vessel('right', 'external').p[0]; off = 852 if m > 0 else 848
    def against(q, r, ok):
        s = np.array([G.nearest(X.p, x)[0] for x in q]); mid = np.array([np.linalg.norm(np.cross(x - X.p[k], X.t[k])) for x, k in zip(q, s)]); wide = 2 * (X.r[s] - r); ok = ok & X.seen[s]; return dict(length_compared=rnd(ok.sum(), 0), centre_line_step_largest=rnd(mid[ok].max()), centre_line_step_mean=rnd(mid[ok].mean()), width_step_largest=rnd(np.abs(wide[ok]).max()), width_step_mean=rnd(wide[ok].mean()))
    apart = lambda q: (np.linalg.norm(q - fork, axis=1) > 19) & (np.linalg.norm(q - crotch, axis=1) > 19)      # the forks themselves swell
    J[f'{side} common iliac artery against the source, from the aorta to its fork'] = against(c, rc, apart(c) & (c[:, 2] > fork[2])); J[f'{side} external iliac artery against the source, from its fork to where it leaves that line'] = against(e, rx, apart(e) & (e[:, 2] > off) & (e[:, 2] < fork[2]))
    low = e[(e[:, 2] < off)]; low = low[low[:, 2] > 828]; J[f'{side} external iliac artery, off the source\'s line from there on (led beside its vein into the femoral artery instead of ending blind)'] = dict(below_z=off, farthest=rnd(max(T.query(x)[0] for x in low)))
    f, _ = B.follow(W[I['femoral']].v, W[I['femoral']].f, (m * 49.9, -131.6, 799), (0, .3, 1)); b = f[(f[:, 2] < 816) & (f[:, 2] > 808)]; b = (b[-1] - b[0]) * np.sign(b[0, 2] - b[-1, 2]); q = J[f'{side} external iliac artery into the femoral artery'] = through(GLB[f'{side}-iliac-arteries'][:2], (W[I['femoral']].v, W[I['femoral']].f), laid(side), 816, 825.5)
    new, own = X.p[(X.p[:, 2] < 845) & (X.p[:, 2] > 812)], np.vstack([e[e[:, 2] > 848][::2]]); q['bend_over_10_and_20_mm_at_the_most_below_z_845'] = [turn(new, 10), turn(new, 20)]; q['the_source_s_own_external_iliac_artery_higher_up'] = [turn(own, 10), turn(own, 20)]; w = X.r[X.seen & (X.p[:, 2] < 850) & (X.p[:, 2] > 825)]; q['widths_from_z_850_down'] = rnd([2 * w[0], 2 * w[-1]]); q['narrows_again_by'] = rnd(2 * (np.maximum.accumulate(w) - w).max()); must(q['bend_over_10_and_20_mm_at_the_most_below_z_845'][1] < 40 and q['narrows_again_by'] < .15, f'{side} groin: {q}'); must(q['centre_line_step'] < .2 and q['width_step'] < .2, f'{side} femoral join: {q}')
    for what in ('common iliac artery against the source, from the aorta to its fork', 'external iliac artery against the source, from its fork to where it leaves that line'): q = J[f'{side} {what}']; must(q['centre_line_step_largest'] <= .2 and q['width_step_largest'] <= .2, f'{side} {what}: {q}')
    # the branch of the deep femoral artery
    C = vessel(side, 'medial circumflex'); d, g = dist(I['deep'], C.p); i = int(np.nonzero(d > 0)[0][0]); v = GLB[f'{side}-femoral-artery'][0]; dv, _ = dist(I['deep'], v); q, _ = B.follow(W[I['deep']].v, W[I['deep']].f, (m * 71.9, -130.5, 779.7), (.4 * m, .7, -.6), step=1.); j = G.nearest(q, C.p[i])[0]
    J[f'{side} medial circumflex femoral artery from the deep femoral artery'] = dict(leaves_the_wall_at=rnd(C.p[i], 1), foot_under_the_wall=rnd(-dv[(dv < 0) & (dv > -.2)].mean()), angle_with_the_vessel_it_leaves=rnd(angle(C.p[i + 1] - C.p[i - 1], q[min(j + 2, len(q) - 1)] - q[max(j - 2, 0)]), 0), width_there=rnd(C.wide(C.s[i] + 3)))
    P = vessel(side, 'pudendal'); w = W[I['dorsal']]; k = np.linalg.norm(w.v - P.p[-1], axis=1).argmin(); J[f'{side} internal pudendal artery, end, to the start of the dorsal artery of the penis (left out on the page)'] = dict(gap=rnd(max(0, dist(I['dorsal'], P.p[-1])[0][0] - P.r[-1])), widths=[rnd(2 * P.r[-2]), 1.48])
X = vessel('left', 'external'); a, _ = B.follow(W['FJ3427'].v, W['FJ3427'].f, (5.4, -124, 985), (0, 0, -1), step=1.); q = J['aorta into the common iliac arteries'] = through(GLB['aorta'][:2], (W['FJ3427'].v, W['FJ3427'].f), laid('left'), 959.5, 970)      # the end of the aorta
b = a[(a[:, 2] > 968) & (a[:, 2] < 984)]; q['bend'] = rnd(angle((b[-1] - b[0]) * np.sign(b[0, 2] - b[-1, 2]), X.t[np.abs(X.p[:, 2] - 960).argmin()]), 0); must(q['centre_line_step'] < .2 and q['width_step'] < .2, f'aortic join: {q}')
M = V['middle: median sacral']; d = dist('FJ3427', M.p)[0]; i = int(np.nonzero(d > 0)[0][0]); dv = dist('FJ3427', GLB['small-aorta-branches'][0])[0]
J['median sacral artery from the aorta'] = dict(leaves_the_wall_at=rnd(M.p[i], 1), foot_under_the_wall=rnd(-dv[(dv < 0) & (dv > -.2)].mean()), above_the_lowest_point_of_the_aorta=rnd(M.p[i, 2] - W['FJ3427'].lo[2], 1), angle_with_the_aorta=rnd(angle(M.p[i + 1] - M.p[i - 1], np.array([0, .12, -1])), 0), width_there=rnd(M.wide(M.s[i] + 3)))
# at a join one wall goes on hidden under the other: does it come out again anywhere?
def comes_out(v, f, others, lo, hi):
    """points .4 mm apart on a wall, between the corners lo and hi of a box, that lie outside the other skins: the largest patch is the stretch that is meant to be seen, any other is a spot where the hidden end shows"""
    c = v[f].mean(1); T = v[f[((c > lo) & (c < hi)).all(1)]]; m = np.ceil(np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1) / .4).astype(int); q = np.unique(np.vstack([np.einsum('kj,fjx->fkx', np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]) / n, T[m == n]).reshape(-1, 3) for n in np.unique(m)]).round(3), axis=0)
    d = np.min([F(q, reach=16.)[0] for F in others], axis=0); p, d = q[d > 0], d[d > 0]; e = cKDTree(p).query_pairs(.62, output_type='ndarray'); k, patch = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(p),) * 2), directed=False); return dict(spots=k - 1, highest=rnd(d[patch != np.bincount(patch).argmax()].max(initial=0), 3))
SKIN = {k: (v, f, B.field(*B.weld(v, f))) for k, (v, f, _) in GLB.items() if 'iliac' in k or 'femoral' in k or 'aorta' in k or 'gluteal' in k}; ends = J['hidden ends of walls that come out again beside a join'] = {}
for a, b, lo, hi in (('FJ3427', ('aorta', 'left-iliac-arteries', 'right-iliac-arteries'), (-30, -170, 930), (40, -90, 985)), ('FJ2074', ('left-iliac-arteries',), (20, -170, 800), (80, -80, 850)), ('FJ2143', ('right-iliac-arteries',), (-80, -170, 800), (-20, -80, 850)), ('FJ2094', ('left-femoral-artery',), (62, -140, 765), (98, -110, 792)), ('FJ2203', ('right-femoral-artery',), (-98, -140, 765), (-62, -110, 792))):
    ends[f'{W[a].name} ({a}) through this piece'] = comes_out(W[a].v, W[a].f, [SKIN[k][2] for k in b], lo, hi); ends[f'this piece through {W[a].name} ({a})'] = comes_out(*SKIN[b[0]][:2], [W[a].F], (-30, -170, 945) if a == 'FJ3427' else lo, hi)
ends['median sacral artery through the aorta'] = comes_out(*SKIN['small-aorta-branches'][:2], [W['FJ3427'].F, SKIN['aorta'][2]], (-10, -140, 950), (25, -100, 985)); must(not any(x['spots'] for x in ends.values()), f'hidden ends come out: {ends}')
for sid, (side, wall, _, _, _, way) in mends.ROOTS.items():            # the arteries of the belly wall that were led on to these vessels (mends.py): the whole end must lie under the wall, not one corner of it
    F = W[wall].F if wall else SKIN[f'{side}-iliac-arteries'][2]; x = W[sid]; p = mends.R.even(np.array(way, float)); i = int(np.nonzero(F(p, reach=16.)[0] > 0)[0][0]); g = unit(p[i + 1] - p[i - 1]); u = unit(np.cross(g, [1., 0, 0])); o = x.v - p[i]; near = (np.linalg.norm(o, axis=1) < 8) & (o @ g < 3); d = -F(x.v[near], reach=16.)[0]; a = np.arctan2(o[near] @ np.cross(g, u), o[near] @ u) // (np.pi / 6)
    c, r = B.follow(x.v, x.f, p[i + 6], g, most=24); q = J[f'{x.name} ({sid}) from the {W[wall].name.lower() if wall else side + " external iliac artery"}'] = dict(leaves_the_wall_at=rnd(p[i], 1), depth_of_its_end_under_the_wall_all_round=rnd([min(d[a == k].max(initial=-9) for k in range(-6, 6)), d.max()]), angle_with_that_wall=rnd(90 - angle(g, F(p[i:i + 1], reach=16.)[1][0]), 0), most_turn_over_4_mm_in_its_first_24=turn(c, 4), widths_there=rnd([2 * r.min(), 2 * r.max()]))
    must(q['depth_of_its_end_under_the_wall_all_round'][0] > .5 and q['most_turn_over_4_mm_in_its_first_24'] < 30, f'{sid}: {q}')
R = J['small branches that belong to another part than the vessel they leave (each a closed shell that stands in that vessel\'s wall), how deep the foot lies under it'] = {}
for k, g in LINES.items():                                            # all round, in twelve directions: nowhere may it stand free
    if not g['parent'] or g['parts'][0][1] == next(n for x, n in reversed(LINES[g['parent']]['parts']) if x <= V[g['parent']].place(V[k].p[0])): continue
    if k == 'right: external': continue                                    # (the fork of the aorta is one skin)
    v, f = GLB[g['parts'][0][1]][:2]; d = -np.min([SKIN[n][2](v, reach=16.)[0] for n in {n for _, n in LINES[g['parent']]['parts']} if n in SKIN], axis=0); e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); link = lambda e: connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2), directed=False)[1]
    whole = link(e); i = int(np.linalg.norm(v - V[k].at(V[k].free()), axis=1).argmin()); mine = whole == whole[i]; under = mine & (d > 0); patches = len(set(link(e[under[e].all(1)])[under])); rim = np.zeros(len(v), bool); rim[e[under[e].sum(1) == 1]] = True; R[k] = dict(edge_and_foot_under_the_wall=rnd([d[under & ~rim].min(), d[mine].max()]), stretches_under_the_wall=patches); must(patches == 1 and R[k]['edge_and_foot_under_the_wall'][1] > 1, f'{k} does not stand in the wall it leaves: {R[k]}')
k, q, n = [], [], []
for i, (v, f, _) in enumerate(GLB.values()): m = np.zeros_like(v); [np.add.at(m, f[:, j], np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])) for j in range(3)]; k += [i] * len(v); q.append(v); n.append(unit(m))
k, n, x = np.array(k), np.vstack(n), cKDTree(np.vstack(q)).query_pairs(.004, output_type='ndarray'); x = x[k[x[:, 0]] != k[x[:, 1]]]; x = np.degrees(np.arccos(np.clip((n[x[:, 0]] * n[x[:, 1]]).sum(1), -1, 1))); x = x[x < 90]      # over 90: corners of the two lids
J['turn of the shading at the borders between these parts, each shaded by itself as the page does'] = dict(corners=len(x), mean=rnd(x.mean(), 1), nine_in_ten_below=rnd(np.percentile(x, 90), 1), largest=rnd(x.max(), 1)); must(x.mean() < 12, 'borders between the parts show')

# ---------------------------------------------------------------- lengths and widths against published ones
T = OUT['lengths_and_widths'] = {}
def row(name, value, published, source, low=None, high=None):      # where only a mean is published, the limits round it are set here
    whose = 'published' if {low, high} <= {float(x) for x in re.findall(r'\d+\.?\d*', published)} else 'set here'
    T[name] = dict(here=rnd(value), published=published, source=source, **({} if low is None else dict(limits=[low, high], limits_are=whose, within=bool(low <= value <= high)))); must(low is None or low <= value <= high, f'{name}: {value:.2f}')
for side in SIDES:
    N = lambda n: vessel(side, n); I, X = N('internal'), N('external'); root = I.free(); po = N('posterior'); fork = I.place(po.p[0]); k = X.place(I.p[0]); front = lambda n: I.place(N(n).p[0]) - fork; back = lambda n: po.place(N(n).p[0])
    row(f'{side} common iliac artery, width', X.wide(20, 40), '10.5 (mean)', 'ci-meta'); row(f'{side} internal iliac artery, length to its division', fork, '40.0 (standard error 1.8); 42.5 (37.2 to 52.8, range 20.3 to 84.9)', 'ii-meta, pd-cta', 20.3, 84.9); row(f'{side} internal iliac artery, width', I.wide(root, fork - 8), '6.86 (standard error 0.27)', 'ii-meta', 6.3, 7.4)
    row(f'{side} front division, width', I.wide(fork + (8 if side == 'left' else 12)), '5.76 (4.80 to 6.45)', 'ad-cta', 4.8, 6.45); row(f'{side} back division, width', po.wide(po.free(), po.free() + 3), '6.66', 'pd-cta', 5.7, 7.6)
    row(f'{side} iliolumbar artery, width', N('iliolumbar').wide(N('iliolumbar').free()), '3.25 (2.69 to 3.70)', 'pd-cta', 2.69, 3.7); row(f'{side} iliolumbar artery, start beyond the division', back('iliolumbar'), '9.6', 'pd-cta'); row(f'{side} iliolumbar artery, length to its division', N('iliolumbar').place(N('lumbar').p[0]), '12.5; 12.2 (standard deviation 5.5); here it divides behind the inner edge of psoas (gray), which lies farther off', 'il-meta, il-cadaver')
    row(f'{side} lateral sacral artery, width', N('lateral sacral').wide(N('lateral sacral').free()), '2.68 (2.32 to 3.18)', 'pd-cta', 2.32, 3.18); row(f'{side} lateral sacral artery, start beyond the division', back('lateral sacral'), '11.9', 'pd-cta')
    row(f'{side} superior gluteal artery, width', po.wide(max(back('iliolumbar'), back('lateral sacral')) + 5, 35), '6.17; 6.27', 'pd-cta, sg-cta', 5.5, 6.9); row(f'{side} superior gluteal artery, length to its division, from the fork of the internal iliac artery', back('superficial'), '54.9 (49.6 to 63.3); where it was measured from is not said', 'sg-cta', 49.6, 63.3); row(f'{side} superior gluteal artery, length to its division, from the last branch before it', back('superficial') - max(back('iliolumbar'), back('lateral sacral')), 'as above', 'sg-cta')
    row(f'{side} obturator artery, width', N('obturator').wide(N('obturator').free()), '3.34 (men 3.68)', 'ob-cta', 2.9, 4.0); row(f'{side} obturator artery, start beyond the division', front('obturator'), '19.2', 'ob-cta'); row(f'{side} obturator artery, length to its division', N('obturator').place(N('obturator back').p[0]), 'front branch at 98.5, back branch at 97.7; 82.46 to 118.65', 'ob-cta', 82.46, 118.65)
    row(f'{side} obturator artery, front branch, width', N('obturator').wide(N('obturator').place(N('obturator back').p[0]) + 4), '2.46', 'ob-cta', 2.0, 2.9); row(f'{side} obturator artery, back branch, width', N('obturator back').wide(N('obturator back').free()), '2.19', 'ob-cta', 1.7, 2.6)
    ig = I.place(N('pudendal').p[0]); row(f'{side} inferior gluteal artery, width', I.wide(ig + 5, ig + 9), '4.69 (4.13 to 5.45)', 'ig-cta', 4.13, 5.45); row(f'{side} inferior gluteal artery, start beyond the division', ig - fork, '38.2', 'ig-cta'); row(f'{side} inferior gluteal artery, length to the fork of its end branches', I.place(N('lower inner').p[0]) - ig, '68.5 (54.3 to 86.1)', 'ig-cta', 54.3, 86.1)
    pu = N('pudendal'); rl, pe = (pu.place(N(n).p[0]) for n in ('rectal lower', 'perineal')); row(f'{side} internal pudendal artery, width at its start', pu.wide(pu.free()), '2.4', 'ip-cta', 2.0, 2.8); row(f'{side} internal pudendal artery, width past its first branch', pu.wide(rl + 7), '1.9', 'ip-cta', 1.6, 2.2); row(f'{side} internal pudendal artery, width near its end', pu.wide(pe + 12), '1.5', 'ip-cta', 1.2, 1.8); row(f'{side} internal pudendal artery, length', pu.L, '111.2 left, 120.1 right', 'ip-cta', 95, 130)
    row(f'{side} inferior rectal artery, width', N('rectal lower').wide(N('rectal lower').free()), '1.5 (0.7 to 2.6), measured on the first branch of the internal pudendal artery to the skin, which leaves it at the same place and runs through the same fat; none found for the inferior rectal artery itself', 'ra-first', .7, 2.6); row(f'{side} perineal artery, width', N('perineal').wide(N('perineal').free()), 'none found for men; 0.5 inside in women', 'pe-women')
    row(f'{side} umbilical artery, width', N('umbilical').wide(N('umbilical').free()), 'none found; chosen with the branching law', 'murray'); row(f'{side} umbilical artery, start beyond the division', front('umbilical'), '7.2 (1.0 to 22.0)', 'sv-dsa', 1, 22); row(f'{side} superior vesical arteries, width', N('bladder upper back').wide(N('bladder upper back').free()), 'none found; chosen with the branching law', 'murray')
    row(f'{side} inferior vesical artery, width', N('bladder lower').wide(N('bladder lower').free()), 'none found; the prostatic artery is 1.5', 'pr-meta, murray'); row(f'{side} middle rectal artery, width', N('rectal middle').wide(N('rectal middle').free()), '1.7; 0.5 to 3.5', 'mr-cadaver, mr-review', .5, 3.5); row(f'{side} middle rectal artery, length', N('rectal middle').L, 'about 70 on average, from whichever vessel it came (most often the internal pudendal artery); here it comes from the front division and goes the short way', 'mr-cadaver')
    mc = N('medial circumflex'); sc = mc.place(N('superficial circumflex').p[0]); row(f'{side} medial circumflex femoral artery, width', mc.wide(8, 20), 'none found; chosen with the branching law', 'murray'); row(f'{side} medial circumflex femoral artery, deep branch, width', mc.wide(sc + 4), '1.6 to 1.8 inside', 'mc-deep', 1.4, 2.0)
row('median sacral artery, width 20 below the fork of the aorta', M.wide(M.s[np.abs(M.p[:, 2] - 928).argmin()]), '1.98 (standard deviation 0.12)', 'ms-cadaver', 1.86, 2.1)

# ---------------------------------------------------------------- how smooth
S = OUT['course'] = {}
for k, x in V.items():
    lo = x.free() + 1 if k != 'left: external' else 16; n = [i for i in range(2, len(x.p) - 2) if x.s[i] > lo and x.alone[i - 2:i + 3].all()]
    if len(n) < 3: continue
    R = [];
    for i in n: a, b, c = x.p[i - 2], x.p[i], x.p[i + 2]; ar = np.linalg.norm(np.cross(b - a, c - a)) / 2; R.append(np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(c - a) / max(4 * ar, 1e-9) / x.r[i])
    free = x.p[x.s > lo]; i = int(np.argmin(R)); ok = x.seen & (x.s > lo); grow = np.diff(x.r)[ok[1:] & ok[:-1]]; S[k] = dict(length=rnd(x.L, 1), width_first=rnd(x.wide(lo)), width_last=rnd(2 * x.r[-3]), tightest_bend_in_half_widths=rnd(R[i], 1), there=rnd(x.p[n[i]], 0), most_turn_over_10_mm=turn(free, 10), length_of_its_free_course_over_the_straight_way=rnd(G.arc(free)[-1] / np.linalg.norm(free[-1] - free[0]), 3), largest_widening_downstream=rnd(2 * max(0, grow.max()) if len(grow) else 0))
    must(R[i] > (3 if k != 'right: external' else 2), f'{k}: kink, {R[i]:.1f} half-widths')      # (the fork of the aorta is as sharp as the source has it)
    must(S[k]['length_of_its_free_course_over_the_straight_way'] > 1.01 or x.L - lo < 15, f'{k}: straight as a needle')

# ---------------------------------------------------------------- free ends
FEEDS = {'internal|superficial|superficial outer|superficial lower|lower outer|lower inner|coccygeal|superficial circumflex': 'gluteus maximus', 'posterior|deep upper': 'gluteus (medius|minimus)', 'pudendal': 'cavernosum', 'perineal': 'spongiosum', 'rectal lower|rectal lower back': 'sphincter', 'rectal lower front': 'puborectalis', 'obturator|obturator back': 'obturator externus',
         'umbilical|bladder upper back|bladder upper front|bladder base': 'bladder', 'bladder lower': 'prostate', 'rectal middle': 'rectum', 'iliolumbar': 'iliacus', 'lumbar': 'psoas', 'lateral sacral': 'sacrum|coccygeus', 'sacral [1-4]': 'sacral-spinal', 'median sacral': 'sacrum', 'medial circumflex': 'femur'}
E = OUT['free_ends'] = {}
for k, x in V.items():
    if x.name == 'external': continue
    what = next(b for a, b in FEEDS.items() if re.fullmatch(a, x.name)); part = LINES[k]['parts'][-1][1]; v, f = GLB[part][:2]; line = np.array(LINES[k]['p']); a = G.arc(line); at = lambda u: np.array([np.interp(a[-1] - u, a, line[:, c]) for c in range(3)]); wide = []
    for u in (.25, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6): L = [o for o in B.loops(v, f, at(u), unit(at(u - .2) - at(u + .2))) if np.linalg.norm(o[1] - at(u)) < 1.5]; wide.append((u, 2 * (max(o[0] for o in L) / np.pi) ** .5 if L else np.nan))
    wide = np.array(wide); wide = wide[wide[:, 0] <= .5 * a[-1]]; full = wide[-1, 1]; near = v[np.linalg.norm(v - line[-1], axis=1) < 5]; s = np.sort((line[-1] - near[cKDTree(line).query(near)[0] < 2]) @ unit(at(0) - at(1))); s = s[s < min(4.5, .3 * a[-1]) - .05]; w = min((o for o in W.values() if re.search(what, o.name.lower()) and np.linalg.norm(np.clip(line[-1], o.lo, o.hi) - line[-1]) < 6), key=lambda o: o.F(line[-1:], reach=16.)[0][0])
    E[k] = dict(end=rnd(line[-1], 1), nearest_of_what_it_goes_to=w.name, from_its_surface=rnd(dist(w.key, line[-1])[0][0], 1), width_before=rnd(full), narrows_over_the_last=rnd(wide[wide[:, 1] < .93 * full][:, 0].max(initial=0), 1), width_half_a_mm_from_the_tip=rnd(wide[1, 1]), rings_that_close_it=int((np.diff(s) > .15).sum()), most_turn_over_3_mm_in_its_last_8=turn(line[a > a[-1] - 8], 3))
    must(E[k]['most_turn_over_3_mm_in_its_last_8'] < 35, f'{k}: its end is a hook: {E[k]}')
    must(E[k]['from_its_surface'] < 2.5, f'{k} ends in empty space: {E[k]}')

# ---------------------------------------------------------------- places each vessel must pass
Q = OUT['passages'] = {}
AROUND = 'angle round the middle of the muscle, cut at the same distance from the midline: 180 in front of it, 90 above, 0 (or 360) behind, 270 below'
def around(key, p):
    c = [next(iter(B.loops(W[key].v, W[key].f, np.array([x[0], 0, 0]), np.array([1., 0, 0]))), None) for x in p]; t = np.unwrap([np.arctan2(x[2] - o[1][2], x[1] - o[1][1]) for x, o in zip(p, c) if o]); t = np.degrees(t); return t + 360 * (t[0] < 0)
def ray(key, p, d): return G.rays(W[key].v, W[key].f, np.array(p), np.repeat(np.array([d], float), len(p), 0))[1]
def rel(key, p, r=0.):
    """gap between a vessel's wall and a shape at a point, and on which side that shape lies"""
    d, g = dist(key, p); n = -g[0]; w = max(range(3), key=lambda k: abs(n[k])); names = (('right', 'left'), ('front', 'back'), ('below', 'above')); return float(d[0] - r), names[w][int(n[w] > 0)], n
def widest_way(p, h=.7, pad=6.):
    """half-width of the widest vessel that could go from one end of a course to the other, within `pad` of it, without touching a bone or muscle, and where that way is tightest: the way through a grid of points whose narrowest place is widest"""
    lo = p.min(0) - pad; n = np.ceil((p.max(0) + pad - lo) / h).astype(int) + 1; g = lo + h * np.stack(np.meshgrid(*map(np.arange, n), indexing='ij'), -1).reshape(-1, 3); m = cKDTree(p).query(g)[0] < pad; d = np.where(m, 9., -99.); q = g[m]
    for w in W.values():
        if w.kind in ('bone', 'muscle') and (w.lo < g.max(0)).all() and (w.hi > lo).all(): d[m] = np.minimum(d[m], w.F(q, reach=16.)[0])
    i = np.arange(len(g)).reshape(n); a, b = np.concatenate([i[:-1].ravel(), i[:, :-1].ravel(), i[:, :, :-1].ravel()]), np.concatenate([i[1:].ravel(), i[:, 1:].ravel(), i[:, :, 1:].ravel()]); t = minimum_spanning_tree(coo_matrix((200 - np.minimum(d[a], d[b]), (a, b)), shape=(len(g),) * 2))
    s, e = (int(np.linalg.norm(g - x, axis=1).argmin()) for x in (p[0], p[-1])); pre = breadth_first_order(t, s, directed=False)[1]; way = [e]
    while way[-1] != s: way.append(int(pre[way[-1]]))
    k = way[d[way].argmin()]; return dict(half_width=rnd(d[k], 1), tightest_at=rnd(g[k], 0))
for side in SIDES:
    I = IDS[side]; m = 1 if side == 'left' else -1; N = lambda n: vessel(side, n); q = Q[side] = {}
    x = N('external'); s = (x.p[:, 2] > 815) & (x.p[:, 2] < 900); d, g = dist(I['vein'], x.p[s]); d = d - x.r[s]; j = int(d.argmin())
    q['external iliac artery beside its vein'] = dict(smallest_gap=rnd(d[j]), at=rnd(x.p[s][j], 0), vein_lies=rel(I['vein'], x.p[s][j])[1]); must(d[j] > 0, f'{side} external iliac artery in its vein')
    x = N('iliolumbar'); p = np.array([x.at(u) for u in np.arange(x.free() + 1, 47, .5)]); a, b = ({w: rnd(min(h), 1) if (h := [d for k in keys for d in ray(f'nerves:{side}-{k}', p, y) if d < 30]) else None for w, y in (('behind_it', (0, 1, 0)), ('in_front_of_it', (0, -1, 0)))} for keys in (('obturator-nerve', 'lumbar-plexus'), ('sacral-plexus',)))      # (the first stretch of the nerve belongs to the plexus)
    q['iliolumbar artery against the obturator nerve and the lumbosacral trunk'] = dict(nerve_from_its_middle=a, trunk_from_its_middle=b, published='in front of the nerve in 70 of 100, of the trunk in 30 (il-cadaver)'); must(all(o['behind_it'] and not o['in_front_of_it'] for o in (a, b)), f'{side} iliolumbar: {a} {b}')
    x = N('posterior'); up = ray(I['hip'], x.p, (0, 0, 1)) - x.r; n = np.nonzero((x.s > 24) & (x.s < 62) & (up < 10))[0]; g = dist(I['piriformis'], x.p[n])[0] - x.r[n]; y = N('superficial'); over = around(I['piriformis'], np.vstack([x.p[(x.s > 24) & (x.s < x.place(y.p[0]))], y.p[y.p[:, 1] < -20]]))
    q['superior gluteal artery through the greater sciatic opening, above piriformis'] = dict(under_the_edge_of_the_hip_bone_from=rnd(x.p[n[0]], 0), to=rnd(x.p[n[-1]], 0), bone_straight_above_it_by=rnd([up[n].min(), up[n].max()]), way_round_piriformis=AROUND, angles=rnd([over[0], over[-1]], 0), gap_to_piriformis=rnd([g.min(), g.max()]), half_width_of_the_artery=rnd(x.wide(40, 50) / 2, 1), widest_free_way_between_bone_and_muscles=widest_way(x.p[(x.s > 25) & (x.s < 73)])); must(len(n) > 4 and over[0] > 110 and over[-1] < 60 and over.min() > -30 and up[n].min() > 0, f'{side} superior gluteal passage')
    for n, what in (('internal', 'inferior gluteal artery'), ('pudendal', 'internal pudendal artery')):
        x = N(n); s = x.s > (x.s[-1] * .5 if n == 'internal' else 8); d = dist(I['piriformis'], x.p)[0] - x.r; s &= x.p[:, 2] > 812; i = int(np.where(s, d, 99).argmin()); a, b, c = rel(I['piriformis'], x.p[i], x.r[i]), rel(I['hip'], x.p[i], x.r[i]), rel(I['coccygeus'], x.p[i], x.r[i])
        under = around(I['piriformis'], x.p[(x.s > (x.s[-1] * .35 if n == 'internal' else 3)) & (x.p[:, 2] > 812)])
        q[f'{what} out below piriformis'] = dict(way_round_piriformis=AROUND, angles=rnd([under[0], under[-1]], 0), nearest_at=rnd(x.p[i], 0), gap_to_piriformis=rnd(a[0]), piriformis_lies=a[1], gap_to_the_hip_bone=rnd(b[0]), gap_to_coccygeus=rnd(c[0]), coccygeus_lies=c[1]); must(a[2][2] > .3 and under[0] > 150 and under[-1] > 230 and under.max() < 400, f'{side} {what} is not below piriformis')
    v = W[I['hip']].v; k = v[(v[:, 1] > -48) & (v[:, 2] > 798) & (v[:, 2] < 850)]; tip = k[np.abs(k[:, 0]).argmin()]; x = N('pudendal'); i = int(np.linalg.norm(x.p - tip, axis=1).argmin()); d, g = dist(I['hip'], x.p); ner = W[f'nerves:{side}-pudendal-nerve']; nd, ng = dist(ner.key, x.p); lowest = v[v[:, 1] > -90][:, 2].min()
    q['internal pudendal artery round the ischial spine'] = dict(tip_of_the_spine=rnd(tip, 1), at=rnd(x.p[i], 1), gap_to_the_bone=rnd(d[i] - x.r[i]), behind_the_tip_by=rnd(x.p[i, 1] - tip[1], 1), to_the_outer_side_of_the_tip_by=rnd(m * (x.p[i, 0] - tip[0]), 1), nerve_lies_to_the_inner_side_by=rnd(m * ng[i, 0] * nd[i], 1), gap_to_the_nerve=rnd(nd[i] - x.r[i])); must(x.p[i, 1] > tip[1], f'{side} pudendal not behind the spine')
    s = (x.p[:, 2] < 800) & (x.p[:, 2] > 778); o = dist(I['obturator_internus'], x.p)[0]; fan = [(m * np.cos(a) * np.cos(b), np.sin(b), np.sin(a) * np.cos(b)) for a in np.radians((-40, -20, 0, 20, 40)) for b in np.radians((-40, -20, 0, 20, 40))]; hits = np.mean([ray(I['hip'], x.p[s], f) < 40 for f in fan], axis=0)
    q['internal pudendal artery back in and along the inner side of the ischium'] = dict(from_z_to_z=[800, 778], gap_to_the_ischium=rnd([(d[s] - x.r[s]).min(), np.median(d[s] - x.r[s]), (d[s] - x.r[s]).max()], 1), share_of_outward_rays_that_meet_the_bone_within_40=rnd([hits.min(), np.median(hits)]), gap_to_obturator_internus=rnd([(o[s] - x.r[s]).min(), np.median(o[s] - x.r[s]), (o[s] - x.r[s]).max()]), gap_to_the_pudendal_nerve=rnd([(nd[s] - x.r[s]).min(), np.median(nd[s] - x.r[s]), (nd[s] - x.r[s]).max()]), above_the_lower_edge_of_the_ischial_tuberosity=rnd([x.p[s][:, 2].min() - lowest, x.p[s][:, 2].max() - lowest], 0), published='about 40 above the lower margin of the tuberosity (gray)'); must(np.median(hits) > .6 and (d[s] - x.r[s]).max() < 13 and np.median(nd[s] - x.r[s]) < 4, f'{side} pudendal canal')
    x = N('obturator'); ner = W[f'nerves:{side}-obturator-nerve']; ve = W[I['obturator_vein']]; rows = []; div = x.place(N('obturator back').p[0])
    for y in (-75, -80, -85, -90, -95):
        c = G.at(x.p, 1, y); level = lambda w: [o for o in B.loops(w.v, w.f, c, np.array([0, 1., 0])) if np.linalg.norm(o[1] - c) < 25]; a, b = level(ner), level(ve); rows.append((y, c[2], max(o[1][2] for o in a) if a else np.nan, min((o[1] for o in b), key=lambda o: np.linalg.norm(o - c))[2] if b else np.nan))
    rows = np.array(rows); d = dist(I['hip'], x.p)[0]; oi = dist(I['obturator_internus'], x.p)[0]; s = (x.s > 22) & (x.s < div - 8); i = int(np.where((x.p[:, 2] < 815) & (x.p[:, 2] > 795), d - x.r, 99).argmin()); can = rel(I['hip'], x.p[i], x.r[i]); lies = ['outer' if m * rel(I['obturator_internus'], x.p[k])[2][0] > 0 else 'inner' for k in (i - 4, i + 4)]; e = N('obturator back')
    q['obturator artery along the side wall, under its nerve'] = dict(y_and_height_of_artery_nerve_vein=rnd(rows, 1), nerve_above_the_artery_by=rnd([np.nanmin(rows[:, 2] - rows[:, 1]), np.nanmax(rows[:, 2] - rows[:, 1])], 1), gap_to_obturator_internus=rnd([(oi - x.r)[s].min(), np.median((oi - x.r)[s]), (oi - x.r)[s].max()])); must(np.nanmin(rows[:, 2] - rows[:, 1]) > 0, f'{side} obturator nerve not above the artery')
    q['obturator artery through the obturator canal'] = dict(nearest_to_the_upper_branch_of_the_pubis_at=rnd(x.p[i], 0), gap_to_the_bone=rnd(can[0]), bone_lies=can[1], side_on_which_obturator_internus_lies_8_mm_before_and_after=lies, gap_to_obturator_internus=rnd(oi[i] - x.r[i]), gap_to_the_nerve=rnd(rel(ner.key, x.p[i], x.r[i])[0]), from_the_midline=rnd(abs(x.p[i, 0] + .65), 1), half_width_of_the_artery=rnd(x.r[i], 1), widest_free_way_between_bone_and_muscles=widest_way(x.p[(x.s > 33) & (x.s < 87)]), published='side wall of the canal 41.4 from the midline (kendir)', ends_outside_the_pelvis={o.name: dict(at=rnd(o.p[-1], 0), gap_to_obturator_externus=rnd(rel(I['obturator_externus'], o.p[-1], o.r[-1])[0])) for o in (x, e)}); must(0 < can[0] < 8 and lies == ['outer', 'inner'] and all(dist(I['obturator_externus'], o.p[-1])[0][0] < 6 for o in (x, e)), f'{side} obturator canal')
    sac = W['FJ3393']; holes = {}
    for n in range(1, 5):
        x = N(f'sacral {n}'); e, t = x.p[-1], unit(x.p[-1] - x.p[-3]); a = unit(np.cross(t, [1., 0, 0])); b = np.cross(t, a); th = np.arange(16) * np.pi / 8; h = G.rays(sac.v, sac.f, np.repeat(e[None], 16, 0), np.cos(th)[:, None] * a + np.sin(th)[:, None] * b)[1]; nn = min(((dist(k, e)[0][0], k) for k in (f'nerves:{side}-sacral-plexus', f'nerves:{side}-sacral-spinal-nerves')))
        holes[f'opening {n}'] = dict(end=rnd(e, 1), sides_with_bone_within_12_mm=f'{int((h < 12).sum())} of 16', gap_to_the_bone=rnd(dist('FJ3393', e)[0][0] - x.r[-1]), gap_to_the_sacral_nerve=rnd(nn[0] - x.r[-1])); must((h < 12).sum() >= 10, f'{side} sacral {n} not in its opening ({(h < 12).sum()} of 16)')
    q['lateral sacral arteries into the front openings of the sacrum'] = holes; bl = W['FJ3149']; H = lambda p: rnd((p[2] - bl.lo[2]) / (bl.hi[2] - bl.lo[2])); wall = lambda n, key: rnd(dist(key, N(n).p[-1])[0][0])
    q['arteries to the bladder and prostate'] = dict(bladder_from_z_to_z=rnd([bl.lo[2], bl.hi[2]], 0), ends={n: dict(at=rnd(N(n).p[-1], 0), from_the_wall=wall(n, 'FJ3149'), height_on_the_bladder=H(N(n).p[-1]), wall_faces_up_there_by=rnd(dist('FJ3149', N(n).p[-1])[1][0, 2])) for n in ('umbilical', 'bladder upper back', 'bladder upper front', 'bladder base')}, end_of_the_lower_one_from_the_prostate=wall('bladder lower', 'FJ3139'), least_distance_of_the_lower_one_from_the_bladder=rnd((dist('FJ3149', N('bladder lower').p)[0] - N('bladder lower').r).min()))
    for n in ('umbilical', 'bladder upper back', 'bladder upper front', 'bladder base'): must(abs(wall(n, 'FJ3149')) < 1.5, f'{side} {n} does not end on the bladder'); must(n == 'bladder base' or dist('FJ3149', N(n).p[-1])[1][0, 2] > .7, f'{side} {n} does not end on the top of the bladder')
    must(abs(wall('bladder lower', 'FJ3139')) < 1.5, f'{side} lower bladder artery does not reach the prostate'); mr = N('rectal middle'); q['middle rectal artery'] = dict(end=rnd(mr.p[-1], 0), from_the_wall_of_the_rectum=wall('rectal middle', 'FJ2571'), above_the_lower_end_of_the_rectum=rnd(mr.p[-1, 2] - W['FJ2571'].lo[2], 0), published='enters the rectum about 60 above the anus (mr-cadaver)'); must(abs(wall('rectal middle', 'FJ2571')) < 1.5, f'{side} middle rectal end')
    x = N('medial circumflex'); fe = W[I['femur']]; a, b = dist(I['pectineus'], x.p)[0] - x.r, np.minimum(dist(I['psoas'], x.p)[0], dist(I['iliacus'], x.p)[0]) - x.r; i = int(np.where((x.s > 10) & (x.s < 60), a + b, 99).argmin()); ex = dist(I['obturator_externus'], x.p); j = int(np.where(x.p[:, 2] > 772, ex[0], 99).argmin())
    def side_of_femur(p):                                            # looking forward and back from each place: where is the bone?
        a, b = ray(I['femur'], p, (0, -1, 0)) < 60, ray(I['femur'], p, (0, 1, 0)) < 60; a, b = (a & ~b).sum(), (b & ~a).sum(); return 'behind it' if a > b else 'in front of it'
    f, _ = B.follow(W[I['circ_named']].v, W[I['circ_named']].f, (m * 78, -118, 774), (.2 * m, 1, -.3)); g = W[I['circ_calcaneal']]; l, _ = B.follow(g.v, g.f, (m * 84, -107, 769), (.6 * m, .8, -.2)); l = l[np.abs(l[:, 0]) < 125]
    q['medial circumflex femoral artery'] = dict(between_pectineus_and_iliopsoas_at=rnd(x.p[i], 0), gap_to_pectineus=rnd(a[i]), gap_to_iliopsoas=rnd(b[i]), passes_obturator_externus_at=rnd(x.p[j], 0), that_muscle_lies=rel(I['obturator_externus'], x.p[j])[1], gap_to_it=rnd(ex[0][j] - x.r[j]), end=rnd(x.p[-1], 0), end_from_the_neck_of_the_femur=rnd(dist(I['femur'], x.p[-1])[0][0]), nearest_to_the_femur=rnd((dist(I['femur'], x.p)[0] - x.r).min()), runs_past_the_femur=side_of_femur(x.p)); must(side_of_femur(x.p) == 'behind it', f'{side} circumflex on the wrong side')
    q['which circumflex the source\'s two shapes really are'] = {I['circ_named'] + ', named lateral circumflex femoral artery': dict(runs_past_the_femur=side_of_femur(f), from_=rnd(f[0], 0), to=rnd(f[-1], 0)), I['circ_calcaneal'] + ', named set of calcaneal branches of posterior tibial artery': dict(runs_past_the_femur=side_of_femur(l), from_=rnd(l[0], 0), to=rnd(l[-1], 0))}
s = M.p[:, 2] < 905; d = dist('FJ3393', M.p)[0] - M.r; Q['median sacral artery in the midline'] = dict(midline_x=-.65, largest_distance_from_it_below_z_905=rnd(np.abs(M.p[s, 0] + .65).max()), mean=rnd(np.abs(M.p[s, 0] + .65).mean()), gap_to_the_sacrum=rnd([d[M.p[:, 2] < 885].min(), np.median(d[M.p[:, 2] < 885]), d[M.p[:, 2] < 885].max()]), end=rnd(M.p[-1], 0)); z = (M.p[:, 2] < 948) & (M.p[:, 2] > 915); d = dist('FJ3465', M.p[z])[0] - M.r[z]; Q['median sacral artery behind the left common iliac vein'] = dict(smallest_gap=rnd(d.min()), at=rnd(M.p[z][d.argmin()], 0), vein_lies=rel('FJ3465', M.p[z][d.argmin()])[1]); must(d.min() > 0 and rel('FJ3465', M.p[z][d.argmin()])[1] == 'front', 'median sacral artery and the vein'); must(np.abs(M.p[s, 0] + .65).max() < 2, 'median sacral artery off the midline')

# ---------------------------------------------------------------- bone, and every overlap
deep = []
for k, (v, f, _) in GLB.items():
    q = np.vstack([v, v[f].mean(1)])
    for w in W.values():
        if w.kind == 'bone' and (w.lo < q.max(0)).all() and (w.hi > q.min(0)).all(): d = dist(w.key, q)[0]; i = int(d.argmin()); deep.append(dict(part=k, bone=w.name, deepest=rnd(max(0, -d[i])), at=rnd(q[i], 1)))
deep.sort(key=lambda o: -o['deepest']); OUT['bone'] = dict(deepest_point_inside_bone=deep[0]['deepest'], worst=deep[:6]); must(deep[0]['deepest'] < .15, f"inside bone: {deep[0]}")

WHY = [('obturator externus', 'obturator', 'meant: it feeds this muscle and ends in it'), ('sphincter|puborectalis', 'rectal lower', 'meant: it feeds this muscle and ends in it'), ('sacrotuberous', 'coccygeal', 'meant: this branch pierces the ligament (gray)'), ('spongiosum', 'perineal', 'meant: it ends at the wall of this body'), ('gluteus (medius|minimus)', 'posterior|deep upper', 'meant: it runs between these two muscles, feeds them and ends in them'),
       ('gluteus maximus', 'superficial|lower|coccygeal', 'meant: it feeds this muscle and ends in it'), ('iliacus', 'iliolumbar', 'meant: it feeds this muscle and ends in it'), ('psoas', 'lumbar', 'meant: it feeds this muscle and ends in it'), ('(femoral|perforating).*arter|aorta', 'external|median|circumflex', 'meant: the join'),
       ('lumbar artery', 'external', 'meant: the lumbar arteries of the source begin inside the end of the aorta'), ('epigastric artery', 'external', 'meant: it begins in the wall of this artery'),
       ('gluteus', 'superficial', 'the gluteal muscles touch each other, and the vessel runs between them'), ('sacrotuberous', 'internal', 'it leaves the pelvis over the edge of this ligament'), ('obturator-membrane', '.', 'it leaves the canal at the edge of this membrane'), ('hip-joint-capsule|(ilio|pubo|ischio)femoral-ligament', 'circumflex', 'its end lies on the capsule of the hip joint'), ('piriformis', 'posterior', 'piriformis fills the opening almost up to the bone: the widest way between them is under 3 mm, the artery 5 to 6'), ('piriformis', '.', 'the muscle lies against its neighbors here'),
       ('obturator internus', 'circumflex', 'its end runs between the tendon of this muscle and the femur'), ('obturator internus', '.', 'it runs on the inner face of this muscle, under its fascia'), ('sacral-plexus', 'posterior|deep upper', 'the gap between the nerve cords is narrower than the artery that passes it'), ('sacral-plexus|sacral-spinal', '.', 'it runs beside these nerves, into the same openings'),
       ('superior gluteal vein', '.', 'this vein of the source crosses the way out instead of leaving with the artery'), ('lymph', '.', 'these nodes were placed along the source\'s own artery and its stub'), ('colon|taenia|appendix', '.', 'the sigmoid colon of the source overlaps its own iliac vessels here'), ('rectum', '.', 'the rectum of the source lies against the sacrum here'),
       ('ureter|deferent', 'external', 'the shapes of the source overlap each other here'), ('vein', '.', 'the vein beside it touches it'), ('sympathetic', '.', 'it crosses this nerve on the sacrum'), ('pudendal-nerve', '.', 'it runs beside this nerve'), ('pectineus|psoas', 'circumflex', 'it passes through the narrow gap between these two muscles')]
lap, mine = {}, set(GLB)
def press(name, side, p, r, skip=(), only=None):
    for w in W.values():
        if w.key in GONE or w.kind == 'none' or w.key in skip or (only and not re.search(only, w.name)) or (w.lo > p.max(0) + 6).any() or (w.hi < p.min(0) - 6).any(): continue
        d = r - w.F(p, reach=16.)[0]; i = int(d.argmax())
        if d[i] > .5: yield w, float(d[i]), p[i], float(np.gradient(G.arc(p))[d > 2 * r].sum())
for k, x in V.items():
    s = x.s > x.free() - 2 if x.parent else np.ones(len(x.p), bool)
    for w, d, at, whole in press(x.name, x.side, x.p[s], x.r[s]):
        key = (k, w.name.replace('Left ', '').replace('Right ', '').lower())
        if d > lap.get(key, dict(depth=0))['depth']: why = next((y for a, b, y in WHY if re.search(a, w.name.lower()) and re.search(b, x.name)), 'touches it in passing'); lap[key] = dict(vessel=k, neighbour=w.name, kind=w.kind, depth=rnd(d), at=rnd(at, 0), why=why, **(dict(wholly_inside_over=rnd(whole, 0)) if whole > 1 else {}))
rows = sorted(lap.values(), key=lambda o: -o['depth']); old = {}
for side in SIDES:                                                   # what the source's own common iliac and external iliac arteries overlap already, each by itself
    I = IDS[side]; m = side == 'left'
    for n, a, t in (('common', (5.4, -125.4, 961.5) if m else (5.1, -125.3, 961.3), (.3, .3, -1) if m else (-.5, .2, -.9)), ('external', (32.6, -94.4, 903.7) if m else (-34.8, -106.6, 905.4), (.4, .4, -.8) if m else (-.4, .5, -.7))):
        c, r = B.follow(W[I[n]].v, W[I[n]].f, a, t)
        for w, d, *_ in press(n, side, c, r): old[n, side, w.name] = max(old.get((n, side, w.name), 0), rnd(d))
for o in rows:
    if o['vessel'].endswith('external'): side = o['vessel'].split(':')[0]; X = V[o['vessel']]; n = 'common' if X.place(o['at']) < X.place(vessel(side, 'internal').p[0]) else 'external'; o['the_source_s_own_' + n + '_iliac_artery_here'] = old.get((n, side, o['neighbour']), 'under .5')
meant = [o for o in rows if o['why'].startswith('meant')]; rest = [o for o in rows if not o['why'].startswith('meant')]; OUT['overlaps_over_half_a_mm'] = dict(how='depth = half-width of the vessel less the distance of its middle from the neighbour\'s surface (inside negative): how far it would have to move to come clear. wholly_inside_over: length of the stretch that lies in the neighbour with its whole width', unavoidable_worst_first=rest, meant=meant)
with np.load(B.HERE + '/reshaped.npz') as z:                         # what mends.py made of shapes of the source: how far any corner lies from the old wall, and how deep the veins lie in bone or disk now and before
    N = OUT['shapes_of_the_source_reshaped'] = {}; open_before = lambda g: int((np.unique(np.sort(np.vstack([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1), axis=0, return_counts=True)[1] != 2).sum())
    for sid in sorted({k.split('|')[0] for k in z.files}):
        o, g = G.mesh(B.ENTRY[sid]); v, f = z[sid + '|v'] * 1000., z[sid + '|f']; e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)[1]; m = ((v > B.LO) & (v < B.HI)).all(1); N[sid] = dict(name=B.ENTRY[sid]['name'], triangles=[len(g), len(f)], volume_mm3=rnd([G.volume(o, g), G.volume(v, f)], 0), open_edges=[open_before(g), int((e != 2).sum())], farthest_from_the_old_wall=rnd(np.abs(B.field(o, g)(v[m], reach=30.)[0]).max(), 1)); must((e != 2).sum() <= open_before(g), f'{sid} is open')
        if W[sid].kind == 'vein': H = [w for w in W.values() if w.kind in ('bone', 'cartilage') and (w.lo < W[sid].hi).all() and (w.hi > W[sid].lo).all()]; N[sid]['deepest_in_bone_or_disk_before_and_now'] = rnd([max(-w.F(p, reach=16.)[0].min() for w in H) for p in (B.as_shown(sid, mends.finer(o, g)[0]), W[sid].v)], 1)
own = []
for side in SIDES + ('middle',):                                     # branches of one tree against each other
    K = [x for x in V.values() if x.side == side]
    for i, x in enumerate(K):
        for y in K[i + 1:]:
            if x.parent == y.key or y.parent == x.key: a, b = (x, y) if x.parent == y.key else (y, x); s = a.s > a.free() + 6; x1, y1 = a, b
            else: s = x.s > x.free(); x1, y1 = x, y
            if not s.any(): continue
            d, j = cKDTree(y1.p).query(x1.p[s]); g = d - x1.r[s] - y1.r[j]; g = np.where((y1.s[j] > (y1.free() if y1.parent else 0)), g, 9); c = int(g.argmin())
            if g[c] < 0: own.append(dict(one=x1.key, other=y1.key, depth=rnd(-g[c]), at=rnd(x1.p[s][c], 0)))
OUT['branches_that_touch_each_other'] = sorted(own, key=lambda o: -o['depth']); OUT['not_as_it_should_be'] = WRONG
json.dump(dict(piece='pelvis-vessels', measured='2026-12-27', units='mm and degrees', tested_against='all that the page draws near the pelvis: the source, nerves, nerve-net, organs, muscles and, as they stood when this was written, ' + ', '.join(B.LATE), **OUT), open(B.HERE + '/measure.json', 'w'), indent=1, default=lambda x: x.item(), allow_nan=False)

if __name__ == '__main__':
    print('triangles', total, {k: m['triangles'] for k, m in mesh.items()}); print('crossing faces', {k: (m['crossing_faces'], m['crossing_at']) for k, m in mesh.items() if m['crossing_faces']})
    for k, x in J.items(): print(' ', k, x)
    for k, x in T.items(): print(f"  {k:70s}{x['here']:8.2f}   {x['published']}{'' if x.get('within', True) else '   OUT OF RANGE'}")
    print('bends', sorted(((x['tightest_bend_in_half_widths'], k, x['there']) for k, x in S.items()))[:8]); print('widening', sorted(((x['largest_widening_downstream'], k) for k, x in S.items()), reverse=True)[:6])
    for side, q in Q.items(): print(side); [print('   ', k, x) for k, x in q.items()]
    print('bone', OUT['bone']); [print('  ', o['depth'], o['vessel'], '|', o['neighbour'], o['at'], '|', o['why'], [y for k, y in o.items() if 'source_s_own' in k], o.get('wholly_inside_over', '')) for o in rest]; print('meant', [(o['depth'], o['vessel'], o['neighbour']) for o in meant]); print('own', OUT['branches_that_touch_each_other']); print('WRONG', *WRONG, sep='\n  ')
