"""Checks the finished organs.glb against the body it stands in and writes measure.json. From the project root, after build.py (about 6 minutes):

    python3 models/body/organs/measure.py

Everything is measured on the triangles in organs.glb, not on the fields they were made from; only the middle lines and the places of the nodes come from
tmp/lymph.json. Lengths are in mm, volumes in ml unless a name says otherwise.
"""
import hashlib, json, os, re, struct, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import build as B
from build import Grid, S, fill, solid, dist, body, arc, along
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
T0 = time.time(); say = lambda *a: print(f'[{time.time() - T0:6.1f}s]', *a, flush=True); r1 = lambda x, n=1: round(float(x), n)
GLB = f'{B.HERE}/organs.glb'; raw = open(GLB, 'rb').read(); JS = json.loads(raw[20:20 + struct.unpack('<I', raw[12:16])[0]])
M = {n['name']: B.glb_meshes(GLB, [n['mesh']]) for n in JS['nodes']}; EXTRA = {n['name']: n.get('extras', {}) for n in JS['nodes']}; L = json.load(open(f'{B.TMP}/lymph.json')); out = {}
TUBES = 'vein|artery|aorta|vena cava|trunk'; ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth']
deep = lambda g, m: ndi.distance_transform_edt(m).astype(np.float32) * g.h      # how deep each voxel lies inside a shape


def samples(v, f, step=2.5):
    """Points spread over a surface, about `step` mm apart."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; n = np.maximum(1, np.ceil(np.sqrt(np.linalg.norm(np.cross(b - a, c - a), axis=1)) / step)).astype(int); P = [v]
    for k in np.unique(n):
        i = n == k; u = np.array([(p + 1 / 3, q + 1 / 3) for p in range(k) for q in range(k - p)]) / k; P.append((a[i, None] + u[None, :, :1] * (b - a)[i, None] + u[None, :, 1:] * (c - a)[i, None]).reshape(-1, 3))
    return np.concatenate(P)


def other(path):
    """The meshes of another piece of this body, by name, if it is there."""
    if not os.path.exists(path): return {}
    r = open(path, 'rb').read(); js = json.loads(r[20:20 + struct.unpack('<I', r[12:16])[0]]); return {n['name']: B.glb_meshes(path, [n['mesh']]) for n in js['nodes'] if 'mesh' in n}
def near(meshes, lo, hi): return {n: q for n, q in meshes.items() if np.all(q[0].max(0) > lo) and np.all(q[0].min(0) < hi)}
muscles, nerves = other(B.MUSCLES), other(B.NERVES)


# ---------------------------------------------------------------- the file itself
kinds = {}
for n, (v, f) in M.items():
    q = B.sound(v, f); q['kind'] = EXTRA[n].get('kind'); assert EXTRA[n].get('part') == n; kinds[n] = q
sums = lambda kind: sum(q['triangles'] for q in kinds.values() if q['kind'] == kind)
out['file'] = {'parts': len(M), 'triangles': sum(q['triangles'] for q in kinds.values()), 'triangles_lungs': sums('lung'), 'triangles_glands': sums('gland'), 'triangles_lymph': sums('lymph'), 'limits_set': {'lungs': 16000, 'glands': 6000, 'lymph': 24000}, 'lymph_limit_raised_to': 64000,
               'open_or_shared_edges': sum(q['edges_not_shared_by_two'] for q in kinds.values()), 'edges_run_twice_one_way': sum(q['edges_run_twice_one_way'] for q in kinds.values()),
               'edges_where_faces_fold_back': sum(q['folded_edges'] for q in kinds.values()), 'smallest_triangle_mm2': min(q['smallest_triangle_mm2'] for q in kinds.values()), 'faces_point_outward': all(q['volume_ml'] > 0 for q in kinds.values()),
               'transforms_in_file': any(k in n for n in JS['nodes'] for k in ('matrix', 'translation', 'rotation', 'scale')), 'compressed_or_textured': bool(JS.get('extensionsRequired') or JS.get('textures')), 'parts_in_detail': kinds}
sha = lambda p: hashlib.sha1(open(p, 'rb').read()).hexdigest(); made = json.load(open(f'{B.TMP}/neighbours.json')); out['neighbouring_pieces'] = {(n := os.path.basename(p)): {'sha1': sha(p), 'stages_built_against_this_very_file': [s for s in ('chest', 'glands', 'lymph') if made[s][n] == sha(p)]} for p in (B.NERVES, B.MUSCLES)}
say('file', {k: v for k, v in out['file'].items() if k != 'parts_in_detail'}, out['neighbouring_pieces'])

# ---------------------------------------------------------------- lungs
lobes = {n: M[n] for n, q in kinds.items() if q['kind'] == 'lung'}; g = Grid((-142, -218, 1070), (146, 8, 1388), 0.8); lab = np.zeros(g.dim, np.int8); names = list(lobes); twice = 0
for k, n in enumerate(names, 1): m = solid(g, *lobes[n], skin=False); twice += int((m & (lab > 0)).sum()); lab[m] = k
inner = {s: deep(g, np.isin(lab, [k for k, n in enumerate(names, 1) if n.startswith(s)])) for s in ('left', 'right')}; both = np.maximum(inner['left'], inner['right']); P = {n: samples(*lobes[n]) for n in names}; allp = np.concatenate(list(P.values()))
vol = {n: kinds[n]['volume_ml'] for n in names}; side = {s: sum(v for n, v in vol.items() if n.startswith(s)) for s in ('left', 'right')}; tot = sum(side.values())
lung = {'volume_ml': {**vol, 'left lung': r1(side['left']), 'right lung': r1(side['right']), 'both': r1(tot)}, 'share_of_both_percent': {n: r1(100 * v / tot) for n, v in vol.items()},
        'published_men': {'breath out, CT, 5212 = full breath in (Kim 2017)': '3188 +- 839 ml', 'lying, breath out (Yamada 2020)': {'both': '2688 +- 684', 'right': '1461 +- 356', 'left': '1227 +- 334', 'share percent': {'right-upper-lobe': 20.0, 'right-middle-lobe': 10.7, 'right-lower-lobe': 23.8, 'left-upper-lobe': 25.5, 'left-lower-lobe': 20.0}}},
        'breath': 'end of a quiet breath out', 'voxels_in_two_lobes': twice, 'triangles_corners_measured': len(allp)}
lung['standard_deviations_from_Kim_mean'] = r1((tot - 3188.1) / 838.5, 2); say('volumes', lung['volume_ml'])

# the inner face of the rib cage: from the middle of each lung at every height, the first bone or cartilage a level ray meets in every direction; between two ribs a straight line
G1 = Grid((-155, -230, 1060), (160, 16, 1395), 1.0); bone = fill(G1, B.WALL); ang = np.radians(np.arange(360)); rr = np.arange(4, 170, 0.5); over, where = {}, {}
for s in ('left', 'right'):
    m = inner[s] > 0; n = m.sum((0, 1)); ax, ay, az = g.axes(); ok = n > 40; cx, cy = [ndi.gaussian_filter1d(np.interp(az, az[ok], c[ok]), 8) for c in ((m.sum(1) * ax[:, None]).sum(0) / np.maximum(n, 1), (m.sum(0) * ay[:, None]).sum(0) / np.maximum(n, 1))]; z = G1.axes()[2]; cx, cy = np.interp(z, az, cx), np.interp(z, az, cy); R = np.full((360, len(z)), np.nan)
    for k in range(len(z)):
        i = np.round((np.stack([cx[k] + rr[None] * np.sin(ang)[:, None], cy[k] - rr[None] * np.cos(ang)[:, None]], -1) - G1.org[:2]) / G1.h).astype(int); ok = np.all((i >= 0) & (i < np.array(G1.dim[:2])), -1); i = np.where(ok[..., None], i, 0); h = bone[i[..., 0], i[..., 1], k] & ok; R[:, k] = np.where(h.any(1), rr[h.argmax(1)], np.nan)
    for a in range(360):
        k = np.where(~np.isnan(R[a]))[0]
        for u, w in zip(k[:-1], k[1:]):
            if 1 < w - u <= 42: R[a, u:w + 1] = np.interp(np.arange(u, w + 1), [u, w], [R[a, u], R[a, w]])
    q = np.concatenate([P[n] for n in names if n.startswith(s)]); k = np.clip(np.round((q[:, 2] - G1.org[2]) / G1.h).astype(int), 0, G1.dim[2] - 1); d = q[:, :2] - np.stack([cx[k], cy[k]], 1); a = np.round(np.degrees(np.arctan2(d[:, 0], -d[:, 1]))).astype(int) % 360; over[s] = np.hypot(*d.T) - R[a, k]; where[s] = q
o = np.concatenate(list(over.values())); j = ~np.isnan(o); lung['rib_cage'] = {'how': 'level rays from the middle of each lung to the first bone or cartilage, straight between two ribs; points with no rib above and below in that direction (towards the heart, above the first rib) are not judged',
    'points_judged_percent': r1(100 * j.mean()), 'outside_inner_face_percent': r1(100 * (o[j] > 0).mean(), 2), 'outside_by_more_than_1_mm_percent': r1(100 * (o[j] > 1).mean(), 2), 'outside_by_more_than_2_mm_percent': r1(100 * (o[j] > 2).mean(), 2), 'furthest_outside_mm': r1(np.nanmax(o)), 'median_gap_inside_mm': r1(-np.nanmedian(o))}
say('ribs', lung['rib_cage']); far = np.concatenate(list(where.values()))[j][o[j] > 1]; say('outside by more than 1 mm:', len(far), far[:: max(1, len(far) // 8)].round().tolist())
groups = {'ribs, cartilages, breastbone, spine': B.WALL, 'intercostal muscles and wall vessels': B.INNER, 'diaphragm': B.DIAPHRAGM, 'heart without the left atrium': [e for e in B.HEART if 'left atrium' not in e['name']], 'left atrium': S('^(wall|cavity) of left atrium$'), 'great vessels': B.VESSELS, 'windpipe, gullet': B.MIDDLE, 'thymus': B.THYMUS, 'front and middle scalene muscles': B.NECK}; lung['overlap'] = {}; lung['gap'] = {}
hit = lambda c, org: {'deepest_mm': r1(c.max()), 'volume_ml': r1((c > 0).sum() * g.h ** 3 / 1000, 2), **({'deepest_at': (org + g.h * np.array(np.unravel_index(c.argmax(), c.shape))).round().tolist()} if c.max() > 0 else {})}
base = allp[np.concatenate([np.repeat(n.endswith('lower-lobe'), len(P[n])) for n in names])]
for n, es in groups.items():
    m = fill(g, es, skin=False, plug=TUBES if 'vessels' in n else None)
    c = np.minimum(deep(g, m), both); lung['overlap'][n] = hit(c, g.org); c = np.where(m, both, 0)
    if c.max() > 1: a = g.org + g.h * np.array(np.unravel_index(c.argmax(), c.shape)); lung['overlap'][n].update({'its_furthest_point_in_the_lung_mm': r1(c.max()), 'which_lies_at': a.round().tolist(), 'and_from_a_lung_vein_mm': r1(cKDTree(body(S('(superior|inferior) pulmonary vein$'))[0]).query(a)[0])})
    if n == 'left atrium': c = np.minimum(deep(g, m), both); lung['overlap']['of that its auricle (in front of y -103)'] = hit(np.where(g.mesh()[1] < -103, c, 0), g.org); say(lung['overlap']['of that its auricle (in front of y -103)'])
    if n == 'diaphragm': d = g.at(dist(g, m), base); lung['gap']['lower lobes to diaphragm, points within 12 mm'] = {'points_percent': r1(100 * (d < 12).mean()), 'median_mm': r1(np.median(d[d < 12])), 'p95_mm': r1(np.percentile(d[d < 12], 95))}
    say(n, lung['overlap'][n])
known = {e['id'] for es in [*groups.values(), B.ROOTS, *(es for ks in B.trees().values() for es in ks.values())] for e in es}; others = {}      # and every other shape of the body, by how far it reaches into a lung
for e in B.bp3d.CATALOG:
    a, b = (np.array(q) for q in e['bounds']); a, b = np.maximum(np.floor((a - g.org) / g.h).astype(int) - 1, 0), np.minimum(np.ceil((b - g.org) / g.h).astype(int) + 2, g.dim)
    if e['id'] in known or e['name'] == 'Skin' or (b <= a).any() or not both[tuple(map(slice, a, b))].any(): continue
    q = Grid(g.org + g.h * a, g.org + g.h * a, g.h); q.dim = tuple(int(k) for k in b - a); c = np.where(solid(q, *body([e])), both[tuple(map(slice, a, b))], 0)
    if c.max() > 1: others[f"{e['name']} ({e['id']})"] = {'reaches_mm_into_the_lung': r1(c.max()), 'at': (q.org + g.h * np.array(np.unravel_index(c.argmax(), c.shape))).round().tolist()}
lung['other_shapes_more_than_1_mm_inside_the_lungs'] = dict(sorted(others.items(), key=lambda q: -q[1]['reaches_mm_into_the_lung'])); say('other shapes in the lungs', lung['other_shapes_more_than_1_mm_inside_the_lungs'])
for word, piece in (('nerves', nerves), ('muscles', muscles)):      # the two pieces made next door
    c = {n: float(np.where(solid(g, *q, skin=False), both, 0).max()) for n, q in near(piece, g.org, g.org + g.h * np.array(g.dim)).items()}; lung[f'deepest_mm_of_the_{word}_piece_inside_the_lungs'] = {n: r1(d) for n, d in sorted(c.items(), key=lambda q: -q[1]) if d > 1}
say('nerves inside the lungs', lung['deepest_mm_of_the_nerves_piece_inside_the_lungs'])
own = {}      # which lobe do this body's bronchi, arteries and veins lie in; and which branches stick out of the lung more than 2 mm away from its root
root = lambda p: (np.abs(p[:, 0]) <= 45) & (p[:, 2] > 1205) & (p[:, 2] < 1310)      # where bronchus and vessels enter
branches = 0; out_by = ndi.distance_transform_edt(lab == 0).astype(np.float32) * g.h; stray = []; organ = {w: fill(g, S(q)) for w, q in (('liver', '^hepatovenous segment'), ('diaphragm', '^diaphragm$'), ('heart', '^(wall|cavity) of '), ('left subclavian artery', '^left subclavian artery$'))}
for lobe, ks in B.trees().items():
    for kind, es in ks.items():
        for e in es:
            home = 'left-lower-lobe' if e['id'] in B.MISNAMED else lobe; p = body([e])[0]; p = p[np.unique(np.round(p / 2), axis=0, return_index=True)[1]]; i = np.round((p - g.org) / g.h).astype(int); ok = np.all((i >= 0) & (i < np.array(g.dim)), 1); q = np.where(ok, lab[tuple(np.where(ok[:, None], i, 0).T)], 0)
            t = own.setdefault(home, {}).setdefault(kind, np.zeros(4)); t += [(q == names.index(home) + 1).sum(), ((q > 0) & (q != names.index(home) + 1)).sum(), (q == 0).sum(), ((q == 0) & root(p)).sum()]; branches += 1
            d = np.where(ok & ~root(p), g.at(out_by, p), 0); k = d.argmax()
            if d[k] > 2: stray.append((float(d[k]), {'branch': e['name'], 'id': e['id'], 'mm': r1(d[k]), 'at': p[k].round().tolist(), 'inside_the': next((w for w, m in organ.items() if m[tuple(i[k])]), '')}))
share = lambda t: {'in_own_lobe_percent': r1(100 * t[0] / t[:3].sum()), 'in_another_lobe_percent': r1(100 * t[1] / t[:3].sum()), 'outside_the_lungs_percent': r1(100 * t[2] / t[:3].sum()), 'of_those_outside_at_the_root_percent': r1(100 * t[3] / max(t[2], 1)), 'own_of_all_inside_percent': r1(100 * t[0] / (t[0] + t[1]))}
lung['bronchi_and_vessels'] = {n: {k: share(t) for k, t in own[n].items()} for n in names}; lung['bronchi_and_vessels']['all'] = {k: share(sum(own[n][k] for n in names if k in own[n])) for k in ('bronchi', 'arteries', 'veins')}; say('trees', lung['bronchi_and_vessels']['all'])
lung['branches_in_all'] = branches; lung['branches_that_stick_out_by_more_than_2_mm_away_from_the_root'] = [q for _, q in sorted(stray, key=lambda q: -q[0])]; say(len(stray), 'branches stick out', lung['branches_that_stick_out_by_more_than_2_mm_away_from_the_root'][:4])

# the front borders: at each height the point nearest to the midline in the front 35 mm of the cut
xs, ys, zs = g.axes(); lung['front_border_mm_from_the_midline'] = {'published': 'close to the midline from the angle of the breastbone (z 1285 here) to the 4th cartilages (z 1211 to 1236); the left one then swings out, up to 3.5 cm from the edge of the breastbone, and comes back in at the 6th (z 1149 to 1196) as the lingula (Gray, p. 1310; Complete Anatomy)'}
for s, x in (('right', -1), ('left', 1)):
    row = {}
    for z in range(1320, 1160, -10): c = inner[s][:, :, int(round((z - g.org[2]) / g.h))] > 0; j = np.where(c.any(0))[0]; c = c[:, j[0]:j[0] + int(35 / g.h)].any(1); row[z] = r1((xs[c] * x).min())
    lung['front_border_mm_from_the_midline'][s] = row
say('front borders', lung['front_border_mm_from_the_midline'])

# levels: apex, lower border, fissures, against Gray (1918, pp. 1093-1097 and 1309-1311)
ribs = {s: [body(S(f'^{s} {o} rib$'))[0] for o in ORD] for s in ('left', 'right')}; carts = {s: [np.concatenate([body([e])[0] for e in S(f'{o} costal cartilage$') if e['name'].lower().startswith(s)] or [np.zeros((0, 3))]) for o in ORD] for s in ('left', 'right')}
def rib_near(s, p, axis, tol=4):
    """The rib (or its cartilage) nearest in height to p on the line where the coordinate `axis` equals p's."""
    best = (999, '')
    for k in range(12):
        for q, w in ((ribs[s][k], 'rib'), (carts[s][k], 'cartilage')):
            q = q[(np.abs(q[:, axis] - p[axis]) < tol) & (np.linalg.norm(q[:, :2] - p[:2], axis=1) < 45)]
            if len(q): best = min(best, (abs(q[:, 2].mean() - p[2]), f'{ORD[k]} {w}'))
    return best[1]
lung['levels'] = {}
for s, x in (('left', 1), ('right', -1)):
    q = np.concatenate([P[n] for n in names if n.startswith(s)]); top = q[q[:, 2].argmax()]; first = ribs[s][0]; k = first[first[:, 1] < first[:, 1].min() + 4].mean(0); row = {'apex_z': r1(top[2]), 'apex_above_front_end_of_first_rib_cm': r1((top[2] - k[2]) / 10)}
    for w, m, ax in (('mid-clavicular line', (np.abs(q[:, 0] - 76 * x) < 5) & (q[:, 1] < -110), 0), ('mid-axillary line', (np.abs(q[:, 1] + 100) < 5) & (q[:, 0] * x > 70), 1), ('beside the spine', (np.abs(q[:, 0] - 38 * x) < 6) & (q[:, 1] > -60), 0)): p = q[m][q[m][:, 2].argmin()]; row[f'lower border, {w}'] = {'z': r1(p[2]), 'at': rib_near(s, p, ax)}
    lung['levels'][s] = row
def seam(a, b):
    """Points where two lobes face each other."""
    a, b = lab == names.index(a) + 1, lab == names.index(b) + 1; return g.org + g.h * np.argwhere(a & ndi.binary_dilation(b, iterations=2))
tip = {w: body(S(f'^{w} thoracic vertebra$'))[0] for w in ('second', 'third', 'fourth', 'fifth')}; tip = {w: r1(v[v[:, 1].argmax()][2]) for w, v in tip.items()}
for s, up in (('left', 'left-upper-lobe'), ('right', 'right-upper-lobe')):
    q = seam(up, f'{s}-lower-lobe'); hi = q[q[:, 1] > q[:, 1].max() - 6]; hi = hi[hi[:, 2].argmax()]; q = seam('right-middle-lobe', 'right-lower-lobe') if s == 'right' else q; lo = q[(q[:, 1] < q[:, 1].min() + 8)]; lo = lo[lo[:, 2].argmin()]
    lung['levels'][s]['oblique fissure'] = {'behind_z': r1(hi[2]), 'behind_below_apex_cm': r1((lung['levels'][s]['apex_z'] - hi[2]) / 10), 'front_end': lo.round().tolist(), 'front_end_at': rib_near(s, lo, 0)}
q = seam('right-upper-lobe', 'right-middle-lobe'); front = q[q[:, 1] < q[:, 1].min() + 6]; outer = q[np.abs(q[:, 1] + 100) < 5]; lung['levels']['right']['horizontal fissure'] = {'front_z': r1(np.median(front[:, 2])), 'front_at': rib_near('right', np.median(front, axis=0), 0, 8), 'mid-axillary_z': r1(outer[outer[:, 0].argmin()][2]) if len(outer) else None}
lung['levels']['spine_tips_z'] = tip; lung['levels']['gray'] = {'apex': '2.5 to 4 cm above the first rib in front', 'lower border': 'sixth rib at the mid-clavicular, eighth at the mid-axillary line', 'oblique fissure': 'from the second thoracic spine, about 6 cm below the apex, to the sixth rib at the mid-clavicular line', 'horizontal fissure': 'to the fourth costal cartilage'}
def uneven(v, f, c, way, n=75):
    """How uneven a face is, seen along `way` in a window of 150 mm round c: rms of its height against the same height evened out over 9 mm."""
    w = B.unit(np.array([way], float))[0]; e = B.unit(np.cross([0, 1, 0.01], w)[None])[0]; p = samples(v, f, 0.35) - c; i, j = np.floor(p @ np.stack([e, np.cross(w, e)], 1) + n).astype(int).T; ok = (i >= 0) & (i < 2 * n) & (j >= 0) & (j < 2 * n); H = np.full((2 * n, 2 * n), -1e3); np.maximum.at(H, (i[ok], j[ok]), (p @ w)[ok]); seen = H > -999
    I, J = np.nonzero(seen); A = np.stack([(I / n - 1)**k * (J / n - 1)**m for k in range(5) for m in range(5 - k)], 1); R = np.zeros_like(H); R[seen] = H[seen] - A @ np.linalg.lstsq(A, H[seen], rcond=None)[0]; fine = ndi.gaussian_filter(R, 1) - ndi.gaussian_filter(R, 9) / np.maximum(ndi.gaussian_filter(seen.astype(float), 9), 1e-3)
    return r1(fine[ndi.binary_erosion(seen, iterations=16)].std(), 2)
for s, x in (('left', 1), ('right', -1)):
    q = B.glb_meshes(GLB, [n['mesh'] for n in JS['nodes'] if n['name'].startswith(s) and n['name'].endswith('lobe')]); lung.setdefault('unevenness_of_the_outer_faces_mm (rms against the face evened out over 9 mm)', {})[s] = {w: uneven(*q, c, way) for w, c, way in (('shoulder', (75 * x, -100, 1260), (.75 * x, -.25, .6)), ('side', (75 * x, -90, 1220), (x, 0, 0)), ('back', (70 * x, -60, 1220), (.4 * x, 1, 0)))}
for s in ('left', 'right'): z = np.load(f'{B.TMP}/reg_{s}.npz'); lung.setdefault('fit_of_the_atlas_lung', {})[s] = json.loads(str(z['info']))
# how far this body's bronchi made the fissures move: from the warped atlas to the finished lobes
for s in ('left', 'right'):
    a = np.load(f'{B.TMP}/reg_{s}.npz'); ns = list(B.LOBES[s]); q = Grid(a['org'], a['org'], float(a['h'])); q.dim = tuple(int(k) for k in a['dim']); warped = np.argmin([a[n] for n in ns], 0); done = np.full(q.dim, -1)
    for k, n in enumerate(ns): done[solid(q, *M[n], skin=False)] = k
    room = B.CHEST.at(np.load(f'{B.TMP}/space.npz')[s], np.stack(np.meshgrid(*q.axes(), indexing='ij'), -1).reshape(-1, 3)).reshape(q.dim) > 0
    walls = lambda l, ok: np.any([(np.roll(l, 1, k) != l) & ok & np.roll(ok, 1, k) for k in range(3)], 0)
    d = ndi.distance_transform_edt(~walls(warped, room))[walls(done, done >= 0)] * q.h; lung['fit_of_the_atlas_lung'][s]['fissures_moved_to_fit_the_bronchi_mm'] = {'mean': r1(d.mean()), 'p95': r1(np.percentile(d, 95)), 'max': r1(d.max())}
out['lungs'] = lung; say('levels', lung['levels']); del inner, both, lab


# ---------------------------------------------------------------- anything small against its neighbours
def neighbours(v, f, but='^$', extra=None, h=0.4):
    """For a small closed mesh: how deep it and the body's shapes reach into one another at most, the share of its volume inside other shapes, the shape that is hit deepest; and how deep inside the mesh any point of another shape
    lies, with that shape (a thin nerve in the middle of a gland is 1 mm deep by the first measure and 5 mm by the second)."""
    q = Grid(v.min(0) - 2, v.max(0) + 2, h); me = deep(q, solid(q, v, f, skin=False)); worst, reach, tot = (0.0, ''), (0.0, ''), np.zeros(q.dim, bool); top = q.org + q.h * np.array(q.dim); mine = max(int((me > 0).sum()), 1)
    for e in B.bp3d.CATALOG if extra is None else extra:
        if extra is None and (e['name'] == 'Skin' or re.search(but, e['name'], re.I) or any(e['bounds'][1][k] < q.org[k] or e['bounds'][0][k] > top[k] for k in range(3))): continue
        m = fill(q, [e], skin=False, plug=TUBES) if extra is None else solid(q, *extra[e], skin=False); c = m & (me > 0)
        if c.any(): d = float(np.minimum(deep(q, m), me).max()); tot |= c; name = e['name'] if extra is None else e; worst = max(worst, (d, name)); reach = max(reach, (float(me[m].max()), name))
    return worst[0], 100 * tot.sum() / mine, worst[1], *reach
def gap(v, f, w, u):
    """Smallest distance between two surfaces (to about 0.1 mm)."""
    w = samples(w, u, 0.6); lo, hi = v.min(0) - 12, v.max(0) + 12; w = w[np.all((w > lo) & (w < hi), 1)]; return r1(cKDTree(samples(v, f, 0.5)).query(w)[0].min()) if len(w) else 'more than 12'


gl = {}
for n, (v, f) in M.items():
    if kinds[n]['kind'] != 'gland': continue
    a = neighbours(v, f); b = neighbours(v, f, extra=near(muscles, v.min(0), v.max(0))); c = neighbours(v, f, extra=near(nerves, v.min(0), v.max(0))); gl[n] = {'volume_ml': r1(kinds[n]['volume_ml'], 2), 'size_mm (x, y, z)': np.ptp(v, 0).round(1).tolist(), 'lowest_and_highest_z': [r1(v[:, 2].min()), r1(v[:, 2].max())],
        'deepest_overlap_with_body_mm': r1(a[0]), 'with': a[2], 'share_of_volume_in_other_shapes_percent': r1(a[1]), 'deepest_overlap_with_muscles_piece_mm': r1(b[0]), 'with_muscle': b[2], 'deepest_point_of_a_nerve_inside_the_gland_mm': r1(c[3]), 'of_nerve': c[4], 'deepest_point_of_the_body_inside_the_gland_mm': r1(a[3]), 'of': a[4]}; say(n, gl[n])
v, f = M['thyroid-gland']; q = Grid(v.min(0) - 1, v.max(0) + 1, 0.4); m = solid(q, v, f, skin=False); mid = m[int(round((B.AXIS - q.org[0]) / q.h))]; rows = np.where(mid.any(0))[0]; z = q.axes()[2]
rings = {1: 1385, 2: 1379, 3: 1373, 4: 1367, 5: 1361, 6: 1355.5}; ring = lambda z: min(rings, key=lambda k: abs(rings[k] - z)); cart = body(S('^thyroid cartilage$'))[0]
wide = {s: np.where((m[(q.axes()[0] - B.AXIS) * x > 9]).any((1, 2)))[0] for s, x in (('left', 1), ('right', -1))}
gl['thyroid-gland'].update({'lobe_left_mm (height, depth)': [r1(np.ptp(v[v[:, 0] > 8][:, 2])), r1(np.ptp(v[v[:, 0] > 8][:, 1]))], 'lobe_right_mm (height, depth)': [r1(np.ptp(v[v[:, 0] < -9.5][:, 2])), r1(np.ptp(v[v[:, 0] < -9.5][:, 1]))], 'isthmus_height_mm': r1((rows[-1] - rows[0] + 1) * q.h), 'isthmus_thickness_mm': r1(mid.sum(1).astype(bool).sum() * q.h),
    'isthmus_over_rings': [ring(z[rows[-1]]), ring(z[rows[0]])], 'lower_poles_at_ring': ring(v[:, 2].min()), 'upper_poles_up_the_thyroid_cartilage_percent': r1(100 * (v[:, 2].max() - cart[:, 2].min()) / np.ptp(cart[:, 2])), 'ring_heights_z': rings,
    'published': {'volume, men (Lin 2023, ultrasound)': 'median 9.0 ml, range 3.9 to 19.1', 'volume, men (Morna 2020)': '7.1 +- 2.7 ml', 'lobe (Gray, p. 1269)': 'about 5 x 3 x 2 cm', 'lobe (Morna 2020)': 'about 3.3-3.5 x 1.5 x 1.2 cm, isthmus 0.3 cm', 'level (Gray, p. 1270)': 'apex where the middle and lower thirds of the thyroid cartilage meet, base at the 5th or 6th ring, isthmus over the 2nd and 3rd'}})
# the thyroid against the nerves and vessels of the neck
nerve = lambda word: next(q for n, q in nerves.items() if re.search(word, n)); T = M['thyroid-gland']; th = gl['thyroid-gland']; q = Grid(T[0].min(0) - 1, T[0].max(0) + 1, 0.4); m = solid(q, *T, skin=False); behind = np.zeros(q.dim, bool); th['gaps_mm'] = {}
for s, x in (('left', 1), ('right', -1)):
    v, f = nerve(f'{s}-vagus'); k = (v[:, 0] * x < 17) & (v[:, 2] > 1340) & (v[:, 2] < 1400); artery = body(S(f'^{s} common carotid artery$')); c = solid(q, *artery); behind |= m & ~c & (np.cumsum(c, 1) > 0)      # k: the recurrent branch beside the windpipe
    th['gaps_mm'].update({f'{s} recurrent laryngeal nerve': gap(*T, v, f[k[f].all(1)]), f'{s} vagus nerve': gap(*T, v, f[~k[f].any(1)]), f'{s} sympathetic trunk': gap(*T, *nerve(f'{s}-sympathetic')), f'{s} common carotid artery': gap(*T, *artery), f'{s} internal jugular vein': gap(*T, *body(S(f'^{s} internal jugular vein$')))})
th['share_of_the_gland_straight_behind_the_common_carotids_percent'] = r1(100 * behind.sum() / m.sum()); span = lambda v: [r1(k) for k in (lambda y: (y.min(), y.max()))(v[(v[:, 2] > 1358) & (v[:, 2] < 1373)][:, 1])]
th['from_front_to_back_at_the_lower_ends (y, z 1358 to 1373)'] = {'gland': span(T[0]), 'common carotid arteries': span(body(S('^(left|right) common carotid artery$'))[0]), 'internal jugular veins': span(body(S('^(left|right) internal jugular vein$'))[0])}; say('thyroid', th)
bone = body(S('^(left|right) (zygomatic|temporal) bone$'))[0]; path = B.Pchip(np.linspace(0, 1, len(B.DUCT)), B.DUCT)(np.linspace(0, 1, 400))
for s, x in (('left', 1), ('right', -1)):
    n = f'{s}-parotid-gland'; v, f = M[n]; w = v[v[:, 1] > -118.5]; top = bone[(bone[:, 0] * x > 55) & (np.abs(bone[:, 1] + 112) < 6) & (bone[:, 2] > 1485)][:, 2].min(); rows = {z: w[np.abs(w[:, 2] - z) < 2.5][:, 1] for z in (1490, 1480, 1470, 1460, 1450)}
    gl[n].update({'front_to_back_mm_by_height (without the duct)': {z: r1(np.ptp(y)) for z, y in rows.items() if len(y)}, 'lower_edge_of_the_cheek_arch_z': r1(top), 'angle_of_the_jaw_z': 1449, 'duct_mm': r1(arc(path)[-1]), 'duct_leaves_below_the_arch_mm': r1(top - path[path[:, 1] < -110][0, 2]), 'gap_to_the_accessory_nerve_mm': gap(v, f, *nerve(f'{s}-accessory')), 'gap_to_the_ear_mm': gap(v, f, *body(S('external ear'))), 'nearest_corner_to_the_skin_mm': r1(B.to_skin(v[np.abs(v[:, 0]) > 40]).min(), 2)}); say(n, gl[n])
    n = f'{s}-palatine-tonsil'; c = M[n][0]; d = B.unit(np.random.default_rng(1).normal(size=(4000, 3))); w = np.concatenate([np.ptp(c @ k.T, axis=0) for k in np.array_split(d, 20)]); gl[n]['thinnest_and_longest_mm'] = [r1(w.min()), r1(w.max())]; say(n, gl[n])
gl['published'] = {'parotid': 'men 27.8 +- 8.2 ml by MRI (Brzoska 2022); 14 to 28 g (Gray, p. 1132)', 'tonsil': '3.0 +- 1.7 ml by MRI (Mao 2025); longest side about 20 mm (Fenech 2026)'}; out['glands'] = gl

# ---------------------------------------------------------------- lymph: the ducts
duct = np.array(L['thoracic-duct']['paths'][0]); a = arc(duct); at = lambda z: duct[np.argmin(np.abs(duct[:, 2] - z))]; V = lambda pat, p, q: B.centreline(S(f'^{pat}$'), p, q); cut = lambda l, z: l[np.argmin(np.abs(l[:, 2] - z))]
aorta = np.concatenate([V('abdominal aorta', (10, -120, 949), (10, -90, 1136)), V('descending aorta', (10, -90, 1136), (20, -70, 1290))]); azy = V('azygos vein', (-10, -96, 1075), (-9, -110, 1287)); gullet = V('esophagus', (16, -120, 1118), (1, -93, 1388))
bodies = {w: body(S(f'^{w} vertebra$'))[0] for w in [f'{o} thoracic' for o in ORD] + [f'{o} lumbar' for o in ORD[:5]]}
def vertebra(z):
    """The vertebra whose body stands at height z (its front 25 mm, off the arches)."""
    best = {}
    for w, v in bodies.items(): b = v[v[:, 1] < v[:, 1].min() + 25]; b = b[np.abs(b[:, 0]) < 14]; best[w] = abs(b[:, 2].mean() - z)
    return min(best, key=best.get)
dia = body(S('^diaphragm$'))[0]; arch = body(S('^arch of aorta$'))[0]; clav = body(S('^left clavicle$'))[0]; clav = clav[clav[:, 0] < clav[:, 0].min() + 25]; under = [z for z in np.arange(1040, 1140, 2.0) if ((np.abs(dia[:, 2] - z) < 2) & (np.abs(dia[:, 0] - cut(aorta, z)[0]) < 5) & (dia[:, 1] < cut(aorta, z)[1] - 6) & (dia[:, 1] > cut(aorta, z)[1] - 40)).any()]
up_ = duct[:duct[:, 2].argmax()]; cross = up_[np.where(up_[:, 0] < B.AXIS)[0][-1] + 1]; wrong = [i for i, p in enumerate(up_) if p[2] > 1120 and p[0] <= cut(gullet, p[2])[0]]; left = up_[wrong[-1] + 1]; mid_arch = (arch[:, 2].min() + arch[:, 2].max()) / 2; high = duct[duct[:, 2].argmax()]; q = Grid(duct[-1] - 14, duct[-1] + 14, 0.5); veins = B.sdf(q, fill(q, S('^left (internal jugular|subclavian|brachiocephalic) vein$'), plug='vein')); end_in = q.at(veins, duct[-1:])[0]
table = [{'z': int(z), 'vertebra': vertebra(z), 'duct': at(z).round().tolist(), 'aorta': cut(aorta, z).round().tolist(), 'azygos': cut(azy, z).round().tolist(), 'gullet': cut(gullet, z).round().tolist() if z > 1120 else None} for z in (1080, 1110, 1140, 1170, 1200, 1230, 1255, 1275)]
between = [q for q in table if q['z'] <= 1230]; out['thoracic_duct'] = {'length_mm': r1(L['thoracic-duct']['vessels_mm'][0]), 'landmarks_in_order': [
    {'what': 'starts as the cisterna chyli', 'z': r1(duct[0][2]), 'level': vertebra(duct[0][2]), 'gray': 'second lumbar vertebra', 'plutecki_2024': 'a cisterna in 55.5%: at T12 10.1%, T12 to L1 15.6%, L1 13.1%, L1 to L2 19.1%, L2 4.8%'}, {'what': 'passes the opening of the diaphragm behind the aorta', 'z': r1(min(under)) if under else None, 'level': vertebra(min(under)) if under else None, 'gray': 'twelfth thoracic vertebra'},
    {'what': 'crosses the midline', 'z': r1(cross[2]), 'level': vertebra(cross[2]), 'gray': 'fifth thoracic vertebra'}, {'what': 'comes out on the left of the gullet', 'z': r1(left[2]), 'level': vertebra(left[2]), 'gray': 'fifth thoracic vertebra'}, {'what': 'passes behind the arch of the aorta', 'z': r1(mid_arch), 'level': vertebra(mid_arch), 'the arch is in front of it': bool((arch[(np.abs(arch[:, 2] - mid_arch) < 4) & (np.abs(arch[:, 0] - at(mid_arch)[0]) < 5)][:, 1] < at(mid_arch)[1]).all())},
    {'what': 'top of its arch in the neck', 'z': r1(high[2]), 'above_inner_end_of_collar_bone_cm': r1((high[2] - clav[:, 2].max()) / 10), 'gray': '3 to 4 cm above the collar bone'}, {'what': 'opens into the angle of the left neck and arm veins', 'z': r1(duct[-1][2]), 'its end lies inside the vein by mm': r1(end_in)}],
    'right_of_the_aorta_left_of_the_azygos_vein': [q['z'] for q in between if q['azygos'][0] < q['duct'][0] < q['aorta'][0]], 'behind_the_gullet': [q['z'] for q in table if q['gullet'] and q['duct'][1] > q['gullet'][1]], 'heights_checked': [q['z'] for q in table], 'table': table,
    'published': {'length (Gray, p. 690)': '380 to 450 mm', 'width when fasting (Padberg 2026)': '2.4 mm in the belly, 2.1 lower chest, 2.0 upper chest', 'width at its end (Plutecki 2024)': '3.8 mm'}}; say('duct', out['thoracic_duct']['landmarks_in_order'])

# ---------------------------------------------------------------- lymph: nodes and vessels
ly = {}; paths = {n: [np.array(p) for p in q['paths']] for n, q in L.items()}; (sg, under_skin), _ = B.under_skin(); skin_at = lambda p: sg.at(under_skin, p)
def pieces(v, f):
    e = B.edges_of(f); from_ = B.sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))); k, l = B.csgraph.connected_components(from_); return [(v[l == j], (np.cumsum(l == j) - 1)[f[l[f[:, 0]] == j]]) for j in range(k)]
beans = [dict(part=n, c=np.array(c['centre']), size=c['size'], R=np.array(c['axes'])) for n, q in L.items() for c in q['nodes']]; whole = [(n, i, along(p, np.arange(0, arc(p)[-1] + 0.5, 0.5))) for n, q in paths.items() for i, p in enumerate(q)]; reached = lambda c, r: min(B.inside(c, r).min(), 9)
joined = lambda e, n, i: any(B.inside(c, e[None])[0] < 1 for c in beans) or any(np.linalg.norm(r - e, axis=1).min() < 1.3 for m, j, r in whole if (m, j) != (n, i))      # an end that lies in a node or in another vessel
loose = [{'part': c['part'], 'at': c['c'].round().tolist()} for c in beans if not any(reached(c, r) < 1 for m, _, r in whole)]; free = {(n, i, w): paths[n][i][k] for n in paths for i in range(len(paths[n])) for w, k in (('start', 0), ('end', -1)) if not joined(paths[n][i][k], n, i)}
around = {**nerves, **muscles, **{n: M[n] for n, k in kinds.items() if k['kind'] != 'lymph'}}
def buried(x, piece=30):
    """How deep points lie at most inside the shapes of the body, of the nerves and muscles pieces and of the lungs and glands made here, in which shape and where, and how many of them lie inside shapes. The points should come in order along a vessel."""
    worst, inside = (0.0, '', None), 0
    for a in range(0, len(x), piece):
        p = x[a:a + piece]; q = Grid(p.min(0) - 5, p.max(0) + 5, 0.6); hit = np.zeros(len(p), bool)
        shapes = [(e['name'], fill(q, [e], skin=False, plug=TUBES)) for e in B.bp3d.CATALOG if e['name'] != 'Skin' and all(e['bounds'][1][k] > p[:, k].min() and e['bounds'][0][k] < p[:, k].max() for k in range(3))]
        for name, m in shapes + [(n, solid(q, *s, skin=False)) for n, s in near(around, p.min(0), p.max(0)).items()]:
            d = q.at(deep(q, m), p); hit |= d > 0.3; worst = max(worst, (float(d.max()), name, p[d.argmax()].round().tolist()), key=lambda w: w[0])
        inside += int(hit.sum())
    return worst, inside, len(x)
def crossing(n, i):
    """The same for the middle line of a vessel, a point every mm. An end that runs into a node, a vessel or a vein is left out for 5.5 mm; a free end counts to its tip."""
    p = paths[n][i]; T = arc(p)[-1]; a, b = (0 if (n, i, w) in free else 5.5 for w in ('start', 'end')); return buried(along(p, np.arange(a, T - b + 0.01, 1.0))) if T > a + b else ((0.0, '', None), 0, 0)
def room_at(e):
    """Distance (mm) from a point to the nearest shape of the body."""
    q = Grid(e - 9, e + 9, 0.5); return r1(q.at(dist(q, fill(q, [s for s in B.bp3d.CATALOG if s['name'] != 'Skin' and all(s['bounds'][1][k] > q.org[k] and s['bounds'][0][k] < e[k] + 9 for k in range(3))])), e[None])[0])
for n, q in L.items():
    row = {}
    if q['nodes']:
        size = np.array([c['size'] for c in q['nodes']]); bits = pieces(*M[n]); ps = [min(bits, key=lambda p: np.linalg.norm(p[0].mean(0) - c['centre']) + abs(np.linalg.norm(p[0] - p[0].mean(0), axis=1).max() - c['size'][0] / 2)) for c in q['nodes']]; assert len({id(p[0]) for p in ps}) == len(ps); hit = [neighbours(*p) for p in ps]; ner, mus, mine = [[neighbours(*p, extra=near(piece, p[0].min(0), p[0].max(0))) for p in ps] for piece in (nerves, muscles, {k: M[k] for k, c in kinds.items() if c['kind'] != 'lymph'})]; w = max(hit)
        row.update({'nodes': len(size), 'length_mm (least, mean, most)': [r1(size[:, 0].min()), r1(size[:, 0].mean()), r1(size[:, 0].max())], 'mean_width_to_length': r1((size[:, 1] / size[:, 0]).mean(), 2), 'mean_thickness_to_length': r1((size[:, 2] / size[:, 0]).mean(), 2), 'triangles_of_a_node (least, most)': [min(len(p[1]) for p in ps), max(len(p[1]) for p in ps)], 'nodes_beside_their_vessel': sum(c['beside'] for c in q['nodes']), 'nodes_volume_ml': r1(sum(B.volume(*p) for p in ps) / 1000, 2), 'mean_volume_of_a_node_ml': r1(sum(B.volume(*p) for p in ps) / 1000 / len(ps), 2),
                    'deepest_overlap_with_body_mm': r1(w[0]), 'with': w[2], 'nodes_more_than_1_mm_into_another_shape': int(sum(h[0] > 1 for h in hit)), 'deepest_overlap_with_nerves_piece_mm': r1(max(ner)[0]), 'with_nerve': max(ner)[2], 'nodes_more_than_1_mm_into_a_nerve': int(sum(h[0] > 1 for h in ner)), 'deepest_overlap_with_muscles_piece_mm': r1(max(mus)[0]), 'with_muscle': max(mus)[2], 'deepest_overlap_with_the_lungs_and_glands_of_this_piece_mm': r1(max(mine)[0])})
    if n.endswith('vessels'):
        arm = 'arm' in n; s = n.split('-')[0]; veins = cKDTree(samples(*body(S(f'^{s} ' + ('(cephalic|basilic|median antebrachial|median cubital|medial brachial) vein$' if arm else '(great|small) saphenous vein$'))), 2.0)); p = np.concatenate([along(p, np.arange(0, arc(p)[-1], 3)) for p in (paths[n] if arm else paths[n][:4])]); d = veins.query(p)[0]
        row.update({'vessels': len(paths[n]), 'lengths_mm': q['vessels_mm'], 'distance_to_the_skin_veins_mm (median, p90)': [r1(np.median(d)), r1(np.percentile(d, 90))], 'depth_under_the_skin_mm (median)': r1(np.median(skin_at(p)))})
    c = [crossing(n, i) for i in range(len(paths[n]))]; w = max((q[0] for q in c), key=lambda w: w[0], default=(0.0, '', None)); row['vessels_middle_line'] = {'deepest_inside_a_shape_mm': r1(w[0]), 'shape': w[1], 'at': w[2], 'share_of_length_inside_shapes_percent': r1(100 * sum(q[1] for q in c) / max(sum(q[2] for q in c), 1))}
    tips = {f'vessel {i}, {w}': {'at': e.round().tolist(), 'mm_to_the_nearest_shape': room_at(e)} for (m, i, w), e in free.items() if m == n}; row.update({'free_ends': tips} if tips else {})
    if n == 'thoracic-duct': line = max(pieces(*M[n]), key=lambda p: np.ptp(p[0][:, 2]))[0]; line = line[np.linalg.norm(line - duct[-1], axis=1) > 7]; w, k, _ = buried(line, 80); row['wall_of_the_duct (without its last 7 mm, in the vein)'] = {'deepest_inside_a_shape_mm': r1(w[0]), 'shape': w[1], 'at': w[2], 'share_of_its_corners_inside_shapes_percent': r1(100 * k / len(line))}
    v = M[n][0]; v = v[skin_at(v) < 6]; d = B.to_skin(v) if len(v) else np.array([9.0]); row['corners_that_touch_or_leave_the_skin'] = int((d <= 0).sum()); row['nearest_corner_to_the_skin_mm'] = r1(d.min()) if len(v) else 'more than 6'; ly[n] = row; say(n, row)
ends = {'nodes_that_no_vessel_reaches': loose, 'vessel_ends_that_touch_nothing (outside the feet and hands)': [{'part': n, 'vessel': i, 'which': w, 'at': e.round().tolist()} for (n, i, w), e in free.items() if not re.search('(arm|leg)-lymph-vessels', n)]}; out['lymph'] = {'nodes_in_all': len(beans), 'volume_of_all_nodes_ml': r1(sum(q.get('nodes_volume_ml', 0) for q in ly.values())), 'published': 'MRI of 20 healthy people showed 1,067 nodes of 0.48 ml on average (neck 0.36, armpit 0.61, along the aorta 0.32, pelvis 0.50, groin 0.68), so 53 nodes and 26 ml a person (Donners 2021): fewer and larger nodes than in the counts from dissection that this model follows', 'parts': ly, **ends}; say(ends)
json.dump(out, open(f'{B.HERE}/measure.json', 'w'), indent=1); say('measure.json written')
