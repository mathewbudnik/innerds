"""Builds the vessels of the neck, the face and the inside of the skull.

    python3 models/body/head-vessels/build.py        courses, meshes, head-vessels.glb and reshaped.npz (about four minutes; distances measured in the body are kept in tmp/cache, which may be deleted)

geom.py    distances, centre lines, springy lines (from models/body/nerves)
body.py    the shapes that the vessels must find their way through, and the solver that lays a line among them
routes.py  where every vessel runs: landmarks read off this body, widths
tubes.py   from centre lines and widths to one smooth skin per connected tree, cut apart where one part ends and the next begins
mends.py   nerves, lymph nodes, lymph vessels and two small arteries that have to make way for the new vessels: reshaped.npz
check.py   measures the finished file and writes measure.json
shots.py   the pictures in shots/ (look.py draws them; sect.py reads .glb files and draws cross-sections)
Blender only writes the .glb file; this script calls itself inside Blender through tools/blender-run.sh.
"""
import os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
LIMIT = 60000                                                                                            # triangles for everything
COLOUR = {'artery': ((.4793, .0369, .0284, 1), .36), 'vein': ((.0452, .1329, .3813, 1), .38)}            # the body's own colours, #b8362f and #3c66a6
try: import bpy
except ImportError: bpy = None


def write_glb(source, out):
    """inside Blender: one smooth object per part, in metres, in the body's frame"""
    bpy.ops.wm.read_factory_settings(use_empty=True); data = np.load(source); paint = {}
    for k, (c, r) in COLOUR.items(): paint[k] = m = bpy.data.materials.new(k); b = m.node_tree.nodes['Principled BSDF'].inputs; b['Base Color'].default_value = c; b['Roughness'].default_value = r
    for pid, kind in zip(data['parts'], data['kinds']):
        me = bpy.data.meshes.new(pid); me.from_pydata(data[f'{pid}/v'].tolist(), [], data[f'{pid}/f'].tolist()); assert not me.validate(), pid
        me.shade_smooth(); me.normals_split_custom_set_from_vertices(data[f'{pid}/n'].tolist()); me.materials.append(paint[str(kind)])
        ob = bpy.data.objects.new(pid, me); ob['part'] = str(pid); ob['kind'] = str(kind); bpy.context.scene.collection.objects.link(ob)
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_yup=True, export_extras=True, export_texcoords=False, export_normals=True, export_animations=False, export_draco_mesh_compression_enable=False)


# ---------------------------------------------------------------- lines
def smooth(y, n): return soften(np.stack([y] * 3, 1), n)[:, 0]


def old(i):
    """a vessel of the source on its own centre line and with its own half-width, from one closed end to the other (upwards)"""
    v, _ = mesh(i); p, R = profile(i); n = len(p); back = [k for k in range(1, n - 1) if (p[k + 1] - p[k]) @ (p[k] - p[k - 1]) <= 0]; lo, hi = max([k + 1 for k in back if k < n // 2] + [0]), min([k for k in back if k >= n // 2] + [n]); p, R = p[lo:hi], R[lo:hi]; good = lambda e: next(k for k in (range(len(R)) if e == 0 else range(len(R) - 1, -1, -1)) if R[k] > .94 * np.median(R[k:k + 7] if e == 0 else R[max(k - 6, 0):k + 1]) and R[k] > 0)
    a, b = good(0), good(1); p, R = soften(p[a:b + 1], 1), smooth(R[a:b + 1], 4)
    for e in (0, 1):                                                                                     # on to the closed end, which the profile leaves out
        t = p[0] - p[4]; t /= np.linalg.norm(t); w = v - p[0]; along = w @ t; m = np.linalg.norm(w - along[:, None] * t, axis=1) < 1.35 * R[0]; far = along[m & (along < 12)].max() - .86 * R[0]
        if far > .3: k = max(1, int(round(far))); p = np.vstack([p[0] + t * far * np.linspace(1, 0, k + 1)[:-1, None], p]); R = np.r_[np.full(k, R[0]), R]
        else: s = arc(p); m = s > -far; p, R = p[m], R[m]
        p, R = p[::-1], R[::-1]
    return p, R


def blend(A, B, over=6.):
    """goes from line A (its end) on to line B (its start), which runs along A for a while; (points, half-widths) each"""
    (a, ra), (b, rb) = A, B; i0 = nearest(a, b[0])[0]; s = arc(b); L = min(over, s[np.linalg.norm(b - a[-1], axis=1).argmin()]) ; w = np.clip(s / max(L, 1e-6), 0, 1); w = (w * w * (3 - 2 * w)); m = w < 1; q = b.copy(); r = rb.copy()
    fine = resample(a[i0:], .05); u = arc(a[i0:]); rf = np.interp(np.linspace(0, u[-1], len(fine)), u, ra[i0:]); j = cKDTree(fine).query(b[m])[1]; q[m] = fine[j] * (1 - w[m, None]) + b[m] * w[m, None]; r[m] = rf[j] * (1 - w[m]) + rb[m] * w[m]; return np.vstack([a[:i0], q]), np.r_[ra[:i0], r]


def passage(A, B, n=9):
    """line A and line B, which starts a little further on, as one line without a corner; the width changes gently"""
    (a, ra), (b, rb) = A, B; m = max(2, int(round(np.linalg.norm(b[0] - a[-1]) / .8))); u = np.linspace(0, 1, m + 1)[1:-1]; p = np.vstack([a, a[-1] + (b[0] - a[-1]) * u[:, None], b]); r = np.r_[ra, ra[-1] + (rb[0] - ra[-1]) * u, rb]; w = np.clip(1.6 - np.abs(np.arange(len(p)) - len(a) - m / 2) / (n + m), 0, 1)
    for _ in range(6): p = p * (1 - w[:, None]) + soften(p, 3) * w[:, None]; r = r * (1 - w) + smooth(r, 4) * w
    return p, r


def turned(A): return A[0][::-1], A[1][::-1]


def seat(p, parent, end=False, reach=None):
    """moves the start (or end) of a branch on to the axis of its parent, fading out along the branch"""
    q = p[::-1].copy() if end else p.copy(); d = np.linalg.norm(parent.p - q[0], axis=1); i = d.argmin(); s = arc(q); reach = reach or max(4., 3 * parent.r[i]); w = np.clip(1 - s / reach, 0, 1); q += (parent.p[i] - q[0]) * (w * w * (3 - 2 * w))[:, None]; return q[::-1] if end else q


def split(L, x):
    """a line cut in two at the place nearest to x"""
    p, r = L; i = nearest(p, x)[0]; return (p[:i + 1], r[:i + 1]), (p[i:], r[i:])


def lines():
    """every vessel laid among the shapes of the body"""
    S = Scene()
    for sd in SIDE: neck(S, sd); arteries(S, sd); veins(S, sd)
    sinuses(S)
    for sd in SIDE: brain(S, sd)
    return S


def pressed(S, p, on, e, a, b, over=6.):
    """the cross-section of a vein that lies pressed flat against the shape `on` between two places (nearest to a and b): how many times as wide as thick, and the direction in which it is thin"""
    s = arc(p); u, v = sorted(s[nearest(p, x)[0]] for x in (a, b)); w = np.clip(np.minimum(s - u, v - s) / over + .5, 0, 1); k = next(k for k in S.shapes if re.fullmatch(on, k.name, re.I)); return 1 + (e - 1) * w * w * (3 - 2 * w), soften(k(p, 20.)[1], 8)


def oval(p, sd):
    """the same for the cavernous sinus, from the table of routes.py"""
    C = np.array(CAVERNOUS[sd]); u = [at_(p, x) for x in flip(SIDE[sd], C[:, :3])]; o = np.argsort(u); g = np.interp(arc(p) / arc(p)[-1], np.array(u)[o], C[o, 5]); return np.interp(arc(p) / arc(p)[-1], np.array(u)[o], C[o, 4]), np.stack([-np.sin(g) * SIDE[sd], 0 * g, np.cos(g)], 1)


class Tree:
    """vessels that hang together, by name"""
    def __init__(s, S): s.S, s.V = S, {}
    def line(s, name): v = s.S.laid[name]; return v.p, v.r
    def add(s, name, part, sides, start, end='tip', line=None, **k):
        p, r = line or s.line(name); at = lambda e: (e[0], s.V[e[1]]) if e[0] in ('hole', 'butt') else e
        if isinstance(start, tuple) and start[0] == 'hole': p = seat(p, s.V[start[1]])
        if isinstance(end, tuple) and end[0] == 'hole': p = seat(p, s.V[end[1]], True)
        s.V[name] = Vessel(name, part, p, r, sides, at(start) if isinstance(start, tuple) else start, at(end) if isinstance(end, tuple) else end, **k); return s.V[name]
    def skin(s, solids=()): s.K = Skin(list(s.V.values()), {i: Solid(*mesh(i)) for i in solids}); return s.K.parts()


def carotids(S, sd):
    """common carotid with its bulb and the internal carotid as one tube, and everything that springs from the external carotid"""
    T = Tree(S); m = 'M' if sd == 'left' else ''; N = lambda n: f'{sd} {n}'; P = lambda n: f'{sd}-{n}'
    low, high = old('FJ3483' if sd == 'left' else 'FJ3564'), old('FJ1682' + m); c = blend(low, T.line(N('carotid'))); c = turned(blend(turned(high), turned(c))); T.add(N('carotid'), P('carotid-artery'), 12, 'cap', line=c, fine=1.6)
    e = T.line(N('external carotid')); x = S.laid[N('maxillary')].p[0]; up = e[0][min(nearest(e[0], x)[0] + int(4.4 / .8), len(e[0]) - 1)]; e, t = split(e, up); f = T.line(N('frontal')); t = np.vstack([t[0][:-1], f[0]]), np.r_[t[1][:-1], f[1]]
    k = len(t[0]) - len(f[0]); t = soften(t[0], 2), smooth(t[1], 6)
    T.add(N('external carotid'), P('external-carotid-artery'), 10, ('hole', N('carotid')), 'cap2', line=e, fine=1.6)
    T.add(N('superficial temporal'), P('superficial-temporal-artery'), 10, ('butt', N('external carotid')), line=t)
    for n, sides in (('superior thyroid', 8), ('ascending pharyngeal', 8), ('lingual', 8), ('occipital', 8), ('posterior auricular', 6)): T.add(N(n), P('external-carotid-artery'), sides, ('hole', N('external carotid')))
    T.add(N('facial'), P('facial-artery'), 8, ('hole', N('external carotid')))
    for n, q, k in (('submental', 6, 1.6), ('lateral nasal', 6, 1.6)): T.add(N(n), P('facial-artery'), q, ('hole', N('facial')), k=k)
    for n, k in (('inferior labial', 1.6), ('superior labial', 2.4)): a, b = join(T.line(f'left {n}'), turned(T.line(f'right {n}'))); T.add(N(n), P('facial-artery'), 8, ('hole', N('facial')), ('face', np.array([-SIDE[sd], 0., 0.])), line=a if sd == 'left' else turned(b), up=(0, 0, 1), k=k)      # one arch from side to side, cut at the midline
    for n, sides in (('transverse facial', 6), ('parietal', 8)): T.add(N(n), P('superficial-temporal-artery'), sides, ('hole', N('superficial temporal')))
    T.add(N('maxillary'), P('maxillary-artery'), 8, ('hole', N('external carotid')))
    for n, sides in (('middle meningeal', 8), ('inferior alveolar', 6), ('infraorbital', 6)): T.add(N(n), P('maxillary-artery'), sides, ('hole', N('maxillary')))
    T.add(N('middle meningeal back'), P('maxillary-artery'), 6, ('hole', N('middle meningeal'))); return T


def vertebrals(S):
    """both vertebral arteries and the basilar artery, whose two forks cover the free ends of the posterior cerebral arteries: in the source these only lean on its end"""
    T = Tree(S); part = 'vertebral-arteries'; a, b = old('FJ1672'), old('FJ1844'); n = 60; A, B = (resample(x[0], n=n) for x in (a, b)); r = lambda x: np.interp(np.linspace(0, 1, n), arc(x[0]) / arc(x[0])[-1], x[1]); base = (A + B) / 2, (r(a) + r(b)) / 2 + .1
    side = {}
    for sd, m, s in (('left', 'M', 1), ('right', '', -1)): top = old('FJ1725' + m); side[sd] = turned(blend(turned(top), turned(T.line(f'{sd} vertebral'))))
    p, r = side['left']; i = p[:, 2] < 1502.4; i[:len(p) // 2] = True; a, u = profile('FJ1723'); j = base[0][:, 2] < 1528; base = np.vstack([base[0][j], a[1:6]]), np.r_[base[1][j], u[1:5] + .1, u[5] - .15]; j = base[0][:, 2] > 1507; k = np.nonzero(i)[0].max() + 1; bend = spline(np.vstack([p[k - 3:k], base[0][j][:3]]), .8)[4:-4]
    q = np.vstack([p[:k], bend, base[0][j]]); w = np.r_[r[:k], np.interp(np.linspace(0, 1, len(bend) + 2)[1:-1], [0, .45, 1], [r[k - 1], r[k - 1], base[1][j][0]]), base[1][j]]; g = arc(q); q2 = soften(q, 4); m = np.clip(1 - np.abs(g - g[k + len(bend) // 2]) / 7, 0, 1)[:, None]; q = q * (1 - m) + q2 * m
    T.add('left vertebral, basilar', part, 12, ('sunk', 'FJ3479'), 'tip', line=(q, w)); c = T.V['left vertebral, basilar']; p, r = side['right']; k = np.nonzero(p[:, 2] < 1502.4)[0].max() + 1; to = c.p[np.abs(c.p[:, 2] - 1506.4).argmin()]
    bend = spline(np.vstack([p[k - 3:k], [to]]), .8)[4:]; T.add('right vertebral', part, 10, ('sunk', 'FJ3579'), ('hole', 'left vertebral, basilar'), line=(np.vstack([p[:k], bend]), np.r_[r[:k], np.full(len(bend), r[k - 1])]))
    a, r = profile('FJ1723M'); T.add('basilar, left fork', part, 10, ('hole', 'left vertebral, basilar'), 'tip', line=(np.vstack([[(-.5, -96, 1527.2), (0, -96.3, 1529)], a[1:6]]), np.r_[1.25, 1.3, r[1:5] + .1, r[5] - .15]))
    return T


def thyroids(S):
    """the inferior thyroid arteries: the source's own as far as the front of the scalenus anterior, then on to the gland; the low end reaches into the thyrocervical trunk"""
    T = Tree(S)
    for sd in SIDE: p, r = T.line(f'{sd} inferior thyroid'); u = unit(p[7] - p[2]); T.add(f'{sd} inferior thyroid', f'{sd}-neck-arteries', 6, 'cap', line=(np.vstack([p[2] - u * 2.4, p[2] - u * 1.2, p[2:]]), r))
    return T


def join(A, B, reach=10.):
    """makes two lines that meet end to start run through their meeting point without a corner"""
    (a, ra), (b, rb) = A, B; p = np.vstack([a[:-1], b]); r = np.r_[ra[:-1], rb]; n = len(a) - 1; s = arc(p); w = np.clip(1 - np.abs(s - s[n]) / reach, 0, 1); w = (w * w * (3 - 2 * w))
    for _ in range(12): p = p * (1 - w[:, None]) + soften(p, 4) * w[:, None]; r = r * (1 - w) + smooth(r, 3) * w
    return (p[:n + 1], r[:n + 1]), (p[n:], r[n:])


def venous(S):
    """sinuses, veins of the brain, the internal and external jugular veins and the veins of the face"""
    T = Tree(S); root, side, deep = 'sagittal, right transverse, right sigmoid', 'left transverse, left sigmoid', 'great cerebral, straight'; J = {}
    for sd, i in (('left', 'FJ3485'), ('right', 'FJ3585')): p, r = blend(old(i), turned(T.line(f'{sd} jugular'))); k = p[:, 2] > 1344.4; J[sd] = turned((p[k], r[k]))      # the low end stays inside the veins that it joins
    def cut(name, sd): p, r = T.line(name); k = nearest(p, J[sd][0][0])[0]; return p[:k + 1], r[:k + 1]
    a, J['right'] = join(cut(root, 'right'), J['right']); b, J['left'] = join(cut(side, 'left'), J['left'])
    def corner(p, fades, mid):
        """which way the corner of a three-sided sinus points: away from the bone, into the edge of the tentorium or of the falx; the flat side opposite lies on the skull"""
        up = (mid - p) / np.linalg.norm(mid - p, axis=1)[:, None]; q = [k(p, 20.) for k in S.skull()]; i = np.array([x[0] for x in q]).argmin(0); g = np.array([x[1] for x in q])[i, np.arange(len(p))]; w = np.clip(np.abs(p[:, :1] - MID) / 8 - .5, 0, 1)
        up = np.pad(up * (1 - w) + g * w, ((12, 12), (0, 0)), mode='edge'); up = np.stack([np.convolve(up[:, j], np.hanning(27)[1:-1], 'valid') for j in range(3)], 1); u = arc(p) / arc(p)[-1]; return dict(up=up, tri=np.interp(u, *zip(*fades)))
    mid = np.array([MID, -75., 1560.]); s = 'venous-sinuses'; brain_part = 'brain-veins'
    T.add(root, s, 12, 'tip', 'cap2', line=a, **corner(a[0], [(0, .04), (.06, .125), (.8, .125), (.93, .02), (1, 0)], mid)); T.add(side, s, 12, ('hole', root), 'cap2', line=b, **corner(b[0], [(0, .06), (.1, .125), (.55, .125), (.85, .02), (1, 0)], np.array([MID, -40., 1530.])))
    p, r = T.line(deep); g, t = split((p, r), (MID, -43.4, 1548.5)); T.add('great cerebral', brain_part, 10, 'tip', 'cap2', line=g); T.add('straight', s, 10, ('butt', 'great cerebral'), ('hole', side), line=t)
    T.add('inferior sagittal', s, 6, ('hole', 'straight'))
    for sd in SIDE:
        N = lambda n: f'{sd} {n}'; P = lambda n: f'{sd}-{n}'; tr = side if sd == 'left' else root
        q = J[sd][0]; x = lambda *a: flip(SIDE[sd], a)[0]; T.add(N('jugular'), P('jugular-vein'), 12, ('butt', tr), 'tip', line=J[sd], flat=pressed(S, q, f'{sd} sternocleidomastoid', 1.6, x(29.3, -92.6, 1430), x(30.6, -94.5, 1395)))
        c, v = turned(T.line(N('cavernous, inferior petrosal'))), T.line(N('superficial middle cerebral')); k = nearest(c[0], v[0][0])[0] - 3; i = nearest(v[0], flip(SIDE[sd], CAVERNOUS[sd][0][:3])[0])[0]; gap = v[0][i]; c, v = split(passage((c[0][:k], c[1][:k]), (v[0][i:], v[1][i:])), gap)     # the sinus narrows into the vein that comes round the pole of the temporal lobe
        T.add(N('cavernous, inferior petrosal'), s, 10, ('hole', N('jugular')), 'cap2', line=c, flat=oval(c[0], sd), fine=(1.5, arc(c[0])[-1] - 4)); T.add(N('superior petrosal'), s, 6, ('hole', N('cavernous, inferior petrosal')), ('hole', tr))
        T.add(N('superficial middle cerebral'), brain_part, 10, ('butt', N('cavernous, inferior petrosal')), line=v); T.add(N('superior anastomotic'), brain_part, 8, ('hole', root), ('hole', N('superficial middle cerebral'))); T.add(N('inferior anastomotic'), brain_part, 8, ('hole', N('superficial middle cerebral')), ('hole', tr))
        for i in range(8): T.add(N(f'superior cerebral {i + 1}'), brain_part, 6, ('hole', root))
        T.add(N('internal cerebral'), brain_part, 8, ('hole', 'great cerebral')); T.add(N('basal'), brain_part, 8, ('hole', 'great cerebral'))
        f = T.line(N('facial vein')); T.add(N('facial vein'), P('face-veins'), 8, ('hole', N('jugular')), line=f, flat=pressed(S, f[0], 'mandible', 1.8, x(38.6, -115, 1442.4), x(42.5, -137.6, 1459.6)), fine=1.6); T.add(N('retromandibular'), P('face-veins'), 10, 'tip', 'cap2')
        T.add(N('front division'), P('face-veins'), 8, ('hole', N('retromandibular')), ('hole', N('facial vein')), k=2.4); T.add(N('maxillary vein'), P('face-veins'), 6, ('hole', N('retromandibular')))
        e = T.line(N('external jugular')); T.add(N('external jugular'), P('external-jugular-vein'), 10, ('butt', N('retromandibular')), ('sunk', 'FJ3486' if sd == 'left' else 'FJ3587'), line=e, flat=pressed(S, e[0], f'{sd} sternocleidomastoid', 1.6, x(48.8, -94, 1427), x(46.4, -97.4, 1394)), fine=(1., arc(e[0])[-1])); T.add(N('anterior jugular'), P('external-jugular-vein'), 8, ('hole', N('external jugular')), fine=1.2); T.add(N('posterior auricular vein'), P('external-jugular-vein'), 6, ('hole', N('external jugular')))
    return T


def main():
    S = lines(); out = {}; T = {}
    for k, make, solids in (('left', lambda: carotids(S, 'left'), ()), ('right', lambda: carotids(S, 'right'), ()), ('vertebral', lambda: vertebrals(S), ('FJ3479', 'FJ3579')), ('thyroid', lambda: thyroids(S), ()), ('veins', lambda: venous(S), ('FJ3486', 'FJ3587'))): T[k] = make(); out.update(T[k].skin(solids)); np.savez(HERE + f'/tmp/skin-{k}.npz', v=T[k].K.X, f=T[k].K.F, fixed=T[k].K.fixed)
    import pickle; pickle.dump({k: {n: dict(part=v.part, p=v.p, r=v.r, flat=None if v.wide is None else (v.wide, v.thin), start=v.start if isinstance(v.start, str) else (v.start[0], getattr(v.start[1], 'name', v.start[1])), end=v.end if isinstance(v.end, str) else (v.end[0], getattr(v.end[1], 'name', v.end[1]))) for n, v in t.V.items()} for k, t in T.items()}, open(HERE + '/tmp/lines.pkl', 'wb'))
    mends.write(S, T, old('FJ2256'), out)
    order = [f'{sd}-{n}' for n in ('carotid-artery', 'external-carotid-artery', 'facial-artery', 'superficial-temporal-artery', 'maxillary-artery') for sd in ('right', 'left')] + ['vertebral-arteries', 'right-neck-arteries', 'left-neck-arteries'] + [f'{sd}-{n}' for n in ('jugular-vein', 'external-jugular-vein', 'face-veins') for sd in ('right', 'left')] + ['venous-sinuses', 'brain-veins']; assert sorted(order) == sorted(out), set(order) ^ set(out)
    n = 0; data = {}
    for k in order: v, f, nn = out[k]; n += len(f); print(f'{k:36s} {len(f):6d} triangles'); data |= {f'{k}/v': v / 1000, f'{k}/f': f, f'{k}/n': nn}
    print('together', n); os.makedirs(HERE + '/tmp', exist_ok=True); np.savez(HERE + '/tmp/parts.npz', parts=np.array(order), kinds=np.array(['artery' if 'arter' in k else 'vein' for k in order]), **data); assert n <= LIMIT
    if '--no-glb' not in sys.argv: subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', os.path.abspath(__file__), '--', HERE + '/tmp/parts.npz', HERE + '/head-vessels.glb'], check=True, stdout=open(HERE + '/tmp/export.log', 'w'), cwd=ROOT)


if __name__ == '__main__':
    if bpy: write_glb(*sys.argv[sys.argv.index('--') + 1:][:2])
    else:
        from routes import *
        from tubes import Skin, Solid, Vessel, unit
        from geom import cKDTree
        import mends
        main()
