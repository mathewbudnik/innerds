"""Builds head-mends.glb, reshaped.npz and parts.json. Run again with:  python3 build.py   (geometry in python, then Blender once, only to write the glb)
What runs where stands in routes.py with its sources; lay.py lets the lines settle among the shapes of this body; shapes.py makes the glands, the olfactory bulb and the top of the spinal cord."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
try: import bpy
except ImportError: bpy = None
import numpy as np
COLOUR = {'nerve': ((.80, .62, .16, 1), .5), 'duct': ((.62, .60, .30, 1), .45), 'gland': ((.72, .42, .22, 1), .55)}


def write_glb(source, out):
    """inside Blender: one smooth object per part, in metres, in the body's frame"""
    bpy.ops.wm.read_factory_settings(use_empty=True); data = np.load(source); paint = {}
    for k, (c, r) in COLOUR.items(): paint[k] = m = bpy.data.materials.new(k); b = m.node_tree.nodes['Principled BSDF'].inputs; b['Base Color'].default_value = c; b['Roughness'].default_value = r
    for pid, kind in zip(data['parts'], data['kinds']):
        me = bpy.data.meshes.new(pid); me.from_pydata(data[f'{pid}/v'].tolist(), [], data[f'{pid}/f'].tolist()); assert not me.validate(), pid
        me.shade_smooth(); me.normals_split_custom_set_from_vertices(data[f'{pid}/n'].tolist()); me.materials.append(paint[str(kind)])
        ob = bpy.data.objects.new(pid, me); ob['part'] = str(pid); ob['kind'] = str(kind); bpy.context.scene.collection.objects.link(ob)
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_yup=True, export_extras=True, export_texcoords=False, export_normals=True, export_animations=False, export_draco_mesh_compression_enable=False)


def places(p, r, off=.05):
    """where a tube needs its cross-sections: close together in bends and where its width changes, far apart where it runs straight"""
    a = arc(p); L = a[-1]; s = np.linspace(0, L, max(8, int(L / .25))); q = soften(np.stack([np.interp(s, a, p[:, k]) for k in range(3)], 1), 3); t = tangent(q); kap = np.convolve(np.pad(np.linalg.norm(np.gradient(t, s, axis=0), axis=1), 6, mode='edge'), np.ones(13) / 13, 'valid')
    w = 1 / np.clip(np.sqrt(8 * off / np.maximum(kap, 1e-4)), np.where(np.interp(s, a, r) > .7, .8, 1.1), 4.2); w = np.maximum(w, np.abs(np.gradient(np.interp(s, a, r), s)) / .12); g = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(s))]; n = max(3, int(np.ceil(g[-1])) + 1); return np.interp(np.linspace(0, g[-1], n), g, s) / L


def round_tube(p, r):
    m = float(np.max(r)); n = 9 if m > .9 else 8 if m > .6 else 7 if m > .42 else 6; v, f = tube(p, r, None, None, n, places(p, r), (.9, .9)); return v, f, shading(v, n)


def corner_normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); N = np.zeros_like(v)
    for k in range(3):
        a, b = v[f[:, (k + 1) % 3]] - v[f[:, k]], v[f[:, (k + 2) % 3]] - v[f[:, k]]; w = np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)); np.add.at(N, f[:, k], n / np.linalg.norm(n, axis=1)[:, None] * w[:, None])
    return N / np.linalg.norm(N, axis=1)[:, None]


def sublingual(S, side, lines):
    """the gland of the source as it is, moved out of the bone and the gums to its bed: its outer face on the jaw, the duct and the genioglossus on its inner side, the mylohyoid muscle below; turned as this place asks"""
    from scipy.optimize import minimize
    sid = {'left': 'FJ2765', 'right': 'FJ2767'}[side]; e = S.all[sid]; sg = 1 if side == 'left' else -1; P = np.vstack([e.v, e.v[e.f].mean(1)]); m = e.v.mean(0); q = [lines[f'{side}-{n}'] for n in ('duct', 'hypoglossal')]
    def put(x, X): a, b, c = np.radians(x[3:]) * (1, sg, sg); T = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]]); return (X - m) @ T.T + m + np.array([-sg * x[0], x[1], x[2]])
    def terms(x, P=P):
        X = put(x, P); jaw = S.sd(X, 'mandible|gums|teeth', 9)[0]; b = np.floor((X[:, 1] - X[:, 1].min()) / 2).astype(int); gap = np.array([jaw[b == k].min() for k in range(b.max() + 1) if (b == k).any()])
        return dict(jaw=max(0, .35 - jaw.min()), gap=np.clip(gap - .4, 0, None).mean(), line=max(max(0, (w['r'].max() + .1 - cKDTree(w['p']).query(X)[0]).max()) for w in q), inner=np.mean([np.clip(sg * (np.interp(X[:, 1], *w['p'][np.argsort(w['p'][:, 1])][:, [1, 0]].T) - X[:, 0]) + w['r'].max(), 0, None).mean() for w in q[:1]]), tongue=max(0, -S.sd(X, 'tongue$', 5)[0].min()), floor=max(0, -S.sd(X, 'mylohyoid|geniohyoid|digastric', 5)[0].min()))
    W = dict(jaw=6, gap=.8, line=4, inner=3, tongue=.6, floor=2.5); cost = lambda x: sum(W[k] * z for k, z in terms(x, P[::3]).items()) + .004 * np.abs(x[3:]).sum(); best = None
    for x0 in ((3, 5, -4, -10, 5, 0), (3, 3, -3, 0, 0, 0), (2.5, 6, -5, -15, 5, 10)):
        r = minimize(cost, x0, method='Nelder-Mead', options=dict(maxfev=420, initial_simplex=np.vstack([x0, np.array(x0) + np.diag([1.5, 2, 2, 8, 6, 8])])))
        if best is None or r.fun < best.fun: best = r
    print(sid, 'moved', best.x.round(1).tolist(), {k: round(float(z), 2) for k, z in terms(best.x).items()}); v = put(best.x, e.v); K = np.exp(-((v[:, None] - v[None]) ** 2).sum(2) / 2 / 1.3 ** 2); K /= K.sum(1, keepdims=True)
    for _ in range(30):                                                                              # what is still too close gives way softly: the gland takes the print of jaw and duct
        d, g, _w = S.sd(v, 'mandible|gums|teeth', 5); push = g * np.clip(.2 - d, 0, None)[:, None]
        for w in q: i = cKDTree(w['p']).query(v)[1]; o = v - w['p'][i]; L = np.linalg.norm(o, axis=1); push += o / L[:, None] * np.clip(w['r'][i] + .08 - L, 0, None)[:, None]
        v = v + K @ push
    return sid, v, e.f


def cut_back(e, y0):
    """a branch of the source's oculomotor nerve without its back end (the lower one ran on for 7 mm through bone): cut square to its own direction where it passes y0, closed with a cap that lies inside the new trunk"""
    v, f = weld(e.v, e.f); near = (abs(v[:, 0]) < 19.5) & (v[:, 1] > y0 - 6); mid = lambda y: v[near & (abs(v[:, 1] - y) < .7)].mean(0); c = mid(y0); n = mid(y0 + 2.) - mid(y0 - 2.); n /= np.linalg.norm(n)
    h = np.where(near, (v - c) @ n, -9.); h[abs(h) < .12] = 0; v = v - np.where(h == 0, (v - c) @ n, 0)[:, None] * n; new, F, V = {}, [], list(v)      # points close to the cut are moved onto it
    def on(a, b):
        k = (min(a, b), max(a, b))
        if k not in new: a, b = k; t = h[a] / (h[a] - h[b]); new[k] = len(V); V.append(v[a] + (v[b] - v[a]) * t)
        return new[k]
    for t in f:
        if (h[t] <= 0).all():
            if not (h[t] == 0).all(): F.append(t.tolist())
            continue
        q = []
        for a, b in zip(t, np.roll(t, -1)):
            if h[a] <= 0: q.append(a)
            if h[a] * h[b] < 0: q.append(on(a, b))
        F += [[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)] if len(q) > 2 and (np.array([h[i] if i < len(h) else 0 for i in q]) < 0).any() else []
    V, F = np.array(V), np.array(F); E = {(a, b) for t in F for a, b in zip(t, np.roll(t, -1))}; rim = [(b, a) for a, b in E if (b, a) not in E]; o = len(V); V = np.vstack([V, V[[a for a, b in rim]].mean(0) + .3 * n]); F = np.vstack([F, [(a, b, o) for a, b in rim]])
    u, j = np.unique(F, return_inverse=True); return V[u], j.reshape(-1, 3)


def trochlear(S, side):
    """the source's own nerve in front, the true way back to the brain stem behind"""
    sid = {'left': 'FJ1330', 'right': 'FJ1381'}[side]; e = S.all[sid]; sg = 1 if side == 'left' else -1; p, r = centre_line((e.v, e.f), step=1.5, radius=True); p = p if p[0, 1] > p[-1, 1] else p[::-1]
    tip = e.v[e.v[:, 1].argmin()]; front = p[p[:, 1] < -107]; back = side_of(np.array(R.TROCHLEAR), sg); d, g, _w = S.sd(back[:1], 'brain-stem')
    for _ in range(5): d, g, _w = S.sd(back[:1], 'brain-stem'); back[0] = back[0] - g[0] * (d[0] + .5)
    key = f'{side}-trochlear'; k = 4; q, w = S.course(key, np.vstack([back[:-1], front[:k]]), r, hold=(0, -1, -2, -3), skip={'eye-socket': None, 'soft': (0., 3.), 'brain-stem': (.12, 40.), 'cerebrum': (0., 2.)}, stiff=3.5, clear=3.); S.report(key); line = np.vstack([q, front[k:]]); line = soften(line, 1); return sid, line, r


def main():
    S = Scene(); L = lay(S); parts, reshaped = {}, {}
    def add(part, kind, v, f, n=None): parts.setdefault(part, dict(kind=kind, v=[], f=[], n=[])); q = parts[part]; k = sum(len(x) for x in q['v']); f = f if volume(v, f) > 0 else f[:, ::-1]; q['v'].append(v); q['f'].append(f + k); q['n'].append(corner_normals(v, f) if n is None else n)
    for side, sg in (('left', 1), ('right', -1)): p, w, h, v, f = olfactory(S, sg); add(f'{side}-olfactory-nerve', 'nerve', v, f)
    for name, e in L.items(): add(e['part'], 'duct' if name.endswith('duct') else 'nerve', *round_tube(e['p'], e['r']))
    for name, v, f in parathyroids(S): add('parathyroid-glands', 'gland', v, f)
    v, f = cord(S); reshaped['nerves:spinal-cord'] = v, f
    for side in ('left', 'right'):
        own = {'left': 'FJ2766', 'right': 'FJ2768'}[side]; v, f = gland(S, side, [(L[f'{side}-hypoglossal']['p'], 1.25)]); old = S.all[own]; reshaped[own] = v, f
        print(own, len(f), 'triangles', round(volume(v, f) / 1000, 2), 'cubic cm, was', round(abs(volume(old.v, old.f)) / 1000, 2), 'middle moved by', (v.mean(0) - old.v.mean(0)).round(1))
        sid, v, f = sublingual(S, side, L); reshaped[sid] = v, f
        for sid, y0 in zip({'left': ('FJ1321', 'FJ1293'), 'right': ('FJ1372', 'FJ1344')}[side], R.OCULOMOTOR_CUT): reshaped[sid] = cut_back(S.all[sid], y0)
        sid, p, r = trochlear(S, side); v, f, _n = round_tube(p, np.full(len(p), r)); reshaped[sid] = v, f
    os.makedirs(HERE + '/tmp', exist_ok=True); D = dict(parts=list(parts), kinds=[parts[p]['kind'] for p in parts])
    for p, q in parts.items(): D[f'{p}/v'], D[f'{p}/f'], D[f'{p}/n'] = np.vstack(q['v']) / 1000, np.vstack(q['f']), np.vstack(q['n'])
    np.savez(HERE + '/tmp/build.npz', **D); np.savez_compressed(HERE + '/reshaped.npz', **{f'{k}|{c}': (x / 1000 if c == 'v' else x.astype(np.int32)) for k, (v, f) in reshaped.items() for c, x in (('v', v), ('f', f))})
    import subprocess; subprocess.run([ROOT + '/tools/blender-run.sh', '-P', HERE + '/build.py', '--', HERE + '/tmp/build.npz', HERE + '/head-mends.glb'], check=True, stdout=subprocess.DEVNULL)
    n1, n2 = sum(len(D[f'{p}/f']) for p in parts), sum(len(f) for v, f in reshaped.values()); print({p: len(D[f'{p}/f']) for p in parts}); print('triangles: new', n1, 'reshaped', {k: len(f) for k, (v, f) in reshaped.items()}, 'all', n1 + n2)
    import tell; tell.write(D, reshaped)


if __name__ == '__main__':
    if bpy: write_glb(*sys.argv[sys.argv.index('--') + 1:][:2])
    else:
        from lay import lay
        from shapes import *
        main()
