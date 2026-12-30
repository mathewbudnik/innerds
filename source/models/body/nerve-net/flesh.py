"""Muscles and organs as clouds of points inside them: for every piece the points, how deep they lie, how far along the muscle they are (0 at one far
end, 1 at the other) and which way its fibers run (the shortest way through the flesh from the narrower end). Kept in cache/flesh/ per piece."""
import json, os, re, struct

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

import body
from body import bp3d, geom, unit

NAME = {e['id']: e['name'] for e in bp3d.CATALOG}


def glb(path):
    """the meshes of a .glb without compression, by part: points in mm, body axes, and triangles"""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); base = 20 + n + 8; out = {}
    def get(k):
        a = j['accessors'][k]; w = j['bufferViews'][a['bufferView']]; t = {5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1'}[a['componentType']]; c = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4, 'VEC2': 2}[a['type']]
        return np.frombuffer(b, t, a['count'] * c, base + w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, c)
    for o in j['nodes']:
        if 'mesh' not in o: continue
        V, F, at = [], [], 0
        for p in j['meshes'][o['mesh']]['primitives']: v = get(p['attributes']['POSITION']).astype(float); V.append(v); F.append(get(p['indices']).reshape(-1, 3).astype(np.int64) + at); at += len(v)
        v = np.vstack(V) * 1000; v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1); f = np.vstack(F); k = np.round(v / .01).astype(np.int64); _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
        out[(o.get('extras') or {}).get('part', o['name'])] = v[first], inv.ravel()[f]
    return out


def pieces(pid, made={}):
    """the pieces of a part of the map: (name, points, triangles)"""
    if not made:
        for f in ('muscles/muscles.glb', 'organs/organs.glb'): made.update(glb(f'{body.ROOT}/models/body/{f}'))
    if pid in made: return [(pid, *made[pid])]
    side = pid.split('-')[0]; return [(re.sub(r'\b(left|right) ', '', NAME[i].lower()), *geom.mesh([i])) for i in body.shapes_of(pid)]


def halves(name, v, f):
    """a piece that crosses the middle or consists of several bodies, one by one (small crumbs are left out)"""
    l = connected_components(coo_matrix((np.ones(2 * len(f)), (f[:, :2].T.ravel(), f[:, 1:].T.ravel())), (len(v),) * 2), False)[1]; a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; c = np.bincount(l[f[:, 0]], a, l.max() + 1); out = []
    for k in np.flatnonzero(c > max(60., .05 * c.max())): use, g = np.unique(f[l[f[:, 0]] == k], return_inverse=True); out.append((name, v[use], g.reshape(-1, 3)))
    return out


def inner(v, f, want=1800):
    """points spread inside a closed shape (about `want` of them): from every spot of its face some way straight in, up to half way to the other side"""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); a = np.linalg.norm(n, axis=1) / 2; n = unit(n) * (1 if geom.volume(v, f) >= 0 else -1); vol = abs(geom.volume(v, f)); thick = 2 * vol / a.sum(); step = float(np.clip(max((max(vol, 1.) / want) ** (1 / 3), (a.sum() / 2 / want) ** .5 if thick < 4 else 0), .7, 8.))
    P, k = geom.scatter(v, f, a, step * .8); r = np.random.default_rng(1); m = min(len(P), 9000); i = r.permutation(len(P))[:m]; P, k = P[i], k[i]; w = geom.rays(v, f, P - n[k] * .02, -n[k])[1]; w = np.minimum(np.where(w > 1e8, 1., w), 60.); q, d = [], []
    for u in (.5, .3, .12): q.append(P - n[k] * (u * w)[:, None]); d.append(u * w)
    q, d = np.vstack(q), np.concatenate(d); _, i = np.unique(np.round(q / step).astype(int), axis=0, return_index=True); return q[i], d[i], step


def grain(q, step):
    """distances through the flesh from both far ends, and the way of the fibers"""
    T = cKDTree(q); e = T.query_pairs(step * 1.8, output_type='ndarray')
    while True:
        w = np.linalg.norm(q[e[:, 0]] - q[e[:, 1]], axis=1); G = coo_matrix((w, (e[:, 0], e[:, 1])), (len(q),) * 2).tocsr(); n, l = connected_components(G, False)
        if n == 1: break
        c = np.bincount(l); k = np.flatnonzero(l == c.argmin()); o = np.flatnonzero(l != c.argmin()); d, i = cKDTree(q[o]).query(q[k]); j = d.argmin(); e = np.vstack([e, [k[j], o[i[j]]]])
    a = dijkstra(G, False, indices=0).argmax(); A = dijkstra(G, False, indices=a); b = A.argmax(); B = dijkstra(G, False, indices=b); s = A / np.maximum(A + B, 1e-6)
    na, nb = (s < .12).sum(), (s > .88).sum(); h = A if na < .6 * nb else -B if nb < .6 * na else A - B                                         # fibers run together at the narrow end
    k = T.query(q, min(20, len(q)))[1]; x = q[k] - q[k].mean(1, keepdims=True); y = h[k] - h[k].mean(1, keepdims=True); M = np.einsum('nki,nkj->nij', x, x) + np.eye(3) * step ** 2 * .3; t = np.linalg.solve(M, np.einsum('nki,nk->ni', x, y)[..., None])[..., 0]; t = unit(t)
    for _ in range(3): t = unit(t[k].mean(1))
    return s, t


def piece(key, v, f, want=1800):
    def make(): q, d, step = inner(v, f, want); s, t = grain(q, step); return dict(q=q.astype(np.float32), d=d.astype(np.float32), s=s.astype(np.float32), t=t.astype(np.float32), step=np.array(step), vol=np.array(abs(geom.volume(v, f)) / 1000))
    z = body.kept('flesh/' + body.stamp(key, v, 'flesh/'), make); return {k: (z[k].astype(float) if z[k].ndim else float(z[k])) for k in z}


def flesh(pid, want=1800):
    """every body of a muscle: name, points inside, depth, share along, fibers, volume (cm3)"""
    out = []
    for i, (name, v, f) in enumerate(pieces(pid)):
        for j, (nm, w, g) in enumerate(halves(name, v, f)): out.append(dict(name=nm, **piece(f'{pid}.{i}.{j}', w, g, want)))
    return out


if __name__ == '__main__':
    import time
    m = json.load(open(body.ROOT + '/web/_net/manifest.json')); ids = [p['id'] for p in m['parts'] if 'muscular' in p['systems']]; t = time.time(); n = 0
    for i in ids:
        a = flesh(i); n += len(a)
        if time.time() - t > 100: print('stopped at', i); break
    print(n, 'bodies', round(time.time() - t, 1), 's')
