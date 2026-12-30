"""Makes the arteries of the pelvis and buttock: python3 models/body/pelvis-vessels/build.py (about a minute, no Blender).

Bends, leads on and presses in what the source has in the way (mends.py, written to reshaped.npz), lays every vessel (arteries.py), turns each tree into one skin and cuts it into parts (tree.py), and writes pelvis-vessels.glb (metres, one smooth object per part)
and lines.json (centre lines and half-widths as they were laid, in mm: the guides along which check.py measures the finished file)."""
import json, os, struct
import numpy as np
from scipy.spatial import cKDTree
import body as B
import arteries as R
import mends as M
import tree as T

RED = (.647, .161, .137)                                              # linear; the page paints arteries in its own colour


def normals(v, f):
    n = np.zeros_like(v); w = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], w)
    return T.unit(n)


def write_glb(parts, path):
    """plain glTF: y up, so (x, z, -y); nothing compressed, no transforms"""
    up = lambda x: np.stack([x[:, 0], x[:, 2], -x[:, 1]], 1).astype('<f4'); blob, views, acc, meshes, nodes = b'', [], [], [], []
    def put(a, target, **more):
        nonlocal blob
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target)); acc.append(dict(bufferView=len(views) - 1, count=len(a) if a.ndim > 1 else a.size, **more)); blob += a.tobytes(); blob += b'\0' * (-len(blob) % 4); return len(acc) - 1
    for name, (v, f, n) in parts.items():
        p = up(v / 1000); at = dict(POSITION=put(p, 34962, componentType=5126, type='VEC3', min=p.min(0).tolist(), max=p.max(0).tolist()), NORMAL=put(up(n), 34962, componentType=5126, type='VEC3'))
        meshes.append(dict(name=name, primitives=[dict(attributes=at, indices=put(f.ravel().astype('<u2'), 34963, componentType=5123, type='SCALAR'), material=0, mode=4)])); nodes.append(dict(name=name, mesh=len(meshes) - 1, extras=dict(part=name, kind='artery')))
    g = dict(asset=dict(version='2.0', generator='models/body/pelvis-vessels/build.py'), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(blob))],
             materials=[dict(name='artery', pbrMetallicRoughness=dict(baseColorFactor=[*RED, 1], metallicFactor=0, roughnessFactor=.45))])
    j = json.dumps(g, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
    with open(path, 'wb') as h: h.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + len(blob), len(j), 0x4E4F534A) + j + struct.pack('<II', len(blob), 0x004E4942) + blob)


if __name__ == '__main__':
    M.save(M.make()); W = B.shapes(); parts, lines = {}, {}
    def trees():
        l, r = (R.side_net(W, s).run() for s in ('left', 'right')); trunk = R.join(l, r); posts = R.posts(l, r); yield l, trunk, r
        F = B.field(v, f)                                                           # the skin of the trunks, just made: the small branches stand in it
        for t, k in posts: t.parent, t.start = None, T.collar(t, lambda q: F(q, reach=16.)[:2], k); yield t, t
        for s in ('left', 'right'): N = R.circumflex(W, s).run(); yield N, N.tubes['medial circumflex']
        W['end of the aorta'] = B.Shape('end of the aorta', *parts['aorta'][:2], 'artery', 'end of the aorta', ''); N = R.median(W).run(); yield N, N.tubes['median sacral']      # it leaves the aorta where the first tree has taken over its wall
    for tree in trees():
        v, f, lab, own = T.build(tree[1]); whole, n = cKDTree(v), normals(v, f); name = {t: f"{'middle' if t.name == 'median sacral' else N.side}: {t.name}" for N in tree if isinstance(N, R.Net) for t in N.tubes.values()}
        for part, (a, b) in T.split(v, f, lab).items():
            d, i = whole.query(a); m = normals(a, b); m[d < 1e-6] = n[i[d < 1e-6]]; q = parts.get(part, (np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)))); parts[part] = np.vstack([q[0], a]), np.vstack([q[1], b + len(q[0])]), np.vstack([q[2], m])      # both sides of a seam between two parts are shaded alike
        for t, k in name.items(): j = np.unique(np.r_[np.arange(0, len(t.p), 4), len(t.p) - 1]); lines[k] = dict(parent=t.parent and name[t.parent], parts=[[round(x, 1), y] for x, y in t.parts], p=t.p[j].round(3).tolist(), r=t.r[j].round(3).tolist())
    order = [f'{s}-{x}' for x in ('iliac-arteries', 'gluteal-arteries', 'obturator-artery', 'internal-pudendal-artery', 'pelvic-arteries', 'femoral-artery') for s in ('left', 'right')] + ['aorta', 'small-aorta-branches']; assert sorted(order) == sorted(parts)
    write_glb({k: parts[k] for k in order}, B.HERE + '/pelvis-vessels.glb'); json.dump(lines, open(B.HERE + '/lines.json', 'w'), separators=(',', ':'))
    for k in order: print(f'{k:32s}{len(parts[k][1]):6d} triangles')
    print(f"{'all':32s}{sum(len(x[1]) for x in parts.values()):6d}")
