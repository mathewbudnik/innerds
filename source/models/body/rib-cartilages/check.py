"""Measures rib-cartilages.glb as it is on disk against the body (mm) and writes measure.json:  python3 models/body/rib-cartilages/check.py"""
import json, os, struct, sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [f'{ROOT}/tools', f'{ROOT}/models/body/nerves']
import bp3d, geom as G  # noqa: E402


def glb(path):
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; j, data = json.loads(raw[20:20 + n]), raw[28 + n:]
    def arr(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; t = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a['componentType']]; k = {'SCALAR': 1, 'VEC3': 3}[a['type']]
        return np.frombuffer(data, t, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    for q in j['nodes']:
        if 'mesh' in q:
            for m in j['meshes'][q['mesh']]['primitives']:
                x = arr(m['attributes']['POSITION']).astype(float) * 1000; yield q['extras']['part'], np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1), arr(m['indices']).reshape(-1, 3).astype(int)


def welded(v, f):
    u, i = np.unique(v.round(3), axis=0, return_inverse=True); return u, i[f]


def deepest(v, f, p):
    """how deep the deepest of the points p lies inside a closed shape, and where"""
    near = (p > v.min(0) - 1).all(1) & (p < v.max(0) + 1).all(1); q = p[near]
    if not len(q): return 0, None
    inside = np.concatenate([G.inside(v, f, q[k:k + 1500]) for k in range(0, len(q), 1500)])
    if not inside.any(): return 0, None
    q = q[inside]; d = cKDTree(G.scatter(v, f, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2, .8)[0]).query(q)[0]; return round(float(d.max()), 1), q[d.argmax()].round(0).tolist()


pid, v, f = next(glb(f'{HERE}/rib-cartilages.glb')); v, f = welded(v, f)
n, l = connected_components(coo_matrix((np.ones(len(f) * 3), (f.ravel(), f[:, [1, 2, 0]].ravel())), (len(v),) * 2), directed=False)
e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); out = {'part': pid, 'pieces': int(n), 'triangles': len(f), 'every edge has two faces': bool((np.unique(e, axis=0, return_counts=True)[1] == 2).all()),
       'turned outward': all(G.volume(v, f[l[f[:, 0]] == k]) > 0 for k in range(n)), 'made': json.load(open(f'{HERE}/tmp/made.json'))['made']}
near = lambda name: cKDTree(bp3d.arrays(bp3d.find(name))[0] * 1000)
for side, s in (('Left', 1), ('Right', -1)):
    mine = [v[l == k] for k in range(n) if v[l == k][:, 0].mean() * s > 0]; mine.sort(key=lambda q: -q[:, 2].max())
    for q, (no, rib) in zip(mine[:3], ((8, 'eighth'), (9, 'ninth'), (10, 'tenth'))):
        up = near(f'{side} seventh costal cartilage') if no == 8 else cKDTree(last); out['made'][f'{side} {no}'].update({'gap to its rib': round(float(near(f'{side} {rib} rib').query(q)[0].min()), 2), 'gap to the cartilage above': round(float(up.query(q)[0].min()), 2)}); last = q
sv, sf = bp3d.arrays(bp3d.find('skin')); d, i = cKDTree(sv * 1000).query(v); out['closest to the skin'] = round(float(d.min()), 1)
deep = {}
for name in ('diaphragm', 'stomach', 'spleen', 'transverse colon', 'left kidney', 'right kidney'):
    for x in bp3d.find(name): a, b = bp3d.arrays(x); r = deepest(*welded(a * 1000, b), v); deep[name] = max(deep.get(name, (0, None)), r, key=lambda y: y[0])
for x in bp3d.search('liver|intercostal'): a, b = bp3d.arrays(x); r = deepest(*welded(a * 1000, b), v); deep[x['name']] = max(deep.get(x['name'], (0, None)), r, key=lambda y: y[0])
for part, a, b in glb(f'{ROOT}/models/body/muscles/muscles.glb'):
    if 'oblique' in part or 'abdominis' in part or 'latissimus' in part: r = deepest(*welded(a, b), v); deep[part] = max(deep.get(part, (0, None)), r, key=lambda y: y[0])
out['deepest point inside, mm'] = {k: x for k, x in sorted(deep.items(), key=lambda y: -y[1][0]) if x[0] > .3}
json.dump(out, open(f'{HERE}/measure.json', 'w'), indent=1); print(json.dumps(out, indent=0)[:3500])
