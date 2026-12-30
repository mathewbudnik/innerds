"""Reading .glb files in plain numpy: every mesh with its world transform, its own points (Y up turned to Z up) and triangles."""
import json, struct
import numpy as np
KIND = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDE = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def read(path):
    raw = open(path, 'rb').read(); assert raw[:4] == b'glTF'; at, doc, blob = 12, None, b''
    while at < len(raw):
        n, kind = struct.unpack('<I4s', raw[at:at + 8]); body = raw[at + 8:at + 8 + n]; at += 8 + n
        if kind == b'JSON': doc = json.loads(body)
        elif kind[:3] == b'BIN': blob = body
    return doc, blob


def accessor(doc, blob, i):
    a = doc['accessors'][i]; b = doc['bufferViews'][a['bufferView']]; t, w = KIND[a['componentType']], WIDE[a['type']]
    off = b.get('byteOffset', 0) + a.get('byteOffset', 0); size = np.dtype(t).itemsize * w; stride = b.get('byteStride', size)
    if stride == size: x = np.frombuffer(blob, t, a['count'] * w, off).reshape(-1, w)
    else: x = np.stack([np.frombuffer(blob, t, w, off + k * stride) for k in range(a['count'])])
    return x[:, 0] if w == 1 else x


def matrix(n):
    if 'matrix' in n: return np.array(n['matrix'], float).reshape(4, 4).T
    m = np.eye(4); x, y, z, w = n.get('rotation', (0, 0, 0, 1)); s = np.array(n.get('scale', (1, 1, 1)), float)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m[:3, :3] = r * s; m[:3, 3] = n.get('translation', (0, 0, 0)); return m


def meshes(path):
    """yields (name, extras of the node, points in metres with Z up, triangles)"""
    doc, blob = read(path); par = {}
    for i, n in enumerate(doc['nodes']):
        for c in n.get('children', ()): par[c] = i
    for i, n in enumerate(doc['nodes']):
        if 'mesh' not in n: continue
        m, k = matrix(n), i
        while k in par: k = par[k]; m = matrix(doc['nodes'][k]) @ m
        vs, fs, at = [], [], 0
        for p in doc['meshes'][n['mesh']]['primitives']:
            v = accessor(doc, blob, p['attributes']['POSITION']).astype(float); f = accessor(doc, blob, p['indices']).astype(np.int64).reshape(-1, 3)
            vs.append(v); fs.append(f + at); at += len(v)
        v = np.concatenate(vs) @ m[:3, :3].T + m[:3, 3]; f = np.concatenate(fs)
        if np.linalg.det(m[:3, :3]) < 0: f = f[:, ::-1]
        yield n.get('name', str(i)), {**doc['meshes'][n['mesh']].get('extras', {}), **n.get('extras', {})}, np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1), f
