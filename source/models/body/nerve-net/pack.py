"""Writes the fine branches of the nerves as a .glb of lines, which the page draws as threads (web/kit/threads.js).

    python3 models/body/nerve-net/pack.py [net.npz] [out.glb]        (else net.npz beside this file, and web/body/threads.glb)

net.npz: points  (n, 3)  metres, body axes (+X the body's left, -Y front, +Z up), each thread's points in a row
         radius  (n,)    metres
         starts  (m,)    number of the first point of each thread; a thread that branches off starts with a point on its parent
         part    (m,)    id of the nerve on the map that the thread belongs to
         inner   (m,)    true for threads to the organs and into the walls of the trunk; they get a line set of their own, marked "inner", which the page may keep back from afar
Positions are kept to 0.03 mm (16 bits over 2 m), radii to 0.01 mm.
"""
import json, os, struct, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
source, out = (sys.argv[1:] + [None, None])[:2]
net = np.load(source or f'{HERE}/net.npz'); p, r, starts, part, inner = net['points'], net['radius'], net['starts'], net['part'], net['inner']
assert starts[0] == 0 and (np.diff(starts) > 1).all() and len(p) - starts[-1] > 1, 'every thread needs two points'
ends = np.r_[starts[1:], len(p)]; of = np.repeat(np.arange(len(starts)), ends - starts)
q = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)                                       # to the axes of glTF, Y up
low, span = q.min(0), float((q.max(0) - q.min(0)).max()); steps = np.round((q - low) / span * 65535).astype(np.uint16)
blob, views, accessors, meshes, nodes = bytearray(), [], [], [], []


def put(a, kind, target, **more):
    while len(blob) % 4: blob.append(0)
    views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': a.nbytes, 'target': target, **({'byteStride': a.strides[0]} if target == 34962 else {})}); blob.extend(a.tobytes())
    accessors.append({'bufferView': len(views) - 1, 'componentType': {'uint16': 5123, 'uint32': 5125}[a.dtype.name], 'count': len(a), 'type': kind, **more}); return len(accessors) - 1


for pid, deep in sorted(set(zip(part.tolist(), inner.tolist()))):
    mine = (part[of] == pid) & (inner[of] == deep); new = np.cumsum(mine) - 1; v = np.zeros((mine.sum(), 4), np.uint16); v[:, :3] = steps[mine]
    first = np.flatnonzero(mine[:-1] & mine[1:] & (of[1:] == of[:-1])); lines = np.stack([new[first], new[first + 1]], 1).ravel()
    wide = np.zeros((mine.sum(), 2), np.uint16); wide[:, 0] = np.clip(np.round(r[mine] * 1e5), 1, 65535)
    at = put(v, 'VEC3', 34962, normalized=True, min=(v[:, :3].min(0) / 65535).tolist(), max=(v[:, :3].max(0) / 65535).tolist())
    meshes.append({'name': pid, 'primitives': [{'mode': 1, 'attributes': {'POSITION': at, '_RADIUS': put(wide, 'SCALAR', 34962)}, 'indices': put(lines.astype(np.uint16 if len(v) < 65535 else np.uint32), 'SCALAR', 34963)}]})
    nodes.append({'name': pid, 'mesh': len(meshes) - 1, 'translation': low.tolist(), 'scale': [span] * 3, 'extras': {'part': pid, **({'inner': True} if deep else {})}})
tree = json.dumps({'asset': {'version': '2.0', 'generator': 'pack.py'}, 'extensionsUsed': ['KHR_mesh_quantization'], 'extensionsRequired': ['KHR_mesh_quantization'], 'scene': 0, 'scenes': [{'nodes': list(range(len(nodes)))}],
                   'nodes': nodes, 'meshes': meshes, 'accessors': accessors, 'bufferViews': views, 'buffers': [{'byteLength': len(blob)}]}).encode()
tree += b' ' * (-len(tree) % 4); blob += b'\0' * (-len(blob) % 4); out = out or f'{ROOT}/web/body/threads.glb'
with open(out + '.new', 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(tree) + len(blob)) + struct.pack('<I4s', len(tree), b'JSON') + tree + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
os.replace(out + '.new', out)
length = np.linalg.norm(np.diff(p, axis=0), axis=1)[of[1:] == of[:-1]].sum()
print(f'{len(starts)} threads, {len(p)} points, {length:.0f} m, {len(set(part))} nerves in {len(nodes)} sets, {os.path.getsize(out) / 1e6:.2f} MB -> {os.path.relpath(out, ROOT)}')
