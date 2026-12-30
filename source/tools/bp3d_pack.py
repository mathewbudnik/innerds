"""Read every shape of a BodyParts3D archive into three plain arrays, so that Blender can load any of them at once.

    python3 -I tools/bp3d_pack.py <archive.zip> <out folder>

Writes verts.npy (float32, millimetres), faces.npy (int32, triangles counted from each shape's own first vertex) and
index.json ({element id: [first vertex, vertices, first face, faces]}). Only shapes are read; nothing is unpacked.
"""
import json, os, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ARCHIVE, OUT = sys.argv[1:3]


def read(names):
    out = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in names:
            data = z.read(name)
            v = np.array(b' '.join(re.findall(rb'^v ([^\r\n]+)', data, re.M)).split(), dtype=np.float32).reshape(-1, 3)
            corners = re.findall(rb'^f ([^\r\n]+)', data, re.M)
            f = np.array([[int(c.split(b'/')[0]) for c in line.split()[:3]] for line in corners], dtype=np.int32).reshape(-1, 3) - 1
            assert len(f) and f.min() >= 0 and f.max() < len(v), name
            assert all(len(line.split()) == 3 for line in corners), f'{name} has faces that are not triangles'
            out.append((os.path.basename(name)[:-4], v, f))
    return out


if __name__ == '__main__':
    with zipfile.ZipFile(ARCHIVE) as z:
        names = sorted(n for n in z.namelist() if re.fullmatch(r'(?:.*/)?FJ\d+[A-Z]*\.obj', n))
    with ProcessPoolExecutor(6) as pool:
        shapes = sorted((s for chunk in pool.map(read, [names[i::24] for i in range(24)]) for s in chunk), key=lambda s: s[0])
    index, at_v, at_f = {}, 0, 0
    for name, v, f in shapes:
        index[name] = [at_v, len(v), at_f, len(f)]
        at_v += len(v)
        at_f += len(f)
    os.makedirs(OUT, exist_ok=True)
    np.save(f'{OUT}/verts.npy', np.concatenate([s[1] for s in shapes]))
    np.save(f'{OUT}/faces.npy', np.concatenate([s[2] for s in shapes]))
    json.dump(index, open(f'{OUT}/index.json', 'w'))
    print(len(shapes), 'shapes', at_v, 'vertices', at_f, 'triangles')
