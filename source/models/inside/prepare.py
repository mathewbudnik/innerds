"""Step 1 of an organ one can look into: take its meshes from the Human Reference Atlas and sort them into parts, or
model them from measurements, or both, and write the arrays for the steps it shares with the body (models/body/simplify.mjs, models/body/build.py).

    tools/blender-run.sh -P models/inside/prepare.py -- <organ>        writes models/inside/<organ>/tmp

models/inside/<organ>/parts.py says what the organ is made of:
  SOURCES   folders in research/body/atlas
  RULES     (pattern, part id, name, group, tissue), read from the top, matched against a mesh's whole name without
            its "VH_M_" or "Allen_"; an id of None leaves the mesh out on purpose, and the name says why
  TISSUE    {tissue: [sRGB colour, roughness, opacity]} for tissues models/body/build.py does not know
  CREDIT    the credit line that goes into the model file
  make(add)  optional: parts modelled here. Calls add(part id, name, group, tissue, v, f, second, fibre, uv, normal) for
             each shape, in metres; the last four may be left out (see models/body/arrays.py)
  shape(mesh, part, tissue, v, f)   optional: what to make of a mesh instead of taking it as it is. Gives back a list
            of (tissue, v, f, second, fibre): points in metres, triangles, and per point how far it has turned into
            the tissue's second colour (0 to 1, or None) and which way its strands run (or None)
"""
import glob, json, os, re, sys

ROOT, organ = os.getcwd(), sys.argv[sys.argv.index('--') + 1]
sys.path[:0] = [f'{ROOT}/models/inside/{organ}', f'{ROOT}/models/inside', f'{ROOT}/models/body']
import numpy as np  # noqa: E402
import parts as conf  # noqa: E402
from arrays import Arrays, meshes, weld  # noqa: E402


def inside_out(v, f):
    a, b, c = (v[f[:, k]] - v.mean(0) for k in range(3))
    return np.einsum('ij,ij->', a, np.cross(b, c)) < 0


def closed(f):
    e = np.sort(np.concatenate([f[:, :2], f[:, 1:], f[:, [2, 0]]]), 1)
    return (np.unique(e, axis=0, return_counts=True)[1] == 2).all()


arrays, listed, left_out, forgotten = Arrays(), {}, [], []
for folder in conf.SOURCES:
    for ob, v, f in meshes(glob.glob(f'{ROOT}/research/body/atlas/{folder}/*.glb')[0]):
        mesh = re.sub(r'^(VH_M_|Allen_)+|\.\d+$', '', ob.name)
        rule = next((r for r in conf.RULES if re.fullmatch(r[0], mesh)), None)
        if not rule or rule[1] is None:
            (left_out if rule else forgotten).append(mesh)
            continue
        pattern, pid, name, group, tissue = rule
        v, f = weld(v, f)
        f = f[:, ::-1] if inside_out(v, f) else f
        for i, (kind, v2, f2, second, fibre) in enumerate(conf.shape(mesh, pid, tissue, v, f) if hasattr(conf, 'shape') else [(tissue, v, f, None, None)]):
            arrays.add(f'{mesh}:{i}', pid, kind, v2, f2, second, fibre)
        listed.setdefault(pid, {'name': name, 'systems': [group]})
assert not forgotten, f'no rule for {forgotten}'
if hasattr(conf, 'make'):
    count = {}

    def add(pid, name, group, tissue, v, f, second=None, fibre=None, uv=None, normal=None):
        assert not closed(f) or not inside_out(v, f), f'{pid} ({tissue}) is inside out'
        count[pid] = count.get(pid, 0) + 1
        arrays.add(f'{pid}:{count[pid]}', pid, tissue, v, f, second, fibre, uv, normal)
        listed.setdefault(pid, {'name': name, 'systems': [group]})
    conf.make(add)
tmp = f'{ROOT}/models/inside/{organ}/tmp'
arrays.save(tmp, listed)
json.dump(getattr(conf, 'TISSUE', {}), open(f'{tmp}/tissue.json', 'w'))
json.dump(conf.CREDIT, open(f'{tmp}/credit.json', 'w'))
print('PARTS', len(listed), listed.keys(), '; left out on purpose:', left_out)
