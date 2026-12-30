"""Mends the vessels of the trunk, arms and legs that reviewers found broken off, misplaced or missing. Runs the stages one after another (each sees what the ones before it made) and writes
vessel-mends.glb (new objects, one for each part), parts.json, sources.json, reshaped.npz and, for another piece, for-the-team.npz. About 20 minutes; `python3 build.py file` only puts the files together again."""
import glob, importlib, sys, time
from kit import *
from texts import PARTS, SOURCES
STAGES = ('shin', 'knee', 'thigh', 'skinleg', 'shoulder', 'hand', 'ribs', 'lumbar', 'heart', 'joins', 'rest', 'second', 'team')
RGB = {'artery': (.72, .13, .1), 'vein': (.16, .27, .62)}


def normals(v, f):
    """smooth normals, every face weighed by its angle at the point"""
    T = v[f]; n = unit(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])); out = np.zeros_like(v)
    for k in range(3): a, b = unit(T[:, (k + 1) % 3] - T[:, k]), unit(T[:, (k + 2) % 3] - T[:, k]); np.add.at(out, f[:, k], n * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None])
    return unit(out)


def write_glb(parts, path):
    """plain glTF: y up, so (x, z, -y); nothing compressed, no transforms"""
    up = lambda x: np.stack([x[:, 0], x[:, 2], -x[:, 1]], 1).astype('<f4'); blob, views, acc, meshes, nodes = b'', [], [], [], []; kinds = sorted({k for _, _, k in parts.values()})
    def put(a, target, **more):
        nonlocal blob
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target)); acc.append(dict(bufferView=len(views) - 1, count=len(a) if a.ndim > 1 else a.size, **more)); blob += a.tobytes(); blob += b'\0' * (-len(blob) % 4); return len(acc) - 1
    for name, (v, f, kind) in parts.items():
        p = up(v / 1000); at = dict(POSITION=put(p, 34962, componentType=5126, type='VEC3', min=p.min(0).tolist(), max=p.max(0).tolist()), NORMAL=put(up(normals(v, f)), 34962, componentType=5126, type='VEC3'))
        meshes.append(dict(name=name, primitives=[dict(attributes=at, indices=put(f.ravel().astype('<u2'), 34963, componentType=5123, type='SCALAR'), material=kinds.index(kind), mode=4)])); nodes.append(dict(name=name, mesh=len(meshes) - 1, extras=dict(part=name, kind=kind)))
    g = dict(asset=dict(version='2.0', generator='models/body/vessel-mends/build.py'), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(blob))],
             materials=[dict(name=k, pbrMetallicRoughness=dict(baseColorFactor=[*RGB[k], 1], metallicFactor=0, roughnessFactor=.45)) for k in kinds])
    j = json.dumps(g, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
    with open(path, 'wb') as h: h.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + len(blob), len(j), 0x4E4F534A) + j + struct.pack('<II', len(blob), 0x004E4942) + blob)


def file():
    LIMIT[0] = '~'; M = made(); gone = {}; new_, shapes = {}, {}
    for k, (v, f, kind, part) in sorted(M.items()):
        if k.startswith('new:'): new_.setdefault(part, []).append((v, f, kind))
        elif len(f): v, f = unflat(v, f); shapes[k + '|v'], shapes[k + '|f'] = (v / 1000).astype(np.float32), f.astype(np.int32)
        else: gone.setdefault(part, []).append(k)
    held = [k for k in M if not k.startswith('new:') and held_by(k)]; assert not held, ('held by another piece', held); np.savez_compressed(HERE + '/reshaped.npz', **shapes)
    objects = {p: (*joined([(v, f) for v, f, _ in L]), L[0][2]) for p, L in new_.items()}; assert set(objects) == set(PARTS) and set(gone) <= set(PARTS), (set(objects) ^ set(PARTS), gone); objects = {p: objects[p] for p in PARTS}
    write_glb(objects, HERE + '/vessel-mends.glb'); used = {s for p in PARTS.values() for s in p['sources']}; assert used <= {s['id'] for s in SOURCES}, used
    json.dump([dict(id=i, name=p['name'], systems=['circulatory'], kind=objects[i][2], status='schematic', note=p['note'], facts=[], sources=p['sources'], in_place_of=gone.get(i, [])) for i, p in PARTS.items()], open(HERE + '/parts.json', 'w'), indent=1); json.dump(SOURCES, open(HERE + '/sources.json', 'w'), indent=1)
    print(len(objects), 'objects,', sum(len(f) for _, f, _ in objects.values()), 'triangles;', len(shapes) // 2, 'shapes reshaped; replaced', gone)


if __name__ == '__main__':
    if sys.argv[1:] != ['file']:
        for d in ('reshaped', 'new'): [os.remove(n) for n in glob.glob(f'{glob.escape(HERE)}/tmp/{d}/*.npz')]
        W = world()
        for s in STAGES: t = time.time(); print('==', s, flush=True); importlib.import_module('s_' + s).run(W); print(f'   {time.time() - t:.0f} s', flush=True)
    file()
