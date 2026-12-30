"""The four new parts: closed cords and ganglia from knots.py, written the way models/body/nerves writes its own (one object per part, 'part' and 'kind'),
as nerve-net.glb. python3 solids.py makes it again; with "trial" it is also put into the trial page web/_net/."""
try: import bpy
except ImportError: bpy = None
import json, os, struct, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def write_glb(source, out):
    """inside Blender: one smooth object per part, in metres, in the body's frame (as in models/body/nerves/build.py)"""
    bpy.ops.wm.read_factory_settings(use_empty=True); data = np.load(source)
    paint = bpy.data.materials.new('nerve'); look = paint.node_tree.nodes['Principled BSDF'].inputs
    look['Base Color'].default_value = (.807, .624, .223, 1); look['Roughness'].default_value = .45
    for pid in data['parts']:
        me = bpy.data.meshes.new(pid); me.from_pydata(data[f'{pid}/v'].tolist(), [], data[f'{pid}/f'].tolist()); me.shade_smooth(); me.materials.append(paint)
        ob = bpy.data.objects.new(pid, me); ob['part'] = str(pid); ob['kind'] = 'nerve'; bpy.context.scene.collection.objects.link(ob)
        assert not me.validate(), pid
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_yup=True, export_extras=True, export_texcoords=False, export_normals=True, export_animations=False, export_draco_mesh_compression_enable=False)


def meshes():
    sys.path.insert(0, HERE)
    import knots
    from body import geom
    parts = {}
    for k in knots.knots():
        if k['big']: continue                                                                       # a thread of the net, not a solid
        L = geom.arc(k['p'])[-1]; u = np.linspace(0, 1, max(4, int(np.ceil(L / k['step'])) + 1)); u = (1 - np.cos(np.pi * u)) / 2 if k['sides'] > 6 else u; v, f = geom.tube(k['p'], k['a'], k['b'], k['wide'], k['sides'], u); V, F = parts.setdefault(k['part'], ([], [])); F.append(f + sum(len(x) for x in V)); V.append(v)
    return {k: (np.vstack(V), np.vstack(F)) for k, (V, F) in parts.items()}


def make():
    M = meshes(); src, out = HERE + '/cache/solids.npz', HERE + '/nerve-net.glb'; data = dict(parts=np.array(list(M)), **{f'{k}/v': (v / 1000).astype(np.float32) for k, (v, f) in M.items()}, **{f'{k}/f': f.astype(np.int32) for k, (v, f) in M.items()})
    n = sum(len(f) for _, f in M.values()); assert n <= 6000, n
    if os.path.exists(src) and os.path.exists(out):                                                # nothing new: Blender need not run
        old = np.load(src)
        if set(old.files) == set(data) and all(np.array_equal(old[k], data[k]) for k in data): return n
    np.savez(src, **data); subprocess.run([ROOT + '/tools/blender-run.sh', '-P', HERE + '/solids.py', '--', src, out], check=True, stdout=subprocess.DEVNULL); return n


def glb(p):
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]


def drawn():
    """the nerves as the page draws them (their solids cut corners that the middle lines go round): a function that gives the way from each point to
    the nearest of them, nothing for a point inside one"""
    sys.path.insert(0, HERE)
    from scipy.spatial import cKDTree
    from body import bp3d, geom
    from skin import EYE
    J, B = glb(ROOT + '/models/body/nerves/nerves.glb'); shapes = list(meshes().values()) + [(v * 1000, f) for v, f in (bp3d.arrays([k]) for ids in EYE.values() for k in ids)]
    def read(i, wide): a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; assert v.get('byteStride', 12) == 12; return np.frombuffer(B, {5126: '<f4', 5125: '<u4', 5123: '<u2'}[a['componentType']], a['count'] * wide, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, 3)
    for m in J['meshes']:
        for p in m['primitives']: v = read(p['attributes']['POSITION'], 3) * 1000.; shapes.append((np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1), read(p['indices'], 1).astype(int)))
    P, T, C, at = [], [], [], 0
    for v, f in shapes:
        ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; f, ar = f[ar > 1e-7], ar[ar > 1e-7]; p, i = geom.scatter(v, f, ar, .8); P.append(p); T.append(i + at); C.append(v[f]); at += len(f)
    tree, T, A = cKDTree(np.vstack(P)), np.concatenate(T), np.vstack(C); box = [(c.min((0, 1)), c.max((0, 1))) for c in C]
    def within(q, c):
        a, b, c = (c[:, k] - q for k in range(3)); la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))                       # the angle under which the point sees the shape
        return abs(np.arctan2((a * np.cross(b, c)).sum(1), la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb).sum()) > np.pi
    def way(q):
        c = A[T[tree.query(q, k=6)[1]]]; d, g, _ = geom._closest(q, c[:, :, 0], c[:, :, 1], c[:, :, 2], np.ones((len(q), 6, 7, 3), np.float32)); out = -g * d[:, None]
        for i in np.flatnonzero(np.abs(d) > .02): out[i] *= not any((q[i] > lo).all() and (q[i] < hi).all() and within(q[i], c) for (lo, hi), c in zip(box, C))
        return out
    return way


def trial():
    """the trial page web/_net/: the model and list of web/_trial/ with the nerves as they are now and the four new parts"""
    page = ROOT + '/web/_net/'
    J, B = glb(ROOT + '/web/_trial/model.glb'); B = B[:J['buffers'][0]['byteLength']]; mat = next(i for i, m in enumerate(J['materials']) if m['name'] == 'nerve'); place = {o.get('name'): o for o in J['nodes']}; new = []
    for f in (ROOT + '/models/body/nerves/nerves.glb', HERE + '/nerve-net.glb'):
        j, b = glb(f); B += b'\0' * (-len(B) % 4); base, nv, na = len(B), len(J['bufferViews']), len(J['accessors'])
        J['bufferViews'] += [{**v, 'buffer': 0, 'byteOffset': v.get('byteOffset', 0) + base} for v in j['bufferViews']]; J['accessors'] += [{**a, 'bufferView': a['bufferView'] + nv} for a in j['accessors']]; B += b[:j['buffers'][0]['byteLength']]
        for o in j['nodes']:
            P = [{'attributes': {k: i + na for k, i in p['attributes'].items() if k in ('POSITION', 'NORMAL')}, 'indices': p['indices'] + na, 'material': mat, 'mode': 4} for p in j['meshes'][o['mesh']]['primitives']]; J['meshes'].append({'name': o['name'], 'primitives': P})
            if o['name'] in place: place[o['name']]['mesh'] = len(J['meshes']) - 1
            else: J['nodes'].append({'name': o['name'], 'mesh': len(J['meshes']) - 1, 'extras': {'part': o['name']}}); J['scenes'][0]['nodes'].append(len(J['nodes']) - 1); new.append(o['name'])
    B += b'\0' * (-len(B) % 4); J['buffers'] = [{'byteLength': len(B)}]; t = json.dumps(J, separators=(',', ':')).encode(); t += b' ' * (-len(t) % 4)
    open(page + 'model.glb', 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(t) + len(B)) + struct.pack('<II', len(t), 0x4E4F534A) + t + struct.pack('<II', len(B), 0x004E4942) + B)
    m = json.load(open(ROOT + '/web/_trial/manifest.json')); m['threads'] = {'file': 'threads.glb', 'system': 'nervous'}; f = HERE + '/parts.json'; texts = json.load(open(f)) if os.path.exists(f) else [dict(id=i, name=i, systems=['nervous'], facts=[], sources=[]) for i in new]; f = HERE + '/sources.json'; known = {s['id'] for s in m['sources']}
    if os.path.exists(f): m['sources'] += [{k: s[k] for k in m['sources'][0] if k in s} for s in json.load(open(f)) if s['id'] not in known]; known = {s['id'] for s in m['sources']}
    for p in texts: m['parts'].append({k: v for k, v in p.items() if k != 'kind'} | {'facts': [{**x, 'source': x['source'] if x['source'] in known else m['sources'][0]['id']} for x in p['facts']], 'sources': [x for x in p['sources'] if x in known]})
    json.dump(m, open(page + 'manifest.json', 'w'), ensure_ascii=False)


if __name__ == '__main__' and bpy: write_glb(*sys.argv[sys.argv.index('--') + 1:])
elif __name__ == '__main__':
    print(make(), 'triangles')
    if 'trial' in sys.argv: trial(); print('put into web/_net')
