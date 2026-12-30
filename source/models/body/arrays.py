"""What the steps of a model hand on to each other, as plain files of numbers. For every point: where it is (v), which
way the finely sculpted surface faces there (n), how hollow it is (h), how far it has turned into the tissue's second
kind, such as muscle into tendon (t, 0 to 1), which way its fibres run (d), and its place in the tissue's image, if it
has one (u, 0 to 1 from the lower left). Then the triangles (f).
-1 in t and nothing in d mean that nobody has said: build.py works those out for muscles by rule.
"""
import json, os
import bpy
import numpy as np


def weld(v, f, *more):
    """Join points that share a place (to 0.01 mm), drop triangles that vanish by it. `more` holds other numbers per
    point, which are averaged; None passes through."""
    key, inverse = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    f = inverse[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    count = np.bincount(inverse)
    mean = lambda x: np.bincount(inverse, weights=x) / count
    return key / 1e5, f, *(x if x is None else mean(x) if x.ndim == 1 else np.stack([mean(c) for c in x.T], 1) for x in more)


def without_crumbs(v, f):
    """Without the loose slivers (under 2 mm2 and under a hundredth of the shape's largest piece) that some shapes of the
    source have, up to 19 cm from where they belong. One sees nothing of them, but they stretch the bounds of the shape."""
    piece, e = np.arange(len(v)), np.concatenate([f[:, :2], f[:, 1:]])
    while True:  # points that a triangle joins get the lowest number among them
        a, b = piece[e[:, 0]], piece[e[:, 1]]
        if (a == b).all():
            break
        np.minimum.at(piece, np.maximum(a, b), np.minimum(a, b))
        while (piece[piece] != piece).any():
            piece = piece[piece]
    of = piece[f[:, 0]]
    area = np.bincount(of, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2, len(v))
    f = f[area[of] >= min(2e-6, area.max() / 100)]
    used, f = np.unique(f, return_inverse=True)
    return v[used], f.reshape(-1, 3)


def meshes(path):
    """Every mesh of a .glb file as (object, points in metres with Z up, triangles)."""
    there = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    for ob in sorted(set(bpy.data.objects) - there, key=lambda o: o.name):
        if ob.type != 'MESH':
            continue
        me = ob.data
        me.calc_loop_triangles()
        v, f = np.empty(len(me.vertices) * 3), np.empty(len(me.loop_triangles) * 3, np.int32)
        me.vertices.foreach_get('co', v)
        me.loop_triangles.foreach_get('vertices', f)
        turn = np.array(ob.matrix_world)
        yield ob, v.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3], f.reshape(-1, 3)


class Arrays:
    def __init__(self):
        self.v, self.n, self.h, self.t, self.d, self.u, self.f, self.index = [], [], [], [], [], [], [], {}

    def add(self, sid, pid, material, v, f, second=None, fibre=None, uv=None, normal=None):
        """One shape of a part. `second`, `fibre` and `uv` are t, d and u above; `normal` is n where it is known better
        than this shape can tell, as for a piece cut from a larger surface."""
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        cross = np.cross(b - a, c - a)
        n = np.stack([np.bincount(f.ravel(), weights=np.repeat(cross[:, k], 3), minlength=len(v)) for k in range(3)], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
        n = n if normal is None else normal
        # How hollow it is: whether the neighbours of a point stand above it (> 0, a crease) or below (< 0, a ridge).
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        way = v[e[:, 1]] - v[e[:, 0]]
        rise = np.einsum('ij,ij->i', n[e[:, 0]], way) / np.linalg.norm(way, axis=1).clip(1e-12)
        count = np.bincount(e[:, 0], minlength=len(v)).clip(1)
        hollow = np.bincount(e[:, 0], weights=rise, minlength=len(v)) / count
        hollow = (hollow + np.bincount(e[:, 0], weights=hollow[e[:, 1]], minlength=len(v)) / count) / 2
        area, volume = np.linalg.norm(cross, axis=1).sum() / 2, abs(np.einsum('ij,ij->', a, np.cross(b, c)) / 6)
        at = sum(map(len, self.v)), sum(map(len, self.f))
        self.index[sid] = {'part': pid, 'material': material, 'v': [at[0], len(v)], 'f': [at[1], len(f)], 'area': area, 'volume': volume}
        self.v.append(v); self.n.append(n); self.h.append(hollow); self.f.append(f)
        self.t.append(np.full(len(v), -1.) if second is None else second)
        self.d.append(np.zeros((len(v), 3)) if fibre is None else fibre)
        self.u.append(np.zeros((len(v), 2)) if uv is None else uv)

    def save(self, folder, parts):
        """`parts` says what each part is: {id: {'name', 'systems', ...}}."""
        os.makedirs(folder, exist_ok=True)
        for name in 'vnhtdu':
            np.concatenate(getattr(self, name)).astype('<f4').tofile(f'{folder}/{name}.bin')
        np.concatenate(self.f).astype('<u4').tofile(f'{folder}/f.bin')
        json.dump(self.index, open(f'{folder}/welded.json', 'w'))
        json.dump(parts, open(f'{folder}/parts.json', 'w'), indent=1)
        print(f'PREPARED {len(self.index)} shapes, {sum(map(len, self.v))} points, {sum(map(len, self.f))} triangles')
