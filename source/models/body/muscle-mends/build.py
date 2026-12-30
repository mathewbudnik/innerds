"""Muscles the reviewers found missing, misplaced or broken off, put right in the body's own frame (mm here, metres in the files).

    python3 build.py                 every step, then the files of the piece (five to eight minutes)
    python3 build.py nape ribs ...   only these steps (each keeps its result in tmp/out/<step>.npz), then the files from what is there
    python3 build.py files           only the files

Steps that move shapes of the source: nape (B2), platysma (B11), tendons (B16, B17). Steps that make new ones: ribs (B3), foot (B13, B14),
multifidus (B15), fingers (B16), linea (B23); some of these also bend their neighbours out of the way. The files: muscle-mends.glb (the new
ones), reshaped.npz (the moved ones), parts.json, sources.json. What each step rests on is in sources.json, what is left open in NOTES.md.
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

try:
    import bpy
except ImportError:
    bpy = None
if bpy:  # this script calls itself at the end, inside Blender, to write the new objects
    bpy.ops.wm.read_factory_settings(use_empty=True)
    made = np.load(f'{HERE}/tmp/new.npz')
    for name in sorted({k.rsplit('|', 1)[0] for k in made.files}):
        kind, pid = name.split('|')
        me = bpy.data.meshes.new(pid)
        me.from_pydata((made[name + '|v'] / 1000).tolist(), [], made[name + '|f'].tolist())
        assert not me.validate(), pid
        me.shade_smooth()
        if kind == 'muscle':  # red: how far each point has become tendon
            t = made[name + '|t']
            paint = me.color_attributes.new('tendon', 'FLOAT_COLOR', 'POINT')
            paint.data.foreach_set('color', np.stack([t, 0 * t, 0 * t, 0 * t + 1], 1).astype(np.float32).ravel())
            me.color_attributes.active_color = paint
        ob = bpy.data.objects.new(pid, me)
        ob['part'], ob['kind'] = pid, kind
        bpy.context.scene.collection.objects.link(ob)
    bpy.ops.export_scene.gltf(filepath=f'{HERE}/muscle-mends.glb', export_format='GLB', export_yup=True, export_extras=True, export_normals=True, export_texcoords=False,
                              export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_materials='NONE', export_draco_mesh_compression_enable=False, export_animations=False,
                              export_copyright='Modelled to fit the bones and muscles of BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International')
    sys.exit(0)

from scipy import ndimage as nd  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402
from scipy.sparse import csgraph  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

import kit as K  # noqa: E402
import over  # noqa: E402
from kit import A, ease  # noqa: E402

OUT = f'{HERE}/tmp/out'


# ---------------------------------------------------------------------------------------------------- B2: the nape
def drape(need, rounds=400, sigma=2.5):
    """the least bulging smooth field that is nowhere below `need` (nan: no demand)"""
    need = np.where(np.isfinite(need), need, 0).clip(0)
    u = need.copy()
    for _ in range(rounds):
        u = np.maximum(need, nd.gaussian_filter(u, sigma, mode='constant'))
    for _ in range(6):  # take the edge off the crests without losing height
        u = nd.gaussian_filter(u, sigma, mode='constant')
        u += nd.gaussian_filter(nd.maximum_filter((need - u).clip(0), 7), sigma, mode='constant')
    return u


def filled(m):
    """the nearest known value where a map has none"""
    i = nd.distance_transform_edt(~np.isfinite(m), return_distances=False, return_indices=True)
    return m[tuple(i)]


def nape():
    """The deep muscles of the nape and the tip of the axis stay where they are: they run straight between their bones. What covers them
    is drawn back over them in the right order, and the trapezius, four times too thick up here, gives most of the room."""
    lo, step, shape = (-66., 1366.), .75, (177, 193)
    X, Z = np.meshgrid(lo[0] + step * np.arange(shape[0]), lo[1] + step * np.arange(shape[1]), indexing='ij')
    H = lambda v, f: K.heights(v, f, (0, 2), lo, step, shape)
    at = lambda m, v: nd.map_coordinates(m, [(v[:, 0] - lo[0]) / step, (v[:, 2] - lo[1]) / step], order=1, mode='nearest')
    vertebrae = ['axis', 'atlas', 'third-cervical-vertebra', 'fourth-cervical-vertebra', 'fifth-cervical-vertebra', 'sixth-cervical-vertebra']
    deep = H(*K.part(['left-suboccipital-muscles', 'right-suboccipital-muscles', 'deep-spine-muscles', *vertebrae]))[0]
    spinalis = H(*K.joined([K.shape(s) for s in ('FJ1543', 'FJ1543M')]))[0]
    deep = np.fmax(deep, np.where(Z > 1400, spinalis, np.nan))
    gap, out, under = .35, {}, deep
    fade = ease(Z, 1396, 1412)  # below the third vertebra nothing moves
    for name, sids, thin in (('semispinalis', ('FJ1538M', 'FJ1538'), None), ('splenius', ('FJ1545M', 'FJ1545'), None), ('trapezius', ('FJ1521M', 'FJ1521'), 1)):
        old = {s: K.source(s) for s in sids}
        if name == 'semispinalis':  # its triangles, up to 25 mm long, would cut through the round cords beneath
            old = {s: K.finer(v, f, lambda p: p[:, 2] > 1432, 6) for s, (v, f) in old.items()}
        back, front = H(*K.joined(old.values()))
        thick = back - front
        new = thick
        if thin:  # 1.6 mm two centimetres beside the fourth vertebra in living necks; 6 to 8 mm in the source
            share = ease(Z, 1398, 1424) * ease(-Z, -1486, -1464) * ease(-abs(X), -37, -27)
            new = thick - share * .72 * (thick - 2.2).clip(0)
        grip = 1 if thin else ease(-Z, -1491, -1483)  # where it holds on to the skull it stays
        ahead = drape((under + gap - front) * fade * grip) * grip
        behind = ahead + nd.gaussian_filter(filled(new - thick), 2)
        F, B, a, b = filled(front), filled(back), ahead, behind
        now = []
        for s, (v, f) in old.items():
            f0, b0 = at(F, v), at(B, v)
            u = np.clip((v[:, 1] - f0) / (b0 - f0).clip(.4), 0, 1)
            w = v.copy()
            w[:, 1] += (1 - u) * at(a, v) + u * at(b, v)
            if name == 'semispinalis':  # and back to about its old weight, below as it was
                w, f = K.thinned(w, f, 2300, apart=np.where(v[:, 2] > 1420, -1, np.arange(len(v))), sliver=.04)
            out[s] = w, f
            now.append((w, f))
        under = np.fmax(under, H(*K.joined(now))[0])
        print(f'  {name}: front moved back by up to {np.nanmax(np.where(np.isfinite(front), ahead, np.nan)):.1f} mm, back by {np.nanmin(np.where(np.isfinite(front), behind, np.nan)):.1f} to {np.nanmax(np.where(np.isfinite(front), behind, np.nan)):.1f} mm')
    return {'reshaped': out}


# --------------------------------------------------------------------------- B3: inner rib muscles of spaces 1 and 2
AXIS = A(0, -85)  # an upright axis in the middle of the chest: half planes round it cut the upper ribs one after the other


def half_plane(v, f, turn):
    """where the half plane at `turn` degrees (0 front, 90 left side) cuts a mesh: points as (distance from the axis, height)"""
    from look import outline
    r = A(np.sin(np.radians(turn)), -np.cos(np.radians(turn)), 0)
    seg = outline(v, f, np.cross(r, (0, 0, 1)), A(*AXIS, 0)).reshape(-1, 3)
    q = np.stack([(seg - A(*AXIS, 0)) @ r, seg[:, 2]], 1)
    return q[q[:, 0] > 0], r


def ribs():
    """One sheet for each space, from the breastbone to the angle of the ribs, under the outer rib muscles and over the vessels and the nerve that
    run along the lower edge of the upper rib."""
    new, rng = {}, np.random.default_rng(3)
    for name in ('left', 'right'):
        S = K.Side(name)
        cv, cf = S.part('rib-cartilages')
        own = K.pieces(cf, len(cv))
        bone = {i: S.part(f'{{s}}-rib-0{i}') for i in (1, 2, 3)}
        for i in bone:  # a rib with its cartilage: the one whose end touches it
            near = [np.min(K.cKDTree(bone[i][0]).query(cv[own == k])[0]) if (cv[own == k][:, 0] > 5).all() else 99 for k in range(own.max() + 1)]
            bone[i] = K.joined([bone[i], K.compact(cv, cf[own[cf[:, 0]] == int(np.argmin(near))])])
        sternum = S.part('sternum')
        outer = [S.solid('outer-intercostal-muscles', 1.0, lambda p: (p[:, 2] > 1318) & (p[:, 0] > 20)), S.solid(('{s}-pectoralis-major', '{s}-pectoralis-minor'))]
        inside = [S.solid(q, 1.0) for q in ('{s}-chest-wall-arteries', '{s}-chest-wall-veins', '{s}-intercostal-nerves', 'rib-arteries')]
        lung = S.solid('{s}-upper-lobe', 2.0)
        sheets = []
        for up, last in ((1, 128), (2, 132)):
            U, L = bone[up], bone[up + 1]
            grip = K.Solid(*K.joined([U, sternum]), 1.0), K.Solid(*K.joined([L, sternum]), 1.0)
            turns, top, low = [], [], []
            for t in np.arange(12 if up == 1 else 9, last + .1, 3.):
                a, r = half_plane(*(K.joined([U, sternum]) if up == 1 and t < 26 else U), t)
                b = half_plane(*L, t)[0]
                if len(a) < 6 or len(b) < 6:
                    continue
                if up == 1 and t < 26:  # beside the breastbone its edge is the upper border
                    a = a[a[:, 1] > b[:, 1].max()]
                g = K.unit(b.mean(0) - a.mean(0)) if t >= 26 or up > 1 else A(.45, -.9)
                for _ in range(3):  # the way across the gap, from edge to edge
                    p, q = a[np.argmax(a @ g)], b[np.argmin(b @ g)]
                    g = K.unit(g + K.unit(q - p))
                turns.append(t)
                top.append(A(*AXIS, 0) + r * p[0] + A(0, 0, p[1]))
                low.append(A(*AXIS, 0) + r * q[0] + A(0, 0, q[1]))
            top, low = np.array(top), np.array(low)
            for _ in range(4):
                top[1:-1], low[1:-1] = (.5 * x[1:-1] + .25 * (x[2:] + x[:-2]) for x in (top, low))
            M = top[:, None] + (low - top)[:, None] * np.linspace(0, 1, 7)[None, :, None]
            shape = M.shape[:2]

            def facing():
                n = K.unit(np.cross(np.gradient(M, axis=0), np.gradient(M, axis=1)))
                return n * np.sign((n[..., :2] * (M[..., :2] - AXIS)).sum(-1))[..., None]
            for _ in range(80):  # it finds its place between what lies outside and what lies inside
                n = facing()
                q, m = M.reshape(-1, 3), n.reshape(-1, 3)
                move = np.minimum((K.push_out(q, outer, 1.5, m) * m).sum(1), 0) + np.maximum((K.push_out(q, inside, 1.3, m) * m).sum(1), 0)
                move = move.reshape(shape)
                move[:, [0, -1]] *= .35
                M = M + nd.gaussian_filter(move, (1., .8), mode='nearest')[..., None] * n * .6
                M[1:-1, 1:-1] += .15 * (.25 * (M[2:, 1:-1] + M[:-2, 1:-1] + M[1:-1, 2:] + M[1:-1, :-2]) - M[1:-1, 1:-1])
            for row, bone_at, step in ((0, grip[0], 1), (-1, grip[1], -2)):  # its edges reach just into the bone
                d, g = bone_at(M[:, row])
                M[:, row] -= g * (d + .9)[:, None]
                M[:, step] = .5 * M[:, step] + .25 * (M[:, row] + M[:, step + (1 if step > 0 else -1)])
            d, g = S.solid('sternum', 1.5)(M.reshape(-1, 3))
            M += (g * (-.8 - d).clip(0)[:, None]).reshape(M.shape)
            if up == 1:  # the first space runs out in a point at the breastbone
                M[0] = M[0].mean(0) + np.linspace(-.17, .17, shape[1])[:, None] * (M[1, -1] - M[1, 0])
            n = facing()
            q = M.reshape(-1, 3)
            wide = np.linalg.norm(np.diff(M, axis=1), axis=2).sum(1)
            thick = np.interp(turns, (12, 30, 55, 100), (3.6, 3.8, 2.4, 2.0))  # 3.3 to 5.4 mm beside the breastbone in the living
            thick = np.minimum(thick, .4 * wide)[:, None] * np.ones(shape[1])  # thinner where the first space runs out at the breastbone
            a = np.minimum(thick / 2, (np.min([F(q, 12.)[0] for F in outer], 0).reshape(shape) - .25).clip(.3))
            b = np.minimum(thick - a, (np.min([F(q, 12.)[0] for F in inside + [lung]], 0).reshape(shape) - .25).clip(.3))
            a, b = (nd.gaussian_filter(x, (.8, .6), mode='nearest') for x in (a, b))
            # one closed skin. Its lines run as the fibers do, down and away from the breastbone; where it lies bare in front they are uneven ridges
            way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(M[:, 3], axis=0), axis=1))])
            gap = nd.gaussian_filter1d(wide, 2, mode='nearest')
            lean = lambda s: .8 * np.interp(s, way, gap)  # so far along the rib while it crosses the gap
            line, bare = [-.97 * lean(0)], 72
            while line[-1] + lean(line[-1]) < way[-1] - 2:
                line.append(line[-1] + (rng.uniform(.7, 1.7) if line[-1] < bare else 6))
            line = np.array(line)
            first = (-line / lean(0)).clip(0)[:, None]  # the first ones start at the breastbone, not at the rib
            x = first + (1 - first) * A(0, .16, .5, .84, 1)
            s = line[:, None] + lean(line)[:, None] * x
            i, j = np.interp(s, way, np.arange(len(way))), x * (shape[1] - 1)
            smooth = lambda m: nd.map_coordinates(m, [i, j], order=3, mode='nearest')
            c, m = (np.stack([smooth(g[..., k]) for k in range(3)], -1) for g in (M, n))
            edge = ease(np.minimum(x, 1 - x), 0, .15)
            high = rng.normal(0, .16, (len(line), 2)).clip(-.3, .3) @ np.stack([1 - A(0, .16, .5, .84, 1), A(0, .16, .5, .84, 1)])
            rings = np.concatenate([c + K.unit(m) * (smooth(a) * (.55 + .45 * edge) + high * edge * ease(-s, -bare - 8, -bare + 8))[..., None],
                                    (c - K.unit(m) * (smooth(b) * (.55 + .45 * edge))[..., None])[:, ::-1]], 1)
            own = np.zeros(rings.shape[:2], int)
            own[line < bare, :5] = 1 + np.arange((line < bare).sum() * 5).reshape(-1, 5)
            sheets.append(K.thinned(*K.ringed(rings, ('zip', 'zip')), 1000, apart=own.ravel()))
            print(f'  {name} space {up}: gap {gap.min():.0f} to {gap.max():.0f} mm, {(a + b).min():.1f} to {(a + b).max():.1f} mm thick')
        new[f'inner-intercostal-muscles|{name}'] = S.back(*K.joined(sheets))
    v, f = K.joined(new.values())
    print(f'  {len(f)} triangles')
    return {'muscle': {'inner-intercostal-muscles': (v, f)}}


# ---------------------------------------------------------------------------------------------- B23: the white line
def crossing(q, i, x):
    """of a cut outline (segments, 2, 2) the lowest and highest value where coordinate i passes x"""
    a, b = q[:, 0], q[:, 1]
    hit = (a[:, i] - x) * (b[:, i] - x) <= 0
    a, b = a[hit], b[hit]
    if not len(a):
        return np.nan, np.nan
    t = np.clip((x - a[:, i]) / np.where(b[:, i] == a[:, i], 1, b[:, i] - a[:, i]), 0, 1)
    h = a[:, 1 - i] + (b[:, 1 - i] - a[:, 1 - i]) * t
    return h.min(), h.max()


def linea():
    """A seam 3 mm thick between the inner edges of the two straight muscles, gripping both, from the tip of the breastbone to the
    front of the pubic joint, on which it runs out thin; round the navel a ring thicker than the rest, with the scar at the floor of the pit in its middle.
    Three loops of the ileum that came through this wall just above the pubic bones are pressed back behind it."""
    from look import outline
    rectus = [K.part('right-rectus-abdominis'), K.part('left-rectus-abdominis')]
    # its course down the midline: the level of the muscles' edges, then on to the bones
    z = np.arange(809., 1155., 6)
    y = np.mean([[(q := outline(*m, 2, h).reshape(-1, 3))[np.argmin(np.abs(q[:, 0]))][1] for h in z] for m in rectus], 0)
    y = nd.gaussian_filter1d(y, 1, mode='nearest')
    course = np.vstack([A([-.65, -126.2, 790.5], [-.65, -130.1, 795.], [-.65, -131.9, 800.5]), np.stack([0 * z - .65, y, z], 1), A([-.65, -208.2, 1160.], [-.65, -206.0, 1165.6])])
    line = K.G.resample(K.G.spline(course), 1.)
    way = K.G.arc(line)
    navel = way[np.argmin(np.abs(line[:, 2] - 958))]
    rows = [0.]  # 8.5 mm apart, closer round the navel and at the ends
    while rows[-1] < way[-1]:
        rows.append(rows[-1] + np.interp(min(abs(rows[-1] - navel) / 14, rows[-1] / 16, (way[-1] - rows[-1]) / 12), (0, 1, 2), (2.6, 4.5, 8.5)))
    rows = np.array(rows) * way[-1] / rows[-1]
    C = np.stack([np.interp(rows, way, line[:, k]) for k in range(3)], 1)
    T = np.gradient(line, way, axis=0)
    T = K.unit(np.stack([np.interp(rows, way, T[:, k]) for k in range(3)], 1))
    N = np.stack([0 * rows, -T[:, 2], T[:, 1]], 1)  # to the front
    edge, cuts = np.full((len(rows), 2, 2), np.nan), []  # of each muscle at each row: where its inner edge is, and how high
    for i in range(len(rows)):
        cuts.append([])
        for k, m in enumerate(rectus):
            q = outline(*m, T[i], C[i])
            q = np.stack([q[:, :, 0], (q - C[i]) @ N[i]], -1)
            q = q[(np.abs(q[:, :, 1]) < 16).all(1)]
            if len(q) and np.abs(q[:, :, 0]).min() < 14:
                edge[i, k] = q.reshape(-1, 2)[np.argmin(np.abs(q.reshape(-1, 2)[:, 0]))]
            cuts[i].append(q)
    known = np.isfinite(edge[:, :, 0]).all(1)
    x, level = (nd.gaussian_filter1d([np.interp(rows, rows[known], edge[known, k, j]) for k in (0, 1)], .8, axis=1, mode='nearest') for j in (0, 1))
    # beyond the muscles it narrows on the front of the pubic joint and to the tip of the breastbone
    half = np.interp(rows, (0, 4, 10, 16), (1.8, 3.6, 5., 5.6)) * (rows < 60) + np.interp(way[-1] - rows, (0, 2.5, 5, 9), (4.4, 6., 7.2, 8.6)) * (rows > 60)
    # the inner face of the skin as heights over (x, z)
    sv, sf = K.part('skin')
    mid = sv[sf].mean(1)
    sf = sf[(np.abs(mid[:, 0]) < 25) & (mid[:, 2] > 770) & (mid[:, 2] < 1190) & (mid[:, 1] < -120)]
    sf = sf[np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]])[:, 1] > 0]
    skin = filled(K.heights(sv, sf, (0, 2), (-22., 772.), 1., (45, 416))[1])
    under = lambda p: nd.map_coordinates(skin, [p[:, 0] + 22, p[:, 2] - 772], order=1, mode='nearest')
    front, back, across = (np.zeros((len(rows), 9)) for _ in range(3))
    for i in range(len(rows)):
        if known[i]:
            a, b = x[:, i]
            lip = np.interp(rows[i], (16, 40), (.8, 2.1))
            across[i] = a - lip, a - .52 * lip, a + .5, a + .28 * (b - a), (a + b) / 2, b - .28 * (b - a), b - .5, b + .52 * lip, b + lip
            lev = np.interp(across[i], (a, b), level[:, i])
            front[i], back[i] = lev + 1.45, lev - 1.45
            for k, js in ((0, (0, 1)), (1, (8, 7))):  # its lips on the muscle: the outermost points under its skin, the next just over it
                for j, over in zip(js, (-.6, .45)):
                    l, h = crossing(cuts[i][k], 0, across[i, j])
                    if np.isfinite(l):
                        front[i, j], back[i, j] = max(h + over, (h + l) / 2 + .15), min(l - over, (h + l) / 2 - .15)
        else:
            u = A(-1, -.9, -.68, -.36, 0, .36, .68, .9, 1)
            across[i] = half[i] * u
            rim, dome = (.5, .95) if rows[i] > 60 else (np.interp(rows[i], (0, 14), k) for k in ((.1, .5), (.15, .95)))
            thick = rim + dome * np.sqrt(1 - u * u)
            front[i], back[i] = thick, -thick
        r = np.hypot(across[i] + .65, rows[i] - navel)
        swell = np.exp(-((r - 7.2) / 2.8) ** 2)
        front[i] += 1.6 * swell
        back[i] -= 1.2 * swell
    P = lambda h: C[:, None] + A(1, 0, 0) * (across - C[:, None, 0])[..., None] + N[:, None] * h[..., None]
    for _ in range(3):  # it stays under the skin
        q = P(front).reshape(-1, 3)
        need = (under(q) + .4 - q[:, 1]).clip(0).reshape(front.shape)
        front, back = front - need, back - need * (1 - .1)
    v, f = K.ringed(np.concatenate([P(front), P(back)[:, ::-1]], 1))
    ring = np.abs(v[:, 2] - 958) < 13  # the navel keeps all its points
    v, f = K.thinned(v, f, 920, even=.002, sliver=.04, apart=np.where(ring, np.arange(len(v)), -1))
    print(f'  gap between the muscles {(x[1] - x[0])[known].min():.1f} to {(x[1] - x[0])[known].max():.1f} mm, {way[-1]:.0f} mm long, {len(f)} triangles')
    return {'tendon': {'linea-alba': (v, f)}, 'reshaped': pressed_back((v, f))}


def pressed_back(seam):
    """the ileum behind the wall of the belly"""
    import parts
    wall = K.joined([seam, *(K.part(f'{s}-{m}') for s in ('left', 'right') for m in ('rectus-abdominis', 'transversus-abdominis', 'internal-oblique'))])
    wall = wall[0], wall[1][wall[0][wall[1]][:, :, 1].max(1) < -118]
    ids = [s for s, _ in parts.parts()[0]['ileum']['shapes']]
    gut = {s: K.source(s) for s in ids}
    lo, shape = (-70., 795.), (141, 86)
    H = lambda m: K.heights(*m, (0, 2), lo, 1., shape)
    X, Z = np.meshgrid(lo[0] + np.arange(shape[0]), lo[1] + np.arange(shape[1]), indexing='ij')
    ahead = H(K.part('ileum'))[1]
    need = H(wall)[0] - ahead
    need = np.where((need > .3) & (need < 12) & (Z < 846), need + .7, 0)
    move = drape(need, 25, 2.) * ease(-nd.distance_transform_edt(need == 0), -12, -2)
    first = filled(ahead)
    out = {}
    for s, (v, f) in gut.items():
        at = [v[:, 0] - lo[0], v[:, 2] - lo[1]]
        a = nd.map_coordinates(move, at, order=1, mode='constant') * (1 - np.clip((v[:, 1] - nd.map_coordinates(first, at, order=1, mode='nearest')) / 24, 0, 1))
        if a.max() > .5:
            w = v.copy()
            w[:, 1] += a
            out[s] = w, f
            print(f'  {s} of the ileum pressed back by up to {a.max():.1f} mm')
    return out


# ------------------------------------------------------------------------------------------------- B11: the platysma
NECK = -70., 1280., 110.  # a level axis from side to side (y, z) and a radius: chest and shoulder are seen unrolled round it
CORE = A((0, -70, 1530), (0, -70, 1300), (185, -72, 1306))  # the middle of neck and shoulder: the skin's outer side faces away from it
# the lower border: x on the old one, then x and the way round NECK on the new one. It lies as far below the collarbone as Kim 2023 measured
# (55 mm at the inner end to 84 mm at the outer one) and runs up over the front of deltoid to the old corner on the acromion
EDGE = A((20, 24, 168), (24, 30, 178), (30, 38, 181.5), (40, 50, 182), (50, 62, 181), (60, 75, 178.5), (70, 88, 175.5), (80, 102, 171.5), (90, 116, 167), (100, 129, 161),
         (108, 140, 153), (115, 149, 140), (121, 154.5, 122), (127, 157, 100), (132, 157, 75), (137, 155, 48), (141, 152, 22), (144, 149, 3), (146, 147, -9))


def unrolled(v):
    y, z = v[:, 1] - NECK[0], v[:, 2] - NECK[1]
    return np.stack([v[:, 0], NECK[2] * np.arctan2(-y, z), np.hypot(y, z)], 1)


def rolled(c):
    a = c[..., 1] / NECK[2]
    return np.stack([c[..., 0], NECK[0] - c[..., 2] * np.sin(a), NECK[1] + c[..., 2] * np.cos(a)], -1)


def under_skin(S):
    """depth below the inner face of the skin over neck, shoulder and chest, and the way deeper"""
    v, f = S.part('skin')
    m = v[f].mean(1)
    f = f[(m[:, 2] > 1190) & (m[:, 2] < 1475) & (m[:, 0] > -20) & (m[:, 0] < 195) & (m[:, 1] < 30)]
    m, n = v[f].mean(1), np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    ways = []
    for a, b in zip(CORE[:-1], CORE[1:]):
        ways.append(m - a - np.clip(((m - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)[:, None] * (b - a))
    out = np.where((np.linalg.norm(ways[0], axis=1) < np.linalg.norm(ways[1], axis=1))[:, None], *ways)
    return K.Solid(v, f[(n * out).sum(1) < 0], 1., True)


def flatter(S, sunk):
    """sternocleidomastoid pressed flatter as a whole where it stands up to the skin (`sunk`: depth under it), a quarter of the way by its deep side"""
    v, f = S.shape('FJ1573', 'FJ1595', True)
    k = (v[:, 2] < 1445) & (v[:, 2] > 1290)
    p = K.dots(v, f, .8)
    p = p[(p[:, 2] < 1450) & (p[:, 2] > 1285)]
    d, g = sunk(p)
    q = p - g * d[:, None]
    N = K.Net(q)
    lo, hi = N.soft(N.least(q, d, 1.8), 3), N.soft(-N.least(q, -d, 1.8), 3)
    need = N.soft(N.raised(.35 - lo, 40), 4)
    d, g = sunk(v[k])
    q = v[k] - g * d[:, None]
    lo, hi, need = (N.at(q, x) for x in (lo, hi, need))
    t = (hi - lo).clip(1)
    move = need - np.minimum(.75 * need, .42 * t) * np.clip((d - lo) / t, -.2, 1.2)
    w = v.copy()
    w[k] += g * (move * ease(-v[k][:, 2], -1445, -1428))[:, None]
    return w, f


def evenly(raw, c, f, face, u):
    """the points of the drawn out sheet (c: seen unrolled) set evenly between its edge, which comes to lie on EDGE, and where the stretch
    begins (u = 0), each face by itself: the harmonic map, in which no triangle stays turned over"""
    n = len(c)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.vstack([e, e[:, ::-1]]), axis=0)
    same = e[face[e[:, 0]] == face[e[:, 1]]]
    own = K.connected_components(K.coo_matrix((np.ones(len(same)), (same[:, 0], same[:, 1])), (n, n)), directed=False)[1]
    face = np.where(np.bincount(own)[own] < 400, -face, face)  # specks of one face within the other belong to the other
    lip = np.zeros(n, bool)
    lip[e[face[e[:, 0]] != face[e[:, 1]]].ravel()] = True
    line = nd.gaussian_filter1d(K.G.resample(np.c_[EDGE[:, 1:], 0 * EDGE[:, 0]], .5)[:, :2], 9, axis=0, mode='nearest')
    low = lip & (u > .6) & (raw[:, 0] > 19.5)
    k = e[low[e].all(1)]  # the points of the old edge follow one another on the new one in the same order
    way = K.dijkstra(K.coo_matrix((np.linalg.norm(raw[k[:, 0]] - raw[k[:, 1]], axis=1) + 1e-6, (k[:, 0], k[:, 1])), (n, n)).tocsr(), indices=np.flatnonzero(low)[raw[low][:, 0].argmin()])
    low &= np.isfinite(way)
    i = np.flatnonzero(low)[np.argsort(way[low])]
    at = K.cKDTree(line).query(c[i])[1].astype(float)
    at = nd.gaussian_filter1d((np.maximum.accumulate(at) + np.minimum.accumulate(at[::-1])[::-1]) / 2, 6, mode='nearest')
    t = np.linspace(way[i[0]], way[i[-1]], 200)
    at = np.interp(way[i], t, nd.gaussian_filter1d(np.interp(t, way[i], at), 4, mode='nearest'))
    q = c.copy()
    q[i] = np.stack([np.interp(at, np.arange(len(line)), line[:, k]) for k in (0, 1)], 1)
    free = (u > .04) & ~lip
    M = (K.identity(n) - K.links(f, n)).tocsr()[free]
    q[free] = splu(M[:, free].tocsc()).solve(-M[:, ~free] @ q[~free])
    return q, face, low


def drawn_out(S, sunk):
    """The sheet with its broken lower edge drawn out over chest and shoulder: its points before and after, its triangles, how far each point
    was drawn (0 to 1), the face it is on (-1 outer, 1 inner) and which points make the new edge."""
    raw, f = S.shape('FJ1558', 'FJ1587', True)
    lo, step, shape = (-6., -40.), .5, (320, 360)
    X, W = (lo[k] + step * np.arange(shape[k]) for k in (0, 1))
    there = np.isfinite(K.heights(unrolled(raw), f[raw[f][:, :, 2].min(1) < 1412], (0, 1), lo, step, shape)[0])
    ok = np.flatnonzero(there.any(1))
    rim, back = (np.interp(X, X[ok], [m(W[there[i]]) for i in ok]) for m in (np.max, np.min))
    even = nd.gaussian_filter1d(rim, 8)
    skin = filled(K.heights(unrolled(sunk.v), sunk.f, (0, 1), lo, 1., (200, 260))[1])
    level = lambda c: nd.map_coordinates(skin, [c[:, 0] - lo[0], c[:, 1] - lo[1]], order=1, mode='nearest')
    c = unrolled(raw)
    far = K.along(raw, f, np.flatnonzero((np.interp(c[:, 0], X, rim) - c[:, 1] < .8) & (c[:, 0] > 18.5) & (raw[:, 2] < 1400)), 60.)
    reach = np.minimum(42, .85 * (np.interp(c[:, 0], X, rim) - np.interp(c[:, 0], X, nd.gaussian_filter1d(back, 6)))).clip(4)
    u = np.where(np.isfinite(far), np.clip(1 - far / reach, 0, 1), 0)
    side, L = (K.normals(raw, f) * sunk(raw)[1]).sum(1), K.links(f, len(raw))
    for _ in range(14):
        side = .4 * side + .6 * (L @ side)
    x = c[:, 0].clip(20, 146)
    q = c.copy()
    q[:, 0] += (np.interp(x, EDGE[:, 0], EDGE[:, 1]) - x) * u ** 2
    q[:, 1] += (np.interp(x, EDGE[:, 0], EDGE[:, 2]) - np.interp(x, X, even)) * u ** 2 + (np.interp(c[:, 0], X, even) - c[:, 1]) * ease(u, .75, 1) * (u > 0)
    both, f = K.finer(np.hstack([q, np.c_[raw, u, side] * 1e-4]), f, lambda p: p[:, 6] > 0, 3.2)  # edges measured in the new place
    q, raw, u, face = both[:, :3], both[:, 3:6] * 1e4, both[:, 6] * 1e4, np.where(both[:, 7] < 0, -1, 1)
    q[:, :2], face, low = evenly(raw, q[:, :2], f, face, u)
    c = unrolled(raw)
    q[:, 2] = level(q) - level(c) + c[:, 2]
    return raw, np.where((u > 0)[:, None], rolled(q), raw), f, u, face, low


def beneath(S, sunk, q, scm):
    """for places q on the skin: the least depth of whatever the sheet has to cover there, and that of the external jugular vein"""
    own = [f'{S.name}-{p}' for p in ('platysma', 'cervical-plexus', 'sternocleidomastoid', 'intercostal-nerves')]  # the skin nerves come through it
    m = over.beside(S, (-8, -215, 1200), (180, 20, 1470), ['skin', *own])
    vein = m.pop(f'{S.name}-external-jugular-vein')
    N = K.Net(q, whole=True)
    out = []
    for meshes, top in (([*m.values(), scm], 1450), ([vein], 1480)):
        p = np.vstack([K.dots(v, f, .8) for v, f in meshes])
        p = p[(p[:, 2] < top) & (p[:, 2] > 1215) & (p[:, 0] > -6) & (p[:, 0] < 178)]
        d, g = sunk(p, 45.)
        k = d < 44
        c = N.least(p[k] - g[k] * d[k][:, None], d[k], 1.4)
        out.append(np.where(np.isfinite(c), c, 60.))
    return out


def ironed(foot, f, face, lip, sunk, much, rounds=(90, 330, 420)):
    """the points of the sheet spread evenly over the skin again (foot: where each lies on it), each face by itself, so that no fold of the old sheet stays;
    its rim drawn as an even line, and its corner over the shoulder rounded off. much: 0 to 1, how much each point takes part. rounds: up to which one the
    whole rim moves, the corner of it, and what lies within"""
    n = len(foot)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.vstack([e, e[:, ::-1]]), axis=0)
    e = e[np.where(lip[e[:, 0]], lip[e[:, 1]], face[e[:, 0]] == face[e[:, 1]])]
    L = K.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    L = K.diags(1 / np.asarray(L.sum(1)).ravel().clip(1)) @ L
    alone = np.bincount(e[:, 0], minlength=n) == 0
    q = foot
    much = np.where(alone, 0, much)[:, None]
    corner = rolled(A(147, -9, NECK[2]))
    near = lip & (np.linalg.norm(foot - corner, axis=1) < 60)
    corner = foot[near][(foot[near] @ A(1, .6, 0)).argmax()]  # the farthest out and back
    for i in range(rounds[2]):
        way = L @ q - q
        if i >= rounds[0]:  # the corner alone goes on
            way *= (ease(-np.linalg.norm(foot - corner, axis=1), -32, -16) * lip)[:, None] if i < rounds[1] else ~lip[:, None]
        q = q + .6 * much * way
        if i % 6 == 5:
            d, g = sunk(q, 45.)
            q = q - g * d[:, None]
    return q


def welded(v, f, own, short=.45):
    """points of the same number in `own` (0: left alone) that came to lie closer together than `short` made one, so that what was a pocket or a bump in
    the old sheet, and is a crumpled speck in the ironed one, is gone; the skin stays closed. Also: which points are left"""
    left, more = np.arange(len(v)), True
    while more:
        more, f = False, f.copy()
        at = [set() for _ in v]  # the triangles around each point
        for i, t in enumerate(f):
            for a in t:
                at[a].add(i)
        around = lambda a: {b for i in at[a] for b in f[i]} - {a}
        e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
        e = e[(own[e[:, 0]] == own[e[:, 1]]) & (own[e[:, 0]] != 0) & (np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) < short)]
        gone = np.zeros(len(f), bool)
        for a, b in e:
            shared = at[a] & at[b]
            if len(shared) != 2 or len(around(a) & around(b)) != 2:
                continue
            for i in shared:
                gone[i] = True
                for c in f[i]:
                    at[c].discard(i)
            for i in at[b]:
                f[i][f[i] == b] = a
            at[a] |= at[b]
            at[b], more = set(), True
        v, f, own, left = K.compact(v, f[~gone], own, left)
    return v, f, left


def platysma():
    """Its lower end, broken off on the collarbone, is drawn out over the chest and the front of the shoulder and ends there in a soft
    rim, half sunk into the muscles. It is laid as a cloth over all that belongs under it: muscles, the nerves of the arm, the arteries of the shoulder, lymph
    nodes and the external jugular vein. Sternocleidomastoid, which leaves it no room under the skin, is made flatter; the skin nerves above
    the collarbone stay outside it from where they come through."""
    over.newer('head-vessels', 'joints-upper')
    thick, edge, off, dive = 1.3, .7, .3, .4  # at its edge the outer face stands .3 mm over what it lies on, the deep one is sunk into it
    into = 1.3  # the skin is a shell 2 mm thick: where there is no room the sheet lies in its inner half
    out = {}
    for name, sid, cord in (('left', 'FJ1558', 'FJ1573'), ('right', 'FJ1587', 'FJ1595')):
        S = K.Side(name)
        sunk = under_skin(S)
        scm = flatter(S, sunk)
        out[cord] = S.back(*scm)
        raw, v, f, u, face, low = drawn_out(S, sunk)
        far = np.linalg.norm(v - raw, axis=1).max()
        # the old sheet as depths: its middle, half its thickness, and where between its faces each point lies
        p = K.dots(raw, f, .7)
        d, g = sunk(p)
        q = p - g * d[:, None]
        N = K.Net(q, 1.2)
        a, b = (N.soft(np.where(np.isfinite(x), x, 0), 2) for x in (N.least(q, d, 1.6), -N.least(q, -d, 1.6)))
        d, g = sunk(raw)
        a, b = (N.at(raw - g * d[:, None], x) for x in (a, b))
        mid, half = (a + b) / 2, ((b - a) / 2).clip(.25)
        s = ((d - mid) / half).clip(-1.6, 1.6)
        k = np.maximum(ease(u, 0, .25), ease(-raw[:, 2], -1412, -1394))  # below the jaw each face is even; the old one has folds there
        s = s * (1 - k) + face * (1 + .35 * (np.abs(s) - 1).clip(-.4, .4)) * k
        # the new one, worked out on a net over the skin
        d, way = sunk(v)
        foot = v - way * d[:, None]
        N = K.Net(foot)
        under, vein = beneath(S, sunk, N.q, scm)
        x, z = N.q[:, 0], N.q[:, 2]
        chin = 1 - ease(x, 24, 36)  # in front it stays as it is
        here, there = ease(-z, -1436, -1412) * (1 - chin * (1 - ease(-z, -1404, -1384))), ease(-z, -1466, -1450) * (1 - chin)
        d, i = K.cKDTree(foot).query(N.q, 6)
        w = np.exp(-(d / 1.5) ** 2) + 1e-9
        U, M, T = ((x[i] * w).sum(1) / w.sum(1) for x in (u, mid, 2 * half))
        calm = ease(-z, -1412, -1394)
        M = M + (N.soft(M, 30) - M) * calm
        was, new = T, ease(U, .02, .42)
        T = T + (np.minimum(T, thick) - T) * new
        for deep, k in ((under, here), (vein, there)):
            T = T + (np.minimum(T, (N.soft(np.minimum(deep, 20), 3) + into - off).clip(.5)) - T) * k
        T = N.soft(T + (np.minimum(T, edge) - T) * ease(U, .7, .95), 4)
        e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        lip = np.zeros(len(v), bool)
        lip[e[face[e[:, 0]] != face[e[:, 1]]].ravel()] = True
        low_ = ease(-v[:, 2], -1404, -1386) * ease(np.abs(v[:, 0]), 10, 32)
        foot = ironed(foot, f, face, lip, sunk, low_)
        brim = K.cKDTree(foot[lip]).query(N.q)[0]
        rear = ease(-brim, -8, -1.5) * ease(-z, -1400, -1384) * ease(x, 40, 60)  # the rim at the back and over the shoulder lies down, too
        T = N.soft(T + (np.minimum(T, edge) - T) * rear, 2)
        gap = off - (off + dive) * np.maximum(ease(U, .94, 1), ease(rear, .6, 1))  # at its very edge it dips into what it lies on
        under, vein = under - gap - T / 2, vein - gap - T / 2
        most, free = np.minimum(under, vein), (U > .02) | (rear > 0)
        cloth = np.where(free, np.minimum(most, 30), M)
        for _ in range(1200):
            cloth = np.where(free, np.minimum(most, N.soft(cloth, 1, .9)), M)
        for _ in range(8):
            cloth = np.where(free, N.soft(cloth), cloth)
        deep = M + (cloth - M) * np.maximum(new, rear)
        deep = deep + (N.soft(np.minimum(most, deep + 7), 5) - deep).clip(0) * rear
        lift = N.soft(N.raised(np.maximum((deep - under) * here, (deep - vein) * there), 80), 4)
        deep = deep - lift
        held = (T / 2 - into - deep).clip(0) * np.maximum(here, there)
        deep = deep + N.soft(held, 2)
        k = N.soft(np.maximum.reduce([ease(U, 0, .05), ease(lift, 0, .2), ease(was - T, 0, .3) * np.maximum(here, there), ease(held, 0, .2), calm]), 6)
        way = sunk(foot + way * .5)[1]
        s = s + (face - s) * low_
        v = v + (foot + way * (N.at(foot, deep) + s * N.at(foot, T) / 2)[:, None] - v) * np.maximum(N.at(foot, k).clip(0, 1), low_)[:, None]
        n = len(f)
        v, f, left = welded(v, f, np.where(low_ > .5, face * (1 + lip), 0))
        way, u, face, low_, rim = way[left], u[left], face[left], low_[left], np.flatnonzero((low | (lip & (low_ > .9)))[left])
        L = K.links(f, len(v))
        away = v[rim] - (L @ v)[rim]
        away = K.unit(away - way[rim] * (away * way[rim]).sum(1)[:, None])
        v, f, face = K.thinned(v, f, len(K.source(sid)[1]), 'apart', hold=(rim, away, 6.), apart=np.where((u > .4) | (low_ > .5), face, 0))
        for rounds in ((40, 40, 100), (6, 6, 70)):  # thinning leaves small teeth along the rim and a few points too close together: twice more
            d, way = sunk(v)
            foot = v - way * d[:, None]
            face, low_ = np.where(face != 0, face, np.where(d < N.at(foot, deep), -1, 1)), ease(-v[:, 2], -1404, -1386) * ease(np.abs(v[:, 0]), 10, 32)
            e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            lip = np.zeros(len(v), bool)
            lip[e[face[e[:, 0]] != face[e[:, 1]]].ravel()] = True
            foot = ironed(foot, f, face, lip, sunk, low_, rounds)
            v = v + (foot + sunk(foot + way * .5)[1] * (N.at(foot, deep) + face * N.at(foot, T) / 2)[:, None] - v) * low_[:, None]
            v, f, left = welded(v, f, np.where(low_ > .2, face * (1 + lip), 0), .9)
            face = face[left]
        d, way = sunk(v)
        L = K.links(f, len(v)).tocsr()
        for i in np.flatnonzero((v[:, 2] < 1402) & (face != 0)):  # a point that stands out from all around it on its face goes back between them
            j = L[i].indices
            j = j[face[j] == face[i]]
            m = v[j].mean(0) if len(j) else v[i]
            out_ = (v[i] - m) @ way[i]
            if len(j) >= 3 and abs(out_) > .45 and abs(out_) > 2.5 * np.median(np.abs((v[j] - m) @ way[i])):
                v[i] = m
        flat = np.abs(face[f].sum(1)) == 3
        for _ in range(12):  # nor does a triangle within a face stay turned over
            m = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            over_ = f[flat & ((m * way[f[:, 0]]).sum(1) * face[f[:, 0]] < 0) & (v[f][:, :, 2].max(1) < 1402)]
            spot = np.unique(over_)
            v[spot] += .5 * ((L @ v)[spot] - v[spot])
        for _ in range(25):  # where the bed is so curved that the two faces cross, the deep one goes deeper into the muscles
            e, same, _ = K.crossings(v, f)
            mid = v[e[same]].mean(1)
            mid = mid[mid[:, 2] < 1395]
            if not len(mid):
                break
            near = K.cKDTree(mid).query(v)[0]
            v = v + sunk(v)[1] * (.2 * ease(-near, -7, -2) * (face > 0) * (v[:, 2] < 1400))[:, None]
        print(f'  {name}: {len(mid)} edges still cross below the neck')
        out[sid] = S.back(v, f)
        print(f'  {name}: drawn out by up to {far:.0f} mm, raised by up to {lift.max():.1f} mm; {n} triangles thinned to {len(f)}, closed {K.closed(f)}')
        key, v, f = skin_nerves(S, sunk, N, deep - T / 2)
        out[key] = S.back(v, f)
    return {'reshaped': out}


def skin_nerves(S, sunk, N, top, start=1377., clear=.2):
    """the three nerves of the skin above the collarbone, drawn anew along their old way, but from where they first come through the sheet on
    kept outside it (`top`: how deep its outer face lies); where the skin leaves no room for both they lie in the sheet"""
    v, f = S.part('{s}-cervical-plexus')
    own, L = K.pieces(f, len(v)), K.links(f, len(v)).tocsr()
    new, most = [], 0
    for j in range(own.max() + 1):
        i, g = np.flatnonzero(own == j), f[own[f[:, 0]] == j]
        if v[i][:, 2].min() > start:
            new.append(K.compact(v, g))
            continue
        ties = np.diff(L.indptr)
        end = next(k for k in i[np.argsort(-v[i][:, 2])] if (ties[L[k].indices] == 5).all())  # the point in which the tube closes
        ring = csgraph.dijkstra(L, indices=end, unweighted=True)[i]
        c = np.array([v[i[ring == k]].mean(0) for k in range(1, int(ring.max()))])
        r = [np.linalg.norm(v[i[ring == k]] - c[k - 1], axis=1).max() for k in range(1, int(ring.max()))]
        line = K.G.resample(c, .5)
        r = np.interp(K.G.arc(line), K.G.arc(c), r)
        d, way = sunk(line)
        q = line - way * d[:, None]
        need = np.minimum(d + r + clear - N.at(q, top), d - r + 1.7) * (N.tree.query(q)[0] < 2.5) * ease(-line[:, 2], -start - 8, -start)
        lift = need = need.clip(0)
        for _ in range(60):
            lift = np.maximum(need, nd.gaussian_filter1d(lift, 6, mode='nearest'))
        lift = nd.gaussian_filter1d(lift, 6, mode='nearest')
        path = nd.gaussian_filter1d(line - way * lift[:, None], 4, axis=0, mode='nearest')
        new.append(K.G.tube(path, r, u=np.linspace(0, 1, int(len(path) / 12)), sides=5))
        most = max(most, lift.max())
    v, f = K.joined(new)
    print(f'  {S.name}: the skin nerves above the collarbone lifted out of the sheet by up to {most:.1f} mm, {len(f)} triangles, closed {K.closed(f)}')
    return f'nerves:{S.name}-cervical-plexus', v, f


# ----------------------------------------------------------------------- B16, B17: ends that stop short of their bone
def led(v, f, tip, goal, reach, bones, lie=.6, flat=(1., 8.), wide=(1., 8.)):
    """The end of a muscle led on to its place on the bone. Its middle line is bent and lengthened over `reach` mm with a soft falloff,
    held off the bones by its own half thickness, and lies down on the last of them; the cross-sections go with it.
    flat, wide: how much thinner (towards the bone) and wider the end becomes, and over how many mm"""
    v = v.copy()
    tip, goal = A(*tip), A(*goal)
    far = v[np.abs(np.linalg.norm(v - tip, axis=1) - 12) < 3].mean(0)
    a = K.unit(tip - far)
    start = np.flatnonzero(((v - tip) @ a > -1.5) & (np.linalg.norm(v - tip, axis=1) < 9))
    s = K.along(v, f, start, reach)
    on = np.isfinite(s)
    knots = np.arange(0, reach + .1, 1.5)
    C = np.array([np.average(v[on], axis=0, weights=np.exp(-((s[on] - k) / 1.5) ** 2) + 1e-12) for k in knots])
    C = nd.gaussian_filter1d(C, 1, axis=0, mode='nearest')
    at = lambda M, x: np.stack([np.interp(x, knots, M[:, k]) for k in range(M.shape[1])], 1)
    last = bones[-1]
    n0 = last(goal[None])[1][0]  # away from the bone at the goal
    half = np.array([np.sqrt(np.average(((v[on] - at(C, s[on])) @ n0) ** 2, weights=np.exp(-((s[on] - k) / 2) ** 2) + 1e-12)) * 1.6 for k in knots])
    thin = 1 + (flat[0] - 1) * ease(-knots, -flat[1], 0)
    D = (goal + n0 * (half[0] * thin[0] - lie) - C[0]) * ease(-knots, -reach, 0)[:, None]
    hold = ease(knots, 3, 9)
    for _ in range(80):
        P = C + D
        push = K.push_out(P, bones, half * thin + .3, reach=20.) * hold[:, None]
        if np.linalg.norm(push, axis=1).max() < .05:
            break
        D += nd.gaussian_filter1d(push, 1.5, axis=0, mode='nearest') * .7
    P = C + D
    T = K.unit(np.gradient(P, axis=0))
    N = K.unit(n0 - T * (T @ n0)[:, None])
    B = np.cross(T, N)
    broad = 1 + (wide[0] - 1) * ease(-knots, -wide[1], 0)
    q = s[on]
    o = v[on] - at(C, q)
    n, b = K.unit(at(N, q)), K.unit(at(B, q))
    o = o + n * ((o * n).sum(1) * (np.interp(q, knots, thin) - 1))[:, None] + b * ((o * b).sum(1) * (np.interp(q, knots, broad) - 1))[:, None]
    w = at(P, q) + o
    high = np.clip((o * n).sum(1) / np.interp(q, knots, half * thin) / 2 + .5, 0, 1)  # 0 on the side of the bone, 1 on the far side
    for F in bones:  # what still lies in a bone comes up, but for the skin of the end that grips it, and its far side stays above the near one
        d, g = F(w)
        w += g * (np.where(F is last, -lie - .3, -.1) + 1.2 * high - d).clip(0)[:, None]
    v[on] = w
    return v


def run_out(v, f, tip, goal, reach, bones, half, thick, lie=.6, broad=None):
    """The last `reach` mm of a muscle, drawn out evenly into a flat strip that lies on the bones and ends at `goal`, there `half` mm wide to
    either side and `thick` mm thick. broad: the way its end is wide; without it, flat on the bone"""
    tip, goal, last = A(*tip), A(*goal), bones[-1]
    a = K.unit(tip - v[np.abs(np.linalg.norm(v - tip, axis=1) - 12) < 3].mean(0))
    s = K.along(v, f, np.flatnonzero(((v - tip) @ a > -1.5) & (np.linalg.norm(v - tip, axis=1) < 9)), reach + 12.)
    on = np.flatnonzero(np.isfinite(s))
    knots = np.arange(0, reach + 12.1, 1.5)
    u = (knots / reach).clip(0, 1)
    w = np.exp(-((s[on] - knots[:, None]) / 1.5) ** 2) + 1e-12
    w /= w.sum(1)[:, None]
    even = lambda M, k=1.: nd.gaussian_filter1d(M, k, axis=0, mode='nearest')
    C = even(w @ v[on])

    def frame(P, W):
        """the way of a line, across it as near to W as can be, and square to both"""
        T = K.unit(np.gradient(P, axis=0))
        W = K.unit(W - T * (W * T).sum(1)[:, None])
        return T, W, np.cross(T, W)
    # the sections as they are: how they are turned, how wide and how thick
    T = frame(C, C[::-1] * 0 + (0, 0, 1))[0]
    W = []
    for k in range(len(knots))[::-1]:
        o = v[on] - C[k]
        o = o - np.outer(o @ T[k], T[k])
        d = np.linalg.eigh((o * w[k][:, None]).T @ o)[1][:, -1]
        W.append(d * (np.sign(d @ W[-1]) if W else 1))
    T, W, N = frame(C, even(np.array(W[::-1]), 2.))
    size = lambda D: 1.5 * np.sqrt(np.einsum('kn,kn->k', w, np.einsum('knc,kc->kn', v[on][None] - C[:, None], D) ** 2))
    wide, deep = size(W), size(N)
    j = np.searchsorted(knots, reach) - 1
    q = 1 - (1 - u) ** 1.3
    goal_w, goal_n = half + (wide[j] - half) * q, thick / 2 + (deep[j] - thick / 2) * q
    k = ease(-u, -1, -.75)
    fw, fn = 1 + (goal_w / wide - 1) * k, 1 + (goal_n / deep - 1) * k
    # the new middle line: taut from the belly over the bones to the goal
    n0 = last(goal[None])[1][0]
    e = goal + n0 * ((thick / 2 if broad is None else 0) - lie)
    taut = K.lead([e, (e + C[j]) / 2, C[j]], bones, thick / 2 + .1, stiff=4.)
    taut = np.stack([np.interp(u, K.G.arc(taut) / K.G.arc(taut)[-1], taut[:, c]) for c in range(3)], 1)
    P = taut + (C - taut) * ease(u, .45, 1)[:, None]
    for _ in range(12):
        P[1:] = even(P, 1.5)[1:]
        P += K.push_out(P, bones, goal_n + .1) * ease(knots, 2, 6)[:, None]
    T2 = K.unit(np.gradient(P, axis=0))
    end = np.cross(T2[0], n0) if broad is None else A(*broad)
    end = K.unit(end) * np.sign(end @ W[0])
    x = ease(u, .1, .8)[:, None]
    T2, W2, N2 = frame(P, frame(P, W)[1] * x + frame(P, np.repeat(end[None], len(P), 0))[1] * (1 - x))
    at = lambda M: np.stack([np.interp(s[on], knots, M[:, c]) for c in range(3)], 1)
    o = v[on] - at(C)
    y, z, t = ((o * at(M)).sum(1)[:, None] for M in (W, N, T))
    r = lambda a: np.interp(s[on], knots, a)[:, None]
    out = v.copy()
    out[on] = at(P) + K.unit(at(W2)) * y * r(fw) + K.unit(at(N2)) * z * r(fn) + K.unit(at(T2)) * t * r(.25 + .75 * ease(knots, 0, 8))
    if broad is None:
        high = (z * r(fn) * np.sign((at(N2) @ n0))[:, None] / r(goal_n) / 2 + .5).clip(0, 1)[:, 0]
        d, g = last(out[on])
        out[on] -= g * ((d - thick * high + lie).clip(0) * ease(-s[on], -10, -2))[:, None]  # its end wraps round the bone
        for F in bones:  # what still lies in a bone comes up, but for the skin of the end that grips it, and its far side stays above the near one
            d, g = F(out[on])
            out[on] += g * (np.where(F is last, -lie - .3, -.1) + .8 * thick * high - d).clip(0)[:, None]
    return out


def tendons():
    """Tendons and muscles that end in the air or on the wrong bone, bent and lengthened on to the right place."""
    out = {}
    for name in ('left', 'right'):
        S = K.Side(name)

        def put(sid, v, w, f, weight=None):
            new = np.linalg.norm(w - v, axis=1) > .05
            w = K.untangled(w, f, only=new)
            print(f'  {name} {sid}: moved by up to {np.linalg.norm(w - v, axis=1).max():.1f} mm, {K.G.volume(v, f) / 1000:.2f} to {K.G.volume(w, f) / 1000:.2f} cm3', end='')
            if weight:  # as heavy as before; the rest of it stays as it was
                w, f = K.thinned(w, f, weight, apart=np.where(new, -1, np.arange(len(new))), sliver=.04)
            print(f', {len(f)} triangles, {K.crossings(w, f)[1].sum()} edges through itself')
            out[sid] = S.back(w, f)
        # the long extensor of the great toe, over the last joint to the top of the base of the end bone
        first, end = '{s}-first-metatarsal-bone', 'distal-phalanx-of-{s}-big-toe'
        near = 'proximal-phalanx-of-{s}-big-toe'
        a, b = S.part(near)[0], S.part(end)[0]
        joint = b[np.argsort(K.cKDTree(a).query(b)[0])[:20]].mean(0)
        way = K.unit(b.mean(0) - a.mean(0))
        u = (b - joint) @ way
        strip = b[(u > 2) & (u < 6.5)]
        goal = A(*(joint + way * 4.2)[:2], 0)
        top = S.solid(end)
        goal[:2] += (strip.mean(0) - (joint + way * 4.2))[:2] - way[:2] * ((strip.mean(0) - (joint + way * 4.2))[:2] @ way[:2]) / (way[:2] @ way[:2])
        goal[2] = strip[:, 2].max()
        goal = top.near(goal[None])[0][0]
        v, f = S.shape('FJ1408M', 'FJ1408', True)
        w = led(v, f, v[np.argmin(v[:, 1])], goal, 42, [S.solid(first), S.solid(near), top], flat=(.8, 10), wide=(1.7, 12))
        put('FJ1408M' if S.k == 1 else 'FJ1408', v, w, f)
        # the short muscles of the thumb, over its base joint to the outer side of the base of the first phalanx
        head, base = S.solid('{s}-first-metacarpal-bone'), S.solid('proximal-phalanx-of-{s}-thumb')
        a, b = S.part('{s}-first-metacarpal-bone')[0], S.part('proximal-phalanx-of-{s}-thumb')[0]
        joint = b[np.argsort(K.cKDTree(a).query(b)[0])[:20]].mean(0)
        way = K.unit(b.mean(0) - joint)
        u = (b - joint) @ way
        middle = b[(u > 1) & (u < 7)].mean(0) + way * .5
        # its sides: the base is broader than deep, and the adductor comes from the inner one. Both heads of the short flexor stay on the outer side of the long
        # tendon, the deep one next to it, as they already run over the metacarpal bone; the short abductor lies farthest out
        o = b[(u > 1) & (u < 7)] - middle
        side = np.linalg.svd(o - np.outer(o @ way, way), full_matrices=False)[2][0]
        adductor = S.part('{s}-adductor-pollicis')[0]
        side = -side * np.sign(side @ (adductor[np.linalg.norm(adductor - middle, axis=1) < 25].mean(0) - middle))
        palm = np.cross(way, side)
        palm = palm * np.sign(palm @ (S.part('{s}-flexor-pollicis-longus')[0] - middle)[np.linalg.norm(S.part('{s}-flexor-pollicis-longus')[0] - middle, axis=1) < 14].mean(0))
        for sid, turn, reach, thin in (('FJ1483', 80, 27, .5), ('FJ1514', 64, 23, .45), ('FJ1469', 47, 22, .6)):
            r = palm * np.cos(np.radians(turn)) + side * np.sin(np.radians(turn))
            t = np.arange(0, 14, .1)
            goal = middle + r * t[np.argmax(base(middle + r * t[:, None])[0] > 0)]
            v, f = S.shape(sid + 'M', sid, True)
            weight = len(f)
            tip = v[np.argsort(base(v)[0])[:12]].mean(0)
            v, f = K.finer(v, f, lambda p: np.linalg.norm(p - tip, axis=1) < 24, 3.)  # its few large triangles would cut the round head of the bone
            if sid == 'FJ1483':  # the outermost of them, seen from all sides: one even strip
                w = run_out(v, f, tip, goal, 30, [head, base], 2.6, 1.3)
            else:
                w = led(v, f, tip, goal, reach, [S.solid('{s}-flexor-pollicis-longus', .8), head, base], flat=(thin, 9))
                w -= np.outer(.8 * ((w - goal) @ way - 1.2).clip(0), way)  # no corner of the end runs on along the bone
            put(sid + ('M' if S.k == 1 else ''), v, w, f, weight)
        # the lower belly of omohyoid: it passed 5 mm above the upper border of the shoulder blade and ran on into supraspinatus. It is cut off
        # there and ends as a flat strip along that border, beside the notch
        v, f = S.shape('FJ1565', 'FJ1586', True)
        b = S.part('{s}-scapula')[0]
        rim = A(*[b[np.abs(b[:, 0] - x) < 2.5][np.argmax(b[np.abs(b[:, 0] - x) < 2.5][:, 2])] for x in (90, 93, 96, 99)])
        goal = rim.mean(0)
        before, after = (v[np.abs(np.linalg.norm(v - goal, axis=1) - 11) + 1e3 * ((v[:, 1] > goal[1]) == front) < 3].mean(0) for front in (True, False))
        v, f, end = cut_short(v, f, goal, K.unit(after - before))
        w = run_out(v, f, v[end].mean(0), goal, 30, [S.solid('{s}-scapula')], 5.5, 1.6, lie=.7, broad=rim[-1] - rim[0])
        w += (K.taubin(w, f, 40) - w) * ease(-np.linalg.norm(w - goal, axis=1), -30, -20)[:, None]  # the folds of the old round end
        put('FJ1565' if S.k == 1 else 'FJ1586', v, w, f)
        # the lower end of sartorius, laid over gracilis and semitendinosus on to the inner face of the shin bone
        v, f = S.shape('FJ1434M', 'FJ1434', True)
        put('FJ1434M' if S.k == 1 else 'FJ1434', v, laid_on_shin(S, v, f), f)
    return {'reshaped': out}


SHIN = 76., -90., 45.  # an upright axis in the shin bone just below the knee, and a radius


def round_shin(v):
    """angle round the axis (mm on the radius; 0 at the inner side, growing to the front), height, distance from the axis"""
    x, y = SHIN[0] - v[:, 0], SHIN[1] - v[:, 1]
    return np.stack([SHIN[2] * np.arctan2(y, x), v[:, 2], np.hypot(x, y)], 1)


# sartorius beside the knee, height by height: how far it slides forward round the shin and how much broader (and so thinner) it becomes
BESIDE_THE_KNEE = A((262, 0, 1), (302, 0, 1), (322, 3, 1.12), (338, 7, 1.3), (352, 9, 1.38), (366, 7, 1.34), (382, 3.5, 1.2), (400, 2, 1.07), (420, 0, 1), (600, 0, 1))


def laid_on_shin(S, v, f):
    """The lower end of sartorius stood up to 8 mm off the shin bone, and beside the knee it lay on top of gracilis and came out through the skin. There it
    slides forward into the free room before gracilis and spreads as it does in life when it turns into its broad tendon, its section kept; it
    lies down on gracilis, semitendinosus and the bone, under the skin, and its front border holds on to the shin bone."""
    lo, step, shape = (-45., 262.), 1., (125, 225)
    Z = lo[1] + np.arange(shape[1])[None]
    def H(m):  # unrolled, a long triangle would stand out from the round it spans: first into small ones
        v, f = K.finer(*K.compact(*m), lambda p: p[:, 2] < 1e9, 2.5)
        return K.heights(round_shin(v), f, (0, 1), lo, step, shape)
    low_part = lambda m: (m[0], m[1][(m[0][m[1]][:, :, 2].min(1) < 490) & (m[0][m[1]][:, :, 0].max(1) < 104) & (np.ptp(np.arctan2(SHIN[1] - m[0][m[1]][:, :, 1], SHIN[0] - m[0][m[1]][:, :, 0]), axis=1) < 3)])
    bed = H(low_part(S.part(['{s}-tibia', '{s}-gracilis', '{s}-semitendinosus', '{s}-semimembranosus', '{s}-femur'])))[0]
    bone = H(low_part(S.part('{s}-tibia')))[0]
    skin = nd.gaussian_filter(filled(H(low_part(S.part('skin')))[1]), 1.)  # its inner face
    high, low = H(low_part((v, f)))
    there = np.isfinite(low)
    # the bed made smooth: a sheet bridges the furrows between the tendons it lies on
    base = filled(bed)
    soft = nd.gaussian_filter(nd.maximum_filter(base, 3), 1.5)
    soft += nd.gaussian_filter(nd.maximum_filter((base - soft).clip(0), 3), 1.)
    X = np.arange(shape[0])[:, None] * np.ones(shape[1])
    front, rear = np.where(there, X, -1).max(0), np.where(there, X, 1e3).min(0)
    axis = nd.gaussian_filter1d(np.where(front >= 0, (front + rear) / 2, np.nan)[np.isfinite(np.where(front >= 0, front, np.nan))], 5, mode='nearest')
    axis = np.interp(np.arange(shape[1]), np.flatnonzero(front >= 0), axis)
    slide, broad = (PchipInterpolator(BESIDE_THE_KNEE[:, 0], BESIDE_THE_KNEE[:, i])(Z[0]) for i in (1, 2))
    to = axis + slide + (X - axis) * broad  # where across the shin each column of the muscle goes
    seen = lambda m: nd.map_coordinates(m, [to, np.arange(shape[1]) * np.ones(shape)], order=1, mode='nearest')
    grip = ease(X - front[None], -11, -5) * ease(-Z, -311, -301)  # its front border: there it holds on to the bone
    between = nd.gaussian_filter(nd.maximum_filter(filled(seen(bed - bone)), 5), 1.)  # but where gracilis lies between the two it stays on that
    grip *= ease(-between, -1., -.2)
    want = (seen(soft) + .3) * (1 - grip) + (seen(filled(bone)) - .6) * grip
    rest = np.minimum(want - low, 0) * ease(-Z, -395, -325)
    thick = nd.maximum_filter(np.where(there, high - low, 0), 5) / broad
    lid = seen(skin) - .3 - thick
    rest = np.minimum(rest, np.maximum(lid, seen(soft) - .4) - low)  # under the skin, as far as what lies beneath leaves it room
    even = nd.gaussian_filter(filled(np.where(there, rest, np.nan)), 3.)
    even += nd.gaussian_filter(filled(np.where(there, (rest - even) * grip, np.nan)), 1.2)
    c = round_shin(v)
    at = [c[:, 0] - lo[0], c[:, 1] - lo[1]]
    read = lambda m: nd.map_coordinates(m, at, order=1, mode='nearest')
    on = (v[:, 2] < 425) & (np.abs(c[:, 0]) < 85)
    face = read(filled(np.where(there, low, np.nan)))
    k = read(np.repeat(broad[None], shape[0], 0))
    r = face + read(even) + (c[:, 2] - face) / k
    turn = read(np.repeat(axis[None] + slide[None], shape[0], 0)) + (at[0] - read(np.repeat(axis[None], shape[0], 0))) * k + lo[0]
    w = np.stack([SHIN[0] - r * np.cos(turn / SHIN[2]), SHIN[1] - r * np.sin(turn / SHIN[2]), v[:, 2]], 1)
    return np.where(on[:, None], v + (w - v) * ease(-v[:, 2], -424, -404)[:, None], v)


# ------------------------------------------------------------------------------- B13, B14: the short muscles of the foot
TOES = 'big second third fourth little'.split()
METATARSALS = 'first second third fourth fifth'.split()


class Ray:
    """a metatarsal bone and the toe on it: axis, joint, and the bones as distance fields"""

    def __init__(self, S, i):
        self.v = S.part(f'{{s}}-{METATARSALS[i]}-metatarsal-bone')
        self.toe = S.part(f'proximal-phalanx-of-{{s}}-{TOES[i]}-toe')
        self.bone, self.first = K.Solid(*self.v, 1.), K.Solid(*self.toe, 1.)
        w = self.toe[0]
        self.joint = w[np.argsort(K.cKDTree(self.v[0]).query(w)[0])[:15]].mean(0)
        c = self.v[0].mean(0)
        self.axis = K.unit(self.joint - c)
        self.down = K.unit(w.mean(0) - self.joint)  # along the toe
        ar = np.linalg.norm(np.cross(self.v[0][self.v[1][:, 1]] - self.v[0][self.v[1][:, 0]], self.v[0][self.v[1][:, 2]] - self.v[0][self.v[1][:, 0]]), axis=1) / 2
        self.dots = K.G.scatter(*self.v, ar, .6)[0]

    def middle(self, o, u, t):
        """centre of its cross-section by a plane"""
        q = self.dots[np.abs((self.dots - o) @ u - t) < 1.2]
        return (q.min(0) + q.max(0)) / 2 if len(q) > 6 else np.full(3, np.nan)


def swept(q, line, up, wide, top, low):
    """a flattened sweep along a line as a field: about how far points lie outside it (negative: inside), and which point of the line is nearest;
    half width, and height above and below, one for each point of the line"""
    i = K.cKDTree(line).query(q)[1]
    t = K.G.tangent(line)
    n = K.unit(up - t * (up * t).sum(1)[:, None])
    d = q - line[i]
    x, h = (d * np.cross(n, t)[i]).sum(1), (d * n[i]).sum(1)
    end = (d * t[i]).sum(1) * ((i == 0) | (i == len(line) - 1))
    w, b = wide[i], np.where(h > 0, top[i], low[i])
    r = np.sqrt((x / w) ** 2 + (h / b) ** 2 + end ** 2)
    return (r - 1) * r / np.maximum(np.sqrt((x / w ** 2) ** 2 + (h / b ** 2) ** 2 + end ** 2), 1e-6), i


def least(a, b, soft):
    """the lesser of two fields, rounded over where they meet"""
    h = np.clip(.5 + .5 * (b - a) / soft, 0, 1)
    return b + (a - b) * h - soft * h * (1 - h)


def fleshed(box, step, field, limits, faces):
    """the skin of a field on a grid, kept clear of its neighbors: (field, how near) pairs"""
    lo, n, q = K.grid(*box, step)
    q = q.reshape(-1, 3)
    F = field(q)
    i = np.flatnonzero(F < 1.5)
    for near, limit in limits:
        F[i] = -least(-F[i], near(q[i], 4.)[0] - limit(q[i]), .3)
    v, f = K.drawn(nd.gaussian_filter(F.reshape(n).clip(-2, 2), 1.), lo, step)  # thin shreds go
    own = K.pieces(f, len(v))
    v, f = K.compact(v, f[own[f[:, 0]] == np.bincount(own).argmax()])
    v = K.taubin(v, f, 8)
    for even in (.01, .02, .03, .05):  # until it nowhere runs through itself
        w, g = K.thinned(v, f, faces, even=even)
        w = K.untangled(w, g)
        if not K.crossings(w, g)[1].any():
            break
    return w, g


def spindle(S, i, rays, others, through=None):
    """a two-headed muscle between two metatarsal bones, and its tendon to the side of a toe; it leaves a way for the vessels that go `through`"""
    a, b = rays[i], rays[i + 1]
    goal, side = (b, -1) if i == 0 else (a, 1)  # the first goes to the inner side of the second toe, the others to the outer sides of toes 2 to 4
    u = K.unit(a.axis + b.axis)
    o = (a.joint + b.joint) / 2
    t = np.arange(-72., 4., 1.)
    A1, B1 = (np.array([r.middle(o, u, x) for x in t]) for r in (a, b))
    ok = np.isfinite(A1[:, 0]) & np.isfinite(B1[:, 0])
    t, A1, B1 = t[ok], *(nd.gaussian_filter1d(x[ok], 2, axis=0, mode='nearest') for x in (A1, B1))
    across = K.unit(B1 - A1)
    up = K.unit(np.cross(across, u))
    up *= np.sign(up[:, 2:])
    mid = (A1 + B1) / 2
    for _ in range(12):  # halfway between the two bones
        mid += across * ((b.bone(mid, 20.)[0] - a.bone(mid, 20.)[0]) / 2)[:, None] * .8
    half = nd.gaussian_filter1d((a.bone(mid, 20.)[0] + b.bone(mid, 20.)[0]) / 2, 1.5, mode='nearest')
    shaft = np.flatnonzero(t < -14)
    tip = t[shaft[np.flatnonzero(half[shaft] < .9)[-1]]] if (half[shaft] < .9).any() else t[0]  # here the two heads begin
    at = lambda M, s: np.stack([np.interp(s, t, M[:, k]) for k in range(3)], -1)
    # the middle line: belly, then between the heads of the bones, then on to the side of the base of the toe
    base = K.dots(*goal.toe, .5)
    way = K.unit(at(across, 0) * side + at(up, 0) * .25)
    way = K.unit(way - goal.down * (way @ goal.down))

    def flank(x):
        """the side of the toe's first bone x mm beyond the joint"""
        r = (base - goal.joint) @ goal.down
        c = base[np.abs(r - x) < .8]
        c = (c.min(0) + c.max(0)) / 2
        k = np.arange(0, 14, .1)
        return c + way * k[np.argmax(goal.first(c + way * k[:, None])[0] > 0)]
    s = np.linspace(tip, -14, 30)
    pts = np.vstack([at(mid, s), at(mid, -7) + at(up, -7) * .8, at(mid, -2) + at(up, -2) * 1.2, flank(2.5) + way * .6])
    line = K.lead(pts, [a.bone, b.bone, goal.first, *others], (.5, .5, .5, 1., 1.2, .6, .6), fixed=(0, -1), rounds=120, stiff=2.5)
    line = K.G.resample(K.G.spline(np.vstack([line[:-1:4], line[-1:], flank(5) + way * .1, flank(8) - way * .8]), .3), .3)
    arc = K.G.arc(line)
    z = (line - o) @ u
    long = arc[np.argmin(np.abs(z + 13))]  # the belly's length
    f = arc / long
    look = lambda *ys: nd.gaussian_filter1d(np.interp(f, (0, .12, .25, .45, .65, .85, 1, 1.35, 2.2), ys), 4, mode='nearest')
    U = at(up, z)

    def field(q):
        F, i = swept(q, line, U, look(9, 9, 9, 9, 8, 4., 1.6, 1., .7), look(.9, 3.2, 5.4, 7., 6.6, 4.4, 2.3, 1.3, .9), look(.9, 3., 5., 7.2, 7., 4.2, 2.1, 1.3, .9))
        x = (q - o) @ u - tip
        k = np.flatnonzero((F < 2) & (x < 17))  # behind, each head is a tongue that thins out along the bone it comes from
        near = np.minimum(a.bone(q[k], 6.)[0], b.bone(q[k], 6.)[0])
        F[k] = -least(-F[k], np.interp(x[k], (0, 5, 10), (1.2, 3., 6.)) - near, 1.6)
        return F
    foot = K.cKDTree(line[-20:])
    limits = [(a.bone, lambda q: -.45), (b.bone, lambda q: -.45), (goal.first, lambda q: np.where(foot.query(q)[0] < 2.2, -.9, -.3)), *((w, lambda q: .25) for w in others)]
    limits += [(through, lambda q: .12)] if through else []
    v, faces = fleshed((line.min(0) - 10, line.max(0) + 10), .45, field, limits, 270)
    v[np.argmin(np.linalg.norm(v - line[-1], axis=1))] = line[-1]  # the tip, which smoothing drew back, sits in the bone
    return v, faces, ease(f[K.cKDTree(line).query(v)[1]], .72, 1.02), long, 2 * half[(t > tip + 8) & (t < -14)].max()


def slips(S, rays):
    """extensor digitorum brevis: a flat belly from the fore part of the heel bone, beside that for the great toe, which parts over the middle
    of the foot into three slips; their tendons join the outer sides of the long tendons of toes 2, 3 and 4"""
    bones = S.solid(['navicular-bone-of-{s}-foot', *(f'{{s}}-{b}' for b in ('calcaneus', 'cuboid-bone', 'lateral-cuneiform-bone', 'intermediate-cuneiform-bone', 'talus')),
                     *(f'{{s}}-{m}-metatarsal-bone' for m in METATARSALS), *(f'proximal-phalanx-of-{{s}}-{n}-toe' for n in TOES[1:4])], .8)
    heel = S.solid('{s}-calcaneus', 1.)
    under = S.solid('{s}-foot-arteries', 1.)  # the artery that crosses the instep beneath it
    cords, beside = S.solid(['{s}-extensor-digitorum-longus', '{s}-fibularis-tertius'], 1.), S.solid('{s}-extensor-hallucis-brevis', 1.)
    long_cords = S.part('{s}-extensor-digitorum-longus')[0]
    # rough courses (left foot): origin on the heel bone, then over the outer bones of the instep
    ways = [[(95, -74, -28.5), (103, -90, -23.5), (104.5, -103, -17.5), (107.5, -118, -17), (110.5, -134, -23)],
            [(97, -73, -32), (105.5, -90, -28.5), (109.5, -103, -22.5), (113, -118, -23), (117, -134, -29.5)],
            [(97, -73, -36.5), (106.5, -90, -34), (112.5, -103, -29.5), (117.5, -118, -30), (123.5, -134, -36.5)]]
    look = lambda f, *ys: nd.gaussian_filter1d(np.interp(f, (0, .06, .15, .35, .6, .85, 1.02, 1.1), ys), 3, mode='nearest')
    courses, cords_of = [], []
    for i, w in enumerate(ways):
        r = rays[i + 1]
        d = long_cords - r.joint
        z = d @ r.down
        ends = []
        for x, way in ((-3., .4), (3., -1.), (9., -2.3)):  # from the outer edge of the long tendon over the joint into it
            c = long_cords[np.abs(z - x) < 2.5]
            c = c[np.linalg.norm(c - c[np.argmin(np.linalg.norm(np.cross(c - r.joint, r.down), axis=1))], axis=1) < 5]
            out = K.unit(np.cross(r.down, (0, 0, 1.)))
            out *= np.sign(out[0])
            e = c.mean(0)
            ends.append(e + out * (np.abs((c - e) @ out).max() + way))
        for _ in range(12):  # the last point .9 mm deep in it, or in its middle
            d, g = cords(ends[-1])
            ends[-1] = ends[-1] - g[0] * np.clip(d[0] + .9, -.4, .6)
        s = heel.near(np.array(w[0], float))[0][0]
        j = ends[0] + (np.array(w[-1]) - ends[0]) * .45 - np.array([0, 0, 1.])
        l = np.vstack([s, *w[1:], j, *ends])  # lying on the bones as far as its last bit, which runs into the long tendon
        body = K.lead(l[:-2], [bones, under], np.interp(np.linspace(0, 1, 60), (0, .05, .14, .4, .55, .7, 1), (-.4, .8, 2.6, 2.8, 2., .6, .5)), over=[cords], rounds=200, stiff=4.)
        line = K.G.resample(K.G.spline(np.vstack([body[:-1:6], body[-1:], l[-2:]]), .5), .5)
        f = K.G.arc(line)
        f = f / ((.46, .47, .5)[i] * f[-1])  # 1 where the flesh ends
        up = K.unit(nd.gaussian_filter1d(bones(line, 40.)[1], 8, axis=0, mode='nearest'))
        flesh = f < 1.1
        cover = nd.gaussian_filter1d(nd.minimum_filter1d(cords(line, 12.)[0] - .2, 13), 9)  # it dips under the tendon that crosses it
        courses.append((line[flesh], up[flesh], look(f, 4.2, 5.2, 5.8, 6.1, 5., 3., 1.6, .8)[flesh], np.minimum(look(f, .5, 1.4, 2.8, 3.8, 3.5, 2., .9, .4), cover.clip(.4))[flesh],
                        look(f, .8, 1.6, 2.8, 3.6, 3.4, 2., .9, .4)[flesh], f[flesh]))
        q = np.interp(np.r_[.8, 1., 1.15, np.linspace(1.32, f[-1], 6)], f, np.arange(len(f)))
        p, n = (np.stack([np.interp(q, np.arange(len(f)), m[:, k]) for k in range(3)], 1) for m in (line, up))
        d, r = K.rounded(p, n, np.r_[.9, np.full(7, 1.1), .5], np.r_[.4, np.full(7, .6), .4], np.r_[.4, np.full(7, .6), .4], 6, 2.)
        cords_of.append(K.ringed(p[:, None] + d * r[..., None]))

    def field(q):
        F = np.full(len(q), 9.)
        some = np.flatnonzero(K.cKDTree(np.vstack([c[0] for c in courses])).query(q, distance_upper_bound=9.)[0] < 9)
        G = np.full(len(some), 9.)
        for line, up, wide, top, low, f in courses:
            H, i = swept(q[some], line, up, wide, top, low)
            G = least(G, H, np.interp(f[i], (0, .5, .9), (2.2, 2., .4)))
        F[some] = G
        return F
    start = K.cKDTree(np.vstack([c[0][c[5] < .12] for c in courses]))
    limits = [(bones, lambda q: np.where(start.query(q)[0] < 6, -.45, -.05)), (under, lambda q: .05), (cords, lambda q: .1), (beside, lambda q: .15)]
    every = np.vstack([c[0] for c in courses])
    v, f = fleshed((every.min(0) - 8, every.max(0) + 8), .5, field, limits, 430)
    full = K.cKDTree(every)
    return [(v, f, ease(np.concatenate([c[5] for c in courses])[full.query(v)[1]], .85, 1.1))] + [(v, f, np.ones(len(v))) for v, f in cords_of]


def beside_bone(S, sid, bone, plantar, dorsal):
    """a vessel that ran lengthwise through the first muscle, laid between it and the first metatarsal bone; the ends named stay where they are"""
    v, f = S.shape(*sid)
    own = K.pieces(f, len(v))
    mine = own == own[np.argmin(np.linalg.norm(v - (99, -157, -47), axis=1))]
    q = v[mine]
    c = q.mean(0)
    u = np.linalg.svd(q - c, full_matrices=False)[2][0]
    s = (q - c) @ (u * -np.sign(u[1]))  # forward
    t = np.arange(s.min() + 1, s.max() - .5, 1.)
    line = np.array([q[np.argsort(np.abs(s - x))[:10]].mean(0) for x in t])
    thick = np.linalg.norm(q - np.stack([np.interp(s, t, line[:, k]) for k in range(3)], 1), axis=1)
    d, g = bone(line, 15.)
    free = (ease(t, t[0] + 1, t[0] + 8) if plantar else 1) * (ease(-t, -t[-1] + 1, -t[-1] + 8) if dorsal else 1)
    move = nd.gaussian_filter1d(-g * (d - np.median(thick) - .15).clip(0)[:, None], 2, axis=0, mode='nearest') * np.reshape(free, (-1, 1))
    v = v.copy()
    v[mine] += np.stack([np.interp(s, t, move[:, k]) for k in range(3)], 1)
    return v, f, np.linalg.norm(move, axis=1).max()


def laid_over(S, v, f, muscle):
    """the deep nerve of the instep: under the tendon of the short extensor of the big toe, then up on to the first interosseous muscle, on which it
    runs in life, to the first web. Its last branch is drawn anew along that way; the twig it gives off goes with it"""
    M, tendon = K.Solid(*muscle, .6), S.solid('{s}-extensor-hallucis-brevis', .8)
    own = K.pieces(f, len(v))
    main, twig = sorted((j for j in np.unique(own) if (M(v[own == j], 9.)[0] < -.5).any()), key=lambda j: v[own == j][:, 1].max())[::-1]
    q = v[own == main]
    u = K.unit(q[np.argmin(q[:, 1])] - q[np.argmax(q[:, 1])])
    s = (q - q.mean(0)) @ u
    rings = np.split(np.argsort(s), np.flatnonzero(np.diff(np.sort(s)) > 1.2) + 1)
    c, thick = np.array([q[r].mean(0) for r in rings]), np.array([np.linalg.norm(q[r] - q[r].mean(0), axis=1).max() for r in rings])
    line = K.G.resample(K.G.spline(c, .5), .5)
    r = np.interp(K.G.arc(line), K.G.arc(c), thick)
    way = K.unit(np.array([.18, .45, .87]))  # square to the back of the foot there
    k = np.arange(-6, 14, .1)
    ray = (line[:, None] + way * k[:, None]).reshape(-1, 3)
    seen = lambda F: F(ray, 3.)[0].reshape(len(line), -1) < 0
    m, e = seen(M), seen(tendon)
    under = lambda x: np.where(x.any(1), k[x.argmax(1)], np.nan)
    over = lambda x: np.where(x.any(1), k[x.shape[1] - 1 - x[:, ::-1].argmax(1)], np.nan)
    low = np.nan_to_num(over(m) + r + .12, nan=-9)
    high = np.nan_to_num(nd.minimum_filter1d(np.nan_to_num(under(e), nan=99), 5) - r - .1, nan=99)
    low = np.where(high < 20, np.minimum(low, high), low)
    move = np.zeros(len(line))
    held = np.minimum(ease(K.G.arc(line), 3, 9), ease(-K.G.arc(line), -K.G.arc(line)[-1], -K.G.arc(line)[-1] + 8)) 
    for _ in range(400):
        move = nd.gaussian_filter1d(move, 5, mode='nearest') * held
        move = np.minimum(np.maximum(move, low), high)
    move = nd.gaussian_filter1d(move, 2, mode='nearest') * held
    path = line + way * move[:, None]
    new = K.G.tube(path, r, u=np.linspace(0, 1, 20), sides=6)
    v = v.copy()
    q = v[own == twig]
    v[own == twig] += way * np.interp((q - line[0]) @ u, (line - line[0]) @ u, move)[:, None]
    rest = K.compact(v, f[own[f[:, 0]] != main])
    print('    under the tendon by', np.round((-tendon(path, 9.)[0]).max(), 2))
    return *K.joined([rest, new]), move.max()


def foot():
    """The four two-headed muscles between the metatarsal bones, and the short extensor of toes 2 to 4: one flat belly from the upper and
    outer face of the heel bone, beside that of the great toe, that parts into three slips and three thin tendons under the long ones."""
    out, moved = {}, {}
    for name in ('left', 'right'):
        S = K.Side(name)
        rays = [Ray(S, i) for i in range(5)]
        others = [S.solid(q, 1.) for q in ('{s}-foot-plantar-interossei', '{s}-adductor-hallucis')]
        four, vessels = [], [S.shape('FJ2060', 'FJ2062'), S.shape('FJ2068', 'FJ2136')]  # vein and artery between the heads of the first
        for what, sid, dorsal in (('vein', ('FJ2119', 'FJ2174'), True), ('artery', ('FJ2095', 'FJ2204'), False)):
            v, f, most = beside_bone(S, sid, rays[0].bone, True, dorsal)
            vessels.append((v, f))
            moved[sid[S.k < 0]] = S.back(v, f)
            print(f'  {name} {what} in the first space moved by up to {most:.1f} mm to the bone')
        vessels = K.Solid(*K.joined(vessels), .5)
        for i in range(4):
            v, f, t, long, gap = spindle(S, i, rays, others, vessels if i == 0 else None)
            size = K.G.volume(v, f) / 1000
            print(f'  {name} interosseous {i + 1}: {size:.2f} cm3, belly {long:.0f} mm in a gap of up to {gap:.1f} mm, {len(f)} triangles, closed {K.closed(f)}')
            four.append((v, f, t))
        v, f, most = laid_over(S, *S.part('{s}-common-fibular-nerve'), four[0][:2])
        print(f'  {name} deep fibular nerve lifted by up to {most:.1f} mm on to the first of them')
        moved[f'nerves:{name}-common-fibular-nerve'] = S.back(v, f)
        three = slips(S, rays)
        print(f'  {name} extensor digitorum brevis:', ', '.join(f'{K.G.volume(*m[:2]) / 1000:.2f}' for m in three), 'cm3,', sum(len(m[1]) for m in three), 'triangles, closed', [K.closed(m[1]) for m in three])
        for part, some in (('foot-dorsal-interossei', four), ('extensor-digitorum-brevis', three)):
            out[f'{name}-{part}'] = *S.back(*K.joined(some)), np.concatenate([m[2] for m in some])
    return {'muscle': out, 'reshaped': moved}


# ----------------------------------------------------------------------------- B16: the hoods and bands on the backs of the fingers
def strip(a, b):
    """triangles between two rows of points, however many each has"""
    i = j = 0
    f = []
    while i < len(a) - 1 or j < len(b) - 1:
        if j == len(b) - 1 or (i < len(a) - 1 and (i + 1) / (len(a) - 1) <= (j + 1) / (len(b) - 1)):
            f.append((a[i], a[i + 1], b[j]))
            i += 1
        else:
            f.append((a[i], b[j + 1], b[j]))
            j += 1
    return f


def lens(top, low):
    """a thin closed sheet from two grids of points (stations, across, 3) that share their rim; the lower one may have fewer points across"""
    m, k, n = *top.shape[:2], low.shape[1]
    up = np.arange(m * k).reshape(m, k)
    down = np.concatenate([up[1:-1, :1], m * k + np.arange((m - 2) * (n - 2)).reshape(m - 2, n - 2), up[1:-1, -1:]], 1)
    f = []
    for i in range(m - 1):  # the diagonals mirror each other across the middle; at the corners none runs along an edge of the lower face
        for j in range(k - 1):
            p, q, r, s = up[i, j], up[i, j + 1], up[i + 1, j], up[i + 1, j + 1]
            f += [(p, q, r), (q, s, r)] if (i < m / 2) == (j >= k / 2) else [(p, q, s), (p, s, r)]
    face = np.array(f)
    rows = [up[0], *down, up[-1]]
    f += [t[::-1] for p, q in zip(rows[:-1], rows[1:]) for t in strip(p, q)]
    v, f = np.vstack([top.reshape(-1, 3), low[1:-1, 1:-1].reshape(-1, 3)]), np.array(f)
    return (v, f if K.G.volume(v, f) > 0 else f[:, ::-1]), face


def hood(S, finger, metacarpal, cords, skin):
    """The sheet on the back of a finger: it wraps the knuckle, narrows along the first bone round the cord, whose middle part ends on the
    middle bone; its two thick edges, the side bands, pass the next joint, draw together over the middle bone and end as one tendon on
    the base of the end bone, with thin sheet between them."""
    parts = [S.part(f'{{s}}-{metacarpal}-metacarpal-bone')] + [S.part(f'{w}-phalanx-of-{{s}}-{finger}-finger') for w in ('proximal', 'middle', 'distal')]
    bones = [K.Solid(*b, .8) for b in parts]
    J = []
    for (a, _), (b, _) in zip(parts[:-1], parts[1:]):
        d, i = K.cKDTree(a).query(b)
        k = np.argsort(d)[:15]
        J.append((b[k].mean(0) + a[i[k]].mean(0)) / 2)
    end = parts[3][0]
    tip = end[np.argmax(np.linalg.norm(end - J[2], axis=1))]
    back = parts[0][0].mean(0)
    line = K.G.resample(np.vstack([J[0] + (back - J[0]) * .5, *J, tip]), .5)
    line = nd.gaussian_filter1d(line, 6, axis=0, mode='nearest')  # the axis of the finger, its bends eased
    arc = K.G.arc(line)
    at = [arc[np.argmin(np.linalg.norm(line - j, axis=1))] for j in J]
    s = np.arange(at[0] - 8, at[2] + 6, .75)
    pick = lambda M, x: np.stack([np.interp(x, arc, M[:, k]) for k in range(3)], -1)
    c, t = pick(line, s), pick(K.G.tangent(line), s)
    flat = K.unit(np.cross(J[1] - J[0], tip - J[1]))  # square to the plane in which the finger bends
    knots, wide_ = [], []
    for k, (b, f) in enumerate(parts[1:]):  # each bone is broader than deep at its ends: that is its own left and right
        ax = K.unit(np.append(J, tip[None], 0)[k + 1] - J[k])
        ar = np.linalg.norm(np.cross(b[f[:, 1]] - b[f[:, 0]], b[f[:, 2]] - b[f[:, 0]]), axis=1) / 2
        dots = K.G.scatter(b, f, ar, .5)[0]
        x = (dots - J[k]) @ ax
        for near, far_ in (((x.min(), x.min() + 5), k > 0), ((x.max() - 5, x.max()), k < 2)):
            if far_:
                o = dots[(x > near[0]) & (x < near[1])]
                o = o - o.mean(0)
                o -= np.outer(o @ ax, ax)
                m = np.linalg.svd(o, full_matrices=False)[2][0]
                knots.append(at[k] + (near[0] + near[1]) / 2)
                wide_.append(m * np.sign(m @ flat))
    flat = np.stack([np.interp(s, knots, np.array(wide_)[:, k]) for k in range(3)], 1)
    flat = nd.gaussian_filter1d(flat, 6, axis=0, mode='nearest')
    out = K.unit(np.cross(flat, t))
    if out.mean(0) @ (J[1] - (J[0] + J[2]) / 2) < 0:  # the back of the finger is the outside of its bend
        out = -out
    side = np.cross(out, t)
    ph = np.radians(np.arange(-115, 116, 5.))
    ray = out[:, None] * np.cos(ph)[None, :, None] + side[:, None] * np.sin(ph)[None, :, None]
    R = np.arange(0, 15, .25)
    q = (c[:, None, None] + ray[:, :, None] * R[None, None, :, None]).reshape(-1, 3)
    D = np.min([B(q, 16.)[0] for B in bones], 0).reshape(len(s), len(ph), len(R))
    far = np.where((D < 0).any(2), R[len(R) - 1 - (D[:, :, ::-1] < 0).argmax(2)] + .1, 0)
    raw = far
    far = np.maximum(far, nd.grey_closing(far, (19, 1)))  # over the joints and along the waist of a bone it runs straight
    # how far out the skin lets it: to its inner face, or where the bone lies close under that, up to .5 mm into its thickness
    k = np.arange(0, 17, .25)
    q = (c[:, None, None] + ray[:, :, None] * k[None, None, :, None]).reshape(-1, 3)
    D = skin(q, 14.)[0].reshape(len(s), len(ph), len(k)) < 0
    inner = np.where(D.any(2), k[D.argmax(2)], 17.) - .15
    outer = np.where(D.any(2), k[len(k) - 1 - D[:, :, ::-1].argmax(2)], 17.) - .5
    room = nd.gaussian_filter(np.minimum(np.maximum(inner, far + .75), outer), 1, mode='nearest')
    # over the first bone it comes up to the cord, which sinks into it before the middle joint; beyond, it lies on the bone
    u = lambda *x: np.array([at[0] + (at[1] - at[0]) * a if a <= 1 else at[1] + (at[2] - at[1]) * (a - 1) if a <= 2 else at[2] + a - 2 for a in x])
    own = cords[(np.linalg.norm(cords - K.cKDTree(line).data[K.cKDTree(line).query(cords)[1]], axis=1) < 13)]
    x = arc[K.cKDTree(line).query(own)[1]]
    own, x = own[(x > s[0] - 2) & (x < at[1] + 4)], x[(x > s[0] - 2) & (x < at[1] + 4)]
    last = x.max()
    wrap, lies = far.copy(), np.full(len(s), np.nan)  # and where across the finger the cord lies (radians from the middle of its back)
    for i in range(len(s)):
        w = own[np.abs(x - s[i]) < 1.6]
        if len(w) < 4:
            continue
        o = np.array([(w - c[i]) @ side[i], (w - c[i]) @ out[i]]).mean(1)
        lies[i] = np.arctan2(*o)
        H = ConvexHull(np.vstack([np.stack([far[i] * np.sin(ph), far[i] * np.cos(ph)], 1), o, [0, -2.]]))
        n, b = H.equations[:, :2], H.equations[:, 2]
        g = n @ np.stack([np.sin(ph), np.cos(ph)])
        hull = np.where(g > 1e-6, -b[:, None] / np.where(g > 1e-6, g, 1), 1e9).min(0)
        wrap[i] += (hull - far[i]) * ease(-s[i], -last + 6, -last + 24) * ease(s[i], s[0] + 1, s[0] + 11)
    seen = np.flatnonzero(np.isfinite(lies))
    lies = np.interp(s, np.r_[s[seen], at[1] + 1, at[1] + 2], np.r_[lies[seen] * ease(-s[seen], -at[1], -at[1] + 14), 0, 0])  # it ends in the middle of the next bone
    wrap = np.maximum(nd.gaussian_filter(wrap, (4, 1.5), mode='nearest'), far + .1)
    # The net of the sheet, from the knuckle to the end bone. Its two thick edges are the side bands, which pass the middle joint on either side, draw
    # together over the middle bone and are one tendon at the last joint; between them lies the middle slip, from the cord to the base of the
    # middle bone. Bands and slip stand half a millimeter out of the thin sheet; the lines of the net run along their borders
    marks = u(-.13, 0, .2, .45, .75, 1, 1.25, 1.6, 1.85, 2, 6)
    S0 = np.r_[u(-.13, -.08, 0, .14, .29, .44, .59, .74, .88, 1, 1.13, 1.32, 1.57, 1.82), at[2] + .6, at[2] + 3.8]
    turn = lambda M, F, x: K.bilinear(M, (x - s[0]) / .75, (F - ph[0]) / np.radians(5.))
    half = np.radians(np.interp(S0, marks, (34, 78, 82, 58, 46, 47, 40, 24, 17, 18, 20)))
    base = np.maximum(np.minimum(wrap, room - .8), far)
    H = half * turn(base, 0 * S0, S0)  # half width in mm
    edge = H[:, None] - (H / 3.2).clip(0, 1)[:, None] * A(0, .5, 1.4, 2.1)
    middle = (np.interp(S0, s, lies) * turn(base, 0 * S0, S0)).clip(1.6 - edge[:, 3], edge[:, 3] - 1.6) if edge[:, 3].min() > 1.6 else 0 * S0
    slip = np.minimum(2.3, .8 * (edge[:, 3] - np.abs(middle)))[:, None] * A(-1, -.62, .62, 1)
    even = ease(-S0, *-u(.44, .14))[:, None]
    Y = np.concatenate([-edge, middle[:, None] + slip, edge[:, ::-1]], 1) * (1 - even) + H[:, None] * np.linspace(-1, 1, 12) * even
    band, slip, both = np.interp(S0, u(.3, .6, 1.6, 1.82), (0, .55, .55, .35)), np.interp(S0, np.r_[last - 20, last - 9, at[1] + 1, at[1] + 6], (0, .55, .55, 0)), .35 * ease(S0, *u(1.45, 1.8))
    thick = np.stack([0 * S0 - .1, band, band, both, both, np.maximum(slip, both)], 1) + .25
    thick = np.concatenate([thick, thick[:, ::-1]], 1)
    thick[0] = -.35  # its near edge lies on the knuckle
    thick[-1, 1:-1] = thick[-1, 1:-1].mean()
    c_, out_, side_ = (np.stack([np.interp(arc, s, M[:, k]) for k in range(3)], 1) for M in (c, out, side))

    def place(Y, over):
        """points at so many mm across the finger, and `over` above what the sheet lies on"""
        x = S0[:, None] + 3.5 * (Y / H[:, None]) ** 2 * np.exp(-(S0 - S0[0]) / 4)[:, None]  # its near edge is drawn back at the sides
        F = Y / H[:, None] * half[:, None]
        k = ease(x, at[2], at[2] + 3.6)  # it ends in the end bone
        r = (turn(base, F, x) + over) * (1 - k) + (turn(raw, F, x) - .55) * k
        return pick(c_, x) + (pick(out_, x) * np.cos(F)[..., None] + pick(side_, x) * np.sin(F)[..., None]) * r[..., None]
    under = edge[:, 1:3].mean(1)
    lower = np.stack([-H, -under, middle, under, H], 1) * (1 - even) + H[:, None] * np.linspace(-1, 1, 5) * even  # its lines lie under the raised parts
    hold = -.5 * (ease(S0, at[1] + 1, at[1] + 3) * ease(-S0, -at[1] - 8, -at[1] - 6))[:, None] * (1 - (lower / 2.5).clip(-1, 1) ** 2)  # the middle slip holds on the middle bone
    corner = np.random.default_rng(0).dirichlet((1, 1, 1), 24)
    for _ in range(8):  # wherever a bone would show through between its points it is raised, with a margin for the page, which thins both
        top = place(Y, thick)
        face = lens(top, top[:, ::2])[1]
        q = np.einsum('kc,fcd->fkd', corner, top.reshape(-1, 3)[face])
        need = (.35 - np.min([B(q.reshape(-1, 3), 4.)[0] for B in bones], 0)).clip(0).reshape(len(face), -1).max(1)
        need[:22] = 0  # the first strip comes out of the knuckle
        up = np.zeros(thick.size)
        np.maximum.at(up, face.ravel(), np.repeat(need, 3))
        thick = thick + up.reshape(thick.shape) * ((S0 > S0[0]) & (S0 < at[2] - 2))[:, None]
    bridge = turn(base - far, lower / H[:, None] * half[:, None], S0[:, None] + 0 * lower).clip(0, 1)  # where it stands off the bone it may be thicker
    (v, f), _ = lens(place(Y, thick), place(lower, hold - .6 * np.maximum(bridge, ease(-S0, *-u(.3, 0))[:, None])))
    i = np.argmin(np.abs(s - at[1]))
    way = K.unit(c[i] - pick(line, at[1] - 24))  # along the first bone, on which the cord ends
    flank = side_.mean(0) @ (S.part('{s}-first-metacarpal-bone')[0].mean(0) - parts[0][0].mean(0)) > 0  # the side band next to the thumb: its back, and the way off it
    top = np.stack([thick[:, 1:3].mean(1), thick[:, 9:11].mean(1)], 1)
    band = [place(np.stack([-under, under], 1), top + x)[S0 < at[1] - 1, int(flank)] for x in (0, 1)]
    return v, f, wrap - far, thick, (c[i], way, K.unit(out[i] - way * (out[i] @ way)), ((own - c[i]) @ way).max()), band


def open_end(v, f, o, way, where, tries):
    """a cord cut square to `way` at o, or up to a few mm beside it, where no fold makes a second rim: its points, its triangles without a lid,
    the rim in order, and how far beside o"""
    for x in tries:
        keep, g, _ = cut_short(v, f, o + way * x, way, where)
        hub = len(keep) - 1
        fan = (g == hub).any(1)
        after = {t[(list(t).index(hub) + 1) % 3]: t[(list(t).index(hub) + 2) % 3] for t in g[fan]}
        rim = [next(iter(after))]
        while after[rim[-1]] != rim[0] and len(rim) < len(after):
            rim.append(after[rim[-1]])
        if len(rim) == fan.sum() and after[rim[-1]] == rim[0]:
            return keep[:hub], g[~fan], np.array(rim), x
    raise ValueError('no clean cut')


def lofted(keep, f, rim, C, W, N, a, b, fade=9., press=None):
    """a cord drawn on from its open rim along the points C, with oval sections of half width a (along W) and half height b (along N); over the first
    `fade` mm the section goes over from that of the rim; press: what becomes of the points of a ring in the end"""
    c0 = (keep[rim].min(0) + keep[rim].max(0)) / 2
    o = keep[rim] - c0
    o = np.stack([o @ W[0], o @ N[0]], 1)
    th = np.unwrap(np.arctan2(o[:, 1] / np.ptp(o[:, 1]), o[:, 0] / np.ptp(o[:, 0])))
    even = np.linspace(0, 1, len(th), False) * 2 * np.pi * np.sign(th[-1] - th[0])
    th = nd.gaussian_filter1d(th - even, 1, mode='wrap') + even
    far = np.linalg.norm(C - c0, axis=1)
    rings = []
    for i in range(len(C)):
        e = np.stack([a[i] * np.cos(th), b[i] * np.sin(th)], 1)
        e = o + (e - o) * ease(far[i], 0, fade)
        e = C[i] + e[:, :1] * W[i] + e[:, 1:] * N[i]
        rings.append(press(i, e) if press else e)
    n, r = len(keep), len(rim)
    v = np.vstack([keep, *rings, rings[-1].mean(0)])
    rows = np.vstack([rim, n + np.arange(len(rings) * r).reshape(-1, r)])
    p, q = rows[:-1], rows[1:]
    p1, q1 = np.roll(p, -1, 1), np.roll(q, -1, 1)
    flip = ((np.arange(r) + np.arange(len(p))[:, None]) % 2 == 0)[..., None]
    f = np.vstack([f, np.where(flip, np.stack([p, p1, q], -1), np.stack([p, p1, q1], -1)).reshape(-1, 3), np.where(flip, np.stack([p1, q1, q], -1), np.stack([p, q1, q], -1)).reshape(-1, 3),
                   np.stack([rows[-1], np.roll(rows[-1], -1), np.full(r, len(v) - 1)], 1)])
    return v, f


NEARBY = A(0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6)


def drawn_in(v, f, sheet, joint, way, up, last):
    """The last 38 mm of a cord, frayed and folded at its tip, made anew from its own cut section: a clean tendon that follows its old line, grows
    narrow and flat and sinks into the sheet, where its middle slip goes on"""
    side = np.cross(up, way)
    x, y, h = ((v - joint) @ a for a in (way, side, up))
    beside = np.linalg.norm(v - joint - up * 7 - np.outer(x, way), axis=1) < 11
    X = np.arange(last - 47, last - 3., 1.)
    X = X[(np.abs(x[beside, None] - X) < 1.6).any(0)]
    near = [beside & (np.abs(x - a) < 1.6) for a in X]
    even = lambda a: nd.gaussian_filter1d(np.array(a), 3., mode='nearest')
    mid, top = even([(y[k].min() + y[k].max()) / 2 for k in near]), even([h[k].max() for k in near])
    wide, deep = even([np.ptp(y[k]) / 2 for k in near]), even([np.ptp(h[k]) / 2 for k in near])
    rise = np.arange(14, 0, -.1)
    q = joint + X[:, None, None] * way + mid[:, None, None] * side + rise[None, :, None] * up
    hit = np.abs(sheet(q.reshape(-1, 3), 15.)[0]).reshape(len(X), -1) < .15
    lid = even(np.interp(X, X[hit.any(1)], rise[hit.argmax(1)][hit.any(1)] - .15))
    keep, f, rim, beyond = open_end(v, f, joint + way * (last - 38), way, beside, NEARBY)
    start = last - 38 + beyond
    x = np.r_[np.arange(start + 2.4, last - 5, 2.9), last - 4]
    k = ease(x, last - 28, last - 11)
    m, t, w, d, l = (np.interp(x, X, a) for a in (mid, top, wide, deep, lid))
    a, b = np.minimum(w, 2.6) * (1 - .45 * k), np.minimum(d, 1.6) * (1 - k) + .45 * k
    crown = t + (l - .3 - t) * k  # its back: from where it was to just under the face of the sheet
    first = ((keep[rim].min(0) + keep[rim].max(0)) / 2 - joint) @ np.stack([side, up], 1)
    C = first + (np.stack([m, crown - b], 1) - first) * ease(x, start, start + 9)[:, None]
    C = joint + x[:, None] * way + C[:, :1] * side + C[:, 1:] * up

    def press(i, e):  # none of it comes up again where the sheet dips
        for _ in range(4 if k[i] > .75 else 0):
            d, g = sheet(e, 9.)
            e = e - up * ((d + .15).clip(0) * (g @ up > .3))[:, None]
        return e
    same = np.ones((len(x), 1))
    v, f = lofted(keep, f, rim, C, same * side, same * up, a, b, press=press)
    return v, f, (t - crown).max()


def into_the_band(v, f, sheets):
    """The four lumbricals ended inside the cords of the long extensor, which now sink into the sheet. The last bit of each is drawn anew as a slim tendon
    that runs beside the knuckle on to the sheet and into its thick edge on the thumb's side of the finger, the side band it belongs to; crumbs of the broken fourth one go."""
    own = K.pieces(f, len(v))
    out = []
    for k in np.unique(own):
        if (own == k).sum() < 100:
            continue
        p, g = K.compact(v, f[own[f[:, 0]] == k])
        tip = p[p[:, 2].argmin()]
        band, sheet = min(sheets, key=lambda s: K.cKDTree(s[0][0]).query(tip)[0])
        fine = K.G.resample(band[0], .5)
        off = K.unit(np.stack([np.interp(K.G.arc(fine), K.G.arc(band[0]), (band[1] - band[0])[:, c]) for c in range(3)], 1))
        fine, off = nd.gaussian_filter1d(fine, 2, axis=0, mode='nearest'), nd.gaussian_filter1d(off, 6, axis=0, mode='nearest')
        s = K.along(p, g, np.flatnonzero(np.linalg.norm(p - tip, axis=1) < 1.5), 60.)
        on = np.isfinite(s)
        knots = np.arange(0, 55.1, 1.)
        C = nd.gaussian_filter1d(np.array([np.average(p[on], axis=0, weights=np.exp(-((s[on] - a) / 1.5) ** 2) + 1e-12) for a in knots]), 2, axis=0, mode='nearest')
        q = K.cKDTree(fine).query(C)[1]  # how far down the finger, in half millimeters along the band
        end = min(q[0], len(fine) - 1) - 6
        cut = np.flatnonzero(q >= 14)[-1]
        keep, g, rim, _ = open_end(p, g, C[cut], K.unit(C[cut - 2] - C[cut + 2]), True, NEARBY)
        c0 = (keep[rim].min(0) + keep[rim].max(0)) / 2
        start = K.cKDTree(fine).query(c0)[1]
        u = np.arange(start, end + 1)
        far = (u - start) / 2.  # mm
        i = np.argsort(q[:cut + 1], kind='stable')
        old = np.stack([np.interp(u, q[i], C[i, c]) for c in range(3)], 1)
        old += (c0 - old[0]) * ease(-far, -8, 0)[:, None]
        b, a = np.interp(far, (0, 8, far[-1] - 9, far[-1]), (1., .7, .55, .25)), np.interp(far, (0, 10, far[-1] - 9, far[-1]), (1.7, 1.4, 1.1, .6))
        n = off[u]
        goal = fine[u] + n * ((b + .05) - (b + .45) * ease(far, far[-1] - 13, far[-1] - 3))[:, None]  # it lies on the sheet, then goes under its face
        P = old + (goal - old) * ease(far, 2, .55 * far[-1])[:, None]
        for _ in range(5):
            d = sheet(P, 12.)[0]
            P += n * ((b - d).clip(0, 1) * (d > -2) * ease(-far, -far[-1] + 13, -far[-1] + 18) * ease(far, 0, 4))[:, None]
            P[1:] = nd.gaussian_filter1d(P, 2.5, axis=0, mode='nearest')[1:]
        T = K.unit(np.gradient(P, axis=0))
        n0 = np.cross(np.linalg.svd(keep[rim] - c0, full_matrices=False)[2][0], T[0])
        n0 *= np.sign(n0 @ n[0])
        n = n0 + (n - n0) * ease(far, 0, 9)[:, None]
        n = K.unit(n - T * (n * T).sum(1)[:, None])
        i = np.r_[np.arange(4, len(u) - 2, 5), len(u) - 1]
        out.append(lofted(keep, g, rim, P[i], np.cross(T, n)[i], n[i], a[i], b[i], 7.))
        print(f'    a lumbrical cut {cut} mm before its tip, drawn on over {far[-1]:.0f} mm')
    return K.joined(out)


def cut_short(v, f, o, a, where=True):
    """what lies beyond a plane taken off, the opening closed; also the points of the new end. where: the points this is about"""
    x = np.where(where, (v - o) @ a, -1)
    f = f[(x[f] < 0).any(1)]
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    e = np.where((x[e[:, 0]] < 0)[:, None], e, e[:, ::-1])
    e = e[(x[e[:, 0]] < 0) & (x[e[:, 1]] >= 0)]
    to, n = np.zeros_like(v), np.zeros(len(v))
    np.add.at(to, e[:, 1], v[e[:, 0]] + (v[e[:, 1]] - v[e[:, 0]]) * (x[e[:, 0]] / (x[e[:, 0]] - x[e[:, 1]]))[:, None])
    np.add.at(n, e[:, 1], 1)
    v = np.where((n > 0)[:, None], to / np.maximum(n, 1)[:, None], v)
    d = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, back, k = np.unique(np.sort(d, 1), axis=0, return_inverse=True, return_counts=True)
    rim = d[k[back.ravel()] == 1]
    v = np.vstack([v, v[rim[:, 0]].mean(0)])
    f = np.vstack([f, np.stack([rim[:, 1], rim[:, 0], np.full(len(rim), len(v) - 1)], 1)])
    used, f = np.unique(f, return_inverse=True)
    f = f.reshape(-1, 3)
    ring = np.zeros(len(v), bool)
    ring[rim[:, 0]] = ring[-1] = True
    return v[used], f, np.flatnonzero(ring[used])


def to_the_knuckle(S, cords):
    """extensor indicis ends beside the index cord at the knuckle: what ran on to the fingertip goes, and the last bit bends into the cord"""
    a, b = (S.part(q)[0] for q in ('{s}-second-metacarpal-bone', 'proximal-phalanx-of-{s}-index-finger'))
    c = S.part('middle-phalanx-of-{s}-index-finger')[0]
    joint = b[np.argsort(K.cKDTree(a).query(b)[0])[:15]].mean(0)
    way = K.unit(b[np.argsort(K.cKDTree(c).query(b)[0])[:15]].mean(0) - joint)
    v, f = S.shape('FJ1493M', 'FJ1493', full=True)
    v, f, ring = cut_short(v, f, joint + way * 7, way)
    end = v[ring].mean(0)
    w = cords[np.abs((cords - end) @ way) < 1.5]
    goal = w[np.linalg.norm(w - w[np.argmin(np.linalg.norm(w - end, axis=1))], axis=1) < 5].mean(0)
    d = K.along(v, f, ring, 16.)
    on = np.isfinite(d)
    k = ease(-d[on], -16, 0)
    centre = np.array([np.average(v[on], axis=0, weights=np.exp(-((d[on] - x) / 1.5) ** 2)) for x in np.arange(0, 17.)])
    mid = np.stack([np.interp(d[on], np.arange(0, 17.), centre[:, j]) for j in range(3)], 1)
    u = v.copy()
    u[on] = mid + (v[on] - mid) * (1 - .45 * ease(-d[on], -8, 0))[:, None] + (goal - end) * (k * .8)[:, None]
    return u, f, np.linalg.norm(goal - end)


def fingers():
    """Hood, side bands and end tendon of the long extensor on fingers 2 to 5; and the extra extensor of the index finger, which ran on to the
    fingertip, cut back to the knuckle, where it joins the cord of the long one."""
    out, moved = {}, {}
    for name in ('left', 'right'):
        S = K.Side(name)
        cords, skin = S.part('{s}-extensor-digitorum')[0], S.solid('skin', 1.5)
        four, sheets, (long_, g) = [], [], S.shape('FJ1492M', 'FJ1492', full=True)
        weight = len(g)
        for finger, metacarpal in zip(('index', 'middle', 'ring', 'little'), ('second', 'third', 'fourth', 'fifth')):
            v, f, off, thick, middle, band = hood(S, finger, metacarpal, cords, skin)
            sheets.append((band, K.Solid(v, f, .5)))
            long_, g, deep = drawn_in(long_, g, sheets[-1][1], *middle)
            print(f'  {name} {finger}: {len(f)} triangles, closed {K.closed(f)}, {thick.max() + .1:.1f} mm thick at most, up to {off.max():.1f} mm off the bone; the cord\'s end sunk by {deep:.1f} mm')
            four.append((v, f))
        print(f'  {name} long extensor: {len(g)} triangles, was {weight}, closed {K.closed(g)}, {K.crossings(long_, g)[1].sum()} edges through itself')
        small, h = S.shape('FJ1510M', 'FJ1510', full=True)
        small, h = into_the_band(small, h, sheets)
        print(f'  {name} lumbricals: {len(h)} triangles, closed {K.closed(h)}, {K.crossings(small, h)[1].sum()} edges through itself')
        moved[('FJ1510M', 'FJ1510')[name == 'right']] = S.back(small, h)
        out[f'{name}-extensor-digitorum'] = S.back(*K.joined(four))
        v, f, far = to_the_knuckle(S, cords)
        print(f'  {name} extensor indicis: {len(f)} triangles, closed {K.closed(f)}, ends {far:.1f} mm beside the middle of the cord')
        moved[('FJ1493M', 'FJ1493')[name == 'right']] = S.back(v, f)
        moved[('FJ1492M', 'FJ1492')[name == 'right']] = S.back(long_, g)
    return {'tendon': out, 'reshaped': moved}


# ------------------------------------------------------------------------------------------------------ B15: multifidus
SPINE = ['axis'] + [f'{n}-cervical-vertebra' for n in 'third fourth fifth sixth seventh'.split()] + [f'{n}-thoracic-vertebra' for n in
         'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split()] + [f'{n}-lumbar-vertebra' for n in 'first second third fourth fifth'.split()]
C2, T1, T11, T12, L1, L2, L3, L4, L5 = 0, 6, 16, 17, 18, 19, 20, 21, 22  # rows of that list
# longissimus in the loin, level by level: z, how far out its outer edge lies in the source and here, how much of its width it keeps, how far back it moves
ASIDE = A((840, 15, 25, 1, 0), (860, 17.5, 30, 1, 0), (875, 19, 33, .95, 0), (895, 22, 38, .8, 0), (915, 23.5, 45.5, .8, 2.5), (935, 26.5, 54.5, .87, 2), (955, 29.5, 61, .95, 2.5),
          (975, 31, 62, 1, 2), (995, 33, 59, 1, 2), (1015, 36, 56, 1, 1.5), (1035, 39.5, 51.5, 1, .8), (1055, 43, 47, 1, 0), (1072, 46.5, 46.5, 1, 0))


def nearest(m):
    """a map with its gaps filled from the nearest place that has a value"""
    return m[tuple(nd.distance_transform_edt(np.isnan(m), return_distances=False, return_indices=True))]


def aside(S, bone):
    """The longest part of the back muscle lies in the loin where multifidus belongs, right against the spines. Its lower end moves outward as a
    whole, into the empty space before iliocostalis, by a smooth amount at every level; its slips keep their hold on the side processes."""
    v, f = S.shape('FJ1535M', 'FJ1535', full=True)
    tips = np.flatnonzero((np.abs(bone(v, 6.)[0]) < 1) & (v[:, 0] > 16) & (v[:, 1] < -52) & (v[:, 2] > 960))
    k = ease(np.minimum(K.along(v, f, tips, 40.), 40), 2, 34)
    was, now, keep, back = (PchipInterpolator(ASIDE[:, 0], ASIDE[:, i])(v[:, 2].clip(ASIDE[0, 0], ASIDE[-1, 0])) for i in (1, 2, 3, 4))
    w = v.copy()
    w[:, 0] += (now + (v[:, 0] - was) * keep - v[:, 0]) * k
    w[:, 1] += back * k
    return v, w, f


def thinner(S):
    """The lower end of iliocostalis filled the hollow on the back of the sacrum almost down to the bone, where multifidus starts in life. From its deep side
    it is made up to two fifths thinner there; its back and its tip stay where they are."""
    v, f = S.shape('FJ1527M', 'FJ1527', full=True)
    lo, shape = (0., 826.), (70, 110)
    back = nd.gaussian_filter(nearest(K.heights(v, f, (0, 2), lo, 1., shape)[0]), 1.5)
    share = .42 * ease(v[:, 2], 837, 850) * ease(-v[:, 2], -922, -902)
    w = v.copy()
    w[:, 1] += (K.bilinear(back, v[:, 0] - lo[0], v[:, 2] - lo[1]) - v[:, 1]).clip(0) * share
    return w, f


def common_tendon(x0, bones, cover, muscles, cols=8):
    """The flat tendon by which the long back muscles hold on the middle crest of the sacrum and on the spines of the loin: a sheet from there
    over multifidus, right under what covers it, into the inner border of iliocostalis and longissimus; beside the last two
    spines of the chest it grows thin and runs out"""
    lo, shape = (x0, 840.), (60, 281)
    level, grid = lo[1] + np.arange(shape[1]), np.arange(shape[0])
    high = lambda ms, k: (np.fmin if k else np.fmax).reduce([K.heights(*m, (0, 2), lo, 1., shape)[k] for m in ms])
    roof, back, front = high(cover, 1), high(muscles, 0), high(muscles, 1)
    roof = nd.gaussian_filter(nd.minimum_filter(nearest(roof), 5), 2.5)
    solid = K.joined([(b.v, b.f) for b in bones])
    tip = nd.gaussian_filter1d(nd.grey_closing(np.nanmax(K.heights(*solid, (0, 2), lo, 1., (2, shape[1]))[0], 0), 45), 3)  # of the spines
    rows = np.linspace(856, 1094, 30)
    j = (rows - lo[1]).astype(int)
    edge = nd.gaussian_filter1d(nd.median_filter(np.isfinite(back).argmax(0).astype(float), 9), 5)[j]  # their inner border
    F = K.Solid(*solid, 1.)
    line = []
    for r, z in enumerate(rows):
        xl = edge[r] + 6
        yl = np.interp(xl, grid, nearest((back - .35 * (back - front).clip(0, 9))[:, j[r]]))
        yb = min(tip[j[r]] - 3, roof[0, j[r]] - 1.2)
        x = np.arange(14, .1, -.2)
        held = F(np.c_[x + x0, 0 * x + yb, 0 * x + z], 20.)[0] < -.7
        line.append((x[held.argmax()] if held.any() else .25, yb, xl, yl))
    xb, yb, xl, yl = nd.gaussian_filter1d(A(*line), 1., axis=0, mode='nearest').T
    xb = xb.clip(.25)
    xb += (xl - 4 - xb) * ease(rows, 1066, 1100)  # its upper end leaves the spines and runs out into longissimus
    share = np.linspace(0, 1, cols)
    thick = np.interp(share, (0, .15, .7, 1), (1.4, 1.7, 1.4, .6))
    rings, full = [], thick
    for r, z in enumerate(rows):
        thick = full * (1 - .6 * ease(z, 1058, 1092))
        x = xb[r] + (xl[r] - xb[r]) * share
        lid = np.interp(x, grid, roof[:, j[r]]) - .3
        y = yb[r] + (lid - thick / 2 - yb[r]) * ease(x - xb[r], 0, 7)
        y = np.minimum(y + (yl[r] - y) * ease(x, xl[r] - 9, xl[r]), lid - thick / 2)
        p = np.c_[x + x0, y]
        t = K.unit(np.gradient(p, axis=0))
        n = np.c_[-t[:, 1], t[:, 0]] * thick[:, None] / 2
        rings.append(np.c_[np.vstack([p + n, (p - n)[::-1]]), np.full(2 * cols, z)])
    return K.ringed(rings, ('zip', 'zip'))


def marks(S, x0):
    """where the bundles grip: a function that gives a point on the side of a spine, and one on the side process of a level or on the back of
    the sacrum (how far out, how high)"""
    bones = [K.Solid(*S.part(p), 1.) for p in SPINE] + [K.Solid(*S.part('sacrum'), 1.), K.Solid(*S.part('{s}-hip-bone'), 1.)]

    dots = {}

    def hit(B, o, d, far=40.):
        k = np.arange(0, far, .2)
        q = np.array(o, float) + np.array(d, float) * k[:, None]
        w = B(q, 40.)[0] < 0
        return q[w.argmax()] if w.any() else None

    def spine(k, along):
        """on the side of spine k, `along` of its length from the arch to its tip, a third up from its lower edge"""
        if k not in dots:
            v, f = bones[k].v, bones[k].f
            q = K.G.scatter(v, f, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2, .6)[0]
            dots[k] = q[np.abs(q[:, 0] - x0) < 2.5]
        m = dots[k]
        y = np.sort(m[:, 1])
        gap = np.argmax(np.diff(y))  # the canal
        a, b = y[gap + 1], y[-1]
        at = a + (b - a) * along
        z = m[(np.abs(m[:, 1] - at) < 2.5)][:, 2]
        z = z.min() + .35 * np.ptp(z)
        for dy in (0, -1.5, 1.5, -3, 3):
            q = hit(bones[k], (x0 + 14, at + dy, z), (-1, 0, 0), 19.)
            if q is not None:
                return q, bones[k]

    def side(k):
        if k == 'hip':  # the inner face of the rear upper spine of the hip bone
            return hit(bones[-1], (x0 + 25, -10.5, 894), (1, 0, 0)), bones[-1]
        if isinstance(k, tuple):
            return hit(bones[-2], (x0 + k[0], 5, k[1]), (0, -1, 0)), bones[-2]
        v = bones[k].v
        x = v[:, 0] - x0
        up = v[:, 2] > np.percentile(v[:, 2], 60)
        if k < T1:  # the back of the joint pillar
            r = v[(x > 14) & (x < 21)]
            return hit(bones[k], (x0 + 17.5, r[:, 1].max() + 4, np.median(r[r[:, 1] > np.percentile(r[:, 1], 70)][:, 2])), (0, -1, 0)), bones[k]
        r = v[up & (x > (20 if k < T11 else 8)) & (x < 30)]
        r = r[np.argmax(r[:, 1])]
        if k < T11:  # in the chest the root of the side process, before semispinalis
            for dx in (0, -1.5, 1.5, -3):
                for dz in (0, 1.5, -1.5, 3):
                    q = hit(bones[k], (x0 + 17 + dx, r[1] + 8, r[2] - .5 + dz), (0, -1, 0), 24.)
                    if q is not None and abs(q[1] - r[1]) < 7:
                        return q, bones[k]
        return r - (0, .3, 0), bones[k]
    return bones, spine, side


def bundles():
    """(spine, level of the side process or place on the sacrum or the hip bone, how far out on the spine, thickness, how far back in the groove: 0 on the
    bone, 1 under the cover)"""
    out = [(C2, C2 + n, along, 1.75, deep) for n, along, deep in ((2, .3, .1), (2, .6, .4), (3, .5, .6), (3, .85, .9))]
    for k in range(C2 + 1, L3 + 1):
        r = 2.6 if k < T1 else 2.4 if k < 15 else 3. if k < T12 else 4.
        out += [(k, k + n, along, r * q, deep) for n, along, q, deep in ((2, .35, 1, .15), (3, .62, 1.1, .5), (4, .7 if k in (T12 - 1, T12) else .86, 1.1, .85)) if k + n <= L5 and (n < 4 or k > 4)]
    return out + [(L1, 'hip', .93, 3.2, .95), (L1, (23.5, 883), .85, 4., .8), (L2, (22, 872), .92, 4., .9), (L2, (19, 893), .7, 4., .6), (L3, (22.5, 853), .84, 3.4, .95), (L3, (18.5, 868), .72, 4., .75),
                  (L3, (17, 889), .6, 4., .4), (L4, (19.5, 843), .92, 3.4, .9), (L4, (15, 868.5), .75, 4., .65), (L4, (13.5, 891), .5, 4., .3), (L5, (15.5, 841), .72, 3.2, .85), (L5, (12, 871), .58, 4., .6), (L5, (10, 888), .42, 4., .3)]


def turned(n):
    """the rotation that takes the upright direction to n by the shortest way"""
    c, w = n[2], np.cross((0, 0, 1), n)
    m = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + m + m @ m / (1 + c)


def packed(x0, bones, spine, side, small, sheets, beside):
    """The bundles share the groove between the bone and the longer back muscles level by level: each takes what is nearest to it, moves to the
    middle of it, stays an even curve from end to end and swells until it meets its neighbors."""
    lo, step, wide, tall = (x0, 828.), 2., 46, 632
    solid, cover = [(b.v, b.f) for b in bones] + small, sheets + beside
    floor, roof = K.groove(solid, cover, lo, 1., (wide, tall), least=4.)
    for m, thin in zip((floor, roof), K.groove(solid, cover, lo, 1., (wide, 50), least=1.5)):  # low on the sacrum the groove is shallow
        m[:, :50] = thin
    floor, roof = (nd.median_filter(nearest(np.where(np.isnan(roof) | np.isnan(floor), np.nan, m)), 5) for m in (floor, roof))
    fronts = [K.heights(*m, (0, 2), lo, 1., roof.shape)[1] for m in sheets]
    for j in np.flatnonzero(np.isfinite(fronts[0]).any(0)):  # nothing leaves by the inner border of the common tendon
        i = np.isfinite(fronts[0][:, j]).argmax() + 1
        roof[:i, j] = np.minimum(roof[:i, j], np.nanmin(fronts[0][:i + 1, j]))
    semi = K.heights(*beside[0], (0, 2), lo, 1., roof.shape)[1]
    for j in np.flatnonzero(np.isfinite(semi).any(0)):  # nor round the outer border of semispinalis in the chest, which covers it
        i = np.flatnonzero(np.isfinite(semi[:, j]))[-1]
        roof[i:, j] = np.minimum(roof[i:, j], np.nanmax(semi[i - 2:i + 1, j]))
    z, level = lo[1] + np.arange(tall), lo[1] + step * np.arange(tall // 2)
    joints = np.array([side(k)[0] for k in range(T12, L5 + 1)])[::-1]
    beyond = (np.arange(wide)[:, None] > np.interp(z, joints[:, 2], joints[:, 0]) - x0) & (z > 912) & (z < 1085)
    floor = np.where(beyond, np.maximum(floor, np.interp(z, joints[:, 2], joints[:, 1]) - 4), floor)  # beside the joints of the loin the groove ends
    floor = nd.grey_closing(floor, (3, 27))  # the gaps between one arch and the next are bridged, as the ligaments do
    floor, roof = nd.gaussian_filter(floor, .7)[:, ::2] + .1, nd.gaussian_filter(roof, .7)[:, ::2] - .3
    wall = np.interp(level, np.r_[828, 850, 866, 880, 892, 912, joints[:, 2], 1085, 1110], np.r_[24, 27, 29, 30, 42, 40, joints[:, 0] - x0 + np.interp(joints[:, 2], (930, 1000, 1060), (12, 9, 5)), 23, 23])
    h, ys = .5, np.arange(np.nanmin(floor), np.nanmax(roof), .5)
    a, b, c = np.meshgrid(np.arange(0, wide - 1, h), ys, np.arange(len(level)), indexing='ij')
    free = (b > K.bilinear(floor, a, c)) & (b < K.bilinear(roof, a, c)) & (a > .35) & (a < wall[c])
    free &= ~K.filled(solid + cover, lo, (h, step), (a.shape[0], len(level)), ys)
    area = free.sum((0, 1)) * h * h

    rows = bundles()
    n, m = len(rows), len(level)
    low_end, top_end = np.array([side(r[1])[0] for r in rows]), np.array([spine(r[0], r[2])[0] for r in rows])
    size = np.array([r[3] for r in rows])
    fleshy = np.array([isinstance(r[1], (tuple, str)) for r in rows])  # broad and fleshy on the sacrum, by a short tendon from a side process
    u = (level[None] - low_end[:, 2:]) / (top_end[:, 2:] - low_end[:, 2:])
    on = (u > 0) & (u < 1)
    at = (0, .12, .3, .7, .88, 1)
    thick = np.where(fleshy[:, None], PchipInterpolator(at, (.8, .95, 1, 1, .65, .4))(u.clip(0, 1)), PchipInterpolator(at, (.4, .75, 1, 1, .65, .4))(u.clip(0, 1)))
    R = np.where(on, size[:, None] * thick, 0)
    fill = nd.gaussian_filter1d(np.sqrt(area / (np.pi * (R ** 2).sum(0)).clip(1)).clip(.6, 1.7), 4)  # as thick as the groove has room for
    fill = np.minimum(fill, np.interp(level, (1390, 1420), (1.7, 1.)))  # and slim at its upper end, where it runs out
    R = R * fill
    chord = (low_end[:, None] + (top_end - low_end)[:, None] * u.clip(0, 1)[..., None])[..., :2] - (x0, 0)
    waves = np.sin(np.pi * u.clip(0, 1)[..., None] * np.arange(1, 4))
    bend = [waves[i][on[i]] * (1 - .0025 * np.arange(1, 4) ** 4) @ np.linalg.pinv(waves[i][on[i]]) for i in range(n)]  # a bend costs the more the sharper it is
    away = ease(np.minimum(u, 1 - u) * (top_end[:, 2:] - low_end[:, 2:]), 2, 12)  # near its ends a line belongs to the bone
    C = chord.copy()
    for i in range(n):  # to begin with each at its own depth in the groove
        p, q = (K.bilinear(w, C[i, :, 0], np.arange(m)) for w in (floor, roof))
        C[i, :, 1] += (p + (q - p) * rows[i][4] - C[i, :, 1]) * away[i]
    for turn in range(60):
        got = K.shares(free, h, ys[0], C, R, 2.4)
        middle = got[..., 1:] / got[..., :1].clip(1e-6)
        shift = np.where((got[..., 0] > 1)[..., None], middle - C, 0) * away[..., None]
        for i in range(n):
            k = on[i]
            C[i, k] = chord[i, k] + bend[i] @ (C[i, k] + shift[i, k] * .7 - chord[i, k])
    got = K.shares(free, h, ys[0], C, R, 2.4)
    middle = np.where((got[..., 0] > 1)[..., None], got[..., 1:] / got[..., :1].clip(1e-6), C)
    for i in range(n):
        k = on[i]
        middle[i, k] = C[i, k] + nd.gaussian_filter1d(middle[i, k] - C[i, k], 4., axis=0, mode='nearest')
    made, around = [], 8
    th = np.arange(around) / around * 2 * np.pi
    ways = np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    reach = K.reaches(free, h, ys[0], C, R, 2.6, ways[:, :2], middle)
    for i, (k, low, along, r, _) in enumerate(rows):
        j = np.flatnonzero(on[i])
        r = r * fill[j].mean()
        q = nd.gaussian_filter1d(nd.gaussian_filter1d(reach[i, j], 4., axis=0, mode='nearest'), .5, axis=1, mode='wrap').clip(1.9 if fleshy[i] else 1.1) * 1.12
        far = np.linalg.norm(top_end[i] - low_end[i])
        at = np.linspace(4 / far, 1 - 4 / far, round(far / 33 + 3.6) - (T1 <= k < T12 and low == k + 2))
        w = np.interp(at, u[i, j], np.arange(len(j)))
        ring = lambda a: np.stack([np.interp(w, np.arange(len(j)), a[:, c]) for c in range(a.shape[1])], 1)
        near = np.minimum(at, 1 - at)[:, None] * far  # from its end on each widens gradually
        v = ring(np.c_[middle[i, j] + (x0, 0), level[j]])[:, None] + ways[None] * np.minimum(ring(q), 1.8 + .55 * near)[..., None]
        tips = []
        for end, B, up, s in ((low_end[i], side(low)[1], 1, thick[i, j[0]]), (top_end[i], spine(k, along)[1], -1, thick[i, j[-1]])):  # flat on its bone, .7 mm in it
            e = B.near(end[None])[0][0]
            nrm = B(e[None] + 1e-4)[1][0]
            if fleshy[i] and up == 1:  # along the bone it runs out flat: its section leans over on to the bone and sinks in
                way = K.unit(v[1].mean(0) - e)
                nrm = K.unit(nrm - way * (nrm @ way))
                across = np.cross(way, nrm)
                across *= np.sign(across[0])
                high = nrm[:2] / np.linalg.norm(nrm[:2])
                flat_ = lambda q, wide, thick: across * (q @ (high[1], -high[0]))[:, None] * wide + nrm * (q @ high)[:, None] * thick
                tips.append(e + flat_(ways[:, :2], 2.4, .5) - nrm * (.4 + .004 * i))
                for j_ in np.flatnonzero(at * far < 26):  # and thickens little by little, from the bone up
                    o = (v[j_] - v[j_].mean(0)) @ nrm
                    v[j_] -= np.outer((o + np.ptp(o) / 2) * .85 * ease(-at[j_] * far, -26, 1), nrm)
                continue
            p = e + (turned(nrm * up) @ ways.T).T * max(1.5, r * s)
            d, g = B(p)
            tips.append(p - g * (d + .7 + .004 * i).clip(0)[:, None])  # a hair apart where two share a place
        t = np.interp(np.r_[0, at, 1], (0, .1, .24, .75, .9, 1), (.6 if fleshy[i] else 1, .1 if fleshy[i] else .7, 0, 0, .7, 1))
        made.append((v, tips, np.repeat(t, around)))
    flat = np.concatenate([v.reshape(-1, 3) for v, _, _ in made])
    flat += K.push_out(flat, bones + [K.Solid(*m) for m in beside], -.4)  # smoothed and swollen, some dip into what is beside them
    lid = np.nan_to_num(np.fmin.reduce(fronts), nan=1e3)
    flat[:, 1] = np.minimum(flat[:, 1], K.bilinear(lid, flat[:, 0] - x0, flat[:, 2] - lo[1]) - .1)
    flat = np.split(flat, np.cumsum([v.size // 3 for v, _, _ in made])[:-1])
    parts = [(*K.ringed(np.concatenate([tips[:1], w.reshape(v.shape), tips[1:]])), t) for w, (v, tips, t) in zip(flat, made)]
    return parts, level, area, got[..., 0]


def multifidus():
    """The deep muscle beside the spines from the sacrum to the second neck vertebra: overlapping bundles, each from a side process up and
    inward to a spine two to four levels higher. Longissimus, which lay in their place, moves aside, and gets the flat tendon by which it holds on
    the sacrum and the spines of the loin, over multifidus."""
    muscle, tendon, moved = {}, {}, {}
    nape_ = np.load(f'{OUT}/nape.npz')
    over.newer('joints-upper')
    band = next(s for s in over.CHANGED if s.startswith('joints-upper:supraspinous-ligament'))
    for name in ('left', 'right'):
        S = K.Side(name)
        right = name == 'right'
        x0 = -.65 * S.k
        bones, spine, side = marks(S, x0)
        ribs_ = [p for p in K.now.PARTS if re.fullmatch(f'{name}-rib-[0-9]+', p)]
        bone = K.Solid(*K.joined([(b.v, b.f) for b in bones] + [S.part(ribs_)]), 1.2)
        was, long_, f = aside(S, bone)
        ilio, fascia, serratus = thinner(S), S.part('thoracolumbar-fascia'), S.part('{s}-serratus-posterior-inferior')
        sheet = common_tendon(x0, bones[T12 - 5:-1], [fascia, serratus], [(long_, f), ilio])
        cap = 'reshaped|' + ('FJ1538M', 'FJ1538')[right]
        cap = S.back(nape_[cap + '|v'], nape_[cap + '|f'])
        small = [S.shape(f'{i}M', i) for i in ('FJ1522', 'FJ1524', 'FJ1525')] + [S.back(*over.CHANGED[band])]  # the shortest ones lie beneath it
        beside = [S.shape('FJ1540M', 'FJ1540'), ilio, cap, (long_, f)] + [S.shape(f'{i}M', i) for i in ('FJ1544', 'FJ1543', 'FJ1539', 'FJ1534')]
        parts, level, area, got = packed(x0, bones, spine, side, small, [sheet, fascia, serratus], beside)
        v, tri = K.joined([p[:2] for p in parts])
        size = lambda v, f: K.G.volume(v, f) / 1000
        print(f'  {name}: {len(parts)} bundles, {len(tri)} triangles, closed {K.closed(tri)}, {sum(size(*p[:2]) for p in parts):.1f} cm3, given out {got[:, 21:].sum() / area[21:].sum():.0%} of the groove; '
              f'longissimus moved aside by up to {np.linalg.norm(long_ - was, axis=1).max():.1f} mm, {size(was, f):.1f} to {size(long_, f):.1f} cm3; common tendon {len(sheet[1])} triangles, closed {K.closed(sheet[1])}')
        muscle[f'{name}-multifidus'] = *S.back(v, tri), np.concatenate([p[2] for p in parts])
        tendon[f'{name}-erector-spinae'] = S.back(*sheet)
        moved[('FJ1535M', 'FJ1535')[right]] = S.back(long_, f)
        moved[('FJ1527M', 'FJ1527')[right]] = S.back(*ilio)
    return {'muscle': muscle, 'tendon': tendon, 'reshaped': moved}


STEPS = {'nape': nape, 'ribs': ribs, 'linea': linea, 'platysma': platysma, 'tendons': tendons, 'foot': foot, 'fingers': fingers, 'multifidus': multifidus}


def evened(moved):
    """where a moved shape of the source runs through itself its moved points are evened out"""
    for key, (v, f) in moved.items():
        if ':' in key:
            continue
        u, g = K.source(key)
        area = np.linalg.norm(np.cross(u[g[:, 1]] - u[g[:, 0]], u[g[:, 2]] - u[g[:, 0]]), axis=1) / 2
        far = K.cKDTree(np.vstack([u, K.G.scatter(u, g, area, .5)[0]])).query(v)[0]
        v = K.untangled(v, f, 30, far > .01)
        for i, j in K.cKDTree(v).query_pairs(.001):  # two points in one place would tear the shape open when it is welded
            v[i] += .3 * (K.links(f, len(v))[[i]] @ v - v[i]).ravel()
        moved[key] = v, f


def keep(name, result):
    os.makedirs(OUT, exist_ok=True)
    flat = {}
    for kind, things in result.items():
        for key, arrays in things.items():
            for tag, a in zip('vft', arrays):
                flat[f'{kind}|{key}|{tag}'] = a
    np.savez(f'{OUT}/{name}.npz', **flat)


def parts_and_sources():
    """parts.json: what each new object is, with a sentence for visitors about what is approximate. sources.json: what it rests on"""
    gray = 'https://archive.org/details/anatomyofhumanbo1918gray'
    facts, abstract = '{}; read for facts only', 'Rights with the publisher; only the abstract was read, for facts'
    book = lambda nbk: f'https://www.ncbi.nlm.nih.gov/books/NBK{nbk}/'
    paper = lambda pmc: f'https://europepmc.org/article/PMC/{pmc}'
    med = lambda pmid: f'https://europepmc.org/article/MED/{pmid}'
    BY, NC, NC3, ND = (facts.format(x) for x in ('CC BY 4.0', 'CC BY-NC 4.0', 'CC BY-NC 3.0', 'CC BY-NC-ND 4.0'))
    sources = [
        ('bodyparts3d', 'BodyParts3D 4.0, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International', 'https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html', 'CC BY 4.0',
         'The bones, muscles, vessels, nerves and skin that everything here was fitted to; every shape in reshaped.npz is one of its own shapes, moved'),
        ('gray1918', 'Anatomy of the Human Body, 20th edition (Henry Gray, 1918), pages 388, 394, 397, 399 to 403, 415 to 417, 452 to 454, 461, 464, 470, 481, 490 and 495', gray, 'Public domain',
         'Attachments, course and layers of every muscle and tendon of this piece; where a newer source differs, that one was followed'),
        ('sp-back', 'StatPearls: Anatomy, Back, Muscles', book(537074), ND, 'Where multifidus starts and ends and how many levels its bundles climb; order of the layers of the back'),
        ('sp-trapezius', 'StatPearls: Anatomy, Back, Trapezius', book(518994), ND, 'Attachments of trapezius at the nape and its place as the outermost layer'),
        ('sp-suboccipital', 'StatPearls: Anatomy, Head and Neck, Suboccipital Muscles', book(567762), ND, 'The deepest layer of the nape and what covers it'),
        ('sp-thorax', 'StatPearls: Anatomy, Thorax, Muscles', book(538321), ND, 'Slant and extent of the inner rib muscles, up to the breastbone in front'),
        ('sp-platysma', 'StatPearls: Anatomy, Head and Neck, Platysma', book(545294), ND, 'Where platysma starts over the upper chest and the shoulder'),
        ('sp-foot', 'StatPearls: Anatomy, Bony Pelvis and Lower Limb, Foot Muscles', book(539705), ND, 'Attachments of the dorsal interossei and of extensor digitorum brevis'),
        ('sp-hallucis', 'StatPearls: Anatomy, Bony Pelvis and Lower Limb: Extensor Hallucis Longus Muscle', book(539875), ND, 'End of the tendon on the base of the last bone of the big toe'),
        ('sp-sartorius', 'StatPearls: Anatomy, Bony Pelvis and Lower Limb: Thigh Sartorius Muscle', book(532889), ND, 'End of sartorius on the inner side of the shin bone, in front of gracilis and semitendinosus'),
        ('sp-hand', 'StatPearls: Anatomy, Shoulder and Upper Limb, Hand Muscles', book(537229), ND, 'Where the side bands of the fingers are joined by the small muscles of the hand'),
        ('sp-thenar', 'StatPearls: Anatomy, Shoulder and Upper Limb, Hand Thenar Eminence', book(580533), ND, 'Ends of the short flexor and the short abductor of the thumb'),
        ('sp-extensors', 'StatPearls: Hand Extensor Tendon Lacerations', book(554431), ND, 'Hood, middle slip, side bands and end tendon on the back of the fingers'),
        ('wang2025', 'Assessment of neck muscle thickness and stiffness in Chinese healthy individuals by ultrasound (Wang R and others, Quantitative imaging in medicine and surgery, 2025)', paper('PMC12514706'), ND, 'Thickness of trapezius, splenius, semispinalis and multifidus at the fourth neck vertebra'),
        ('wallbridge2018', 'Parasternal intercostal muscle ultrasound in chronic obstructive pulmonary disease correlates with spirometric severity (Wallbridge P and others, Scientific reports, 2018)', paper('PMC6189142'), BY, 'Thickness of the inner rib muscles beside the breastbone'),
        ('formenti2020', 'Ultrasonographic assessment of parasternal intercostal muscles during mechanical ventilation (Formenti P and others, Annals of intensive care, 2020)', paper('PMC7475948'), BY, 'That muscle and not membrane fills the spaces right beside the breastbone'),
        ('kim2023', 'The Distribution of the Nerves and Arteries of the Platysma for Clinical Applications (Kim YG and others, The Journal of craniofacial surgery, 2023; abstract)', med(37610024), abstract, 'How far platysma reaches beyond the collarbone, 55 mm at its inner end to 84 mm at its outer one, and how far apart the two sides are'),
        ('hubner2024', 'Morphometric evaluation of the linea alba in fresh corpses (Hubner PNV and others, JPRAS open, 2024)', paper('PMC11046057'), ND, 'Length and width of the linea alba at several heights'),
        ('martonovich2026', 'The Anatomy of the Human Linea Alba: A Systematic Review and Meta-analysis (Martonovich N and others, Plastic and reconstructive surgery. Global open, 2026)', paper('PMC13441126'), ND, 'Length of the linea alba, and that it is widest at the navel'),
        ('woxnerud2023', 'Reference Data on the Normal Abdominal Wall Anatomy and Baseline Characteristics in Seventy-One Nulliparous Women (Woxnerud K and others, Journal of abdominal wall surgery, 2023)', paper('PMC10831656'), BY, 'Thickness of the linea alba and the gap between the two straight belly muscles'),
        ('rath1996', 'The abdominal linea alba: an anatomo-radiologic and biomechanical study (Rath AM and others, Surgical and radiologic anatomy, 1996; abstract)', med(8983107), abstract, 'Width of the linea alba above and below the navel'),
        ('merh2021', 'The fibers of the circular junction of the linea alba in normal adult anatomy (Merh R and others, Clinical anatomy, 2021; abstract)', med(33427342), abstract, 'The ring of fibers round the navel'),
        ('oh2008', 'Morphologic variations of the umbilical ring, umbilical ligaments and ligamentum teres hepatis (Oh CS and others, Yonsei medical journal, 2008)', paper('PMC2628028'), NC3, 'Shape and width of the ring at the navel'),
        ('schweitzer2004', 'The terminal tendon of the digital extensor mechanism: Part I, anatomic study (Schweitzer TP, Rayan GM, The Journal of hand surgery, 2004; abstract)', med(15465241), abstract, 'Where the end tendon of a finger holds, and the thin sheet between its side bands'),
        ('hishiyama2026', 'Anatomical study of the radial side of thumb metacarpophalangeal joint: the joint capsule and flexor pollicis brevis muscle (Hishiyama J and others, The Journal of hand surgery, European volume, 2026)', paper('PMC12946208'), NC, 'End of the short flexor of the thumb'),
        ('picasso2023', 'Ultrasound of the palmar aspect of the hand: normal anatomy and clinical applications of intrinsic muscles imaging (Picasso R and others, Journal of ultrasonography, 2023)', paper('PMC10508329'), ND, 'That both heads of the short flexor end with the short abductor on the outer side of the first bone of the thumb'),
        ('lee2014', 'Pes anserinus and anserine bursa: anatomical study (Lee JH and others, Anatomy and cell biology, 2014)', paper('PMC4076419'), NC3, 'Length of the end of sartorius on the shin bone: 26 to 37 mm'),
        ('mozdzen2026', 'Morphometry and functional topography of the pes anserinus complex: A standardized cadaveric study (Mozdzen K and others, Annals of anatomy, 2026; abstract)', med(42066866), abstract, 'Size of the end of sartorius on the shin bone'),
        ('franettovich2021', 'New insights into intrinsic foot muscle morphology and composition using ultra-high-field (7-Tesla) magnetic resonance imaging (Franettovich Smith MM and others, BMC musculoskeletal disorders, 2021)', paper('PMC7818930'), BY, 'Volume of the dorsal interossei and of extensor digitorum brevis in one woman'),
        ('kura1997', 'Quantitative analysis of the intrinsic muscles of the foot (Kura H and others, The Anatomical record, 1997; abstract)', med(9294659), abstract, 'Relative size of the small muscles of the foot'),
        ('lawrence1995', 'The deep peroneal nerve in the foot and ankle: an anatomic study (Lawrence SJ, Botte MJ, Foot and ankle international, 1995; abstract)', med(8589813), abstract, 'That the deep fibular nerve passes under the tendon of extensor hallucis brevis on its way to the first web'),
        ('loveday2013', 'Is there an anatomical marker for the deep peroneal nerve in midfoot surgical approaches? (Loveday DT and others, Clinical anatomy, 2013; abstract)', med(23378070), abstract, 'Where the nerve crosses under extensor hallucis brevis, in nine of ten feet'),
        ('hofste2020', 'Inconsistent descriptions of lumbar multifidus morphology: A scoping review (Hofste A and others, BMC musculoskeletal disorders, 2020)', paper('PMC7236939'), BY, 'Bundles of multifidus in the lower back, where they start and end'),
        ('harano2026', 'An Insertion-Based Anatomical Reappraisal of the Lumbar Multifidus: Evidence From Gross Anatomical Dissection and In Vivo Ultrasonography (Harano T and others, Clinical anatomy, 2026; abstract)', med(41665122), abstract, 'Ends of the bundles of multifidus in the lower back'),
        ('liu2024', 'Relationship between paraspinal muscle morphology and function in different directions in a healthy Chinese population at different ages: a cross-sectional study (Liu Y and others, BMC musculoskeletal disorders, 2024)', paper('PMC11401413'), ND, 'Cross-section of multifidus from the second lumbar vertebra to the sacrum'),
        ('varol2023lumbar', 'Correlation between Body Composition and Inter-Examiner Errors for Assessing Lumbar Multifidus Muscle Size, Shape and Quality Metrics with Ultrasound Imaging (Varol U and others, Bioengineering, 2023)', paper('PMC9952113'), BY, 'Cross-section of multifidus in the lower back'),
        ('varol2023neck', 'Inter-Examiner Disagreement for Assessing Cervical Multifidus Ultrasound Metrics Is Associated with Body Composition Features (Varol U and others, Sensors, 2023)', paper('PMC9921918'), BY, 'Cross-section of multifidus in the neck'),
    ]
    sources = [dict(zip(('id', 'title', 'url', 'licence', 'used_for'), s), checked='2026-12-28' if s[0] == 'gray1918' else '2026-12-27') for s in sources]
    note = {
        'inner-intercostal-muscles': 'The source body has no inner rib muscles beside the breastbone in the first two rib spaces, so these were added with the slant that published descriptions give, a little thinner than the average measured in living people.',
        'linea-alba': 'The seam was modeled to fill the gap between the two straight belly muscles of this body, so its width is particular to him, while its thickness and the ring at the navel follow published sizes.',
        'extensor-digitorum': 'In the source body these tendons stop at the middle joints of the fingers, so the thin sheets from the knuckles to the last bones were added after published descriptions.',
        'multifidus': 'The source body does not have this muscle, so it was modeled as 70 separate bundles that fill the groove beside the spine, fewer than in life and slimmer in the lower back, where this body has a shallow groove.',
        'erector-spinae': 'In the source body the long part of this muscle ends short beside the spine, so the flat tendon that holds it to the sacrum and the lower spine was added, and the lower ends of its long and outer parts were moved or thinned to make room for the multifidus.',
        'foot-dorsal-interossei': 'The source body does not have these muscles, so they were shaped to fill the gaps between its foot bones, which are narrow toward the little toe and leave the outer muscles slim.',
        'extensor-digitorum-brevis': 'The source body does not have this muscle, so its flat belly and three slips were shaped between the heel bone and the tendons of the toes, about a quarter smaller than in a published measurement.',
    }
    rests = {
        'inner-intercostal-muscles': ('sp-thorax', 'wallbridge2018', 'formenti2020'),
        'linea-alba': ('hubner2024', 'martonovich2026', 'woxnerud2023', 'rath1996', 'merh2021', 'oh2008'),
        'extensor-digitorum': ('sp-extensors', 'sp-hand', 'schweitzer2004'),
        'erector-spinae': ('sp-back',),
        'multifidus': ('sp-back', 'hofste2020', 'harano2026', 'liu2024', 'varol2023lumbar', 'varol2023neck', 'wang2025'),
        'foot-dorsal-interossei': ('sp-foot', 'franettovich2021', 'kura1997'),
        'extensor-digitorum-brevis': ('sp-foot', 'franettovich2021', 'kura1997'),
    }
    fits = {'inner-intercostal-muscles': 'Inner rib muscles (internal and innermost intercostals)', 'linea-alba': 'Linea alba', 'extensor-digitorum': '{} extensor digitorum',
            'erector-spinae': '{} erector spinae', 'multifidus': '{} multifidus', 'foot-dorsal-interossei': 'Dorsal interossei of the {} foot', 'extensor-digitorum-brevis': '{} extensor digitorum brevis'}
    completes = {'inner-intercostal-muscles': [], 'linea-alba': ['FJ1448'], 'extensor-digitorum': [], 'erector-spinae': []}  # of a part that is there: the shapes it takes the place of
    parts = []
    for what, name in fits.items():
        for side in ('left', 'right') if '{}' in name else (None,):
            entry = {'id': f'{side}-{what}' if side else what, 'name': name.format(side.capitalize() if name.startswith('{}') else side) if side else name, 'systems': ['muscular'],
                     'kind': 'tendon' if what in ('linea-alba', 'extensor-digitorum', 'erector-spinae') else 'muscle', 'status': 'schematic', 'note': note[what], 'facts': [], 'sources': ['bodyparts3d', 'gray1918', *rests[what]]}
            parts.append(entry | ({'in_place_of': completes[what]} if what in completes else {}))
    return parts, sources


def files():
    """every step's result as it lies in tmp/out, into the files of the piece"""
    new, moved = {}, {}
    for step in STEPS:
        kept = np.load(f'{OUT}/{step}.npz')
        for key in kept.files:
            kind, pid, tag = key.split('|')
            if kind == 'reshaped':
                moved[f'{pid}|{tag}'] = kept[key] / 1000 if tag == 'v' else kept[key].astype(np.int32)
            else:
                new[key] = kept[key]
    new['muscle|inner-intercostal-muscles|t'] = np.zeros(len(new['muscle|inner-intercostal-muscles|v']))  # flesh from rib to rib
    for key in [k for k in new if k.endswith('|v')]:
        new[key] = K.untangled(new[key], new[key[:-1] + 'f'])
    parts, sources = parts_and_sources()
    assert {p['id'] for p in parts} == {k.split('|')[1] for k in new} and {s for p in parts for s in p['sources']} <= {s['id'] for s in sources}
    np.savez(f'{HERE}/tmp/new.npz', **new)
    np.savez_compressed(f'{HERE}/reshaped.npz', **moved)
    for name, what in (('parts', parts), ('sources', sources)):
        with open(f'{HERE}/{name}.json', 'w') as out:
            json.dump(what, out, indent=1, ensure_ascii=False)
    subprocess.run([f'{K.ROOT}/tools/blender-run.sh', '-P', f'{HERE}/build.py'], check=True, stdout=subprocess.DEVNULL)
    print(f'{len(parts)} parts, {sum(len(new[k]) for k in new if k.endswith("|f"))} triangles; {len(moved) // 2} shapes moved')


if __name__ == '__main__':
    asked = sys.argv[1:]
    assert set(asked) <= {*STEPS, 'files'}, asked
    for name in [a for a in asked if a in STEPS] or ([] if asked else list(STEPS)):
        t = time.time()
        print(name)
        result = STEPS[name]()
        if name in ('nape', 'platysma', 'multifidus'):
            evened(result['reshaped'])
        keep(name, result)
        print(f'  {time.time() - t:.1f} s')
    files()
