"""What prepare.py mends in the muscles, the skin and a few organs after the audit of 29 December 2026 (NOTES.md). Runs in
Blender's Python, in metres, +Y to the back.
"""
import os
import bmesh, bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from mathutils.kdtree import KDTree
import mend

ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x) - a) / (b - a), 0, 1))
tree = lambda v, f: BVHTree.FromPolygons(v.tolist(), f.tolist())


def soft(a, rounds):
    """a grid evened out, its rim repeated outward"""
    for _ in range(rounds):
        for axis in (0, 1):
            p = np.concatenate([a.take([0], axis), a, a.take([-1], axis)], axis)
            n = a.shape[axis]
            a = (p.take(range(n), axis) + 2 * p.take(range(1, n + 1), axis) + p.take(range(2, n + 2), axis)) / 4
    return a


def widest(a, reach):
    """on a grid the largest value within `reach` cells"""
    out = a.copy()
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            if i * i + j * j <= reach * reach:
                p = np.pad(a, reach, mode='edge')
                out = np.maximum(out, p[reach + i:reach + i + a.shape[0], reach + j:reach + j + a.shape[1]])
    return out


def between(grid, a, b):
    """the values of a grid at fractional places"""
    a, b = a.clip(0, grid.shape[0] - 1.001), b.clip(0, grid.shape[1] - 1.001)
    i, j = a.astype(int), b.astype(int)
    a, b = a - i, b - j
    return grid[i, j] * (1 - a) * (1 - b) + grid[i + 1, j] * a * (1 - b) + grid[i, j + 1] * (1 - a) * b + grid[i + 1, j + 1] * a * b


# ------------------------------------------------------------------------------------- the white sheet of the lower back
X, Z, STEP = np.arange(-.09, .0901, .001), np.arange(.82, 1.0901, .001), .001


def backs(shapes, second=0):
    """Seen from straight behind: how far back (y) the shapes reach over a grid of X and Z, -1 where there is nothing.
    second: the inner face of a sheet instead, if it is no thicker than this."""
    out = np.full((len(X), len(Z)), -1.)
    way = Vector((0, -1, 0))
    for t in shapes:
        for i, x in enumerate(X):
            for j, z in enumerate(Z):
                at, n, _, _ = t.ray_cast(Vector((x, .1, z)), way, .25)
                if at is not None and second:
                    at, n, _, _ = t.ray_cast(at + way * 1e-5, way, second)
                if at is not None:
                    out[i, j] = max(out[i, j], at.y) if not second or out[i, j] == -1 else min(out[i, j], at.y)
    return out


def read(grid, v):
    return between(grid, (v[:, 0] - X[0]) / STEP, (v[:, 2] - Z[0]) / STEP)


def roofed(sheet, deep, over, room=.0013, near=.006):
    """The thoracolumbar fascia made to cover the back muscles and the ligament on the spines (deep), `room` above them, so
    that they stay under it when all are thinned. The sheet is lifted backward where they reach it, evenly and as little as
    that takes, but not beside or under the latissimus and the gluteus (over): there the muscles are pressed in under it.
    sheet: points, triangles, tendon share. Gives the sheet, and the deep shapes, anew."""
    v, f, t = sheet
    a, b = mend.rounded(v, f)
    near_old = KDTree(len(v))
    for i, p in enumerate(v):
        near_old.insert(p, i)
    near_old.balance()
    t = t[[near_old.find(p)[1] for p in a]]  # the rim keeps its own value: simplify.mjs holds on to the step
    rim = KDTree(int((t < .99).sum()))
    for i in np.flatnonzero(t < .99):
        rim.insert(a[i], int(i))
    rim.balance()
    v, f = mend.calmed(a, b, 150, ease([rim.find(p)[2] for p in a], .001, .012), -.51), b  # its old hollows and ridges, but not its edge
    top = backs([tree(*s) for s in deep])
    lying = backs([tree(*s) for s in over])
    covered = widest((lying > -1).astype(float), int(near / STEP))
    free = 1 - soft(covered, 12)
    raised = 0
    for _ in range(3):  # what evening out took off a height comes on again
        inner = backs([tree(v, f)], .01)
        need = np.where((inner > -1) & (top > -1), top + room - inner, 0).clip(0, .006)
        want = widest(need, 2)
        lift = want.copy()
        for _ in range(150):
            lift = np.maximum(want, soft(lift, 1) * .995)
        lift = soft(lift, 8) * free
        raised = raised + lift
        v = v + np.outer(read(lift, v), (0, 1, 0))
    front, outer = backs([tree(*s) for s in over[:4]], .08), backs([tree(v, f)])  # and where it stands in what lies over it, forward out of it
    sink = widest(np.where((front > -1) & (outer > -1), outer + .0002 - front, 0).clip(0, .0005), 1)
    v = v - np.outer(read(soft(sink, 4), v), (0, 1, 0))
    inner = backs([tree(v, f)], .01)
    known = inner > -1
    lid = np.where(known, inner - room, 9)
    out, most = [], 0
    for a, b in deep:
        y = np.minimum(a[:, 1], np.where(read(known.astype(float), a) > .999, read(lid, a), 9))
        press = a[:, 1] - y
        press = np.where(press < .008, press, 0)
        most = max(most, press.max())
        out.append(a - np.outer(press, (0, 1, 0)))
    print(f'ROOFED the thoracolumbar fascia: lifted by up to {raised.max() * 1000:.1f} mm, what lies under it pressed in by up to {most * 1000:.1f} mm')
    return (v, f, t), out


# ------------------------------------------------------------------------------------------------- the skin of the calf
def finer(v, f, where, most):
    """Triangles with no edge longer than `most` where where(points) holds: such edges are halved, again and again."""
    while True:
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        both, at = np.unique(e.min(1) * len(v) + e.max(1), return_inverse=True)
        a, b = v[both // len(v)], v[both % len(v)]
        long = (np.linalg.norm(a - b, axis=1) > most) & where((a + b) / 2)
        if not long.any():
            return v, f
        half = np.where(long, len(v) + np.cumsum(long) - 1, -1)[at].reshape(3, -1).T  # the new point on each side of a triangle, or -1
        v = np.concatenate([v, (a + b)[long] / 2])
        count, out = (half >= 0).sum(1), [f[(half < 0).all(1)]]
        for turn in range(3):
            (a, b, c), (x, y, z) = np.roll(f, -turn, 1).T, np.roll(half, -turn, 1).T
            for on, new in (((count == 1) & (x >= 0), ((a, x, c), (x, b, c))), ((count == 2) & (z < 0), ((x, b, y), (a, x, y), (a, y, c)))):
                out += [np.stack(t, 1)[on] for t in new]
        (a, b, c), (x, y, z) = f.T, half.T
        out += [np.stack(t, 1)[count == 3] for t in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))]
        f = np.concatenate(out)


def loosened(v, f, muscles, side, room=.0028):
    """The skin of the inner calf, out of which the gastrocnemius stood by up to 8 mm: pushed outward from the middle of
    the leg until its inner face lies `room` beyond the muscles, and evenly eased out around. side: 1 for the left leg."""
    turn, zs = np.radians(np.arange(0, 360, 3)), np.arange(.08, .4401, .003)
    middle = np.array([side * .077, -.058])
    # Some triangles here were 75 mm long: moved by their corners alone, the inner face of the skin came through the outer one.
    v, f = finer(v, f, lambda p: (p[:, 0] * side > 0) & (p[:, 2] > .06) & (p[:, 2] < .46) & (np.linalg.norm(p[:, :2] - middle, axis=1) < .1), .008)
    out = np.stack([np.cos(turn), np.sin(turn), 0 * turn], 1)
    shell, flesh = tree(v, f), [tree(*m) for m in muscles]
    need = np.zeros((len(turn), len(zs)))
    for i, way in enumerate(out):
        for j, z in enumerate(zs):
            at = Vector((*middle, z))
            skin = shell.ray_cast(at, Vector(way), .2)[3]
            high = max([.2 - far for t in flesh if (far := t.ray_cast(at + Vector(way) * .2, -Vector(way), .2)[3]) is not None], default=0)
            need[i, j] = np.clip(high + room - skin, 0, .02) if skin else 0
    three = lambda a: np.concatenate([a, a, a])  # all round
    want = three(widest(need, 1))
    push = want.copy()
    for _ in range(60):
        push = np.maximum(want, soft(push, 1) * .97)
    push = soft(push, 8) * ease(zs, .08, .1) * ease(-zs, -.44, -.41)
    d = v[:, :2] - middle
    far = np.linalg.norm(d, axis=1)
    on = (v[:, 0] * side > 0) & (far < .1) & (v[:, 2] > .08) & (v[:, 2] < .44)
    at = np.degrees(np.arctan2(d[on, 1], d[on, 0])) % 360 / 3 + len(turn), (v[on, 2] - zs[0]) / .003
    more = between(push, *at)
    v = v.copy()
    v[on, :2] += d[on] / far[on, None] * more[:, None]
    print(f'SKIN of the {"left" if side > 0 else "right"} calf: pushed out by up to {more.max() * 1000:.1f} mm over the gastrocnemius')
    return v, f


# ------------------------------------------------------------------------------------------------------ single shapes
def squared(v, f, at, way):
    """A tube cut straight across at a point, everything beyond it in the direction `way` taken off, and closed by a low dome."""
    at, way = np.array(at, float), np.array(way, float) / np.linalg.norm(way)
    me = bpy.data.meshes.new('squared')
    me.from_pydata(v.tolist(), [], f.tolist())
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=at, plane_no=way, clear_outer=True)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    v, f = np.array([p.co for p in bm.verts], np.float64), np.array([[p.index for p in t.verts] for t in bm.faces], np.int64)
    bm.free()
    bpy.data.meshes.remove(me)
    count = len(v)
    v, f = mend.capped(v, f, 0)
    v[count:] += way * .35 * np.linalg.norm(v[abs((v - at) @ way) < 1e-6] - at, axis=1).mean()
    return v, f


def beside(v, f, other, room=.0012):
    """A vessel whose wall runs into the vessel next to it, flattened there so that it lies against it."""
    there, shift = tree(*other), np.zeros((len(v), 3))
    for i, p in enumerate(v.tolist()):
        at, n, _, far = there.find_nearest(p, .006)
        if at is not None:
            high = far if n.dot(Vector(p) - at) > 0 else -far
            if high < room:
                shift[i, :2] = np.array(n)[:2] * (room - high)
    return v + mend.eased(shift, f, 2)


def flush(v, f, gland, where, under=.0004):
    """What stands out of a gland (points for which `where` holds) drawn back under its surface."""
    skin, v = tree(*gland), v.copy()
    for i in np.flatnonzero(where(*v.T)):
        at, n, _, far = skin.find_nearest(Vector(v[i]))
        if n.dot(Vector(v[i]) - at) > 0 or far < under:
            v[i] = at - n * under
    return v, f


def clear_of(v, bones, most=.003):
    """Single points of a muscle that stick in a bone, by no more than `most`, brought to its surface."""
    v = v.copy()
    for bone in bones:
        for i, p in enumerate(v):
            at, n, _, far = bone.find_nearest(Vector(p), most)
            if at is not None and n.dot(Vector(p) - at) < 0:
                v[i] = at + n * .0002
    return v


def tucked_at(v, f, covers, spots, under=.0008, reach=.006):
    """A deep part pressed `under` beneath what covers it, but only around some places: (point, the way out there)."""
    v = v.copy()
    for at, way in spots:
        way = Vector(way).normalized()
        near = np.flatnonzero(np.linalg.norm(v - at, axis=1) < reach)
        shift = np.zeros((len(v), 3))
        for i in near:
            start, out = Vector(v[i]) - way * .003, None
            for cover in covers:
                p, end = start, .006
                while (hit := cover.ray_cast(p, way, end))[0] is not None:
                    if hit[1].dot(way) > .2:
                        far = (hit[0] - start).length - .003
                        out = far if out is None else max(out, far)
                    p, end = hit[0] + way * 1e-6, end - hit[3] - 1e-6
            if out is not None and out < under:
                shift[i] = -np.array(way) * (under - out)
        v += mend.eased(shift, f, 1) if len(near) else 0
    return v


# ---------------------------------------------------------------------------------------------------------- the paint
_table = {}


def alike(pid, v, f):
    """How far each point of a paired muscle is tendon, read off the one side that stands for both (paint.py); None if it is not in the table."""
    side, _, name = pid.partition('-')
    if side not in ('left', 'right'):
        return None
    if not _table:
        d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tendons.npz'))
        for key in d.files:
            if key.endswith('|v'):
                a, b, t = (d[key[:-1] + c].astype(float if c != 'f' else int) for c in 'vft')
                _table.setdefault(key.split('|')[0], []).append((a, b, t, tree(a, b)))
    v, own = v * (1 if side == 'left' else -1, 1, 1), []
    mine = tree(v, f)
    for a, b, t, there in _table.get(name, []):
        off = lambda way, p: np.mean([way.find_nearest(q)[3] for q in p[::max(1, len(p) // 150)].tolist()])
        own.append((max(off(there, v), off(mine, a)), a, b, t, there))
    if not own:
        return None
    far, a, b, t, there = min(own, key=lambda o: o[0])
    if far > .006:
        print(f'PAINT {pid}: a shape {far * 1000:.0f} mm from its like on the other side goes by the rule')
        return None
    out = np.empty(len(v))
    for i, p in enumerate(v.tolist()):
        at, _, k, _ = there.find_nearest(p)
        c = np.array(barycentric_transform(at, *(Vector(a[j]) for j in b[k]), Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))))
        out[i] = (c.clip(0, 1) * t[b[k]]).sum()
    return out.clip(0, 1)


def rim_of(v, f):
    """how far every point of a sheet is from its edge, where the two faces meet"""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, own = e[order], np.tile(np.arange(len(f)), 3)[order]
    same = np.flatnonzero((e[1:] == e[:-1]).all(1))
    sharp = same[(n[own[same]] * n[own[same + 1]]).sum(1) < .3]
    at = np.unique(e[sharp])
    rim = KDTree(len(at))
    for i in at:
        rim.insert(v[i], int(i))
    rim.balance()
    return np.array([rim.find(p)[2] for p in v])


def hollowed(v, f, ears, ears_f, step=.0005):
    """The skin of the head lay up to 8 mm over the floor of the ears, so that each looked like a ring with a hole in it. Within
    the bowl it is pressed in until it lies behind that floor, under the overhang of the rim as well; its two faces move alike.
    Over the way into the canal the ear is open: there it goes 4 mm deeper, for a dent. Gives the way each point faces
    too, and the points beside the edge."""
    lo, hi = ears.min(0), ears.max(0)
    near = lambda p, room=0: (abs(p[:, 0]) > .05) & ((p[:, 1:] > lo[1:] - room) & (p[:, 1:] < hi[1:] + room)).all(1)
    for room, most in ((.03, .006), (.02, .003), (0, .0012)):  # in steps, or long thin triangles are left around
        v, f = finer(v, f, lambda p: near(p, room), most)
    beside = np.maximum(lo[1:] - v[:, 1:], v[:, 1:] - hi[1:]).max(1)
    v = mend.calmed(v, f, 60, share=np.where(abs(v[:, 0]) > .05, 1 - ease(beside, .015, .03), 0))  # and round, or the flat pieces of the coarser triangles show
    ys, zs = (np.arange(lo[k] - .004, hi[k] + .004, step) for k in (1, 2))
    around = lambda m, way, times: m if not times else around(way([np.roll(m, s, k) for s, k in ((0, 0), (1, 0), (-1, 0), (1, 1), (-1, 1))], axis=0), way, times - 1)

    def flood(seed, within):
        while (more := around(seed, np.any, 1) & within).sum() > seed.sum():
            seed = more
        return seed
    far = v.copy()
    for side in (1, -1):
        def met(tree, last):
            """from the side, how far out the first surface lies, or the last one that faces out"""
            seen = np.full((len(ys), len(zs)), np.nan)
            for i, y in enumerate(ys):
                for j, z in enumerate(zs):
                    at = Vector((side * .2, y, z))
                    while (hit := tree.ray_cast(at, Vector((-side, 0, 0)), abs(at.x) - .05))[0] is not None:
                        if hit[1].x * side > 0:
                            seen[i, j] = abs(hit[0].x)
                            if not last:
                                break
                        at = hit[0] - Vector((side * 1e-6, 0, 0))
            return seen
        ear, skin = met(tree(ears, ears_f), True), met(tree(v, f), False)
        out = np.zeros(ear.shape, bool)
        out[0, 0] = True
        out = flood(out, np.isnan(ear))
        canal = np.isnan(ear) & ~out
        floor = np.where(out, 1, ear)
        floor[canal] = np.nanmin(np.where(around(canal, np.any, 2), ear, np.nan)) - .004
        press = (skin - around(floor, np.min, 2) + .0008).clip(0)
        bowl = flood(canal, (press > 0) & ~around(out, np.any, 4))  # 2 mm short of the outline of the ear, so that the edge stays under it
        press = np.where(bowl, press, 0)
        some = np.flatnonzero(near(v) & (v[:, 0] * side > 0))
        i, j = (v[some, 1] - ys[0]) / step, (v[some, 2] - zs[0]) / step
        a, b = i.astype(int), j.astype(int)
        i, j = i - a, j - b
        much = press[a, b] * (1 - i) * (1 - j) + press[a + 1, b] * i * (1 - j) + press[a, b + 1] * (1 - i) * j + press[a + 1, b + 1] * i * j
        much = much * (abs(v[some, 0]) > skin[a, b] - .006)  # the two faces of the skin there, nothing deeper
        far[some, 0] -= side * much
        print(f"SKIN in the bowl of the {'left' if side > 0 else 'right'} ear: pressed in by up to {much.max() * 1000:.1f} mm over {bowl.sum() * step * step * 1e6:.0f} square mm, {canal.sum() * step * step * 1e6:.0f} of them the canal; reaches the outside: {bool((around(bowl, np.any, 1) & out).any())}")
    n = mend.facing(v, f)  # what is not pressed in keeps its light, or the edge would shade the skin beside the ear
    moved = (far != v).any(1)
    n[moved] = mend.facing(far, f)[moved]
    beside = moved.copy()
    for _ in range(2):
        beside[f[beside[f].any(1)]] = True
    return far, f, n, beside & ~moved
