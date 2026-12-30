"""Mending shapes of the source that do not fit together: joining the pieces of one organ into one surface, keeping vessels
inside the organ they feed without crushing them, lifting a band that has sunk into the bowel, and cutting a part that
crosses the midline into its two halves. Runs in Blender's Python; called by prepare.py.
"""
from functools import reduce
import bmesh, bpy
import numpy as np
import openvdb as vdb
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


def edges(f):
    """Every edge once, and how many triangles share it."""
    return np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)


def facing(v, f):
    """Which way the surface faces at each point."""
    way = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.stack([np.bincount(f.ravel(), np.repeat(way[:, k], 3), len(v)) for k in range(3)], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-15)


def loose(count, f):
    """Which connected piece each point belongs to: the lowest number among its points."""
    piece, e = np.arange(count), np.concatenate([f[:, :2], f[:, 1:]])
    while True:
        a, b = piece[e[:, 0]], piece[e[:, 1]]
        if (a == b).all():
            return piece
        np.minimum.at(piece, np.maximum(a, b), np.minimum(a, b))
        while (piece[piece] != piece).any():
            piece = piece[piece]


def compact(v, f, *more):
    used, f = np.unique(f, return_inverse=True)
    return v[used], f.reshape(-1, 3), *(m[used] for m in more)


def creased(v, f, angle=45):
    """The same shape with its sharp edges kept sharp: along them every side gets points of its own, so that no shading runs across."""
    way = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    way /= np.linalg.norm(way, axis=1, keepdims=True).clip(1e-15)
    corner = np.arange(3 * len(f)).reshape(-1, 3)
    e = np.concatenate([np.stack([f[:, i], f[:, j], corner[:, i], corner[:, j]], 1) for i, j in ((0, 1), (1, 2), (2, 0))])
    turned = e[:, 0] > e[:, 1]
    e[turned] = e[turned][:, [1, 0, 3, 2]]
    e = e[np.lexsort((e[:, 1], e[:, 0]))]
    same = np.flatnonzero((e[1:, :2] == e[:-1, :2]).all(1))
    a, b = e[same], e[same + 1]
    soft = np.einsum('ij,ij->i', way[a[:, 2] // 3], way[b[:, 2] // 3]) > np.cos(np.radians(angle))
    link = np.concatenate([np.stack([a[soft][:, k], b[soft][:, k]], 1) for k in (2, 3)])
    label = np.arange(3 * len(f))
    while len(link):
        low = np.minimum(label[link[:, 0]], label[link[:, 1]])
        new = label.copy()
        np.minimum.at(new, link[:, 0], low)
        np.minimum.at(new, link[:, 1], low)
        new = new[new]
        if (new == label).all():
            break
        label = new
    used, at = np.unique(label, return_inverse=True)
    return v[f.ravel()[used]], at.reshape(-1, 3)


# ---------------------------------------------------------------- one surface from several pieces
def joined(pieces, step, gap=0, where=None):
    """Closed shapes that touch or run into each other as one surface: their volumes, united on a grid of `step`
    metres. Clefts narrower than `gap` are filled; `where(x, y, z)` says where on the grid that may happen."""
    width = max(4, int(np.ceil(gap / 2 / step)) + 3)
    lo = np.floor(np.min([v.min(0) for v, _ in pieces], 0) / step).astype(int) - width - 1
    n = np.ceil(np.max([v.max(0) for v, _ in pieces], 0) / step).astype(int) + width + 2 - lo
    turn = vdb.createLinearTransform(step)
    slabs = [(int(lo[2]) + k, int(min(256, n[2] - k))) for k in range(0, n[2], 256)]  # one after the other: a long vessel's box is large

    def volume(v, f):
        return vdb.FloatGrid.createLevelSetFromPolygons(np.ascontiguousarray(v, np.float32), triangles=np.ascontiguousarray(f, np.uint32), transform=turn, halfWidth=float(width))

    def read(grid, at, deep):
        out = np.empty((n[0], n[1], deep), np.float32)
        grid.copyToArray(out, ijk=(int(lo[0]), int(lo[1]), at))
        return out

    def gathered(make):
        grid = vdb.FloatGrid(float(width * step))
        grid.transform = turn
        for at, deep in slabs:
            grid.copyFromArray(np.ascontiguousarray(make(at, deep), np.float32), ijk=(int(lo[0]), int(lo[1]), at))
        return grid

    def surface(grid, at):
        v, t, q = grid.convertToPolygons(isovalue=float(at), adaptivity=0.0)
        v = v.astype(np.float64)
        short = np.linalg.norm(v[q[:, 0]] - v[q[:, 2]], axis=1) < np.linalg.norm(v[q[:, 1]] - v[q[:, 3]], axis=1)
        f = np.concatenate([t.reshape(-1, 3), q[short][:, [0, 1, 2]], q[short][:, [0, 2, 3]], q[~short][:, [0, 1, 3]], q[~short][:, [1, 2, 3]]]).astype(np.int64)
        return v, f if np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() > 0 else f[:, ::-1]

    each = [volume(v, f) for v, f in pieces]
    field = gathered(lambda at, deep: reduce(np.minimum, (read(g, at, deep) for g in each)))
    if gap:  # grow by half the gap, then shrink again: what was a narrow cleft has closed up
        grown, open_ = volume(*surface(field, gap / 2)), field

        def closed(at, deep):
            before = read(open_, at, deep)
            after = np.minimum(read(grown, at, deep) + gap / 2, before)
            if where is None:
                return after
            x, y, z = (np.arange(n[0]) + lo[0]) * step, (np.arange(n[1]) + lo[1]) * step, (np.arange(deep) + at) * step
            return np.where(where(x[:, None, None], y[None, :, None], z[None, None, :]), after, before)
        field = gathered(closed)
    v, f = surface(field, 0)
    piece = loose(len(v), f)  # hollows that were closed in between the pieces have a surface too, facing inward
    size = np.bincount(piece[f[:, 0]], np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])), len(v))
    return compact(v, f[size[piece[f[:, 0]]] > size.max() / 1000])


def run_on(pieces, of, step=.0005, gap=.002, where=None, rounds=60, reach=.004, near=.009):
    """Coarse tubes that end inside or against one another as one vessel that runs on, given back to the parts they belong
    to (`of` names the part of each): every triangle to the one it lies on, each share closed by a flat lid where the next
    one begins. {part: (points, triangles, which points lie at such an end, normals)}"""
    pieces = [rounded(v, f) for v, f in pieces]
    v, f = joined(pieces, step, gap, where)
    v = calmed(v, f, rounds)
    far = np.full((len(v), len(pieces)), reach)
    for k, (a, b) in enumerate(pieces):
        tree = BVHTree.FromPolygons(a.tolist(), b.tolist())
        for i in np.flatnonzero(((v > a.min(0) - reach) & (v < a.max(0) + reach)).all(1)):
            d = tree.find_nearest(v[i], reach)[3]
            far[i, k] = reach if d is None else d
    far = np.stack([eased(far[:, [k]].repeat(3, 1), f, 12)[:, 0] for k in range(len(pieces))], 1)  # so that the border between two runs straight
    owner, names = far[f].sum(1).argmin(1), np.array(of)
    joints = lambda k: np.unique(np.stack([f.ravel(), k.repeat(3)], 1), axis=0)[:, 0]
    several = lambda k: np.bincount(joints(k), minlength=len(v)) > 1
    border = np.flatnonzero(several(owner))
    if len(border):  # where two meet at different widths: evened out over a longer stretch
        tree = KDTree(len(border))
        for i, k in enumerate(border):
            tree.insert(v[k], i)
        tree.balance()
        way = np.array([tree.find(p)[2] for p in v])
        around = np.unique(f[(way[f] < near).any(1)])
        place = np.full(len(v), -1)
        place[around] = np.arange(len(around))
        g = place[f[(place[f] >= 0).all(1)]]
        t = np.clip(1.6 * (1 - way[around] / near), 0, 1)
        v[around] = calmed(v[around], g, 1000, t * t * (3 - 2 * t), -.51)
    out, n = {}, facing(v, f)
    for part in dict.fromkeys(of):
        mine, seam = names[owner] == part, np.zeros((2, len(v)), bool)
        seam[0, f[mine]], seam[1, f[~mine]] = True, True
        more = ~mine & seam.all(0)[f].any(1)  # one row of triangles over the border, so that no light falls through between the two
        rim = np.zeros(len(v))
        rim[f[more]] = 1
        under = np.where((rim == 1) & ~seam[0], .0003, 0)  # it dives under the neighbor: in one place with it, the two would flicker
        a, b, r, m = compact(v - n * under[:, None], f[mine | more], rim, n)
        lid = compact(*(lambda c, d: (c, d[len(b):]))(*capped(a, b, 0)))
        out[part] = np.concatenate([a, lid[0]]), np.concatenate([b, lid[1] + len(a)]), np.concatenate([r, np.ones(len(lid[0]))]), np.concatenate([m, facing(*lid)])
    return out


def rounded(v, f, parts=4, much=.75):
    """A coarse shape made as round as its smooth shading makes it look (Phong tessellation, Boubekeur and Alexa, 2008)."""
    n = facing(v, f)
    grid = [(a, b, parts - a - b) for a in range(parts + 1) for b in range(parts + 1 - a)]
    place, spots = {k: i for i, k in enumerate(grid)}, np.array(grid) / parts
    tiles = np.array([[place[a + 1, b, c], place[a, b + 1, c], place[a, b, c + 1]] for a, b, c in ((a, b, parts - 1 - a - b) for a in range(parts) for b in range(parts - a))]
                     + [[place[a, b + 1, c + 1], place[a + 1, b, c + 1], place[a + 1, b + 1, c]] for a, b, c in ((a, b, parts - 2 - a - b) for a in range(parts - 1) for b in range(parts - 1 - a))])
    flat = np.einsum('sc,tcx->tsx', spots, v[f])
    bent = np.zeros_like(flat)
    for c in range(3):
        p, m = v[f[:, c]][:, None], n[f[:, c]][:, None]
        bent += spots[None, :, c, None] * (flat - ((flat - p) * m).sum(2, keepdims=True) * m)
    key, at = np.unique(np.round(((1 - much) * flat + much * bent).reshape(-1, 3) * 1e6).astype(np.int64), axis=0, return_inverse=True)
    faces = at.ravel()[(tiles[None] + np.arange(len(f))[:, None, None] * len(spots)).reshape(-1, 3)]
    return key / 1e6, faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]


def calmed(v, f, rounds, share=None, back=-.53):
    """A surface evened out without shrinking (Taubin, 1995); `share` says how much at each point; `back` nearer to -.5
    evens out wider waves too, and takes more rounds."""
    e, _ = edges(f)
    count = np.bincount(e.ravel(), minlength=len(v))[:, None].clip(1)
    for k in range(2 * rounds):
        total = np.stack([np.bincount(e[:, 0], v[e[:, 1], c], len(v)) + np.bincount(e[:, 1], v[e[:, 0], c], len(v)) for c in range(3)], 1)
        v = v + (total / count - v) * (.5 if k % 2 == 0 else back) * (1 if share is None else share[:, None])
    return v


# ---------------------------------------------------------------- vessels inside an organ
def middles(v, f, most=.008):
    """For every point of a tube, the middle of the tube there, and its radius."""
    tree, n = BVHTree.FromPolygons(v.tolist(), f.tolist()), facing(v, f)
    across = np.array([tree.ray_cast(Vector(p - m * 1e-5), Vector(-m), 2 * most)[3] or 0 for p, m in zip(v, n)])
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    for _ in range(3):  # a ray that slips along the tube goes too far: the points around it know better
        around = np.bincount(e[:, 0], across[e[:, 1]], len(v)) / np.bincount(e[:, 0], minlength=len(v)).clip(1)
        across = np.minimum(across, 1.3 * around)
    return v - n * across[:, None] / 2, across / 2


def eased(d, f, rounds):
    """A displacement evened out along the surface."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    count = np.bincount(e[:, 0], minlength=len(d))[:, None].clip(1)
    for _ in range(rounds):
        d = (d + np.stack([np.bincount(e[:, 0], d[e[:, 1], k], len(d)) for k in range(3)], 1) / count) / 2
    return d


def capped(v, f, bulge=.5):
    """Open ends closed by a small dome."""
    e, count = edges(f)
    rim = e[count == 1]
    if not len(rim):
        return v, f
    nexts = {}
    for t in f:  # the rim, in the direction its triangles run
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            nexts[(a, b)] = 1
    way = {}
    for a, b in rim:
        a, b = (a, b) if (a, b) in nexts else (b, a)
        way.setdefault(a, []).append(b)
    v, f, n = list(v), list(f), facing(v, f)
    while way:
        first = next(iter(way))
        ring, at = [first], way[first].pop()
        while at != first and at in way and len(ring) < 5000:
            ring.append(at)
            at = way[at].pop() if way[at] else first
        way = {k: b for k, b in way.items() if b}
        if len(ring) < 3 or at != first:
            continue
        p = np.array([v[i] for i in ring])
        middle = p.mean(0)
        out = np.cross(p - middle, np.roll(p, -1, 0) - middle).sum(0)
        out /= -max(np.linalg.norm(out), 1e-15)
        v.append(middle + out * bulge * np.linalg.norm(p - middle, axis=1).mean())
        f += [(b, a, len(v) - 1) for a, b in zip(ring, ring[1:] + ring[:1])]
    return np.array(v), np.array(f, np.int64)


def drawn_in(v, f, organs, root, under, most):
    """A vessel or airway kept inside the organ it belongs to. Where it lies so near the surface that its wall would poke
    out, the whole of it is moved inward and keeps its width; a twig that leaves the organ by more than `most` is cut off
    under the surface and closed there. `root(point, facing)` says where vessels do come out; between two lobes they may."""
    middle, radius = middles(v, f)

    rays = [Vector(k).normalized() for k in ((1, .13, .07), (-.11, 1, .17), (.09, -.15, 1))]

    def inside(organ, p, at, face):
        """Whether p lies in the organ, whose nearest point is `at`. At a thin edge the triangle there does not tell: then
        it counts how often a ray crosses the surface, asked in three directions."""
        side = face.dot((p - at).normalized())
        if abs(side) > .95:
            return side < 0
        votes = 0
        for way in rays:
            q, crossed = p, 0
            while (hit := organ.ray_cast(q, way, 1)[0]) is not None:
                q, crossed = hit + way * 1e-6, crossed + 1
            votes += crossed % 2
        return votes > 1

    def outer(p):
        """How far p is outside the organ (below 0: inside), and which way out is. None between or next to another lobe."""
        near = []
        for organ in organs:
            at, way, _, far = organ.find_nearest(Vector(p))
            if (within := inside(organ, Vector(p), at, way)) == (way.dot(Vector(p) - at) > 0):
                way = -way
            near.append((-far if within else far, at, way, organ))
        far, at, way, organ = min(near, key=lambda k: k[0])
        for other in organs:
            if other is not organ:
                for reach in (.0015, .004, .008):
                    q = at + way * reach
                    if inside(other, q, *other.find_nearest(q)[:2]):
                        return None
        return far, np.array(at), np.array(way)

    whole = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
    gone, changed = None, 0
    for _ in range(4):  # evening out takes part of a move back, so look again
        shift, far_out = np.zeros_like(v), np.zeros(len(v), bool)
        for i, (p, r) in enumerate(zip(middle, radius)):
            o = outer(p)
            if o is None or root(p, Vector(o[2])):
                continue
            far, _, way = o
            far_out[i] = far > most
            shift[i] = -way * min(max(far + r + under, 0), most + r + under)
        if not shift.any():
            break
        changed = max(changed, int((np.linalg.norm(shift, axis=1) > 0).sum()))
        tree = KDTree(len(v))
        for i, p in enumerate(middle):
            tree.insert(p, i)
        tree.balance()
        rings = [[j for _, j, _ in tree.find_range(p, max(2 * r, .0015))] or [i] for i, (p, r) in enumerate(zip(middle, radius))]  # the tube around this spot moves as one
        if gone is None:
            gone = np.array([far_out[k].mean() > .5 for k in rings])
        move = eased(np.array([shift[k].mean(0) for k in rings]), f, 30)
        v, middle = v + move, middle + move
    if not changed:
        return v, f, 0, 0
    keep = ~gone[f].any(1)
    lost = int((~keep).sum())
    if lost:
        f = f[keep]
        if not len(f):
            return v, f, changed, lost
        piece = loose(len(v), f)
        area = np.bincount(piece[f[:, 0]], np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1), len(v))
        f = f[piece[f[:, 0]] == area.argmax()]
        if area.max() < .15 * whole:  # a splinter
            return v, f[:0], changed, lost
        v, f = compact(v, f)
        v, f = capped(v, f)
        if np.median(middles(v, f)[1]) < .6 * np.median(radius):
            return v, f[:0], changed, lost
    for i, p in enumerate(v):  # what still pokes out by a hair
        o = outer(p)
        if o and -.0002 < o[0] < .003 and not root(p, Vector(o[2])):
            v[i] = o[1] - o[2] * .0003
    return v, f, changed, lost


def swung(v, organs, pivot, room, most=75):
    """The turn about `pivot` that brings a twig inside its organ, `room` metres under the surface: the smallest one that does."""
    pivot = np.array(pivot)
    some = v[np.linspace(0, len(v) - 1, 90).astype(int)] - pivot
    way = some.mean(0) / np.linalg.norm(some.mean(0))
    side = np.cross(way, (0, 0, 1.))
    side /= np.linalg.norm(side)
    best = None
    for angle in np.radians(np.arange(0, most + 1, 5)):
        for round_ in np.radians(np.arange(0, 360, 15)):
            axis = np.cos(round_) * side + np.sin(round_) * np.cross(way, side)
            k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            turn = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
            out = 0
            for q in some @ turn.T + pivot:
                least = 9
                for organ in organs:
                    at, face, _, far = organ.find_nearest(Vector(q))
                    least = min(least, far if face.dot(Vector(q) - at) > 0 else -far)
                out += max(0, least + room)
            cost = out / len(some) * 1000 + np.degrees(angle) * .01  # a tenth of a millimetre outside counts as much as ten degrees
            if best is None or cost < best[0]:
                best = cost, turn, np.degrees(angle), out / len(some) * 1000
    return best[1:]


def lifted(v, f, organ, over):
    """A band that lies on an organ, moved out as a whole until its middle is `over` above the surface."""
    middle, _ = middles(v, f, .004)
    shift = np.zeros_like(v)
    for i, p in enumerate(middle):
        at, way, _, far = organ.find_nearest(Vector(p))
        shift[i] = np.array(way) * max(0, over - (far if way.dot(Vector(p) - at) > 0 else -far))
    return v + eased(shift, f, 6)


def laid_over(v, f, covered, over, where=lambda way: True, deep=.003, soft=2):
    """A covering, such as the gum, made round and kept `over` above what it covers, where that would come through it.
    What lies deeper than `deep`, or faces another way, is its hidden side and stays; `where(way out)` can narrow it further."""
    v, f = rounded(v, f)
    for _ in range(3):  # evening out takes part of a move back, so look again
        n, shift = facing(v, f), np.zeros_like(v)
        for i, p in enumerate(v):
            for organ in covered:
                at, way, _, far = organ.find_nearest(Vector(p), over + deep)
                if at is not None:
                    high = far if way.dot(Vector(p) - at) > 0 else -far
                    if -deep < high < over and way.dot(Vector(n[i])) > .3 and where(way):
                        shift[i] = np.array(way) * (over - high)
        v = v + eased(shift, f, soft)
    return v, f


def tucked(v, f, covers, under, deep=.0015):
    """A deep part kept `under` beneath the outer side of what covers it, where it would come through as a chip. Where it
    stands out by more than `deep` it is not covered there, and stays. Outward is away from the middle of the part."""
    for _ in range(3):  # evening out takes part of a move back, so look again
        n, shift = v - v.mean(0), np.zeros_like(v)
        n[:, 2] *= np.ptp(v[:, 2]) < .2  # level, for a tall part
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
        for i, (p, m) in enumerate(zip(v, n)):
            way = Vector(m)
            for cover in covers:
                at, end, out = Vector(p) - way * deep, under + 2 * deep, None
                while True:  # outward through the covering, to the last of its walls that faces out
                    hit, face, _, far = cover.ray_cast(at, way, end)
                    if hit is None:
                        break
                    at, end = hit + way * 1e-6, end - far - 1e-6
                    if face.dot(way) > .3:
                        out = way.dot(hit - Vector(p))
                if out is not None and out < under:
                    shift[i] = -m * (under - out)
        if not shift.any():
            break
        v = v + eased(shift, f, 2)
    return v


def severed(v, f, planes, wall=.0013, deep=.004):
    """A vessel cut straight across like one in an anatomy book: every cut shows the thickness of its wall and the start of
    the hollow. planes: (axis, where, which side falls away: 1 or -1). Points, triangles, and the way the surface faces."""
    me = bpy.data.meshes.new('severed')
    me.from_pydata(v.tolist(), [], f.tolist())
    bm = bmesh.new()
    bm.from_mesh(me)
    layers = [bm.verts.layers.float.new(k) for k in 'xyz']
    bm.verts.ensure_lookup_table()
    for i, row in enumerate(facing(v, f)):
        for layer, x in zip(layers, row):
            bm.verts[i][layer] = x
    for axis, at, side in planes:
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=at * np.eye(3)[axis], plane_no=side * np.eye(3)[axis], clear_outer=True)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    v, f = np.array([p.co for p in bm.verts], np.float64), np.array([[p.index for p in t.verts] for t in bm.faces], np.int64)
    n = np.array([[p[layer] for layer in layers] for p in bm.verts])
    bm.free()
    bpy.data.meshes.remove(me)
    vs, fs, ns, count = [v], [f], [n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)], len(v)
    e, times = edges(f)
    for axis, at, side in planes:
        out = side * np.eye(3)[axis]
        nexts = {}
        for a, b in e[times == 1]:
            if abs(v[[a, b], axis] - at).max() < 1e-6:
                nexts.setdefault(a, []).append(b)
                nexts.setdefault(b, []).append(a)
        while nexts:
            ring = [next(iter(nexts))]
            while (step := next((b for b in nexts.pop(ring[-1], []) if b in nexts), None)) is not None:
                ring.append(step)
            if len(ring) < 6:
                continue
            p = v[ring]
            middle = p.mean(0)
            if np.cross(p - middle, np.roll(p, -1, 0) - middle).sum(0) @ out < 0:
                p = p[::-1]
            far = np.linalg.norm(p - middle, axis=1, keepdims=True)
            inner, m = middle + (p - middle) * (1 - wall / far).clip(.4), len(p)
            low, toward, k = inner - out * deep, (middle - p) / far, np.arange(m)
            j = (k + 1) % m
            tile = np.concatenate([np.stack([k, j, j + m], 1), np.stack([k, j + m, k + m], 1)])
            for a, b, t, way in ((p, inner, tile, np.tile(out, (2 * m, 1))), (inner, low, tile, np.concatenate([toward, toward])),
                                 (low, middle[None] - out * deep, np.stack([k, j, np.full(m, m)], 1), np.tile(out, (m + 1, 1)))):
                vs.append(np.concatenate([a, b]))
                fs.append(t + count)
                ns.append(way)
                count += len(a) + len(b)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(ns)


def docked(v, f, tip, by):
    """A twig shortened by `by` from its tip, near the point `tip`, and closed there."""
    near = np.linalg.norm(v - tip, axis=1)
    tip = v[near.argmin()]
    near = np.linalg.norm(v - tip, axis=1)
    way = tip - v[(near > 1.2 * by) & (near < 2.6 * by)].mean(0)
    way /= np.linalg.norm(way)
    off = ((v - tip) @ way > -by) & (near < 3 * by)
    v, f = compact(v, f[~off[f].any(1)])
    return capped(v, f)


def half(v, f, t, side):
    """What lies on one side of the midline (side 1: the body's left), closed by a flat cut that has points of its own.
    t: a number per point. The fourth thing it gives is the way the whole surface faces, so that no seam shows where the
    two halves meet."""
    me = bpy.data.meshes.new('half')
    me.from_pydata(v.tolist(), [], f.tolist())
    bm = bmesh.new()
    bm.from_mesh(me)
    layers = [bm.verts.layers.float.new(k) for k in ('t', 'x', 'y', 'z')]
    bm.verts.ensure_lookup_table()
    for i, row in enumerate(np.column_stack([t, facing(v, f)])):
        for layer, x in zip(layers, row):
            bm.verts[i][layer] = x
    cut = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0), plane_no=(side, 0, 0), clear_inner=True)['geom_cut']
    bmesh.ops.triangle_fill(bm, use_beauty=True, edges=[e for e in cut if isinstance(e, bmesh.types.BMEdge)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    v, f, more = np.array([p.co for p in bm.verts], np.float64), np.array([[p.index for p in t.verts] for t in bm.faces], np.int64), np.array([[p[layer] for layer in layers] for p in bm.verts])
    bm.free()
    bpy.data.meshes.remove(me)
    flat = (abs(v[f][:, :, 0]) < 1e-6).all(1)
    lid = compact(v, f[flat], more[:, 0])
    n = more[:, 1:] / np.linalg.norm(more[:, 1:], axis=1, keepdims=True).clip(1e-9)
    return np.concatenate([v, lid[0]]), np.concatenate([f[~flat], lid[1] + len(v)]), np.concatenate([more[:, 0], lid[2]]), np.concatenate([n, np.tile((-side, 0., 0.), (len(lid[0]), 1))])
