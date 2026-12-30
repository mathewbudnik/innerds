"""Step 5 of the lungs: the lobes, the segments that lie inside them, and the cuff of pleura round each root.

    python3 models/inside/lungs/skins.py        writes tmp/skins.npz

Lobes and segments are one tissue cut in two ways. A lobe is what lies inside the lung's outline and on its own side of the
fissures; the root's tubes leave real openings in it. A segment is what lies .4 mm deeper and nearest to its own branches;
where a branch really crosses a cut face, the face shows it cut through.
"""
import time
import numpy as np
from scipy import ndimage as nd
from blocks import Box, TMP, blur, capsules, ease, far, mix, surface, thin, unit, used
from lobes import LOBES, PARTS
from paint import noise
from trees import Room
from tubes import AIR, ARTERY, VEIN, Trees, pieces_of

GAP, INSET = .3, .75                                                         # between two lobes or segments; between a lobe and what it covers
DEEP = 15.                                                                   # how far the cuff reckons with a tube inside the lung
BED = 16., .35                                                               # how far the openings at the root follow a tube into the lung, and what is left of its width there: they run out like the bed of a branch
FOIL = {'right': 1.2, 'left': 2.4}, 1.2                                      # half the thickness of what the openings may leave standing, in a lobe and in a segment: thinner shreds go
SNUG = {'right-lower-lobe': (.55, 1.8, .6)}                                  # here the opening for the vein is only so wide a share of it, with FOIL to match: a wider one breaks its thin front wall and leaves a finger of flesh
RIM = 3., 1.8                                                                # how wide the edge of an opening is rounded: on the outside, on a cut face
CUFF = {'right': ((-30, -80, 1213), 30, -200), 'left': ((45, -71, 1224), 72, -103)}      # where the fold below the lower vein begins, how far down it runs; the left artery counts from this y on, where it has left the trunk
OFF, REACH = 2.6, 6.5                                                        # how far the pleura lies off the tubes, how far it reaches toward the heart
FOLD = 3.5                                                                   # how far that fold stands out; it runs out in a curve
TURN = 10., 5.                                                               # how wide the curve is in which the lung's skin turns over onto the root, and onto the fold
LAP = 8., 3.3                                                                # how far round the root, and to either side of the fold, the cuff lies on the lung
SINK = .5                                                                    # its border runs so deep under the lung's skin that no edge shows while the lobes are there
PLEURA = .5                                                                  # how thick the cuff is
BESIDE = 2.                                                                  # how far from each fissure a line of points runs along the outside: the shade of the slit fades out within that
SWAY = (50, .15), (22, .11), (10, .1)                                        # over how many mm the outside swells and sinks, and how much its light tilts
ROUND = 5.                                                                   # over how many mm the grooves on the inner side are rounded for the light
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)


def steep(f, h):
    """A field whose zero line stays where it is, but that grows by 1 for each mm on either side of it."""
    return f / np.sqrt(sum(g * g for g in np.gradient(f, h))).clip(.12)


def slope(box, f, v):
    """Which way a field grows at the points v."""
    return unit(np.stack([box.at(f, v + e) - box.at(f, v - e) for e in np.eye(3) * .8], 1))


def calmed(v, n, box, wide):
    """On the inner side the light sees the grooves of aorta, azygos vein and great vessels rounder than they are (`wide`, the lung's field blurred), or the
    long lamps would draw hard white lines down their walls. Real edges, where the two differ much, stay."""
    m = slope(box, wide, v)
    inner = -np.sign(v[:, 0]) * m[:, 0]
    return unit(mix(n, m, (ease(inner, .1, .5) * ease(np.einsum('ij,ij->i', n, m), .6, .85))[:, None]))


def swayed(v, n):
    """The outside of a lung swells and sinks a little over what lies under it. That shows only in its light, which breaks up into patches of very
    different size with calm places between them."""
    tilt = sum(share * np.stack([noise(v, mm, 70 + mm + k) for k in range(3)], 1) for mm, share in SWAY)
    return unit(n + tilt - np.einsum('ij,ij->i', tilt, n)[:, None] * n)


def ways_in(T, W, mine, deep=DEEP):
    """The pieces of the root's tubes from outside the lung to where they have run so many mm inside it; and how far in each point lies."""
    inside, out = np.zeros(len(T.p)), []
    for i in np.flatnonzero(T.up >= 0):
        j = T.up[i]
        inside[i] = inside[j] + (np.linalg.norm(T.p[i] - T.p[j]) if W[i] < -.5 * T.r[i] else 0)
        if mine[i] and T.big[i] and inside[i] < deep and T.branch[i] != 0:
            out.append(i)
    return np.array(out), inside


def beds(box, T, i, inside, piece, vein):
    """Above 0 in the hollows that the root's tubes (i) leave in the lung. They narrow as they go in, and end before the tube leaves its segment (piece: a
    number for each point of the trees) through a cut face, for that shows it cut through."""
    kids = np.flatnonzero(T.up >= 0)
    cross = kids[(piece[kids] != piece[T.up[kids]]) & (inside[kids] > 8)]
    gone, on = np.zeros(len(T.p), bool), np.full(len(T.p), 99.)              # whether it has crossed such a face, and how far on it will
    gone[cross], on[cross] = True, 0
    for k in kids:
        gone[k] |= gone[T.up[k]]
    for k in kids[::-1]:
        on[T.up[k]] = min(on[T.up[k]], on[k] + np.linalg.norm(T.p[k] - T.p[T.up[k]]))
    wide = np.where(gone, 0, (1 - (1 - BED[1]) * ease(inside, 5, BED[0])) * ease(on, 4, 11))
    i = i[wide[i] * T.r[i] > .3]
    r = T.r * wide * np.where(T.kind == VEIN, vein, 1)
    return .7 - capsules(box, T.p[T.up[i]], T.p[i], r[T.up[i]], r[i], 4)[0]


def smax(a, b, k):
    """The larger of two blocks, the edge between them rounded over k mm."""
    return np.maximum(a, b) + np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)


def shreds(box, solid, own, hole, foil, reach=20.):
    """Above 0 where the openings (hole) have left less than 2 * foil mm of a piece (solid) standing, up to `reach` mm from them. Not where it is as thin
    without them (own)."""
    near, pad = np.argwhere((hole > 0) & (own < 2)), int(reach / box.h) + 2
    cut = tuple(slice(max(a - pad, 0), b + pad) for a, b in zip(near.min(0), near.max(0)))

    def kept(f):                                                             # shrunk and grown back
        d, i = nd.distance_transform_edt(f[cut] >= -foil, sampling=box.h, return_indices=True)
        return d + f[cut][tuple(i)]
    away = nd.distance_transform_edt(hole[cut] < 0, sampling=box.h)
    out = np.full(box.n, -30, np.float32)
    out[cut] = blur(np.minimum(3 * (kept(solid) - np.maximum(kept(own), 0) - .6 - .05 * away), reach - away), .8, box.h)
    return out


def cut_tubes(T, box, fields, edge, mine):
    """Rings where branches pass through the cut faces of a segment: points, normals, triangles, and the colour of each point (0 bronchus wall, 1 its
    hollow, 2 artery wall, 3 its hollow, 4 vein wall, 5 its hollow, 6 to 8 the filling of each); and the pieces that are bored out for them. Each mouth
    follows the face as it is."""
    i = np.flatnonzero(mine & (T.up >= 0) & (T.r > .95))
    solid = lambda p: np.max([box.at(g, p) for g in [*fields, edge]], 0)     # below 0 inside the segment
    a, b = solid(T.p[i]), solid(T.p[T.up[i]])
    V, N, F, C, bore, done, shut, at = [], [], [], [], [], [], [], 0

    def meets(p):                                                            # whether points lie in a mouth or hollow that is there already
        return any(((np.linalg.norm(p - y - ((p - y) @ e)[:, None] * e, axis=1) < s + .25) & ((p - y) @ e < end)).any() for y, s, e, end in done)
    for k in sorted(np.flatnonzero((a < 0) != (b < 0)), key=lambda k: -T.r[i[k]]):      # the widest first
        p, q = T.p[i[k]], T.p[T.up[i[k]]]
        t = a[k] / (a[k] - b[k])
        x, r, kind = mix(p, q, t), mix(T.r[i[k]], T.r[T.up[i[k]]], t), T.kind[i[k]]
        d = unit(p - q) * (1 if a[k] < 0 else -1)                            # into the segment
        n = unit(np.array([solid((x + e)[None])[0] - solid((x - e)[None])[0] for e in np.eye(3) * 1.2]))
        if box.at(fields[0], x[None])[0] > -1.6 or box.at(fields[1], x[None])[0] > -1. or -d @ n < .5:      # through the outside or an opening, not through a cut face; or along it
            continue
        if done and min(np.linalg.norm(x - y) - s for y, s, *_ in done) < r + .2:
            continue
        wall = {AIR: max(.24 * r, .32), ARTERY: max(.13 * r, .2), VEIN: max(.1 * r, .18)}[kind]
        m = 10 if r < 1.5 else 14 if r < 3 else 20
        u = unit(np.cross(d, [.3, .5, .8]))
        z = np.arange(m)
        ring = u * np.cos(z / m * 2 * np.pi)[:, None] + np.cross(d, u) * np.sin(z / m * 2 * np.pi)[:, None]
        reach = np.arange(-2 * r - 2, 2 * r + 2.01, .2)
        faces = {}
        for name, rad in (('o', r + .12), ('l', r), ('c', r - wall), ('h', .5 * (r - wall)), ('0', 0.)):      # how far along the branch each spot of the circle meets the face
            y = solid((x + rad * ring[:, None] + reach[:, None] * d).reshape(-1, 3)).reshape(m, -1)
            into = (y[:, :-1] > 0) & (y[:, 1:] <= 0)
            near = np.where(into, np.abs(reach[:-1]), 99).argmin(1)
            s, e = y[z, near], y[z, near + 1]
            faces[name] = np.where(into.any(1), reach[near] + .2 * s / np.maximum(s - e, 1e-6), np.nan)
        mouth = faces['l']
        if np.isnan(np.concatenate(list(faces.values()))).any() or np.abs(np.diff(np.r_[mouth, mouth[0]])).max() > 1.2 * r:      # half beside the segment
            continue
        lay = lambda name, rad, up: x + rad * ring + (faces[name] - up)[:, None] * d
        o, l, c = lay('o', r + .12, -.5), lay('l', r, .42), lay('c', r - wall, .42)
        if box.at(fields[0], np.concatenate([o, l])).max() > -.5 or box.at(fields[1], lay('l', r, 0)).max() > -.8 or meets(l):      # too near the outside, an opening or another tube to be cut whole
            continue
        wide = r - .2 * wall
        for long in (6., 5., 4., 3., 2., 1.2):                               # hollow as deep as the tissue holds it: it must not come out at the side
            end = faces['c'].max() + long                                    # its floor is flat, also where the face is creased
            side = np.concatenate([x + (r + .3) * ring + np.minimum(faces['o'] + s, end + 1.1)[:, None] * d for s in np.arange(1.2, end + 1.8 - faces['o'].min(), .6)] + [x + rad * ring + (end + 1.1) * d for rad in (.5 * r, 0)])
            if solid(side).max() < -.15 and not meets(side):
                e, floor = x + (r - wall) * ring + end * d, [np.tile(x + d * (end + .3), (m, 1))]
                bore.append((x, d, n, end + .7, wide))
                base = 1
                break
        else:                                                                # or filled up to the face
            e, floor = lay('c', r - wall, .12), [lay('h', .5 * (r - wall), .1), np.tile(x + d * (faces['0'][0] - .1), (m, 1))]
            base, end = 6 - kind, faces['0'][0]
            shut.append(r)
        up = np.tile(n, (m, 1))
        rows = [(o, ring, 0), (l, unit(ring + .5 * up), 0), ((l + c) / 2 - .18 * d, up, 0), (c, unit(.5 * up - ring), 0), (c, unit(.5 * up - ring), 1), (e, -ring, 1), *[(y, nn, base) for y, nn in zip([e, *floor], (unit(up - ring), unit(up - .5 * ring), up))]]      # the rim is round
        for y, nn, col in rows:
            V.append(y); N.append(nn); C.append(np.full(m, 2 * kind + col))
        for k0 in [0, 1, 2, 4, *range(6, len(rows) - 1)]:
            A, B, A1, B1 = at + k0 * m + z, at + (k0 + 1) * m + z, at + k0 * m + (z + 1) % m, at + (k0 + 1) * m + (z + 1) % m
            F += [np.stack([A, B, A1], 1)] + ([np.stack([A1, B, B1], 1)] if k0 < len(rows) - 2 else [])
        at += len(rows) * m
        done.append((x, r, d, end + 1))
    if not done:
        return None
    say(len(done), 'cut tubes, half width up to', round(max(r for _, r, *_ in done), 1), '; filled', np.round(sorted(shut)[::-1], 1).tolist())
    V, N, F, C = np.concatenate(V), np.concatenate(N), np.concatenate(F), np.concatenate(C)
    g = np.einsum('ij,ij->i', np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), N[F].sum(1))
    F[g < 0] = F[g < 0][:, ::-1]
    return V, N, F, C, bore


def bored(box, holes):
    """Above 0 inside round holes that go down from a cut face at x along d, to `end` mm from there, `wide` in half width. n: the way the face looks."""
    out = np.full(box.n, -30, np.float32)
    for x, d, n, end, wide in holes:
        lo, hi = (np.clip(((x + s * (end + 2.4 * wide + 4) - box.lo) / box.h).astype(int) + (s > 0), 0, box.n) for s in (-1, 1))
        q = np.stack(np.meshgrid(*[box.lo[k] + box.h * np.arange(lo[k], hi[k]) - x[k] for k in range(3)], indexing='ij'), -1)
        t = q @ d
        cut = tuple(slice(a, b) for a, b in zip(lo, hi))
        deep = (q @ n) / (d @ n)
        out[cut] = np.maximum(out[cut], np.minimum(np.minimum(wide - np.linalg.norm(q - t[..., None] * d, axis=-1), end - t), deep + 3 + .5 * wide))
    return out


def joined(a, b, k):
    """The union of two blocks, the corner between them filled with a curve k mm wide."""
    return np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)


def cuff(T, room, wide, side, mine):
    """The pleura round the root: the lung's own skin, which turns over onto the root like the bell of a trumpet and is cut open toward the heart. Below the
    lower vein its front and back come together in a fold, which runs down the lung and ends in a curve. Also gives its box and what lies under it (below 0)."""
    low, tall, front = CUFF[side]
    s = 1 if side == 'left' else -1
    lo, hi = np.array([-64, -128, 1140.]), np.array([64, -44, 1312.])
    lo[0], hi[0] = (2, 78) if s > 0 else (-64, 12)
    lo = room.box.lo + np.round((lo - room.box.lo) / room.box.h) * room.box.h      # on the lung's own grid, or its folds would come out blunter here
    box = Box(lo, hi, room.box.h)
    W = box.like(room.whole, room.box)
    i, _ = ways_in(T, box.at(W, T.p), mine & (T.p[:, 1] > front))
    d, _ = capsules(box, T.p[T.up[i]], T.p[i], T.r[T.up[i]], T.r[i])
    d = far(far((far(d < 0, box.h) < 11) & (W > -16), box.h) < -11, box.h)                   # gaps narrower than 22 mm are closed
    d = blur(far(d < OFF, box.h), 1.6, box.h)
    W = mix(W, blur(W, 1.6, box.h), ease(np.abs(W), 1, 2))
    x, y, z = (np.broadcast_to(box.axis(k), box.n) for k in range(3))
    down = low[2] - z
    end = np.sqrt(1 - ((down - tall + 16) / 16).clip(0, 1) ** 2)
    aside = np.abs(y - low[1] - .12 * down)
    fold = np.maximum(-joined(.8 - aside, (FOLD + 3) * end - 1 - W, 1.2), -down - 12)
    body = joined(joined(W + SINK, d, TURN[0]), fold, TURN[1])
    lap = joined(d - LAP[0], np.maximum(aside - LAP[1] * end, -down - 12), TURN[0])
    frame = np.max([lo[0] + 2 - x, x - hi[0] + 2, lo[1] + 2 - y, y - hi[1] + 2, lo[2] + 2 - z, z - hi[2] + 2], 0).astype(np.float32)
    out = W - mix(REACH, FOLD, ease(down, -4, 14))
    v, n, f, c = surface(box, [body, out, lap, frame], [W - .03])                             # a line of points where it comes out from under the lung's skin, so that no shade runs over from below
    skin = calmed(v, slope(box, W, v), room.box, wide)
    n = swayed(v, unit(mix(n, skin, ease(box.at(W, v), .9, .1)[:, None])))                    # where it comes out from under the lung's skin it faces the same way
    f = f[c[f[:, 0]] % 4 == 0]
    f, v, n = used(f, v, n)
    whose = pieces_of(v, f)[f[:, 0]]
    f = thin(v, n, f[whose == np.bincount(whose).argmax()], .12, .2)
    f, v, n, _ = welded(f, v, n, np.zeros(len(v)))
    inner = v - PLEURA * n
    edge = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    same = np.unique(v.round(3), axis=0, return_inverse=True)[1].ravel()
    k = same[edge]
    back = set(map(tuple, k[:, ::-1]))
    rim = edge[[tuple(a) not in back for a in k]]
    ends, a = np.unique(same[rim], return_inverse=True)                      # one smooth band along the cut
    a, m = a.reshape(-1, 2), len(ends)
    one = np.zeros(len(v), int)
    one[same[rim].ravel()] = rim.ravel()
    across = np.zeros((m, 3))
    np.add.at(across, a.ravel(), np.repeat(np.cross(v[rim[:, 1]] - v[rim[:, 0]], n[rim[:, 0]]), 2, 0))
    g = np.concatenate([np.stack([a[:, 0], a[:, 0] + m, a[:, 1]], 1), np.stack([a[:, 1], a[:, 0] + m, a[:, 1] + m], 1)])
    k = len(v)
    V = np.concatenate([v, inner, v[one[ends]], inner[one[ends]]])
    N = np.concatenate([n, -n, np.tile(unit(across), (2, 1))])
    F = np.concatenate([f, f[:, ::-1] + k, g + 2 * k])
    C = np.r_[np.zeros(k, int), np.ones(k, int), np.full(2 * m, 2)]
    return (V, N, F, C), (box, body)


def welded(f, v, n, c):
    """Points that lie at one place, on one kind of skin and face one way become one. The kit works out the light on either side of a doubled line by itself,
    and it would jump there."""
    _, first, g = np.unique(np.c_[v.round(3), c], axis=0, return_index=True, return_inverse=True)
    g = first[g.ravel()]
    return used(np.where(np.einsum('ij,ij->i', n, n[g]) > .95, g, np.arange(len(v)))[f], v, n, c)


def specks(v, f, c, kind, size):
    """The points of patches of one kind of skin that are smaller than `size` square mm."""
    g, out = f[c[f[:, 0]] == kind], np.zeros(len(v), bool)
    patch = pieces_of(v, g)[g[:, 0]]
    area = np.linalg.norm(np.cross(v[g[:, 1]] - v[g[:, 0]], v[g[:, 2]] - v[g[:, 0]]), axis=1) / 2
    out[g[np.bincount(patch, area)[patch] < size]] = True
    return out


def handed_on(box, v, n, f, c, gone, to):
    """Triangles whose points lie on a face that is no kind of its own go to the kind that `to` names for their middle."""
    m = gone[f[:, 0]]
    if m.any():
        key, new = np.unique(f[m] * 64 + to(v[f[m]].mean(1))[:, None], return_inverse=True)
        f = f.copy()
        f[m] = len(v) + new.reshape(-1, 3)
        v, n, c = np.concatenate([v, v[key // 64]]), np.concatenate([n, n[key // 64]]), np.r_[c, key % 64]
    return v, n, f, c


def main():
    T, out = Trees(), {}

    def keep(name, v, n, f, c):
        out.update({f'{name}|v': v.astype(np.float32), f'{name}|n': n.astype(np.float32), f'{name}|f': f.astype(np.int32), f'{name}|c': c.astype(np.int32)})
        say(name, len(f), 'triangles')
    for side, lobes in LOBES.items():
        room = Room(side)
        box, W = room.box, room.whole
        mine = (T.p[:, 0] < 0) == (side == 'right')
        wide = blur(W, ROUND, box.h)
        shape, (small, under) = cuff(T, room, wide, side, mine)
        keep(f'{side}-hilum', *shape)
        under = box.like(under, small)
        for k in range(3):
            x = box.axis(k)
            under = np.where((x > small.lo[k]) & (x < small.lo[k] + small.h * (small.n[k] - 1)), under, 1)
        i = np.flatnonzero((T.up >= 0) & (T.kind == ARTERY) & (T.branch == 0))      # the trunk only runs along the left lung
        trunk = capsules(box, T.p[T.up[i]], T.p[i], T.r[T.up[i]], T.r[i], 2.5)[0]
        bed = .3 - trunk                                                     # it lies in a hollow of its own; the border in front of it is 1 mm thicker there
        W = W - ease(trunk, 4.5, 1.5)
        i, inside = ways_in(T, box.at(np.maximum(W, bed), T.p), mine, BED[0])
        for l, name in enumerate(lobes):
            phi, D = room.phi[l], room.D[l]
            vein, foil, fine = SNUG.get(name, (1, FOIL[0][side], FOIL[1]))
            cuts = [[steep((D[j] - D[m]) / 2, room.small.h) for m in range(len(D)) if m != j] for j in range(len(D))]      # above 0 beyond the cut faces of each segment
            faces = [[box.like(d, room.small) + GAP / 2 for d in one] for one in cuts]
            hole = beds(box, T, i, inside, np.argmin([np.max([box.at(g, T.p) for g in one], 0) for one in faces], 0), vein)      # above 0 where a tube of the root has its way in
            lip = 1.1 * np.exp(-(np.minimum(phi, 0) / 1.3) ** 2)             # the edge along a fissure is a little rounded
            whole = np.maximum(W + lip, phi + GAP / 2)
            alone = np.maximum(whole, bed)
            torn = shreds(box, np.maximum(alone, hole), alone, hole, foil)
            way = smax(hole, torn, 2.)
            skin = [smax(W + lip, way, RIM[0]), smax(phi + GAP / 2, way - .04, RIM[0]), bed]
            v, n, f, c = surface(box, skin, [way - whole, under - .04, phi + BESIDE])      # a line of points round each opening, one round the cuff and one beside each fissure
            c = np.where(c % 3 == 2, 0, np.where(c // 3 % 2, c % 3, 2))      # 0 outside, 1 wall of a fissure, 2 opening
            c[(c == 2) & (box.at(trunk, v) < 3)] = 0
            m = c == 0
            n[m] = unit(mix(n[m], swayed(v[m], calmed(v[m], n[m], box, wide)), ease(box.at(way, v[m]), -1, -5)[:, None]))
            whose = pieces_of(v, f)[f[:, 0]]                                 # crumbs cut loose at the openings are left off
            g = thin(v, n, f[whose == np.bincount(whose).argmax()], .15, .25)
            g, v, n, c = welded(g, v, n, c)
            keep(name, v, n, g, c)
            inset = np.interp(-nd.minimum_filter(alone, 7), (1, 2), (.35, INSET)).astype(np.float32)      # less where the lobe is a thin sheet
            out_, alone = whole + inset, alone + inset
            for j, seg in enumerate(PARTS[name]):
                walls = faces[j]
                edge = box.like(blur(np.max(cuts[j], 0).clip(-9, 9), 3.5, room.small.h), room.small) - 1.7      # above 0 where two cut faces meet in an edge as thin as paper
                mouth = smax(np.maximum(beds(box, T, i, inside, np.max([box.at(g, T.p) for g in walls], 0) > 0, vein), hole), torn, 2.) + INSET
                if ((mouth > 0) & (np.max([alone, *walls, edge], 0) < 0)).any():
                    mouth = smax(mouth, shreds(box, np.max([alone, *walls, edge, mouth], 0), alone, mouth, fine), 2.)
                fields = [out_, mouth, *walls]
                tubes = cut_tubes(T, box, fields, edge, mine)
                pits = np.full(box.n, -30, np.float32)
                if tubes:
                    if tubes[4]:
                        pits = bored(box, tubes[4])
                    keep(f'{side}-{seg}-segment-tubes', *tubes[:4])
                k = len(fields)
                v, n, f, c = surface(box, [smax(out_, mouth, RIM[0]), pits] + [smax(a, mouth - .04 * j, RIM[1]) for j, a in enumerate(walls, 1)] + [bed + inset, edge], [mouth - .5 - np.max([out_, *walls], 0)])      # a hollow that only grazes a face is none
                c = np.where((c % (k + 2) == 1) | (c < k), 1, c % (k + 2))   # 0 outside, 1 opening, from 2 on the cut faces
                c[(c == k) | (c == 1) & (box.at(trunk, v) < 3.5)] = 0
                v, n, f, c = handed_on(box, v, n, f, c, c == k + 1, lambda x: 2 + np.argmax([box.at(g, x) for g in walls], 0))      # where such an edge was taken off
                v, n, f, c = handed_on(box, v, n, f, c, specks(v, f, c, 1, 40), lambda x: np.array([0, *range(2, k)])[np.argmax([box.at(g, x) for g in [out_, *walls]], 0)])
                m = c == 0
                n[m] = unit(mix(n[m], swayed(v[m], calmed(v[m], n[m], box, wide)), ease(box.at(mouth, v[m]), -1, -5)[:, None]))
                whose = pieces_of(v, f)[f[:, 0]]
                g = thin(v, n, f[whose == np.bincount(whose).argmax()], .2, .24)
                g, v, n, c = welded(g, v, n, c)
                keep(f'{side}-{seg}-segment', v, n, g, c)
                say('   inside the skin of its lobe by at least', round(float(-np.max([box.at(x, v) for x in skin], 0).max()), 2), 'mm')
    np.savez_compressed(f'{TMP}/skins.npz', **out)


if __name__ == '__main__':
    main()
