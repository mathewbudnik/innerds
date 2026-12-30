"""Step 4 of the liver: the skin and the cut faces of its nine pieces, and the channels that the trees leave in them.

    python3 models/inside/liver/skins.py [step of the channels in mm, .4]        writes tmp/skins.npz

One net of triangles covers skin and borders (mosaic.py), so the pieces share the points where they meet. Where a vessel really crosses a border, or runs
in it, the face has a hole and the piece a short channel behind it, lined as that vessel is; a branch of the portal vein has its pale sheath, with artery
and duct in it. Lengths in mm.
"""
import sys, time
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from blocks import Box, TMP, bundle, bundled, capsules, ease, mix, soft, surface, thin, tidy, unit, used
from cover import Bare
from mosaic import BETWEEN, mosaic, slopes
from plan import PIECES, noise
from room import FINE, WIDE, border, load, smax
from numba import njit
from trees import ARTERY, CAVA, DUCT, PORTAL, VEIN
from tubes import Trees

RIM = .75                                                                    # how wide the cut edge of the capsule shows on a cut face at most; in places it is not to be told from the liver
FADE = 4.8                                                                   # over so many mm the bare area goes over into the skin
LEAST, BORE = .4, .8                                                         # half width from which a vessel shows on a cut face; from which it leaves a hole, not a dot
SWAY = ((27, .055), (12, .035), (5.5, .016))                                 # the skin swells and sinks a little: over so many mm it leans by so much, in its light alone
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)


@njit
def _borders(k, p, P, S, wide, fine):
    out = np.empty(len(p))
    for i in range(len(p)):
        out[i] = border(k, p[i, 0], p[i, 1], p[i, 2], P, S, wide, fine)
    return out


class Fields:
    """The skin (0), the border of the caudate lobe (1) and the seven others (2 to 8), at points in mm."""

    def __init__(self):
        self.box, self.W, self.C, z = load()
        self.P, self.S, self.lab = z['P'], z['S'], z['lab']

    def at(self, m, p):
        return self.box.at(self.W, p) if m == 0 else self.box.at(self.C, p) if m == 1 else _borders(m - 2, np.asarray(p, float), self.P, self.S, WIDE, FINE)

    def slope(self, m, p, e=1.):
        return slopes(m, p, self.box, self.W, self.C, self.P, self.S, WIDE, FINE, e)

    def limits(self, k):
        """The fields that are all below 0 inside piece k: (field, sign)."""
        left, back = k in (2, 3, 4, 5), k in (7, 8)
        if k == 1:
            return [(0, 1), (1, 1)]
        out = [(0, 1), (1, -1), (2, -1 if left else 1)]
        if left:
            return out + [(4, -1 if k < 4 else 1), {2: (8, -1), 3: (8, 1), 4: (7, -1), 5: (7, 1)}[k]]
        return out + [(3, 1 if back else -1), {6: (5, 1), 9: (5, -1), 7: (6, 1), 8: (6, -1)}[k]]

    def outward(self, m, k):
        """1 if field m grows on the way out of piece k, else -1."""
        return next(s for q, s in self.limits(k) if q == m)


def no_slivers(F, T, thin_=2.):
    """Liver thinner than that between a wide vessel and the skin is taken off: it would end in a ragged feather."""
    h = F.box.h
    i = np.flatnonzero((T.up >= 0) & (T.kind != CAVA) & (T.r > BORE))
    u = T.up[i]
    B = capsules(F.box, T.p[u], T.p[i], T.r[u], T.r[i])[0]
    edt = lambda a: nd.distance_transform_edt(a, sampling=h)
    liver = (F.W < 0) & (B > 0)
    left = liver & ~(edt(edt(liver) <= thin_ / 2) <= thin_ / 2 + .3) & (B < 4) & (F.W > -4)
    part, n = nd.label(left, np.ones((3, 3, 3)))
    size = np.bincount(part.ravel())
    left &= size[part] > 3
    off = left | ((B < 0) & (F.W > -4) & (edt(~left) < 2.5))                 # with the vessel beside it, so that the skin runs into the vessel's side
    G = soft(off, .9, h)
    F.W = np.where(off | (edt(~off) < 3), smax(F.W, -G, .8), F.W).astype(np.float32)
    F.lab = np.where(F.W >= 0, 0, F.lab).astype(np.uint8)
    say('slivers taken off', round(float(left.sum() * h ** 3), 1), 'cubic mm')


def swayed(v, n):
    tilt = sum(share * np.stack([noise(v, mm, 40 + int(mm) + k) for k in range(3)], 1) for mm, share in SWAY)
    return unit(n + tilt - np.einsum('ij,ij->i', tilt, n)[:, None] * n)


def settled(F, v, T, K):
    """The net's points brought exactly onto the fields that meet in each: skin, borders, and the lines between them come out smooth."""
    on = np.zeros((len(v), 9), bool)
    for a, b in np.unique(K, axis=0):
        on[T[(K[:, 0] == a) & (K[:, 1] == b)].ravel(), BETWEEN[a, b]] = True
    v0 = v.copy()
    for _ in range(5):
        A, B = np.eye(3)[None] * 1e-2 + np.zeros((len(v), 3, 3)), np.zeros((len(v), 3))
        for m in range(9):
            i = np.flatnonzero(on[:, m])
            if len(i):
                g, d = F.slope(m, v[i], .8), F.at(m, v[i])
                e = .4
                steep = np.stack([F.at(m, v[i] + e * g) - F.at(m, v[i] - e * g)], 1)[:, 0] / (2 * e)
                d = d / steep.clip(.3)
                w = 40. if m == 0 else 1.                                    # where many borders meet, the point stays on the skin above all
                A[i] += w * g[:, :, None] * g[:, None]
                B[i] -= w * g * d[:, None]
        step = np.linalg.solve(A, B[..., None])[..., 0]
        v = v + step * np.minimum(1, .5 / np.linalg.norm(step, axis=1).clip(1e-9))[:, None]
    off = v - v0
    far = np.linalg.norm(off, axis=1)
    say('settled: points moved by', far.mean().round(3), 'at most', far.max().round(2))
    return v0 + off * np.minimum(1, 1.2 * F.box.h / far.clip(1e-9))[:, None], on


# ------------------------------------------------------------------ cutting nets of triangles
def lines(f, K):
    """The edges between triangles of different kinds K, and those with nothing beyond them; how many kinds meet at each."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    k = np.unique(K.reshape(len(f), -1), axis=0, return_inverse=True)[1].ravel()
    q = np.unique(np.c_[e, np.tile(k, 3)], axis=0, return_counts=True)
    u, first, cnt = np.unique(q[0][:, :2], axis=0, return_index=True, return_counts=True)
    alone = cnt == 1
    alone[alone] = q[1][first[alone]] == 1
    return u[(cnt > 1) | alone]


def fewer(v, f, K, fixed=None, error=.045, most=5.):
    """The net with far fewer points along those lines, none of which moves by more than `error`. Gives the triangles, which of them are left, and which
    points lie on a line."""
    e = lines(f, K)
    next_ = {}
    for a, b in e.tolist():
        next_.setdefault(a, []).append(b)
        next_.setdefault(b, []).append(a)
    end = {p for p, q in next_.items() if len(q) != 2 or (fixed is not None and fixed[p])}
    goes = np.arange(len(v))
    seen = set()

    def run(way):
        keep, todo = {0, len(way) - 1}, [(0, len(way) - 1)]
        p = v[way]
        while todo:
            a, b = todo.pop()
            if b - a < 2:
                continue
            d = p[b] - p[a]
            t = np.clip((p[a + 1:b] - p[a]) @ d / max(d @ d, 1e-12), 0, 1)
            off = np.linalg.norm(p[a] + t[:, None] * d - p[a + 1:b], axis=1)
            k = int(off.argmax())
            if off[k] <= error:
                if d @ d <= most ** 2 and d @ d > 0:
                    continue
                k = (b - a) // 2 - 1
            keep.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
        keep = np.array(sorted(keep))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        near = np.abs(s[:, None] - s[keep][None]).argmin(1)
        goes[way] = np.array(way)[keep[near]]
    for p in end:
        for q in next_[p]:
            if (p, q) in seen:
                continue
            way = [p, q]
            while way[-1] not in end:
                a, b = next_[way[-1]]
                way.append(b if a == way[-2] else a)
            seen |= {(way[0], way[1]), (way[-1], way[-2])}
            run(way)
    ring = set(next_) - end - {p for p in next_ if goes[p] != p}
    left = {p for p in ring if all((p, q) not in seen for q in next_[p])}
    done = {q for a in end for q in [a]}
    while left:                                                              # closed rings
        p = left.pop()
        way = [p, next_[p][0]]
        while way[-1] != p and way[-1] not in done:
            a, b = next_[way[-1]]
            way.append(b if a == way[-2] else a)
        left -= set(way)
        if way[-1] == p and len(way) > 6:
            h = len(way) // 2
            run(way[:h + 1])
            run(way[h:])
    g = goes[f]
    ok = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])
    on = np.zeros(len(v), bool)
    on[goes[list(next_)]] = True
    return g[ok], ok, on


def refined(v, f, most):
    """The net with every edge halved until it is no longer than most(middle of the edge)."""
    for _ in range(7):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        key, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(3, -1).T
        a, b = v[key[:, 0]], v[key[:, 1]]
        long = np.linalg.norm(a - b, axis=1) > most((a + b) / 2)
        if not long.any():
            break
        new = np.where(long, len(v) + np.cumsum(long) - 1, -1)
        v = np.concatenate([v, ((a + b) / 2)[long]])
        m = new[inv]                                                         # the new point on each side, or -1
        n = (m >= 0).sum(1)
        out = [f[n == 0]]
        g, h = f[n == 3], m[n == 3]
        out += [np.stack([g[:, 0], h[:, 0], h[:, 2]], 1), np.stack([h[:, 0], g[:, 1], h[:, 1]], 1), np.stack([h[:, 2], h[:, 1], g[:, 2]], 1), h]
        for k in range(3):
            r = [(k + i) % 3 for i in range(3)]
            s = (n == 1) & (m[:, k] >= 0)
            g, h = f[s][:, r], m[s][:, k]
            out += [np.stack([g[:, 0], h, g[:, 2]], 1), np.stack([h, g[:, 1], g[:, 2]], 1)]
            s = (n == 2) & (m[:, k] < 0)                                     # the side k is whole
            g, h = f[s][:, r], m[s][:, r]
            out += [np.stack([h[:, 2], h[:, 1], g[:, 2]], 1), np.stack([g[:, 0], g[:, 1], h[:, 1]], 1), np.stack([g[:, 0], h[:, 1], h[:, 2]], 1)]
        f = np.concatenate(out)
    return v, f


def split(v, f, d, snap=.12, more=None):
    """The net cut along the line where d (one number for each point) is 0. Gives the points, the triangles and on which side each lies (True: below 0).
    Points close to the line are taken onto it."""
    d = d.copy()
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    a, b = d[e[:, 0]], d[e[:, 1]]
    x = np.flatnonzero((a < 0) != (b < 0))
    t = a[x] / (a[x] - b[x])
    v = v.copy()
    best = np.full(len(v), 9.)
    for end, share in ((0, t), (1, 1 - t)):                                  # which points lie close
        i = e[x, end]
        ok = share < snap
        for q in np.flatnonzero(ok):
            if share[q] < best[i[q]]:
                best[i[q]] = share[q]
                v[i[q]] = v[i[q]] + share[q] * (v[e[x[q], 1 - end]] - v[i[q]]) * .999
                d[i[q]] = 0
    side = np.where(d == 0, 0, np.sign(d)).astype(int)
    a, b = side[e[:, 0]], side[e[:, 1]]
    x = np.flatnonzero(a * b < 0)
    t = d[e[x, 0]] / (d[e[x, 0]] - d[e[x, 1]])
    new = {tuple(k): len(v) + i for i, k in enumerate(e[x])}
    v = np.concatenate([v, v[e[x, 0]] + t[:, None] * (v[e[x, 1]] - v[e[x, 0]])])
    side = np.r_[side, np.zeros(len(x), int)]
    s = side[f]
    clean = ~((s.max(1) > 0) & (s.min(1) < 0))
    out, below, from_ = [f[clean]], [s[clean].sum(1) < 0], [np.flatnonzero(clean)]
    for at, t_, q in zip(np.flatnonzero(~clean), f[~clean], s[~clean]):
        k = next(k for k in range(3) if (q[k] != 0) and (q[k] * q[(k + 1) % 3] <= 0) and (q[k] * q[(k + 2) % 3] <= 0) and (q[(k + 1) % 3] * q[(k + 2) % 3] >= 0))      # the point alone on its side
        a, b, c = t_[k], t_[(k + 1) % 3], t_[(k + 2) % 3]
        qa, qb, qc = q[k], q[(k + 1) % 3], q[(k + 2) % 3]
        m = new[tuple(sorted((a, b)))] if qb else b
        n = new[tuple(sorted((a, c)))] if qc else c
        tri, low = [(a, m, n)], [qa < 0]
        if qb:
            tri.append((m, b, c) if qc else (m, b, n)); low.append(qa > 0)
        if qc:
            tri.append((m, c, n) if qb else (m, c, n)); low.append(qa > 0)
        out.append(np.array(tri)); below.append(np.array(low)); from_.append(np.full(len(tri), at))
    f, below, from_ = np.concatenate(out), np.concatenate(below), np.concatenate(from_)
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    return (v, f[ok], below[ok]) if more is None else (v, f[ok], below[ok], np.asarray(more)[from_[ok]])


# ------------------------------------------------------------------ the channels
def channels(T, F):
    """The stretches of the trees that lie open on a cut face or where a vessel comes in through the skin, or lead on from there for a little way; how wide
    the channel is at each end."""
    W = F.box.at(F.W, T.p)
    lab = lambda q: F.lab[tuple(np.round(F.box.spot(q)).astype(int).clip(0, np.array(F.box.n) - 1).T)]
    piece = np.where(W < 0, lab(T.p), 0)
    i = np.flatnonzero((T.up >= 0) & (T.kind != CAVA) & (W < 6))
    i = i[W[T.up[i]] < 6]
    u = T.up[i]
    open_ = np.zeros(len(T.p), bool)
    cross = piece[i] != piece[u]                                             # from piece to piece, or in through the skin
    # a point lies open if the border of its own piece runs through the vessel there
    e = np.concatenate([np.eye(3), unit(np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1.]]))])
    for w in np.concatenate([e, -e]):
        k = lab(T.p + w * (.9 * T.r)[:, None])
        open_ |= (piece > 0) & (k > 0) & (k != piece) & (T.kind != CAVA)
    open_[i[cross]] = open_[u[cross]] = True
    n = len(T.p)
    L = np.linalg.norm(T.p[i] - T.p[u], axis=1)
    far = dijkstra(coo_matrix((L, (i, u)), shape=(n, n)).tocsr(), False, np.flatnonzero(open_), min_only=True)
    r = np.where(np.isin(T.kind, [ARTERY, DUCT]), np.maximum(T.r - .18, .6 * T.r), T.r)      # so that these two keep a wall between them and the vein they lie on
    r = r * (1 - ease(far, 1.2 * T.r + 1, 2.4 * T.r + 3.5))                      # it narrows and ends farther in
    ok = (T.r[i] > LEAST) & (T.r[u] > LEAST) & (np.minimum(r[i], r[u]) > .12)
    say('open on a cut face', int(open_.sum()), 'points,', int(ok.sum()), 'stretches of channels')
    return u[ok], i[ok], r


def opened(F, T, a, b, r, m, p, g, lock):
    """The net p, g, which lies on field m, with holes where wide vessels cross it, the sheath round a branch of the portal vein, and a dot for each thin
    vessel. The code of each triangle: 0 as before, 2 sheath, 3 dot."""
    code = np.zeros(len(g), int)
    lo, hi = p.min(0) - 6, p.max(0) + 6
    near = np.all((np.maximum(T.p[a], T.p[b]) > lo) & (np.minimum(T.p[a], T.p[b]) < hi), 1)
    x, y = a[near], b[near]
    wide = np.minimum(T.r[x], T.r[y]) > BORE
    steep = np.abs(np.einsum('ij,ij->i', unit(T.p[y] - T.p[x]), F.slope(m, (T.p[x] + T.p[y]) / 2))) > .5 if len(x) else wide      # what runs along the face leaves no dot
    triad = np.isin(T.kind[y], [PORTAL, ARTERY, DUCT])
    if m == 0:                                                               # through the skin only what is wide
        near_skin = np.minimum(F.at(0, T.p[x]), F.at(0, T.p[y])) < 2
        wide, steep = wide & near_skin, steep & False
    if not (wide | steep).any():
        return p, g, code, lock

    def tube(sel, more, k, apart=False):
        c = T.chain[y[sel]]
        parts = [T.kind[y[sel]] == q for q in (PORTAL, ARTERY, DUCT, VEIN)] if apart else [np.ones(int(sel.sum()), bool)]
        return lambda q: np.min([bundle(q, T.p[x[sel][s]], T.p[y[sel][s]], r[x[sel][s]] + more, r[y[sel][s]] + more, c[s], k) for s in parts], 0)
    B, D = tube(wide, 0, .9, True), tube(~wide & steep, -.05, 0)
    H1, H2 = tube(triad & wide, .75, 1.6), tube(triad & ~wide & steep, .3, 1.)
    H = lambda q: np.minimum(H1(q) + .35 * noise(q, 3.2, 33) + .18 * noise(q, 1.3, 34), H2(q))      # its edge frays into the liver
    fine = lambda q: np.interp(np.min([np.abs(B(q)), np.abs(H(q)), np.abs(D(q)) + (0 if (~wide & steep).any() else 9)], 0), [.25, 1.2, 4], [.4, .8, 9.])
    first, outer, p0 = len(p), lock.copy(), p
    p, g = refined(p, g, fine)
    new = np.ones(len(p), bool)
    new[:first] = False
    new[lines(g, np.zeros(len(g), int)).ravel()] = False                     # what lies on the outer edge stays where the skin has it
    p = np.where(new[:, None], p - F.slope(m, p, .8) * F.at(m, p)[:, None], p)
    p[:first] = p0
    p, g, low = split(p, g, B(p))
    g = g[~low]
    p, g, low = split(p, g, H(p))
    code = np.where(low, 2, 0)
    p, g, low, code = split(p, g, D(p), more=code)
    return p, g, np.where(low, 3, code), np.r_[outer, np.zeros(len(p) - len(outer), bool)]


def linings(T, F, a, b, r, h):
    """For each piece the walls of the channels in it: points, normals that look into the hollow, triangles, whose vessel each point is and how deep it lies."""
    out, n = {}, len(T.p)
    for k in range(1, 10):
        inside = np.max([s * F.at(m, (T.p[a] + T.p[b]) / 2) for m, s in F.limits(k)], 0) < r[a] + 2
        got = []
        for kind in (PORTAL, ARTERY, DUCT, VEIN):
            x, y = (q[inside & (T.kind[b] == kind)] for q in (a, b))
            if not len(x):
                continue
            net = connected_components(coo_matrix((np.ones(len(x)), (x, y)), shape=(n, n)), directed=False)[1]
            for c in np.unique(net[x]):                                      # one channel after the other, each in a block of its own
                i, j = x[net[x] == c], y[net[x] == c]
                R = np.maximum(r[i], r[j]).max()
                box = Box(np.minimum(T.p[i], T.p[j]).min(0) - R - 3 * h, np.maximum(T.p[i], T.p[j]).max(0) + R + 3 * h, h if R > 1.6 else .75 * h)
                B = bundled(box, T.p[i], T.p[j], r[i], r[j], T.chain[j], .9)
                spots = np.argwhere(B < 3 * h)
                q = box.lo + spots * box.h
                fields = [B]
                for m, s in F.limits(k):
                    f = np.full(box.n, 30., np.float32)
                    f[tuple(spots.T)] = s * F.at(m, q) - (.03 if m else .1)  # a hair beyond the face, so that no gap shows there
                    fields.append(f)
                if (np.max(fields, 0) < 0).sum() < 12:
                    continue
                v, m_, t, code = surface(box, fields)
                t = t[code[t[:, 0]] == 0]
                if len(t):
                    t = thin(v, m_, t, .10 if R > 1.6 else .07, .35)
                    t, v, m_ = used(t, v, m_)
                    got.append((v, -m_, t[:, ::-1], np.full(len(v), kind)))
        if got:
            at = np.r_[0, np.cumsum([len(q[0]) for q in got])]
            v = np.concatenate([q[0] for q in got])
            deep = -np.max([s * F.at(m, v) for m, s in F.limits(k)], 0)
            out[k] = v, np.concatenate([q[1] for q in got]), np.concatenate([q[2] + o for q, o in zip(got, at)]), np.concatenate([q[3] for q in got]), deep.clip(0)
            say('channels in', PIECES[k], len(got), 'triangles', len(out[k][2]))
    return out


def main(h):
    F = Fields()
    T = Trees()
    no_slivers(F, T)
    v, f, K = mosaic(F.box, F.W, F.C, F.P, F.S, F.lab, WIDE, FINE)
    say('net', len(f))
    v, on = settled(F, v, f, K)
    f, ok, line = fewer(v, f, K)
    K = K[ok]
    say('lines thinned:', len(f))
    a, b, r = channels(T, F)
    out = {}
    total = {'skin': 0, 'face': 0, 'lining': 0}
    # skin; the bare area, dull and rough, is a patch of it
    whole = f[K[:, 0] == 0]
    owner = K[K[:, 0] == 0, 1]
    bare = Bare(F.box, F.W)
    for k in range(1, 10):
        g, p, lock = used(whole[owner == k], v, line)
        n = F.slope(0, p, 1.)
        d = bare.at(p, n)
        code = np.zeros(len(g), int)
        if (k > 5 or k == 1) and (d < 0).any():
            first = len(p)
            p, g, low = split(p, g, d)
            lock = np.r_[lock, np.zeros(len(p) - first, bool)]
            lock[np.intersect1d(g[low], g[~low])] = True
            for deep in (.5 * FADE, FADE):                                   # two more rings inside it, so that its edge can fade
                first, d = len(p), bare.at(p, F.slope(0, p, 1.))
                d[lock & (np.abs(d + deep) < .3)] = -deep - .3               # the edge itself stays
                p, g, under, low = split(p, g, d + deep, more=low)
                lock = np.r_[lock, np.zeros(len(p) - first, bool)]
                lock[np.intersect1d(g[under], g[~under])] = True
            code = np.where(low, 1, 0)
            n = F.slope(0, p, 1.)
            d = bare.at(p, n)
            rough = (.24 * noise(p, 3.1, 1) + .16 * noise(p, 1.5, 2) - .05) * ease(-d, .2, 2.5) * np.where(lock, 0, 1)
            p = p + n * rough[:, None]
            flat = np.cross(p[g[:, 1]] - p[g[:, 0]], p[g[:, 2]] - p[g[:, 0]])
            m = np.stack([np.bincount(g.ravel(), np.repeat(flat[:, q], 3), len(p)) for q in range(3)], 1)
            n = unit(mix(n, unit(m) * np.sign(np.einsum('ij,ij->i', m, n))[:, None], ease(-d, 0, 1.5)[:, None]))
        if (code == 0).any():                                                # the holes by which the vessels come in
            low = g[code == 1]
            p1, q, hole, lock1 = opened(F, T, a, b, r, 0, p, g[code == 0], lock)
            if len(p1) > len(p):
                q, ok, on_ = fewer(p1, q, hole, lock1)
                hole = hole[ok]
                lock = np.r_[lock, np.zeros(len(p1) - len(p), bool)] | on_
                n = np.concatenate([n, F.slope(0, p1[len(p):], 1.)])
                d = np.r_[d, np.full(len(p1) - len(p), 20.)]
                p, g, code = p1, np.concatenate([q, low]), np.r_[hole, np.ones(len(low), int)]
                say('ways in through the skin of', PIECES[k], 'sheath', int((hole == 2).sum()))
        n = unit(mix(n, swayed(p, n), ease(d, -FADE, 0)[:, None]))
        for c, name in ((0, 'skin'), (1, 'bare'), (2, 'cuff')):
            if (code == c).any():
                q = thin(p, n, g[code == c], .09, .2, lock)
                q = tidy(p, n, q)
                q, p1, n1 = used(q, p, n)
                for x, y in zip('vnf', (p1, n1, q)):
                    out[f'{k}|{name}|{x}'] = y
                if c == 1:                                                   # how far it is skin already, and which way its loose tissue runs
                    out[f'{k}|bare|t'] = (.85 + .7 / FADE * bare.at(p1, F.slope(0, p1, 1.))).clip(.15, .85)
                    way = np.stack([noise(p1, 16, 70 + i) for i in range(3)], 1) + [.5, .3, .2]
                    out[f'{k}|bare|w'] = unit(way - np.einsum('ij,ij->i', way, n1)[:, None] * n1)
                total['skin'] += len(q)
                if c == 1:
                    say('bare area on', PIECES[k], len(q))
    say('skin', total['skin'])
    # cut faces
    for i, j in np.unique(K[K[:, 0] > 0], axis=0):
        m = BETWEEN[i, j]
        g, p, lock = used(f[(K[:, 0] == i) & (K[:, 1] == j)], v, line)
        p, g, code, lock = opened(F, T, a, b, r, m, p, g, lock)              # 0 cut liver, 1 rim, 2 sheath, 3 the dot that a thin vessel leaves
        edge = F.at(0, p) + RIM * ease(noise(p, 11, 31) + .5 * noise(p, 3.5, 32), -.75, .7) + .04
        before = len(p)
        p, g, low, code = split(p, g, edge, more=code)
        code = np.where((code == 0) & ~low, 1, code)
        lock = np.r_[lock, np.zeros(len(p) - before, bool)]
        if len(g) == 0:
            continue
        g, ok, on_ = fewer(p, g, code, lock)
        code = code[ok]
        n = F.slope(m, p, 1.) * F.outward(m, j)
        new, kind = [], []
        for c in range(4):
            if (code == c).any():
                q = thin(p, n, g[code == c], .06, .4, on_)
                q = tidy(p, n, q)
                new.append(q); kind.append(np.full(len(q), c))
        g, kind = np.concatenate(new), np.concatenate(kind)
        g, p, n = used(g, p, n)
        for q, x in zip('vnfc', (p, n, g, kind)):
            out[f'{i}-{j}|face|{q}'] = x
        total['face'] += 2 * len(g)
        print('   face', PIECES[i], '|', PIECES[j], len(g), 'sheath', int((kind == 2).sum()), 'rim', int((kind == 1).sum()), 'dots', int((kind == 3).sum()))
    wide = np.minimum(T.r[a], T.r[b]) > BORE
    for k, (p, n, g, kind, deep) in linings(T, F, a[wide], b[wide], r, h).items():
        for q, x in zip('vnfkd', (p, n, g, kind, deep)):
            out[f'{k}|lining|{q}'] = x
        total['lining'] += len(g)
    say(total)
    np.savez_compressed(f'{TMP}/skins.npz', **out)


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else .4)
