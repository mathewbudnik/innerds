"""Step 3 of the liver: skins for its trees and the vena cava.

    python3 models/inside/liver/tubes.py [step in mm, .5]        writes tmp/tubes.npz

What is wide is one smooth body for each tree, hollow where it is cut off, so that the pale wall shows there; everything thinner is swept along its line and
ends in a point. Lengths in mm.
"""
import sys, time
import numpy as np
from blocks import Box, TMP, bundled, capsules, ease, surface, thin, unit, used
from plan import JOINS, LINES, curve
from trees import ARTERY, CAVA, DUCT, NUM, PORTAL, VEIN

LARGE = 1.4                                                                 # half width from which a tube is part of the smooth body
WALL = {'portal trunk': .95, 'artery trunk': .8, 'duct trunk': .7, 'duct stub': .75, 'cava': 1.2}      # how thick the wall is drawn at the cut ends
SIDES = ((.4, 3), (.75, 4), (1.2, 6), (99, 8))
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)


class Trees:
    def __init__(self):
        z = np.load(f'{TMP}/trees.npz')
        self.p, self.r, self.up, self.kind, self.seg, self.rule, self.line = (z[k].astype(float) if k in 'pr' else z[k] for k in ('p', 'r', 'up', 'kind', 'seg', 'rule', 'line'))
        self.kids = [[] for _ in self.p]
        for i, u in enumerate(self.up):
            if u >= 0:
                self.kids[u].append(i)
        self.chain = np.full(len(self.p), -1)                                # which line from fork to end the stretch above each point belongs to
        n = 0
        for kind in np.unique(self.kind):
            for way in self.ways(kind):
                self.chain[way[1:]] = n
                n += 1

    def pieces(self, sel):
        """The stretches (parent, child) of the chosen points."""
        i = np.flatnonzero(sel & (self.up >= 0))
        return self.up[i], i

    def ways(self, kind):
        """Lines from fork to end: each follows its widest child."""
        load = np.ones(len(self.p))
        for i in range(len(self.p) - 1, -1, -1):
            if self.up[i] >= 0:
                load[self.up[i]] += load[i]
        todo, out = list(np.flatnonzero((self.up < 0) & (self.kind == kind))), []
        todo = [[i] for i in todo]
        while todo:
            way = todo.pop()
            while self.kids[way[-1]]:
                k = sorted(self.kids[way[-1]], key=lambda j: -self.r[j] * load[j] ** .2)
                todo += [[way[-1], j] for j in k[1:]]
                way.append(k[0])
            out.append(np.array(way))
        return out


def spare(p, r, most):
    """Which points of a line can go without moving it by more than `most`."""
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    todo = [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        t = np.clip((p[a + 1:b] - p[a]) @ d / max(d @ d, 1e-9), 0, 1)
        off = np.linalg.norm(p[a] + t[:, None] * d - p[a + 1:b], axis=1) + 1.2 * np.abs(r[a] + t * (r[b] - r[a]) - r[a + 1:b])
        k = off.argmax()
        if off[k] > most * (.6 + .5 * r[a + 1 + k]):
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return keep


def sweep(T, ways, big, blunt=(), most=.22):
    """Skins for the thin lines: points, normals, triangles, and the point of the tree each belongs to. A line is left out where it is part of the large body,
    but for its last stretch in there."""
    V, N, F, who, at = [], [], [], [], 0
    for way in ways:
        b = big[way]
        if b[1:].all():
            continue
        first = np.flatnonzero(~b[1:])[0]                                    # it is wide up to here
        way = way[max(first - 1, 0):] if first > 0 else way
        p, r = T.p[way], T.r[way].copy()
        if first == 0 and T.up[way[0]] >= 0:                                 # a side branch begins inside its parent
            r[0] = min(r[0], 1.1 * r[1])
        keep = spare(p, r, most)
        way, p, r = way[keep], p[keep], r[keep]
        n = next(k for top, k in SIDES if r[:-1].max() < top)
        d = unit(np.diff(p, axis=0))
        t = unit(np.concatenate([d[:1], d[:-1] + d[1:], d[-1:]]))
        u = np.cross(t[0], [.31, .52, .79])
        frames = []
        for k in range(len(p)):
            u = u - (u @ t[k]) * t[k]
            u = u / np.linalg.norm(u)
            frames.append(u)
        u = np.array(frames)
        w = np.cross(t, u)
        a = np.arange(n) / n * 2 * np.pi
        ring = u[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None]
        grow = 1 / np.cos(np.pi / n) ** .6                                   # corners a little out, so that a thin tube is as wide as it should be
        rows = len(p) - 1                                                    # it runs out in a point, or in a flat cut
        if way[-1] in blunt:
            p, r, t, ring, way, rows = np.concatenate([p, p[-1:]]), np.r_[r, 0], np.concatenate([t, t[-1:]]), np.concatenate([ring, ring[-1:]]), np.r_[way, way[-1]], rows + 1
        body = p[:rows, None] + ring[:rows] * (r[:rows] * grow)[:, None, None]
        V.append(np.concatenate([body.reshape(-1, 3), p[rows:]]))
        N.append(np.concatenate([ring[:rows].reshape(-1, 3), t[rows:]]))
        who.append(np.r_[np.repeat(way[:rows], n), way[rows:]])
        i, j = np.meshgrid(np.arange(rows - 1), np.arange(n), indexing='ij')
        i, j = i.ravel(), j.ravel()
        a, b, c, e = at + i * n + j, at + i * n + (j + 1) % n, at + (i + 1) * n + j, at + (i + 1) * n + (j + 1) % n
        end, k = at + (rows - 1) * n, np.arange(n)
        F += [np.stack([a, b, e], 1), np.stack([a, e, c], 1), np.stack([end + k, end + (k + 1) % n, np.full(n, end + n)], 1)]
        at += rows * n + 1
    return np.concatenate(V), np.concatenate(N), np.concatenate(F), np.concatenate(who)


def body(T, kinds, h, error, bend):
    """The wide tubes of one tree (or of veins and cava together) as one smooth hollow body. Gives points, normals, triangles, code: 0 outside, 1 the hollow,
    2 the cut wall; + 3 on the vena cava."""
    big = (T.r >= LARGE) & np.isin(T.kind, kinds)
    sel = big & (T.up >= 0)
    sel[sel] = big[T.up[sel]]
    a, b = T.pieces(sel)
    ends = [(name, LINES[name][2]) for name in WALL if NUM[LINES[name][0]] in kinds]
    lo = np.minimum(T.p[a] - T.r[a][:, None], T.p[b] - T.r[b][:, None]).min(0) - 4 * h
    hi = np.maximum(T.p[a] + T.r[a][:, None], T.p[b] + T.r[b][:, None]).max(0) + 4 * h
    box = Box(lo, hi, h)
    k = 2.6 if CAVA in kinds else 1.7
    O = bundled(box, T.p[a], T.p[b], T.r[a], T.r[b], T.chain[b], k)
    hollow, cut = np.full(box.n, 60., np.float32), np.full(box.n, -60., np.float32)
    x = [box.axis(i) for i in range(3)]
    for name, pts in ends:
        up = LINES[name][1]
        p = np.array(pts, float)
        if up:
            p = np.concatenate([np.array(LINES[up][2][JOINS[name]], float)[None], p])
        p = curve(p, 1.)
        for q in ([p, p[::-1]] if name == 'cava' else [p[::-1]] if up else [p]):
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]
            deep = max(3.2 * q[0, 3], 9.)
            m = s < deep
            way = unit(q[0, :3] - q[2, :3])
            c = np.concatenate([(q[0, :3] + 4 * way)[None], q[m, :3]])
            rr = np.r_[q[0, 3] - WALL[name], (q[m, 3] - WALL[name]) * (1 - .35 * ease(s[m], .45 * deep, deep))]
            hollow = np.minimum(hollow, capsules(box, c[:-1], c[1:], rr[:-1], rr[1:], 0.)[0])
            off = sum((x[i] - q[0, i]) * way[i] for i in range(3))           # the cut itself: a sharp plane
            near = sum((x[i] - q[0, i]) ** 2 for i in range(3)) - np.where(name == 'duct stub', 1, 0) * off ** 2 < (q[0, 3] * (1.12 if name == 'duct stub' else 1.9)) ** 2      # the common duct runs close by the stub
            near &= np.abs(off) < 2 * q[0, 3]
            cut = np.where(near, np.maximum(cut, off), cut)
    divide = []
    if CAVA in kinds:
        c = np.flatnonzero(T.kind[b] == CAVA)
        v = np.flatnonzero(T.kind[b] == VEIN)
        divide = [capsules(box, T.p[a[c]], T.p[b[c]], T.r[a[c]], T.r[b[c]])[0] - capsules(box, T.p[a[v]], T.p[b[v]], T.r[a[v]], T.r[b[v]])[0]]
    V, N, F, code = surface(box, [O, -hollow, cut], divide)
    g = thin(V, N, F, error, bend)
    g, V, N, code = used(g, V, N, code)
    say(kinds, box.n, 'triangles', len(F), 'then', len(g))
    return V, N, g, code


def main(h):
    T = Trees()
    out = {}
    big = np.zeros(len(T.p), bool)
    ok = (T.r >= LARGE) & (T.up >= 0)
    big[ok] = T.r[T.up[ok]] >= LARGE
    big[T.up < 0] = T.r[T.up < 0] >= LARGE
    for name, kinds, error, bend in (('portal', [PORTAL], .06, .17), ('artery', [ARTERY], .045, .15), ('duct', [DUCT], .045, .15), ('vein', [VEIN, CAVA], .07, .17)):
        V, N, F, code = body(T, kinds, h if name in ('portal', 'vein') else .8 * h, error, bend)
        for k, x in zip('vnfc', (V, N, F, code)):
            out[f'{name}|{k}'] = x
        V, N, F, who = sweep(T, T.ways(kinds[0]), big, set(np.flatnonzero(T.line == list(LINES).index('artery cystic'))[-1:]))
        out.update({f'{name}-thin|v': V, f'{name}-thin|n': N, f'{name}-thin|f': F, f'{name}-thin|w': who})
        say(name, 'thin', len(F))
    np.savez_compressed(f'{TMP}/tubes.npz', **out)
    say('all', sum(len(v) for k, v in out.items() if k.endswith('|f')))


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else .5)
