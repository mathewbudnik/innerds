"""The plan of one lymph node, in real millimeters: x to the viewer's right, y away from the viewer, z up; the cut is the plane y = 0.

    python3 models/inside/lymph-node/plan.py        places follicles, lumps and trabeculae and writes tmp/plan.npz

Sizes: research/inside/lymph-node/look.md, sections 2 and 4, with its codes in brackets. "Choice" marks what no source gives."""
import os
import numpy as np
from mesh import TMP, ease, march, noise, unit

S = {
    'half': (6.0, 3.0, 4.0),                    # 12 x 8 x 6 [F, B, look.md: build]
    'capsule': .05 * 2, 'capsule at hilum': .11 * 2,     # [B, So, P 790]; drawn twice as thick; at the hilum the fibrous plug in the notch adds to it
    'sinus': .04 * 2,                           # [P 790, V]; drawn twice as wide
    'beam': .07, 'beam long': (.75, 1.25),      # trabecula [P 790: .07 thick, .8 long; G 688: a quarter to a third of the way in]
    'beside beam': .055,                        # the sinus on each side of it: as wide as the one under the capsule, choice
    'follicle': (.42, .66), 'with center': (.62, .82),   # across [B, So, P 789]
    'center': .28,                              # germinal center across [V]; as large as .36 in the largest
    'on the cut': 22, 'in all': 150,            # look.md; a choice after [B Fig. 7B]
    'cortex': 1.06,                             # how deep the cortex reaches between the lumps: capsule, sinus, .5 to .7 and a little more
    'lump': (.37, .36), 'lump deep': 1.12,      # half width and half height of a lump of paracortex [B: .70 x .57], and how deep its middle lies (choice)
    'hilum': (.60, 1.15, 1.2),                  # half width, half length, depth of the notch [So: 1.2 wide]
}
HALF = np.array(S['half'])
HILUM = np.array([0, 0, -2.75])                 # the bottom of the notch
SEED = np.random.default_rng(23)


def body(p):
    """The bean without its bumps: below 0 inside, about in mm near its surface."""
    p = np.asarray(p, float)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    x = x * (1 + .035 * np.sin(z * .5 + 1))
    z = z - .22 + .62 * (x / 6) ** 2 + .05 * x                                # it arches over the hilum, a little higher at one end
    w = 1 + .022 * noise(np.stack([x, y, z], -1), 3.4, 1) + .012 * noise(np.stack([x, y, z], -1), 1.7, 2)
    r = np.array([6.07, 3.01, 4.0])
    q = np.stack([x, y, z], -1) / r
    k0, k1 = np.linalg.norm(q, axis=-1), np.linalg.norm(q / r, axis=-1).clip(1e-6)
    egg = k0 / w * (k0 / w - 1) / k1
    a, b, c = S['hilum']
    n = np.stack([p[..., 0] / a, p[..., 1] / b, (p[..., 2] + 4.0) / 1.22], -1)  # the notch: a pit, longer from front to back
    m0, m1 = np.linalg.norm(n, axis=-1), np.linalg.norm(n / [a, b, 1.22], axis=-1).clip(1e-6)
    pit = m0 * (m0 - 1) / m1
    k = .42                                                                  # its lips are round
    h = np.clip(.5 + .5 * (egg + pit) / k, 0, 1)
    return egg * h - pit * (1 - h) + k * h * (1 - h)


def far(p, e=.02):
    """Which way the surface faces, and how steep the field is there."""
    g = np.stack([body(p + d) - body(p - d) for d in np.eye(3) * e], -1) / (2 * e)
    return g


def onto(p):
    for _ in range(6):
        g = far(p)
        p = p - (body(p) / (g ** 2).sum(-1).clip(.05))[..., None] * g
    return p


PLACED = {}


def depth(p):
    """How deep a spot lies under the finished surface, bumps included."""
    P = dict(np.load(f'{TMP}/plan.npz')) if not PLACED else PLACED
    PLACED.update(P)
    g = np.linalg.norm(far(p), axis=-1).clip(.35)
    d = -body(p) / g
    wide, high = P['wide'] * .85, np.where(P['center'], .13, .10)
    for c, w, h in zip(P['at'], wide, high):
        d = d + h * np.exp(-((p - c) ** 2).sum(-1) / w ** 2 * 1.4)
    return d


off_hilum = lambda p: np.linalg.norm((p - [0, 0, -3.5]) * [1, .62, 1], axis=-1)     # how far from the notch, which is longer from front to back


def place():
    h = .12
    lo = np.array([-6.6, -3.5, -4.6])
    n = np.ceil((np.array([6.6, 3.5, 4.6]) - lo) / h).astype(int) + 1
    g = np.stack(np.meshgrid(*(lo[k] + h * np.arange(n[k]) for k in range(3)), indexing='ij'), -1)
    v, f = march(body(g).astype(np.float32))
    v = onto(lo + h * v)
    print('SIZE of the bean', np.ptp(v, axis=0).round(2))
    # ---- the ring of follicles on the cut
    a = np.linspace(0, 2 * np.pi, 4001)[:-1] - np.pi / 2
    ring = onto(np.stack([np.cos(a) * 6, 0 * a, np.sin(a) * 4], -1))
    ring[:, 1] = 0
    ring = ring[off_hilum(ring) > 1.42]
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1)))
    k = S['on the cut']
    lit = np.isin(np.arange(k), [1, 4, 6, 9, 13, 16, 20])                    # about one in three of the row has a germinal center
    row = np.where(lit, SEED.uniform(*S['with center'], k), SEED.uniform(*S['follicle'], k))
    gaps = np.array([0, 2, 3, 5, 7, 9, 10, 12, 13, 15, 17, 18, 20])          # thirteen trabeculae, unevenly spaced: a choice after [P 789, So]
    room = np.select([np.isin(np.arange(k - 1), gaps), np.isin(np.arange(k - 1), [1, 4, 8, 11, 16])], [SEED.uniform(.45, 1.25, k - 1), SEED.uniform(-.005, .02, k - 1)], SEED.uniform(.10, .30, k - 1))   # some follicles touch
    left = way[-1] - row.sum() - .30
    wide_gap = room > .4
    room[wide_gap] *= (left - room[~wide_gap].sum()) / room[wide_gap].sum()
    at = .15 + row[0] / 2 + np.append(0, np.cumsum((row[1:] + row[:-1]) / 2 + room))
    first = np.stack([np.interp(at, way, ring[:, i]) for i in range(3)], 1)
    first[:, 1] = SEED.uniform(-.07, .07, k)
    first = onto(first)
    # ---- the others, as far from each other as they can be
    free = v[off_hilum(v) > 1.5]
    pts = first
    near = np.min(np.linalg.norm(free[:, None] - pts[None], axis=2), 1)
    near[abs(free[:, 1]) < .75] = 0                                          # none half cut beside those of the row
    while len(pts) < S['in all']:
        i = near.argmax()
        pts = np.concatenate([pts, free[i:i + 1]])
        near = np.minimum(near, np.linalg.norm(free - free[i], axis=1))
    for _ in range(12):                                                      # even them out
        own = np.argmin(((free[:, None] - pts[None]) ** 2).sum(2), 1)
        for i in range(k, len(pts)):
            if (own == i).any():
                m = free[own == i].mean(0)
                if abs(m[1]) < .85:
                    m[1] = np.sign(m[1]) * .85
                pts[i] = pts[i] * .4 + .6 * m
        pts[k:] = onto(pts[k:])
    gap = np.sort(np.linalg.norm(pts[:, None] - pts[None], axis=2), 1)[:, 1]
    print('follicles', len(pts), 'nearest neighbor', gap.min().round(2), np.median(gap).round(2), 'on the cut one every', (way[-1] / k).round(2))
    nrm = -unit(far(pts))                                                    # inward
    nrm[:k, 1] *= .3
    nrm = unit(nrm)
    n = len(pts)
    center = SEED.random(n) < 1 / 3
    center[:k] = lit
    wide = np.where(center, SEED.uniform(*S['with center'], n), SEED.uniform(*S['follicle'], n))
    wide[:k] = row
    long = wide * SEED.uniform(1.0, 1.25, n)
    # ---- trabeculae: on the cut between two follicles, elsewhere where three meet
    between = (at[gaps] + row[gaps] / 2 + at[gaps + 1] - row[gaps + 1] / 2) / 2 + SEED.uniform(-.12, .12, len(gaps)) * room[gaps]
    root = onto(np.stack([np.interp(between, way, ring[:, i]) for i in range(3)], 1))
    root[:, 1] = 0
    dist = np.min(np.linalg.norm(free[:, None] - pts[None], axis=2), 1)
    cand, val = free[abs(free[:, 1]) > .5], dist[abs(free[:, 1]) > .5].copy()
    roots = [*root]
    while len(roots) < 58:
        i = val.argmax()
        roots.append(cand[i])
        val[np.linalg.norm(cand - cand[i], axis=1) < 1.35] = 0
    root = np.array(roots)
    rn = -unit(far(root))
    rn[:len(gaps), 1] = 0
    rn = unit(rn)
    side = unit(np.cross(rn, SEED.normal(size=rn.shape)))                    # the wide way of the beam
    side[:len(gaps)] = [0, 1, 0]
    size = SEED.uniform(*S['beam long'], len(root))
    lean = SEED.normal(size=root.shape) * .10
    lean[:len(gaps), 1] = 0
    # ---- lumps of paracortex: one under each follicle, or one under two
    deep = pts + nrm * S['lump deep']
    deep[:k, 1] = 0
    keep = []
    for i in range(n):
        if all(np.linalg.norm(deep[i] - deep[j]) > .74 for j in keep) and body(deep[i][None])[0] < -.80 and off_hilum(deep[i][None])[0] > 1.75:
            keep.append(i)
    lump = deep[keep] + SEED.normal(size=(len(keep), 3)) * .05
    for _ in range(6):                                                       # they make way for the trabeculae, which come in between two follicles
        for o, d, w in zip(root, rn, size):
            t = ((lump - o) @ d).clip(0, w + .1)
            q = lump - o - t[:, None] * d
            q[np.array(keep) < k, 1] = 0
            r = np.linalg.norm(q, axis=1).clip(1e-3)
            lump += q / r[:, None] * (.46 - r).clip(0, .12)[:, None]
    lump[np.array(keep) < k, 1] = 0
    print('lumps', len(keep), 'of them on the cut', (np.array(keep) < k).sum(), '; trabeculae', len(root), '; germinal centers', center.sum())
    np.savez(f'{TMP}/plan.npz', at=pts, inward=nrm, wide=wide, long=long, center=center, root=root, down=rn, side=side, size=size, lean=lean, lump=lump, lump_in=nrm[keep], first=np.array(keep) < k, row=k, gaps=len(gaps))


if __name__ == '__main__':
    os.makedirs(TMP, exist_ok=True)
    place()
