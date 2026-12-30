"""Where a vessel of head-vessels springs from a great vessel: its last stretch is made again as one smooth surface with the trunk. The two are blended as solids, with a fillet in the angle, and the vessel gets that surface as far as it lies
over the trunk; its rim dives under the skin of the trunk and is closed inside it, so that no gap, step or tooth is left. Millimetres."""
from kit import *
from scipy.ndimage import gaussian_filter, map_coordinates

ramp = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
smin = lambda a, b, k: np.minimum(a, b) - np.maximum(k - abs(a - b), 0) ** 2 / (4 * k)


def nets(D, lo, step):
    """the surface D = 0 of a grid of distances, as a mesh facing outward (toward larger D)"""
    s = D < 0; n = np.array(D.shape); c = np.zeros(tuple(n - 1) + (4,))
    for ax in range(3):
        a = np.moveaxis(D, ax, 0); t = a[:-1] / np.where(a[:-1] == a[1:], 1, a[:-1] - a[1:]); hit = (a[:-1] < 0) != (a[1:] < 0); t = np.moveaxis(np.where(hit, t, 0), 0, ax); hit = np.moveaxis(hit, 0, ax); o = [i for i in range(3) if i != ax]
        for p in (0, 1):
            for q in (0, 1):
                sl = [slice(None)] * 3; sl[o[0]] = slice(p, n[o[0]] - 1 + p); sl[o[1]] = slice(q, n[o[1]] - 1 + q); h, x = hit[tuple(sl)], t[tuple(sl)]; c[..., ax] += x; c[..., o[0]] += p * h; c[..., o[1]] += q * h; c[..., 3] += h
    cell = c[..., 3] > 0; num = np.full(cell.shape, -1); num[cell] = np.arange(cell.sum()); at = np.argwhere(cell); v = at + c[cell][:, :3] / c[cell][:, 3:]; F = []
    for ax in range(3):
        o = [(ax + 1) % 3, (ax + 2) % 3]; a, b = (np.moveaxis(s, ax, 0)[:-1], np.moveaxis(s, ax, 0)[1:]); e = np.moveaxis(a != b, 0, ax); inner = np.argwhere(e); inner = inner[(inner[:, o[0]] > 0) & (inner[:, o[1]] > 0) & (inner[:, o[0]] < n[o[0]] - 1) & (inner[:, o[1]] < n[o[1]] - 1)]
        q = []
        for d0, d1 in ((-1, -1), (0, -1), (0, 0), (-1, 0)): i = inner.copy(); i[:, o[0]] += d0; i[:, o[1]] += d1; q.append(num[tuple(i.T)])
        q = np.stack(q, 1); up = s[tuple(inner.T)]; q[~up] = q[~up][:, ::-1]; F += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return lo + v * step, np.vstack(F)


def compact(v, f): u, g = np.unique(f, return_inverse=True); return v[u], g.reshape(-1, 3)


def largest(v, f):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    l = connected_components(coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False)[1]; return compact(v, f[l[f[:, 0]] == np.bincount(l[f[:, 0]]).argmax()])


def loops(f):
    """the open edges of a mesh as closed rings, in the direction in which its triangles run"""
    E = {(a, b) for t in f.tolist() for a, b in zip(t, t[1:] + t[:1])}; to = {}
    for a, b in E:
        if (b, a) not in E: to.setdefault(a, []).append(b)
    out = []
    while to:
        a = next(iter(to)); ring = [a]
        while True:
            b = to[ring[-1]].pop()
            if not to[ring[-1]]: del to[ring[-1]]
            if b == a: break
            ring.append(b)
        out.append(ring)
    return sorted(out, key=len, reverse=True)


def trunks(material):
    """the skins of the great vessels of a kind, which are shared out among parts, as the closed skin that they are together"""
    V, F = join([full(k) for k, s in WELDED.items() if k.endswith(':trunk') and s['material'] == material]); u, i = np.unique(V.round(3), axis=0, return_inverse=True); F = i.ravel()[F]; return u, F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]


def attempt(own, trunks, line, radius, cut, shift, core=(), k=2.6, step=.6, dive=.8, over=.9):
    """own: the vessel (v, f); trunks: closed skins it springs from; line: the middle line of its last stretch, from the cut down to a place well inside the trunk; radius: its half-width along that line; cut: (place, way up) of the plane above which the vessel stays"""
    # core: balls (place, half-width) that lie in the blood of the trunk, where its skin has old walls inside
    v, f = own; c, up = np.array(cut[0], float), unit(np.array(cut[1], float)); P = G.resample(G.spline(np.array(line, float), .4), .4); R = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(radius)), radius)
    lo, hi = P.min(0) - 11 - shift, P.max(0) + 11; n = np.ceil((hi - lo) / step).astype(int) + 1; X = lo + np.stack(np.meshgrid(*(np.arange(m) for m in n), indexing='ij'), -1).reshape(-1, 3) * step
    from scipy.spatial import cKDTree
    d, i = cKDTree(P).query(X, workers=-1); tube = d - R[i]; near = lambda s: (s[0], s[1][((s[0][s[1]].max(1) > lo - 9) & (s[0][s[1]].min(1) < hi + 9)).all(1)])
    F = [field(*near(t)) for t in trunks]; dt = np.min([q(X)[0] for q in F] + [np.linalg.norm(X - q, axis=1) - r for q, r in core], 0); dt = gaussian_filter(dt.reshape(n), 1.).ravel(); mine = field(*near(own))(X)[0]; h = (X - c) @ up; w = ramp(h, -2.5, 1.5); vessel = mine * w + tube * (1 - w)     # its own skin above, a round tube below
    D = smin(vessel, dt, k).reshape(n); a, b = nets(D, lo, step)
    look = lambda q, s: map_coordinates(q.reshape(n), ((s - lo) / step).T, order=1, mode='nearest')
    grad = np.stack(np.gradient(D, step), -1); g = lambda s: unit(np.stack([map_coordinates(grad[..., j], ((s - lo) / step).T, order=1, mode='nearest') for j in range(3)], 1))
    for _ in range(3): a = a - g(a) * look(D, a)[:, None]
    m = look(vessel, a); height = (a - c) @ up; keep = (m < k + over) & (height < .8) & ((m < .5) | (g(a) @ up > -.25)); b = b[keep[b].all(1)]; a, b = largest(a, b)
    while True:     # no place where the skin hangs by one point only
        e = np.vstack([b[:, [0, 1]], b[:, [1, 2]], b[:, [2, 0]]]); _, i, t = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); bad = np.flatnonzero(np.bincount(e[t[i.ravel()] == 1][:, 0], minlength=len(a)) > 1)
        if not len(bad): break
        a, b = largest(a, b[~np.isin(b, bad).any(1)])
    m = look(vessel, a); down = dive * ramp(m, .5 * k, k + .6 * over); a = a - g(a) * down[:, None]
    gone = ((v[f].mean(1) - c) @ up < 1.1) & (np.linalg.norm(v[f].mean(1) - c, axis=1) < 22) & (np.min(cKDTree(P).query(v[f].reshape(-1, 3))[0].reshape(-1, 3), 1) < 3 * max(R)); v2, f2 = largest(v, f[~gone])
    A_, B_ = [r for r in loops(f2)], [r for r in loops(b)]; ra = min(A_, key=lambda r: np.linalg.norm(v2[r].mean(0) - c)); rb = min(B_, key=lambda r: np.linalg.norm(a[r].mean(0) - c)); rim = [r for r in B_ if r is not rb]
    assert len(A_) == 1, [len(r) for r in A_]
    V, F_ = np.vstack([v2, a]), [f2, b + len(v2)]; o = len(v2); ra = ra[::-1]; rb = [x + o for x in rb]     # both rings now run the same way round, seen from above
    e1 = unit(np.cross(up, [.3, .9, .1])); e2 = np.cross(up, e1); ang = lambda r: np.unwrap(np.arctan2((V[r] - V[r].mean(0)) @ e2, (V[r] - V[r].mean(0)) @ e1)); T = zipped(ra, rb, ang(ra), ang(rb)); F_.append(np.array(T))
    middle = P[-1]; V = np.vstack([V, middle[None]]); q = len(V) - 1
    for r in rim: F_.append(np.array([(y + o, x + o, q) for x, y in zip(r, r[1:] + r[:1])]))
    F_ = np.vstack(F_); e = np.sort(np.vstack([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]]), 1); times = np.unique(e, axis=0, return_counts=True)[1]; assert (times == 2).all(), ('not closed', times[times != 2], np.unique(e, axis=0)[times != 2], (o, len(V)), len(ra), len(rb), [len(r) for r in rim]); assert G.volume(V, F_) > 0
    print(f'   {len(f)} -> {len(F_)} triangles; fillet over {k} mm; rings joined {len(ra)} and {len(rb)}, widest gap there {max(np.linalg.norm(V[t[0]] - V[t[1]]) for t in T):.2f} mm'); return V, F_


def zipped(ra, rb, pa, pb):
    """triangles between two rings (ra the upper one, pa and pb the angles of their points)"""
    if pa[-1] < pa[0]: ra, pa, rev = ra[::-1], pa[::-1], True
    else: rev = False
    if pb[-1] < pb[0]: rb, pb = rb[::-1], pb[::-1]
    s = int(np.argmin(abs((pb - pa[0] + np.pi) % (2 * np.pi) - np.pi))); rb = rb[s:] + rb[:s]; pb = np.r_[pb[s:], pb[:s] + 2 * np.pi]; pb = pb - np.round((pb[0] - pa[0]) / (2 * np.pi)) * 2 * np.pi; ra, rb, pa, pb = ra + ra[:1], rb + rb[:1], np.r_[pa, pa[0] + 2 * np.pi], np.r_[pb, pb[0] + 2 * np.pi]; i = j = 0; T = []
    while i < len(ra) - 1 or j < len(rb) - 1:
        if j == len(rb) - 1 or (i < len(ra) - 1 and pa[i + 1] < pb[j + 1]): T.append((ra[i], rb[j], ra[i + 1])); i += 1
        else: T.append((ra[i], rb[j], rb[j + 1])); j += 1
    return T


def rooted(*a, **k):
    """the grid is moved a little until the skin that it gives has no edge with more than two triangles"""
    for i in range(9):
        try: return attempt(*a, shift=.07 * i, **k)
        except (AssertionError, KeyError) as e: last = e
    raise last
