"""Step 4: the gland. The smooth body of block.py gets its lobules as real relief, is thinned, and is cut into head, uncinate process, neck, body and tail, and
all but the uncinate process into a front and a back piece; every cut gets its face, from the very points of the rim, so that closed pieces show no seam.
Writes tmp/gland.npz: for each piece points, normals, triangles, and which of them are cut faces."""
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree
from lines import load
from lobes import meet, relief, warp
from mesh import TMP, Box, carve, ease, even_out, flip, nets, noise, normals, split_four, thin, triangles, unit, used

AXES = {  # the cuts, square to the gland's own axis: a point, the way toward the tail. Places: look.md, section 3, note 2
    'neck': ((-17, -132, 1046), (.90, -.38, .16)), 'body': ((6, -136, 1050), (.99, .10, .10)), 'tail': ((40, -112, 1062), (.82, .53, .18))}
HOOK = ((-25, -132, 1017), (.68, 0, -.74))                                   # what lies beyond, below the neck, is the uncinate process
GAP = 1028.6                                                                 # below this height nothing of the neck is left
NAMES = ['head', 'neck', 'body', 'tail', 'uncinate-process']
COUNT = 78000


def block():
    z = np.load(f'{TMP}/block.npz')
    b = Box(z['lo'], z['lo'] + 1, float(z['h'])); b.n = z['d'].shape
    return b, z['d'], z['sheet']


def height(b, sheet, x, z):
    return nd.map_coordinates(sheet, [(x - b.lo[0]) / b.h, (z - b.lo[2]) / b.h], order=1, mode='nearest')


def segments(f, lab):
    """Edges between triangles of different pieces: (edge, piece on one side, on the other)."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    t = np.tile(np.arange(len(f)), 3)
    key = np.sort(e, 1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    k = key[o]
    p = np.flatnonzero((k[1:] == k[:-1]).all(1))
    a, b = lab[t[o[p]]], lab[t[o[p + 1]]]
    m = a != b
    return k[p][m], np.minimum(a, b)[m], np.maximum(a, b)[m]


def within(q, a, b):
    """Which points of the plane lie inside the closed lines made of the segments a b (each crossing to the right counts)."""
    out = np.zeros(len(q), int)
    for i in range(0, len(q), 4000):
        y = q[i:i + 4000, 1, None]
        up = (a[None, :, 1] > y) != (b[None, :, 1] > y)
        x = a[None, :, 0] + (y - a[None, :, 1]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1])[None] * (b[:, 0] - a[:, 0])[None]
        out[i:i + 4000] = (up & (x > q[i:i + 4000, 0, None])).sum(1)
    return out % 2 == 1


def cap(rim, seg, step, extra=None, seed=0):
    """Triangles over a patch of the plane: rim (points), seg (pairs of them that bound it), filled with points `step` apart. Gives back points (rim first) and triangles."""
    a, b = rim[seg[:, 0]], rim[seg[:, 1]]
    lo, hi = rim.min(0), rim.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step * .866), indexing='ij')
    gx = gx + (np.arange(gx.shape[1]) % 2) * step / 2
    q = np.stack([gx.ravel(), gy.ravel()], 1)
    q += np.random.default_rng(seed).uniform(-.08, .08, q.shape) * step
    if extra is not None:
        q = q[cKDTree(extra).query(q)[0] > .55 * step]
        q = np.concatenate([extra, q])
    dense = np.concatenate([a + (b - a) * t for t in (0, .25, .5, .75)])
    q = q[cKDTree(dense).query(q)[0] > np.minimum(.42 * step, .3)]
    q = q[within(q, a, b)]
    p = np.concatenate([rim, q])
    f = Delaunay(p).simplices
    f = f[within(p[f].mean(1), a, b)]
    u, w = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    area = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
    f[area < 0] = f[area < 0][:, ::-1]
    f = f[np.abs(area) > 1e-7]
    have = set(map(tuple, np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1).tolist()))
    lost = sum(tuple(sorted(s)) not in have for s in seg.tolist())
    return p, f, lost


def main():
    b, d, sheet = block()
    v, q = nets(b, d)
    f = triangles(v, q)
    v = even_out(f, v, 2)
    # finer, onto the surface, and raised
    e, g = split_four(f, len(v))
    v = np.concatenate([v, v[e].mean(1)])
    f = g
    n = unit(b.slope(d, v, .6))
    x = b.at(d, v)
    v = v - n * np.clip(x, -.3, .3)[:, None] * .7
    n = unit(b.slope(nd.gaussian_filter(d, 1.6), v, .8))
    up, _ = relief(v)
    v = v + n * up[:, None]
    n = normals(v, f)
    print('raised', len(f), 'triangles; relief', np.percentile(up, [1, 25, 50, 75, 99]).round(2))
    e = np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean()
    g = thin(v, n, f, .16, .55, name='gland', target=COUNT)
    f, v, n = used(g, v, n)
    print('thinned to', len(f), 'triangles')

    # ---- cut
    plane = lambda p, k: (p - np.array(AXES[k][0])) @ unit(np.array(AXES[k][1], float))
    def fields(p):
        w = p[:, 1] - height(b, sheet, p[:, 0], p[:, 2])
        a = np.minimum(plane(p, 'neck'), (p[:, 2] - GAP) * 4)
        hook = np.minimum((p - np.array(HOOK[0])) @ unit(np.array(HOOK[1], float)), 40.)
        return [w, a, plane(p, 'body'), plane(p, 'tail'), hook]
    W = fields(v)
    for k in range(5):
        others = [i for i in range(5) if i != k]
        v, f, w, more = carve(v, f, W[k], [W[i] for i in others] + [n])
        W[k] = w
        for i, m in zip(others, more):
            W[i] = m
        n = unit(more[-1])
    s = [w[f].sum(1) for w in W]
    part = np.where(s[1] < 0, 0, np.where(s[2] < 0, 1, np.where(s[3] < 0, 2, 3)))
    part = np.where((part == 0) & (s[4] > 0), 4, part)
    front = (s[0] < 0) & (part != 4)
    # crumbs of a front piece that hang on nowhere go to the back
    lab = part + 10 * front
    for _ in range(3):
        e, a, c = segments(f, lab)
        eall = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); t = np.tile(np.arange(len(f)), 3)
        key = np.sort(eall, 1); o = np.lexsort((key[:, 1], key[:, 0])); k = key[o]; p = np.flatnonzero((k[1:] == k[:-1]).all(1))
        i, j = t[o[p]], t[o[p + 1]]
        same = lab[i] == lab[j]
        comp = connected_components(coo_matrix((np.ones(same.sum()), (i[same], j[same])), (len(f),) * 2), False)[1]
        size = np.bincount(comp)
        small = size[comp] < 260
        if not small.any():
            break
        m = ~same & (small[i] | small[j])
        take = np.where(size[comp[i[m]]] < size[comp[j[m]]], i[m], j[m]); give = np.where(size[comp[i[m]]] < size[comp[j[m]]], j[m], i[m])
        new = {}
        for x_, y_ in zip(comp[take], lab[give]):
            new.setdefault(x_, []).append(y_)
        for c_, ls in new.items():
            if size[c_] < 260:
                lab[comp == c_] = np.bincount(ls).argmax()
        print('loose crumbs given to their neighbors:', len(new))
    e, la, lb = segments(f, lab)
    pieces = {}
    def put(l, v_, n_, f_, kind):
        if kind:                                                             # a cut face: fewer triangles, its rim as it is
            i, c = np.unique(np.sort(np.concatenate([f_[:, [0, 1]], f_[:, [1, 2]], f_[:, [2, 0]]]), 1), axis=0, return_counts=True)
            lock = np.zeros(len(v_), bool); lock[i[c == 1]] = True
            f_, v_, n_ = used(thin(v_, n_, f_, .07, .25, lock, name='bed'), v_, n_)
        pieces.setdefault(int(l), []).append((v_, n_, f_, kind))
    for l in np.unique(lab):
        g, vv, nn = used(f[lab == l], v, n)
        put(l, vv, nn, g, 0)

    # ---- the bed: where the front lies on the back
    L, _ = load()
    bed = (lb >= 10) & (la < 10)
    rim_of = np.unique(e[bed])
    at = np.full(len(v), -1); at[rim_of] = np.arange(len(rim_of))
    rim = v[rim_of]
    duct = [(L[k][0][s_:], L[k][1][s_:]) for k, s_ in (('pancreatic duct', 5), ('accessory duct', 3))]
    rows = []
    for p, r in duct:
        t = unit(np.gradient(p[:, [0, 2]], axis=0)); side = np.stack([-t[:, 1], t[:, 0]], 1)
        for o_ in (0, .4, .72, .92, 1.0, 1.12):
            for sg in ((1,) if o_ == 0 else (1, -1)):
                rows.append((p[:, [0, 2]] + sg * side * (o_ * (r + .1))[:, None])[::1])
    p2, bf, lost = cap(rim[:, [0, 2]], at[e[bed]], .55, np.concatenate(rows))
    m = len(rim)
    sh = height(b, sheet, p2[:, 0], p2[:, 1])
    low = np.unique(f[lab >= 10]); low = v[low][W[0][low] > 1e-6]             # grooves of the front that reach through the cut: there the cut dips below them
    if len(low):
        dd, i = cKDTree(low[:, [0, 2]]).query(p2, k=min(8, len(low)))
        sh = np.maximum(sh, np.where(dd < 2.2, low[i, 1] + .45 - .5 * (dd - .6).clip(0), -9e9).max(1))
    print('grooves that reached through the cut:', len(low), 'points')
    hollow = [np.full(len(p2), -9e9), np.full(len(p2), 9e9)]                 # how deep the ducts press into the back, into the front
    for p, r in duct:
        dd, i = cKDTree(p[:, [0, 2]]).query(p2)
        R = r[i] + .1
        c = np.sqrt(np.clip(R ** 2 - dd ** 2, 0, None))
        ok = dd < R
        hollow[0] = np.where(ok, np.maximum(hollow[0], p[i, 1] + c), hollow[0]); hollow[1] = np.where(ok, np.minimum(hollow[1], p[i, 1] - c), hollow[1])
    print('bed:', len(bf), 'triangles, rim', m, 'points; rim edges not kept', lost)
    flat = np.stack([p2[:, 0], sh, p2[:, 1]], 1); flat[:m] = rim
    off = cKDTree(rim).query(flat)[0]
    e1, h1, _ = meet(warp(flat), 'coarse'); e2, h2, _ = meet(warp(flat), 'fine')
    dent = (.26 * np.exp(-e1[:, 0] / .4) + .15 * np.exp(-e2[:, 0] / .28) + .10 * noise(flat, 1.1, 71)).clip(0) * ease(off, .2, 1.2)
    beds = [flat.copy(), flat.copy()]
    beds[0][:, 1] = np.maximum(sh + dent, hollow[0]); beds[1][:, 1] = np.minimum(sh - dent, hollow[1])
    for y_ in beds:
        y_[:m] = rim
    wbed = [np.stack(fields(flat)[1:4], 1)]
    wb = wbed[0]
    # rim points: which parts they touch decides on which side of each cut they lie
    touch = np.zeros((m, 4), bool)
    for ed, a_, c_ in zip(e[bed], la[bed], lb[bed]):
        for l_ in (a_, c_):
            if l_ % 10 < 4:
                touch[at[ed], l_ % 10] = True
    for k in range(3):
        lo, hi = touch[:, :k + 1].any(1), touch[:, k + 1:].any(1)
        x_ = wb[:m, k]
        wb[:m, k] = np.where(lo & hi, 0, np.where(lo, np.minimum(x_, -1e-4), np.maximum(x_, 1e-4)))
    B0, B1 = beds
    ws = [wb[:, k] for k in range(3)]
    ff = bf
    for k in range(3):
        o_ = [i for i in range(3) if i != k]
        B0, ff, w_, more = carve(B0, ff, ws[k], [B1, ws[o_[0]], ws[o_[1]]], near=0)
        ws[k] = w_; B1, ws[o_[0]], ws[o_[1]] = more
    sb = [w_[ff].sum(1) for w_ in ws]
    pb = np.where(sb[0] < 0, 0, np.where(sb[1] < 0, 1, np.where(sb[2] < 0, 2, 3)))
    n0, n1 = normals(B0, ff), normals(B1, ff)
    if n0[:, 1].mean() > 0:                                                  # the back piece looks to the front (-y), the front piece to the back
        n0 = -n0; f0 = ff[:, ::-1]
    else:
        f0 = ff
    if n1[:, 1].mean() < 0:
        n1 = -n1; f1 = ff[:, ::-1]
    else:
        f1 = ff
    line = {}
    for k in range(3):                                                        # the line where a cut across meets the bed
        ed, a_, c_ = segments(ff, pb)
        line[k] = ed[(a_ == k) & (c_ == k + 1)]
    for k in range(4):
        for l_, B_, n_, f_, back in ((k, B0, n0, f0, True), (k + 10, B1, n1, f1, False)):
            some = f_[pb == k]
            g, vv, nn = used(some, B_, n_)
            put(l_, vv, nn, g, 1)

    # ---- the cuts across
    def across(l1, l2, way, extra=None):
        """The face between two pieces, on both of them; extra: (points, edges) of the line on the bed."""
        ed = e[((la == min(l1, l2)) & (lb == max(l1, l2))) | ((l2 == 4) & (la == 4) & (lb == 10))]      # the hook touches the front piece of the head too
        if not len(ed):
            return
        ids, g = np.unique(ed, return_inverse=True)
        P, S = v[ids], g.reshape(-1, 2)
        if extra is not None and len(extra[1]):
            i2, g2 = np.unique(extra[1], return_inverse=True)
            Q = extra[0][i2]
            dd, j = cKDTree(P).query(Q)                                      # the ends of that line are points of the rim
            new = np.where(dd < 1e-6, j, -1)
            new[new < 0] = len(P) + np.arange((new < 0).sum())
            S = np.concatenate([S, new[g2.reshape(-1, 2)]]); P = np.concatenate([P, Q[dd >= 1e-6]])
        w_ = unit(np.array(way, float))
        u_ = unit(np.cross([0, 0, 1.], w_)); t_ = np.cross(w_, u_)
        flat2 = np.stack([P @ u_, P @ t_], 1)
        odd = np.bincount(S.ravel(), minlength=len(P)) % 2
        p_, f_, lost_ = cap(flat2, S, .6, seed=l1)
        deep = (P @ w_)
        # the depth along the way comes from the rim: 0 change on a plane, a soft sheet where the rim leaves it
        dd, j = cKDTree(flat2).query(p_, k=min(12, len(P)))
        wt = 1 / (dd + 1e-6) ** 2
        z_ = (deep[j] * wt).sum(1) / wt.sum(1); z_[:len(P)] = deep
        X = p_[:, :1] * u_ + p_[:, 1:] * t_ + z_[:, None] * w_
        X[:len(P)] = P
        off_ = cKDTree(P).query(X)[0]
        e1, _, _ = meet(warp(X), 'coarse'); e2, _, _ = meet(warp(X), 'fine')
        dent_ = (.26 * np.exp(-e1[:, 0] / .4) + .15 * np.exp(-e2[:, 0] / .28) + .10 * noise(X, 1.1, 72)).clip(0) * ease(off_, .2, 1.2)
        for l_, sg in ((l1, 1), (l2, -1)):                                    # l1 lies before the cut and looks along the way
            Y = X - sg * w_ * dent_[:, None]
            nn = normals(Y, f_)
            g_ = f_ if (nn @ w_).mean() * sg > 0 else f_[:, ::-1]
            put(l_, Y, normals(Y, g_), g_, 1)
        print('cut', l1, l2, len(f_), 'triangles; open ends', odd.sum(), 'rim edges not kept', lost_)
    for k, name in enumerate(('neck', 'body', 'tail')):
        across(k, k + 1, AXES[name][1], (B0, line[k]))
        across(k + 10, k + 11, AXES[name][1], (B1, line[k]))
    across(0, 4, HOOK[1])
    pairs = {(int(a_), int(c_)): int(((la == a_) & (lb == c_)).sum()) for a_, c_ in set(zip(la.tolist(), lb.tolist()))}
    print('borders', pairs)

    out = {}
    for l, xs in pieces.items():
        name = NAMES[l % 10] + ('-front' if l >= 10 else '')
        k = np.cumsum([0] + [len(x[0]) for x in xs])
        out[f'{name}/v'] = np.concatenate([x[0] for x in xs]).astype(np.float32); out[f'{name}/n'] = np.concatenate([x[1] for x in xs]).astype(np.float32)
        out[f'{name}/f'] = np.concatenate([x[2] + k_ for x, k_ in zip(xs, k)]); out[f'{name}/kind'] = np.concatenate([np.full(len(x[2]), x[3]) for x in xs])
        V_, F_ = out[f'{name}/v'].astype(float), out[f'{name}/f']
        vol = np.einsum('ij,ij->', V_[F_[:, 0]] - V_.mean(0), np.cross(V_[F_[:, 1]] - V_.mean(0), V_[F_[:, 2]] - V_.mean(0))) / 6000
        print(f'{name:18}{len(F_):7} triangles {vol:6.1f} cm3')
    np.savez(f'{TMP}/gland.npz', **out)


if __name__ == '__main__':
    main()
