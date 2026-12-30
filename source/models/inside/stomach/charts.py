"""Step 5b: the front and the back half of the stomach laid flat, with as little stretching as can be, for the pictures (Liu 2008, as rigid as possible).
Writes tmp/charts.npz: for every point of the skin its place in the picture  on each sheet, and whether the sheet reaches it."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from mesh import TMP, coo_matrix, unit, used
from wall import STEPS, room_for_steps

SIZE = 2048                                                                  # how many dots a picture is wide


def lay_flat(v, f, start, rounds=40):
    a, b, c = (v[f[:, k]] for k in range(3))
    x = unit(b - a)
    nn = unit(np.cross(b - a, c - a))
    y = np.cross(nn, x)
    flat = np.stack([np.zeros((len(f), 2)), np.stack([np.einsum('ij,ij->i', b - a, x), 0 * x[:, 0]], 1), np.stack([np.einsum('ij,ij->i', c - a, x), np.einsum('ij,ij->i', c - a, y)], 1)], 1)
    cot = []
    for k in range(3):                                                       # the corner across from each edge
        p, q, r = flat[:, k], flat[:, (k + 1) % 3], flat[:, (k + 2) % 3]
        s, t = q - p, r - p
        cot.append(np.clip((s * t).sum(1) / np.abs(s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]).clip(1e-9), .02, 20))
    pairs = [(1, 2, 0), (2, 0, 1), (0, 1, 2)]
    n = len(v)
    rows, cols, vals = [], [], []
    for i, j, k in pairs:
        for s, t, w in ((i, j, -1), (j, i, -1), (i, i, 1), (j, j, 1)):
            rows.append(f[:, s]); cols.append(f[:, t]); vals.append(w * cot[k])
    K = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n)).tocsc()
    pin = 0
    keep = np.arange(1, n)
    lu = splu(K[keep][:, keep])
    u = start.copy()
    for _ in range(rounds):
        S = sum(cot[k][:, None, None] * ((u[f[:, i]] - u[f[:, j]])[:, :, None] * (flat[:, i] - flat[:, j])[:, None]) for i, j, k in pairs)
        ang = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1])     # the turn that fits best, never a mirror image
        co, si = np.cos(ang), np.sin(ang)
        Rm = np.stack([np.stack([co, -si], 1), np.stack([si, co], 1)], 1)
        rhs = np.zeros((n, 2))
        for i, j, k in pairs:
            d = cot[k][:, None] * np.einsum('nij,nj->ni', Rm, flat[:, i] - flat[:, j])
            for c_ in range(2):
                rhs[:, c_] += np.bincount(f[:, i], d[:, c_], n) - np.bincount(f[:, j], d[:, c_], n)
        new = np.zeros((n, 2))
        new[keep] = lu.solve(rhs[keep])
        u = new
    e1, e2 = u[f[:, 1]] - u[f[:, 0]], u[f[:, 2]] - u[f[:, 0]]
    area = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / np.abs(flat[:, 1, 0] * flat[:, 2, 1]).clip(1e-9)
    print('laid flat:', len(f), 'triangles; area against the real one', np.percentile(area, [0, 2, 50, 98, 100]).round(2))
    return u


def main():
    z, F, W = np.load(f'{TMP}/skin.npz'), np.load(f'{TMP}/fields.npz'), np.load(f'{TMP}/wall.npz')
    p, f, zone = z['p'], z['f'], z['zone']
    part, q, row = F['part'], F['q'][:, :2], np.where(zone == 2, F['row'], -1)
    near = F['outline'][cKDTree(F['outline']).query(q)[1]]
    stop = max(int(W['ring_to']), int(W['tip6'])) + 1
    sheets = {}
    reach = np.sqrt(max(STEPS.values()) * room_for_steps(F))           # as far as the deepest layer is cut and no further: a sheet that closes into a ring round the inlet or the outlet cannot lie flat
    for name, some, turn in (('back', part < reach, -1), ('front', part > -1.2, 1)):
        g = f[some[f].any(1) & (zone[f] != 1).all(1) & (row[f] <= stop).all(1)]
        lab = connected_components(coo_matrix((np.ones(g.size), (g.ravel(), np.roll(g, 1, 1).ravel())), (len(p),) * 2))[1]
        g = g[lab[g[:, 0]] == np.bincount(lab[g[:, 0]]).argmax()]
        idx = np.unique(g)
        s = np.where((part[idx] * turn > 0)[:, None], q[idx], 2 * near[idx] - q[idx]) * [turn, 1]
        g2, v = used(g, p)
        u = lay_flat(v, g2, s, 160)
        c = u - u.mean(0)
        box = [np.prod(np.ptp(c @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]), axis=0)) for t in np.radians(np.arange(90))]
        t = np.radians(np.argmin(box))                                        # turned so that it takes the least room
        c = c @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        c = c - c.min(0)
        sheets[name] = idx, c if c[:, 1].max() >= c[:, 0].max() else np.stack([c[:, 1].max() - c[:, 1], c[:, 0]], 1)
    # the duodenum is a tube: each half unrolled, every ring from the middle of its own half, for the cut winds round the tube by a third of a turn
    cd = z['d_way'].shape[1]
    d = np.flatnonzero(zone == 2)
    col = np.tile(np.arange(cd), len(d) // cd)
    down = np.append(0, np.cumsum(np.linalg.norm(np.diff(z['d_mid'], axis=0), axis=1)))[row[d]]
    for name, sign in (('dfront', 1), ('dback', -1)):
        mid = np.angle((np.exp(2j * np.pi * col / cd) * (sign * part[d] > 0)).reshape(-1, cd).sum(1))
        mid = gaussian_filter1d(np.unwrap(mid), 3, mode='nearest')[row[d]] / (2 * np.pi) * cd
        u = (col - mid + cd / 2) % cd - cd / 2
        some = np.abs(u) < cd * .30
        c = np.stack([u * 2 * np.pi * 14.5 / cd, down], 1)[some]
        sheets[name] = d[some], (c - c.min(0)) * [1, 1]
    # side by side: the back, the front, the two halves of the tube one above the other
    gap, foot, size = 2.5, 5.5, {k: c.max(0) for k, (_, c) in sheets.items()}
    corner = {'back': (gap, foot), 'front': (2 * gap + size['back'][0], foot)}
    x = 3 * gap + size['back'][0] + size['front'][0]
    corner['dfront'], corner['dback'] = (x, foot), (x, foot + gap + size['dfront'][1])
    wide = x + max(size['dfront'][0], size['dback'][0]) + gap
    high = foot + gap + max(size['back'][1], size['front'][1], size['dfront'][1] + size['dback'][1] + gap)
    out = {}
    for name, (idx, c) in sheets.items():
        full = np.full((len(p), 2), .5)                                       # what a sheet does not reach lies somewhere harmless
        full[idx] = (c + corner[name]) / wide
        out[name] = full
        out[name + '-on'] = np.isin(np.arange(len(p)), idx)
    print('picture', round(wide), 'by', round(high), 'mm;', round(SIZE / wide, 2), 'dots for a mm at', SIZE)
    np.savez(f'{TMP}/charts.npz', wide=1., high=high / wide, foot=.7 * foot / wide, **out)


if __name__ == '__main__':
    main()
