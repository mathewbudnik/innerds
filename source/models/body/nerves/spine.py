"""The canal and the holes between the vertebrae, measured from the vertebrae that are in the body (mm)."""
from geom import *

LEVELS = ['Atlas', 'Axis', 'Third cervical vertebra', 'Fourth cervical vertebra', 'Fifth cervical vertebra', 'Sixth cervical vertebra', 'Seventh cervical vertebra',
          'First thoracic vertebra', 'Second thoracic vertebra', 'Third thoracic vertebra', 'Fourth thoracic vertebra', 'Fifth thoracic vertebra', 'Sixth thoracic vertebra',
          'Seventh thoracic vertebra', 'Eighth thoracic vertebra', 'Ninth thoracic vertebra', 'Tenth thoracic vertebra', 'Eleventh thoracic vertebra', 'Twelfth thoracic vertebra',
          'First lumbar vertebra', 'Second lumbar vertebra', 'Third lumbar vertebra', 'Fourth lumbar vertebra', 'Fifth lumbar vertebra', 'Sacrum']
SHORT = ['C%d' % i for i in range(1, 8)] + ['T%d' % i for i in range(1, 13)] + ['L%d' % i for i in range(1, 6)] + ['S']


def spine_shapes():
    es = [bp3d.find(n) for n in LEVELS]
    for n, e in zip(LEVELS, es):
        if not e: raise KeyError(n)
    return es


def canal():
    """centre line of the vertebral canal with its front-to-back and side-to-side width at each height"""
    es = sum(spine_shapes(), []) + shapes('intervertebral dis[ck]'); v, f = mesh(es)
    out = []; y = -58.0; g = np.arange(-14, 14.1, .5); zs = np.arange(1478, 896, -1.0)
    for z in zs:
        # free stretch of the middle line that holds, or lies nearest to, the last centre
        o = np.stack([np.full(len(g), MID), y + g, np.full(len(g), z)], 1); free = ~inside(v, f, o)
        if not free.any(): out.append((z, np.nan, np.nan, np.nan, np.nan)); continue
        j = np.nonzero(free)[0]; y0 = o[j[np.abs(g[j]).argmin()], 1]
        q = np.array([[MID + x, y0, z] for x in (-1.5, 0, 1.5)]); fr = np.median(rays(v, f, q, (0, -1, 0))[1]); bk = np.median(rays(v, f, q, (0, 1, 0))[1])
        a = y0 - fr if fr < 20 else np.nan; b = y0 + bk if bk < 20 else np.nan
        ym = (a + b) / 2 if a == a and b == b and b - a < 24 else a + 8.5 if a == a else y0
        q = np.array([[MID, ym + d, z] for d in (-4, -2, 0, 2)]); q = q[~inside(v, f, q)]
        w = [np.nan, np.nan]
        if len(q):
            for k, dx in enumerate((1, -1)): h = rays(v, f, q, (dx, 0, 0))[1]; w[k] = h.min() if h.min() < 20 else np.nan
        out.append((z, a, b, *w)); y += np.clip(ym - y, -1.2, 1.2)
    return np.array(out)


DISCS = sorted(shapes('intervertebral dis[ck]'), key=lambda e: -e['bounds'][0][2])          # C2/3 first, L5/S1 last (23)
NERVES = ['C%d' % i for i in range(1, 9)] + ['T%d' % i for i in range(1, 13)] + ['L%d' % i for i in range(1, 6)] + ['S%d' % i for i in range(1, 6)] + ['Co1']


def bone_field(): return Field(shapes(kinds=['bones'], exclude='hyoid|tooth|artery|vein') + shapes('^(manubrium|body of sternum|xiphoid process)$'), 1.0, 'bones')


def foramina(F, c, side=1):
    """For the nerves C3 to L5: the course through the middle of the gap between two vertebrae, from the canal outwards.
    Follows, at each step to the side, the place farthest from bone. Returns {nerve: (line, clearance)}"""
    out = {}
    for k, e in enumerate(DISCS):
        n = NERVES[k + 2]; z0, z1 = e['bounds'][0][2], e['bounds'][1][2]; row = c[np.abs(c[:, 0] - (z0 + z1) / 2).argmin()]
        neck = n[0] == 'C'; ze = (z1 + 2 if n == 'C8' else (z0 + z1) / 2) if neck else z1 + 2 if n[0] == 'T' and int(n[1:]) < 9 else z1 - 3
        yf = np.nanmedian(c[(c[:, 0] > ze - 4) & (c[:, 0] < ze + 4), 1]); ye = yf + (1 if neck else 9 if n[0] == 'T' else 7)
        Y, Z = np.meshgrid(np.arange(ye - 6, ye + 6.1, .5), np.arange(ze - 8, ze + 8.1, .5)); best = None
        for x0 in (11, 12, 13, 14, 15):
            q = np.stack([np.full(Y.size, MID + side * x0), Y.ravel(), Z.ravel()], 1); d, _ = F(q)
            i = (d - .035 * ((q[:, 1] - ye) ** 2 + (q[:, 2] - ze) ** 2)).argmax()        # the gap nearest to where this nerve leaves
            if best is None or d[i] < best[0]: best = (d[i], q[i], x0)
        line = {best[2]: (best[1], best[0])}
        for dr in (1, -1):
            p = best[1].copy()
            for x in range(best[2] + dr, 31 if dr > 0 else 3, dr):
                a = np.arange(-1.5, 1.6, .5); Y, Z = np.meshgrid(p[1] + a, p[2] + a); q = np.stack([np.full(Y.size, MID + side * x), Y.ravel(), Z.ravel()], 1)
                d, _ = F(q); w = np.minimum(d, 5) - .08 * ((q[:, 1] - p[1]) ** 2 + (q[:, 2] - p[2]) ** 2); i = w.argmax(); p = q[i]; line[x] = (p, d[i])
        x = sorted(line); out[n] = (soften(np.array([line[i][0] for i in x]), 2), np.array([line[i][1] for i in x]))
    return out
