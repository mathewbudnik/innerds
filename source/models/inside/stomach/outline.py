"""Step 1: one smooth outer surface from the three shapes of BodyParts3D (stomach FJ2564, esophagus FJ2563, duodenum FJ2573).

The three are closed bags of 1,810, 578 and 1,860 triangles, stuck into each other. Here they are evened out and joined: the notch between
esophagus and dome gets its crease, the outlet its waist, and the duodenum the wide first stretch that the shapes lack. Where the esophagus and the
duodenum run, both come from their middle lines (traced through the shapes) with cross-sections of the sizes in SIZE. Writes tmp/outline.npz:
the distance from the outside on a grid (d, below 0 is inside), and the two middle lines."""
import os, sys
import numpy as np
from scipy import ndimage as nd
from mesh import Box, ROOT, TMP, blur, ease, far, fill, least, mix, noise, run, soft, unit
sys.path.append(f'{ROOT}/tools')
import bp3d

STEP = float(os.environ.get('STEP', 1.0))
SIZE = {  # name: (value in mm, source: see research/inside/stomach/look.md, section 2)
    'esophagus': ((18., 14.), 'BodyParts3D FJ2563, 33 mm of it below the diaphragm; side to side, front to back'),
    'waist': (20.6, 'BodyParts3D FJ2564: 19.9 x 19.3 at its narrowest'),
    'bulb': (32., '1.4 times the pylorus outside in Sobotta fig. 375, by eye; 40 or more on average in Morris 1914, p. 1161'),
    'duodenum': (25., 'BodyParts3D FJ2573: 24 x 20 to 36 x 22'),
    'notch': (2.4, 'by eye: how wide the crease between esophagus and dome is rounded'),
}
S = {k: v for k, (v, _) in SIZE.items()}
# middle lines, traced through the shapes: rings of points at the same distance from the start, over the surface
GULLET = np.array([[4.9, -80.5, 1187], [4.9, -84.5, 1178], [5.0, -88.5, 1168.5], [5.2, -93, 1159.5], [5.8, -98.6, 1151], [6.6, -104, 1143], [9.2, -108.8, 1135.6], [15.5, -112.4, 1130], [24, -115.5, 1126], [33, -118, 1123]])
GUT = np.array([[1.5, -170, 1062], [-3.5, -166, 1063], [-9, -160.6, 1065], [-15, -155.2, 1066], [-19.8, -148.5, 1066.4], [-25, -141, 1066.8], [-30.8, -134, 1067.4], [-36.6, -128, 1067.2], [-42, -123, 1064.6], [-46.4, -119.2, 1060], [-49.4, -117, 1053.6], [-50.8, -116.4, 1046.6], [-51, -116.6, 1040]])


def smooth_line(q, step=.25):
    from scipy.interpolate import CubicSpline
    t = run(q)
    c = CubicSpline(t, q)
    p = c(np.linspace(0, t[-1], 2000))
    s = run(p)
    return np.stack([np.interp(np.arange(0, s[-1], step), s, p[:, k]) for k in range(3)], 1)


def tube(box, line, size):
    """How far each spot is from a tube along a line: size(mm along the line) gives half its width and half its depth. Also where along the line."""
    from scipy.spatial import cKDTree
    p = box.points().reshape(-1, 3)
    d, i = cKDTree(line).query(p, distance_upper_bound=34)
    ok = np.isfinite(d)
    t = unit(np.gradient(line, axis=0))
    e1 = unit(np.array([1., 0, 0]) - t * t[:, :1])                           # across, from side to side
    e2 = np.cross(t, e1)
    s = run(line)
    q, i = p[ok] - line[i[ok]], i[ok]
    a, b, c = np.einsum('ij,ij->i', q, e1[i]), np.einsum('ij,ij->i', q, e2[i]), np.einsum('ij,ij->i', q, t[i])
    w, h = size(s[i])
    k = np.hypot(a / w, b / h)
    g = np.hypot(a / w ** 2, b / h ** 2).clip(1e-6)
    out = np.where(k > 1e-3, k * (k - 1) / g, -np.minimum(w, h))            # near the border this is the distance
    D, A = np.full(len(p), 30, np.float32), np.full(len(p), np.nan, np.float32)
    D[ok], A[ok] = out, s[i]
    ends = np.where((i == 0) | (i == len(line) - 1), np.abs(c), 0)           # beyond its ends there is nothing
    D[ok] = np.maximum(D[ok], np.where(ends > .3, ends, D[ok]))
    return D.reshape(box.n), A.reshape(box.n)


def main():
    box = Box((-78, -206, 1018), (116, -62, 1190), STEP)
    h = box.h
    shape = lambda s: (lambda v, f: fill(box, v * 1000, f))(*bp3d.arrays([s]))
    raw = shape('FJ2564')
    d = far(raw, h)
    d = far(far(d < -6, h) < 6, h)                                           # without the ragged collar: whatever is thinner than 12 mm goes
    d = np.maximum(d, far(raw, h) - 1)                                       # but nothing is added
    s = 3.2
    g = soft(d < 0, s, h)
    d = 2 * g - blur(g, s, h)                                                # rounding off the facets draws a bulging shape in a little: give that back
    d = blur(d, 1.2, h)
    print('stomach alone', round((raw.sum()) * h ** 3 / 1000, 1), 'ml before,', round((d < 0).sum() * h ** 3 / 1000, 1), 'after')

    gullet, gut = smooth_line(GULLET), smooth_line(GUT)
    sg, sd = run(gullet), run(gut)
    at = lambda line, p: run(line)[np.argmin(np.linalg.norm(line - p, axis=1))]
    cardia, ring = at(gullet, np.array([9.2, -108.8, 1135.6])), at(gut, np.array([-15, -155.2, 1066]))
    w, t = S['esophagus']
    wide = lambda x: 1 + .04 * np.exp(-((x - cardia + 40) / 9) ** 2) - .04 * np.exp(-((x - cardia + 24) / 8) ** 2) + .06 * ease(x, cardia - 8, cardia + 4) - .55 * ease(x, cardia + 4, cardia + 24)
    e, along_e = tube(box, gullet, lambda x: (w / 2 * wide(x), t / 2 * wide(x)))
    r0, rb, rd = S['waist'] / 2 - .5, S['bulb'] / 2, S['duodenum'] / 2      # evening out widens the waist by 1 mm
    def girth(x):
        x = x - ring                                                         # mm behind the ring's end
        r = np.interp(x, [-40, -14, -7, 0], [13.0, 11.6, r0 + .25, r0])
        up = r0 + (rb - r0) * np.sin(np.pi / 2 * ease(x, -2, 15) ** .9)
        r = np.where(x > 0, up, r)
        return np.where(x > 24, mix(rb, rd, ease(x, 24, 56)), r)
    u, along_d = tube(box, gut, lambda x: (girth(x), girth(x) * mix(1, .93, ease(x, ring + 8, ring + 30))))
    X, Y, Z = box.grid()
    # the esophagus runs on smoothly into the lesser curve (body's right), but meets the dome (body's left) in a crease
    p = box.points()
    i = np.argmin(np.abs(sg - cardia))
    way = unit(np.gradient(gullet, axis=0))[i]
    left = unit(np.array([1., 0, 0]) - way * way[0])
    side = (p - gullet[i]) @ left
    k = mix(16., S['notch'], ease(side, -7, 5))
    d = least(d, e, k.astype(np.float32))
    d = least(d + 5 * ease(np.nan_to_num(along_d, nan=-99), ring - 20, ring - 7).astype(np.float32), u, 7.)      # at the waist the tube alone counts
    # nothing in life is as even as a balloon: shallow dents, by rule
    dents = .55 * noise(p, 26, 3) + .26 * noise(p, 12, 4)
    d = d + .8 * dents.astype(np.float32)
    d = blur(d.astype(np.float32), .55, h)
    np.savez(f'{TMP}/outline.npz', d=d.astype(np.float32), lo=box.lo, h=h, n=box.n, gullet=gullet, gut=gut, cardia=cardia, ring=ring)
    print('joined', round((d < 0).sum() * h ** 3 / 1000, 1), 'ml, with the two tubes; cardia at', cardia, 'of', sg[-1].round(1), 'ring at', ring, 'of', sd[-1].round(1))


if __name__ == '__main__':
    main()
