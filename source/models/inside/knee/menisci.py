"""Step 4: the two menisci. Each is a wedge swept along a curve seen from above (its middle line and width at each place, set so that outline, width
and horns come out as in look.md, sections 2 and 4); above and below it takes the shape of the cartilage it lies against. Adds to tmp/soft.npz."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from mesh import TMP, Box, blur, unit
import sys
sys.path.append(TMP + '/../..')
from shapes import smooth_path  # noqa: E402

TENDON = [(-108.2, -77.4, 377.5), (-106.7, -73.0, 373.8), (-104.2, -68.4, 370.0), (-100.4, -63.8, 365.5)]      # the tendon of popliteus where it lies against the lateral meniscus
BOX = Box((-116, -114, 350), (-28, -50, 390), .4)
# seen from above: x, y of the middle line, full width there; from the front horn round to the back horn
LINE = {'medial': [(-65.5, -103.0, 5.0), (-60, -102.3, 7.2), (-53.5, -99.6, 8.7), (-46.5, -94, 8.6), (-42.3, -87, 8.4), (-41.0, -79, 8.4), (-42.2, -71.5, 9.6), (-46.8, -65.8, 12.0), (-53.5, -64.4, 13.0), (-60.5, -66.4, 10.0), (-66.2, -70.2, 5.5)],
        'lateral': [(-77.0, -90.8, 5.0), (-81.5, -93.0, 7.5), (-87.5, -93.4, 9.6), (-94.8, -90.6, 10.2), (-100.0, -84.5, 10.2), (-101.2, -77.5, 10.2), (-97.9, -71.0, 10.3), (-92, -67.8, 10.3), (-86, -67.2, 10.0), (-80.5, -68.6, 7.5), (-75.8, -71.4, 5.0)]}
HIGH = {'medial': ((0, .25, .55, .8, 1), (2.6, 4.9, 5.4, 7.2, 2.6)), 'lateral': ((0, .15, .5, .85, 1), (2.6, 5.0, 5.7, 5.7, 2.6))}     # at the outer rim


def rim(side):
    """The outer edge seen from above, from horn to horn; closed, it goes round the whole field."""
    path = smooth_path(np.array(LINE[side]), 300)
    way = unit(np.gradient(path[:, :2], axis=0))
    outer = np.stack([way[:, 1], -way[:, 0]], 1) * (1 if side == 'medial' else -1)
    return path[:, :2] + outer * path[:, 2:] / 2


def plan(side, x, y):
    """Seen from above, at places x, y: mm outside the outline, how far along the curve (0 to 1), how far across (0 at the outer rim, 1 at the inner edge), how thick the wedge may be there."""
    path = smooth_path(np.array(LINE[side]), 600)
    c, wide, way = path[:, :2], path[:, 2], unit(np.gradient(path[:, :2], axis=0))
    outer = np.stack([way[:, 1], -way[:, 0]], 1) * (1 if side == 'medial' else -1)          # away from the middle of the C
    q = np.stack([x, y], -1)
    far_, i = cKDTree(c).query(q)
    off, s = ((q - c[i]) * outer[i]).sum(-1), i / 599
    root = np.interp(s, [0, .06, .94, 1], [1, 0, 0, 1])
    high = np.interp(s, *HIGH[side])
    cap = np.minimum(.35 + (off + wide[i] / 2).clip(0) * (high - .35) / (wide[i] * .82), high) * (1 - root) + root * 2.6
    return far_ - wide[i] / 2, s, .5 - off / wide[i], cap


def main():
    from bones import JOINT, most, over, surface
    J = np.load(f'{TMP}/joint.npz')
    x, y, z = BOX.grid()
    df, dt = (over(J[k], BOX) for k in ('femur', 'tibia'))
    solid = dt < 0                                                           # how high the tibia with its cartilage stands at each place, carried on outward past its edge
    top = np.where(solid.any(2), z.ravel()[solid.shape[2] - 1 - solid[:, :, ::-1].argmax(2)], 0)
    good = nd.binary_erosion(top > 355, iterations=6)
    near = nd.distance_transform_edt(~good, return_distances=False, return_indices=True)
    base = blur(top[tuple(near)].astype(np.float32), 1.2, BOX.h)[:, :, None]
    out = {}
    for side in LINE:
        gx, gy = np.broadcast_arrays(x[:, :, 0], y[:, :, 0])
        edge, _, _, cap = (blur(a.astype(np.float32), .4, BOX.h)[:, :, None] for a in plan(side, gx, gy))
        d = most(most(.14 - df, .08 - dt, .25), most(z - base - cap, base - .5 - z, .4), .7)
        d = most(d, edge, .9)
        if side == 'lateral':                                                # a shallow groove for the tendon of popliteus in the outer rim
            t = cKDTree(smooth_path(np.array(TENDON), 200)).query(BOX.points().reshape(-1, 3), workers=3)[0].reshape(BOX.n)
            d = most(d, 2.7 - t, .8)
        d = blur(d.astype(np.float32), .3, BOX.h)
        v, f = surface(BOX, d, 5)
        _, s, share, _ = plan(side, v[:, 0], v[:, 1])
        n = unit(BOX.slope(d, v, .5))
        c = smooth_path(np.array(LINE[side]), 600)[:, :2]
        w = np.concatenate([unit(np.gradient(c, axis=0))[np.rint(s * 599).astype(int)], 0 * s[:, None]], 1)
        out |= {f'{side}-meniscus|v': v, f'{side}-meniscus|f': f, f'{side}-meniscus|share': share, f'{side}-meniscus|s': s, f'{side}-meniscus|way': unit(w - n * (w * n).sum(1)[:, None]), f'{side}|block': d.astype(np.float16)}
        i, j = (np.array(a) for a in ((v[abs(s - .5) < .04]), share[abs(s - .5) < .04]))
        print(side, 'meniscus: outline', np.ptp(v, axis=0).round(1), 'body wide', (np.interp(.5, np.linspace(0, 1, len(LINE[side])), np.array(LINE[side])[:, 2]) * np.ptp(j)).round(1), 'high at the rim', np.ptp(i[j < .2][:, 2]).round(1), 'at the back horn', np.ptp(v[(abs(s - .8) < .03) & (share < .2)][:, 2]).round(1), 'into femur', round(float(-JOINT.at(J['femur'].astype(np.float32), v).min()), 2), 'into tibia', round(float(-JOINT.at(J['tibia'].astype(np.float32), v).min()), 2))
    np.savez(f'{TMP}/menisci.npz', **out)


if __name__ == '__main__':
    main()
