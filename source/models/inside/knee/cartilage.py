"""Step 3: the cartilage on femur, tibia and patella, each a sheet of its true thickness by place (look.md, section 2), thinning to its rim.
Writes tmp/cartilage.npz (surfaces) and tmp/joint.npz (the distances to bone and cartilage together, which the next steps keep clear of)."""
import numpy as np
from scipy.spatial import cKDTree
from bones import H, JOINT, RAISE, THICK, most, nearest, surface
from mesh import TMP, Box, blur, carve, distance_over, ease, edges, even_out, far, fill, loops, mix, normals, unit, used
import sys; sys.path.append(TMP + "/../..")
from shapes import layer  # noqa: E402

curve = lambda x, xs, ys: np.interp(x, xs, ys)
SHIELD = [-106, -102, -98, -93, -88, -82, -76, -70, -64, -58, -53, -48], [380, 398, 411, 417, 417.5, 416, 413.5, 411, 407.5, 401, 391, 376]      # its upper edge: height by eye


def sheet(box, d, v, f, w, full, wide, sink=.12, limit=None):
    """Cartilage on a bone: where w > 0, `full` mm thick, thinning toward its rim over `wide` mm."""
    v, f, w, (full,) = carve(v, f, w, [full])
    mine = w[f].sum(1) > 0
    g, p, full = used(f[mine], v, full)
    rim = np.concatenate(loops(g))
    in_ = distance_over(p, g, rim)
    T = mix(THICK['rim'] * .6, full, 1 - (1 - np.clip(in_ / wide, 0, 1)) ** 2.2)
    n = unit(box.slope(d, p, .8))
    n = unit(even_out(g, n, 6))
    if limit is not None:
        T = limit(p, n, T)
    T = even_out(g, T, 6 if limit is None else 30)
    b = layer(g, p + n * T[:, None], p - n * sink, thick=T, rim=in_)
    return b, p, T, in_


def under(side, x, y, inset=.2):
    """mm inside the outline of a meniscus with its gap closed."""
    import menisci
    path = menisci.rim(side)
    q = np.stack([x, y], 1)
    (ax, ay), (bx, by) = path.T[:, :, None], np.roll(path, -1, 0).T[:, :, None]
    inside = (((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / np.where(by == ay, 1, by - ay) + ax)).sum(0) % 2
    p = np.concatenate([path + (np.roll(path, -1, 0) - path) * t for t in np.arange(0, 1, .2)])
    return cKDTree(p).query(q)[0] * np.where(inside, 1, -1) - inset


def main():
    Z = np.load(f'{TMP}/bones.npz')
    R = np.load(f'{TMP}/raw.npz')
    out = {}
    pb = Box(Z['plo'], Z['phi'], H)

    # ---- femur: its outline from the patches that the Human Reference Atlas marks as joint surface
    d = Z['femur'].astype(np.float32)
    v, f = surface(JOINT, d[:, :, :300])
    f = f[(v[f][:, :, 2] < 426).all(1)]
    f, v = used(f, v)
    joint = ('articular_cartilage', 'condyle_of', 'patellar_surface', 'right_femur')
    names = [k[:-2] for k in R.files if k.startswith('h:') and k.endswith('|v') and any(n in k for n in joint)]
    rest = [k[:-2] for k in R.files if k.startswith('h:') and k.endswith('|v') and not any(n in k for n in joint) and not any(n in k for n in ('tibia', 'fibula', 'meniscus', 'patella'))]
    from base import on
    pts, bare = (cKDTree(np.concatenate([on(R[n + '|v'] + [0, 0, RAISE], R[n + '|f'], 200000 if 'femur_R' in n else 6000)[0] for n in l])) for l in (names, rest))
    w = bare.query(v, workers=3)[0] - pts.query(v, workers=3)[0]
    n = unit(JOINT.slope(d, v, .8))
    w = w + 2.6 * ease(-v[:, 0], 92, 104) * ease(v[:, 1], -96, -84)              # our lateral condyle is broader behind than that of the atlas
    w = even_out(f, w.clip(-3, 3), 420)
    x, z = v[:, 0], v[:, 2]                                                 # in front it climbs as a rounded shield, higher on the lateral side (Gray, figure 347)
    shield = curve(x, *SHIELD) - z
    w = even_out(f, mix(w, (shield * .8).clip(-3, 3), ease(z, 378, 392) * ease(-n[:, 1], 0, .5)), 90)
    full = curve(n[:, 1], [-1, -.4, .1, .8, 1], [THICK['groove'], 2.1, THICK['bearing'], THICK['behind'], THICK['behind']])
    b, p, T, in_ = sheet(JOINT, d, v, f, w, full, 7.)
    out['femoral-cartilage'] = b
    k = nearest(JOINT, d, 6, cKDTree(p), T, 0)
    away = nearest(JOINT, d, 6, cKDTree(v), np.where(w > 0, 1., 0.), 0)
    dfc = np.minimum(d, d - blur(k * away, .5, H))
    print('femur', T.max().round(2), T.mean().round(2))

    # ---- tibia: two fields
    d = Z['tibia'].astype(np.float32)
    lo = int((340 - JOINT.lo[2]) / H)
    sub = Box(JOINT.lo + [0, 0, 340 - JOINT.lo[2]], (-20, -35, 380), H)
    d = d[:, :, lo:lo + sub.n[2]]
    v, f = surface(sub, d)
    x, y, z = v.T
    plan = blur(far((d[:, :, int((352 - 340) / H):int((364 - 340) / H)] < 0).any(2), H), 1.5, H)
    edge = JOINT.at(np.repeat(plan[:, :, None], 2, 2), np.stack([x, y, 0 * z + JOINT.lo[2]], 1))
    top = JOINT.at(d, np.stack([x, y, z + 1], 1) - [0, 0, 340 - JOINT.lo[2]])
    up = unit(sub.slope(d, v, .8))[:, 2]
    dt = d
    for side, ridge, sign in (('medial', -63.5, 1), ('lateral', -78.5, -1)):
        bend = .012 * (y + 82) ** 2                                         # the fields are oval: their inner border curves away in front and behind
        w = -most(most(edge + 1.6, (ridge - x) * sign + bend, 9.), 9 * (.55 - up), 3.)
        w = np.where(z > 355, w, -9)
        w = -most(-w, -under(side, x, y), 4.)                                # and end under the outer edge of the meniscus (Gray, figure 349)
        w = even_out(f, w.clip(-6, 6), 40)
        full = curve(y, [-102, -80, -60], THICK['tibia'])
        b, p, T, in_ = sheet(sub, d, v, f, w, full, 6.)
        out[f'{side}-tibial-cartilage'] = b
        k = nearest(sub, d, 6, cKDTree(p), T, 0)
        away = nearest(sub, d, 6, cKDTree(v), np.where(w > 0, 1., 0.), 0)
        dt = np.minimum(dt, d - blur(k * away, .5, H))
        print(side, T.max().round(2), T.mean().round(2), 'wide', np.ptp(p, axis=0).round(1), 'rests on the femur with', JOINT.at(dfc, p + [0, 0, 1] * T[:, None]).min().round(2))
    dtc = Z['tibia'].astype(np.float32)
    dtc[:, :, lo:lo + sub.n[2]] = np.minimum(dtc[:, :, lo:lo + sub.n[2]], dt)

    # ---- patella: an oval of 41 x 32
    d = Z['patella'].astype(np.float32)
    v, f = surface(pb, d)
    n = unit(pb.slope(d, v, .8))
    x, y, z = v.T
    mx, top = (x.max() + x.min()) / 2, z.max()
    a, b_ = (x - mx) / 20.5, (z - (top - 3.5 - 16)) / 16
    w = 10 * (1 - (abs(a) ** 2.5 + abs(b_) ** 2.5) ** (1 / 2.5))
    w = even_out(f, np.where(n[:, 1] > .15, w, -4).clip(-5, 5), 30)
    across = curve(x - mx, [-20, -11, -1, 3.5, 7, 12, 20], [2.0, 2.6, 4.2, 5.0, 4.3, 2.6, 2.0])
    def limit(p, n, T):
        for _ in range(25):                                                 # no further than the cartilage of the femur
            T = np.minimum(T, np.maximum(T - .5 * np.maximum(.35 - JOINT.at(dfc, p + n * T[:, None]), 0), .4))
        return T
    b, p, T, in_ = sheet(pb, d, v, f, w, across, 5., limit=limit)
    out['patellar-cartilage'] = b
    print('patella', 'thickest', T.max().round(2), 'mean', T.mean().round(2), 'oval', np.ptp(p, axis=0).round(1), 'to the femoral cartilage', JOINT.at(dfc, p + n[:1] * 0 + (b['v'][:len(p)] - p)).min().round(2))
    k = nearest(pb, d, 8, cKDTree(p), T, 0)
    away = nearest(pb, d, 8, cKDTree(v), np.where(w > 0, 1., 0.), 0)
    dpc = np.minimum(d, d - blur(k * away, .5, H))
    np.savez(f'{TMP}/joint.npz', femur=dfc.astype(np.float16), tibia=dtc.astype(np.float16), patella=dpc.astype(np.float16))
    np.savez(f'{TMP}/cartilage.npz', **{f'{k}|{a}': x for k, b in out.items() for a, x in b.items()})


if __name__ == '__main__':
    main()
