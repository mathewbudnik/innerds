"""Step 6: what wraps the joint: fibrous membrane, synovial membrane with its pouch, patellar retinacula, tibial collateral and oblique popliteal
ligament, and the infrapatellar fat pad that fills the space between them. The membranes are laid over two hulls: the tight one is the joint
(bones, cartilage, menisci) with its hollows bridged, the wide one takes in the patella and its strap as well. Writes tmp/sheets.npz."""
import numpy as np
from bones import H, JOINT, most, surface
from cartilage import curve
from ligaments import Things, at, band, drape, even, foot, rounded, skin
from mesh import TMP, Box, blur, carve, distance_over, ease, even_out, far, fill, flip, least, loops, mix, nets, noise, normals, run, slope_at_points, streaks, triangles, unit, used
import sys
sys.path.append(TMP + '/../..')
from shapes import layer, smooth_path  # noqa: E402

MID = np.array([-72.5, -80.])                                               # the upright axis of the joint
THICK = {'fibrous': 1.5, 'synovial': .3, 'retinacula': 1.0}                  # the first two: a choice, no usable source (look.md, section 2); the third by eye
turn_of = lambda p: np.degrees(np.arctan2(p[..., 0] - MID[0], -(p[..., 1] - MID[1])))     # 0 in front, 90 medial, 180 behind, -90 lateral


def closed(inside, r):
    """Distance to a shape whose hollows narrower than about 2 r are filled, on a block of 1 mm."""
    m = int(r) + 6                                                           # room around the block, or the hull ends at its walls
    grown = far(np.pad(inside, m), 1.) < r
    return blur((far(grown, 1.) + r)[m:-m, m:-m, m:-m], 1.3, 1.)



def surface_points(block, right, low, high):
    v, _ = nets(*block)
    return v[(v[:, 0] > right) & (v[:, 2] > low) & (v[:, 2] < high)]


def deep(p):
    """mm inside the outline of the deep part of the tibial collateral ligament, about 22 wide (research/inside/knee.json)."""
    return np.where(p[:, 0] > -55, 11 * (1 - ((abs(p[:, 1] + 76.5 + .1 * (p[:, 2] - 372)) / 11) ** 4 + (abs(p[:, 2] - 373.5) / 16.5) ** 4) ** .25), -9)


def hull(box, d, level):
    v, q = nets(box, d - level)
    f = flip(v, triangles(v, q))
    for _ in range(10):
        v = even_out(f, v, 1)
        n = box.slope(d, v, 1.)
        v = v - n * ((box.at(d, v) - level) / (np.linalg.norm(n, axis=1).clip(.4) ** 2))[:, None]
    return v, f


def main():
    T = Things()
    L = np.load(f'{TMP}/ligaments.npz')
    out = {}
    C = Box(JOINT.lo - [12, 8, 0], JOINT.lo + JOINT.h * (np.array(JOINT.n) - 1) + [8, 12, 0], 1.)
    x, y, z = C.grid()
    P = C.points().reshape(-1, 3)
    ask = lambda names: T.d(P, names).reshape(C.n)
    femur, bone = ask(['femur']), ask(['femur bone'])
    tight = np.minimum(np.minimum(femur, ask(['tibia'])), ask(['medial-meniscus', 'lateral-meniscus'])) < 0
    tall = np.where(x < -80, 37, mix(37, 19, ease(x, -82, -60)))
    pouch = most(bone - 3.6, 20 * (np.sqrt(((x + 79) / 25) ** 2 + ((z - 399).clip(0) / tall) ** 2 + ((399 - z).clip(0) / 20) ** 2) - 1), 3.) < 0
    pouch &= (y < -88)
    tight |= pouch
    strap = np.zeros(C.n, bool)
    for k in ('patellar-ligament', 'quadriceps-tendon'):
        strap |= fill(C, L[k + '|v'], L[k + '|f'])
    patella = ask(['patella'])
    d1 = closed(tight, 9.)
    inside = np.zeros(C.n, bool)                                             # both cruciate ligaments and what goes with them lie inside the capsule
    for k in ('anterior-cruciate', 'posterior-cruciate', 'meniscofemoral-ligament'):
        inside |= fill(C, L[k + '|v'], L[k + '|f'])
    T.b['cross'] = (C, far(inside, 1.))
    inside = far(inside, 1.) < .6
    belly = 7.5 * np.sqrt((1 - ((x + 78) / 38) ** 2 - ((z - 370) / 23) ** 2).clip(0))      # the fat pad fills the joint out at both sides of the patellar ligament
    under_it = (belly > 0) & (d1 < belly) & (y < -94)
    under_it |= fill(C, L['popliteus-tendon|v'], L['popliteus-tendon|f']) & (z > 366)      # and so does the tendon of popliteus, until it leaves through its gap
    d2 = np.minimum(closed(tight | strap | inside | under_it | (patella < 0), 23.), d1 + .1)
    d2 = blur(d2, 1., 1.)
    np.savez(f'{TMP}/hulls.npz', lo=C.lo, hi=C.lo + C.h * (np.array(C.n) - 1), d1=d1.astype(np.float16), d2=d2.astype(np.float16))
    T.b['strap'] = (C, far(strap, 1.))
    T.b['tight'], T.b['wide'] = (C, d1), (C, d2)
    from scipy.spatial import cKDTree
    popliteus = cKDTree(L['popliteus-tendon|v'])

    top = lambda a: curve(a, [-180, -150, -120, -90, -55, -30, 30, 55, 90, 120, 150, 180], [402, 409, 407, 400, 407, 412, 410, 404, 393, 407, 411, 402])
    low = lambda a: curve(a, [-180, -140, -90, -45, -20, 20, 45, 90, 140, 180], [349, 354, 358, 354, 351, 351, 354, 358, 354, 349])
    half = lambda z: curve(z, [336, 352, 366, 382, 392, 405, 418, 428, 445, 475], [12.5, 13.5, 14.5, 16.8, 19.5, 22.2, 21, 19.5, 15, 8])      # half the width of the strap in front
    side = lambda p: (abs(p[:, 0] + 79.5 + .25 * (372 - p[:, 2]).clip(0, 50) * .3) - half(p[:, 2]))      # mm outside the strap

    def sheet(name, d, level, thick, w, ways, seat=None, wide=6., extra=None):
        """A sheet `thick` mm thick over a hull, where w > 0."""
        v, f = hull(C, d, level)
        w = even_out(f, w(v).clip(-8, 8), 30)
        v, f, w, _ = carve(v, f, w)
        f, v = used(f[w[f].sum(1) > 0], v)
        edge = np.concatenate(loops(f))
        in_ = distance_over(v, f, edge)
        n = unit(even_out(f, unit(C.slope(d, v, 1.)), 4))
        half = thick / 2 * (.12 + .88 * ease(in_, 0, wide * .6))
        v = v + (even_out(f, v, 2) - v) * ease(in_, 0, 4)[:, None]
        if seat:                                                             # toward its edge it comes down onto what it grows from, thinning out
            t = 1 - ease(in_, wide * .3, wide * 1.8)
            s, hit = np.zeros(len(v)), np.zeros(len(v), bool)
            for k in np.arange(0, 8.6, .15):
                hit |= T.d(v - n * k, seat) < .2 + half
                s = np.where(hit, s, k)
            s = even_out(f, np.where(hit, s, 1.5), 3) * t
            v = v - n * s[:, None]
            v = v + (even_out(f, v, 5) - v) * ease(in_, 0, 2)[:, None]
            for ring in loops(f):                                            # and its edge runs calmly
                p = v[ring]
                for _ in range(40):
                    p = p / 2 + (np.roll(p, 1, 0) + np.roll(p, -1, 0)) / 4
                v[ring] = p
            v = v + (even_out(f, v, 3) - v) * (1 - ease(in_, 0, 3))[:, None] * (in_ > .05)[:, None]
            n = unit(even_out(f, normals(v, f), 3))
            deep_in = .5 * (1 - ease(in_, 0, 2.2)) * ease(v[:, 2], 340, 348) * (1 - ease(v[:, 2], 408, 414))
            v = v - n * deep_in[:, None]                                     # and grows into it, without a step
        h = half
        if extra is not None:
            h = h + extra(v, f, n) * ease(in_, .5, 5)
        n = normals(v, f)
        n = n * np.sign((n * C.slope(d, v, 1.)).sum(1))[:, None]
        front, back = v + n * h[:, None], v - n * half[:, None]
        way = ways(v)
        way = unit(way - n * (way * n).sum(1)[:, None])
        b = layer(f, front, back, way=way, edge=in_)
        out.update({f'{name}|{k}': x for k, x in b.items()})
        out[f'{name}|mid'] = v
        return v, f, n

    def fan(p):
        """How far the strands of the retinacula lean: they spread from the side of the quadriceps tendon backward and downward (mm around for each mm down)."""
        a = turn_of(p)
        return np.sign(a) * ((abs(a) - 16) * .82).clip(0) / np.hypot((432 - p[:, 2]).clip(0), 26)

    # ---- fibrous membrane: broad crossing bundles
    def w_fibrous(p):
        a = turn_of(p)
        w = np.minimum(top(a) - p[:, 2], p[:, 2] - low(a))
        front = np.where((abs(a) < 75), side(p) - 6, 9)
        pit = popliteus.query(p)[0] - 1.8 + np.where(p[:, 2] > 372, 9, 0)    # where the popliteus tendon leaves the joint
        w = least(w, front, 20.)                                             # the window in front has round lower corners
        return np.minimum(np.minimum(w, pit), 2.2 - deep(p))

    def ways(p):
        a = np.radians(turn_of(p))
        behind = ease(abs(turn_of(p)), 110, 150)
        around = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        lean = np.where(turn_of(p) > 0, .55, -.35) * (1 - behind) + 1.15 * behind      # behind they run up and sideways, with the oblique popliteal ligament
        way = np.arctan(lean)                                                # in front they take over the run of the retinacula little by little
        way = mix(np.arctan(fan(p)) * -1, way, ease(abs(turn_of(p)), 62, 100))
        return unit(around * np.sin(way)[:, None] + np.array([0, 0, 1.]) * np.cos(way)[:, None])

    def bundles(v, f, n):
        way = ways(v)
        return .20 * streaks(v, f, way, 1.1, 14, 3).clip(-1.5, 1.5) + .10 * streaks(v, f, way * [1, 1, -1], 1.6, 16, 4).clip(-1.5, 1.5)
    sheet('fibrous-capsule', d2, 1.45, THICK['fibrous'], w_fibrous, ways, ['femur', 'tibia', 'cross', 'strap', 'patella', 'medial-meniscus', 'lateral-meniscus'], extra=bundles)

    # ---- retinacula: from the sides of quadriceps tendon, patella and patellar ligament back to the collateral ligaments and down to the tibia on both sides of
    # its tuberosity (Gray 1918, page 340). One smooth surface over all that lies there; toward every edge it sinks below it, so that no step shows
    U = np.minimum(np.minimum(T.d(P, ['femur bone', 'tibia bone', 'patella']), T.d(P, ['strap'])).reshape(C.n), d2) < 0
    U = closed(U | fill(C, out['fibrous-capsule|v'], out['fibrous-capsule|f']), 9.)

    def w_ret(p):
        """mm in from the free edge, from the edge on the strap, from the edge on the bones alone, and from the back edge alone."""
        a = turn_of(p)
        m, a = a > 0, abs(a)
        back = np.where(m, curve(p[:, 2], [318, 345, 372, 400, 430], [64, 70, 77, 77, 72]), curve(p[:, 2], [318, 345, 372, 400, 430], [60, 76, 87, 86, 74])) - a
        roof = np.where(m, curve(a, [0, 12, 20, 30, 45, 62, 90], [444, 440, 430, 421, 412, 406, 402]), curve(a, [0, 12, 20, 30, 45, 62, 90], [444, 440, 431, 423, 416, 411, 406])) - p[:, 2]
        aside = abs(p[:, 0] + 83.5)                                          # its foot goes on in the curve of the foot of the ligament
        foot_ = p[:, 2] - np.where(m, curve(aside, [0, 7, 11, 16, 23, 32, 45], [328, 328.5, 329.5, 331.5, 335.5, 341.5, 348]), curve(aside, [0, 7, 11, 16, 23, 32, 45], [331, 331, 330.5, 331, 334.5, 341, 348]))
        bony = least(roof * .9, foot_ * np.where(m, 1.2, 1.7), 12.)
        free = least(back * .85, bony, 12.)
        return np.where((a < 95) & (p[:, 1] < -70), free, -8), side(p) + curve(p[:, 2], [318, 330, 342, 372, 392, 418, 445], [4.5, 3.5, 3.0, 3.5, 8, 7, 5]), bony, back * .85

    def ways_ret(p):
        a = np.radians(turn_of(p))
        return unit(np.stack([np.cos(a), np.sin(a), 0 * a], 1) * fan(p)[:, None] - np.array([0, 0, 1.]))
    pts = C.points().reshape(-1, 3)
    free, in_front, bony, behind = (blur(k.clip(-14, 30).reshape(C.n), 1., 1.) for k in w_ret(pts))
    level = lambda free, front: -.35 + 1.35 * ease(free, 0, 13) * ease(front, 0, 6.5) - .6 * (1 - ease(front, 0, 6.5))      # how far its outer face stands above what lies under it
    beside = 1.3 * (1 - ease(in_front, 5, 12)) * ease(z, 340, 362) * (1 - ease(z, 374, 386))      # beside the patellar ligament it lies lower, so that the edge of the ligament stands out as a gentle roll
    in_front = in_front + 4 * (1 - ease(z, 324, 352)) * ease(in_front, -1, 1)      # on the tibia it covers the bone right up to the ligament
    T.b['wings'] = (C, (U - level(free, in_front) + beside).astype(np.float32))
    v, f = hull(C, T.b['wings'][1], 0)
    w = least(C.at(free, v), C.at(in_front, v), .01 + 16 * ease(v[:, 2], 405, 428))      # its upper end is round, not a spike
    w = np.minimum(w, 3 * (T.d(v, ['tibia bone']) + .9))                     # no more of it hides in the bone than it needs, or it hangs from the strap in tags
    v, f, w, _ = carve(v, f, w)
    f, v = used(f[w[f].sum(1) > 0], v)
    v = even_out(f, v, 3, keep=np.isin(np.arange(len(v)), np.concatenate(loops(f))))
    in_ = distance_over(v, f, np.concatenate(loops(f)))
    n = normals(v, f)
    n *= np.sign((n * C.slope(U, v, 1.)).sum(1))[:, None]
    t = ((level(C.at(free, v), C.at(in_front, v)) + .35) / 1.35).clip(0)
    way = ways_ret(v)
    way = unit(way - n * (way * n).sum(1)[:, None])
    v = v + n * (t * (.13 * streaks(v, f, way, .8, 12, 5).clip(-1.5, 1.5) + .05 * streaks(v, f, np.cross(way, n), .9, 9, 6).clip(-1.5, 1.5)))[:, None]
    b = layer(f, v, v - n * mix(.12, THICK['retinacula'], t)[:, None], way=way, edge=in_, gray=ease(C.at(behind, v), 1, 24), bone=(1 - ease(C.at(bony, v), 1, 9)) * (1 - ease(v[:, 2], 350, 370)), strap=1 - ease(C.at(in_front, v), 1, 14))
    out.update({f'patellar-retinacula|{k}': x for k, x in b.items()})

    # ---- synovial membrane, with the pouch above the patella: it fills the space between the femur and the back of the quadriceps tendon, comes down in front
    # to the edge of the patella and reaches sideways to the inner face of the retinacula, so that the joint is closed from above
    peak = curve(x, [-112, -105, -99, -92, -85, -77, -69, -61, -55, -49, -44], [396, 414, 426, 433, 435.5, 434.5, 431, 426, 420, 409, 396])
    bag = most(most(z - peak, 404. - z, 5.), most(d2 + 1.2, .7 - T.b['strap'][1], 2.), 4.)
    bag = blur(np.where(y < -88, bag, 9.), 1., 1.)
    T.b['bag'] = (C, bag)
    dome = blur(np.minimum(mix(d1, femur + .7, ease(z, 406, 414) * (1 - ease(y, -96, -88))), bag), .8, 1.)      # its back edge runs into the femur
    dome = np.maximum(dome, T.b['wings'][1] + 1.)                            # and it stays under the retinacula

    def w_synovial(p):
        a = turn_of(p)
        t = curve(a, [-180, -150, -120, -100, -90, -70, -50, 50, 70, 90, 120, 150, 180], [400, 407, 404, 398, 398, 402, 407, 402, 396, 391, 404, 408, 400])
        w = np.minimum(np.maximum(np.where(p[:, 1] < -88, np.minimum(t, 405.), t) - p[:, 2], 2.8 - T.d(p, ['bag'])), p[:, 2] - curve(a, [-180, -90, -40, 40, 90, 180], [361, 363, 362.5, 362.5, 362, 361]))
        w = np.minimum(w, T.d(p, ['patella']) + mix(-1.2 + .9 * noise(p, 7, 5), .4, ease(p[:, 2], 402, 410)))      # an uneven edge round the patella; above, it grows to it
        w = np.minimum(w, np.where(p[:, 1] > -70, np.hypot((p[:, 0] + 69) / 9.5, (p[:, 2] - 364) / 24) * 9.5 - 9.5, 9))     # open behind the cruciate ligaments, which lie outside the synovial space
        w = np.minimum(w, T.d(p, ['cross']) - .6)                            # it folds round the cruciate ligaments and leaves them outside
        w = np.minimum(w, np.where(deep(p) > -1, abs(p[:, 2] - 373.5) - 4.2, 9))
        return np.minimum(w, popliteus.query(p)[0] - 1.2)
    sheet('synovial-membrane', dome, .4, THICK['synovial'], w_synovial, lambda p: np.tile([0, 0, 1.], (len(p), 1)), wide=1.)

    # ---- fat pad
    F = Box((-120, -140, 334), (-28, -80, 424), .5)
    p = F.points().reshape(-1, 3)
    X, Y, Z = p.T
    d = most(2.35 - T.d(p, ['tight']) - 1.5, T.d(p, ['wide']) + .2, 1.5)
    keep_off = most(most(.35 - T.d(p, ['strap']), .9 - T.d(p, ['patella']), .8), most(.3 - T.d(p, ['tibia', 'femur']), .3 - T.d(p, ['medial-meniscus', 'lateral-meniscus']), .8), .8)
    tl = cKDTree(L['transverse-ligament|v']).query(p)[0]
    d = most(most(d, keep_off, .8), .5 - tl, .5)
    a = turn_of(p)
    roof = np.where(X > -79, curve(X, [-79, -66, -58, -50, -42, -36], [386, 391, 406, 406, 391, 378]), curve(X, [-114, -104, -96, -88, -79], [376, 386, 394, 392, 386]))
    d = most(d, (Z - roof) * .8, 4.)
    d = most(d, (345 - Z) + np.where(X < -80, .045, .012) * (X + 80) ** 2 * (1 - ease(Z, 356, 374)), 6.)      # rounded off below, where the bursa and the tuberosity lie
    d = most(d, (abs(a) - 72) * .8, 4.)
    g = L['patellar-ligament|grid'].mean(1)                                  # and it stays behind the patellar ligament
    o = np.argsort(g[:, 2])
    d = most(d, np.interp(Z, g[o, 2], g[o, 1]) + 1.5 + .05 * (X + 79) ** 2 / 10 - Y, 3.)
    skins = cKDTree(np.concatenate([out['fibrous-capsule|v'], out['patellar-retinacula|v'], out['synovial-membrane|v']]))
    d = most(most(d, .8 - T.d(p, ['bag']), .5), T.d(p, ['wings']) + 1.2, .5)
    d = most(d, .75 - skins.query(p, workers=3, distance_upper_bound=4)[0].clip(0, 4), .5)
    d = blur(d.reshape(F.n).astype(np.float32), .8, .5)
    rng = np.random.default_rng(4)                                           # lobules 2 to 3 mm across, a little uneven
    g = np.stack(np.meshgrid(*[np.arange(-75, 75, 3.1)] * 3, indexing='ij'), -1).reshape(-1, 3) @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + [-74, -110, 379]
    near = cKDTree(g + rng.uniform(-1.35, 1.35, g.shape)).query(p)[0].reshape(F.n)
    d = d + (.62 * (near / 1.8) ** 2 - .62 + .7 * noise(p, 8, 1).reshape(F.n)).astype(np.float32)
    d = blur(d, .42, .5)
    d = np.maximum(d, blur(far(far(d < 0, .5) < -2.4, .5) - 2.4, .4, .5)).astype(np.float32)      # no wisps thinner than about 3 mm
    v, f = surface(F, d, 3)
    # only its largest piece
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lab = connected_components(coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v), len(v))))[1]
    f, v = used(f[lab[f[:, 0]] == np.bincount(lab).argmax()], v)
    out['fat-pad|v'], out['fat-pad|f'] = v, f
    vol = np.einsum('ij,ij->', v[f[:, 0]] - v.mean(0), np.cross(v[f[:, 1]] - v.mean(0), v[f[:, 2]] - v.mean(0))) / 6000
    print('fat pad', round(float(vol), 1), 'ml', np.ptp(v, axis=0).round(1))
    # ---- tibial collateral ligament: a long band over the capsule, a short deep one that is part of it
    fv = surface_points(T.b['femur bone'], -45, 385, 412)
    tip = fv[fv[:, 0].argmax()]
    print('medial epicondyle', tip.round(1))
    def lie(y, z, level, names):
        """Comes from the medial side at this height and stops above what lies there."""
        p = np.array([-5., y, z])
        for _ in range(400):
            over_capsule = T.d(p[None], ['wide'])[0] - (level if 357 < z < 398 else -9)
            gap = min(over_capsule, T.d(p[None], names)[0] - .15)
            if gap < .02:
                break
            p[0] -= max(gap * .6, .02)
        return p
    rows = 100
    k = np.linspace(0, 1, rows)
    zs, ys = mix(tip[2] + 3.2 + 1, 311., k), at(k, [0, .3, .6, 1], [tip[1] + 4.8, tip[1] + 3.5, -78.5, -87.5])
    line = np.array([lie(a, b, 3.0, ['femur bone', 'tibia bone', 'medial-meniscus']) for a, b in zip(ys, zs)])
    line = even(line[:, None], 40)[:, 0]
    thick, wide = at(k, [0, .07, .16, .8, .95, 1], [1.8, 2.1, 2.4, 2.4, 2.1, 1.8]) * rounded(k * 98 + .8, 2), at(k, [0, .1, .4, .8, 1], [12, 13.2, 15.2, 15, 14]) * rounded(np.minimum(k, 1 - k) * 98, 6)
    face = np.stack([T.slope(line, ['femur bone', 'tibia bone'], 3.)[:, 0].clip(.5), T.slope(line, ['femur bone', 'tibia bone'], 3.)[:, 1], 0 * k], 1)
    face = unit(even(face[:, None], 30)[:, 0])
    g, *_ = band(line + face * (thick / 2)[:, None], face, wide, thick, 48, 2.8)
    free = np.repeat(at(k, [0, .08, .14, .54, .62, 1], [-.9, -.6, .15, .15, -.4, -.9]), 48)
    for _ in range(8):
        q = g.reshape(-1, 3)
        q = T.push(q, ['femur bone', 'tibia bone', 'medial-meniscus'], free)
        o = 3.0 - T.d(q, ['wide'])
        m = (o > 0) & (q[:, 2] > 357) & (q[:, 2] < 396)
        q[m] += T.slope(q[m], ['wide'], 1.) * o[m, None] * .7
        g = even(q.reshape(g.shape), 1, 1)
    g = drape(T, g, 'tibia bone', ease(k, .52, .62), -.5 + 0 * k, thick * .9 - .1, thin=.6 * ease(k, .55, .68))      # below the capsule it lies flat on the tibia
    g = drape(T, g, 'femur bone', 1 - ease(k, .04, .12), -.6 + 0 * k, thick * .85 - .2)
    s = k * run(g.mean(1))[-1]
    s = np.minimum(s, s[-1] - s)                                             # evening it out has narrowed its ends: give every row its width back, with a broad round foot
    want = at(k, [0, .1, .4, .8, 1], [13, 13.8, 15.2, 15, 14]) * rounded(s + .6, 4.5)
    across = unit(even(np.cross(np.gradient(g.mean(1), axis=0), T.slope(g.mean(1), ['femur bone', 'tibia bone'], 3.))[:, None], 10)[:, 0])
    off = ((g - g.mean(1, keepdims=True)) * across[:, None]).sum(2)
    g = g + (off * (want / np.ptp(off, axis=1) - 1)[:, None])[..., None] * across[:, None]
    full = mix(.25, 1, ease(s, 0, 11))                                       # and it thins out onto the bone
    for bone_, w in (('tibia bone', ease(k, .52, .62)), ('femur bone', 1 - ease(k, .04, .12))):
        x = abs(np.cos(np.arange(48) / 48 * 2 * np.pi))
        y_ = np.sin(np.arange(48) / 48 * 2 * np.pi); y_ = np.sign(y_) * abs(y_) ** .5
        high = ((thick * .9 - .1) * full)[:, None] * (1 - .55 * x[None] ** 2.5)
        goal = -.6 + (high + .6) * (y_[None] + 1) / 2
        for _ in range(10):
            q = g.reshape(-1, 3)
            move = (goal.ravel() - T.d(q, [bone_])) * np.repeat(w, 48) * .6
            g = (q + T.slope(q, [bone_], .8) * move.clip(-1, 1)[:, None]).reshape(g.shape)
        g[1:-1] = even(g, 1, 1)[1:-1]
    v, f, way, s = skin(g)
    print('tibial collateral wide', np.ptp(((g - g.mean(1, keepdims=True)) * across[:, None]).sum(2), axis=1)[[0, 1, 3, 6, 20, 50, 80, 93, 96, 98, 99]].round(1))
    out |= {'tibial-collateral|v': v, 'tibial-collateral|f': f, 'tibial-collateral|way': way}
    print('tibial collateral', run(g.mean(1))[-1].round(1), 'long, ends at', g[0].mean(0).round(1), g[-1].mean(0).round(1), 'sinks into the bone by', -T.d(v, ['femur bone', 'tibia bone']).min().round(2))
    v, f = hull(C, d2, 1.45)                                                  # the deep part: where the capsule is cut out for it
    f, v = used(f[(v[f][:, :, 0] > -60).all(1)], v)
    w = even_out(f, deep(v).clip(-8, 8), 6)
    v, f, w, _ = carve(v, f, w + 2.4)
    f, v = used(f[w[f].sum(1) > 0], v)
    in_ = distance_over(v, f, np.concatenate(loops(f)))
    n = normals(v, f)
    n *= np.sign((n * C.slope(d2, v, 1.)).sum(1))[:, None]
    reach = np.full(len(v), .5)
    for a in np.arange(.5, 6, .1):                                          # it runs in to the rim of the medial meniscus and to both bones
        q = v - n * reach[:, None]
        belt = abs(v[:, 2] - 373.5) < 3.4
        reach = np.where((np.where(belt, T.d(q, ['medial-meniscus', 'femur', 'tibia']) - .1, T.d(q, ['tight']) - .8) > 0) & (reach > a - .11), a, reach)
    tied = np.minimum(T.d(v - n * reach[:, None], ['medial-meniscus']), T.d(v - n * reach[:, None], ['tight']) - .8) < .3
    reach = even_out(f, np.where(tied, reach, 1.6), 3)
    b = layer(f, v + n * mix(.35, 1.05, ease(in_, 0, 5.5))[:, None], v - n * reach[:, None], way=ways(v))      # its edges run out into the capsule, whose thickening it is
    out |= {'tibial-collateral-deep|v': b['v'], 'tibial-collateral-deep|f': b['f'], 'tibial-collateral-deep|way': unit(b['way']), 'tibial-collateral-deep|rim': v[in_ < 1]}

    # ---- the fibular collateral ligament stands clear of the capsule
    g = L['fibular-collateral|grid']
    k = np.linspace(0, 1, len(g))
    free = np.repeat(ease(np.minimum(k, 1 - k), .03, .14), g.shape[1])
    for _ in range(20):                                                      # whole rows move, so that it keeps its width
        q = g.reshape(-1, 3)
        o = (2.9 - T.d(q, ['wide'])).clip(0, 3) * free * (q[:, 2] > 356)
        o = (T.slope(q, ['wide'], 1.) * o[:, None] * .6).reshape(g.shape)
        o = o[np.arange(len(g)), np.linalg.norm(o, axis=2).argmax(1)]
        for _ in range(60):
            o[1:-1] = (o[:-2] + 2 * o[1:-1] + o[2:]) / 4
        g = g + o[:, None]
        c = g.mean(1)
        g = g + (even(c[:, None], 6, 3) - c[:, None])
    v, f, way, s = skin(g)
    out |= {'fibular-collateral|v': v, 'fibular-collateral|f': f, 'fibular-collateral|way': way}
    print('fibular collateral', run(g.mean(1))[-1].round(1), 'long')

    # ---- oblique popliteal ligament: from the medial back of the tibia up and sideways over the capsule to the lateral condyle
    def behind(x, z):
        p = np.array([x, -20., z])
        while True:
            gap = min(T.d(p[None], ['wide'])[0] - 2.85, T.d(p[None], ['femur bone', 'tibia bone'])[0] - .4)
            if gap < .02:
                return p
            p[1] -= max(gap * .6, .02)
    rows = 80
    k = np.linspace(0, 1, rows)
    line = np.array([behind(a, b) for a, b in zip(mix(-50., -91, k), mix(355.5, 391., k ** .9))])
    line = even(line[:, None], 30)[:, 0]
    thick, wide = at(k, [0, .1, .4, .7, .85, 1], [.5, 1.9, 1.6, 1.0, .5, .15]), at(k, [0, .1, .3, .6, .85, 1], [7, 8, 9.5, 14.5, 22, 27])
    face = unit(even(T.slope(line, ['wide'], 2.)[:, None], 20)[:, 0])
    g, *_ = band(line + face * (thick / 2)[:, None], face, wide, thick, 48, 2.0)
    for _ in range(8):
        q = g.reshape(-1, 3)
        q = T.push(q, ['femur bone', 'tibia bone'], .2)
        o = 2.8 - T.d(q, ['wide'])
        q += T.slope(q, ['wide'], 1.) * (o.clip(0) * .7)[:, None]
        g = even(q.reshape(g.shape), 1, 1)
    x = np.cos(np.arange(48) / 48 * 2 * np.pi)                                # from one edge to the other
    reach = .46 + .16 * x ** 2 + .11 * np.sin(9 * x + 1) + .06 * np.sin(23 * x)      # both ends run out into the capsule, the upper one strand by strand
    sink = np.maximum(2.2 * (1 - ease(k, 0, .06))[:, None], 1 - ease((1 - k)[:, None] / reach, 0, 1))
    g = g - T.slope(g.reshape(-1, 3), ['wide'], 2.).reshape(g.shape) * (sink * (1.4 + 1.0 * x ** 2))[..., None]
    cv = out['fibrous-capsule|v']; cn = normals(cv, out['fibrous-capsule|f'])
    face = (cn * T.slope(cv, ['wide'], 1.)).sum(1) > .5                      # the outer face of the capsule
    cv, cn = cv[face], cn[face]
    for _ in range(3):
        q = g.reshape(-1, 3)
        j = cKDTree(cv).query(q)[1]
        high = ((q - cv[j]) * cn[j]).sum(1)
        g = even((q - cn[j] * (high - mix(1.6, -.35, sink.ravel())).clip(0, 2)[:, None] * (np.repeat(k, 48) > .5)[:, None]).reshape(g.shape), 1)
    v, f, way, s = skin(g)
    lift = streaks(v, f, way, .7, 14, 8).clip(-1.5, 1.5) * .12
    v = v + normals(v, f) * lift[:, None]
    out |= {'oblique-popliteal-ligament|v': v, 'oblique-popliteal-ligament|f': f, 'oblique-popliteal-ligament|way': way}
    print('oblique popliteal', run(g.mean(1))[-1].round(1), 'long')
    for k in ('fibrous-capsule', 'synovial-membrane', 'patellar-retinacula'):
        print(k, len(out[k + '|f']), out[k + '|v'].min(0).round(1), out[k + '|v'].max(0).round(1))
    np.savez(f'{TMP}/sheets.npz', **out)


if __name__ == '__main__':
    main()
