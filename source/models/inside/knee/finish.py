"""Step 9: thins every surface and gives it what the page needs: normals, the way its fibers run, and its place on a picture (paint.py).
Most pictures are ramps: a number at each point (0 to 1) picks its color. Writes tmp/final.npz, which parts.py hands to the kit."""
import os
import sys
import numpy as np
from bones import H, JOINT, TIP, surface
from ligaments import Things
from mesh import TMP, Box, carve, ease, mix, even_out, far, noise, normals, thin, triangles, unit, used, nets
from vessels import LOW as VLOW

LOW, HIGH = 272., 472.                                                      # where the bones are cut
ROUGH = float(os.environ.get('ROUGH', 1))                                   # 2 for a quick look
LEAST = {'femur': 20000, 'tibia': 18000, 'fibula': 5000, 'patella': 6000, 'patellar-ligament': 10000, 'quadriceps-tendon': 9000, 'patellar-retinacula': 9000, 'fibrous-capsule': 14000, 'medial-tibial-cartilage': 4500, 'lateral-tibial-cartilage': 4500,
         'anterior-cruciate': 3000, 'posterior-cruciate': 3500, 'fibular-collateral': 1500, 'tibial-collateral': 3500}      # no fewer triangles than this, or the baked shade shows them
count = {}
out = {}


def put(pid, tissue, v, f, n=None, error=.05, bend=.10, lock=None, u=None, uv=None, way=None, second=None, wrap=False, meet=()):
    n = normals(v, f) if n is None else n
    for one in meet:                                                         # where it goes into another thing, points lie right on the line: what is hidden is black, and would darken what is seen
        old = len(v)
        w = one(v) - .10
        lock = np.zeros(old, bool) if lock is None else lock
        some = [x if x is not None else np.zeros(old) for x in (n, lock.astype(float), u, uv, way, second)]
        v, f, w, some = carve(v, f, w, some)
        n, lock, *rest = some
        n, lock = unit(n), (lock > .5) | (w == 0)
        u, uv, way, second = (x if had is not None else None for x, had in zip(rest, (u, uv, way, second)))
    g = f if error == 0 else thin(v, n, f, error * ROUGH, bend, lock, name=pid, target=0 if tissue == 'bone cut' else min(LEAST.get(pid, 0) / ROUGH ** 2, len(f)))
    if uv is None and u is not None:
        uv = np.stack([np.clip(u, .004, .996), np.full(len(v), .5)], 1)
    extra = {k: x for k, x in dict(uv=uv, way=way, second=second).items() if x is not None}
    keep, g = np.unique(g, return_inverse=True)
    g = g.reshape(-1, 3)
    v, n, extra = v[keep], n[keep], {k: x[keep] for k, x in extra.items()}
    if wrap:                                                                 # triangles over the seam of a picture get their own points, a whole turn on
        a = extra['uv'][:, 0]
        over = np.ptp(a[g], axis=1) > .5
        low = np.unique(g[over][a[g[over]] < .5])
        new = np.full(len(v), -1); new[low] = np.arange(len(low)) + len(v)
        q = g[over]
        g[over] = np.where(new[q] >= 0, new[q], q)
        v, n = np.concatenate([v, v[low]]), np.concatenate([n, n[low]])
        extra = {k: np.concatenate([x, x[low] + ([1, 0] if k == 'uv' else 0)]) for k, x in extra.items()}
    i = count[pid] = count.get(pid, 0) + 1
    key = f'{pid}:{tissue}:{i}'
    out.update({f'{key}/v': v.astype(np.float32), f'{key}/n': n.astype(np.float32), f'{key}/f': g.astype(np.uint32)} | {f'{key}/{k}': x.astype(np.float32) for k, x in extra.items()})


def total(pid):
    return sum(len(x) for k, x in out.items() if k.startswith(pid + ':') and k.endswith('/f'))


def main():
    T = Things()
    Z, C, M, L, S, W, P = (np.load(f'{TMP}/{k}.npz') for k in ('bones', 'cartilage', 'menisci', 'ligaments', 'sheets', 'vessels', 'plug'))

    # ---- where one thing ends on another, the lower one keeps its small triangles, or the baked shade runs out from under the edge in spikes
    from scipy.spatial import cKDTree
    rims = {k: S[f'{k}|v'][S[f'{k}|edge'] < .5] for k in ('fibrous-capsule', 'patellar-retinacula')}
    grid = {k: L[f'{k}|grid'] for k in ('patellar-ligament', 'quadriceps-tendon', 'fibular-collateral')}
    ends = np.concatenate([grid['patellar-ligament'][:3].reshape(-1, 3), grid['patellar-ligament'][-9:].reshape(-1, 3), grid['quadriceps-tendon'][:6].reshape(-1, 3), grid['fibular-collateral'][-4:].reshape(-1, 3), grid['patellar-ligament'][-20:, [0, 35, 36, 37]].reshape(-1, 3)])
    on_bone, on_sheet = cKDTree(np.concatenate([rims['fibrous-capsule'], rims['patellar-retinacula'], ends])), cKDTree(rims['patellar-retinacula'])
    band = S['tibial-collateral|v']                                         # the bone beside the tibial collateral ligament: one point in about 1.5 mm stays, so that its shade is an even line
    band = band[abs(T.d(band, ['femur bone', 'tibia bone'])) < .5]

    def beside(v):
        some = np.flatnonzero(cKDTree(band).query(v, distance_upper_bound=8)[0] < 8)
        keep = np.zeros(len(v), bool)
        keep[some[np.unique(np.floor(v[some] / 1.5), axis=0, return_index=True)[1]]] = True
        return keep
    near = lambda tree, v, r=1.9: tree.query(v, distance_upper_bound=r)[0] < r

    def outside(v0, f0):
        """mm outside a closed fine mesh, right near its surface."""
        n0, tree = normals(v0, f0), cKDTree(v0)

        def ask(p):
            d, i = tree.query(p, distance_upper_bound=4)
            i = np.minimum(i, len(v0) - 1)
            return np.where(np.isfinite(d), ((p - v0[i]) * n0[i]).sum(1), 4.)
        return ask
    strap = [outside(L[f'{k}|v'], L[f'{k}|f']) for k in ('quadriceps-tendon', 'patellar-ligament')]
    wings = outside(S['patellar-retinacula|v'], S['patellar-retinacula|f'])
    def sinew(v, front=1):
        """Where a point of the strap stands on its picture: cream, and faintly pink over the front of the patella."""
        rose = front * (1 - ease(np.hypot(v[:, 0] + 78, v[:, 2] - TIP - 21), 5, 23)) * (.6 + .3 * noise(v, 6, 11) + .15 * noise(v, 1.8, 9)).clip(0, 1) * (v[:, 0] < -50)
        q = v * [1, 1, .1]                                                   # its shades run lengthwise, like its strands
        return mix(np.clip(.63 + .11 * noise(q, 4, 8) + .13 * noise(q, 1.5, 9), .44, .8), .08, rose)
    kneecap = lambda p: T.d(p, ['patella bone'])

    # ---- where parts grow into each other nothing should look like a crack: shade.py lets light in near these lines
    ring = lambda k, a, b: grid[k][a:b].reshape(-1, 3)
    deep_rim, slant = S['tibial-collateral-deep|rim'], S['oblique-popliteal-ligament|v']
    membrane = outside(S['fibrous-capsule|v'], S['fibrous-capsule|f'])
    r = S['patellar-retinacula|v']
    dips = r[(abs(membrane(r)) < .3) | (abs(T.d(r, ['femur bone', 'tibia bone', 'patella bone'])) < .3)]      # where the retinacula come out of what lies under them
    np.concatenate([rims['fibrous-capsule'], rims['patellar-retinacula'], dips, ends, deep_rim, slant[::2], band[::2], grid['fibular-collateral'][:4].reshape(-1, 3),
                    L['transverse-ligament|v'][::3], L['popliteus-tendon|grid'][:4].reshape(-1, 3)]).astype('<f4').tofile(f'{TMP}/seams.bin')

    # ---- bones, cut across at both ends: a rim of dense bone, and inside it the sponge, set back a little
    for pid, lo, hi in (('femur', 300, HIGH), ('tibia', LOW, 400), ('fibula', LOW, 400)):
        d = Z[pid].astype(np.float32)
        z = JOINT.grid()[2]
        cut = HIGH if pid == 'femur' else LOW
        end = (z - HIGH) if pid == 'femur' else (LOW - z)
        shell = 4.0 if pid == 'femur' else 3.6 if pid == 'tibia' else 2.6
        solid = np.maximum(d, end)
        pit = np.maximum(d + shell + .5 * noise(JOINT.points().reshape(-1, 3), 5, 3).reshape(JOINT.n), -(end + 1.3))
        v, f = surface(JOINT, np.maximum(solid, -pit).astype(np.float32), 8)
        rows = np.linspace(LOW, HIGH, 41)                                    # its axis, for the picture that is wrapped round it
        x, y, _ = np.broadcast_arrays(*JOINT.grid())
        mid = []
        for r in rows:
            i = int(np.clip(round((r - JOINT.lo[2]) / H), 0, JOINT.n[2] - 1))
            m = d[:, :, i] < 0
            mid.append([x[:, :, i][m].mean(), y[:, :, i][m].mean()] if m.sum() > 50 else [np.nan] * 2)
        mid = np.array(mid)
        ok = np.isfinite(mid[:, 0])
        axis = np.stack([np.interp(v[:, 2], rows[ok], mid[ok, k]) for k in (0, 1)], 1)
        turn = np.arctan2(v[:, 0] - axis[:, 0], -(v[:, 1] - axis[:, 1])) / 2 / np.pi % 1
        uv = np.stack([turn, ((v[:, 2] - LOW) / 100 if pid != 'femur' else (v[:, 2] - 360) / 112).clip(.001, .999)], 1)
        w = even_out(f, np.minimum((cut - v[:, 2]) if pid == 'femur' else (v[:, 2] - cut), 3) - .35, 1)
        inner = JOINT.at(d, v) < -.9
        w = np.where(inner & (abs(v[:, 2] - cut) < 4), -abs(w) - .2, w)
        v2, f2, w2, more = carve(v, f, w, [uv[:, 0], uv[:, 1]])
        n2 = normals(v2, f2)
        face = w2[f2].sum(1) < 0
        g, p, a = used(f2[~face], v2, np.stack(more, 1))
        # joint surface under cartilage is never seen near: thinner there by the same rule
        wild = np.ptp(a[g][:, :, 0], axis=1)
        put(pid, pid if pid != 'fibula' else 'tibia', p, g, normals(p, g), .055, .10, lock=near(on_bone, p) | beside(p), uv=a, wrap=True)
        g, p, e = used(f2[face], v2, n2)
        put(pid, 'bone cut', p, g, None, .05, .10, uv=np.stack([((p[:, 0] + 125) / 90 * .5 + (0 if pid == 'femur' else .5)), 1 - (p[:, 1] + 125) / 90], 1))
    pb = Box(Z['plo'], Z['phi'], H)
    v, f = surface(pb, Z['patella'].astype(np.float32), 8)
    n = normals(v, f)
    front = ease(-n[:, 1], .05, .5)
    put('patella', 'patella', v, f, n, .035, .10, lock=near(on_bone, v), u=sinew(v, front), way=np.tile([.06, 0, -1.], (len(v), 1)), second=(1 - front) * ease(np.minimum(wings(v), np.minimum(strap[0](v), strap[1](v))), .2, 3), meet=[*strap, wings])

    # ---- cartilage: thin and a little see-through at the rim
    for k, e in (('femoral-cartilage', .035), ('medial-tibial-cartilage', .03), ('lateral-tibial-cartilage', .03), ('patellar-cartilage', .03)):
        v, f = C[f'{k}|v'], C[f'{k}|f']
        put(k, 'cartilage', v, f, C[f'{k}|normal'] if f'{k}|normal' in C.files else None, e, .08, u=ease(C[f'{k}|thick'], .3, 1.9))
    for k in ('medial-meniscus', 'lateral-meniscus'):
        v, f, s, share = (M[f'{k}|{a}'] for a in ('v', 'f', 's', 'share'))
        i = np.rint(s * 60).astype(int)                                       # its picture is wrapped round the wedge: half a turn is the outer wall, the seam runs along the inner edge
        mid = np.array([(v[abs(i - j) < 2, 2].max() + v[abs(i - j) < 2, 2].min()) / 2 for j in range(61)])
        turn = np.arctan2(v[:, 2] - np.interp(s * 60, range(61), mid), (.3 - share) * 9) / 2 / np.pi + .5
        put(k, 'meniscus', v, f, None, .03, .06, uv=np.stack([turn, s * .96 + .02], 1), wrap=True, way=M[f'{k}|way'], second=np.zeros(len(v)))

    # ---- ligaments and tendons
    capsule = lambda u: .02 + .40 * np.clip(u, 0, 1)
    def cord(pid, tissue, src, error=.03, key=None, u=None, lock=None, meet=()):
        key = key or pid
        v, f = src[f'{key}|v'], src[f'{key}|f']
        if pid == 'quadriceps-tendon':
            v = v * [1, 1, 1]; v[:, 2] = np.minimum(v[:, 2], HIGH)
        if u is None:
            u = .5 + .28 * noise(v, 5, 8) + .22 * noise(v, 1.8, 9)
        if tissue == 'capsule' and pid != 'patellar-retinacula':             # its picture holds capsule, retinacula and tendon, one after the other
            u = capsule(u)
        put(pid, tissue, v, f, None, error, .06, lock=lock, u=u, way=src[f'{key}|way'], second=np.zeros(len(v)), meet=meet)
    for k in ('anterior-cruciate', 'posterior-cruciate', 'meniscofemoral-ligament'):
        v, s = L[f'{k}|v'], L[f'{k}|s'] / L[f'{k}|s'].max()
        cord(k, 'cruciate', L, u=mix(.5 + .28 * noise(v, 5, 8) + .22 * noise(v, 1.8, 9), 1, ease(abs(s - .5), .485, .497)))      # its feet, torn off the bone, are pale
    v, s = L['transverse-ligament|v'], L['transverse-ligament|s'] / L['transverse-ligament|s'].max()      # it grows out of both menisci, in their color
    cord('transverse-ligament', 'link', L, u=np.clip(ease(.5 - abs(s - .5), .06, .3) + .15 * noise(v, 1.8, 9), 0, 1))
    for k in ('patellar-ligament', 'quadriceps-tendon'):
        v = L[f'{k}|v']
        cord(k, 'tendon strap', L, .04, u=mix(1, sinew(v), ease(v[:, 2], 318, 328)), meet=[kneecap, wings])      # the foot takes on the color of the bone
    cord('popliteus-tendon', 'tendon strap', L, u=sinew(L['popliteus-tendon|v']))
    cord('fibular-collateral', 'collateral', S)
    cord('tibial-collateral', 'collateral', S)
    v = S['tibial-collateral-deep|v']
    cord('tibial-collateral', 'capsule', S, .045, 'tibial-collateral-deep', meet=[outside(S['fibrous-capsule|v'], S['fibrous-capsule|f'])])
    v = S['oblique-popliteal-ligament|v']                                    # paler than the capsule, of which it is a part, and at both ends of its color
    u = ease(v[:, 0], -96, -84) * (1 - ease(v[:, 0], -56, -48))
    cord('oblique-popliteal-ligament', 'capsule', S, .045, u=np.clip(.5 + .35 * u + .2 * noise(v, 3, 8), 0, 1), meet=[outside(S['fibrous-capsule|v'], S['fibrous-capsule|f'])])

    # ---- sheets
    cord('fibrous-capsule', 'capsule', S, .07, lock=near(on_sheet, S['fibrous-capsule|v']) | (S['fibrous-capsule|edge'] < .4), meet=[wings])
    v = S['patellar-retinacula|v']                                           # the color of the capsule at its back edge, of the tendons in front, silver gray between, of the bone where they end on it
    u = mix(capsule(.5 + .28 * noise(v, 5, 8) + .22 * noise(v, 1.8, 9)), .68 + .09 * noise(v, 5, 8) + .06 * noise(v, 1.8, 9), S['patellar-retinacula|gray'])
    cord('patellar-retinacula', 'capsule', S, .055, meet=[kneecap, *strap, membrane], lock=S['patellar-retinacula|edge'] < .4, u=mix(mix(u, .89 + .02 * noise(v, 1.8, 9), S['patellar-retinacula|strap'] * ease(v[:, 2], 372, 400)), 1, S['patellar-retinacula|bone'] * S['patellar-retinacula|gray']))
    v, f = S['synovial-membrane|v'], S['synovial-membrane|f']
    f = np.concatenate([f[(f < len(v) // 2).all(1)], f[(f >= len(v) // 2).all(1)]])      # its outer face, then its inner one, as two sheets without a rim: the page draws a clear thing in the order of its triangles (the packed file turns it round), and else the far wall shows on top of the near one in patches
    a = np.arctan2(v[:, 0] + 72.5, -(v[:, 1] + 80)) / 2 / np.pi % 1
    put('synovial-membrane', 'synovial film', v, f, None, .045, .08, uv=np.stack([a, 1 - (447 - v[:, 2]) / 90], 1), wrap=True)
    v, f = S['fat-pad|v'], S['fat-pad|f']
    n = normals(v, f)
    hollow = even_out(f, v, 5) - v
    put('fat-pad', 'fat', v, f, n, .055, .10, uv=np.stack([np.clip(.55 - 1.5 * (hollow * n).sum(1) + .2 * noise(v, 7, 3), .01, .99), np.clip(ease(noise(v, 10, 5) + .5 * noise(v, 3.5, 6), .1, 1.1), .02, .98)], 1))

    # ---- vessels and nerve
    for k, t, wall in (('popliteal-artery', 'artery wall', .78), ('popliteal-vein', 'vein wall', .7)):
        v, f, d = W[f'{k}|v'], W[f'{k}|f'], W[f'{k}|in']
        put(k, t, v, f, None, .03, .06, u=np.clip(-d / wall, 0, 1))
    v, f, d = W['tibial-nerve|v'], W['tibial-nerve|f'], W['tibial-nerve|in']
    way = np.zeros_like(v); q = W['nerve|line']; from scipy.spatial import cKDTree
    way = unit(np.gradient(q, axis=0))[cKDTree(q).query(v)[1]]
    put('tibial-nerve', 'nerve cord', v, f, None, .03, .06, way=way, second=np.zeros(len(v)))

    # ---- plug
    for k in ('superficial-zone', 'middle-zone', 'deep-zone', 'calcified-cartilage', 'subchondral-bone', 'collagen-fibers', 'chondrocytes'):
        v, f, n, u = (P[f'{k}|{x}'] for x in 'vfnu')
        put(k, {'subchondral-bone': 'plug bone', 'collagen-fibers': 'collagen', 'chondrocytes': 'cells'}.get(k, k), v, f, n, {'subchondral-bone': .22, 'collagen-fibers': .03, 'chondrocytes': .05, 'calcified-cartilage': .07}.get(k, .04), .25 if k == 'subchondral-bone' else .05, u=u)
    np.savez(f'{TMP}/final.npz', **out)
    sizes = {k: total(k) for k in count}
    print(sizes, 'all', sum(sizes.values()))


if __name__ == '__main__':
    main()
