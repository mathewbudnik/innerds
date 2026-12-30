"""The skin part of the net: from every nerve that serves skin, first the courses that Gray's plates show, then twigs to the whole of its area.
Rows of table.json with kind "skin" say which nerve, which area and which plate."""
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import body
import grow
from areas import ARM, FOOT, HAND, HEAD, LEG, MID, NECK, TRUNK
from grow import unit
from plates import P

EYE = {'supraorbital': ('FJ1325', 'FJ1376'), 'supratrochlear': ('FJ1326', 'FJ1377'), 'infratrochlear': ('FJ1296', 'FJ1347'), 'lacrimal': ('FJ1300', 'FJ1351'), 'nasociliary': ('FJ1310', 'FJ1361'),
       'oculomotor, upper branch': ('FJ1321', 'FJ1372'), 'oculomotor, lower branch': ('FJ1293', 'FJ1344'), 'trochlear': ('FJ1330', 'FJ1381')}


def spacing(B, trunk=26., power=.5):
    """how far apart the ends of the nerves shall lie: on the trunk `trunk` mm, elsewhere after the nerve fibers per square centimeter that
    Corniani and Saal (2020, Table 1) give for each region"""
    d = np.full(len(B.v), 9.); r = B.region; name = np.array(B.names)[B.area]; d[(r == ARM)] = 13; d[r == LEG] = 10; d[(r == HEAD) | (r == NECK)] = 17; d[name == 'ophthalmic'] = np.where(B.z[name == 'ophthalmic'] > 1590, 17, 48); d[np.isin(name, ('maxillary', 'temple'))] = 67; d[name == 'mandibular'] = np.where(B.v[name == 'mandibular', 1] > -120, 17, 84)
    h = r == HAND; back = np.isin(name, ('radial back', 'ulnar back')); d[h] = np.where(back[h], 13, np.where(B.segment[h] == 4, 241, np.where(B.segment[h] >= 2, 81, 58)))
    f = r == FOOT; sole = np.isin(name, ('inner sole', 'outer sole', 'heel')); d[f] = 10; w = f & sole; d[w] = np.where(B.segment[w] >= 2, np.where(B.digit[w] == 1, 16, 48), 18); return trunk * (9 / d) ** power


def along(p, step):
    """a line with points `step` apart"""
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; k = np.r_[True, np.diff(d) > 1e-9]; p, d = p[k], d[k]
    if len(p) < 2: return p
    x = np.linspace(0, d[-1], max(2, int(np.ceil(d[-1] / step)) + 1)); return np.stack([np.interp(x, d, p[:, k]) for k in range(p.shape[1])], 1)


def bow(p, step):
    """a smooth line through a few points"""
    from scipy.interpolate import PchipInterpolator
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; q = PchipInterpolator(d, p)(np.linspace(0, d[-1], 60)) if len(p) > 2 else p; q = along(q, step)
    for _ in range(4): q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    return q


def width(t, p):
    """how wide a branch may be that leaves the nerve t at each of the points p: nearly as wide as the nerve at its end, less than half as wide along its course"""
    c = along(t['p'], 1.); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t['p'], axis=0), axis=1))]; r = np.interp(np.linspace(0, d[-1], len(c)), d, t['r']); r = np.maximum(r, np.interp(np.linspace(0, d[-1], len(c)), [d[-1] - 7, d[-1] - 6], [0, r[-min(9, len(r))]])); i = cKDTree(c).query(p)[1]; e = d[-1] - i * d[-1] / max(len(c) - 1, 1); return r[i] * np.interp(e, [4, 12], [.8, .42])


def eye_nerves():
    """the fine nerves of the eye socket are shapes, not tubes: their middle lines, from the back to the front"""
    out = []
    for name, ids in EYE.items():
        for side, k in zip(('left', 'right'), ids):
            q = body.bp3d.arrays([k])[0] * 1000; c = q.mean(0); u = np.linalg.svd(q - c, full_matrices=False)[2][0]; u = u * -np.sign(u[1]); s = (q - c) @ u; e = np.linspace(s.min(), s.max(), 13); m = [q[(s >= a) & (s <= b)].mean(0) for a, b in zip(e[:-1], e[1:]) if ((s >= a) & (s <= b)).sum() > 2]
            p = along(m, 2.); out.append(dict(id=f'{side}-eye-socket-nerves', part='eye-socket-nerves', side=side, name=name, p=p, r=np.full(len(p), .4)))
    return out


class Way:
    """a course through the depth from a nerve to the place where it comes to the skin: clear of bone, under the skin"""
    def __init__(s, B, bone): s.S, s.bone, s.hollow, s.vessels = grow.Surface(B.v, B.n), bone, body.hollow(), body.vessels(); s.eyes = np.array([body.verts(f'{x} sclera').mean(0) for x in ('left', 'right')])

    def under(s, q):
        """how deep under the skin, and the way out. Behind the eyes the nearest corner of the skin misleads: all that is far from it lies inside there"""
        d, i = s.S.tree.query(q, workers=-1 if len(q) > 3000 else 1); h = -((q - s.S.v[i]) * s.S.n[i]).sum(1); k = np.flatnonzero((h < 0) & (d > 3)); k = k[(np.linalg.norm(q[k, None] - s.eyes[None], axis=2).min(1) < 38) & (q[k, 1] > s.S.v[i[k], 1])]; h[k] = d[k]; return h, s.S.n[i]

    def push(s, q, keep, skin, wall=-.8):
        """how far each point has to give way to bone, to hollow organs, to blood vessels and to the skin"""
        d, g = s.bone(q); h = g * np.clip(keep - d, 0, 4)[:, None]; d, g = s.hollow(q); h += g * np.clip(wall - d, 0, 4)[:, None]; d, g = s.vessels(q); h += g * np.clip(.5 - d, 0, 4)[:, None]; d, n = s.under(q + h); return h - n * np.clip(skin - d, 0, 6)[:, None]      # the skin has the last word

    def __call__(s, a, ta, b, tb, keep=2.6, skin=2.0, step=3.5, pull=.55, rounds=60, free=0, field=None, room=1.2):
        """leaves a along ta, arrives at b along tb. What pushes it aside (bone, skin, the shapes of `field`) is eased out along the line, so that its bow stays"""
        d = np.linalg.norm(b - a); m = max(4, int(np.ceil(d / step))); x = np.linspace(0, 1, m + 1)[:, None]; k = pull * d; near = np.clip(np.minimum(x[:, 0], 1 - x[:, 0]) * d / 8, .15, 1)[1:-1]; hard = keep * near
        if free: hard[-free:] = -9
        p0 = (2 * x ** 3 - 3 * x ** 2 + 1) * a + (x ** 3 - 2 * x ** 2 + x) * 2 * k * ta + (3 * x ** 2 - 2 * x ** 3) * b + (x ** 3 - x ** 2) * 2 * k * tb; u = np.zeros_like(p0)
        for j in range(rounds):
            q = (p0 + u)[1:-1]; h = s.push(q, hard, skin)
            if field is not None: fd, fg = field(q, reach=20)[:2]; h += fg * np.clip(room * near - fd, 0, 4)[:, None]
            u[1:-1] += .8 * h; u[1:-1] = (u[:-2] + 2 * u[1:-1] + u[2:]) / 4
        return along(p0 + u, step)

    def clear(s, p, keep=1.2, skin=2.0, rounds=14):
        """push the points of a line out of bone, hollow organs and vessels and back under the skin; its neighbors give way with each point"""
        u = np.zeros_like(p)
        for j in range(rounds):
            h = s.push(p + u, keep, skin)
            if np.abs(h).max() < .05: break
            u += h
            if len(p) > 2 and j < rounds - 2: v = np.vstack([np.zeros(3), u, u[-1]]); u = (v[:-2] + 2 * v[1:-1] + v[2:]) / 4
        return p + u


class Skin:
    def __init__(s, B, N, bone, table, seed=11):
        s.B, s.N, s.S = B, N, grow.Surface(B.v, B.n, np.where(np.isin(B.region, (HAND, FOOT, HEAD)), 2.6, 4.2)); s.way = Way(B, bone); s.bone = bone; s.T = body.tubes() + eye_nerves(); s.zone = B.area * 2 + (B.side < 0); s.rows = [r for r in table if r['kind'] == 'skin']; s.places = {}; s.report = []

    def zones(s, row, sg): return [s.B.names.index(a) * 2 + (sg < 0) for a in row['area'] if a in s.B.names]

    # ------------------------------------------------------------ places named by a plate, or by height and share of the half breadth
    def plate(s, k, sg):
        if (k, sg) not in s.places:
            B = s.B
            if k == 784: i = np.flatnonzero((B.side == sg) & np.isin(B.region, (HEAD, NECK)) & (B.z > 1400) & (B.n[:, 0] * sg > -.1)); q = B.onhead(i)
            else:
                arm = P[k]['view'][:3] == 'arm'; i = np.flatnonzero((B.side == sg) & (np.isin(B.region, (ARM, HAND)) | ((B.region == TRUNK) & (B.z > 1230)) if arm else np.isin(B.region, (TRUNK, LEG, FOOT)) & (B.z < 1010))); q, ok = B.place(k, i); i, q = i[ok], q[ok]
            s.places[k, sg] = i, cKDTree(q)
        return s.places[k, sg]

    def course(s, k, sg, line):
        """a line of a plate, laid on the skin"""
        i, tree = s.plate(k, sg); q = bow(line, 2.0); d, j = tree.query(q, 5); w = 1 / (d + .3); w /= w.sum(1, keepdims=True); p = (s.B.v[i[j]] * w[..., None]).sum(1); return s.smooth(max(np.split(p, 1 + np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) > 14)), key=len))

    def smooth(s, p, step=3.0, rounds=12):
        p = along(p, step)
        for _ in range(rounds): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        p = along(p, step); return s.S.onto(p)

    def spot(s, sg, z, f, back):
        """the skin of the trunk at a height and a share f of the half breadth, front or back"""
        B = s.B; E = B.E['trunk', sg]; j = np.abs(B.zs - z).argmin(); x = f * E[j, 1]; y = E[j, 4] * (1 - f) + E[j, 3] * f; m = np.flatnonzero((B.side == sg) & (np.abs(B.z - z) < 5) & np.isin(B.region, (TRUNK, NECK, LEG)) & ((B.v[:, 1] > y) == back)); return B.v[m[np.abs(B.x[m] - x).argmin()]]

    def over(s, pts): return s.smooth(bow(pts, 3.0))

    # ------------------------------------------------------------ laying
    def mine(s, row, sg):
        """the nerves of a row, on one side"""
        sd = 'left' if sg > 0 else 'right'; return [t for t in s.T if t['side'] in (sd, None) and t['part'] in row['parts'] and any(re.fullmatch(p, t['name']) for p in row['tubes'])]

    def zoned(s, row, sg, p, far=14.):
        """to which area of its own a row's line belongs at each of its points: where it lies, or, within `far` mm, the nearest; -1 elsewhere"""
        Z = s.zones(row, sg); i = s.S.tree.query(p)[1]; z = s.zone[i].copy(); d = np.stack([s.rooms[a].query(p)[0] if a in s.rooms else np.full(len(p), 1e9) for a in Z], 1); k = d.argmin(1); m = d[np.arange(len(p)), k]; return np.where(np.isin(z, Z), z, np.where(m < far + s.S.tree.query(p)[0], np.array(Z)[k], -1))

    def tubes(s, row, sg):
        """the nerves themselves, where they lie under the skin of their own area, can give off twigs"""
        for t in s.mine(row, sg):
            p = along(t['p'], 3.0); d, i = s.S.tree.query(p); z = np.where(d < row.get('deepest', 9.), s.zoned(row, sg, p), -1)
            if (z >= 0).sum() > 1:
                j = s.N.lay(s.B.v[i], s.B.n[i], -1, z, s.N.nerve(t['id']), true=p, t=unit(np.gradient(p, axis=0)), kind=s.N.TUBE, rad=width(t, p)); k = int((z >= 0).argmax())
                if k: s.N.t[j[k]] = s.N.go[j[k]] = 0                                              # here it comes to the skin

    def lay(s, row, sg, p, n, join=16.):
        """one course on the skin: it hangs on what is there already if that is near, else it comes up from its nerve in the depth. It leaves at the place
        from which it can go on forward, which need not be the first point of the course"""
        N = s.N; m = np.min([s.rooms[a].query(p)[0] for a in s.zones(row, sg) if a in s.rooms], 0) - s.S.tree.query(p)[0] < 8; b = int(m.argmax())      # it ends where its own area ends
        if not m.any(): return None
        while b + 1 < len(p) and m[b + 1:b + 5].any(): b += 1
        if b < 3: return None
        p, n = p[:b + 1], n[:b + 1]; own = np.isin(N.zone[:N.n], s.zones(row, sg)) & (N.line[:N.n] >= s.first); h = np.flatnonzero(own); tube = np.flatnonzero(own & (N.kind[:N.n] == N.TUBE))
        if len(tube) and np.median(cKDTree(N.p[tube]).query(p)[0]) < 5: return None                                                                    # the nerve itself lies there already
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; I = [i for i in range(0, max(1, len(p) // 2), 2) if arc[i] < 70]; go = [unit(p[min(i + 4, len(p) - 1)] - p[i]) for i in I]
        if len(h):
            best = (1e9,)
            for i, t0 in zip(I, go): e = np.linalg.norm(p[i] - N.p[h], axis=1); c = e + .8 * np.minimum(e, 8) * (1 - (N.t[h] @ t0)) + .35 * arc[i]; k = c.argmin(); best = min(best, (c[k], i, int(h[k]), e[k]))
            _, i, k, e = best
            if e < join: q = p[i:]; f = np.clip(1 - (arc[i:] - arc[i]) / (8 + 2.5 * e), 0, 1)[:, None] ** 2; q, n = s.smooth(q + (N.p[k] - q[0]) * f); return N.lay(q[1:], n[1:], k, s.zoned(row, sg, q[1:], 40), N.part[k])
        best = (1e9,)
        for t in s.mine(dict(row, tubes=row.get('from', row['tubes'])), sg):
            c = along(t['p'], 2.0); u = unit(np.gradient(c, axis=0))
            for i, t0 in zip(I, go): w = p[i] - c; d = np.linalg.norm(w, axis=1); w = w / np.maximum(d, 1e-6)[:, None]; e = d * (1 + .7 * (1 - (w * u).sum(1)) + .35 * (1 - w @ t0)) + .35 * arc[i]; k = e.argmin(); best = min(best, (e[k], i, tuple(c[k]), tuple(u[k]), t['id'], float(width(t, c[k:k + 1])[0])))
        if len(best) < 2: s.report.append(f"{row['id']}: no nerve to come from"); return None
        i, b, u, pid = best[1], np.array(best[2]), np.array(best[3]), N.nerve(best[4]); t0 = go[I.index(i)]; p, n = p[i:], n[i:]; e = unit(p[0] - b); q = s.way(b, unit(u + .4 * e), p[0] - 3.5 * n[0], unit(t0 + .5 * e), free=2)
        d, m = s.S.tree.query(q[:-1]); z = np.where(d < 9, s.zoned(row, sg, q[:-1]), -1); low = (z < 0)[:, None]                                        # on its way up it can give off twigs as soon as it lies under the skin of its own area
        j = N.lay(np.where(low, q[:-1], s.B.v[m]), np.where(low, 0, s.B.n[m]), -1, z, pid, true=q[:-1], t=unit(np.gradient(q, axis=0))[:-1]); N.rad[j[0]] = best[5]; k = N.lay(p, n, j[-1], s.zoned(row, sg, p, 40), pid); N.t[k[0]] = N.go[k[0]] = 0; return k

    def sow(s):
        """every row: its nerves, its courses from the plates and by rule"""
        s.rooms = {k: cKDTree(s.B.v[s.zone == k]) for k in np.unique(s.zone)}
        for r in s.rows:
            for sg in (1, -1):
                s.N.tag = f"skin|{r['id']}|{'left' if sg > 0 else 'right'}"
                for q in [dict(r, area=[f"{r['strip']} {re.match('T[0-9]+', t['name'])[0]}"], tubes=[re.escape(t['name'])]) for t in s.mine(r, sg)] if 'strip' in r else [r]:      # chest nerves: each with its own strip
                    s.first = s.N.lines; s.tubes(q, sg)
                    for k, name in q.get('courses', []):
                        for line in P[k]['lines'][name]: s.lay(q, sg, *s.course(k, sg, line))
                    if q.get('rule'): getattr(s, q['rule'])(q, sg)

    # ------------------------------------------------------------ courses by rule, where no plate can be laid on this body
    def ribs_side(s, r, sg):
        """each side branch of a rib nerve parts under the skin into one that runs on forward, from the end of the drawn nerve, and one that turns back (Fig. 820)"""
        E = s.B.E['trunk', sg]; half = lambda z: np.interp(z, s.B.zs, E[:, 1])
        for t in s.mine(r, sg):
            p = along(t['p'], 2.); near = np.flatnonzero(s.S.tree.query(p)[0] < 9); a, e = p[near[0] if len(near) else -1], p[-1]; f = abs(e[0] - MID) / half(e[2]); fr = [e] + [s.spot(sg, e[2] - 9 * k, f + (.47 - f) * k / 3, False) for k in (1, 2, 3)]; bk = [a] + [s.spot(sg, a[2] - d, g, True) for d, g in ((5, .97), (8, .88), (14, .78))]
            for way in (fr, bk): s.lay(dict(r, tubes=[re.escape(t['name'])]), sg, *s.over(way), join=9.)

    def ribs_front(s, r, sg):
        for t in s.mine(r, sg):
            e = t['p'][-1]; x = abs(e[0] - MID); E = s.B.E['trunk', sg]; f0 = x / np.interp(e[2], s.B.zs, E[:, 1]); s.lay(r, sg, *s.over([s.spot(sg, e[2] + o, f, False) for o, f in ((0, f0), (-3, f0 - .035), (-9, f0 - .02), (-13, f0 + .07), (-18, max(f0 + .24, .44)))]))

    def back_chest(s, r, sg):
        """T1 to T6 come out beside the spines, T7 to T12 in line with the angles of the ribs; each runs outwards and down in its own strip (Fig. 801)"""
        q = s.B.v[s.zone == s.zones(r, sg)[0]]; E = s.B.E['trunk', sg]; h = q[:, 2] + 25 * np.abs(q[:, 0] - MID) / np.interp(q[:, 2], s.B.zs, E[:, 1]); lo, hi = np.percentile(h, (3, 97))
        for t in s.mine(r, sg): f0, f1 = (.09, .74) if int(re.match('T([0-9]+)', t['name'])[1]) <= 6 else (.3, .72); s.lay(r, sg, *s.over([s.spot(sg, hi + (lo - hi) * (.22 + .45 * g) - 25 * (f0 + (f1 - f0) * g), f0 + (f1 - f0) * g, True) for g in (0, .33, .66, 1)]), join=0)

    def back_loins(s, r, sg):
        """L1 to L3 cross the crest of the hip bone some 7 cm from the middle and run down over the buttock (Fig. 801)"""
        for t in s.mine(r, sg):
            k = int(t['name'][1]); z = s.B.mark['crest'] - 6; f0 = {1: .66, 2: .57, 3: .48}[k]; f1 = {1: .84, 2: .68, 3: .46}[k]; z1 = {1: 800, 2: 790, 3: 820}[k]; s.lay(dict(r, tubes=[re.escape(t['name'])]), sg, *s.over([s.spot(sg, z + (z1 - z) * g, f0 + (f1 - f0) * g, True) for g in (0, .33, .66, 1)]), join=0)

    def neck_back(s, r, sg):
        """C3 (third occipital), C4 and C5 come out close beside the spines"""
        for t in s.mine(r, sg):
            k = int(t['name'][1]); z = t['p'][-1][2]; a, b, c = {3: ((z + 8, 9), (z + 38, 13), (z + 62, 12)), 4: ((z - 8, 8), (z - 10, 26), (z - 14, 44)), 5: ((z - 16, 8), (z - 22, 28), (z - 30, 50))}[k]
            w = [s.B.v[(lambda m: m[np.abs(s.B.x[m] - x).argmin()])(np.flatnonzero((s.B.side == sg) & (np.abs(s.B.z - h) < 4) & (s.B.n[:, 1] > .1) & (s.B.v[:, 1] > -75)))] for h, x in (a, b, c)]; s.lay(dict(r, tubes=[re.escape(t['name'])]), sg, *s.over(w), join=0)

    def palm(s, r, sg):
        """the branch for the skin of the palm leaves above the wrist and crosses it over the band (Fig. 811)"""
        B = s.B; w = B.mark['wrist']; m = np.flatnonzero((B.side == sg) & np.isin(B.region, (ARM, HAND)) & (B.v[:, 1] < -90)); x = r['palmX']; pts = []
        for h, o in zip((22, 0, -22, -42), x):
            k = m[np.abs(B.z[m] - w - h) < 3]; k = k[B.n[k, 1] < -.2]; lo, hi = B.x[k].min(), B.x[k].max(); pts.append(B.v[k[np.abs(B.x[k] - lo - o * (hi - lo)).argmin()]])
        s.lay(r, sg, *s.over(pts), join=0)

    def scrotum(s, r, sg):
        """on from the end of the drawn nerve, beside the spermatic cord, to the outer side of the scrotum and forward on it (Gray p. 952)"""
        v = s.B.v[s.zone == s.zones(r, sg)[0]]; s.lay(r, sg, *s.over([v[np.linalg.norm(v - [MID + x * sg, y, z], axis=1).argmin()] for x, y, z in ((38, -138, 707), (31, -158, 701), (15, -167, 695))]), join=0)

    def perineum(s, r, sg):
        """the two posterior scrotal branches, an inner and an outer one, go on from the end of the drawn branch over the back of the scrotum (Gray p. 968)"""
        v = s.B.v[s.zone == s.zones(r, sg)[0]]; low = v[v[:, 1] < -125][:, 2].min()
        for w in ((4, 5, 6), (9, 15, 19)): s.lay(r, sg, *s.over([v[np.linalg.norm(v - [MID + x * sg, y, low + h], axis=1).argmin()] for x, y, h in zip(w, (-130, -140, -149), (54, 28, 5))]), join=0)

    def zygoma(s, r, sg):
        """the zygomatic nerve has no tube on the map. It leaves the maxillary nerve behind the eye socket, runs forward on the outer wall of the socket and parts: one branch goes through
        the cheekbone to the temple and comes to the skin 25 mm above its arch, the other goes through it to the cheek (Gray pp. 889 to 890). The holes in the bone lie by rule"""
        N = s.N; t = s.mine(r, sg)[0]; eye = s.way.eyes[(1 - sg) // 2]; v, f = body.geom.mesh(body.bp3d.find(f"{'Left' if sg > 0 else 'Right'} zygomatic bone")); out = np.array([sg, 0, 0.])
        def hole(o, d): o, d = np.array(o, float), unit(np.array(d, float)); a = o + d * body.geom.rays(v, f, o, d)[1][0]; return a - 1.6 * d, a + d * (body.geom.rays(v, f, a + .05 * d, d)[1][0] + 2)
        c = along(t['p'], 2.); u = unit(np.gradient(c, axis=0)); k = np.linalg.norm(c - eye - [0, 26, -5], axis=1).argmin(); a, a2 = hole(eye + [0, 13.5, -4], out); b, b2 = hole(eye + [sg * 4, 9, -13], out + [0, -.35, -.35])
        w = s.way(c[k], u[k], a, unit(out + [0, -1, 0]), keep=1.2, skin=3.); j = N.lay(w, 0, -1, -1, N.nerve(t['id']), true=w); N.rad[j[0]] = float(width(t, c[k:k + 1])[0])
        for name, hang, m in (('temple', j[-1], [a2]), ('cheekbone', j[len(j) // 2], [b, b2])):        # zone -2: a canal in the bone, from which nothing is pushed out
            p, n = s.course(784, sg, P[784]['lines'][name][0]); w = bow([N.p[hang], *m, p[0] - 3.5 * n[0]], 2.)[1:-1]; i = N.lay(w, 0, hang, -2, N.nerve(t['id']), true=w); N.lay(p, n, i[-1], s.zoned(r, sg, p, 40), N.nerve(t['id']))

    def seat(s, r, sg):
        """the branch to the back passage ends in the ring of skin round it"""
        B = s.B; t = s.mine(dict(r, tubes=['.*back passage']), sg)[0]; e = t['p'][-1]; m = np.flatnonzero((B.side == sg) & (np.linalg.norm(B.v - e - [0, 0, -14], axis=1) < 34) & (B.n[:, 2] < .1))
        for dy in (-14, 10):
            q = B.v[m[np.linalg.norm(B.v[m] - e - [sg * 6, dy, -16], axis=1).argmin()]]; q2 = B.v[m[np.linalg.norm(B.v[m] - e - [sg * 13, 2 * dy, -16], axis=1).argmin()]]; s.lay(dict(r, tubes=['.*back passage']), sg, *s.over([q, q2]), join=0)
