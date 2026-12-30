"""The branches into the muscles. Where a source names one nerve for a muscle, one stem leaves it at a slant, reaches the muscle where a source says
the nerve goes in, or else near its middle on the side of the nerve, and parts inside into two to six twigs along the fibers. Muscles that lie across
several nerves (between the ribs, in the belly wall, along the spine) get their twigs straight from those nerves."""
import re

import numpy as np
from scipy.spatial import cKDTree

import flesh
import table
from areas import MID
from grow import _cost, _near, unit
from skin import along


def spread(rng, q, n, first=None):
    """n points of the cloud q as far from one another as can be"""
    d = np.linalg.norm(q - (q[rng.integers(len(q))] if first is None else first), axis=1); out = []
    for _ in range(n): k = int((d * rng.uniform(.92, 1, len(d))).argmax()); out.append(k); d = np.minimum(d, np.linalg.norm(q - q[k], axis=1))
    return out


def belly(b):
    """which points of a muscle lie in its fleshy part: the stretch around its stoutest place that holds at least 0.3 times as much flesh as there"""
    k = np.minimum((b['s'] * 24).astype(int), 23); a = np.convolve(np.pad(np.bincount(k, b['d'], 24), 1, 'edge'), [.25, .5, .25], 'valid'); thin = np.flatnonzero(a < .3 * a.max()); m = a.argmax(); return (k > max(thin[thin < m], default=-1)) & (k < min(thin[thin > m], default=24))


class Within:
    """the inside of a body: brings a line back in where it would leave"""
    def __init__(s, q, step): s.q, s.tree, s.step = q, cKDTree(q), step
    def onto(s, p):
        d, i = s.tree.query(p, 4); w = np.clip(d[:, 0] / s.step - .75, 0, 1)[:, None]; k = 1 / (d + .3); k /= k.sum(1, keepdims=True); return p * (1 - w) + (s.q[i] * k[..., None]).sum(1) * w
    def gap(s, p):
        """how far a line strays from the body once it has come into it, in steps of its grid"""
        d = s.tree.query(along(p, .7))[0] / s.step; return float(d[int((d < 1).argmax()):].max())


class Muscles:
    def __init__(s, N, way, T, rows):
        s.N, s.way, s.T, s.rows = N, way, T, [r for r in rows if r['kind'] == 'muscle']; s.zone = 1000; s.report = []; s.done = {}; s.lines = {}; s.stem = {}; s.bare = 0

    def nerves(s, row, sd, name):
        """the tubes a muscle's branch may leave"""
        for pat, tubes in row.get('heads', {}).items():
            if re.search(pat, name): break
        else: tubes = row['tubes']
        if tubes[0][0][0] == '@': j = s.stem[f'{sd}-{tubes[0][0][1:]}']; return [dict(p=s.N.p[j], id=s.N.ids[s.N.part[j[0]]], up=j)]      # from the branch that has been laid to another muscle
        return [t for t in s.T if t['side'] in (sd, None) and any(t['part'] == p and re.fullmatch(x, t['name']) for p, x in tubes)]

    def run(s):
        bad = table.dead(s.rows, s.T)
        for r in s.rows:
            for sd in (('left', 'right') if r['sides'] == 2 else (None,)):
                pid = (sd + '-' if sd else '') + r['id']; B = [b for b in flesh.flesh(pid) if not re.search(r.get('skip', '(?!)'), b['name'])]; n0 = s.N.n; s.N.tag = f"muscle|{pid}|{sd or ''}"      # some pieces have no name: the pattern for "none" must not fit them
                if r.get('count'): [b.update(name=f"{b['name']} @{k + 1}") for k, b in enumerate(sorted(B, key=lambda b: -abs(b['q'][:, 0].mean() - MID)))]                                       # four bodies under one name, counted from the thumb
                elif len({b['name'] for b in B}) < len(B): y = np.array([b['q'][:, 1].mean() for b in B]); [b.update(name=b['name'] + (' @front' if v < y.mean() else ' @rear')) for b, v in zip(B, y)]
                if 'pulley' in r: [b.update({k: b[k][np.abs(b['q'][:, 0] - MID) < r['pulley']] for k in 'qtsd'}) or b.update(s=(b['s'] - b['s'].min()) / np.ptp(b['s'])) for b in B if 'superior oblique' in b['name']]                                              # beyond its pulley this muscle is tendon
                bad += [f'{pid}: {f}' for f in [f for x in r.get('heads', {}) for f in table.forms(x)] if not any(re.search(f, b['name']) for b in B)]
                if r['mode'] == 'many': s.many(r, sd, B)
                else:
                    for b in B:
                        if b['vol'] < .03 * max(x['vol'] for x in B): continue                                                    # the tendon between the two bellies of the digastric
                        s.one(r, sd, b, len(B))
                        if 'also' in r: s.one(dict(r, tubes=r['also']), sd, b, len(B) + 1)
                s.done[pid] = s.N.n - n0
        if bad: raise SystemExit('patterns of table.py that fit nothing: ' + '; '.join(bad))

    def side(s, sd, q): return sd or ('left' if q[:, 0].mean() > MID else 'right')

    # ---------------------------------------------------------------- one nerve, one stem
    def one(s, r, sd, b, heads):
        N = s.N; q, sh, fib, step = b['q'], b['s'].copy(), b['t'], b['step']; T = s.nerves(r, s.side(sd, q), b['name'])
        if not T: s.report.append(f"{r['id']}: no nerve"); return
        up = 1 if r.get('rear') else 2
        if q[sh < .2][:, up].mean() < q[sh > .8][:, up].mean(): sh = 1 - sh                                          # 0 is the upper end, or the rear one
        soft = belly(b); lo, hi = r.get('at', (.25, .5)); a0, a1 = (0, 1) if 'at' in r else np.percentile(sh[soft], (3, 97)); sh = (sh - a0) / (a1 - a0)       # a share given by a source counts from end to end, the rule along the fleshy part
        P = [along(t['p'], 3.) for t in T]; ids = np.repeat([t['id'] for t in T], [len(p) for p in P]); first = np.repeat(np.arange(len(P)), [len(p) for p in P]); U = np.vstack([unit(np.gradient(p, axis=0)) for p in P]); P = np.vstack(P); deep = s.way.bone(P)[0]; wall = 200. * (deep < .2)
        if 'dive' in r: k = int((deep < -1).argmax()); wall[:max(k - 1 - round(r['dive'] / 3), 0)] = wall[k - 1:] = 1e4                                                    # it leaves within so many millimeters before the nerve goes into the bone
        c = 260 * np.maximum(np.maximum(lo - sh, sh - hi), 0) * max(1, np.ptp(q, axis=0).max() / 150) + 1.5 * b['d'] + 1e3 * ~soft + (6 * (q[:, 2] - q[:, 2].min()) if r.get('below') else 0); near = np.argsort(c)[:max(60, int((c < c.min() + 12).sum()))]
        w = q[near][:, None] - P[None]; l = np.linalg.norm(w, axis=2) + 1e-6; k = l * (1 + 3 * (1 - (w * U).sum(2) / l)) + wall; m = near[(c[near] + k.min(1) / 2.65).argmin()]; i = k[np.flatnonzero(near == m)[0]].argmin()   # it leaves upstream, at a slant of about 40 degrees where it can
        e, a, ta, pid, far = q[m], P[i], U[i], ids[i], float(np.linalg.norm(q[m] - P[i])); s.zone += 1; f = fib[m]; go = unit(e - a); size = b['vol'] ** (1 / 3); n = int(np.clip(round(1.6 * b['vol'] ** .3), 2, 6 if heads == 1 else 4)); via = r.get('via')
        on = T[0].get('up'); up = -1 if on is None else int(on[np.linalg.norm(N.p[on] - a, axis=1).argmin()])
        P1 = s.route(a, ta, e, unit(go + .8 * f * np.sign(f @ go or 1)), via, r, sd, q) if far > 2.5 else np.array([a, e]); j = N.lay(P1[1:] if up >= 0 else P1, 0, up, s.zone, N.nerve(pid), true=P1[1:] if up >= 0 else P1); s.stem[(sd + '-' if sd else '') + r['id']] = j; N.zone[j[:len(j) // 2]] = -1                        # twigs may part from the second half of the stem
        if far < 18 and up < 0:                                                                                                    # the nerve runs along the muscle: more twigs may leave it higher up
            near = (cKDTree(q).query(P)[0] < 20) & (wall < 1)
            for f in range(len(T)): on = np.flatnonzero(first == f); up = on[:np.linalg.norm(P[on] - a, axis=1).argmin() + 1]; up = up[near[up]]; len(up) > 1 and N.lay(P[up], 0, -1, s.zone, N.nerve(ids[up[0]]), true=P[up], t=U[up], kind=N.TUBE)
        rad = float(np.clip(.24 * size, .22, .8)); s.tree(b, n, s.zone, rad, e); s.lines.setdefault((sd + '-' if sd else '') + r['id'], []).append((pid, float(far)))

    def route(s, a, ta, e, te, via, r, sd, q):
        """from the nerve to the muscle; named arteries show the way where a source says that the nerve keeps to them"""
        if r.get('below'):                                                                                             # down the groove on the inner face of the jaw, under the hind edge of the muscle, and forward below it (Gray p. 897)
            k = (np.abs(q[:, 0] - MID) > np.percentile(np.abs(q[:, 0] - MID), 80)) & (q[:, 1] > np.percentile(q[:, 1], 70)); m = q[k][q[k, 2].argmin()] - [0, 0, 2.]; t = unit(unit(m - a) + unit(e - m)); return along(np.vstack([s.way(a, ta, m, t, keep=1.8, skin=3.), s.way(m, t, e, te, keep=1.8, skin=3.)[1:]]), 3.5)
        if not via: return s.way(a, ta, e, te, keep=1.8, skin=3.)
        L = np.vstack([s.artery(x, sd) for x in via]); i = np.linalg.norm(L - a, axis=1).argmin(); k = np.linalg.norm(L - e, axis=1).argmin(); m = L[min(i, k):max(i, k) + 1]; m = m[::-1] if i > k else m; m = m + unit(e - a) * 0 + np.array([1.5, -1.5, 0]); g = np.linalg.norm(m - a, axis=1) > 8; m = m[g & (np.linalg.norm(m - e, axis=1) > 8)]
        p = np.vstack([a, along(m, 6.)[::2], e]) if len(m) > 3 else np.array([a, e]); p = along(p, 3.)
        for _ in range(60): p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        return along(p, 3.5)

    def artery(s, name, sd):
        from body import geom
        return geom.vessel(f'{sd} {name}')

    def tree(s, b, n, zone, rad, e):
        """twigs inside one body of a muscle, from what has been laid for this zone"""
        N = s.N; q, fib = b['q'], b['t']; ok = np.flatnonzero((b['s'] > .07) & (b['s'] < .93) & (b['d'] > .25 * np.percentile(b['d'], 80)) & belly(b)); ok = ok[s.way.under(q[ok])[0] > 1.2]; ok = ok if len(ok) > 2 * n else np.arange(len(q)); k = ok[spread(N.rng, q[ok], n, first=e)]; W = Within(q, b['step']); s.sprout(q[k], fib[k], zone, W, max(2.5, min(6., b['vol'] ** (1 / 3) * 1.5)), (rad / .1) ** 2 / n)

    def sprout(s, ends, fib, zone, W, step, big, fork=2.2):
        """reach each end in turn, the farthest first, from the place that lets the twig go on forward. One that would have to cross a gap, such as the
        one between the eyelids, waits until twigs from both sides of it are there; one that finds no way past a hollow organ is left out"""
        N = s.N; z = np.full(len(ends), zone); d = np.full(len(ends), 1e12); _near(ends, z, N.p[:N.n], N.zone[:N.n], d); left = np.ones(len(ends), bool); late = ~left; o = np.empty(N.cap)
        while left.any():
            k = int(np.where(left, np.where(late, d * 1e-9, d), -1).argmax()); left[k] = False
            if d[k] > 1e11: continue
            if len(o) < N.n: o = np.empty(N.cap)
            _cost(ends[k], np.zeros(3), zone, N.p[:N.n], N.nor[:N.n], N.t[:N.n], N.zone[:N.n], N.busy[:N.n], fork, 0., o[:N.n], N.go[:N.n], -2.); best = None
            for i in np.argsort(o[:N.n])[:40]:
                if o[i] > 1e8 or (best and np.linalg.norm(N.p[i] - best[3], axis=1).min() < 2.5): continue
                P, l = s.twig(N.p[i], N.t[i], ends[k], fib[k], W, step); P = s.way.clear(P) if W is None and l >= 1.5 else P; g = 0 if l < 1.5 else W.gap(np.vstack([N.p[i], P])) if W is not None else -s.way.hollow(P)[0].min() / 2; best = (g, int(i), P, [*(best[3] if best else []), N.p[i]], l) if best is None or g < best[0] else (*best[:3], [*best[3], N.p[i]], best[4])
                if g < 1.6 or len(best[3]) > 5: break
            g, i, P, _, l = best
            if l < 1.5: continue
            if g >= 1.6 and not late[k]: left[k] = late[k] = True; continue
            if g >= 1.6 and W is None: s.bare += 1; continue
            p = N.p[i].copy(); q = P if W is None else s.way.clear(P); P = P if np.linalg.norm(q - P, axis=1).max() > 5 else q; j = N.lay(P, 0, i, zone, N.part[i], true=P); N.big[j[-1]] = big; _near(ends, z, P, N.zone[j], d); c = np.linalg.norm(N.p[:N.n] - p, axis=1); c = (c < 2.5 * step) & (N.zone[:N.n] == zone); N.busy[:N.n][c] += step

    def twig(s, p, t, end, fib, W, step):
        """from the place p, where the line runs along t, to its end, which it reaches along the fibers; and how far that is"""
        w = end - p; l = np.linalg.norm(w)
        if l < 1.5: return None, l
        rng = s.N.rng; e = w / l; f = fib * np.sign(fib @ e or 1); u0 = unit(e + .8 * t) if t @ e > -.5 else e; u1 = unit(e + .9 * f); m = max(2, int(np.ceil(l / step))); x = np.linspace(0, 1, m + 1)[1:, None]
        P = (2 * x ** 3 - 3 * x ** 2 + 1) * p + (x ** 3 - 2 * x ** 2 + x) * l * u0 + (3 * x ** 2 - 2 * x ** 3) * end + (x ** 3 - x ** 2) * l * u1; g = unit(np.cross(e, rng.normal(size=3))); y = x[:, 0]; P += (l * .05 * rng.uniform(.3, 1) * np.sin(np.pi * y) * np.sin(np.pi * rng.uniform(1, 2.4) * y + rng.uniform(0, 6)))[:, None] * g
        if W is not None:
            for _ in range(2): P += (W.onto(P) - P) * np.clip(x / .4, 0, 1); q = np.vstack([p, P]); P[:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        return P, l

    # ---------------------------------------------------------------- many nerves
    def many(s, r, sd, B):
        """twigs straight from the nerves that run along the muscle"""
        N = s.N
        for side in ((sd,) if sd else ('left', 'right')):
            own = [b if sd or np.abs(b['q'][:, 0].mean() - MID) > .25 * np.ptp(b['q'][:, 0]) else dict(b, **{k: b[k][(b['q'][:, 0] > MID) == (side == 'left')] for k in 'qtds'}) for b in B]      # a muscle across the middle: each nerve its own half
            own = [b for b in own if len(b['q']) > 5 and s.side(sd, b['q']) == side]
            if not own: continue
            T = s.nerves(r, side, own[0]['name'])
            if not T: s.report.append(f"{r['id']}: no nerve"); continue
            s.zone += 1; of = np.repeat(np.arange(len(own)), [len(b['q']) for b in own]); q = np.vstack([b['q'] for b in own]); fib = np.vstack([b['t'] for b in own]); dep = np.concatenate([b['d'] / max(np.percentile(b['d'], 80), .5) for b in own]); near = r.get('near', 45.); m = cKDTree(q)
            L = [along(t['p'], 3.) for t in T]
            for t, p in zip(T, L): d = m.query(p)[0]; z = np.where(d < near, s.zone, -1); N.lay(p, 0, -1, z, N.nerve(t['id']), true=p, kind=N.TUBE)
            ok = np.flatnonzero((dep > .4) & np.concatenate([belly(b) | r.get('sheet', False) for b in own])); gap = r['gap']; k = N.rng.permutation(ok); d = cKDTree(np.vstack(L)).query(q[k])[0]; k = k[np.argsort(d < min(6., .3 * gap), kind='stable')]; keep = [k[of[k] == b][0] for b in np.unique(of[k])]; C = q[keep]      # one end in every body first, then `gap` apart; places some way off the nerve before those close to it; a sheet of the belly wall has no tendon at its upper and lower edge
            for i in k:
                if ((C - q[i]) ** 2).sum(1).min() > gap ** 2: C = np.vstack([C, q[i]]); keep.append(i)
            s.sprout(q[keep], fib[keep], s.zone, Within(q, max(b['step'] for b in own)) if r.get('stay') else None, 4., 1.5); s.lines.setdefault((sd + '-' if sd else '') + r['id'], []).extend((t['id'], 0.) for t in T)
