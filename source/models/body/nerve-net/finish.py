"""From the grown net to the threads that are drawn: thickness, depth under the skin, smooth curves, as few points as they need."""
import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from grow import unit


def loads(N):
    """how many ends lie beyond each point"""
    n = N.n; kids = np.bincount(N.up[:n][N.up[:n] >= 0], minlength=n); load = np.where((kids == 0) & (N.kind[:n] == N.DRAWN), N.big[:n], 0.); up = N.up
    for i in range(n - 1, -1, -1):
        if up[i] >= 0: load[up[i]] += load[i]                                                       # a point always comes after the one it hangs on
    return np.maximum(load, 1), kids


def beyond(N, true):
    """how far it is from each point to the farthest end beyond it"""
    n = N.n; up = N.up; out = np.zeros(n); g = np.where(up[:n] >= 0, np.linalg.norm(true - true[np.maximum(up[:n], 0)], axis=1), 0)
    for i in range(n - 1, -1, -1):
        if up[i] >= 0: out[up[i]] = max(out[up[i]], out[i] + g[i])
    return out


def ease(x, up, own, rounds, weight=.5):
    """even out a value along the threads (own: the points that may change)"""
    x = x.copy(); has = up >= 0; n = len(x)
    for _ in range(rounds):
        s = np.where(has, x[np.maximum(up, 0)], x); c = np.ones(n); np.add.at(s, up[has], x[has]); np.add.at(c, up[has], 1.); x = np.where(own, (1 - weight) * x + weight * s / c, x)
    return x


def settle(N, skin, bone, load, tip=1.0, trunk=4.6):
    """where every point really runs: stems in the fat under the skin, twigs rising to it, never deeper than half way to the bone"""
    n = N.n; own = np.isnan(N.true[:n, 0]); depth = tip + (trunk - tip) * np.clip(np.log2(load) / 5.5, 0, 1); p, nor = N.p[:n], N.nor[:n]
    fixed = ~own; q = N.true[:n].copy(); depth[fixed] = np.clip(np.nansum((p[fixed] - q[fixed]) * nor[fixed], 1), 0, 12); d = ease(depth, N.up[:n], own, 14); room = np.full(n, 99.)
    b = bone(p[own] - nor[own] * 1.0)[0]; room[own] = np.clip(.5 * (b + 1.0), .5, 99); thin = thickness(skin, p[own], nor[own]); room[own] = np.minimum(room[own], np.maximum(.42 * thin, .5)); d = np.where(own, np.minimum(d, room), d); d = np.where(own, np.clip(ease(d, N.up[:n], own, 3), .5, 9), d)
    q[own] = p[own] - nor[own] * d[own, None]; return q


def thickness(S, p, n):
    """how far it is through the body to the other side, as far as 12 mm (ears, webs, wings of the nose)"""
    out = np.full(len(p), 12.)
    for h in (2., 4., 6., 9.):
        c = p - n * h; _, i = S.tree.query(c); far = ((S.n[i] * n).sum(1) < -.2) & (((c - S.v[i]) * S.n[i]).sum(1) > -1.2 * h); out = np.where(far & (out > 11.9), h + np.maximum(-((c - S.v[i]) * S.n[i]).sum(1), 0), out)
    return out


OWN = 'nerves-of-the-heart', 'solar-plexus', 'nerves-of-the-bowel', 'nerves-of-the-pelvis'        # the four parts with a small body of their own
STEP = np.array([.6, 1.2, 2., 3., 4.2, 5.8, 7.8, 10., 13.])                                      # how far a thread may step aside (mm)


@nb.njit(cache=True)
def _keep(p, tol, turn, most):
    """which points of a line to keep: none of the others may lie further than tol from the line, no corner may be sharper than turn (cosine), and no
    piece longer than most, since a tap on the page finds the nearest point"""
    n = len(p); keep = np.zeros(n, np.bool_); keep[0] = keep[n - 1] = True; a = 0
    while a < n - 1:
        b = a + 1
        while b + 1 < n:
            c = b + 1; w = p[c] - p[a]; l = np.sqrt((w * w).sum()) + 1e-9; ok = l < most
            if not ok: break
            for i in range(a + 1, c):
                e = p[i] - p[a]; t = (e * w).sum() / l; h = (e * e).sum() - t * t
                if h > tol * tol: ok = False; break
            if ok:
                u = p[a + 1] - p[a]; v = p[c] - p[c - 1]
                if (u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-12) < turn: ok = False
            if not ok: break
            b = c
        keep[b] = True; a = b
    return keep


@nb.njit(cache=True)
def _unkink(s, most, rounds, arm=5.):
    """round off the sharp corners of a line: only the points beside them move, until it turns by less than `most` degrees between the stretches of `arm` mm before and after"""
    n = len(s); w = np.zeros(n); lo = np.zeros(n, np.int64); hi = np.zeros(n, np.int64)
    for _ in range(rounds):
        top = 0.
        for i in range(1, n - 1):
            l = i - 1; h = i + 1
            while l > 0 and ((s[i] - s[l]) ** 2).sum() < arm * arm: l -= 1
            while h < n - 1 and ((s[i] - s[h]) ** 2).sum() < arm * arm: h += 1
            a, b = s[i] - s[l], s[h] - s[i]; c = (a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12); w[i] = min(max((np.degrees(np.arccos(min(max(c, -1.), 1.))) - most) / 25., 0.), 1.); top = max(top, w[i]); lo[i] = l; hi[i] = h
        if top == 0: break
        v = w.copy()
        for i in range(1, n - 1):
            if w[i] > 0:
                for j in range(max(lo[i], 1), min(hi[i], n - 2) + 1): v[j] = max(v[j], w[i] * (1 - .55 * abs(j - i) / max(i - lo[i], hi[i] - i)))
        o = s.copy()
        for i in range(1, n - 1): s[i] = o[i] + .5 * v[i] * ((o[i - 1] + o[i + 1]) / 2 - o[i])
    return s


@nb.njit(cache=True)
def _across(s, far=36., share=.5):
    """take out hairpins: where a line comes back close to a place it has passed, the points between run straight across"""
    n = len(s); g = np.zeros(n)
    for _ in range(6):
        for i in range(1, n): d = s[i] - s[i - 1]; g[i] = g[i - 1] + np.sqrt((d * d).sum())
        best = share; a = b = -1
        for i in range(n - 2):
            for j in range(i + 2, n):
                l = g[j] - g[i]
                if l > far: break
                if l < 3: continue
                d = s[j] - s[i]; c = np.sqrt((d * d).sum()) / l
                if c < best: best = c; a = i; b = j
        if a < 0: break
        p, q, u, v = s[a].copy(), s[b].copy(), g[a], g[b]
        for k in range(a + 1, b): s[k] = p + (q - p) * (g[k] - u) / (v - u)
    return s


def rounded(p):
    """two more points between any two of a line, on a smooth curve through all of them, and the place of each in the old count"""
    n = len(p)
    if n < 3: return p, np.arange(n, dtype=float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); e = np.diff(q, axis=0); d = np.maximum(np.linalg.norm(e, axis=1), 1e-3)[:, None] ** .5; a, b, c = d[:-2], d[1:-1], d[2:]; v = e / d
    m0 = b * (v[:-2] - (q[2:-1] - q[:-3]) / (a + b) + v[1:-1]); m1 = b * (v[1:-1] - (q[3:] - q[1:-2]) / (b + c) + v[2:]); out = np.zeros((3 * n - 2, 3)); out[::3] = p
    for k in (1, 2): u = k / 3; out[k::3] = (2 * u ** 3 - 3 * u ** 2 + 1) * p[:-1] + (u ** 3 - 2 * u ** 2 + u) * m0 + (3 * u ** 2 - 2 * u ** 3) * p[1:] + (u ** 3 - u ** 2) * m1
    return out, np.arange(3 * n - 2) / 3


def threads(N, true, load, push, wide, reach, bone, under, r_tip=.10, most=1.5, tol=.07, turn=18., piece=9.):
    """the lines that are drawn. At a fork the branch with more ends goes on in the same thread, unless it turns back sharply; the other starts a new one on it.
    push: how far a point has to give way to bone and skin. wide: half the width of the nerve on whose middle line a point lies.
    reach: the way from a point to the nerves as they are drawn. bone: the true distance to the bones. under: how deep a point lies under the skin, and the way out"""
    n = N.n; far = beyond(N, true); up = N.up[:n]; drawn = N.kind[:n] == N.DRAWN; kids = [[] for _ in range(n)]
    for i in np.flatnonzero(drawn & (up >= 0)): kids[up[i]].append(i)
    heads = [i for i in np.flatnonzero(drawn) if up[i] < 0 or not drawn[up[i]]]; P, R, S, I, at = [], [], [], [], 0; todo = [(i, up[i]) for i in heads]; c = np.cos(np.radians(turn)); of = []
    while todo:
        i, h = todo.pop(); line = [h] if h >= 0 else []
        while True:
            line.append(i); k = kids[i]
            if not k: break
            if len(k) > 1: b = unit(true[i] - true[line[max(len(line) - 4, 0)]]); k = sorted(k, key=lambda j: -load[j] * max(1 + unit(true[j] - true[i]) @ b, .1) ** 2); todo += [(j, i) for j in k[1:]]
            i = k[0]
        line = np.array(line)
        if len(line) < 2: continue
        q = true[line]; g = np.linalg.norm(np.diff(q, axis=0), axis=1); ok = np.r_[True, g > 1e-6]; line, q = line[ok], q[ok]
        if len(q) < 2: continue
        P.append((line, q))
    ends = [line[-1] for line, _ in P]; tips = set(ends); goal = {}                               # a cord that was laid to another line or nerve: the point it goes to
    for (line, _), near in zip(P, cKDTree(N.p[:n]).query(N.p[ends], 6, distance_upper_bound=.05)[1]):
        to = [j for j in near if j < n and j not in tips and j not in line]
        if to: goal[line[-1]] = to[0]

    def trim(line, s):
        """a hook at the end is cut off if nothing hangs on it"""
        g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
        for i in range(max(2, len(s) - 7), len(s) - 1):
            if line[-1] not in goal and g[-1] - g[i] < 16 and unit(s[i] - s[i - 2]) @ unit(s[-1] - s[i]) < .25 and all(len(kids[j]) < 2 for j in line[i:-1]): return line[:i + 1], s[:i + 1]
        return line, s
    where = true.copy()                                                                           # children start where their parent's line now runs
    for k, (line, s) in enumerate(P):
        s = s.copy(); s[0] = where[line[0]] if drawn[line[0]] or N.kind[line[0]] == N.TUBE else s[0]
        s = _across(s)
        for _ in range(3): s[1:-1] = (s[:-2] + 2 * s[1:-1] + s[2:]) / 4
        line, s = trim(line, _unkink(s, 34., 150)); where[line[1:]] = s[1:]; P[k] = line, s
    m = np.flatnonzero(drawn & (up >= 0)); free = (N.zone[m] != -2)[:, None]                       # -2: in a canal of the bone
    for last in (0, 0, 0, 1):                                                                     # out of bone, hollow organs and skin, and smooth again
        q = where[m]
        for _ in range(3): q = q + push(q) * free
        where[m] = q
        for line, _ in P: s = _unkink(where[line], 55., 40) if last else _unkink(_across(where[line]), 40., 40); where[line[1:]] = s[1:]

    def aside(lines):
        """a thread that crosses a bone steps aside as a whole: of 16 ways across its course the shortest that leads clear of bone, organs and skin. Gives back the lines that moved"""
        Q, K, A = [], [], []
        for k in lines: s = where[P[k][0]]; g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]; x = np.arange(0, g[-1], .7); Q.append(np.stack([np.interp(x, g, s[:, c]) for c in range(3)], 1)); K.append(np.full(len(x), k)); A.append(x)
        Q, K, A = np.vstack(Q), np.concatenate(K), np.concatenate(A); bad = np.flatnonzero(bone(Q)[0] < -.1); C, runs = [], []; f = np.arange(16) * np.pi / 8; D = np.zeros((n, 3)); moved = set()
        for r in np.split(bad, np.flatnonzero((np.diff(bad) > 3) | (np.diff(K[bad]) != 0)) + 1) if len(bad) else []:
            own = np.flatnonzero(K[max(r[0] - 6, 0):r[-1] + 7] == K[r[0]]) + max(r[0] - 6, 0); t = unit(Q[own[-1]] - Q[own[0]]); e = unit(np.cross(t, np.eye(3)[np.abs(t).argmin()])); u = np.cos(f)[:, None] * e + np.sin(f)[:, None] * np.cross(t, e)
            q = Q[np.unique(np.linspace(max(r[0] - 1, own[0]), min(r[-1] + 1, own[-1]), 8).astype(int))]; C.append((q[None, None] + STEP[:, None, None, None] * u[None, :, None]).reshape(-1, 3)); runs.append((r, len(q), u))
        if not runs: return moved
        at = np.cumsum([0] + [len(c) for c in C]); C = np.vstack(C); d = bone(C)[0]; h = np.linalg.norm(push(C, -99.), axis=1)
        for (r, w, u), a, b in zip(runs, at[:-1], at[1:]):
            line = P[K[r[0]]][0]; s = where[line]; g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
            if N.zone[line[np.abs(g - (A[r[0]] + A[r[-1]]) / 2).argmin()]] == -2: continue
            cost = STEP[:, None] * (1 + 9 * (STEP[:, None] > .35 * g[-1])) + 4 * np.clip(.4 - d[a:b].reshape(len(STEP), 16, w).min(2), 0, 9) + 2 * h[a:b].reshape(len(STEP), 16, w).max(2); i, j = np.unravel_index(cost.argmin(), cost.shape); away = np.maximum(np.maximum(A[r[0]] - .7 - g, g - A[r[-1]] - .7), 0)
            x = np.clip(1 - away / (5 + 2.5 * STEP[i]), 0, 1); x = x * x * (3 - 2 * x) * np.clip(g / 3, 0, 1) * (np.clip((g[-1] - g) / 3, 0, 1) if line[-1] in goal else 1); D[line[1:]] += (STEP[i] * x[:, None] * u[j])[1:]; moved.add(K[r[0]])
        for k, (line, _) in enumerate(P):                                                         # what hangs on such a thread goes with it
            h = D[line[0]] if drawn[line[0]] else np.zeros(3)
            if h.any(): g = np.cumsum(np.linalg.norm(np.diff(where[line], axis=0), axis=1)); D[line[1:]] += h * (np.clip(1 - g / (5 + 2.5 * np.linalg.norm(h)), 0, 1) ** 2)[:, None]; moved.add(k)
        where[m] += D[m]
        for k in moved: line = P[k][0]; where[line[1:]] = _unkink(where[line], 55., 40)[1:]
        return moved
    for _ in range(3):                                                                            # and once more by true distances
        d, g = bone(where[m]); h = np.zeros((n, 3)); h[m] = g * np.clip(.4 - d, 0, 1.2)[:, None] * free; where[m] += h[m]
        for line, _ in P:
            if np.abs(h[line]).max() > .05: where[line[1:]] = _unkink(where[line], 55., 40)[1:]
        moved = aside(range(len(P)))
        if not moved or not aside(sorted(moved)): break
    for line, _ in P: where[line[1:]] = _unkink(_unkink(where[line], 50., 200), 50., 100, 3.)[1:]     # long corners first, then short ones
    where[m] += push(where[m], -99.) * free                                                       # the skin has the last word
    on = wide(np.array([where[line[0]] for line, _ in P]))
    go, run = np.zeros((n, 3)), np.zeros(n); root = np.unique([line[0] for line, _ in P if not drawn[line[0]] or up[line[0]] < 0]); go[root] = reach(where[root])  # a thread begins on its nerve as the page draws it
    for i in m: go[i] = go[up[i]]; run[i] = run[up[i]] + np.linalg.norm(where[i] - where[up[i]])
    fade = lambda d: np.clip(1 - d / 12, 0, 1)[:, None] ** 2; where += go * fade(run); lands = []
    for k, (line, _) in enumerate(P):                                                             # and a cord ends where the line or nerve it was laid to now runs
        j = goal.get(line[-1])
        if j is not None: q = where[j]; q = q if drawn[j] else q + reach(q[None])[0]; where[line[1:]] += (q - where[line[-1]]) * fade(run[line[-1]] - run[line[1:]]); lands.append(k)
    solid = np.flatnonzero((N.kind[:n] == N.TUBE) & np.isin(N.part[:n], [k for k, i in enumerate(N.ids) if i in OWN])); l = N.line[solid]; new = l[1:] != l[:-1]; tip = {**{i: -N.t[i] for i in solid[np.r_[True, new]]}, **{i: N.t[i] for i in solid[np.r_[new, True]]}}; D = np.zeros((n, 3))
    for line, _ in P:                                                                             # from the tip of a solid cord a thread goes on the way the cord points, and only then turns off; what hangs on it goes with it
        s = where[line]; g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]; h = D[line[0]] * np.clip(1 - g / min(12, g[-1]), 0, 1)[:, None] ** 2
        for j, q, r, w in ((line[0], s, g, 1), (goal.get(line[-1]), s[::-1], g[-1] - g[::-1], -1)):
            if j in tip: b = np.clip(1 - r / min(18, .7 * g[-1]), 0, 1); h += ((tip[j] - unit(q[np.searchsorted(r, 4).clip(1, len(r) - 1)] - q[0])) * (r * b * b)[:, None])[::w]
        D[line[1:]] = h[1:]
    k = np.abs(D).max(1) > .05; where += D; where[k] += push(where[k], -99.)
    for line, _ in P:
        if k[line].any(): where[line[1:]] = _unkink(where[line], 45., 60)[1:]
    for k, (line, _) in enumerate(P): P[k] = trim(line, where[line])
    fine = [rounded(s) for _, s in P]; Q = np.vstack([s for s, _ in fine]); d, g = under(Q); Q -= g * np.where(d > -1.5, np.clip(.3 - d, 0, 2), 0)[:, None]                 # between its points a line may cut across a hollow of the skin, such as the corner of the eye, by a millimeter; more than that is the lining of the nose, which misleads
    pts, rad, starts, part, thick = [], [], [], [], np.full(n, np.inf)
    for (line, s), nerve, q, (_, i) in zip(P, on, np.split(Q, np.cumsum([len(q) for q, _ in fine])[:-1]), fine):
        ld = load[line].copy(); ld[0] = ld[1]; r = np.minimum(np.minimum(r_tip * np.sqrt(ld), most), r_tip + .018 * (far[line] + 40 * (line[-1] in goal))); w = N.rad[line[0]] * np.clip(unit(s[min(3, len(s) - 1)] - s[0]) @ N.t[line[0]], .35, 1); r = np.maximum(r, np.minimum(w, most) * np.exp(-np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))] / (8 + 8 * w))) if w else r; r = np.minimum(r, .95 * min(nerve, thick[line[0]])); thick[line] = np.minimum(thick[line], r); k = _keep(q, tol, c, piece); starts.append(at); at += int(k.sum()); pts.append(q[k]); rad.append(np.interp(i[k], np.arange(len(r)), r)); part.append(N.part[line[1]]); of.append(line[np.ceil(i[k]).astype(int)])
    return dict(points=np.vstack(pts), radius=np.concatenate(rad), starts=np.array(starts), part=np.array([N.ids[i] for i in part]), lands=np.array(lands, int)), of
