"""Last: where two tubes pass into one another end to end, their middle lines and widths are brought together, so that no step is left; the shift fades out along each of them."""
from kit import *
from s_ribs import tubes_of
# first shape, second shape (.5: both are led on along one line; 1: the second one is shifted), place, direction (left side); then the same shapes on the right
JOINS = [('FJ2117', 'FJ2183', .5, (85.8, -58.3, 318), (-.05, -.65, -.75), 'FJ2171', 'FJ2193'), ('FJ2065', 'FJ2073', 1., (78, -95.6, 9.6), (0, -.4, -.9), 'FJ2130', 'FJ2055'), ('FJ3479', 'FJ2216', .5, (78.4, -97.6, 1334.3), (.82, .1, -.5), 'FJ3579', 'FJ2268'), ('FJ3486', 'FJ2217', .5, (81.5, -103, 1327.1), (.97, -.15, -.2), 'FJ3587', 'FJ2269'),
         ('FJ3493', 'FJ3416', 1., (-14.3, -102, 1076), (0, .1, 1), None, None)]


def line(key, p, t):
    """middle line and half-widths of the tube of a shape that ends near p, in the direction t"""
    v, f = now(key); w, P, r = min(tubes_of(v, f, least=20), key=lambda q: cKDTree(q[1]).query(p)[0]); return (v, f, w, P, r) if (P[-1] - P[0]) @ t > 0 or np.linalg.norm(P[-1] - P[0]) < 1 else (v, f, w, P[::-1], r[::-1])


def put(stage, key, v, f, w, L, X, h, scale=None):
    """the tube w of a shape taken along from the line L to X"""
    LIMIT[0] = stage; M = made(); part, kind = (M[key][3], M[key][2]) if key in M else where(key); out = v.copy(); out[w] = bend(v[w], L, X, h, 14., scale); store(stage, key, out, f, kind, part); print(f'    {stage} {key} {part}: {np.linalg.norm(out - v, axis=1).max():.2f}, crossings', crossings(out, f), 'before', crossings(v, f))


def evened(v, w, L, r, at):
    """the tube w of the points v made round about the place `at` of its line L, so that no facets of the coarse original show where it is cut"""
    x = v[w]; g = G.arc(L); k = cKDTree(L).query(x)[1]; t = G.tangent(L)[k]; o = x - L[k]; o -= (o * t).sum(1, keepdims=True) * t; n = np.linalg.norm(o, axis=1); m = 1 - ease(np.abs(g[k] - g[at]), 5, 14); q = np.where(n > .3 * r[k], (r[k] / np.maximum(n, 1e-6) - 1) * m, 0); out = v.copy(); out[w] = x + o * q[:, None]; return out


def spliced(A_, B_, q0, t0, back=16., over=3., less=.5, beyond=16., stage='9p', soft=5):
    """two tubes that lie crookedly in one another are both cut `back` mm before (`beyond` mm after) the middle of that stretch and led on along one common line with one common width and the same corners, so that they meet in one and the same ring.
    From there each runs on for `over` mm inside the other, thinner by `less`: no skin lies on another, and nothing shows"""
    LIMIT[0] = stage; (va, fa, wa, P, r), (vb, fb, wb, Q, k) = line(A_, q0, t0), line(B_, q0, t0); (e1, t1), (e2, t2) = end_of(P, va[wa]), end_of(Q[::-1], vb[wb]); u = unit(t1 - t2); m = (e1 + e2) / 2; P, Q = G.soften(P, 3), G.soften(Q, 3)
    ga, gb = G.arc(P), G.arc(Q); a0, b0 = ga[np.abs((P - m) @ u + 1e3 * (np.linalg.norm(P - m, axis=1) > 25)).argmin()], gb[np.abs((Q - m) @ u + 1e3 * (np.linalg.norm(Q - m, axis=1) > 25)).argmin()]      # the place of the middle on both lines (they may run on past it)
    for more in range(0, 9):
        near = lambda g, x: int(np.abs(g - x).argmin()); i, j = near(ga, a0 - back - more), near(gb, b0 + beyond + more); C = way([P[i - 6], P[i - 3], P[i], P[near(ga, a0 - back * .55)], (P[near(ga, a0 - 1)] + Q[near(gb, b0 + 1)]) / 2, *[Q[near(gb, b0 + d)] for d in np.arange(back * .55, beyond - 4, 6)], Q[j], Q[j + 3], Q[j + 6]], .7); C = np.vstack([C[:6], G.soften(C, soft)[6:-6], C[-6:]])
        g = G.arc(C); gi, gj = g[G.nearest(C, P[i])[0]], g[G.nearest(C, Q[j])[0]]; rc = np.interp(g, [gi, gj], [r[i], k[j]]); mid = g[np.abs(g - (gi + gj) / 2).argmin()]; one = (g >= gi) & (g <= mid + over); two = (g <= gj) & (g >= mid - over); ref = np.cross(u, [0, 0, 1]) if abs(u[2]) < .8 else np.cross(u, [1, 0, 0]); made_ = []
        try:
            for v, f, X, h in ((evened(va, wa, P, r, i), fa, C[one], (rc - less * ease(g, mid + .7, mid + over))[one]), (evened(vb, wb, Q, k, j), fb, C[two][::-1], (rc - less * ease(-g, .7 - mid, over - mid))[two][::-1])): made_.append(run_on(v, f, X, h, 7, 16, ref))
            break
        except AssertionError as e: print('    cut elsewhere', e)
    for key, v, f, w in ((A_, va, fa, made_[0]), (B_, vb, fb, made_[1])):
        part, kind = where(key); store(stage, key, *w, kind, part); q = sound(*w); print(f'    {key} {part}: {len(f)} -> {len(w[1])} faces, open {q["open"]}, bodies {q["bodies"]}, crossings', crossings(*w), 'before', crossings(v, f), 'overlap before', round(float((e1 - e2) @ u), 1), 'widths', (2 * r[i]).round(1), (2 * k[j]).round(1), 'middle', C[g == mid][0].round(1))


def run(W):
    for a, b, share, p, t, a2, b2 in JOINS:
        for s, A_, B_ in ((1, a, b), (-1, a2, b2)):
            if not A_: continue
            q0, t0 = A(*p) * (s, 1, 1), unit(A(*t) * (s, 1, 1)); print(f'  {A_} / {B_}')
            if share == .5: spliced(A_, B_, q0, t0, beyond=40. if a == 'FJ3486' else 16.); continue      # the coarse facets of the axillary vein reach farther out
            def both(stage):
                LIMIT[0] = stage; (va, fa, wa, P, r), (vb, fb, wb, Q, k) = line(A_, q0, t0), line(B_, q0, t0); (e1, t1), (e2, t2) = end_of(P, va[wa]), end_of(Q[::-1], vb[wb]); u = unit(t1 - t2); return va, fa, wa, P, r, vb, fb, wb, Q, k, (e1 + e2) / 2, u, (e1 - e2) @ u
            cross = lambda v, f, w, o, u: min(cuts(*compact(v, f[w[f[:, 0]]]), o, u), key=lambda c: np.linalg.norm(c[1] - o), default=None)
            va, fa, wa, P, r, vb, fb, wb, Q, k, m, u, over = both('9p')
            if over < 3.5: put('9p', B_, vb, fb, wb, Q, Q - np.outer(1 - ease(G.arc(Q), 2, 25), u * (3.5 - over)), k)      # they hardly reach one another: drawn out a little
            for stage in ('9q', '9r'):                                                       # first the whole shift, faded out along the tubes; then what is left within the overlap
                va, fa, wa, P, r, vb, fb, wb, Q, k, m, u, over = both(stage); fade = max(12., 9 * max(r.mean(), k.mean())); x, D, S = np.linspace(-.5, .5, 7) * max(over - 1.2, .3), [], []
                if stage == '9r' and over < 5: continue
                for y in x: c, d = cross(va, fa, wa, m + u * y, u), cross(vb, fb, wb, m + u * y, u); D.append(c[1] - d[1]); S.append((c[0] / d[0]) ** .5)
                D = np.array(D); z = float(np.clip(np.mean(S), .88, 1.14)) if stage == '9q' else 1.
                g = G.arc(Q); y = g - g[np.linalg.norm(Q - m, axis=1).argmin()]
                if stage == '9q': e = 1 - ease(y, .1 * fade, fade); X = Q + np.outer(e, D.mean(0)); scale = 1 + e * (z - 1)
                else: X = Q + np.stack([np.interp(y, x, D[:, j]) for j in range(3)], 1) * (1 - ease(y, x[-1] - 1, x[-1] + 8))[:, None]; scale = None
                put(stage, B_, vb, fb, wb, Q, X, k, scale)


if __name__ == '__main__': run(None)
