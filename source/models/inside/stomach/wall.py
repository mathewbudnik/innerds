"""Step 4: the wall. Every border between two layers is a set of places for the same points as the skin, so no layer can cut another.

    0 outer coat | 1 lengthwise muscle | 2 circular | 3 oblique | 4 submucosa | 5 lining | 6 the space inside

In the stomach a border lies so many mm under the skin; at the outlet it follows a drawn profile, so that the ring can end in a step and the lip can
overhang. Writes tmp/wall.npz (borders on the skin's points, and on a net twice as fine for the two inner layers)."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from fields import beside
from mesh import TMP, ease, even_out, least, mix, noise, normals, run, slope_at_points, split_four, stiffness, streaks, unit

WALL = {  # mm at the dome, the body and the outlet; sources: research/inside/stomach/look.md, second table of section 2
    'coat': (.1, .1, .1), 'lengthwise': (.4, .4, .55), 'circular': (.75, 1.1, 1.5), 'submucosa': (.6, .6, .6), 'lining': (.75, 1.0, 1.1)}
RING, OPENING, LIP = 4.5, 8.0, 5.0                                           # ring muscle; hole; how far the lip stands out into the duodenum
GULLET = {'lengthwise': 1.0, 'ring': .9, 'submucosa': .6, 'lining': 1.0}     # 3.5 together [MA]; how the layers share it is by eye
GUT = {'coat': .1, 'lengthwise': .3, 'ring': .45, 'submucosa': .3, 'lining': .45}   # 1.6 together [NY, CR]; how the layers share it is by eye
FOLD = {'apart': 10., 'high': 3.0}                                           # mm; look.md section 2: height is approximate
STEPS = {'coat': 1.5, 'lengthwise': 4.1, 'circular': 6.7, 'oblique': 9.3, 'submucosa': 11.9, 'lining': 14.5}   # how far inside the outline, seen square on, each layer is cut (mm, where the stomach is wide)


def room_for_steps(F):
    """How much of its full step each layer takes, 0 to 1: less where the stomach is narrow, nothing at the inlet and the outlet."""
    return np.clip(F['room'] / 30, 0, 1) * ease(F['from_cardia'], 0, 26) * ease(F['from_ring'], 3, 26)


END = 47.5                                                                   # the duodenum is cut off here (mm behind the ring, on its middle line), in one plane


def bare_patch(q):
    """The spot at the back without an outer coat: a triangle that touches the inlet, its corners at the folds of both curves (Cunningham 1902, p. 1007).
    q: places seen square on, mm from MIDDLE. Gives back about how many mm inside its edge a place lies."""
    tip, by_lesser, by_greater = np.array([-17., 19]), np.array([-50., 14]), np.array([-30., 53])
    side = lambda a, b: ((b - a)[0] * (q[:, 1] - a[1]) - (b - a)[1] * (q[:, 0] - a[0])) / np.linalg.norm(b - a)
    return least(side(by_lesser, tip), side(tip, by_greater), 5.)


def main():
    z, F = np.load(f'{TMP}/skin.npz'), np.load(f'{TMP}/fields.npz')
    p, f, n, zone = z['p'], z['f'], z['n'], z['zone']
    N = len(p)
    ce, cd = z['e_way'].shape[1], z['d_way'].shape[1]
    a, row, along = z['along_d'], F['row'], F['along']
    way = F['way'].copy()
    way[np.isnan(way) & (zone == 1)], way[np.isnan(way) & (zone == 2)] = 67, np.nanmax(way)
    cardia, lesser, greater = np.where(zone == 1, 0, F['from_cardia']), F['lesser'], F['greater']
    e = 1 - ease(cardia, 0, 12)                                              # 1 in the esophagus, 0 in the stomach
    e[zone == 2] = 0
    part_of = lambda k: np.interp(way, [35, 85, 135, 165], np.array(WALL[k])[[0, 1, 1, 2]])

    # ---- the bundles of the three muscle layers
    L, R, O = F['lengthwise'], F['ringwise'], F['slant']
    sl, sr = streaks(p, f, L, .95, 16, 1), streaks(p, f, R, .85, 15, 2)
    sl2 = streaks(p, f, L, 2.6, 24, 3)
    so = np.zeros(N)
    keep, sf = F['keep'], F['sf']
    back = np.full(N, -1)
    back[keep] = np.arange(len(keep))
    so[keep] = streaks(p[keep], back[sf], O[keep], 1.15, 18, 4)
    so2 = np.zeros(N)
    so2[keep] = streaks(p[keep], back[sf], O[keep], 2.4, 26, 5)

    # ---- the lengthwise layer: a band along each curve, a star from the cardia, all round before the outlet; thin and patchy on the middle of the walls
    strong = np.maximum.reduce([1.05 * np.exp(-(lesser / 21) ** 4), .95 * np.exp(-(greater / 23) ** 4), 1.0 * ease(way, 138, 176), .95 * (1 - ease(cardia, 14, 70))])
    here = strong + .32 * sl + .28 * sl2 - .51
    here[zone > 0] = np.maximum(here[zone > 0], .6)
    bare = np.where(F['part'] < 0, bare_patch(F['q'][:, :2]), -99.)
    here = np.maximum(here, .45 * ease(bare, -5, 0))                          # no gap where the coat is missing over it,
    here = np.maximum(here, .45 * (1 - ease(cardia, 9, 18)))
    here = np.where((np.minimum(lesser, greater) < 10) | (np.abs(F['inset']) < STEPS['lengthwise'] + 1.2), np.maximum(here, .3), here)      # nor along its own cut
    here = np.where(way > 185, np.maximum(here, .5), here)
    fill = .12 + .88 * ease(here, 0, .42)
    lengthwise = part_of('lengthwise') * fill * (.88 + .1 * np.clip(sl, -1.5, 1.5) * ease(here, .1, .5))
    # ---- the oblique layer: hooked over the notch, on the dome and down both walls; a clear edge beside the lesser curve, fingers where it ends
    low = np.interp(lesser, [14, 30, 50, 80], [138, 136, 126, 110])
    # two bands that hook over the notch: free stay the top of the dome, the greater curve, the lesser curve and the outlet
    far_edge = beside(F['q'][:, :2], np.array([[-24., 70], [-20, 58], [-5, 45], [9, 26], [18, 2], [16, -24], [10, -60]]))
    hook = np.minimum.reduce([(lesser - 14 - .8 * noise(p, 14, 8)) / 2.2, (low - way) / 11 + .42 * so + .45 * so2, -far_edge / 7 + .22 * so + .30 * so2])
    hook = np.minimum(hook, (cardia - 3.5) / 2.5)
    hook[np.setdiff1d(np.arange(N), keep)] = -3
    hook[zone == 2] = -3
    before_ring = way - np.nanmax(way)
    both = part_of('circular') + np.interp(before_ring, [-20, -14, -10, -7], [0, .25, .85, 1.7])      # the slope up to the ring
    oblique = part_of('circular') / 2 * (.15 + .85 * ease(hook, 0, 1.1)) * (hook > -.4)

    # ---- depth of the borders under the skin, in the body and in the esophagus
    d2 = part_of('coat') + part_of('lengthwise') + .07 * sr * (1 - e) * np.interp(way, [60, 150, 190], [.8, 1, 1.5])
    d1 = d2 - lengthwise
    d3 = d2 + both - oblique - .05 * sr
    d4 = part_of('coat') + part_of('lengthwise') + both + .07 * so * ease(hook, .2, 1.4)
    core = part_of('submucosa')
    d1 = mix(d1, .10 * np.clip(sl, -2, 2) + .05, e)
    d2 = mix(d2, GULLET['lengthwise'], e)
    d3 = mix(d3, GULLET['lengthwise'] + GULLET['ring'], e)
    d4 = mix(d4, GULLET['lengthwise'] + GULLET['ring'], e)
    d5 = d4 + mix(core, GULLET['submucosa'], e)
    d6 = d5 + mix(part_of('lining'), GULLET['lining'], e)
    # the empty esophagus lies in five soft lengthwise folds, which open toward the stomach
    round_ = np.zeros(N)
    round_[zone == 1] = np.tile(np.arange(ce) / ce * 2 * np.pi, (zone == 1).sum() // ce)
    up_ = np.nan_to_num(along)
    pleat = np.clip(np.cos(5 * round_ + .5 * np.sin(up_ / 7) + .35 * np.sin(2 * round_ + 1)), -.25, 1) + .25
    pleat = np.where(zone == 1, pleat * mix(.25, .95, ease(up_, 7, 18)) * ease(up_, 3, 7), 0)
    d6, d5 = d6 + .85 * pleat, d5 + .6 * pleat
    coat = np.minimum(d1 - .05, even_out(f, d1, 5) - .1)                     # a tight skin: it does not follow every bundle
    P = [p - n * d[:, None] for d in (coat, d1, d2, d3, d4, d5, d6)]

    # ---- the outlet: profiles (mm along the middle line behind the end of the ring, mm from the middle)
    mean = z['d_r'].mean(1)
    rad = lambda x: np.interp(x, a, mean)
    thick = np.interp(a, [-20, -14, -10, -7, -4, -2.5], [1.5, 1.75, 2.35, 3.2, 4.2, RING])                    # the ring: a gentle slope toward the stomach
    lay = {k: (WALL[k][2], GUT[g]) for k, g in (('coat', 'coat'), ('lengthwise', 'lengthwise'), ('submucosa', 'submucosa'), ('lining', 'lining'))}
    o = OPENING / 2
    c1, l1, s1, m1 = .1, .5, .4, .75                                         # coat, lengthwise, submucosa, lining at the ring
    g1 = GUT['coat'] + GUT['lengthwise']
    up = rad(np.array([1., 2.2, 2.6, 3.6]))
    ring_in = [(-6, None), (-5, None), (-4, None), (-2.5, 10.3 - .6 - RING), (-1.1, 10.3 - .55 - RING), (-.25, 5.65), (.15, 6.4), (.3, 7.3), (.35, 8.3), (.55, 9.1), (1.0, up[0] - g1 - GUT['ring'] + .05), (2.2, up[1] - g1 - GUT['ring']), (3.6, up[3] - g1 - GUT['ring'])]
    sub_in = [(-6, None), (-5, None), (-4, None), (-2.5, o + m1 + .02), (-.5, o + m1), (1.5, o + m1 + .02), (3.2, o + m1 + .1), (4.1, 5.05), (4.35, 5.35), (4.1, 5.62), (3.2, 5.85), (2.1, 6.15), (1.3, 6.7), (1.0, 7.5), (1.05, 8.4), (1.5, 9.25), (2.6, up[2] - g1 - GUT['ring'] - GUT['submucosa']), (3.6, up[3] - g1 - GUT['ring'] - GUT['submucosa'])]
    all_in = [(-6, None), (-5, None), (-4, None), (-2.5, o + .04), (-.5, o), (1.5, o), (3.4, o + .06), (4.45, 4.3), (LIP, 4.85), (LIP + .02, 5.5), (4.55, 6.1), (3.7, 6.5), (2.8, 6.85), (2.1, 7.4), (1.85, 8.1), (2.05, 8.9), (2.7, 9.6), (3.6, up[3] - g1 - GUT['ring'] - GUT['submucosa'] - GUT['lining'])]
    before = {}
    depth = np.array([.1 + 0 * a, .1 + np.interp(a, [-20, -8], [WALL['lengthwise'][2], l1])])
    muscle = depth[1] + thick
    sub = muscle + np.interp(a, [-20, -8], [WALL['submucosa'][2], s1])
    lin = sub + np.interp(a, [-20, -8], [WALL['lining'][2], m1])
    behind = [np.full(len(a), x) for x in np.cumsum([GUT[k] for k in ('coat', 'lengthwise', 'ring', 'submucosa', 'lining')])]
    here_d = (a >= -6.001) & (a <= 3.601)
    t = (a[here_d] - a[here_d][0]) / np.ptp(a[here_d])
    curves = []
    for k, (inner, points) in enumerate(((depth[0], None), (depth[1], None), (muscle, ring_in), (sub, sub_in), (lin, all_in))):
        A, r = a.copy(), np.where(a < 0, mean - inner, mean - behind[k])
        if points is None:
            w = ease(a, -4, 3)
            r = mean - mix(inner, behind[k], w)
        else:
            q = np.array([(x, y if y is not None else np.interp(x, a, mean - inner)) for x, y in points], float)
            s = run(q)
            fine = np.linspace(0, s[-1], 400)
            q = np.stack([PchipInterpolator(s, q[:, i])(fine) for i in (0, 1)], 1)
            for _ in range(60):
                q[1:-1] = q[1:-1] / 2 + (q[2:] + q[:-2]) / 4
            s = run(q)
            A[here_d], r[here_d] = np.interp(t * s[-1], s, q[:, 0]), np.interp(t * s[-1], s, q[:, 1])
        curves.append((A, r))
    # the duodenum's ring folds: rows crowd together where the wall rises (mm behind the ring, middle of the arc in degrees, how far round, height)
    gut_folds = [(33.8, 20, 235, 4.6), (40.2, 200, 215, 4.6)]      # both before the cut, which would slice a fold lengthwise
    turn = np.arange(cd) / cd * 360
    mid_line, frames_t = z['d_mid'], z['d_t']
    s_mid = a
    ways = z['d_way']
    grow = z['d_r'] / mean[:, None]                                          # the skin there is not quite round
    out = []
    late = (a > 28) & (a < 43.9)                                              # behind the folds all layers go side by side again: the cut runs through them there
    for k, (A, r) in enumerate(curves):
        AA, RR = np.repeat(A[:, None], cd, 1), r[:, None] * mix(1, grow, (r / mean)[:, None] ** 1.5)
        if k >= 3:                                                           # submucosa and lining rise in the folds
            for j in range(cd):
                x = np.linspace(a[late][0], a[late][-1], 1200)
                y = np.interp(x, a, RR[:, j])
                for x0, c, wide, h in gut_folds:
                    off = (turn[j] - c + 180) % 360 - 180
                    tall = h * np.sqrt(ease(-abs(off), -wide / 2, -wide / 2 + 60)) * (1 if k == 4 else .93)
                    x1 = x0 + 1.1 * np.sin(np.radians(off * 1.1 + c)) + .5 * np.sin(np.radians(off * 3 + 40))
                    half = 1.15 if k == 4 else .42
                    y = y - tall * (1 - ease(abs(x - x1), half * .35, half * 1.55)) * (1 if k == 4 else 1)
                s = np.append(0, np.cumsum(np.hypot(np.diff(x), np.diff(y))))
                q = np.linspace(0, s[-1], late.sum())
                AA[late, j], RR[late, j] = np.interp(q, s, x), np.interp(q, s, y)
        at = lambda b: np.stack([np.interp(AA, s_mid, b[:, i]) for i in range(3)], -1)
        w = np.stack([np.stack([np.interp(AA[:, j], s_mid, ways[:, j, i]) for i in range(3)], -1) for j in range(cd)], 1)
        out.append(at(mid_line) + unit(w) * RR[..., None])
    skin_d = p[zone == 2].reshape(len(a), cd, 3)
    blend = ease(a, -12.8, -8)[:, None, None]
    relief = np.stack([0 * sl[zone == 2], .05 * np.clip(sl[zone == 2] + 1.2, 0, 3), .10 * sr[zone == 2]]).reshape(3, len(a), cd, 1) * (1 - .6 * ease(a, 0, 3))[None, :, None, None]
    nd_ = n[zone == 2].reshape(len(a), cd, 3)
    D = [skin_d - nd_ * 0, out[0] - nd_ * relief[1], out[1] - nd_ * relief[2], out[2], out[2], out[3], out[4]]
    for k in range(7):
        old = P[k][zone == 2].reshape(len(a), cd, 3)
        P[k][zone == 2] = mix(old, D[k], blend).reshape(-1, 3)

    tip = lambda A: int(np.flatnonzero(here_d)[np.argmax(A[here_d])])
    step = int(np.flatnonzero(here_d & (curves[2][0] > .5))[0])              # the first row behind the end of the ring
    np.savez(f'{TMP}/wall.npz', ring_from=int(np.argmin(abs(a + 11))), ring_to=step, tip5=tip(curves[3][0]), tip6=tip(curves[4][0]), P=np.stack(P), here=here, hook=hook, e=e, way=way, sl=sl, sr=sr, so=so, sl2=sl2, so2=so2, d6=d6, oblique=oblique, lengthwise=lengthwise)
    print('ring: hole', round(2 * curves[4][1].min(), 2), 'lip', round(curves[4][0][here_d].max(), 2), 'muscle at its thickest', round((curves[1][1] - np.interp(curves[1][0], curves[2][0][a < -1], curves[2][1][a < -1]))[a < -1].max(), 2))


if __name__ == '__main__':
    main()
