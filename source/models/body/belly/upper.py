"""The artery of the gallbladder and the short arteries of the stomach, laid on the organs as they stand in this body."""
from settle import *
from layout import Trunk, seat
from scipy.ndimage import gaussian_filter1d


def hug(F, q, off, turns=60, hold=2):
    """draws a line onto a surface, off mm outside it (a number, or one for every point); its first and last points stay"""
    q = np.array(q, float); off = np.broadcast_to(off, len(q)).copy()
    for _ in range(turns):
        s, n = F(q); q[1:-1] += (n * (off - s)[:, None])[1:-1]; m = gaussian_filter1d(q, 1.2, axis=0, mode='nearest'); q[hold:-hold] = q[hold:-hold] * .5 + m[hold:-hold] * .5
    return q


def onto(F, p, off=0.):
    p = np.atleast_2d(np.array(p, float))
    for _ in range(12): s, n = F(p); p = p - n * (s - off)[:, None]
    return p


def twig(net, e, at, F, end, r0, r1, bow=.0, kind='twig'):
    """a branch from edge e, at the share at of its length, over the surface F to the place end; returns the rest of the parent"""
    E = net.edge[e]; s = arc(E['q']); i = int(np.abs(s - at * s[-1]).argmin()); d = unit(E['q'][min(i + 2, len(s) - 1)] - E['q'][i - 2]); p = E['q'][i].copy(); n, rest = net.split(e, i); L = np.linalg.norm(end - p)
    q = G.spline(np.array([p, p + d * L * .22 + (end - p) * .12, p + (end - p) * .6 + d * L * bow, end]), 1.); off = np.linspace(F(p[None])[0][0], r1 * .5, len(q)); q = hug(F, q, off); tip = onto(F, end, -.4)[0]; b = net.add_node(tip, True); net.add(n, b, np.vstack([q[:-1], tip]), np.linspace(r0, r1, len(q)), kind=kind); return rest


def start(T, place, way, r=9., low=.32):
    """where a branch leaves the vessel T near a place, heading for way: its first point, its direction, its half-width (at most r, and thin enough to be covered all round by low mm of wall) and what the skin needs to know of the vessel it comes out of"""
    p = T.p[np.linalg.norm(T.p - place, axis=1).argmin()]; g = np.stack(np.meshgrid(*[np.arange(-1.6, 1.61, .2)] * 3, indexing='ij'), -1).reshape(-1, 3) + p; d = T.F(g)[0]; mid, R = g[d.argmin()], -float(d.min()); t = T.t[np.linalg.norm(T.p - mid, axis=1).argmin()]; e = unit(np.array(way, float)); r = min(r, R - low - .02); return seat(T.F, mid, e, e, r, low), e, r, dict(into=T.F, along=t, wide=R)


def cystic():
    """from the trunk of the right hepatic artery down in front of the right hepatic duct, to the right of the common hepatic duct, to the neck of the gallbladder; one branch on its free side, one between it and the liver"""
    v, f = shape('FJ2817'); W = field(v, f); R = field(*shape('FJ3117')); a = np.array([-.31, -.76, -.57]); a /= np.linalg.norm(a); t = (v - v.mean(0)) @ a; net = Net()
    mid = lambda x: v[np.abs(t - x) < 3.5].mean(0)
    def side(x, d): d = np.array(d, float); d = unit(d - (d @ a) * a); m = mid(x); s = np.arange(0, 30, .25); q = m + s[:, None] * d; return q[np.nonzero(W(q)[0] > 0)[0][0]]
    foot, _, r, root = start(Trunk('FJ3117', (-20, -140, 1112)), (-28.6, -148.2, 1109.4), (-.05, -.55, -.83), .8); fork = np.array([-31., -142.2, 1093.2]); A, B = net.add_node(foot, True), net.add_node(fork)
    q = G.spline(np.array([foot, (-28.7, -149.6, 1107.4), (-29.1, -150.4, 1104.2), (-29.6, -148.3, 1099.8), (-30.2, -144.8, 1095.8), fork]), 1.); net.add(A, B, q, np.linspace(r, min(r, .75), len(q)), kind='trunk', root='FJ3117', **root)
    att, free = (-.55, -.35, .75), (.6, .35, -.7); left = (.9, -.24, -.18)
    def lay(places, r0, r1, name):
        q = G.spline(np.array([fork, *places]), 1.); s = arc(q) / arc(q)[-1]; off = np.interp(s, [0, .25, 1], [W(fork[None])[0][0], r0 * .5, r1 * .4]); q = hug(W, q, off); tip = onto(W, q[-1], -.4)[0]; b = net.add_node(tip, True); return net.add(B, b, np.vstack([q[:-1], tip]), np.linspace(r0, r1, len(q)), kind='branch', name=name)
    mix = lambda w: tuple(np.array(left) * (1 - w) + np.array(free) * w)
    e = lay([side(-24, mix(-.15)), side(-16, mix(.0)), side(-8, mix(.2)), side(1, mix(.35)), side(10, mix(.5))], .58, .30, 'free')
    e = twig(net, e, .42, W, side(2, mix(.95)), .38, .26); twig(net, e, .45, W, side(15, mix(.0)), .34, .24)
    e = lay([side(-25, (-.2, -.6, .7)), side(-17, att), side(-8, att), side(1, att), side(9, (-.6, -.3, .7))], .55, .28, 'attached')
    e = twig(net, e, .40, W, side(0, (-1, .1, .2)), .36, .25); twig(net, e, .45, W, side(13, (.0, -.7, .8)), .33, .24)
    return net, W


def short_gastric():
    """five arteries from the end of the splenic artery and the start of the left gastroepiploic artery, up between spleen and stomach to the upper part of the greater curvature, where each divides over the front and the back wall. They start where the older artery is thick enough to hold them. The vein beside the gastroepiploic artery (FJ3502) lies on its upper left, between it and the way to the stomach: the two that start there leave on the lower left, between vein and spleen, and pass round the vein (by: the places they pass)"""
    W = field(*part('stomach')); S = {'FJ3640': Trunk('FJ3640', (60, -80, 1090)), 'FJ3501': Trunk('FJ3501', (84, -106, 1085))}; net = Net()
    #        starts in, near            reaches the curvature at    held off the wall by, sways by, front and back ends of the two twigs, by
    plan = [('FJ3501', (92.1, -132.8, 1074.0), (103, -128, 1091), .0, .0, (102, -131, 1101), (103, -119, 1103), [(94.3, -132.9, 1073.3), (96.2, -133.4, 1075.0), (98.2, -133.1, 1078.6), (101.0, -131.6, 1082.8), (102.8, -129.8, 1086.8)]),
            ('FJ3501', (86.6, -113.4, 1081.9), (101.5, -108.7, 1111), .0, .0, (103.5, -123, 1121), (99, -103.5, 1119), [(88.3, -112.0, 1081.4), (89.8, -111.0, 1082.4), (90.7, -110.5, 1085.2), (92.4, -110.0, 1088.6), (95.6, -109.4, 1093.4), (99.8, -108.8, 1100.4)]),
            ('FJ3640', (79.4, -100.3, 1084.9), (97, -106, 1126), 2.5, -1.2, (101, -115, 1137), (93, -97.5, 1134), []), ('FJ3640', (75.5, -102.4, 1083.9), (87, -103, 1140), 2.0, 1.4, (89, -116.5, 1150), (80.5, -96, 1146), []), ('FJ3640', (70.2, -101.6, 1082.2), (72, -98, 1148), 1.2, -1.6, (75, -108.5, 1155), (59, -96, 1152), [])]
    for k, (key, place, end, lift, sway, front, rear, by) in enumerate(plan):
        end = onto(W, end, .5)[0]; out = unit(W(np.array([place]))[1][0]); foot, d, r, root = start(S[key], place, np.array(by[0]) - place if by else unit(end - place) + .6 * out, .42 if by else .5); q = G.spline(np.array([foot, foot + d * 3, foot + (end - foot) * .5, end]), 1.); s = arc(q) / arc(q)[-1]; q = q + (sway * np.sin(2 * np.pi * s) * np.sin(np.pi * s))[:, None] * unit(np.cross(unit(np.gradient(q, axis=0)), W(q)[1]))
        off = np.maximum(np.interp(s, [0, .15, 1], [W(foot[None])[0][0], 1.4, .5]), 0) + lift * np.sin(np.pi * s) ** 2; q = G.spline(np.array([foot, foot + d * 1.2, *by, end]), 1.) if by else hug(W, q, off); A, B = net.add_node(foot, True), net.add_node(q[-1]); net.add(A, B, q, np.linspace(r, r * .8, len(q)), kind='trunk', k=k, root=key, **root); d = unit(q[-1] - q[-4])
        for x in (front, rear):
            x = onto(W, x, .2)[0]; p = q[-1]; L = np.linalg.norm(x - p); w = G.spline(np.array([p, p + d * L * .3 + (x - p) * .08, p + (x - p) * .55 + d * L * .16, x]), 1.); w = hug(W, w, np.linspace(.5, .15, len(w))); tip = onto(W, x, -.4)[0]; b = net.add_node(tip, True); net.add(B, b, np.vstack([w[:-1], tip]), np.linspace(r * .76, min(.24, r * .6), len(w)), kind='twig', k=k)
    return net, W
