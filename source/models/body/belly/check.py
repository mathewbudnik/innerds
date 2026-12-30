"""Measures belly.glb and reshaped.npz as they are on disk, among the rest of the body, and writes measure.json.

    python3 models/body/belly/check.py                   everything (about seven minutes)
    python3 models/body/belly/check.py meshes pelvis     only these chapters: meshes, bowel, upper, pelvis, ends, overlaps, skin

Millimetres, the body's own frame. The rest of the body is what tools/body_now.py shows, together with the other new pieces (pelvis-vessels, joints-lower, joints-upper, muscle-mends) as they are on disk now. lines.json, written by build.py, only says which vessel is which and where its ends belong; every size is taken from the meshes."""
import json, sys, time
from body import *
import networkx as nx
import numba as nb
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12); r1 = lambda x, n=1: np.round(np.asarray(x, float), n).tolist()
OWN = {k: weld(v, f, .0005) for k, (v, f) in read_glb(HERE + '/belly.glb').items()}; _z = np.load(HERE + '/reshaped.npz'); BENT = {k: (_z[k + '|v'] * 1000, _z[k + '|f'].astype(int)) for k in dict.fromkeys(x[:-2] for x in _z.files)}
NAME = {'FJ2571': 'rectum', 'FJ3148': 'urethra', **{k: k[7:] for k in BENT if k.startswith('nerves:')}}; before = lambda k: shape(k) if k.startswith('FJ') else part(NAME[k]); ALL = {**OWN, **BENT}; LINES = json.load(open(HERE + '/lines.json')); VESSELS = LINES['vessels']; MID = -.6
NEW, GONE = {}, {'FJ2543', 'FJ2548'} | {s for s in now.SHAPES if s in BENT or s.rsplit(':', 1)[0] in BENT}
for _n in ('pelvis-vessels', 'joints-lower', 'joints-upper', 'muscle-mends'):
    if os.path.exists(f'{ROOT}/models/body/{_n}/{_n}.glb'):
        NEW.update({f'{k} ({_n})': x for k, x in read_glb(f'{ROOT}/models/body/{_n}/{_n}.glb').items()})
        for _p in json.load(open(f'{ROOT}/models/body/{_n}/parts.json')): GONE |= set(_p['in_place_of']) if 'in_place_of' in _p else {k for k, s in now.SHAPES.items() if s['part'] == _p['id']}


# ---------------------------------------------------------------- tools
def pieces(n, f): e = np.vstack([f[:, :2], f[:, 1:]]); return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1]
def area(v, f): return np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
def spread(v, f, step): return G.scatter(v, f, area(v, f), step)[0]                 # points spread evenly over a surface


@nb.njit(parallel=True, fastmath=True, cache=True)
def _winding(p, a, b, c):
    out = np.zeros(len(p))
    for i in nb.prange(len(p)):
        t = 0.
        for j in range(len(a)):
            ax, ay, az = a[j, 0] - p[i, 0], a[j, 1] - p[i, 1], a[j, 2] - p[i, 2]; bx, by, bz = b[j, 0] - p[i, 0], b[j, 1] - p[i, 1], b[j, 2] - p[i, 2]; cx, cy, cz = c[j, 0] - p[i, 0], c[j, 1] - p[i, 1], c[j, 2] - p[i, 2]
            la, lb, lc = (ax * ax + ay * ay + az * az) ** .5, (bx * bx + by * by + bz * bz) ** .5, (cx * cx + cy * cy + cz * cz) ** .5
            t += np.arctan2(ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx), la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (bx * cx + by * cy + bz * cz) * la + (cx * ax + cy * ay + cz * az) * lb)
        out[i] = t / (2 * np.pi)
    return out


def inner(v, f, p): t = v[f]; return np.abs(_winding(np.ascontiguousarray(p), t[:, 0].copy(), t[:, 1].copy(), t[:, 2].copy())) > .5      # is a point inside? settled by how often the surface runs round it


class Solid:
    """depth(points): how deep each point lies in a closed shape, below 0 outside"""
    def __init__(s, v, f): s.v, s.f = weld(v, f); s.F = field(s.v, s.f); s.lo, s.hi = s.v.min(0), s.v.max(0)
    def depth(s, p):
        p = np.atleast_2d(np.asarray(p, float)); d = np.abs(s.F(p)[0]); k = ((p > s.lo) & (p < s.hi)).all(1); x = np.zeros(len(p), bool); x[k] = inner(s.v, s.f, p[k]) if k.any() else False; return np.where(x, d, -d)


_rest = {}
def rest(k):
    """a part of the body without the shapes that a new piece takes the place of, or one of the new pieces' own"""
    if k not in _rest:
        m = [NEW[k]] if k in NEW else [shape(s) for s in now.SHAPES if now.SHAPES[s]['part'] == k and s not in GONE]; at = np.cumsum([0] + [len(v) for v, _ in m]); _rest[k] = Solid(np.vstack([v for v, _ in m]), np.vstack([f + a for (_, f), a in zip(m, at)])) if m else None
    return _rest[k]


def against(measured, low, high, source, note=None): m = np.atleast_1d(measured); return dict(measured=measured, published=[low, high], source=source, within=bool(m.min() >= low - 1e-9 and m.max() <= high + 1e-9), **({'note': note} if note else {}))


# ---------------------------------------------------------------- chapters
def chapter_meshes():
    out = {}
    for k, (v, f) in ALL.items():
        e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); n = np.unique(np.sort(e, 1), axis=0, return_counts=True)[1]; one = np.unique(e, axis=0, return_counts=True)[1]; lab = pieces(len(v), f)[f[:, 0]]; vol = np.bincount(lab, np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))) / 6; vol = vol[np.unique(lab)]
        L = np.linalg.norm(v[f] - np.roll(v[f], 1, 1), axis=2); ar = area(v, f); q = 4 * 3 ** .5 * ar / (L ** 2).sum(1); x = crossings(v, f); out[k] = dict(triangles=len(f), pieces=len(vol), closed=bool((n == 2).all() and (one == 1).all()), outward=bool((vol > 0).all()), volume_cm3=round(float(vol.sum()) / 1000, 2), smallest_face_mm2=round(float(ar.min()), 4), shape_of_faces_median_and_worst=r1([np.median(q), q.min()], 2), self_crossings=len(x), crossing_at=r1(x[:9], 0), **({'self_crossings_before': len(crossings(*before(k)))} if k in BENT else {}))
    out['all'] = dict(triangles=sum(len(f) for _, f in ALL.values()), allowed=46000); return out


def radii(part):
    """half the width of every vessel of a part: how far the points of the mesh lie from its middle line"""
    v, f = OWN[part]; L = [x for x in VESSELS if x['part'] == part]; q, w = [], []
    for i, x in enumerate(L): p = np.array(x['line']); s = G.arc(p); t = np.linspace(0, s[-1], int(s[-1] / .3) + 2); q.append(np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)); w.append(np.full(len(t), i))
    d, i = cKDTree(np.vstack(q)).query(v); w = np.concatenate(w)[i]; return L, np.array([np.median(d[w == i]) if (w == i).any() else np.nan for i in range(len(L))])


def dense(line, step=.2): p = np.array(line, float); s = G.arc(p); t = np.linspace(0, s[-1], int(s[-1] / step) + 2); return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def bends(L):
    """the turn of every line at each of its points, in degrees, over steps of about 2.5 mm; not within 2 mm of a fork or an end"""
    out = []
    for x in L:
        p = np.array(x['line']); s = G.arc(p); d = unit(np.diff(p, axis=0)); a = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))); k = (s[1:-1] > 2) & (s[-1] - s[1:-1] > 2); out += [(v, *q) for v, q in zip(a[k], p[1:-1][k])]
    return np.array(out)


def forks(L):
    """at every fork the bend of the straightest way through it, in degrees, between places 2.5 mm before and behind it"""
    N, out = {}, []
    for x in L:
        for w, q in (('from', np.array(x['line'])), ('to', np.array(x['line'])[::-1])): s = G.arc(q); N.setdefault(tuple(x[w]), []).append(unit(np.array([np.interp(min(2.5, s[-1]), s, q[:, k]) for k in range(3)]) - q[0]))
    for p, d in N.items():
        if len(d) > 2: d = np.array(d); out.append((180 - np.degrees(np.arccos(np.clip(d @ d.T, -1, 1))).max(), *p))
    return np.array(out)


def chapter_bowel():
    from layout import Trunk
    grid = np.load(HERE + '/grid.npz')['grid'].astype(float); border = grid[:, -1]; T = cKDTree(grid.reshape(-1, 3)); deep_ = np.linalg.norm(np.diff(grid, axis=1), axis=2)[:, ::-1].cumsum(1)[:, ::-1]; deep_ = np.c_[deep_, np.zeros(len(grid))]
    def spot(p): i = T.query(np.atleast_2d(p))[1]; a, b = np.divmod(i, grid.shape[1]); return a * 2., deep_[a, b]                           # place along the bowel, height above it
    sheet = field(*source('FJ3396')); out = {}; jej = 890.; vb = {k: part(k) for k in ('jejunum', 'ileum')}
    for name, key, start in (('superior-mesenteric-artery', 'FJ3644', (8, -112, 1054)), ('portal-vein', 'FJ3647', (-5, -110, 1067))):
        L, r = radii(name); kind = np.array([x['kind'] for x in L]); wide = 2 * r; trunk = Trunk(key, start); o = out[name] = {}; mains = [i for i, x in enumerate(L) if x['kind'] == 'main' and x['from_in']]; foot = np.array([L[i]['from'] for i in mains]); at = cKDTree(trunk.p).query(foot)[1]; order = np.argsort(trunk.s[at]); side = []
        for i, j in zip(mains, at): p = dense(L[i]['line']); w = p[np.argmax(trunk.F(p)[0] > 0)] - trunk.p[j]; side.append(np.degrees(np.arctan2(w @ trunk.side(trunk.s[j], 90), w @ trunk.side(trunk.s[j], 0))))
        o['vessels_from_the_trunk'] = len(mains); o['they_start_mm_down_the_trunk'] = r1(np.sort(trunk.s[at]), 0); o['they_leave_its_wall_at_degrees'] = dict(measured=r1(np.array(side)[order], 0), meaning='0 the left side of the body, 90 the front, 180 the right side, below 0 the back'); o['their_widths_mm'] = r1(wide[mains][order], 2); o['trunk_width_there_mm'] = r1(2 * trunk.r[at][order], 2)
        if name[0] == 's': o['they_start_in_the_order_of_the_loops'] = bool((np.diff(trunk.s[at][np.argsort([L[i]['k'] for i in mains])]) > 0).all())
        b = bends(L); o['bends'] = dict(points=len(b), **{f'over {a} degrees': int((b[:, 0] > a).sum()) for a in (25, 35, 45, 60)}, sharpest=r1(b[:, 0].max(), 0), at=r1(b[b[:, 0].argmax(), 1:], 0)); w = forks(L); o['bend_of_the_straightest_way_through_a_fork'] = dict(forks=len(w), median=r1(np.median(w[:, 0]), 0), **{f'over {a} degrees': int((w[:, 0] > a).sum()) for a in (30, 45, 60, 80)}, sharpest=r1(w[:, 0].max(), 0), at=r1(w[w[:, 0].argmax(), 1:], 0)); q = [(np.linalg.norm(np.cross(p - p[0], unit(p[-1] - p[0])), axis=1).max(), np.linalg.norm(p[-1] - p[0])) for x in L if x['kind'] == 'straight' for p in [np.array(x['line'])]]; q = np.array([a / b for a, b in q if b > 20])
        o['bow_of_the_straight_vessels_over_20_mm'] = dict(number=len(q), least_median_most_share_of_length=r1([q.min(), np.median(q), q.max()], 3), under_3_percent=int((q < .03).sum()))
        for n, k in (('main vessels', kind == 'main'), ('arches and straight vessels', kind != 'main')): d = np.abs(sheet(np.vstack([L[i]['line'] for i in np.nonzero(k)[0]]))[0]); o.setdefault('off_the_sheet_of_the_mesentery_mm', {})[n] = dict(median=r1(np.median(d)), nine_tenths_under=r1(np.quantile(d, .9)), most=r1(d.max()))
        W = nx.Graph(); [W.add_edge(tuple(x['from']), tuple(x['to']), weight=x['length'], kind=x['kind']) for x in L]; away = nx.multi_source_dijkstra(W, {tuple(p) for p in foot.tolist()})[1]; up = []                       # the shortest way from every straight vessel up to the trunk: how many rows of arches does it pass?
        for x in L:
            if x['kind'] == 'straight': w = away[tuple(x['to'])]; k = [W[a][b]['kind'] for a, b in zip(w[:-1], w[1:])]; up.append((spot(x['to'])[0][0], 1 + sum(a == 'feeder' for a in k)))
        up = np.array(up); o['rows_of_arches_between_trunk_and_straight_vessels'] = {f'{int(a)} to {int(b)} mm along the bowel': dict(usual=int(np.median(up[k, 1])), most=int(up[k, 1].max())) for a, b in ((0, 440), (440, 950), (950, 1460), (1460, 1916)) for k in [(up[:, 0] >= a) & (up[:, 0] < b)]}
        s = np.array([(spot(x['line'][-1])[0][0], x['length'], 2 * q) for x, q in zip(L, r) if x['kind'] == 'straight']); o['straight_vessels'] = {n: dict(number=int(k.sum()), a_meter_of_bowel=r1(k.sum() / long * 1000, 0), length_mm=dict(median=r1(np.median(s[k, 1])), least=r1(s[k, 1].min()), most=r1(s[k, 1].max())), width_mm_median=r1(np.median(s[k, 2]), 2)) for n, k, long in (('first 440 mm', s[:, 0] < 440, 440), ('jejunum', s[:, 0] < jej, jej), ('ileum', s[:, 0] >= jej, 2 * len(grid) - 2 - jej))}
        o['widths_mm_median'] = {k: r1(np.nanmedian(wide[kind == k]), 2) for k in np.unique(kind)}
        v, f = OWN[name]; p = spread(v, f, 2.5); hid = sum(G.rays(*vb[k], p, [0, -1., 0])[0] > 0 for k in vb) > 0; o['share_behind_the_small_bowel_from_the_front'] = r1(hid.mean(), 2); o['total_length_mm'] = r1(sum(x['length'] for x in L), 0)
    a = out['superior-mesenteric-artery']; s = a['straight_vessels']
    out['against_the_sources'] = {'arteries to jejunum and ileum': against(a['vessels_from_the_trunk'] - 1, 12, 15, 'gray', 'and one more, the ileal branch of the ileocolic artery, from the end of the trunk'), 'width of jejunal arteries, mm': against(a['their_widths_mm'][:7], 2.0, 3.3, 'conley2010, jejunal2025'), 'width of ileal arteries, mm': against(a['their_widths_mm'][7:14], 1.6, 2.4, 'conley2010', 'the trunk itself is only 2 to 3 mm wide down there in this body; a branch is never drawn wider than four fifths of it'), 'straight arteries of the jejunum, mm': against(s['first 440 mm']['length_mm']['median'], 30, 50, 'piersol1919', 'the middle one of those of the first 440 mm; the mesentery of this body is only 31 to 92 mm deep there'), 'straight arteries of the ileum, mm': against(s['ileum']['length_mm']['median'], 0, 10, 'piersol1919', 'the middle one')}
    return out


def chapter_upper():
    L, r = radii('celiac-arteries'); out = {}; hd = {k: Solid(*shape(k)) for k in ('FJ3117', 'FJ3640', 'FJ3501')}
    for n, x in enumerate(L): x['w'] = 2 * r[n]
    c = [x for x in L if x['name'].startswith('cystic')]; t = [x for x in c if x['kind'] == 'trunk'][0]; out['cystic artery'] = dict(length_before_it_divides=against(t['length'], 2, 55, 'cystic2016', 'mean 16.9'), width=against(r1(t['w'], 2), 1, 5, 'cystic2016', 'mean 1.6'), starts_in='right hepatic artery', branches={k: dict(length_mm=r1(sum(x['length'] for x in c if x['kind'] == 'branch' and x['name'].endswith(k))), width_mm=r1(max(x['w'] for x in c if x['name'].endswith(k)), 2)) for k in ('free', 'attached')}, twigs=sum(x['kind'] == 'twig' for x in c))
    s = [x for x in L if x['name'].startswith('short') and x['kind'] == 'trunk']; out['short gastric arteries'] = dict(number=against(len(s), 4, 7, 'shortgastric2025', 'five to seven after gray, three to five after sp-stomach'), starts_in=[x['root'] for x in s], lengths_mm=[x['length'] for x in s], widths_mm=[r1(x['w'], 2) for x in s], twigs=sum(x['name'].startswith('short') and x['kind'] == 'twig' for x in L), note='no published width was found; these are drawn')
    v, f = OWN['celiac-arteries']; lab = pieces(len(v), f); near = {}
    for n, x in enumerate(s):                                                   # every point of the wall of each one, from its start to its tips, against the veins beside it
        m = lab == lab[cKDTree(v).query(x['from'])[1]]; q = spread(v, f[m[f[:, 0]]], .12); near[f"{n + 1}, from {x['root']}"] = {k: r1(-Solid(*shape(k)).depth(q).max(), 2) for k in ('FJ3502', 'FJ3641')}
    out['short gastric arteries']['gap_to_the_veins_beside_them_mm'] = near; return out


def chapter_pelvis():
    from pelvis import Canal
    out = {}; R = BENT['FJ2571']; S = OWN['anal-sphincter']; P = OWN['perineal-muscles']; U = BENT['FJ3148']; C = Canal(); x = np.linspace(.05, .985, 240); c, _, _, d = C.at(x); o = np.c_[np.full(len(x), MID), c]; back = np.c_[np.zeros(len(x)), d]; hit = lambda m, p, w: G.rays(*m, p, w)[1]
    fb = np.stack([hit(R, o, -back), hit(R, o, back)], 1); lr = np.stack([hit(R, o, [1., 0, 0]), hit(R, o, [-1., 0, 0])], 1); front, rear = o - back * fb[:, :1], o + back * fb[:, 1:]; mid = (front + rear) / 2; a = int(rear[:, 1].argmin()); rest_ = .015 * C.length; run = lambda q: float(G.arc(q[a:])[-1]) + rest_; axis = unit(mid[-1] - mid[a]); up = unit(rear[12] - rear[a])
    out['anal canal'] = dict(length_mm=against(r1(run(mid)), 25, 40, 'sp-anal, gray', 'along the middle line, from the foremost point of the back wall to the outlet'), length_of_front_and_back_wall_mm=r1([run(front), run(rear)]), angle_with_the_rectum=against(r1(np.degrees(np.arccos(np.clip(axis @ up, -1, 1))), 0), 79, 105, 'angle2024', 'mean and one deviation, 30 to 44 years, at rest: 91.98 and 13.35'), width_side_to_side_mm=r1(lr.sum(1)[a::32]), depth_front_to_back_mm=r1(fb.sum(1)[a::32]), widest_above_mm=r1(lr.sum(1).max()))
    old = shape('FJ2571'); k = old[0][:, 2] > 838.5; out['anal canal']['above_838_mm_the_rectum_is_moved_by_at_most_mm'] = r1(cKDTree(R[0]).query(old[0][k])[0].max(), 3)
    # the sleeve, cut square to the canal
    h = G.arc(mid)[-1] - G.arc(mid); lev = {}; an = np.arange(48) * 2 * np.pi / 48
    for z in (8, 11, 14, 17, 20):
        i = int(np.abs(h - z).argmin()); w = np.cos(an)[:, None] * [1., 0, 0] + np.sin(an)[:, None] * back[i]; q = np.repeat(mid[i][None], 48, 0); a_, n = G.rays(*S, q, w), G.rays(*S, q + 40 * w, -w); k = (a_[0] % 2 == 0) & (a_[0] > 0); t = 40 - n[1] - a_[1]; side = {n: k & (np.cos(an - b) > np.cos(np.radians(31))) for n, b in (('front', -np.pi / 2), ('left', 0), ('right', np.pi))}; lev[f'{z} mm above the outlet'] = {n: r1([t[m].min(), np.median(t[m]), t[m].max()]) for n, m in side.items()}
    v = S[0]; q = v[(np.abs(v[:, 0] - MID) < 3) & ((v - mid[a]) @ np.r_[0, np.cross([1, 0, 0], axis)[1:]] * np.sign(np.cross([1, 0, 0], axis)[1]) < 0)]; hf = (q - mid[a]) @ axis; sac = Solid(*part('sacrum')); nearest = float(-sac.depth(v).max()); out['sphincter'] = dict(wall_least_median_most_mm=lev, sides_at_20_mm=against([lev['20 mm above the outlet'][n][1] for n in ('left', 'right')], 5.9, 8.4, 'ultrasound2022', 'men; the middle value of each side, 30 degrees to front and back; the levator ani leaves no more room'), front_at_20_mm=lev['20 mm above the outlet']['front'][1], height_in_front_mm=against(r1(np.ptp(hf)), 25, 34, 'knowles2008, williams2001'), volume_cm3=against(r1(G.volume(*S) / 1000, 2), 5.3, 10.6, 'wu2018', 'the lower part only of three men'), band_reaches_into_the_tailbone_mm=r1(-nearest, 2))
    lo, hi = P[0].min(0), P[0].max(0); g = np.stack(np.meshgrid(np.arange(MID - 5.75, MID + 5.8, .5), np.arange(lo[1], hi[1], .5), np.arange(lo[2], hi[2], .5), indexing='ij'), -1).reshape(-1, 3); body_ = float(inner(*P, g).sum() * .125 / 1000); bars = {}
    for side, sx in (('left', 1), ('right', -1)):
        at = lambda x: P[0][np.abs(P[0][:, 0] - (MID + sx * x)) < 1.2] @ np.array([[0, -.85, .53], [0, .53, .85]]).T; bars[side] = dict(half_way_wide_and_thick_mm=r1(np.ptp(at(18), axis=0)), near_the_bone_wide_and_thick_mm=r1(np.ptp(at(28), axis=0)), length_from_the_middle_mm=r1(np.abs(P[0][:, 0] * sx).max()))
    out['perineal muscles'] = dict(perineal_body_cm3=against(r1(body_, 2), .64, 1.17, 'wu2018'), slips=bars, note='no published thickness of the slips was found; it is an estimate')
    L = np.array(LINES['pelvis']['urethra']); s = G.arc(L[:, :3]); t = unit(np.gradient(L[:, :3], axis=0)); e = unit(np.cross(t, [1., 0, 0])); wide = np.stack([hit(U, L[1:-1, :3], [1., 0, 0]) + hit(U, L[1:-1, :3], [-1., 0, 0]), hit(U, L[1:-1, :3], e[1:-1]) + hit(U, L[1:-1, :3], -e[1:-1])], 1); s1 = s[1:-1]; spongy, cav, pro = Solid(*shape('FJ3133')), Solid(*shape('FJ3132')), Solid(*part('prostate')); rim = U[0]; su = s[cKDTree(L[:, :3]).query(rim)[1]]; tip = su > s[-1] - 18; ds = spongy.depth(rim); z = L[1:-1, 2]; glans = Solid(*shape('FJ3134'))
    def outside(p, o): r = np.arange(0, 14, .1); q = p + r[:, None] * unit(p - o); i = np.maximum(spongy.depth(q), glans.depth(q)) > 0; return float(r[i].max()) if i.any() else -1.       # how much tissue still lies outside a point of the wall, straight away from the middle
    m = cKDTree(L[:, :3]).query(rim)[1]; w = rim - L[-1, :3]; j = tip & (w @ t[-1] < -1.5); m1 = s1 > s[-1] - 13; near = np.where(np.linalg.norm(w, axis=1) < 3)[0]; c = near[np.bincount(U[1].ravel())[near].argmax()]; about = lambda i: np.unique(U[1][np.isin(U[1], i).any(1)]); ring = rim[about(about(c))]                 # the rim of the opening: two steps out from the point in its middle
    span = {'in the prostate': (s1 > 3) & (z > 774), 'between prostate and bulb': (z < 772.5) & (s1 < 32), 'in the bulb': (s1 > 34) & (s1 < 60), 'in the penis': (s1 > 70) & (s1 < s[-1] - 17)}
    out['urethra'] = dict(length_mm=against(r1(s[-1], 0), 175, 222, 'gray, urethra2026b', 'the course of the source was kept'), width_mm={k: dict(side_to_side=r1([wide[q, 0].min(), wide[q, 0].max()]), front_to_back=r1([wide[q, 1].min(), wide[q, 1].max()])) for k, q in span.items()}, widest_place_in_the_glans=dict(side_to_side=r1(wide[m1, 0].max()), front_to_back=r1(wide[m1, 1].max()), mm_before_the_opening=r1(s[-1] - s1[m1][wide[m1].prod(1).argmax()])), opening=dict(side_to_side=r1(np.ptp(ring[:, 0])), high=r1(np.linalg.norm(ring[:, None] - ring[None], axis=2).max()), published='an upright slit about 6 mm high: gray'), published='bladder end 8, membranous 6 (8 when full), bulb 6 (11), penis 6 (10), outlet 6 (8) mm: urethra2026a; about 6 mm in the spongy part: gray', before_mm=r1(2 * np.median(G.centre_line(shape('FJ3148'), a=(0, -80, 793), step=1., radius=True)[1]), 1), wall_inside_the_spongy_body_from_45_mm_on_least_mm=r1(ds[(su > 45) & ~tip].min(), 2), inside_the_prostate_least_mm=r1(pro.depth(rim[(su > 4) & (su < 14)]).min(), 2), clear_of_the_cavernous_bodies_mm=r1(-cav.depth(rim[~tip]).max(), 2), last_18_mm=dict(tissue_of_glans_or_spongy_body_outside_the_wall_least_mm=r1(min(outside(p, L[k, :3]) for p, k in zip(rim[j], m[j])), 1), deepest_in_the_cavernous_bodies_mm=r1(cav.depth(rim[j]).max(), 2), and_at_the_opening_mm=r1(cav.depth(ring).max(), 2), note='the cavernous bodies of the source reach on into the glans on both sides and in front of the urethra, to within 1 mm of its tip'))
    return out


def chapter_ends():
    """how deep every end lies in what it belongs to: its deepest point, and whether the whole rim of the end is covered. The rim is the last ring of points of the vessel, those joined to the middle point that closes it"""
    out = {}; S = {}
    def organ(k):
        if k not in S: S[k] = [rest('jejunum'), rest('ileum')] if k == 'bowel' else [Solid(*shape(k))] if k.startswith('FJ') else [rest(k)]
        return S[k]
    for p in dict.fromkeys(x['part'] for x in VESSELS):
        v, f = OWN[p]; T = cKDTree(v); g = {}
        for x in [x for x in VESSELS if x['part'] == p]:
            for w, i in (('from', 0), ('to', 1)):
                if not x[w + '_in']: continue
                c = T.query(x[w])[1]; q = v[np.unique(f[(f == c).any(1)])]; d = np.max([o.depth(q) for o in organ(x[w + '_in'])], 0); g.setdefault((x['kind'], x[w + '_in']), []).append((d.max(), d.min(), *x[w]))
        for (kind, to), a in g.items(): a = np.array(a); out[f'{p}: {kind} in {to}'] = dict(ends=len(a), deepest_point_mm_least_median_most=r1([a[:, 0].min(), np.median(a[:, 0]), a[:, 0].max()], 2), whole_rim_covered=int((a[:, 1] > 0).sum()), least_covered_rim_mm=r1(a[:, 1].min(), 2), at=r1(a[a[:, 1].argmin(), 2:], 0))
    P, A, R, U = OWN['perineal-muscles'][0], OWN['anal-sphincter'][0], BENT['FJ2571'][0], BENT['FJ3148'][0]; K = field(*part('skin'), box=((-40, -90, 730), (40, 10, 800)))
    for n, q, k in (('left bar in the sit bone', P, 'left-hip-bone'), ('right bar in the sit bone', P, 'right-hip-bone'), ('band of the sphincter in the tailbone', A, 'sacrum'), ('urethra in the bladder', U, 'bladder')): d = rest(k).depth(q); out[n] = dict(deepest_point_mm=r1(d.max(), 2), at=r1(q[d.argmax()], 0))
    d = K(R[R[:, 2] < 756])[0]; out['outlet of the canal in the skin'] = dict(deepest_point_mm=r1(-d.min(), 2)); lines = json.load(open(ROOT + '/models/body/pelvis-vessels/lines.json')); sleeve = Solid(*OWN['anal-sphincter'])
    for s in ('left', 'right'):                                                 # what ended in the half rings before
        k = f'nerves:{s}-pudendal-nerve'; d = sleeve.depth(BENT[k][0]); w = np.linalg.norm(BENT[k][0] - before(k)[0], axis=1); out[f'{s} lower rectal nerve in the sphincter'] = dict(deepest_point_mm=r1(d.max(), 2), points_moved=int((w > 1e-3).sum()), by_mm=r1(w.max(), 2))
        for n in [n for n in ('rectal lower', 'rectal lower back') if f'{s}: {n}' in lines]: e = np.array(lines[f'{s}: {n}']['p'][-1][:3], float); q = NEW[f'{s}-internal-pudendal-artery (pelvis-vessels)'][0]; out[f'{s} {n} artery (pelvis-vessels) in the sphincter'] = dict(deepest_point_mm=r1(sleeve.depth(q[np.linalg.norm(q - e, axis=1) < 1]).max(), 2), at=r1(e, 0))
    return out


def chapter_overlaps(least=.5):
    """how deep any other part lies in one of ours, or ours in it, worst first. Ends where they belong are left out here (see ends); before_mm: the same for the shape of the source that was reshaped"""
    out, small = [], {}; own = {k: Solid(*m) for k, m in ALL.items()}; old = {k: Solid(*before(k)) for k in BENT}; home = {k: ({k} if k in now.PARTS else set()) | ({NAME[k]} if k in NAME else set()) for k in ALL}
    to = lambda n: ('jejunum', 'ileum') if n == 'bowel' else (now.SHAPES[n]['part'],) if n.startswith('FJ') else (n,); ends = {k: [(x[w], to(x[w + '_in'])) for x in VESSELS if x['part'] == k for w in ('from', 'to') if x[w + '_in']] for k in ALL}; ending = lambda k, n: np.array([p for p, home in ends[k] if n in home]).reshape(-1, 3)
    def both(O, B, skip, step=.8):
        """depth of O's surface in B and of B's in O, and where"""
        lo, hi = np.maximum(O.lo, B.lo) - .1, np.minimum(O.hi, B.hi) + .1; r = []
        if (lo > hi).any(): return []
        for X, Y in ((O, B), (B, O)):
            t = X.v[X.f]; k = ((t.max(1) > lo) & (t.min(1) < hi)).all(1)
            if not k.any(): continue
            q = spread(X.v, X.f[k], step); q = q[((q > lo) & (q < hi)).all(1)]
            if skip is not None and len(skip) and len(q): q = q[cKDTree(skip).query(q)[0] > 3.5]
            if len(q): q = q[(np.abs(Y.F(q)[0]) < 3) | (np.arange(len(q)) % 8 == 0)]; d = Y.depth(q); i = d.argmax(); r.append((float(d[i]), q[i]))      # farther than 3 mm from the other surface one point in eight is enough
        return r
    for k, O in own.items():
        names = [n for n in [*now.PARTS, *NEW] if n not in home[k] and n not in ('skin', 'anal-sphincter')]; best = -99
        for n in names + [m for m in ALL if m != k]:
            if n in ALL: B = own[n]
            else:
                a = NEW[n][0] if n in NEW else np.asarray(now.part(n)[0]) * 1000
                if (a.max(0) < O.lo).any() or (a.min(0) > O.hi).any(): continue
                B = rest(n)
            if B is None: continue
            r = both(O, B, ending(k, n), .4 if n in OWN else .8)                      # our own arteries and veins against each other: finer, and up to their tips
            if not r: continue
            d, q = max(r, key=lambda x: x[0]); best = max(best, d if d < least else best)
            if d >= least: out.append(dict(ours=NAME.get(k, k), other=NAME.get(n, n), depth_mm=round(d, 2), at=r1(q, 0), **({'before_mm': r1(max([x[0] for x in both(old[k], B, None)], default=-9), 2)} if k in old and n not in ALL else {})))
        # the vessels of the source that ours join, away from the places where they join
        if k in home and k in now.PARTS and k in OWN and len(ends[k]):
            r = both(O, rest(k), ending(k, k)); d, q = max(r, key=lambda x: x[0]); out += [dict(ours=k, other=f'{k} as it was', depth_mm=round(d, 2), at=r1(q, 0))] if d >= least else []; best = max(best, d if d < least else best)
        small[NAME.get(k, k)] = round(best, 2); print(k, time.strftime('%X'), flush=True)
    d, q = max(both(own['superior-mesenteric-artery'], own['portal-vein'], None, .4), key=lambda x: x[0]); apart = dict(least_gap_mm=round(-d, 2), at=r1(q, 0))      # below 0 they would run into one another
    return dict(arteries_and_veins_of_the_bowel=apart, over_half_a_millimetre=sorted(out, key=lambda o: -o['depth_mm']), deepest_of_all_others_mm=small)


def chapter_skin():
    """The skin of the source is a wall 2 mm thick round a hollow. Fifteen rays from a point: if most cross no wall, or both walls twice, it is outside; if most cross an odd number of walls, it is in the wall itself"""
    v, f = part('skin'); w = unit(np.random.default_rng(1).normal(size=(15, 3))); out = {}
    def where(a, b, step): q = spread(a, b, step); n = np.array([G.rays(v, f, q, x)[0] for x in w]); return q, (n % 2 == 1).sum(0) > 7, (n % 4 == 0).sum(0) > 7
    for k, m in ALL.items():
        q, wall, o = where(*m, 4. if k in OWN and k not in ('anal-sphincter', 'perineal-muscles') else 1.5); out[NAME.get(k, k)] = dict(points=len(q), outside=int(o.sum()), in_the_wall=int(wall.sum()), in_the_wall_at=r1([q[wall].min(0), q[wall].max(0)], 0) if wall.any() else None)
        if k in BENT and o.any(): out[NAME[k]].update(share_outside=r1(o.mean(), 2), share_outside_before=r1(where(*before(k), 1.5)[2].mean(), 2), note='the map draws the skin smooth across the outer organs, so that what runs out into them lies in front of it, now as before')
    return out


if __name__ == '__main__':
    path = HERE + '/measure.json'; res = json.load(open(path)) if os.path.exists(path) else dict(piece='belly', units='mm, the body\'s own frame', measured='2026-12-27')
    for c in sys.argv[1:] or ('meshes', 'bowel', 'upper', 'pelvis', 'ends', 'overlaps', 'skin'): res[c] = globals()['chapter_' + c](); json.dump(res, open(path, 'w'), indent=1); print('CHAPTER', c, time.strftime('%X'), flush=True)
