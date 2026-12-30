"""Measures the finished net (net.npz) and writes measure.json: joints, bone, skin, areas, bends, muscles, organs, spacing of the ends.
python3 check.py        with "list" it also names the places of the worst joints and bends"""
import json, os, re, sys

import numpy as np
from scipy.spatial import cKDTree

import body
import flesh
import grow
import knots
import solids
from areas import ARM, FOOT, HAND, HEAD, LEG, MID, NECK, TRUNK, known
from body import geom
from skin import along, spacing


def load():
    z = np.load(body.HERE + '/net.npz'); P = z['points'].astype(float) * 1000; st = np.r_[z['starts'], len(P)]; return z, P, st


def dense(P, st, step=.5):
    """points every half millimeter along all threads, with the length each stands for and its thread"""
    Q, L, I = [], [], []
    for i in range(len(st) - 1): q = along(P[st[i]:st[i + 1]], step); g = np.linalg.norm(np.diff(q, axis=0), axis=1); w = np.r_[g, 0] / 2 + np.r_[0, g] / 2; Q.append(q); L.append(w); I.append(np.full(len(q), i))
    return np.vstack(Q), np.concatenate(L), np.concatenate(I)


def bends(q, reach=6.):
    """the sharpest turn of a thread within `reach` mm of its way (degrees), and where"""
    q = along(q, 1.); m = int(reach / 2)
    if len(q) < 2 * m + 1: return 0, q[0]
    a = grow.unit(q[m:-m] - q[:-2 * m]); b = grow.unit(q[2 * m:] - q[m:-m]); w = np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))); k = w.argmax(); return float(w[k]), q[m + k]


def forks(lines, far, raw=False):
    """angles (degrees) between a line and the branch that starts on it, taken over the first `far` of the branch"""
    D = [along(np.asarray(q, float), far / 8) for q in lines]; A = np.vstack(D); I = np.repeat(np.arange(len(D)), [len(q) for q in D]); J = np.concatenate([np.arange(len(q)) for q in D]); tree = cKDTree(A); out = []
    for i, q in enumerate(D):
        if len(q) < 6: continue
        d, k = tree.query(q[0], 12); k = [a for a, b in zip(k, d) if b < far / 5 and I[a] != i]
        for a in k[:1]:
            u, j = D[I[a]], J[a]
            if 1 < j < len(u) - 3: x, y = u[min(j + 6, len(u) - 1)] - u[max(j - 2, 0)], q[min(8, len(q) - 1)] - q[0]; out.append(np.degrees(np.arccos(np.clip(x @ y / np.linalg.norm(x) / np.linalg.norm(y), -1, 1))))
    return out if raw else summary(out)


def plate_forks(plates):
    """the same on the nerves drawn on Gray's plates, plate by plate, in pixels of about 1.2 mm"""
    A = []
    for g in plates.values():
        L = [w for v in (g.get('lines') or g.get('courses') or {}).values() for w in (v if isinstance(v[0][0], (list, tuple)) else [v])]
        if L: A += forks(L, 14., True)
    return summary(A)


def summary(a): return dict(forks=len(a), quarter=round(float(np.percentile(a, 25))), middle=round(float(np.median(a))), three_quarters=round(float(np.percentile(a, 75))))


def main(show):
    z, P, st = load(); part, sort, tag, R = z['part'], z['sort'], z['tag'], z['radius'] * 1000; n = len(st) - 1; Q, L, I = dense(P, st); out = dict(points=len(P), threads=n, meters=round(float(L.sum()) / 1000, 1), nerves=len(set(part)))
    if float(z['routes']) != os.path.getmtime(body.ROOT + '/models/body/nerves/tmp/routes.pkl'): print('the nerves (routes.pkl) have changed since this net was made: run build.py again')
    f = body.ROOT + '/web/_net/threads.glb'; out['megabytes'] = round(os.path.getsize(f) / 1e6, 2) if os.path.exists(f) else None
    # ------------------------------------------------ joints: a thread begins on a nerve as the page draws it, or on another thread (not on the first millimeter of one, which may hang in the air itself)
    c = np.cumsum(L); on = c - c[np.r_[0, np.flatnonzero(np.diff(I)) + 1]][I] > 1; tree, own, way = cKDTree(Q[on]), I[on], solids.drawn()
    def gaps(a, me): d, k = tree.query(a, 60); return np.linalg.norm(way(a), axis=1), np.where(own[k] != me[:, None], d, 1e9).min(1)
    a = P[st[:-1]]; d1, other = gaps(a, np.arange(n)); gap = np.minimum(d1, other); land = z['lands']; end = np.minimum(*gaps(P[st[land + 1] - 1], land)); bad = np.flatnonzero(gap > .5); out['joints'] = dict(threads=n, on_a_nerve=int((d1 <= other).sum()), widest_gap_mm=round(float(gap.max()), 2), over_half_mm=len(bad), cords_laid_to_a_nerve_or_thread=len(land), of_these_over_half_mm=int((end > .5).sum()), widest_there_mm=round(float(end.max()), 2))
    if show: [print('gap', round(float(gap[i]), 1), tag[i], part[i], a[i].round()) for i in bad[np.argsort(-gap[bad])][:15]]
    # ------------------------------------------------ bone, skin, eyeballs, hollow organs
    bone = body.Exact(body.bones())(Q)[0]; canal = np.char.startswith(tag, 'skin|temple')[I]; B = known(); S = grow.Surface(B.v, B.n); d, i = S.tree.query(Q); depth = -((Q - B.v[i]) * B.n[i]).sum(1); k = np.flatnonzero(depth < 0); k = k[geom.inside(B.v, B.f, Q[k])]; depth[k] = np.maximum(d[k], .01); total = L.sum(); mm = lambda m: round(float(L[m].sum()), 1)
    out['in_bone'] = dict(measured='true distance to every bone, over 0.3 mm deep', mm=mm((bone < -.3) & ~canal), share=round(float(L[(bone < -.3) & ~canal].sum() / total), 5), **{f'deeper_than_{k}_mm': mm((bone < -k) & ~canal) for k in (1, 2, 3)}, in_the_canals_of_the_cheekbones=mm((bone < -.3) & canal)); out['outside_skin'] = dict(mm=mm(depth < 0), farthest_mm=round(float(max(0, -depth.min())), 2))
    if show:
        for nm, m, x in (('bone', bone < -1, -bone), ('outside', depth < 0, -depth)):
            for j in np.unique(I[m])[:400]: k = np.flatnonzero((I == j) & m); L[k].sum() > (4 if nm == 'bone' else .5) and print(nm, round(float(L[k].sum()), 1), 'mm', tag[j], part[j], Q[k[x[k].argmax()]].round(), round(float(x[k].max()), 1))
    hollow = {}
    for pid, wall in (('left-eyeball', .5), ('right-eyeball', .5), ('stomach', 4.), ('esophagus', 3.), ('trachea', 2.5), ('bladder', 4.), ('heart', 12.), ('duodenum', 3.), ('gallbladder', 3.), ('appendix', 3.), ('jejunum', 3.), ('ileum', 3.), ('ascending-colon', 3.), ('transverse-colon', 3.), ('descending-colon', 3.), ('rectum', 4.)):
        try: E = knots.entries(pid)
        except KeyError: continue
        F = geom.Field(E, 1.5); lo, hi = F.p.min(0) - 2, F.p.max(0) + 2; k = np.flatnonzero(((Q > lo) & (Q < hi)).all(1)); m = k[geom.union([F.single(j) for j in range(len(F.names))], Q[k], 60.)[0] < -wall] if len(k) else k; hollow[pid] = mm(m)      # every shape by itself: the loops of the bowel touch
        if show and len(m):
            for j in np.unique(I[m]): print('in', pid, round(float(L[m[I[m] == j]].sum()), 1), 'mm', tag[j], part[j])
    out['inside_hollow_organs_mm'] = hollow
    deep = np.zeros(len(Q))
    for F in body.wide_vessels(): lo, hi = F.p.min(0), F.p.max(0); k = np.flatnonzero(((Q > lo) & (Q < hi)).all(1)); deep[k] = np.maximum(deep[k], -F(Q[k])[0]) if len(k) else 0
    out['inside_blood_vessels'] = dict(mm=mm(deep > .5), share=round(float(L[deep > .5].sum() / total), 5), deeper_than_1_5_mm=mm(deep > 1.5), deepest_mm=round(float(deep.max()), 1))
    if show:
        for j in np.unique(I[deep > 1.5]): k = np.flatnonzero((I == j) & (deep > 1.5)); L[k].sum() > 4 and print('in a vessel', round(float(L[k].sum()), 1), 'mm', tag[j], part[j], Q[k[deep[k].argmax()]].round(), round(float(deep[k].max()), 1))
    # ------------------------------------------------ the right skin for every nerve
    rows = json.load(open(body.HERE + '/table.json')); rows = rows['rows'] if isinstance(rows, dict) else rows; may = {}
    for r in rows:
        if r['kind'] == 'skin':
            for p in r['parts']: may.setdefault(p, set()).update(r['area'])
    near = depth < 5.5; sk = near & (sort[I] == 0); name = np.array(B.names)[B.area]; short = np.array([p.split('-', 1)[1] if p.split('-', 1)[0] in ('left', 'right') else p for p in part]); side = np.array([p.split('-', 1)[0] for p in part]); far = np.zeros(len(Q)); rooms = {}
    for p in np.unique(short[I[sk]]):
        for sd, sg in (('left', 1), ('right', -1)):
            m = np.flatnonzero(sk & (short[I] == p) & (side[I] == sd))
            if not len(m): continue
            own = np.isin(name, list(may.get(p, []))) & (B.side == sg); far[m] = cKDTree(B.v[own]).query(Q[m])[0] - d[m] if own.any() else 99
    ends = np.array([st[i + 1] - 1 for i in range(n) if sort[i] == 0]); far = np.maximum(far, 0); t = L[sk].sum(); out['skin_areas'] = {f'share_of_length_more_than_{k}_mm_outside_its_own_area': round(float(L[sk & (far > k)].sum() / t), 4) for k in (3, 10, 20)}
    if show:
        for j in np.unique(I[sk & (far > 20)])[:40]: k = np.flatnonzero((I == j) & sk & (far > 20)); print('area', round(float(L[k].sum()), 1), 'mm', tag[j], part[j], Q[k[0]].round(), name[i[k[0]]])
    # ------------------------------------------------ bends
    b = [bends(P[st[i]:st[i + 1]]) for i in range(n)]; w = np.array([x[0] for x in b]); out['bends'] = dict(measured='turn of a thread within 6 mm', over_60=int((w > 60).sum()), over_90=int((w > 90).sum()), sharpest=round(float(w.max())))
    if show: [print('bend', round(w[i]), tag[i], part[i], b[i][1].round()) for i in np.argsort(-w)[:45]]
    long = [along(P[st[i]:st[i + 1]], 1.) for i in range(n) if sort[i] == 0]; long = [q for q in long if len(q) > 40]; turn = np.array([np.degrees(np.arccos(np.clip(grow.unit(q[len(q) // 3] - q[0]) @ grow.unit(q[-1] - q[-1 - len(q) // 3]), -1, 1))) for q in long])
    out['long_skin_threads'] = dict(measured='the last third of every skin thread over 40 mm against its first', threads=len(long), **{f'turned_over_{k}': int((turn > k).sum()) for k in (90, 120, 150)}, came_back_over_20_mm=int(sum(np.linalg.norm(q - q[0], axis=1).max() - np.linalg.norm(q[-1] - q[0]) > 20 for q in long)))
    from plates import P as plates
    out['fork_angles_in_the_skin'] = dict(on_the_plates_of_gray=plate_forks(plates), in_the_net=forks([P[st[i]:st[i + 1]] for i in range(n) if sort[i] == 0], 16.))
    back = [np.array(forks([P[st[i]:st[i + 1]] for i in range(n) if sort[i] == k], 9., raw=True)) for k in range(3)]; out['threads_that_turn_back_where_they_leave'] = {k: dict(forks=len(b), over_120_degrees=int((b > 120).sum())) for k, b in zip(('skin', 'muscles', 'organs'), back)}
    # ------------------------------------------------ every muscle with its nerve
    miss, twigs, pieces, empty = [], [], 0, []
    for r in rows:
        if r['kind'] != 'muscle': continue
        for sd in (('left', 'right') if r['sides'] == 2 else (None,)):
            pid = (sd + '-' if sd else '') + r['id']; j = np.flatnonzero(np.char.startswith(tag, f'muscle|{pid}|')); q = np.vstack([x['q'] for x in flesh.flesh(pid)]); s_ = max(x['step'] for x in flesh.flesh(pid)); e = P[st[j + 1] - 1] if len(j) else np.zeros((0, 3)); inside = int((cKDTree(q).query(e)[0] < 1.6 * s_ + 1).sum()) if len(j) else 0; twigs.append(inside)
            if not inside: miss.append(pid)
            own = Q[np.isin(I, j)]; top = max(x['vol'] for x in flesh.flesh(pid))
            for x in flesh.flesh(pid):                                                             # and every piece of it on both sides: does a thread end in it or run through it?
                if re.search(r.get('skip', '(?!)'), x['name']) or r['mode'] != 'many' and x['vol'] < .03 * top: continue
                for m, w in (((slice(None), ''),) if sd or abs(x['q'][:, 0].mean() - MID) > .25 * np.ptp(x['q'][:, 0]) else ((x['q'][:, 0] > MID, ', left half'), (x['q'][:, 0] < MID, ', right half'))):
                    pieces += 1
                    if not len(e) or cKDTree(x['q'][m]).query(own)[0].min() > 1.6 * x['step'] + 1: empty.append(f"{pid}: {x['name'] or 'without a name'} at {x['q'][m].mean(0).round().astype(int).tolist()}{w}")
    out['muscles'] = dict(with_a_nerve=len(twigs) - len(miss), without=miss, pieces=pieces, pieces_without=empty, ends_inside_each=dict(least=int(min(twigs)), middle=int(np.median(twigs)), most=int(max(twigs))))
    strange = sorted({f"{t.split('|')[1]}: {p}" for t, p in zip(tag, part) if t.startswith('muscle|') and t.split('|')[2] and p.split('-')[0] in ('left', 'right') and p.split('-')[0] != t.split('|')[2]}); out['muscles']['nerve_of_the_other_side'] = strange
    # ------------------------------------------------ every organ with threads of the nerves its row names, on its face or inside it
    from organs import face
    got, bare = {}, []; o = sort[I] == 2; Qo, Io = Q[o], I[o]
    for r in rows:
        if r['kind'] == 'cord' and not any(p in part[sort == 2] for p in r['parts']): bare.append(r['id'])
        if r['kind'] != 'organ': continue
        for pid in r['ids']:
            F, _ = face(pid); k = np.flatnonzero(((Qo > F.v.min(0) - 3) & (Qo < F.v.max(0) + 3)).all(1)); d_, i_ = F.tree.query(Qo[k]); m = (d_ < 3) | (((Qo[k] - F.v[i_]) * F.n[i_]).sum(1) < 0); t_ = np.unique(Io[k[m]]); got[pid] = {q: int((part[t_] == q).sum()) for q in r['parts'] if (part[t_] == q).any()}
            if not got[pid]: bare.append(pid)
    out['organs'] = dict(threads_on_or_in_each=got, without=bare)
    # ------------------------------------------------ how closely the ends lie in the skin, region by region, against the spacing asked for
    a = body.areas(B.v, B.f); want = spacing(B); e = P[ends]; i = S.tree.query(e)[1]; r = B.region; back = np.isin(name, ('radial back', 'ulnar back')); sole = np.isin(name, ('inner sole', 'outer sole', 'heel')); face = np.isin(name, ('maxillary', 'temple', 'mandibular')) | ((name == 'ophthalmic') & (B.z < 1590)); reg = {}
    for nm, m in (('fingertips', (r == HAND) & ~back & (B.segment == 4)), ('fingers', (r == HAND) & ~back & np.isin(B.segment, (2, 3))), ('palm', (r == HAND) & ~back & (B.segment < 2)), ('back of the hand', (r == HAND) & back), ('face', (r == HEAD) & face), ('scalp and neck', ((r == HEAD) | (r == NECK)) & ~face), ('arm', r == ARM), ('trunk', r == TRUNK), ('leg', r == LEG), ('top of the foot', (r == FOOT) & ~sole), ('sole', (r == FOOT) & sole)):
        k = int(m[i].sum()); reg[nm] = dict(ends=k, cm2=round(float(a[m].sum() / 100)), spacing_mm=round(float(np.sqrt(a[m].sum() / max(k, 1))), 1), wanted_mm=round(float(np.sqrt(a[m].sum() / (a[m] / want[m] ** 2).sum())), 1))
    zone = B.area * 2 + (B.side < 0); asked = np.bincount(zone, a / want ** 2); has = np.bincount(zone[i], minlength=len(asked)); share = has / np.maximum(asked, 1e-9); k = np.argsort(share); k = k[asked[k] >= 1]
    out['skin_areas_by_ends'] = dict(measured='ends in each skin area and side against the number wanted there', areas=len(k), under_half=[f"{B.names[z_ // 2]} {'right' if z_ % 2 else 'left'}: {has[z_]} of {asked[z_]:.0f}" for z_ in k if share[z_] < .5], lowest=[f"{B.names[z_ // 2]} {'right' if z_ % 2 else 'left'}: {has[z_]} of {asked[z_]:.0f}" for z_ in k[:6]])
    # ------------------------------------------------ every thread against the table: does a row name its nerve for the muscle, the organ or the skin where it ends?
    plain = lambda p: re.sub('^(left|right)-', '', str(p)); by = {}; end = dict(zip(np.flatnonzero(sort == 0), name[i])); wrong = []
    stem = {'@' + r_['id']: r_['tubes'][0][0] for r_ in rows if r_['kind'] == 'muscle' and r_['tubes']}
    for r_ in rows:
        nerves = {stem.get(x[0], x[0]) for x in r_['tubes'] + r_.get('also', []) + sum((r_.get('heads') or {}).values(), [])} if r_['kind'] == 'muscle' else {plain(p) for p in r_['parts']}
        for x in [r_['id']] + r_.get('ids', []) + r_.get('area', []) + ['any'] * (r_['kind'] in ('organ', 'cord')): by.setdefault((r_['kind'].replace('cord', 'organ'), x), set()).update(nerves)
    for j, (t_, p) in enumerate(zip(tag, part)):
        kind, what = str(t_).split('|')[:2]; what = 'any' if what in ('cord', 'artery') else what if (kind, what) in by else str(end[j]) if kind == 'skin' else plain(what)
        if plain(p) not in by.get((kind, what), ()): wrong.append(f'{kind} {what}: {p}')
    out['threads_whose_nerve_no_row_names'] = dict(threads=len(wrong), which=sorted(set(wrong))[:10])
    out['spacing'] = reg; json.dump(out, open(body.HERE + '/measure.json', 'w'), indent=1); return out


if __name__ == '__main__':
    o = main('list' in sys.argv); print(json.dumps(o)[:2600])
