"""Lays the lines of routes.py among the shapes of this body, the left side first, the right side mirrored and settled among its own neighbours.
lay(S) returns {name: dict(part, p=line, r=half-widths)} in millimetres. A branch begins inside its nerve and leaves it along the nerve's own direction."""
from scene import *
import routes as R


def lay(S, say=False):
    out = {}
    for side, sg in (('left', 1), ('right', -1)):
        def M(p): q = np.array(p, float); q[..., 0] = q[..., 0] if sg > 0 else 2 * R.MID - q[..., 0]; return q
        def onto(p, what, depth, mirrored=False):                                                        # moves a point along the shortest way until it lies `depth` mm inside a shape
            q = (p if mirrored else M(p))[None]
            for _ in range(5): d, g, _w = S.sd(q, what); q = q - g * (d + depth)[:, None]
            return q[0]
        def put(part, name, pts, r, **k):
            key = f'{side}-{name}'; k['skip'] = {'soft': (0., 3.), **k.get('skip', {})}; k['touches'] = tuple(f'{side}-{t}' for t in k.get('touches', ())); S.course(key, pts, r, **k); p, w = S.lines[key]; out[key] = dict(part=f'{side}-{part}', p=p, r=w)
            if say: S.report(key)
        def branch(part, stem, name, pts, r, back=5., mirrored=False, **k):
            p, w = S.lines[f'{side}-{stem}']; a = arc(p); pts = [np.array(q) if mirrored else M(q) for q in pts]; i = nearest(p, pts[0])[0]; at = lambda s: np.array([np.interp(max(s, .6), a, p[:, c]) for c in range(3)]); s = a[i] - back
            r = [(0, min(r[0][1], .8 * np.interp(s, a, w))), *r[1:]]; put(part, name, [at(s), at(s + 1.5), at(s + 3)] + pts, r, hold=(0, 1, 2, *k.pop('hold', ())), touches=(stem, *k.pop('touches', ())), clear=back + 4, **k)
        L = lambda a, b: a if sg > 0 else b
        ring = lambda sid, y: S.all[sid].v[(abs(S.all[sid].v[:, 1] - y) < .7) & (abs(S.all[sid].v[:, 0]) < 19.5)].mean(0)      # middle of a branch of the oculomotor nerve near its back end

        q = R.OCULOMOTOR; P = M(q['pts']); P[0] = onto(q['pts'][0], 'brain-stem', .6); P = np.vstack([P, [ring(L('FJ1321', 'FJ1372'), y) for y in R.OCULOMOTOR_IN[0]]]); own = {'eye-socket-nerves': None}
        put('eye-socket-nerves', 'oculomotor', P, q['r'], hold=(0, -1, -2), skip=own)
        branch('eye-socket-nerves', 'oculomotor', 'oculomotor lower branch', [ring(L('FJ1293', 'FJ1344'), y) for y in R.OCULOMOTOR_IN[1]], R.OCULOMOTOR_LOW, back=4.5, mirrored=True, hold=(-1,), stiff=3., skip=own)
        q = R.ABDUCENS; P = M(q['pts']); P[0] = onto(q['pts'][0], 'brain-stem', .6); P[-1] = onto(q['pts'][-1], L('FJ1304', 'FJ1355'), .5); put('abducens-nerve', 'abducens', P, q['r'], hold=(0, -1))
        q = R.ACOUSTIC; P = M(q['pts']); P[0] = onto(q['pts'][0], 'brain-stem', .7); put('vestibulocochlear-nerve', 'acoustic', P, q['r'], hold=(0, -1))
        branch('vestibulocochlear-nerve', 'acoustic', 'cochlear', *R.COCHLEAR, back=6., hold=(-1,), skip={'temporal': (0., .5)})

        q = R.GLOSSO; P = np.vstack([onto(q['pts'][0], 'brain-stem', .6), M(q['pts'])]); put('glossopharyngeal-nerve', 'glossopharyngeal', P, q['r'], hold=(0,), skip={'FJ2746|FJ2758': (0., 7.), 'digastric': (0., 3.), 'external-carotid': (0., 18.), 'neck-lymph': (0., .3)})
        for i, p in enumerate(R.GLOSSO_ROOTS): a = S.lines[f'{side}-glossopharyngeal'][0]; s = arc(a); put('glossopharyngeal-nerve', f'glossopharyngeal rootlet {i + 1}', np.array([onto(p, 'brain-stem', .5)] + [a[np.abs(s - x).argmin()] for x in (6 + i, 8 + i, 9.6 + i)]), .32, hold=(0, -1, -2), touches=('glossopharyngeal', 'glossopharyngeal rootlet 1'), clear=20)
        for n, (pts, r) in R.GLOSSO_BRANCHES.items():
            P = M(pts); inside_ = {'to the stylopharyngeus': (L('FJ2746', 'FJ2758'), .8), 'to the carotid sinus': (f'{side}-carotid-artery', .45)}.get(n)
            if inside_: P[-1] = onto(P[-1], *inside_, True)
            branch('glossopharyngeal-nerve', 'glossopharyngeal', f'glossopharyngeal {n}', P, r, back=R.GLOSSO_BACK.get(n, 5.), mirrored=True, hold=(-1,) if inside_ else (), skip={'tonsil|tongue|FJ2746|FJ2758|FJ2742|FJ2754': (0., .3)})

        soft = {'occipital': (0., 1.), 'tongue': (0., .3), 'FJ2739|FJ2751': (0., 3.), 'digastric|stylohyoid': (0., 11.), 'FJ2742|FJ2754': (0., .3), 'external-carotid': (.1, 30.),
                'FJ2761': (0., ('by place', lambda P: np.where(P[:, 1] > R.HYPO_FREE, 6., .3)))}                    # it runs on the tongue's outer side until it enters it further forward
        q = R.HYPO; P = M(q['pts']); P[0] = onto(q['pts'][0], 'brain-stem', .5); put('hypoglossal-nerve', 'hypoglossal', P, q['r'], hold=(0, 1, 2, 3, 4), skip=soft, stiff=3.5); a = S.lines[f'{side}-hypoglossal'][0]; sa = arc(a)
        for n, pts in R.HYPO_BUNDLES.items():
            j = sa[nearest(a, M((15.4, -76.0, 1489.8)))[0]]; put('hypoglossal-nerve', n, np.array([onto(pts[0], 'brain-stem', .5)] + [M(x) for x in pts[1:]] + [a[np.abs(sa - j - x).argmin()] for x in (.6, 2.5, 5)]), [(0, .3), (.35, .42), (1, .5)], hold=(0, -1, -2, -3), touches=('hypoglossal',), clear=9, skip=soft)
        for n, pts in R.HYPO_ROOTS.items():
            b = S.lines[f'{side}-{n}'][0]; s = arc(b)
            for i, p in enumerate(pts): put('hypoglossal-nerve', f'{n} rootlet {i + 1}', np.array([onto(p, 'brain-stem', .5)] + [b[np.abs(s - x).argmin()] for x in (3.6 + .8 * i, 5 + .8 * i, 6.5 + .8 * i)]), .28, hold=(0, -1, -2), touches=(n, f'{n} rootlet 1'), clear=20, skip=soft)
        for n, (pts, r) in R.HYPO_BRANCHES.items(): branch('hypoglossal-nerve', 'hypoglossal', f'hypoglossal {n}', pts, r, skip={'tongue': (0., .3)})

        for n, pts in R.RAMI.items():
            to = f'{side}-cervical-plexus|{side}-cervical-spinal' if n in ('C1', 'C2', 'C3', 'C4') else f'{side}-brachial-plexus|{side}-cervical-spinal'; P = M(pts); P[0] = onto(P[0], f'{side}-sympathetic-trunk', .7, True); P[-1] = onto(P[-1], to, .5, True)
            put('sympathetic-trunk', f'ramus {n}', P, .4, hold=(0, -1), skip={'cervical-spinal|cervical-plexus|brachial-plexus|sympathetic': (0., 0.), 'deep-neck-flexors|FJ1570|FJ1592': (0., 6.)}, stiff=3.5, touches=[f'ramus C{i}' for i in range(1, 9)], clear=3)
        q = R.DUCT; put('submandibular-gland', 'duct', M(q['pts']), q['r'], hold=(0, -1), skip={'submandibular|sublingual': None, 'tongue': (0., .3)})
    return out


if __name__ == '__main__':
    import time; t = time.time(); S = Scene(); L = lay(S, True); print(time.time() - t)
