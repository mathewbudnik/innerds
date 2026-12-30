"""Where every nerve runs. Left side first; the right side is its mirror image, except the vagus and phrenic nerves.
All numbers are millimetres in the body's own frame. The names in brackets [..] are the ids in sources.json."""
from spine import *

D = lambda area: 2 * np.sqrt(area / np.pi)          # diameter of a round nerve with this cross-section (mm2)


# Muscles are a soft obstacle: a nerve runs between them, or on them when it goes to the skin. This table names the muscles that a nerve does enter or pass
# through: (nerve, muscle, from, to), as fractions of its length [gray, 64608-69251].
THROUGH = [(a, re.compile(b, re.I), c, d) for a, b, c, d in (
    ('back branch', '.', 0, 1), ('.', 'platysma|papillary', 0, 1), ('^sacral-spinal', 'coccygeus', 0, 1), ('^lumbar-plexus(?!.*(genito|ilio))|: femoral$|: obturator$|: tie to L', 'psoas', 0, 1), (': genitofemoral$', 'psoas', 0, .23), (': ilio', 'psoas', 0, .18), ('^intercostal', 'intercostal|transversus thoracis|diaphragm', 0, 1),
    ('^intercostal.*skin branch', 'serratus|oblique', 0, .4), (': T[1-6] (left|right)$', 'pectoralis major', .85, 1), (': T([7-9]|1.) (left|right)$|: ilio', 'external oblique', .85, 1), (': (phrenic|vagus)', 'diaphragm', 0, 1),
    (': accessory', 'sternocleido', 0, .6), (': accessory', 'trapezius', .8, 1), (': greater occipital', 'semispinalis capitis|trapezius', .1, .7), ('superior laryngeal|recurrent', 'constrictor|crico', .8, 1),
    (': musculocutaneous$', 'coracobrachialis', .081, 1), ('branch to biceps', 'biceps', .3, 1), (': axillary$', 'deltoid|teres minor', .6, 1), ('suprascapular', 'spinatus', 0, 1), ('interosseous\\)', 'supinator', 0, 1), ('posterior cutaneous of forearm', 'lateral head.*triceps', 0, .2), ('long thoracic', 'scalenus', 0, .4),
    ('anterior interosseous', 'pronator quadratus', .75, 1), ('thumb muscles', 'pollicis', 0, 1), ('ulnar, deep branch', 'pollicis|digiti|interosse', 0, 1),
    ('to rectus femoris', 'rectus femoris', .6, 1), ('to vastus', 'vastus', .75, 1), ('front skin branch, middle', 'sartorius', 0, .5), ('obturator, back', 'obturator externus', 0, .4), ('obturator, (front|back)', 'adductor|gracilis', .8, 1),
    ('superior gluteal', 'gluteus|tensor', .85, 1), ('inferior gluteal', 'gluteus maximus', .4, 1), ('hamstring', 'biceps|semi|adductor magnus', .5, 1), ('back passage|perineal', 'puborectalis|sphincter', .6, 1),
    ('calf muscle', 'gastrocnemius', .4, 1), (': tibial$', 'soleus', .24, .34), (': common fibular$', 'fibularis longus', .6, 1), (': superficial fibular$', 'fibularis longus', 0, .35), (': deep fibular$', 'fibularis longus|extensor digitorum longus', 0, .1), ('below the kneecap', 'sartorius', 0, .6), ('outer sole nerve, deep', 'hallucis|interosse', 0, 1))]
ON_TOP = [(re.compile(a), u) for a, u in (                                                  # these come to lie on the muscles, clear of them, from the given fraction of their length on
    ('skin branch|front skin|supraclavicular|auricular|lesser occipital|transverse cervical|back of|superficial fibular, |heel branch|ball of the thumb|sural, |forearm, back branch|cutaneous, back branch', 0),
    (': (greater occipital|sural)$', .15), (': genitofemoral$', .24), ('to the skin of the thigh|: lateral femoral cutaneous$|posterior cutaneous of forearm|medial cutaneous of forearm', .22), ('long thoracic$', .4), (': (saphenous|musculocutaneous)$', .44), ('upper lateral cutaneous', .5), (': superficial fibular$', .6))]


class Nerves:
    """Collects tubes. A route is settled into the body as soon as it is added, so that later branches can start inside it."""
    def __init__(s):
        s.tubes = []; s.BONE = bone_field(); s.SKIN = skin_field(); s.named = {}
        s.ART = Field(shapes('arter|aorta|trunk', exclude='cerebr|cerebell|pontine|corpus|vein'), 1.0, 'arteries')
        s.VEN = Field(shapes(kinds=['veins'], exclude='cerebr|cerebell|sinus'), 1.2, 'veins'); s.MUS = Field(shapes(kinds=['muscles']) + shapes('^(ascending|descending) part of (left|right) trapezius'), 2.0, 'muscles')
        s.each, s.bones, s.arteries = ([F.single(k) for k in range(len(F.names))] for F in (s.MUS, s.BONE, s.ART))

    def add(s, part, pts, d, src=None, dst=None, name='', side='left', thin=1.0, wide=None, start='tip', end='tip', free=None, clear=.35, depth=2.0, vessels=True,
            step=1.5, bulge=(), sides=None, gap=5.0, back=1.5, on=2.0, pin=(), sm=None, avoid=(), beside=(0, 0, 0)):
        """pts: way points; d: diameter, or [(fraction, diameter)] (of a round nerve with the same area); thin: thickness / width. sides: of the finished tube, where they do not follow from its width.
        src, dst: (tube, place) where this one leaves or enters another; place is a fraction of its length or the point nearest to it.
        gap: how far it runs along its parent before it turns away (0: straight out of it, negative: against the parent's direction); on: the same where it enters.
        beside: how far from its parent's middle it starts. sm: stiffness of the line in mm (turns tighter than this are straightened).
        avoid: names (patterns) of other shapes that it must not enter, given for the left side."""
        pts = [np.asarray(q, float) for q in pts]; links = []; pins = list(pin); held = []
        if src is not None:
            o = s.spot(*src); f = s.walk(src[0]); pts = ([f(o - np.sign(gap) * back) + beside, f(o + gap * .5) + beside] if gap else [f(o)]) + pts; links.append((0, s.index(src[0]), o - np.sign(gap) * back)); start = 'hid'; pins.append(0); held += [back + abs(gap) * .5] if gap else []
        if dst is not None:
            o = s.spot(*dst); f = s.walk(dst[0]); pts = pts + ([f(o), f(o + on)] if on else [f(o)]); links.append((-1, s.index(dst[0]), o + on)); end = 'hid'; pins.append(-1); held += [-on] if on else []
        p = spline(pts, step)
        a = arc(p); L = a[-1]; u = a / L; dd = np.full(len(p), float(d)) if np.isscalar(d) else np.interp(u, *np.array(d, float).T); most = dd.max(); pins += [int(np.abs(a - h % L).argmin()) for h in held]
        size = lambda k, o: 2 * np.interp(o, arc(k['p']), np.minimum(k['a'], k['b']))
        if src is not None: dd = np.minimum(dd, .8 * size(src[0], links[0][2]) + .4 * np.maximum(0, a - abs(gap) * .5 - back))                  # thinner than its parent while inside it
        if dst is not None: dd = np.minimum(dd, .8 * size(dst[0], links[-1][2]) + .4 * np.maximum(0, L - a - on - 1))
        for c, w, g in bulge:                                                     # swellings (ganglia): place, half-length, diameter
            i, _ = nearest(p, c); dd = np.maximum(dd, dd + (g - dd) * np.exp(-((a - a[i]) / w) ** 2 * 1.4))
        draw = np.ones(len(p))
        for on_, far_ in ((start == 'tip', a), (end == 'tip', L - a)):            # free ends are drawn out
            if on_: k = max(2.2 * dd[far_.argmin()], 1.5); draw *= .35 + .65 * np.clip(far_ / k, 0, 1)
        th = np.interp(u, *np.array(thin, float).T) if not np.isscalar(thin) else np.full(len(p), float(thin)); dd = dd * draw
        fr = np.zeros(len(p), bool) if free is None else np.ones(len(p), bool) if free is True else np.asarray(free(p), bool)
        t = dict(part=part, side=side, name=name or part, T=p, a=dd / 2 / np.sqrt(th), b=dd / 2 * np.sqrt(th), draw=draw, wide=wide, start=start, end=end, free=fr, clear=clear, depth=depth,
                 vessels=vessels, pins=sorted({i % len(p) for i in pins}), links=links, beside=A(*beside), sides=sides, avoid=avoid, bulge=bool(bulge), sm=min(sm, L / 3) if sm else min(6 + 1.1 * most + min(L / 40, 10), L / 4))                  # thick and long nerves bend in wider curves
        s.settle(t); first = t
        for k in (1.5, 2.2, 3.2) if part != 'cauda-equina' else ():               # then as stiff as its surroundings allow, for a line with few bends
            q = {**t, 'sm': min(first['sm'] * k, L / 3)}; s.settle(q)
            if np.linalg.norm(q['p'] - first['p'], axis=1).max() > 2.5 or q['hard'] > max(first['hard'], 0) + .1 or q['soft'] > max(first['soft'], 0) + .4: break
            t = q
        s.tubes.append(t); return t

    def may(s, t, a):
        """for every muscle of the body and every place a (0 to 1) along a nerve: does the nerve belong inside that muscle?"""
        m = np.zeros((len(s.MUS.names), len(a)), bool)
        for n, x, u, w in THROUGH:
            if re.search(n, f"{t['part']}: {t['name']}"): m[[k for k, q in enumerate(s.MUS.names) if x.search(q)]] |= (a >= u) & (a <= w)
        return m

    def field(s, name, side='left'):
        """distance to the shapes that a pattern names (given for the left side)"""
        if name == CORD: return s.cord
        if side == 'right': name = re.sub('left|right', lambda m: {'left': 'right', 'right': 'left'}[m[0].lower()], name, flags=re.I)
        if name not in s.named: s.named[name] = Field(shapes(f'^({name})$'), .8)
        return s.named[name]

    def alone(s, name, side='left'):
        """the shapes that a pattern names, each for itself"""
        F = s.field(name, side)
        if not hasattr(F, 'alone'): F.alone = [F.single(k) for k in range(len(F.names))]
        return F.alone

    def settle(s, t):
        """the smoothest line near the route t['T'] that is clear of bone, vessels, skin and the muscles that the nerve does not enter"""
        T = t['T']; n = len(T); r = (np.maximum(t['a'], t['b']) if t['wide'] is None else t['b'] + (t['a'] - t['b']) * .5) * 1.1; 
        things = [(s.BONE, r + t['clear'], 500., t['free'])] + [(s.field(k, t['side']), r + .2, 100., np.arange(n) <= (s.cord(T)[0] > r).argmax() if k == CORD else None) for k in t['avoid']] + ([(s.ART, r + .25, 60., None), (s.VEN, r + .15, 15., None)] if t['vessels'] else [])
        a = arc(T) / arc(T)[-1]; may = s.may(t, a); top = np.any([a >= u for x, u in ON_TOP if x.search(f"{t['part']}: {t['name']}")] + [a > 2], axis=0); lo, hi = T.min(0) - 8, T.max(0) + 8; muscles = [(F, may[k]) for k, F in enumerate(s.each) if (F.box[0] < hi).all() and (F.box[1] > lo).all() and not may[k].all()]

        def near(P):
            out = []; add = lambda m, x, g, k: out.append((np.nonzero(m)[0], x[m], g[m], np.broadcast_to(k, len(m))[m]))
            for F, want, k, skip in things: sd, g = F(P, reach=30 if F is s.BONE else 15); x = want - sd; add((x > -5) & (sd < 15) & (True if skip is None else ~skip), x, g, k)
            sd, h = s.SKIN(P, reach=60); x = r + t['depth'] + sd; add((x > -5) & (sd < 12), x, -h, 500.)
            for F, ok in muscles:                                                 # a nerve that lies on the muscles is lifted towards the skin, one between two of them may dip a little into them
                sd, g = F(P, reach=15); m = (sd < 5) & ~ok
                if m.any():
                    add(m, np.where(top, r + .2, .7 * r) - sd, np.where((top & ((g * h).sum(1) < -.2))[:, None], h, g), np.where(top, 12., 4.))
            return [np.concatenate(q) for q in zip(*out)]
        t['p'] = settle(T, t['sm'], near, t['pins']); t['moved'] = float(np.linalg.norm(t['p'] - T, axis=1).max()); i, x, g, k = near(t['p']); t['hard'], t['soft'] = (float(x[m].max(initial=-9)) for m in (k > 50, k < 50))                  # what is still too close, mm

    @staticmethod
    def walk(t):
        """a function that gives the point at a distance (mm) along a tube's centre line"""
        p = t['p']; a = arc(p); return lambda x: np.array([np.interp(np.clip(x, 0, a[-1]), a, p[:, k]) for k in range(3)])

    @staticmethod
    def spot(t, q): a = arc(t['p']); return a[nearest(t['p'], q)[0]] if np.ndim(q) else float(np.clip(q, 0, 1) * a[-1])

    def cut(s, t, q, part, name, lap=8.0):
        """hand a finished route over to another part at the place q: both pieces keep the same centre line and overlap by `lap` mm"""
        a = arc(t['p']); o = s.spot(t, q); i, j = np.searchsorted(a, [o, o + lap]); ramp = lambda x: .94 + .06 * np.clip(x / (lap / 2), 0, 1); up, down = ramp(a[i:] - a[i]), ramp(a[j] - a[:j + 1]); whole = dict(t)
        n = {**t, 'part': part, 'name': name, 'start': 'hid', 'links': [(0, s.index(t), a[i])] + [l for l in t['links'] if l[0] == -1]}
        for k in ('T', 'p', 'a', 'b', 'free', 'draw'): n[k] = t[k][i:]; t[k] = t[k][:j + 1]
        for k in 'ab': n[k] = n[k] * up; t[k] = t[k] * down
        t['end'] = 'hid'; t['links'] = [l for l in t['links'] if l[0] == 0]; t['next'] = len(s.tubes); t['whole'] = whole, i, j; s.tubes.append(n); return n

    def right(s):
        """the right side as the mirror image of the left, settled again among the vessels and bones of the right side"""
        s.new = new = {}; ready = {}
        for i, t in enumerate(list(s.tubes)):
            if t['side'] != 'left': continue
            w, i0, j0 = t.get('whole', (t, 0, 0)); q = {**w, 'side': 'right', 'links': [], 'beside': t['beside'] * A(-1, 1, 1), 'T': mirror(w['T'])}
            if t['wide'] is not None: q['wide'] = np.asarray(t['wide'], float) * A(-1, 1, 1)
            if i in ready: q['p'] = ready[i]; q['links'] = [(e, new.get(k, k), o) for e, k, o in t['links']]
            else:
                a = arc(q['T']); D = np.zeros_like(q['T'])
                for e, k, o in w['links']:                                        # follow a parent that has moved a little
                    k = new.get(k, k); D += (s.walk(s.tubes[k])(o) + (0 if e else q['beside']) - q['T'][e]) * np.exp(-(np.abs(a - a[e]) / 12) ** 2)[:, None]; q['links'].append((e, k, o))
                q['T'] = q['T'] + D; s.settle(q)
            if j0:                                                                # a nerve that goes on under another name is settled in one piece
                ready[t['next']] = q['p'][i0:]; q['p'] = q['p'][:j0 + 1]; q['links'] = [l for l in q['links'] if l[0] == 0]; q.update({k: t[k] for k in ('a', 'b', 'free', 'draw', 'end', 'next')}); q['T'] = q['T'][:j0 + 1]
            new[i] = len(s.tubes); s.tubes.append(q)
        for i, j in new.items():
            if 'next' in s.tubes[j]: s.tubes[j]['next'] = new[s.tubes[i]['next']]

    def tuck(s):
        """A nerve that divides ends inside one of its branches, so that no stump shows beyond the fork, and its branches together are as thick there as it was itself.
        In the same way the lower spinal nerves begin inside their roots."""
        soft = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        for i, t in enumerate(s.tubes):
            for e, how in ((-1, 'end'), (0, 'start')):
                a = arc(t['p']); L = a[-1]; far = lambda o: L - o if e else o; kids = [(far(o), j, c) for j, c in enumerate(s.tubes) for f, k, o in c['links'] if k == i and f == (0 if e else -1)]
                if t[how] != 'tip' or not kids or min(kids)[0] > (30 if np.interp(far(min(kids)[0]), a, np.maximum(t['a'], t['b'])) > 1.2 else 18): continue
                last = min(kids)[0]; thick = lambda c: np.interp(9, arc(c['p']), (c['a'] * c['b'])[::1 if e else -1]) ** .5; o, j, h = max((k for k in kids if k[0] < last + 5), key=lambda k: thick(k[2]))
                full = {k: t[k] / t['draw'] for k in 'ab'}; R = np.interp(far(o), a, (full['a'] * full['b']) ** .5); reach = min(2.5 * R + 3, .5 * arc(h['p'])[-1]); line = h['p'] if e else h['p'][::-1]; b = arc(line); m = (b > .5) & (b <= reach); x = b[m] / reach
                keep = a <= far(o) if e else a >= o; glue = lambda own, more: np.concatenate([own[keep], more] if e else [more[::-1], own[keep]])
                new = {k: glue(full[k], np.interp(far(o), a, full[k]) * (1 - soft(x)) + .7 * h[k][::1 if e else -1][m] * soft(x)) for k in 'ab'}
                t['p'] = glue(t['p'], line[m]); g = keep.sum() if e else m.sum(); g = slice(max(g - 7, 0), g + 7); t['p'][g] = soften(t['p'][g], 5); t['free'] = glue(t['free'], h['free'][::1 if e else -1][m]); t.update(new); t['draw'] = np.ones(len(t['p'])); t[how] = 'hid'; t['fork'] = {**t.get('fork', {}), e: b[m][-1]}; t['links'] = t['links'] + [(e, j, b[m][-1] if e else b[-1] - b[m][-1])]
                if not e: s.shift(i, reach - o)
                fork = [c for f, j, c in kids if f < last + 14]; w = np.clip((R ** 2 / sum(thick(c) ** 2 for c in fork)) ** .5, 1, 1.45)
                for c in fork if e else []:
                    x = arc(c['p'])
                    for k in 'ab': c[k] = np.minimum(c[k] * (1 + (w - 1) * (1 - soft((x - 4) / 16))), np.maximum(c[k], .85 * R + .4 * np.maximum(0, x - 4)))
        for i, t in enumerate(s.tubes):                                           # no end is wider than the nerve in which it is hidden
            for e, k, o in t['links']:
                if s.tubes[k].get('next') == i: continue
                u = s.tubes[k]; a = arc(t['p']); same = 0 if e else sum(g == 0 and m == k and abs(x - o) < .3 for c in s.tubes[:i] for g, m, x in c['links']); w, h = (np.interp(o, arc(u['p']), u[x]) for x in 'ab'); off = 0 if e else np.linalg.norm(t['beside']); room = (min(.72 * h, .85 * (w - off)) if off else (.85 - .04 * same) * min(w, h)) + .25 * np.abs(a - a[e])
                for x in 'ab': t[x] = np.minimum(t[x], room)

    def shift(s, i, d):
        """tube i has grown by d mm at its beginning: the places where others join it move on"""
        for c in s.tubes: c['links'] = [(e, k, o + d if k == i else o) for e, k, o in c['links']]

    def index(s, t): return next(i for i, x in enumerate(s.tubes) if x is t)

    def twin(s, t): return s.tubes[s.new[s.index(t)]]

    def thread(s, a, b, r=1.0, pad=8, step=1.0, every=5):
        """way points of the shortest open way between two places, at least r (mm) from bone where that is possible"""
        a, b = np.asarray(a, float), np.asarray(b, float); lo, hi = np.minimum(a, b) - pad, np.maximum(a, b) + pad; G = [np.arange(l, h + 1e-6, step) for l, h in zip(lo, hi)]
        X = np.stack(np.meshgrid(*G, indexing='ij'), -1); n = X.shape[:3]; P = X.reshape(-1, 3); sd = s.BONE(P, reach=8)[0]; cost = 1 + 3 * np.clip((r + 1.6 - sd) / 1.6, 0, 1) ** 2 + 80 * (sd < r + .1) + 400 * (sd < 0)
        ix = np.arange(len(P)).reshape(n); I, J, W = [], [], []
        for d in [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)]:
            u = ix[tuple(slice(max(0, -q), m - max(0, q)) for q, m in zip(d, n))].ravel(); v = ix[tuple(slice(max(0, q), m - max(0, -q)) for q, m in zip(d, n))].ravel()
            I.append(u); J.append(v); W.append(np.linalg.norm(d) * step * (cost[u] + cost[v]) / 2)
        M = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (len(P),) * 2).tocsr(); i, j = (int(np.linalg.norm(P - q, axis=1).argmin()) for q in (a, b))
        pre = dijkstra(M, directed=False, indices=i, return_predecessors=True)[1]; path = [j]
        while path[-1] != i: path.append(pre[path[-1]])
        p = soften(P[path[::-1]], 3); return list(resample(p, every)[1:-1])

    def deep(s, p, d, most=99.0):
        """the point at depth d (mm) under the skin, straight below the place on the skin nearest to p; it is moved outwards by `most` mm at the most"""
        q = np.atleast_2d(np.asarray(p, float)); left = np.full(len(q), float(most))
        for _ in range(3): sd, g = s.SKIN(q); m = np.minimum(-sd - d, left); left = left - np.maximum(m, 0); q = q + g * m[:, None]
        return q

    def front(s, p, d=3.0):
        """the point at depth d (mm) under the skin straight in front of p"""
        q = np.asarray(p, float) - np.outer(np.arange(90.), A(0, 1, 0)); return q[np.nonzero(s.SKIN(q)[0] > -d)[0][0]]


class Skin(Field):
    def __init__(s, data): s.names = ['skin']; s.load(data)
    def __call__(s, p, reach=np.inf):
        sd, g = super().__call__(p, reach); m = sd > 12; return np.where(m, -sd, sd), np.where(m[:, None], -g, g)      # no nerve runs more than 12 mm outside


def skin_field():
    """The outer face of the skin. The body's skin is a closed shell with two walls that meet in sharp folds round the eyes;
    cut there it falls into two large sheets, and the larger one is the outer face."""
    def make():
        v, f = mesh('FJ2810'); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar = np.linalg.norm(n, axis=1) / 2; n /= 2 * ar[:, None] + 1e-12
        e = np.sort(np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]), 1); t = np.tile(np.arange(len(f)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, t = e[o], t[o]
        same = (e[1:] == e[:-1]).all(1); a, b = t[:-1][same], t[1:][same]; k = (n[a] * n[b]).sum(1) > .8
        m, l = connected_components(coo_matrix((np.ones(k.sum()), (a[k], b[k])), (len(f),) * 2), directed=False); out = (l == np.bincount(l, ar, m).argmax()) & (ar > 1e-7)
        p, i = scatter(v, f[out], ar[out], 1.5); return p, i, v[f[out]], pseudo_normals(v, f[out]), np.zeros(out.sum(), np.int32)
    return Skin(cached('skin', make))


# ---------------------------------------------------------------- spinal cord, roots and spinal nerves
SEG = [1.6, 2.2, 3.5, 3.5, 3.5, 3.3, 3.2, 3.4, 3.6, 3.9, 4.4, 5, 5.1, 5.6, 5.6, 5.4, 5.1, 4.7, 4.3, 3.9, 3.6, 2.8, 2.4, 2.2, 1.7, 1.5, 1.6, 1.4, 1.3, .9, .4]      # length of each segment, % of the cord [frostell]
WIDE = [11.3, 11.5, 12, 12.8, 13.3, 13.1, 12.5, 11.3, 10.7, 10, 9.6, 9.5, 9.2, 8.7, 8.4, 8.3, 8.6, 8.6, 8.3, 8.2, 8.6, 9.1, 9.4, 9.3, 8.8, 8.4, 7.1, 6.3, 5.5, 4.7, 3.2]       # width of the cord at each segment [frostell]
DEEP = [8.3, 8.2, 8, 7.7, 7.4, 7, 6.9, 6.8, 6.9, 6.9, 6.8, 6.6, 6.4, 6.4, 6.3, 6.3, 6.5, 6.5, 6.4, 6.4, 6.7, 7.2, 7.5, 7.5, 7.1, 6.8, 5.8, 5.2, 4.6, 3.9, 2.7]                  # front to back [frostell]
CAUDA = dict(L1=1.1, L2=1.1, L3=1.5, L4=1.3, L5=1.2, S1=1.0, S2=.5, S3=.5, S4=.5, S5=.5, Co1=.5)                                                                              # diameter of one root in the cauda equina [rootlets-model]
GANGLION = dict(C5=2.5, C6=3.3, C7=3.4, L1=3.2, L2=4.3, L3=4.9, L4=6.1, L5=6.5)                                                                                               # width of the ganglion [bp-mri, drg-loc]
STEM = dict(C1=1.6, C2=2.2, C3=2.0, C4=2.1, C5=2.2, C6=2.9, C7=2.8, C8=2.8, T1=2.4, L1=2.6, L2=3.2, L3=3.8, L4=4.6, L5=5.2, S1=5.2, S2=3.3, S3=2.4, S4=1.8, S5=1.1, Co1=.9)       # spinal nerve beyond the ganglion [bp-mri, ls-mrn, s2-pudendal]; the rest chosen between them
TIP_Z = 1050.0                                                                                                                                                              # lower edge of L1 [conus-level, sp-conus]
MEDULLA = 1464.0                                                                                                                                                            # lower end of the body's own medulla [measured]


def spine(N, G):
    c = cached('canal', canal); z, a, b = c[:, 0], c[:, 1], c[:, 2]; ok = np.isfinite(a) & np.isfinite(b) & (b - a < 21) & (b - a > 11)
    half = np.interp(-z, -z[ok], ((b - a) / 2)[ok]); fa = np.isfinite(a); front = np.interp(-z, -z[fa], a[fa]); mid = front + half
    mid = np.where(z > 1466, np.interp(z, [1466, 1478], [-59.5, -59.0]), mid)
    k = np.ones(25) / 25; mid = np.convolve(np.pad(mid, 12, mode='edge'), k, 'valid')
    G['canal'] = c; G['axis'] = axis = np.stack([np.full(len(z), MID), mid, z], 1); G['ax'] = lambda h: np.array([np.interp(-h, -axis[:, 2], axis[:, j]) for j in range(3)])
    top, tip = 1478.0, TIP_Z; line = axis[(z <= top) & (z >= tip)]; s = arc(line); cum = np.r_[0, np.cumsum(SEG)] / sum(SEG); G['cord_length'] = s[-1]
    G['seg'] = lambda n: np.array([np.interp((cum[NERVES.index(n)] + cum[NERVES.index(n) + 1]) / 2 * s[-1], s, line[:, j]) for j in range(3)])
    # the cord itself; it is drawn from the lower end of the body's own medulla down, which covers the first segment and a half [measured]
    m = line[:, 2] <= MEDULLA + 3; full = line[m]; f = (s / s[-1])[m]; midf = (cum[1:] + cum[:-1]) / 2; sm = lambda y: np.convolve(np.pad(y, 6, mode='edge'), np.ones(13) / 13, 'valid')
    w = sm(np.interp(f, np.r_[midf, 1], np.r_[WIDE, 1.8])); d = sm(np.interp(f, np.r_[midf, 1], np.r_[DEEP, 1.6]))
    G['cord'] = t = dict(part='spinal-cord', side='', p=soften(full, 3), a=w / 2, b=d / 2, wide=A(1, 0, 0), start='hid', end='tip', name='cord', free=np.zeros(len(full), bool), clear=0, depth=2, pins=[], links=[], vessels=False,
                         sides=16, sm=0, avoid=(), bulge=False, moved=0.)
    N.tubes.append(t)
    N.cord = lambda P, reach=0: round_the_cord(t, P)
    # the thread that ties the cord down, to the first piece of the coccyx [gray]
    low = axis[(z <= tip + 14)]; G['sacral'] = sac = np.array([[MID, -44, 896], [MID, -31, 884], [MID, -18, 869], [MID, -10, 850], [MID, -9, 832], [MID, -12.5, 815], [MID, -12, 808]])
    N.add('cauda-equina', list(low[:-1:14]) + list(sac), [(0, 1.6), (.25, 1.2), (1, .9)], side='', free=lambda p: p[:, 2] < 908, name='filum terminale', vessels=False, start='hid', sm=10.0)
    G['gap'] = cached('gaps', lambda: foramina(N.BONE, c)); G['nerve'] = {}
    # at these two levels the widest gap is the joint behind the hole, not the hole itself: course set by hand from sections
    for n, q in dict(T4=[(3, -37, 1299), (9, -39.5, 1299), (13, -41.5, 1298.5), (17, -43, 1298), (22, -43.5, 1297), (30, -42, 1296)], L5=[(4, -49, 929), (9, -51, 927.5), (13, -52.5, 926), (17, -57, 924), (21, -59.5, 921), (25, -62.5, 917), (31, -65, 911)]).items():
        q = spline(q, 1.0); G['gap'][n] = (q, N.BONE(q)[0])
    high_neck(N, G)
    for n in NERVES[2:25]: spinal_nerve(N, G, n)
    sacral(N, G)
    cauda(N, G)


CORD = 'the spinal cord'


def round_the_cord(t, P):
    """distance to the surface of the cord, and the direction away from it: its sections are ellipses"""
    h = t['p'][::-1, 2]; at = lambda y: np.interp(P[:, 2], h, y[::-1]); d = np.stack([P[:, 0] - at(t['p'][:, 0]), P[:, 1] - at(t['p'][:, 1]), 0 * P[:, 0]], 1); n = d / np.stack([at(t['a']), at(t['b']), 1 + 0 * P[:, 0]], 1) ** 2
    k = np.sqrt((d * n).sum(1)) + 1e-9; g = np.linalg.norm(n, axis=1) + 1e-9; sd = (k - 1) * k / g; sd[(P[:, 2] < h[0]) | (P[:, 2] > h[-1])] = 99.; return sd, n / g[:, None]


def cord_point(G, n, ang, k=1.0):
    """a point of the cord's surface at a nerve's segment; angle from the front (0) round the left side (90) to the back (180)"""
    p = G['seg'](n); i = NERVES.index(n); t = np.radians(ang); return p + A(np.sin(t) * WIDE[i] / 2, -np.cos(t) * DEEP[i] / 2, 0) * k


def higher(G, p, d):
    """a point of the cord moved up along it by d mm"""
    return p + G['ax'](p[2] + d) - G['ax'](p[2])


def region(n): return {'C': 'cervical', 'T': 'thoracic', 'L': 'lumbar', 'S': 'sacral'}['S' if n == 'Co1' else n[0]] + '-spinal-nerves'


def spinal_nerve(N, G, n):
    """C3 to L5: back root with its ganglion in the hole between the vertebrae, front root, and the short branch to the back"""
    reg = n[0]; part = region(n); line, room = G['gap'][n]; x = line[:, 0] - MID; g = lambda v: np.array([np.interp(v, x, line[:, j]) for j in range(3)])
    xs = 18 if n == 'L5' else 13.5 if reg == 'C' else 14.5; stem = STEM.get(n, 2.2); gd = GANGLION.get(n, 3.1 if reg != 'T' else 3.0); kw = dict(step=1.0)
    up = A(0, 0, 1.2) if reg == 'L' else A(0, 0, 0)
    if reg != 'L':
        ang = dict(C5=102, C6=92).get(n, 116 if reg == 'C' else 128); a0, a1 = cord_point(G, n, ang, .4), cord_point(G, n, ang, 1.12); inner = g(7.5) + A(-.6, 1.6, .4); drop = np.clip((a1[2] - inner[2]) / 2, 0, 16); a1 = a1 - A(0, 0, .35 * drop); a0 = higher(G, a0, min(.9 * drop, 8))
        t = N.add(part, [a0, a1, a1 * .4 + inner * .6 + A(0, .3, 0), inner, g(xs - 1.5), g(xs + 4), g(22), g(27)], [(0, 1.7), (.12, 1.7), (.45, 1.5), (1, stem)], start='hid', pin=(0,), bulge=[(g(xs), gd * .95, gd)], name=n, clear=.25, avoid=(CORD,), **kw)
        b0, b1 = cord_point(G, n, 38, .4), cord_point(G, n, 38, 1.12); inner = g(7.5) + A(-.6, -1.5, -.2); b1 = b1 - A(0, 0, .35 * drop); b0 = higher(G, b0, min(.9 * drop, 8))
        N.add(part, [b0, b1, b1 * .4 + inner * .6, inner, g(xs) + A(0, -.35 * gd - .3, 0)], [(0, 1.5), (.4, 1.2), (1, 1.1)], dst=(t, g(xs + gd + 2.5)), start='hid', pin=(0,), name=n + ' front root', clear=.2, avoid=(CORD,), **kw)
    else:
        t = N.add(part, [g(5.5) + A(-.5, 0, 9), g(9) + A(0, 0, 5.5), g(xs) + up, g(xs + 6) + up * .6, g(23), g(29)], [(0, 1.9), (.2, 2.3), (1, stem)], bulge=[(g(xs) + up, gd, gd)], name=n, clear=.25, **kw)
    G['nerve'][n] = t
    q = g(xs + gd + (3 if reg != 'L' else 2)); L = {'C': 15, 'T': 20, 'L': 22}[reg]                                   # cut short [gray]
    E = q + np.array([(x, y, z) for x in (-3, 0, 3, 6) for y in (.8 * L, L) for z in (-.25 * L, -.42 * L, -.6 * L)]); far_end = E[(np.minimum(N.BONE(E)[0], 3) - .12 * np.linalg.norm(E - q - A(0, L, -.42 * L), axis=1)).argmax()]
    N.add(part, N.thread(q, far_end, stem * .3) + [far_end], [(0, stem * .6), (.5, stem * .5), (1, .7)], src=(t, q), gap=0, name=n + ' back branch', clear=.3, step=1.0, sm=9.0)


def high_neck(N, G):
    """C1 above the arch of the atlas with the vertebral artery, C2 between atlas and axis: they do not leave through a hole between two bodies [gray]"""
    part = 'cervical-spinal-nerves'; kw = dict(step=1.0, clear=.2)
    a, b = cord_point(G, 'C1', 40, .4), cord_point(G, 'C1', 55, 1.15)
    G['nerve']['C1'] = t = N.add(part, [a, b, (12, -57.6, 1476), (19, -58.4, 1475.6), (25, -61.3, 1475.4), (28.3, -66.5, 1474.8)], [(0, 1.3), (1, STEM['C1'])], start='hid', pin=(0, 1), name='C1', **kw)
    N.add(part, [(23, -56, 1476.5), (25, -50, 1478)], [(0, 1.2), (1, .7)], src=(t, (21, -59, 1475.5)), gap=0, name='C1 back branch', **kw)
    a, b = cord_point(G, 'C2', 142, .4), cord_point(G, 'C2', 142, 1.12)
    G['nerve']['C2'] = t = N.add(part, [a, b, (10, -56, 1464), (18, -60.5, 1462.3), (24, -64.5, 1461), (30.5, -69, 1459)], [(0, 1.6), (.3, 1.5), (1, STEM['C2'])], start='hid', bulge=[((18, -60.5, 1462.3), 3.4, 4.2)], pin=(0, 1), name='C2', **kw)
    a, b = cord_point(G, 'C2', 62, .4), cord_point(G, 'C2', 62, 1.12)
    N.add(part, [a, b, (9.5, -60.5, 1463.5), (17, -62.2, 1461.8)], [(0, 1.4), (1, 1.1)], dst=(t, (22.5, -63.6, 1461.4)), start='hid', pin=(0, 1), name='C2 front root', **kw)


FRONT_HOLES = dict(S1=[(9, -37, 892), (14, -39, 888), (19.5, -47, 882.5), (24, -52, 877)], S2=[(8, -23, 879), (13, -21, 877), (17.5, -25, 873), (23, -31, 866)], S3=[(8, -10, 861), (14, -10, 858), (20, -15.5, 854.5), (27, -22, 850)],
                   S4=[(7, -8, 845), (12, -8.5, 841), (17, -13, 837.5), (23, -18, 833)], S5=[(5, -9, 826), (9, -10.5, 821), (13, -14.5, 817)], Co1=[(4, -11, 813), (7, -12, 809), (10, -15, 805)])        # measured in the sacrum


def sacral(N, G):
    """the front branches of the sacral nerves, out through the front holes of the sacrum (its inner canal is not modelled in this body)"""
    for n, q in FRONT_HOLES.items():
        i = int(n[-1]); d = STEM[n]
        G['nerve'][n] = N.add('sacral-spinal-nerves', q, [(0, d * .55), (.35, d * .8), (1, d)], free=lambda p: p[:, 0] < 24, name=n, bulge=[(q[1], max(d, 2.4), max(d * 1.25, 1.5))], clear=.3, vessels=False, step=1.0)


PLACE = dict(L1=(5.2, 0), L2=(4.8, 0), L3=(4.3, 0), L4=(3.6, 0), L5=(2.9, .2), S1=(2.2, .4), S2=(1.6, .7), S3=(1.6, .9), S4=(1.3, .1), S5=(1.0, -.7), Co1=(.8, .6))           # strands in the sac: from the middle, and backwards


def cauda(N, G):
    """the long roots below the cord: front and back roots of L1 to S2, and single strands for S3 to the coccygeal nerve"""
    sac = spline(G['sacral'], 2); z_sac = 896
    def axis(h): return G['ax'](h) if h > z_sac else np.array([np.interp(-h, -sac[:, 2], sac[:, j]) for j in range(3)])
    for k, n in enumerate(NERVES[20:]):
        t = G['nerve'][n]; end = t['p'][2]; two = n in ('L1', 'L2', 'L3', 'L4', 'L5', 'S1', 'S2')
        for ang, fb in (((142, 1.0), (38, -1.0)) if two else ((95, 0.),)):
            a0, a1 = cord_point(G, n, ang, .4), cord_point(G, n, ang, 1.16); pts = [higher(G, a0, 3), a1 - A(0, 0, 6)]; zs = np.arange(a1[2] - 26, end[2] + 20, -34.0)
            for h in zs:
                c = axis(h); tip = np.clip((h - TIP_Z) / 20, 0, 1); out = PLACE[n][0] + 4.5 * np.exp(-(h - end[2]) / 30)                 # every strand keeps its own place in the sac; the next one to leave lies outermost
                pts.append(c + A(max(out, .9 + 4.6 * tip), (fb * 2.0 + PLACE[n][1]) * (1 - tip) + fb * 2.9 * tip, 0))
            pts.append(end + A(-1.5, fb * .8, 6))
            N.add('cauda-equina', pts, [(0, CAUDA[n] * 1.0), (1, CAUDA[n])], dst=(t, t['p'][min(5, len(t['p']) - 1)]), start='hid', pin=(0,), name=f'{n} root' + (' back' if fb > 0 else ' front' if fb < 0 else ''),
                  free=lambda p: p[:, 2] < 908, clear=.2, vessels=False, sm=12.0, avoid=(CORD,))


# ---------------------------------------------------------------- neck and arm
def guide(name, first=None):
    """centre line of a vessel of the body by its exact name, kept on disk; it runs downwards"""
    return cached('v_' + re.sub(r'\W+', '_', name), lambda: vessel(name))


def neck_arm(N, G):
    S, add = G['nerve'], N.add; PL, CP = 'brachial-plexus', 'cervical-plexus'
    ax = np.vstack([part_of(guide('Left subclavian artery'), (38, -100, 1352), (77, -103, 1338)), guide('Left axillary artery')[2:]]); ax = soften(resample(ax, 2), 6); G['axillary'] = ax
    # C5 runs on as the upper trunk, C7 as the middle and C8 as the lower one, between the front and middle scalene muscles; C6 and T1 join them
    up = add(PL, [(30.5, -85, 1405), (36, -86.5, 1394), (41, -87.2, 1384), (46, -88, 1377), (54, -90.5, 1369), (63, -93, 1359.5), (71, -95, 1351)], [(0, 2.1), (.33, 2.5), (.5, 4.4), (1, 4.2)], src=(S['C5'], .9), name='C5 and upper trunk')
    mid = add(PL, [(32, -80, 1381.5), (38, -85, 1376), (45, -88, 1369.5), (54, -91, 1361.5), (63, -94.5, 1353.5), (71, -97, 1346)], [(0, 2.7), (.3, 3.2), (1, 3.4)], src=(S['C7'], .9), name='C7 and middle trunk')
    low = add(PL, [(32, -77.5, 1367.5), (37, -81, 1364), (43, -85, 1360), (51, -90, 1355.5), (60, -94, 1349.5), (69, -97, 1341)], [(0, 2.6), (.3, 2.8), (.45, 3.8), (1, 3.6)], src=(S['C8'], .9), name='C8 and lower trunk')
    add(PL, [(32, -82.5, 1392), (38, -86, 1384)], [(0, 2.7), (1, 2.9)], src=(S['C6'], .9), dst=(up, (46, -88, 1377)), name='C6 to plexus')
    add(PL, N.thread(S['T1']['p'][-3], (38, -83.5, 1357.5), 1.3), [(0, 2.2), (1, 2.2)], src=(S['T1'], .9), dst=(low, (45, -86.4, 1359)), name='T1 to plexus')
    # cords round the axillary artery [gray, sp-brachplex]
    lat = add(PL, around(ax, 0, [(79, 3.2, -5.8), (92, 5.6, -3.0), (108, 6.0, .2), (122, 5.6, 1.4), (133, 5.3, 2.2)]), [(0, 2.8), (.25, 3.7), (1, 3.6)], src=(up, .8), gap=8, name='lateral cord')
    pos = add(PL, around(ax, 0, [(80, -.4, -8.6), (92, 1.6, -7.2), (108, .8, -6.4), (122, 0, -6.2), (135, .5, -6.0)]), [(0, 2.5), (.25, 4.0), (1, 3.9)], src=(up, .84), gap=8, name='posterior cord')
    med = add(PL, around(ax, 0, [(80, -4.6, -5.6), (92, -4.4, -4.6), (108, -5.2, -3.4), (122, -5.6, -1.6), (133, -5.6, -.4)]), [(0, 3.0), (.2, 3.6), (1, 3.4)], src=(low, .86), gap=8, name='medial cord')
    for a, b, nm in ((mid, lat, 'middle trunk, front division'), (mid, pos, 'middle trunk, back division'), (low, pos, 'lower trunk, back division')):
        add(PL, [], 2.6 if b is not pos else 2.3, src=(a, .82), dst=(b, .32), gap=8, on=4, name=nm)
    # branches of the plexus
    sup = guide('Left suprascapular artery'); a = around(sup, 0, [(80, 4, 0), (90, 3.2, 0), (99, 2.4, 0), (105, 2.0, 0), (113, 1.6, 0)])
    add(PL, a + N.thread(a[-1], (128, -43, 1294), .9, every=6) + [(128, -43, 1294)], [(0, 2.2), (.75, 1.6), (1, .9)], src=(up, .62), gap=6, name='suprascapular')
    LT = add(PL, [(47, -79, 1378), (58, -76, 1364), (72, -77, 1351), (88, -80, 1337), (101, -83, 1320), (114, -85, 1296), (124.5, -86, 1268), (136, -87, 1236), (143, -88, 1212), (143.8, -89.5, 1180), (143.6, -89, 1150), (141, -87, 1127), (135.5, -81, 1105), (131.3, -79, 1091)], [(0, 1.3), (.2, 1.7), (1, .8)], src=(S['C6'], .9), gap=4, name='long thoracic', depth=3)
    add(PL, [(41.5, -81.5, 1386), (49, -78, 1375)], [(0, 1.2), (1, 1.2)], src=(up, (36, -86.5, 1394)), dst=(LT, (60, -76, 1362)), gap=4, name='long thoracic, root from C5')
    add(PL, [(47.5, -82, 1365), (61, -79.5, 1356)], [(0, 1.2), (1, 1.2)], src=(mid, (38, -85, 1376)), dst=(LT, (75, -77.5, 1348)), gap=4, name='long thoracic, root from C7')
    # median nerve: two heads that meet in front of the artery
    MD = add('median-nerve', around(ax, 2, [(1296, 5.0, 4.4), (1284, 3.6, 5.6)]) + [(152.3, -91.5, 1267), (155.2, -88.5, 1250), (172.5, -81.5, 1200), (180.5, -82.5, 1150), (184, -82, 1110), (193.5, -84, 1060), (200.3, -85.5, 1046), (207.5, -83.5, 1030),
             (212, -87.5, 1010), (218, -90, 980), (231, -108.5, 930), (238.5, -111.5, 880), (250.5, -126, 830), (255, -130.6, 809), (256, -132.4, 802.5), (256.8, -134.9, 796), (257.3, -135.8, 790), (258, -135.6, 780), (259, -134.5, 771)],
             [(0, 2.0), (.04, D(11.2)), (.3, D(10.39)), (.5, D(10.2)), (.6, D(7.49)), (.8, D(7.0)), (.93, D(9.73)), (.98, D(9.73)), (1, 3.0)], thin=[(0, .8), (.9, .75), (.95, .45), (1, .45)], wide=A(1, .1, 0), name='median', avoid=('Flexor retinaculum of left wrist',))
    add('median-nerve', [], [(0, 2.6), (1, 2.6)], src=(lat, .9), dst=(MD, (150.5, -92, 1276)), gap=8, on=5, name='median, outer head')
    add('median-nerve', around(ax, 2, [(1290, -4.0, 4.4), (1281, -.5, 6.2)]), [(0, 2.4), (1, 2.4)], src=(med, .86), dst=(MD, (152, -91.5, 1268)), gap=8, on=5, name='median, inner head')
    add('median-nerve', around(guide('Left anterior interosseous artery'), 2, [(980, 2.2, .8), (957, 2.2, .8), (930, 2.2, .8), (905, 2.2, .8), (880, 2.2, .8), (860, 2.2, .8)]) + [(246, -111, 838)], [(0, 1.7), (1, .8)], src=(MD, at(MD['p'], 2, 999)), gap=6, name='anterior interosseous')      # leaves 5 cm below the inner epicondyle [sp-ain]
    # musculocutaneous nerve, on as the lateral cutaneous nerve of the forearm [sp-musculocut; its width low in the forearm lacn-transfer]
    MC = add('musculocutaneous-nerve', [(147, -92, 1291), (151.5, -90, 1275), (156, -87, 1258), (165, -84, 1236), (178, -80, 1205), (187.5, -80.5, 1175), (201, -77, 1145), (218.5, -80.5, 1110), (222, -87, 1080), (224.5, -92, 1050), (228, -98, 1025), (232, -105, 1000), (240, -110, 975), (260, -108, 940), (268, -106, 900), (268.8, -112, 860), (272, -121.5, 830), (274, -130, 815)] + list(N.deep([(279, -140, 800), (283, -147, 786)], 3.2)),
             [(0, D(4.18)), (.5, D(4.18)), (.55, D(3.92)), (.87, 1.73), (1, .9)], src=(lat, .93), gap=8, name='musculocutaneous')
    add('musculocutaneous-nerve', list(N.deep([(266, -106, 940), (270, -98, 923), (274, -88, 895), (271, -87, 860), (272, -96, 815)], 3)), [(0, 1.5), (1, .8)], src=(MC, (247, -109.5, 963)), gap=6, name='lateral cutaneous of forearm, back branch')
    add('musculocutaneous-nerve', [(187, -87.5, 1186), (193, -92.5, 1166)], [(0, 1.4), (1, .8)], src=(MC, (180, -80, 1200)), gap=6, name='branch to biceps')
    # ulnar nerve
    UL = add('ulnar-nerve', [(135.5, -101.5, 1290), (141, -88, 1277), (145.5, -80.5, 1250), (166.5, -72.5, 1200), (176, -72, 1150), (182.5, -69.5, 1110), (185.5, -69.2, 1088), (185.5, -66, 1071), (185.5, -60, 1058), (188.5, -57.3, 1050), (190.5, -58.8, 1043), (190, -64, 1030), (192, -68, 1010), (201, -76, 980), (209.5, -94, 930), (221.3, -106, 880), (234.2, -122, 830), (238, -132.5, 805), (238.6, -137, 792), (241.5, -137.8, 781), (243, -136.5, 772)],
             [(0, 3.0), (.1, D(7.9)), (.35, D(7.3)), (.45, D(8.0)), (.52, D(7.88)), (.7, D(6.35)), (.95, D(5.73)), (1, 2.2)], src=(med, .9), gap=8, name='ulnar', clear=.3, avoid=('Flexor retinaculum of left wrist',))
    # medial cutaneous nerve of the forearm, beside the basilic vein
    bas = guide('Left basilic vein'); add(PL, [(145, -88, 1262)] + around(bas, 2, [(1225, 1, 3.8), (1180, 1.5, 4), (1130, -1, 4), (1090, -2, 3.8), (1040, -1.5, 4), (1000, -2, 4), (950, 2, 4), (900, 2.5, 3.8), (850, 3.5, 3.6)]), [(0, D(3.76)), (.6, 1.9), (1, .9)], src=(med, .8), gap=8, name='medial cutaneous of forearm')
    # axillary nerve with the posterior circumflex humeral artery round the surgical neck
    pc = guide('Left posterior circumflex humeral artery'); AX = add('axillary-nerve', [(139, -83.5, 1303), (144, -80, 1296)] + around(pc, 0, [(152, 2.7, 0), (160, 2.7, -.3), (168, 2.8, -.6), (176, 2.9, -.6), (185, 3, -.3), (191, 3, .6)]) + [(196, -80, 1298)],
             [(0, 3.0), (.45, 3.0), (.6, 2.4), (1, 1.2)], src=(pos, .84), gap=8, name='axillary')                  # [axillary-transfer]
    add('axillary-nerve', [(172, -50, 1275), (181, -32, 1255), (190, -19, 1240)] + list(N.deep([(201, -12.5, 1227), (215, -14, 1212), (230, -28, 1196)], 3)), [(0, 1.7), (1, .8)], src=(AX, (155, -69.5, 1291.5)), gap=5, name='upper lateral cutaneous of arm', sm=16.0, avoid=('Spinal part of left deltoid',))                  # round the back edge of deltoid to the skin over its lower half [sp-axillary]
    G.update(up=up, mid=mid, low=low, lat=lat, pos=pos, med=med, MD=MD, UL=UL, AX=AX, MC=MC)
    radial(N, G); hand(N, G)


def radial(N, G):
    add = N.add; pos = G['pos']
    RA = add('radial-nerve', [(144, -82, 1284), (152, -75.5, 1250), (164, -72.5, 1225), (173, -70.7, 1212), (184, -64.3, 1197), (190.3, -59.4, 1186), (197, -56.5, 1175), (204, -56.3, 1164), (209.2, -59.3, 1153), (212, -62.8, 1141), (215.1, -64.8, 1129), (219, -67, 1116), (223.5, -70.5, 1100), (228, -74, 1080), (231.5, -78, 1060), (229.5, -84, 1036), (233, -88, 1020), (243, -92.5, 1000), (252, -95, 980), (260.5, -88.5, 930), (265.5, -97.5, 880), (272, -103, 845), (277.5, -106, 822), (283, -110, 800)],
             [(0, 3.7), (.08, 3.4), (.2, D(7.49)), (.3, D(7.16)), (.45, D(7.41)), (.51, D(7.0)), (.56, D(3.2)), (.65, D(2.43)), (1, 1.4)], src=(pos, .9), gap=8, name='radial and its superficial branch', clear=.3)
    PIN = add('radial-nerve', [(241, -82, 1012), (246, -75, 1000), (243.5, -69.5, 986), (237, -67, 974), (235.5, -71, 950), (236, -75.5, 930), (237, -92.5, 880), (244, -101.5, 830), (248, -107, 800)], [(0, D(2.9)), (.3, D(2.24)), (.6, 1.3), (1, .8)], src=(RA, (230.5, -84.5, 1034)), gap=6, name='deep branch (posterior interosseous)', clear=.3)
    add('radial-nerve', [(203, -55.5, 1165), (216, -57, 1147), (230, -56, 1131)] + list(N.deep([(240, -54, 1116), (243, -46, 1090), (241, -36, 1052), (250, -48, 1010), (256, -51, 975), (254, -54, 940), (256, -66, 900), (255, -77, 860), (255, -86, 830), (255, -95, 808)], 3)), [(0, 1.7), (.2, 1.4), (1, .8)], src=(RA, (192, -58.5, 1183)), gap=6, name='posterior cutaneous of forearm', depth=2.2)                  # [pacn-course]
    G.update(RA=RA, PIN=PIN)


FINGERS = dict(thumb=['Left first metacarpal bone', 'Proximal phalanx of left thumb', 'Distal phalanx of left thumb'],
               **{n: [f'Left {o} metacarpal bone', f'Proximal phalanx of left {n}', f'Middle phalanx of left {n}', f'Distal phalanx of left {n}'] for n, o in (('index finger', 'second'), ('middle finger', 'third'), ('ring finger', 'fourth'), ('little finger', 'fifth'))})
TOES = dict(big=['Left first metatarsal bone', 'Proximal phalanx of left big toe', 'Distal phalanx of left big toe'],
            **{n: [f'Left {o} metatarsal bone'] + [f'{q} phalanx of left {n} toe' for q in ('Proximal', 'Middle', 'Distal')] for n, o in (('second', 'second'), ('third', 'third'), ('fourth', 'fourth'), ('little', 'fifth'))})


def digit(names, palm):
    """The frame of a finger or toe from its bones: f(u, side, out, up) gives a place beside it. u counts bones from the knuckle (-1 = base of the bone in the
    palm or sole, 0 = knuckle, 1 = next joint ...); side +1 is the +X side; out is the distance beside the bone, up the share of its half-thickness towards the palm."""
    B = [mesh(bp3d.find(n))[0] for n in names]; ends = []
    for v in B:
        c = v.mean(0); d = np.linalg.svd(v - c, full_matrices=False)[2][0]; d = d if d @ (B[-1].mean(0) - B[0].mean(0)) > 0 else -d; s = (v - c) @ d
        ends.append([c + d * s.min(), c + d * s.max(), d])
    J = [ends[0][0]] + [(ends[i][1] + ends[i + 1][0]) / 2 for i in range(len(B) - 1)] + [ends[-1][1]]; no = np.arange(len(J)) - 1           # joints and the tip
    ax = spline(J, .5); s = arc(ax); k = np.array([s[nearest(ax, q)[0]] for q in J]); V = np.vstack(B); plane = np.cross(J[-1] - J[1], A(*palm)); plane /= np.linalg.norm(plane)
    def frame(m):
        c = np.array([np.interp(m, s, ax[:, j]) for j in range(3)]); t = np.array([np.interp(min(m + 3, s[-1]), s, ax[:, j]) - np.interp(max(m - 3, 0), s, ax[:, j]) for j in range(3)]); t /= np.linalg.norm(t)
        o = plane - (plane @ t) * t; o /= np.linalg.norm(o); o *= np.sign(o[0]) if o[0] else 1; q = np.cross(o, t); q *= 1 if q @ A(*palm) > 0 else -1; return c, t, o, q
    W = {}
    for sd in (1, -1):                                                            # half-widths at the joints: the nerves run straight from joint to joint
        row = []
        for m in k: c, t, o, q = frame(m); near = V[(np.abs((V - c) @ t) < 5) & (np.linalg.norm(V - c, axis=1) < 16)] - c; row.append(((near @ o * sd).max(), np.percentile(near @ q, 90)))
        row[-1] = (row[-2][0] * .8, row[-2][1] * .8); W[sd] = np.array(row)
    def f(u, side, out=1.6, up=.6):
        c, t, o, q = frame(np.interp(u, no, k)); w, h = (np.interp(u, no, W[side][:, j]) for j in (0, 1)); return c + o * side * (w + out) + q * min(h, 9) * up
    return f


def hand(N, G):
    add = N.add; MD, UL, RA = G['MD'], G['UL'], G['RA']; F = {k: digit(v, (0, -1, 0)) for k, v in FINGERS.items()}; G['fingers'] = F; ff = dict(clear=.25, depth=1.4, step=1.2)
    M, U, R = 'median-nerve', 'ulnar-nerve', 'radial-nerve'
    # median: branch to the ball of the thumb, then the nerves of the palm to thumb, index, middle and half the ring finger
    end = MD['p'][-1]
    add(M, [(264, -135.5, 776), (272, -138, 777), (279, -140, 780)], [(0, 1.7), (1, .9)], src=(MD, .985), gap=4, name='median, thumb muscles', **ff)
    t = F['thumb']; add(M, [(270, -137.5, 770.5), (283, -144, 770), (296, -152, 768), (307, -158, 763.5), (314.5, -160.5, 756)] + [t(u, 1) for u in (.8, 1, 1.5, 1.8)], [(0, 1.7), (.6, 1.5), (1, .8)], src=(MD, .975), gap=4, name='median, thumb outer side', **ff)
    add(M, [(268, -138, 768.5), (280, -144, 765.5), (290, -151, 760.5), (297.5, -156.5, 753.5)] + [t(u, -1) for u in (.8, 1, 1.5, 1.8)], [(0, 1.7), (.6, 1.5), (1, .8)], src=(MD, .98), gap=4, name='median, thumb inner side', **ff)
    i, m, r, l = (F[k] for k in ('index finger', 'middle finger', 'ring finger', 'little finger'))
    add(M, [(266, -136.8, 762), (277, -140.5, 750), (290, -144, 735)] + [i(u, 1) for u in (.1, .5, 1, 1.5, 2, 2.3)], [(0, 1.6), (.5, 1.5), (1, .8)], src=(MD, .985), gap=4, name='median, index outer side', **ff)
    def web(name, nerve, root, palm, d, one, two, part):
        t = add(part, palm, [(0, d), (1, d * .92)], src=(nerve, root), gap=4, name=name, **ff)
        for f, sd, nm in ((one, -1, 'outer'), (two, 1, 'inner')):
            add(part, [f(u, sd) for u in (.15, .5, 1, 1.5, 2, 2.3)], [(0, d * .8), (1, .8)], src=(t, .84), gap=5, back=1.5 if sd < 0 else 2.3, name=f'{name}, {nm} finger', sm=11, **ff)
    web('median, index and middle', MD, .985, [(263, -136.5, 763), (268, -139.5, 750), (273, -143, 737), (275, -144.5, 728)], 2.0, i, m, M)
    web('median, middle and ring', MD, .985, [(258, -136, 763), (256.5, -138.5, 750), (256.5, -142, 738), (256, -145.5, 729)], 2.0, m, r, M)
    # ulnar: superficial branch to the little finger and half the ring finger, deep branch with the deep palmar arch
    web('ulnar, ring and little', UL, .97, [(243.5, -137.5, 768), (243, -141, 755), (240.5, -146.5, 743), (238.5, -149.5, 733)], 1.9, r, l, U)
    add(U, [(238, -138, 768), (232, -143, 752), (226, -147, 740)] + [l(u, -1) for u in (.1, .5, 1, 1.5, 2, 2.3)], [(0, 1.6), (1, .8)], src=(UL, .975), gap=4, name='ulnar, little finger inner side', **ff)
    arch = guide('Left deep palmar arch'); arch = arch if arch[0, 0] < arch[-1, 0] else arch[::-1]
    add(U, [(241, -133, 776)] + [q + A(0, .3, 1.7) for q in arch[::6] if 243 < q[0] < 272] + [(276, -131, 775)], [(0, 1.7), (1, .8)], src=(UL, .955), gap=4, name='ulnar, deep branch', **{**ff, 'clear': .1})
    # backs of the hand: ulnar's dorsal branch leaves about 5 cm above the wrist; the radial's superficial branch goes to thumb, index and middle finger
    dors = lambda f, u, sd: f(u, sd, 1.4, -.5)
    a = add(U, [(229, -113, 838), (225, -114, 818), (226, -117, 798), (229, -121, 778), (228, -125, 758)] + [dors(l, u, -1) for u in (-.1, .4, .85)], [(0, 1.8), (.5, 1.5), (1, .8)], src=(UL, (231, -119, 850)), gap=5, name='ulnar, back of the hand', **ff)
    add(U, [(235, -120.5, 760), (239, -125, 742)] + [dors(r, u, -1) for u in (0, .5, .95)], [(0, 1.4), (1, .8)], src=(a, (228.5, -121, 780)), gap=5, name='ulnar, back of ring finger', **ff)
    add(R, list(N.deep([(291, -120, 785), dors(t, -.45, 1)], 5)) + [dors(t, u, 1) for u in (0, .6)], [(0, 1.3), (1, .8)], src=(RA, .965), gap=4, name='radial, back of thumb', **ff)
    b = add(R, list(N.deep([(284, -114, 781), (285, -118, 762), (284, -123, 742), dors(i, -.05, 1)], 5)) + [dors(i, u, 1) for u in (.5, 1.0)], [(0, 1.4), (1, .8)], src=(RA, .955), gap=4, name='radial, back of index finger', **ff)
    add(R, list(N.deep([(275, -112.5, 766), (272, -117, 745), dors(m, -.05, 1)], 5)) + [dors(m, u, 1) for u in (.5, 1.0)], [(0, 1.2), (1, .8)], src=(b, (284, -115.5, 774)), gap=4, name='radial, back of middle finger', **ff)


# ---------------------------------------------------------------- loin, pelvis and leg
def wall(phi, z, inside=2.0, x0=0.0, y0=-100.0, side=1):
    """a place in the belly wall: on a ray from the middle of the belly (phi: 0 = front, 90 = side), just inside the external oblique muscle"""
    v, f = cached('oblique', lambda: mesh(shapes('^Left external oblique'))); d = A(np.sin(np.radians(phi)), -np.cos(np.radians(phi)), 0); s = rays(v, f, (x0, y0, z), d)[1][0]
    if s > 300: raise ValueError(f'no muscle at {phi} {z}')
    p = A(x0, y0, z) + d * (s - inside); return p * A(side, 1, 1)


def leg(N, G):
    S, add = G['nerve'], N.add; LP, SP = 'lumbar-plexus', 'sacral-plexus'; art = {k: guide(f'Left {k}') for k in ('femoral artery', 'popliteal artery', 'posterior tibial artery', 'anterior tibial artery', 'dorsalis pedis artery', 'great saphenous vein', 'small saphenous vein')}
    # femoral nerve out of the back of the psoas muscle, between psoas and iliacus, outer side of the femoral artery [gray, sp-femoral]
    FE = add(LP, [(35, -79, 1000), (38, -80, 984), (45, -77, 960), (57, -75, 940), (73, -77, 920), (82.5, -84, 901), (85.5, -94, 884), (80, -112, 861), (72, -119.5, 841), (65, -123.5, 826), (62, -128, 811), (60.5, -132, 799)],
             [(0, 2.4), (.2, 3.6), (.4, 5.6), (.55, D(32.37)), (.92, D(32.37)), (1, 4.6)], src=(S['L2'], .92), thin=[(0, 1), (.5, .75), (.75, .55), (1, .5)], wide=A(1, .15, 0), name='L2 to L4, back divisions'); LPF, FE = FE, N.cut(FE, (82, -84, 902), 'femoral-nerve', 'femoral')
    add(LP, [(36, -76, 972), (45, -75.5, 955)], [(0, 3.2), (1, 3.4)], src=(S['L3'], .92), dst=(LPF, (62, -75.5, 933)), name='L3 to femoral')
    add(LP, [(40, -67, 941), (54, -71, 929)], [(0, 3.2), (1, 3.2)], src=(S['L4'], .92), dst=(LPF, (78, -80, 911)), name='L4 to femoral')
    fa = art['femoral artery']; gs = art['great saphenous vein']
    SA = add('femoral-nerve', around(fa, 2, [(785, 6.6, .5), (730, 7.0, 1.8), (680, 5.2, 4.8), (632, 1.5, 7), (588, -2.6, 6.6)]) + [(40.5, -111.5, 522), (33.5, -96, 470), (29, -89.5, 445), (24.6, -86, 425), (22.8, -81, 408), (23.4, -75, 392), (26.2, -73.5, 377), (29.6, -72, 361), (34, -70, 336)] + around(gs, 2, [(310, 1.5, 4), (260, 2, 3.8), (200, 2.4, 3.6), (140, 2.6, 3.6), (85, 2.6, 3.6), (45, 2.8, 3.4)]) + [(63.5, -101, 8), (62, -112, -14), (62, -124, -27), (66, -139, -36), (71, -152, -40)],
             [(0, 3.0), (.1, 2.6), (.5, 2.3), (.8, 1.8), (1, .9)], src=(FE, .93), gap=8, name='saphenous', sm=16.0)
    add('femoral-nerve', [(25.6, -92, 409), (29.2, -98.5, 389), (35, -105.5, 371)] + list(N.deep([(45, -118, 353), (58, -129, 342), (72, -135, 338)], 3)), [(0, 1.5), (1, .8)], src=(SA, (25.5, -86.5, 430)), gap=6, name='saphenous, branch below the kneecap')
    add('femoral-nerve', [(70, -130.5, 784), (80, -126.5, 769), (90, -119.5, 750), (98, -112, 727)], [(0, 2.4), (.7, 2.0), (1, 1.0)], src=(FE, .9), gap=7, name='branch to rectus femoris', sm=14.0)
    add('femoral-nerve', [(66.5, -128, 788), (74, -125, 777), (81.5, -119.5, 765), (87.5, -110.5, 753), (93.5, -102, 741), (102, -98.5, 728), (110, -103.5, 711), (116.5, -111.5, 690), (121, -118.5, 665), (125, -121.8, 640), (128, -122.5, 608), (129, -121.5, 575)], [(0, 2.6), (.5, 2.1), (1, .9)], src=(FE, .92), gap=7, name='branch to vastus lateralis and intermedius', sm=20.0)
    add('femoral-nerve', [(60, -133, 775), (60.5, -134, 740), (62, -132, 700), (62.5, -127, 660), (62, -121, 620), (62, -115.5, 580), (64, -111, 545)], [(0, 2.6), (.6, 2.0), (1, .9)], src=(FE, .94), gap=7, name='branch to vastus medialis')
    add('femoral-nerve', list(N.deep([(80, -155, 760), (90, -160, 700), (92, -160, 620), (88, -155, 540), (84, -145, 460), (80, -140, 415)], 3.5)), [(0, 1.9), (1, .8)], src=(FE, .9), gap=6, name='front skin branch, middle', depth=2.5)
    add('femoral-nerve', [(52, -145, 745)] + list(N.deep([(36, -155, 690), (26, -140, 620), (24, -125, 540), (25, -110, 465), (30, -112, 415)], 3.5)), [(0, 1.8), (1, .8)], src=(FE, .95), gap=6, name='front skin branch, inner', depth=2.5)
    # obturator nerve: inner border of psoas, side wall of the pelvis, obturator canal, inner thigh
    OB = add(LP, [(35, -75.5, 966), (36.5, -73.5, 945), (39.5, -70, 922), (45, -70, 900), (51.5, -71.5, 880), (56, -72, 860), (56, -77, 841), (50, -87.5, 822), (47.5, -97.5, 806), (45.5, -105, 795.5), (44, -111, 786)], [(0, 2.2), (.25, 3.0), (.9, 3.0), (1, 2.4)], src=(S['L3'], .9), name='L2 to L4, front divisions'); LPO, OB = OB, N.cut(OB, (46, -70, 897), 'obturator-nerve', 'obturator')
    add(LP, [(33, -79, 995), (34.5, -77.5, 978)], [(0, 1.8), (1, 1.9)], src=(S['L2'], .94), dst=(LPO, (36.5, -73.5, 948)), name='L2 to obturator')
    add(LP, [(35.5, -65, 942)], [(0, 1.9), (1, 1.9)], src=(S['L4'], .88), dst=(LPO, (41, -70, 915)), name='L4 to obturator')
    add('obturator-nerve', [(43.5, -116.5, 776), (45, -119.5, 750), (42.5, -114.5, 718), (37, -107, 687), (30.5, -103.5, 655), (28, -100, 625)], [(0, 2.3), (.6, 1.8), (1, .8)], src=(OB, .88), gap=6, name='obturator, front branch')
    add('obturator-nerve', [(45, -107.5, 777), (46, -108.3, 750), (52, -103, 720), (58.5, -96, 690), (61, -92, 655), (60, -90, 620)], [(0, 2.2), (.6, 1.8), (1, .8)], src=(OB, .92), gap=6, name='obturator, back branch')
    # skin nerves of the loin and groin
    LF = add(LP, [(40, -78, 992), (55, -75, 968), (70, -76, 950), (85, -83, 930), (99, -98, 914), (110, -117, 899), (117.4, -133, 884)] + list(N.deep([(117, -150, 862), (118, -152, 820), (121, -152, 740), (122, -148, 640), (117, -140, 520), (108, -130, 430)], 3.2)), [(0, 1.8), (.3, D(3.0)), (.6, 1.8), (1, .8)], src=(S['L2'], .94), name='L2 to L3, to the skin of the thigh', depth=2.0); LPL, LF = LF, N.cut(LF, (70, -76, 950), 'lateral-femoral-cutaneous-nerve', 'lateral femoral cutaneous', 6)
    add('lateral-femoral-cutaneous-nerve', list(N.deep([(135, -140, 842), (152, -115, 800), (160, -95, 750), (160, -85, 690)], 3.2)), [(0, 1.4), (1, .8)], src=(LF, (117, -140, 868)), gap=6, name='lateral femoral cutaneous, back branch')
    add(LP, [(40, -77.5, 978)], [(0, 1.5), (1, 1.5)], src=(S['L3'], .94), dst=(LPL, (60, -75, 962)), name='L3 to lateral femoral cutaneous')
    IH = add(LP, [(37, -73, 1031), (52, -69, 1017), (74, -62, 1000), (97, -63, 983), tuple(wall(62, 966, 3, 40, -90)), tuple(wall(48, 945, 3)), tuple(wall(34, 920, 3)), tuple(wall(22, 893, 3)), tuple(wall(14, 868, 3)), (18.5, -181.5, 849), tuple(N.front((18, -150, 832), 3))], [(0, 2.0), (.5, 1.7), (1, .8)], src=(S['L1'], .9), name='iliohypogastric', avoid=(BOWEL, 'Left kidney'))
    add(LP, [(38, -74, 1024), (52, -71.5, 1005), (72, -66, 985), (94, -68, 966), tuple(wall(62, 950, 5, 40, -90)), tuple(wall(62, 925, 5)), tuple(wall(59, 897, 4)), (92, -156.5, 866), (80, -154.4, 850), (67, -152.4, 838), (55, -152, 830), (44, -153.2, 823.5), (33.5, -156.5, 811), (29.5, -158, 795), tuple(N.deep((33, -160, 778), 3)[0])], [(0, 1.7), (.5, 1.5), (1, .8)], src=(S['L1'], .95), name='ilio-inguinal', avoid=(BOWEL,))                  # into the groin canal in front of the cord, out through its outer ring [sp-abdwallnerves, ilioinguinal-var]
    GF = add(LP, [(36, -82, 1002), (41, -96, 990), (45, -102.4, 972), (49, -105, 948), (54.5, -105.6, 922), (59, -104.5, 900), (60, -96.5, 884), (60.5, -90, 870), (62.5, -92, 856), (63.8, -101, 845), (63.8, -112, 840), (63, -123, 838.3), (59, -134, 837), (47, -142.8, 833), (33, -150.5, 818), (25, -151.5, 801), (21, -149, 780)], [(0, 1.7), (.6, 1.5), (1, .8)], src=(S['L2'], .9), name='genitofemoral', avoid=(BOWEL, 'Left kidney'))                  # on the front of psoas, then beside the vessels of the testis into the groin canal [gray]
    add(LP, [(63.5, -130.5, 829)] + list(N.deep([(64, -150, 806), (65, -155, 780)], 4)), [(0, 1.2), (1, .8)], src=(GF, (63.8, -114, 839.5)), gap=5, name='genitofemoral, branch to the thigh')
    add(LP, [(33.2, -73.3, 1028), (35.8, -76.6, 1010)], [(0, 1.9), (1, 1.9)], src=(S['L1'], .9), dst=(LPF, (37.2, -79.7, 989)), name='loop L1 to L2')
    pelvis(N, G, art)


def pelvis(N, G, art):
    S, add = G['nerve'], N.add; SP = 'sacral-plexus'; ti, cf = 'tibial-nerve', 'common-fibular-nerve'
    # the sciatic nerve comes out of the pelvis under the lower border of piriformis, then runs between the seat bone and the greater trochanter [gray, sciatic-loc]
    SC = add(SP, [(41, -61.5, 893), (43, -58.5, 874), (45.5, -51, 855), (48.5, -44, 838), (51.5, -38.5, 827), (57, -31, 817), (69, -27, 808), (85, -28.5, 797), (99, -34, 783), (100, -40.5, 765), (93, -48, 745), (84.5, -58, 718), (82, -68.5, 690), (78, -70, 650), (72.5, -69.5, 610), (71, -69, 570), (71, -69, 535), (72, -69, 500), (73, -67.5, 472), (75, -64, 452)],
             [(0, 4.2), (.06, 5.0), (.12, 7.4), (.2, 8.5), (.95, D(57.2)), (1, 3.5)], src=(S['L5'], .93), thin=[(0, .9), (.1, .7), (.25, .6), (1, .6)], wide=A(1, 0, .25), name='sacral plexus, main band', avoid=('Left (piriformis|gemellus (inferior|superior)|obturator internus|quadratus femoris)',)); PX, SC = SC, N.cut(SC, (55, -34, 820), 'sciatic-nerve', 'sciatic', 10)
    add(SP, [(35, -62, 940), (39.5, -61, 922)], [(0, 3.2), (1, 3.4)], src=(S['L4'], .9), dst=(PX, (41, -61.5, 897)), name='lumbosacral trunk, part of L4')
    add(SP, [(30, -53, 869), (37, -51.5, 860)], [(0, 4.8), (1, 4.6)], src=(S['S1'], .9), dst=(PX, (46.5, -48, 849)), name='S1 to plexus', on=4)
    add(SP, [(30, -39, 859), (38, -43, 850)], [(0, 3.2), (1, 3.2)], src=(S['S2'], .9), dst=(PX, (48.5, -44, 838)), name='S2 to plexus', on=4, avoid=('Left piriformis',))
    add(SP, [(33, -29.5, 846), (41, -36.5, 838)], [(0, 2.2), (1, 2.2)], src=(S['S3'], .9), dst=(PX, (51, -39.5, 829)), name='S3 to plexus', on=4, avoid=('Left piriformis',))
    # pudendal nerve: behind the spine of the seat bone, back in through the lesser sciatic hole, forward in its canal on the inner side of obturator internus [sp-pudendal, pudendal-canal]
    da = [q + A(2.6, 0, 1.2) for q in guide('Left dorsal artery of penis')[::14] if q[1] < -126 and q[2] > 745]
    PU = add('pudendal-nerve', [(31.4, -26.5, 843), (34.2, -25.8, 833), (36.8, -24.1, 822), (40.3, -27.6, 812), (43.5, -37.7, 802), (39, -49, 791), (34, -58, 782.5), (28.5, -67, 776.5), (21.3, -77, 774.5), (15, -87, 776), (9, -98, 779), (5.2, -108.5, 782), (5, -117, 785)] + da, [(0, 1.8), (.12, D(6.8)), (.4, 2.6), (.6, 1.8), (1, .8)], src=(S['S3'], .85), name='pudendal', sm=7.0, avoid=('Left obturator internus',))
    add('pudendal-nerve', [(29, -34, 853), (35, -31.5, 842)], [(0, 1.8), (1, 1.8)], src=(S['S2'], .85), dst=(PU, (40.5, -29.2, 828)), name='S2 to pudendal')
    add('pudendal-nerve', [(26, -23.9, 834), (31, -27.2, 834.4)], [(0, 1.4), (1, 1.5)], src=(S['S4'], .9), dst=(PU, (38.5, -29.5, 833)), name='S4 to pudendal', free=lambda p: p[:, 0] < 26)
    add('pudendal-nerve', [(37, -42, 789), (29, -37, 777), (21, -32.5, 768), (13.5, -29, 764)], [(0, 1.7), (1, .8)], src=(PU, (43, -42, 798)), gap=5, name='pudendal, branch to the back passage')
    add('pudendal-nerve', [(28.5, -63, 774), (20, -71, 763.5), (13.8, -81, 757.5), (12.8, -95, 756), (11.8, -112, 753), (11, -126, 748)], [(0, 1.8), (1, .8)], src=(PU, (37, -53, 787)), gap=6, name='pudendal, perineal branch', avoid=('Left obturator internus',))
    # gluteal nerves with their veins, and the skin nerve of the back of the thigh
    sg = guide('Left superior gluteal vein'); ig = guide('Left inferior gluteal vein')
    SG = add(SP, [(48, -55.5, 868), (56, -52.5, 868), (65, -45.5, 872), (76, -42, 877), (90, -43, 881), (102, -46.5, 881), (112, -48, 880), (121, -51, 878), (129, -57.5, 875), (134.5, -66, 871), (138, -79, 866)], [(0, 2.8), (.5, 2.2), (1, .9)], src=(PX, at(PX['p'], 2, 868)), gap=0, name='superior gluteal')
    add(SP, [(52, -33, 823), (56, -26, 816), (62, -20, 806), (70, -16, 790), (78, -14, 768)], [(0, 2.6), (1, .9)], src=(PX, at(PX['p'], 2, 838)), gap=6, name='inferior gluteal', avoid=('Left piriformis',))
    add(SP, [(49, -36.5, 829), (52.5, -29, 818), (61, -25.5, 807), (70, -29, 792), (73, -34.5, 770), (71, -31, 735), (68.5, -26, 700), (63.5, -23.5, 660), (62, -23, 620), (62.5, -25, 580), (64, -28.5, 540), (67, -32.5, 500), N.deep((70, -36, 460), 10)[0], N.deep((71, -35, 420), 4)[0]], [(0, 2.4), (.4, 2.2), (1, .8)], src=(PX, at(PX['p'], 2, 846)), gap=6, name='back skin nerve of the thigh', avoid=('Left (piriformis|gemellus (inferior|superior)|obturator internus|quadratus femoris)',))
    add('sciatic-nerve', [(75, -46, 752), (69, -45.5, 730), (65, -47, 700), (63.5, -49, 665)], [(0, 2.6), (1, .9)], src=(SC, (86, -43, 770)), gap=7, name='branch to the hamstring muscles')
    G['SC'] = SC; shin(N, G, art)


def shin(N, G, art):
    add = N.add; SC = G['SC']; ti, cf, su = 'tibial-nerve', 'common-fibular-nerve', 'sural-nerve'; pt, at_, dp, ss = (art[k] for k in ('posterior tibial artery', 'anterior tibial artery', 'dorsalis pedis artery', 'small saphenous vein'))
    # tibial nerve: behind the knee artery, then with the posterior tibial artery to the inner ankle
    TI = add(ti, [(73, -61, 440), (75.5, -58, 418), (73.8, -52, 400), (69.6, -51.6, 382), (70, -51, 360), (73, -52, 338), (78.5, -54.3, 320), (85, -56, 306), (88.6, -56, 293), (87.8, -55.6, 279), (84, -55.3, 262), (79, -57.5, 240)] + around(pt, 2, [(218, 6.6, -1.4), (180, 6.4, -.4), (140, 6.2, -.2), (95, 6.2, .2), (50, 6.0, .6), (20, 5.0, -1.4), (2, 3.6, -3.0)]) + [(57.5, -55.8, -9), (54, -55, -16)],
             [(0, 5.4), (.06, D(27.39)), (.14, D(27.39)), (.45, 5.0), (.6, D(14.27)), (.91, D(16.78)), (.975, D(16.78)), (1, 3.8)], src=(SC, .955), gap=12, back=3, thin=[(0, .75), (.15, .9), (1, .85)], wide=A(1, 0, 0), name='tibial', beside=(-2, 0, 0))                  # under the arch of soleus, which has no opening in this body [gray, measured]
    CF = add(cf, [(78.5, -57.5, 440), (81.5, -53, 427), (86.5, -49.5, 415), (95, -45.8, 403), (104, -45.5, 391), (112, -46, 376), (116.5, -49, 357), (118.5, -53, 341), (118.7, -60.5, 332), (115.5, -68.5, 325), (111.5, -73.5, 318)], [(0, 3.4), (.12, D(10.88)), (.7, D(13.16)), (.95, D(12)), (1, 3.0)], src=(SC, .955), gap=12, back=3, thin=[(0, .75), (.6, .6), (1, .7)], wide=A(1, .4, 0), name='common fibular', beside=(3.1, 0, 0), avoid=('Lateral head of left gastrocnemius|(Long|Short) head of left biceps femoris',))                  # behind the outer calf muscle, along the inner edge of the biceps tendon [gray, cfn-us]
    add(ti, [(63, -50, 372), (57, -45, 356), (54, -42, 335)], [(0, 2.2), (1, .9)], src=(TI, (73, -55.5, 392)), gap=6, name='branch to the inner calf muscle')
    add(ti, [(76.5, -44.5, 388), (81, -42.7, 376), (87, -40.5, 360), (91, -38, 340)], [(0, 2.2), (1, .9)], src=(TI, (73.8, -55.9, 398)), gap=6, name='branch to the outer calf muscle')
    # sural nerve with the small saphenous vein, behind the outer ankle, to the little toe
    SU = add(su, [(72.5, -45, 372), (69.5, -34, 350)] + around(ss, 2, [(318, 2.5, .8), (270, 2.8, -.6), (215, 2.8, -1), (165, 3, 0), (120, 3.4, .4), (80, 3.6, .4), (40, 3.8, 0), (8, 4, 0)]) + list(N.deep([(94, -47.5, -16), (102, -61, -32), (109.5, -78, -42), (120, -93, -47), (129, -107, -50), (140, -124, -55), (149, -140, -60)], 5.5)), [(0, 2.06), (.35, 2.06), (.5, 2.48), (.75, D(4.2)), (.9, 1.7), (1, .9)], src=(TI, (71, -55, 384)), gap=6, name='sural')
    add(su, [(105, -38, 374), (102.5, -29, 359), (100, -20.5, 341), (96.5, -14, 321), (92.5, -9, 300), (88.5, -5.5, 275), (84.5, -4.5, 245), (80, -8, 210)], [(0, 1.9), (1, 1.9)], src=(CF, (107.5, -45.6, 385)), dst=(SU, (75, -14.5, 172)), gap=6, name='sural, communicating branch of the common fibular', on=5, avoid=('Lateral head of left gastrocnemius',))
    # common fibular: deep branch on the membrane between the bones, between the front muscles of the leg (this body's artery runs through tibialis anterior instead), superficial branch between the fibular muscles and the long toe extensor [gray]
    DF = add(cf, [(112, -73, 318.5), (107, -78, 308), (104, -80, 295), (101.5, -76.8, 278), (100.2, -74.5, 262), (100.5, -76, 225), (96.5, -80, 190), (92, -80.3, 155), (90.6, -74.8, 120), (89.8, -76.5, 85), (89.6, -84.5, 50), (85.5, -91.8, 32), (80.6, -97.4, 16), (79, -101.5, 3)] + around(dp, 1, [(-108, 3.2, 0), (-120, 3.4, 0), (-134, 3.2, 0)]), [(0, 2.6), (.3, 2.2), (.8, D(2.49)), (1, 1.5)], src=(CF, .9), gap=6, name='deep fibular', sm=11.0)
    SF = add(cf, [(114, -72.5, 305), (114.5, -72, 280), (114.5, -69.5, 245), (113.5, -67.5, 210), (111.5, -69, 175), (109.5, -72.5, 145), (107.5, -78, 122), (104, -85, 90), (100.5, -92, 55), (97, -99, 25)], [(0, 2.8), (.3, D(2.80)), (.8, 1.8), (1, 1.5)], src=(CF, .88), gap=6, name='superficial fibular')
    G.update(TI=TI, CF=CF, SU=SU, DF=DF, SF=SF); foot(N, G)


def foot(N, G):
    add = N.add; TI, DF, SF, SU = (G[k] for k in ('TI', 'DF', 'SF', 'SU')); ti, cf, su = 'tibial-nerve', 'common-fibular-nerve', 'sural-nerve'; F = {k: digit(v, (0, 0, -1)) for k, v in TOES.items()}; G['toes'] = F; b, t2, t3, t4, t5 = (F[k] for k in ('big', 'second', 'third', 'fourth', 'little'))
    ff = dict(clear=.45, depth=2.0, step=1.2); mp, lp, pa = (guide(f'Left {k}') for k in ('medial plantar artery', 'lateral plantar artery', 'plantar arch')); lp = lp if lp[0, 0] < lp[-1, 0] else lp[::-1]; mp = mp if mp[0, 1] > mp[-1, 1] else mp[::-1]
    gapz = lambda p, q, u, dz: (p(u, 1, 0, .8) + q(u, -1, 0, .8)) / 2 + A(0, 0, dz)
    # inner sole: skin of three and a half toes; outer sole: one and a half toes
    MP = add(ti, [(52.6, -59.5, -25), (56, -68, -33), (62, -77, -38.5)] + [q + A(3.0, 0, -1.6) for q in mp[2::7] if q[1] > -120] + [(77, -124, -49), (82, -133, -55)], [(0, 3.4), (.7, 3.0), (1, 2.4)], src=(TI, .97), gap=5, thin=.45, wide=A(1, 0, 0), name='inner sole nerve', **ff)
    LP = add(ti, [(51.6, -54.5, -28), (53.6, -61.5, -37), (60, -72, -44.5), (67.5, -81, -48.5)] + [q + A(-.5, -2.6, -1.6) for q in lp[4::6]] + [(114.5, -110, -62)], [(0, 2.9), (.7, 2.6), (1, 2.2)], src=(TI, .965), gap=5, thin=.6, wide=A(1, 0, 0), name='outer sole nerve', **ff)
    add(ti, [(54, -49, -17), (48.5, -45.5, -31)] + list(N.deep([(43, -43, -45), (45, -44, -60)], 3.5)), [(0, 1.8), (1, .8)], src=(TI, .935), gap=5, name='heel branch', **ff)
    add(ti, [(75, -139, -54)] + [b(u, -1) for u in (-.35, 0, .5, 1, 1.6)], [(0, 1.7), (1, .8)], src=(MP, .9), gap=5, name='inner side of big toe', **ff)
    for nm, src, k, p, q, way, d in (('big and second toe', MP, .93, b, t2, [], 1.73), ('second and third toe', MP, .95, t2, t3, [(92, -140, -58)], 1.6), ('third and fourth toe', MP, .95, t3, t4, [(98, -138, -59.5)], 1.5), ('fourth and little toe', LP, .95, t4, t5, [], 1.6)):
        t = add(ti, way + [gapz(p, q, u, dz) for u, dz in ((-.45, -1.5), (-.2, -2.5), (0, -2.5))], [(0, d), (1, d)], src=(src, k), gap=5, name=f'sole nerve to {nm}', **ff)
        add(ti, [p(u, 1) for u in (.3, .7, 1, 1.6 if p is b else 2.2)], [(0, d * .8), (1, .8)], src=(t, .86), gap=4, name=f'sole nerve to {nm}, first', **ff)
        add(ti, [q(u, -1) for u in (.3, .7, 1, 2.2)], [(0, d * .8), (1, .8)], src=(t, .86), gap=4, back=2.3, name=f'sole nerve to {nm}, second', **ff)
    add(ti, [t5(u, 1) for u in (-.55, -.2, .1, .5, 1, 2.2)], [(0, 1.6), (1, .8)], src=(LP, .95), gap=5, name='outer side of little toe', **ff)
    pp = pa[::-1] if pa[0, 0] < pa[-1, 0] else pa; add(ti, [q + A(0, .8, -2.7) for q in pp[4::6] if q[0] > 92], [(0, 1.8), (1, .8)], src=(LP, .92), gap=4, name='outer sole nerve, deep branch', **ff)
    # back of the foot
    dor = lambda f, u, sd, out=1.2: f(u, sd, out, -.55); mid = lambda p, q, u, up: (p(u, 1, 0, -.9) + q(u, -1, 0, -.9)) / 2 + A(0, 0, up)
    add(cf, [mid(b, t2, u, 1.5) for u in (-.7, -.4, -.1)] + [dor(b, u, 1) for u in (.3, .8)], [(0, 1.5), (1, .8)], src=(DF, .97), gap=5, name='deep fibular, to big toe', **ff)
    add(cf, [dor(t2, u, -1) for u in (.3, .8, 1.3)], [(0, 1.2), (1, .8)], src=(N.tubes[-1], .66), gap=4, name='deep fibular, to second toe', **ff)
    up = lambda p, q, *u: [N.deep(mid(p, q, x, 9), 3)[0] for x in u]                # on the tendons, 3 mm under the skin above the gap between two bones
    web = lambda f, sd: [N.deep(dor(f, .3, sd) + A(0, 0, 9), 4)[0], dor(f, .8, sd), dor(f, 1.3, sd)]       # under the skin of the back of the foot as far as the cleft between two toes, where the twig for the next toe leaves
    M = add(cf, list(N.deep([(88, -108, 8), (81, -125, 0), (77, -142, -10)], 3)) + [dor(b, u, -1, 2.2) for u in (-.4, 0, .5, 1)], [(0, 1.6), (1, .8)], src=(SF, .95), gap=6, name='superficial fibular, inner branch', **ff)
    a = add(cf, list(N.deep([(92, -118, 6)], 3)) + up(t2, t3, -.75, -.45, -.1) + web(t2, 1), [(0, 1.4), (1, .8)], src=(M, .06), gap=5, name='superficial fibular, to second toe', **ff)
    add(cf, web(t3, -1)[1:], [(0, 1.1), (1, .8)], src=(a, web(t2, 1)[0]), gap=4, name='superficial fibular, to third toe', **ff)
    I = add(cf, list(N.deep([(102, -108, 5)], 3)) + up(t3, t4, -.75, -.45, -.1) + web(t4, -1), [(0, 1.5), (1, .8)], src=(SF, .92), gap=6, name='superficial fibular, middle branch', **ff)
    add(cf, web(t3, 1)[1:], [(0, 1.1), (1, .8)], src=(I, web(t4, -1)[0]), gap=4, name='superficial fibular, to outer third toe', **ff)
    c = add(cf, up(t4, t5, -.6, -.35, -.05) + web(t4, 1), [(0, 1.2), (1, .8)], src=(I, .28), gap=5, name='superficial fibular, to outer fourth toe', **ff)
    add(cf, web(t5, -1)[1:], [(0, 1.1), (1, .8)], src=(c, web(t4, 1)[0]), gap=4, name='superficial fibular, to little toe', **ff)
    add(su, [dor(t5, u, 1) for u in (.3, .8, 1.5)], [(0, 1.2), (1, .8)], src=(SU, .985), gap=4, name='sural, to little toe', **ff)


# ---------------------------------------------------------------- trunk: each side from its own vessels
def pieces(ids, least=200):
    """the separate bodies of a shape"""
    v, f = mesh(ids); n, l = connected_components(coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False)
    return [(v[l == k], (np.cumsum(l == k) - 1)[f[l[f[:, 0]] == k]]) for k in range(n) if (l == k).sum() >= least]


def rib_arteries():
    """centre lines of the posterior intercostal arteries (1 to 11) and the subcostal artery (12) of both sides, from the spine outwards"""
    out = {}
    for side, ids in dict(left=('FJ1973', 'FJ1974', 'FJ1975', 'FJ1977'), right=('FJ1939', 'FJ1950', 'FJ1961', 'FJ1967')).items():
        out[side] = {}
        for n, (v, f) in enumerate([mesh([ids[0]]), mesh([ids[1]])] + sorted(pieces([ids[2]]), key=lambda q: -q[0][:, 2].max()) + [mesh([ids[3]])], 1):
            x = np.abs(v[:, 0]); back = v[:, 1] > np.percentile(v[:, 1], 70); a, b = (v[back][x[back].argmin()], v[v[:, 1].argmin()]) if n < 11 else (v[v[:, 1].argmin()], v[x.argmax()])
            out[side][n] = centre_line((v, f), a, b)
    return out


FRONT_GAP = {1: (34, 1292), 2: (32, 1265), 3: (32, 1237), 4: (32, 1212), 5: (42, 1178), 6: (28, 1164)}          # middle of the gap between the rib cartilages beside the breastbone: distance from the middle, height [measured]
ARMPIT = {3: [(118, -89, 1268), (131, -90, 1249), (141.5, -101, 1228), (145, -118, 1212), (146.5, -136, 1201), (149, -153, 1193)], 4: [(126, -92, 1234), (139, -95, 1217), (146.5, -108, 1202), (148.5, -128, 1190), (145, -154, 1180)],
          5: [(133, -94, 1201), (143.5, -98, 1187), (148.5, -112, 1175), (148.5, -132, 1164), (143, -156, 1156)]}          # through serratus, then round the outer edge of the great chest muscle to the skin [measured, gray, lcb-intercostal]
BELLY_END = {7: 1141, 8: 1090, 9: 1024, 10: 958, 11: 920, 12: 882}                                              # height where a nerve reaches the front of the belly: 10 at the navel [sp-dermatomes; navel measured], the others spaced evenly


def chest(N, G):
    """intercostal and subcostal nerves, below their own arteries, between the ribs to the breastbone (1 to 6) or into the belly wall (7 to 12) [gray, sp-intercostal]"""
    P = 'intercostal-nerves'; art = cached('rib_arteries', rib_arteries); G['rib_arteries'] = art; G['intercostal'] = {}
    for side, sg in (('left', 1), ('right', -1)):
        for n in range(1, 13):
            root = G['nerve'][f'T{n}']; root = root if sg > 0 else N.twin(root); q = art[side][n]; t = tangent(soften(q, 6)); out = q - A(MID, -95, 0); out[:, 2] = 0; out /= np.linalg.norm(out, axis=1)[:, None]
            dn = np.cross(t, out); dn /= np.linalg.norm(dn, axis=1)[:, None]; dn *= -np.sign(dn[:, 2])[:, None]; x = np.abs(q[:, 0] - MID); i0 = np.nonzero(x > (52 if n < 3 else 46))[0]; i0 = i0[i0 > (np.abs(x).argmin() if n > 10 else 0)][0]
            line = (q + dn * 2.5 - out * .3)[i0:]; line = resample(line, 13); f = lambda p: A(MID + sg * p[0], p[1], p[2])                # f: a place given for the left side
            if n < 7:
                gx, gz = FRONT_GAP[n]; line = line[np.r_[True, np.abs(line[1:, 0] - MID) > gx + 7] | (line[:, 1] > -120)]; y = line[-1][1]; g = f((gx, y - (7 if n > 1 else 9), gz)); pts = list(line) + [g, N.front(g)]
            else:
                e = line[-1]; phi0 = np.degrees(np.arctan2(sg * e[0], -(e[1] + 100))); z1 = BELLY_END[n]
                if n == 7: w = N.thread(e, f((26, -204, z1)), 1.0, every=9) + [f((24, -207, z1))]
                else:
                    ph = np.arange(phi0 - (10 if n < 11 else 14), 14, -13.0); w = [wall(a, z1 + (e[2] - z1) * max(0, (a - 12) / (phi0 - 12)) ** 1.2, 4 if a > 30 else 2.5, side=sg) for a in list(ph) + [12]]
                pts = list(line) + w + [N.front(w[-1])]
            k = 1.15 if n == 12 else .85 if n == 1 else 1
            I = N.add(P, pts, [(0, 2.0 * k), (.25, 1.7 * k), (.5, 1.3 * k), (1, .8)], src=(root, 1 - 5 / arc(root['p'])[-1] if n > 1 else .55), gap=5, side=side, name=f'T{n} {side}', depth=2.0, clear=.2, sm=14.0, avoid=(BOWEL,) if n > 9 else ()); G['intercostal'][side, n] = I
            if n == 1: continue
            # side branch to the skin, half-way round; that of the second nerve goes on to the arm, that of the twelfth over the iliac crest
            p = I['p']; j = np.abs(p[:, 0]).argmax(); o = p[j] - A(MID, -95, 0); o[2] = 0; o /= np.linalg.norm(o)
            if n < 6: j = nearest(p, f((0, -72, p[j][2] + 9)) * A(0, 1, 1) + p[j] * A(1, 0, 0))[0]                  # these turn outwards, through the armpit
            if n == 2: pts = [f(v) for v in ((103, -82, 1301), (119, -77, 1281), (135, -69, 1256))] + list(N.deep([f(v) for v in ((145, -61, 1230), (152, -55, 1202), (158, -50, 1172))], 4, 5)) + list(N.deep([f((158, -45, 1138)), f((160, -41, 1112))], 4))
            elif n == 12: j = nearest(p, f((104, -62, 985)))[0]; pts = [f((116, -66, 966))] + list(N.deep([f(v) for v in ((142, -70, 925), (152, -70, 880), (156, -66, 840))], 4))
            elif n in ARMPIT: pts = [f(v) for v in ARMPIT[n][:-1]] + [N.deep(f(ARMPIT[n][-1]), 3)[0]]
            else:                                                                 # forwards and a little down: the ribs curve away and leave it under the skin
                d = A(0, -.9, -.44); q = p[j] + np.outer(np.arange(20, 80.), d); e = np.r_[np.nonzero(N.SKIN(q)[0] > -3.5)[0], 59][0]; pts = [p[j] + o * 2.5 + d * (20 + e) * k for k in (.33, .66)] + [q[e]]
            N.add(P, pts, [(0, 1.1), (1, .8)], src=(I, p[j]), gap=4, side=side, name=f'T{n} {side}, skin branch', clear=.2)


RIB_HEAD = {2: (20.5, -75.2, 1351), 3: (20.5, -59.2, 1330), 4: (20.5, -55.2, 1307.5), 5: (20.5, -47.7, 1284.5), 6: (20.5, -42.2, 1259), 7: (20.5, -38.5, 1229), 8: (20.5, -41.7, 1200.5), 9: (20.5, -51, 1174), 10: (20.5, -53.7, 1147), 11: (19.5, -62.5, 1114), 12: (18.5, -76, 1082)}      # 2 mm in front of each rib head; the last two on the sides of the vertebrae [measured, gray]
LOIN = {1: (18.3, -99, 1045), 2: (18.8, -106, 1012), 3: (20.3, -105.5, 980), 4: (24, -97, 945)}                                                                                     # on the front edge of the bodies, beside psoas [measured, gray]
SACRAL = {1: (12.5, -41, 875.5), 2: (10.6, -21.5, 862), 3: (9.4, -14, 842), 4: (7, -13.8, 827)}                                                                                      # inside the front holes [measured, gray]


def sympathetic(N, G):
    """sympathetic trunk with its ganglia, from the base of the skull to the coccyx, and the short branches that tie it to the spinal nerves [gray, scg-mri, sp-stellate]"""
    P = 'sympathetic-trunk'; S = G['nerve']; q = lambda d, n: A(*d[n])
    pts = [A(21.5, -96.5, 1481), A(21.5, -96.5, 1464), A(20.8, -95.5, 1446), A(19, -93, 1430), A(18, -93, 1412), A(18, -93, 1395), A(20, -89, 1380), A(23.5, -80, 1364)] + [q(RIB_HEAD, n) for n in range(2, 13)] + [A(18.3, -88, 1064)] + [q(LOIN, n) for n in range(1, 5)]
    pts += [A(23.5, -88, 924), A(20.5, -80.5, 906), A(17.6, -74, 893.5), A(15.8, -61.2, 885.2)] + [q(SACRAL, n) for n in range(1, 5)] + [A(4, -14, 811), A(MID, -14.6, 802)]
    gang = [(pts[1], 14, D(7.7 * 3.7 * np.pi / 4)), (pts[5], 5, 3.4), (pts[7], 12, D(10 * 5 * np.pi / 4))] + [(q(RIB_HEAD, n), 3.4, 3.0) for n in range(2, 13)] + [(q(LOIN, n), 4.5, 3.4) for n in range(1, 5)] + [(q(SACRAL, n), 2.6, 2.4) for n in range(1, 5)]
    ST = N.add(P, pts, [(0, 1.0), (.03, 1.5), (.7, 1.5), (1, 1.0)], bulge=gang, name='sympathetic trunk', clear=.3, step=1.2, sm=9.0, avoid=('Left psoas major', 'Left (common|external|internal) iliac vein')); G['ST'] = ST
    N.add(P, [(23, -99, 1490), (24, -99.5, 1498)], [(0, 1.8), (1, 1.0)], src=(ST, .012), gap=-3, name='branch to the carotid canal', free=lambda p: p[:, 2] > 1480, vessels=False)
    for n, e in [(f'T{n}', q(RIB_HEAD, n)) for n in range(2, 13)] + [(f'L{n}', q(LOIN, n)) for n in range(1, 5)] + [(f'S{n}', q(SACRAL, n)) for n in range(1, 5)]:
        t = S[n]; w = t['p'][int(len(t['p']) * (.72 if n[0] != 'S' else .8))]; e = ST['p'][nearest(ST['p'], e)[0]]
        N.add(P, N.thread(e, w, .6, pad=6, every=6) if n[0] != 'S' else [], .9, src=(ST, e), dst=(t, w), gap=0, on=0, name=f'tie to {n}', clear=.15, step=1.0, free=(lambda p: p[:, 2] < 905) if n[0] == 'S' else None)


CHEST = '(wall|cavity) of .*(atrium|ventricle)|trachea|(left|right) main bronchus.*|esophagus|stomach'          # the nerves of the chest lie on the heart, windpipe, gullet and stomach, not in them
BOWEL = 'middle part of jejunum|(de|a)scending colon|taenia omentalis'                                               # it lies against the belly wall, inside the layer of the nerves


def phrenic(N, G):
    """phrenic nerve, mainly from C4, down the front of the anterior scalene, between the great vessels, past the heart to the diaphragm; each side has its own course [gray, sp-phrenic]"""
    P = 'phrenic-nerve'; v, f = mesh('FJ3131'); kw = dict(clear=.2, avoid=(CHEST,))
    def under(x, y):
        o = A(x, y, 1240.)
        for _ in range(2): o = o - A(0, 0, rays(v, f, o, (0, 0, -1))[1][0] + .01)
        return o - A(0, 0, 1.2)
    neck = [(33, -90, 1398), (36, -95.5, 1383), (38, -99.5, 1366), (37.5, -104, 1356), (36, -105.6, 1350)]
    body = dict(left=[(28, -106, 1330), (31, -108.5, 1312), (35.5, -112, 1300), (41.5, -116.5, 1289), (46.5, -121.5, 1279), (50.5, -124, 1270), (57.5, -122.5, 1260), (64, -121, 1250), (72, -119, 1236), (78, -119, 1220), (80, -124, 1200), (75, -128, 1178)],
                right=[(-27.5, -119, 1330), (-26, -115, 1312), (-28, -114, 1296), (-29, -113, 1278), (-33.5, -112, 1255), (-37, -112, 1225), (-34, -113, 1203)])
    ends = dict(left=[(73, -128)], right=[(-33, -115)]); fan = dict(left=[(62, -146), (92, -128), (72, -98)], right=[(-42, -138), (-62, -112), (-46, -84)])
    for side in ('left', 'right'):
        S = {n: G['nerve'][n] if side == 'left' else N.twin(G['nerve'][n]) for n in ('C3', 'C4', 'C5')}; up = G['up'] if side == 'left' else N.twin(G['up']); m = (lambda q: A(*q)) if side == 'left' else (lambda q: mirror(A(*q)))
        T = N.add(P, [m(q) for q in neck] + [A(*q) for q in body[side]] + [under(*q) for q in ends[side]], [(0, D(.54)), (.15, 1.4), (.35, 1.6), (.7, 1.85), (1, 2.0)], src=(S['C4'], .9), side=side, name=f'phrenic {side}', **{**kw, 'avoid': ('Left scalenus anterior', CHEST)}); G['phrenic', side] = T
        N.add(P, [m((31, -83, 1424)), m((32.5, -88, 1408))], [(0, .9), (1, .8)], src=(S['C3'], .88), dst=(T, m((34.5, -93, 1391))), side=side, name=f'C3 to phrenic {side}', **kw)
        N.add(P, [m((35.5, -91, 1393))], [(0, .9), (1, .8)], src=(up, m((33.5, -86, 1398))), dst=(T, m((37, -97.5, 1375))), gap=3, side=side, name=f'C5 to phrenic {side}', **kw)
        for k, (x, y) in enumerate(fan[side]):
            a = T['p'][-1]; N.add(P, [under(a[0] + (x - a[0]) * c, a[1] + (y - a[1]) * c) for c in (.35, .7, 1)], [(0, 1.3), (1, .8)], src=(T, .97), gap=5, side=side, name=f'phrenic {side}, branch {k + 1} under the diaphragm', vessels=False, **kw)


def vagus(N, G):
    """vagus nerve between the carotid artery and the jugular vein, then behind the root of the lung and down the gullet to the stomach; each side has its own course [gray, sp-cn10, sp-antvagus]"""
    P = 'vagus-nerve'; kw = dict(clear=.2, avoid=(CHEST,)); head = [(10, -68.5, 1498.5), (17, -70, 1501.5), (24, -72.5, 1501), (27.5, -78, 1496), (29.5, -85, 1489.5), (29.5, -93, 1484), (31, -97, 1474), (36, -100.5, 1458), (30.5, -101.5, 1440), (24, -99, 1420), (20.5, -95.5, 1402)]
    # left: over the outer side of the arch of the aorta, between pulmonary artery and aorta behind the left main bronchus, below it to the left side of the gullet, where the heart touches it, and on to its front;
    # right: beside the windpipe, behind the right main bronchus, down the back of the gullet [measured in sections of this body]
    down = dict(left=[(26, -101, 1383), (28, -111, 1366), (25.5, -107.5, 1348), (25.5, -101, 1330), (32, -95, 1313), (34, -87, 1300), (35.5, -82, 1290), (33.5, -75.5, 1280), (32, -69.5, 1269), (29, -68.3, 1262), (22, -72.5, 1256), (14.5, -73, 1249), (10.5, -70.6, 1236), (10.4, -73.4, 1225), (8.5, -80, 1208), (4.5, -88.5, 1192), (4.5, -96.5, 1172), (7, -115.5, 1140), (9.5, -124.5, 1125), (17, -141, 1114), (24, -163, 1105), (25, -183, 1093), (20, -192.5, 1079), (10, -193, 1067)],
                right=[(-24, -99, 1383), (-26, -106, 1366), (-25, -110.5, 1350), (-22, -112.5, 1339), (-18.5, -106, 1328), (-15.5, -93, 1312), (-18, -84, 1299), (-20.5, -76.5, 1288), (-19, -73, 1278), (-14, -72, 1268), (-11.5, -71, 1257), (-10.5, -69, 1242), (-7, -67.8, 1226), (-3, -69.5, 1210), (-1.5, -73.5, 1195), (-.5, -79.5, 1176), (4, -100, 1140), (12, -109, 1124), (21, -107, 1113), (30, -104.5, 1102), (34.5, -112, 1088), (35, -126, 1073)])
    loop = dict(left=[(31, -85.5, 1291), (24.5, -83.5, 1287.5), (17.5, -81, 1289), (12.6, -79, 1295), (10.8, -79, 1304), (10.6, -83.5, 1316), (10.6, -87.5, 1331), (10.2, -89.5, 1350), (10.5, -93, 1366), (11, -93, 1383), (11, -95, 1393)],
                right=[(-19.5, -107, 1330.5), (-23.5, -101.5, 1331), (-22, -97, 1338), (-17, -94.5, 1350), (-13, -93.5, 1366), (-12.3, -93, 1383), (-12.3, -95, 1393)]); where = dict(left=(34, -87, 1300), right=(-20, -110.5, 1334))
    for side in ('left', 'right'):
        m = (lambda q: A(*q)) if side == 'left' else (lambda q: mirror(A(*q))); hd = [m(q) for q in head]
        V = N.add(P, hd + [A(*q) for q in down[side]], [(u, d * (.95 if side == 'left' and d > 1 else 1)) for u, d in ((0, 1.8), (.1, 1.9), (.3, 1.65), (.7, 1.6), (.9, 1.5), (1, .8))], side=side, start='hid', pin=(0,), sm=15 if side == 'left' else None, name=f'vagus {side}', free=lambda p: (p[:, 2] > 1486) | (np.abs(p[:, 0] - MID) < 14) & (p[:, 2] > 1470), bulge=[(hd[3], 2.4, 2.8), (m((31, -97, 1475)), 11, 3.3)], **kw); G['vagus', side] = V
        N.add(P, [A(*q) for q in loop[side]], [(0, D(1.47)), (1, 1.0)], src=(V, A(*where[side])), side=side, gap=4, name=f'recurrent laryngeal {side}', **kw)
        U = N.add(P, [m(q) for q in ((29.5, -99, 1463), (25.5, -101, 1451), (21.8, -104, 1438), (19.2, -108, 1429))], [(0, 1.5), (1, .9)], src=(V, m((31, -97, 1474))), side=side, gap=4, name=f'superior laryngeal {side}', **kw)
        N.add(P, [m(q) for q in ((21.6, -101, 1432), (21.2, -99.5, 1418), (17.5, -101, 1404), (12.8, -103.5, 1396))], [(0, .9), (1, .8)], src=(U, .55), side=side, gap=4, name=f'superior laryngeal {side}, outer branch', **kw)
        if side == 'left': N.add(P, [(7.5, -136, 1121), (2.5, -142.5, 1122.5), (-2, -147, 1126.5)], [(0, 1.0), (1, .8)], src=(V, (9.5, -124.5, 1125)), side=side, gap=6, name='branch towards the liver', **kw)
        else: N.add(P, [(14, -118, 1112), (9, -121, 1098), (7, -123, 1086)], [(0, 1.1), (1, .8)], src=(V, (14, -109, 1122)), side=side, gap=4, name='branch to the plexus on the aorta', **kw)


# ---------------------------------------------------------------- neck and head
def neck(N, G):
    """cervical plexus with its skin branches, accessory nerve, greater occipital nerve"""
    S, add = G['nerve'], N.add; CP = 'cervical-plexus'; kw = dict(clear=.2); skin = lambda d, *q: list(N.deep(np.array(q, float), d))
    # loops between the front branches of C1 to C4 in front of the middle scalene, gathered behind the middle of the sternocleidomastoid [gray]
    M = add(CP, [(31, -79, 1437.5), (35, -82, 1429), (38.5, -83.8, 1420), (42, -84, 1412.5), (44.5, -84.5, 1405)], [(0, 2.0), (.6, 2.4), (1, 1.8)], src=(S['C3'], .88), name='C3 to the nerve point', **kw)
    B = add(CP, [(33.5, -74.5, 1454), (34.8, -79, 1443)], [(0, 1.9), (1, 1.8)], src=(S['C2'], .9), dst=(M, (35.8, -82.4, 1427)), name='loop C2 to C3', **kw)
    add(CP, [(29.8, -72, 1474.5), (28.8, -79.5, 1474), (28.8, -83.5, 1466), (31.5, -81, 1457)], [(0, 1.4), (1, 1.2)], src=(S['C1'], .9), dst=(B, (34.2, -77, 1448)), name='loop C1 to C2', **kw)
    add(CP, [(32, -82.6, 1422.5), (37, -84.5, 1415.5)], [(0, 2.0), (1, 1.8)], src=(S['C4'], .88), dst=(M, (42.3, -84, 1411.5)), name='loop C4 to the nerve point', **kw)
    add(CP, [(43.5, -79.5, 1431), (46.5, -73.5, 1444)] + skin(3.5, (52, -66, 1458), (57, -60, 1474), (60, -54, 1492), (62, -46, 1512), (62, -42, 1530)), [(0, 1.3), (1, .8)], src=(M, .55), gap=0, name='lesser occipital', **kw)
    a = add(CP, [(47.5, -82.5, 1417)] + skin(4.5, (52, -86, 1430), (55, -91, 1446), (58, -90, 1462)) + skin([3.8, 3], (61, -86, 1476), (62, -77, 1489)), [(0, 1.3), (.25, D(.8)), (1, .8)], src=(M, .68), gap=0, name='great auricular', depth=2.1, **kw)                  # on the outer face of the muscle [gan-us]
    add(CP, skin(5, (60, -97, 1464), (62, -103, 1476)), [(0, .9), (1, .8)], src=(a, (56, -91, 1450)), gap=4, name='great auricular, front branch', **kw)
    t = add(CP, [(46.5, -89, 1410)] + skin(3, (47, -96, 1410), (44, -103, 1410), (38, -111, 1411), (31, -118, 1411), (24, -124, 1407), (18, -128, 1400)), [(0, 1.5), (1, .8)], src=(M, .76), gap=4, name='transverse cervical', depth=1.2, **kw)
    add(CP, skin(3, (37, -115, 1419), (31, -127, 1430)), [(0, 1.1), (1, .8)], src=(t, (42, -105, 1410)), gap=4, name='transverse cervical, upper branch', depth=1.2, **kw)
    s = add(CP, [(46.5, -86.5, 1396), (51, -91, 1385)] + skin(4, (62, -103, 1366), (74, -112, 1348), (84, -122, 1326), (90, -130, 1304)), [(0, 1.9), (.35, 1.6), (1, .8)], src=(M, .9), gap=4, name='supraclavicular, middle branches', depth=2.2, **kw)
    add(CP, skin(5, (53, -107, 1368)) + skin(4, (46, -123, 1348), (40, -140, 1326), (36, -150, 1306)), [(0, 1.2), (1, .8)], src=(s, (49.5, -89.5, 1388)), gap=4, name='supraclavicular, inner branches', depth=2.2, **kw)
    add(CP, skin(5, (68, -88, 1374)) + skin(3.6, (92, -76, 1370), (118, -66, 1368), (142, -61, 1358), (160, -57, 1353), (171, -57, 1343)), [(0, 1.3), (1, .8)], src=(s, (51.5, -91.5, 1383.5)), gap=4, name='supraclavicular, outer branches', depth=2.2, **kw)
    # accessory nerve: root from the side of the upper cord, up through the great opening of the skull, out by the jugular foramen, across the side of the neck, under trapezius [gray, sp-cn11, accessory-us]
    AN = 'accessory-nerve'; up = [higher(G, cord_point(G, 'C5', 97, .5), -9)] + [cord_point(G, n, 97, 1.04) for n in ('C5', 'C4', 'C3')] + [cord_point(G, n, 97, 1.12) for n in ('C2', 'C1')]
    X = add(AN, up + [(8.6, -63, 1484), (11.5, -66.5, 1492.5), (15.5, -69.8, 1498.8), (20.5, -71.6, 1500.4), (25, -74.2, 1498.6), (28.3, -78, 1494), (30.2, -80.5, 1488), (34, -81, 1479.5), (39, -82, 1470.5), (42, -83, 1458), (42.6, -82, 1442), (42.6, -79.5, 1428), (44.2, -78, 1415), (47.6, -78, 1402), (51.5, -68, 1384), (55, -46, 1369), (58.5, -26, 1357), (61, -14, 1340), (62, -6.5, 1320), (62, -4.5, 1300), (60, -5.5, 1280), (56, -4.5, 1250)],
            [(0, .8), (.2, 1.0), (.3, 1.3), (.6, 1.3), (1, .8)], free=lambda p: (p[:, 2] > 1487) & (p[:, 2] < 1503) & (p[:, 1] < -70), name='accessory', depth=2.5, avoid=('Medulla oblongata',), **kw)
    add(AN, [(7.5, -65.2, 1490), (9.4, -66, 1490.8), (13, -68.6, 1496.5)], [(0, .9), (1, .8)], start='hid', dst=(X, (18, -71, 1500)), name='accessory, root from the medulla', free=True, **kw)
    # greater occipital nerve: back branch of C2, under and round the lower oblique muscle, through semispinalis and trapezius to the scalp [gray, gon-complex]
    GO = 'greater-occipital-nerve'
    g = add(GO, [(25.5, -63, 1454), (25, -57, 1445.5), (23.5, -47.5, 1448), (22.8, -43.5, 1457), (22.3, -35, 1466), (21.6, -26.4, 1475), (21, -19.5, 1484), (22, -13.5, 1493)] + skin(3, (28, 0, 1514), (32, 7, 1540), (34, 4, 1570), (33, -8, 1598)), [(0, 1.6), (.5, 1.5), (.7, 1.45), (1, .8)], src=(S['C2'], (22.5, -63.6, 1461.5)), gap=3, name='greater occipital', avoid=('Left (obliquus capitis inferior|rectus capitis posterior (major|minor))',), **kw)
    add(GO, skin(3, (40, -4, 1530), (48, -10, 1552), (50, -20, 1576)), [(0, 1.2), (1, .8)], src=(g, .52), gap=4, name='greater occipital, outer branch', **kw)
    add(GO, skin(3, (22, 10, 1536), (17, 10, 1564), (16, 0, 1592)), [(0, 1.2), (1, .8)], src=(g, .56), gap=4, name='greater occipital, inner branch', **kw)


def head(N, G):
    """facial and trigeminal nerves"""
    add = N.add; kw = dict(clear=.2, step=1.2); skin = lambda d, *q: list(N.deep(np.array(q, float), d)); FN = 'facial-nerve'
    # facial nerve: from the lower edge of the pons through the inner ear canal and its own bony canal, out below the ear, forward into the cheek [gray, sp-facial, facial-trunk]
    F = add(FN, [(10.8, -70.2, 1503.2), (15, -73, 1504.4), (21, -77.3, 1508.8), (24, -79, 1511), (27.5, -82.4, 1511.5), (33.5, -87.2, 1512), (36.8, -87.2, 1512), (43, -80.5, 1510), (46.2, -77, 1504.5), (46.6, -77.4, 1494), (48.6, -82.5, 1488), (51.3, -91.5, 1483.8), (52.6, -95.5, 1482)], [(0, 1.7), (.4, 1.8), (.8, 2.0), (1, 2.0)], start='hid', bulge=[((35.2, -87.6, 1512), 1.6, 2.5)],
            free=lambda p: (p[:, 2] > 1490) & (p[:, 0] < 49), name='facial, trunk', **kw)
    G['FN'] = F
    U = add(FN, skin([12, 9], (60, -99, 1487), (62, -104, 1492)), [(0, 1.8), (1, 1.6)], src=(F, .965), gap=3, name='facial, upper division', **kw)
    L = add(FN, skin([12, 10], (58, -99, 1474), (58, -104, 1466)), [(0, 1.7), (1, 1.4)], src=(F, .965), gap=3, name='facial, lower division', **kw)
    # over the parotid gland and the muscles of the face; the depth under the skin falls from 9 mm at the gland to about 3 mm over the cheekbone
    b = add(FN, skin([7, 4, 3.5, 3.2, 3], (64, -106, 1501), (68, -116, 1514), (66, -127, 1529), (60, -140, 1543), (50, -150, 1552)), [(0, 1.3), (1, .8)], src=(U, .86), gap=3, name='facial, temporal branch', **kw)
    add(FN, skin([3.2, 3], (69, -112, 1531), (67, -114, 1550)), [(0, 1.0), (1, .8)], src=(b, .24), gap=3, name='facial, temporal branch, back part', **kw)
    add(FN, skin([7, 4, 3, 3.2, 3.2], (63, -112, 1492), (62, -124, 1494.5), (57, -137, 1497), (49, -149, 1504), (41, -157, 1508)), [(0, 1.3), (.4, 1.0), (1, .8)], src=(U, .9), gap=3, name='facial, cheekbone branch', **kw)
    c = add(FN, skin([8, 7, 6, 5, 4], (62, -112, 1484), (60, -124, 1480), (54, -138, 1477), (45, -152, 1473), (34, -165, 1467)), [(0, 1.5), (1, .8)], src=(U, .5), gap=3, name='facial, upper cheek branch', **kw)
    add(FN, skin([7, 6, 5, 4], (59, -128, 1483), (53, -141, 1486.5), (44, -153, 1488), (34, -164, 1487)), [(0, 1.1), (1, .8)], src=(c, .2), gap=3, name='facial, cheek branch to the upper lip', **kw)
    add(FN, skin([9, 7, 6, 5], (60, -112, 1470), (57, -126, 1463), (50, -141, 1459), (38, -157, 1457)), [(0, 1.2), (1, .8)], src=(L, .8), gap=3, name='facial, lower cheek branch', **kw)
    add(FN, skin([8, 6, 5, 4.5, 4], (57, -110, 1455), (53, -121, 1446), (45, -136, 1441), (34, -153, 1437), (22, -167, 1436)), [(0, 1.3), (1, .8)], src=(L, .88), gap=3, name='facial, branch along the lower jaw', **kw)
    add(FN, skin([9], (54, -103, 1457)) + [(44.5, -104, 1446), (35.5, -112, 1435), (28, -118, 1427), (21, -122.6, 1421), (16.5, -125, 1415)], [(0, 1.2), (1, .8)], src=(L, .9), gap=3, name='facial, neck branch', avoid=('Left sternocleidomastoid',), **kw)                  # under platysma, over the front edge of the big neck muscle [gray]
    # trigeminal nerve: root from the side of the pons to its ganglion, where the ophthalmic nerve of the body begins [gray, sp-cn5]
    TN = 'trigeminal-nerve'; t = add(TN, [(15.5, -75, 1512), (17.5, -79, 1513.2), (19.3, -86, 1516), (20.3, -92, 1518), (20, -97, 1518.6), (18.6, -104, 1519.4), (17, -112, 1520), (16, -120, 1519.8)] + N.thread((16, -121, 1519.4), (25.5, -136, 1505.6), 1.3, every=5) + [(25.8, -138, 1505), (26, -144, 1501.2), (26.2, -150, 1499), (26.4, -156, 1496.4), (26.6, -160.5, 1493.2), (26.8, -165, 1489)],
        [(0, 3.4), (.2, 3.4), (.3, 2.4), (.5, 2.55), (.8, 2.45), (1, 2.0)], start='hid', bulge=[((20.2, -95, 1518.4), 3.4, 5.4)], free=lambda p: (p[:, 1] > -122) & (p[:, 1] < -99) | (p[:, 1] < -136) & (p[:, 1] > -163), name='trigeminal root, ganglion and maxillary nerve', **kw); G['V2'] = t
    for nm, q in (('to the lower eyelid', skin(4, (29, -166, 1498), (31, -165, 1505))), ('to the side of the nose', skin(3.5, (22, -172, 1488), (16, -178, 1486))), ('to the upper lip', skin(4, (25, -170, 1478), (20, -176, 1468))), ('to the outer upper lip', skin(4, (31, -166, 1478), (30, -168, 1468)))):
        add(TN, q, [(0, 1.2), (1, .8)], src=(t, .985), gap=0, name=f'infraorbital, {nm}', **kw)
    # mandibular nerve through the oval hole; inferior alveolar nerve in the canal of the lower jaw to the chin, lingual nerve in front of it to the tongue
    V3 = add(TN, [(21.6, -98.5, 1513.5), (23.5, -101, 1507), (24.6, -102, 1499), (27.5, -105, 1489), (32, -108.5, 1480), (35.4, -111, 1473.5), (38, -113.5, 1465), (37.8, -117, 1457), (36, -122, 1450), (33.4, -128, 1445.6), (30.6, -134.5, 1442.6), (28, -141, 1440.6), (26, -147.5, 1439), (24.4, -153, 1437.8), (21.6, -157.8, 1436.6), (22.6, -162.5, 1436.4)],
             [(0, 4.0), (.06, 4.4), (.14, 4.4), (.22, 2.7), (.4, 2.7), (.6, 2.3), (.85, 2.1), (1, 1.6)], src=(t, (20.2, -95, 1518.4)), gap=3, name='mandibular and inferior alveolar', free=lambda p: (p[:, 2] > 1504) | (p[:, 1] < -110.5) & (p[:, 1] > -161), bulge=[], **kw)
    for nm, q in (('to the chin', skin(3.5, (18, -172, 1430), (11, -178, 1428))), ('to the lower lip', skin(3.5, (19, -172, 1444), (12, -178, 1449)))): add(TN, q, [(0, 1.1), (1, .8)], src=(V3, .985), gap=3, name=f'mental, {nm}', **kw)
    add(TN, [(26.5, -107, 1487), (28.6, -111.5, 1476), (28.6, -119, 1464.5), (23, -127, 1457), (18.6, -133.5, 1452), (15.6, -141, 1449.5), (12.6, -149, 1450), (8.5, -158, 1453)], [(0, 1.9), (.25, 2.15), (.6, 1.9), (.85, 1.6), (1, .9)], src=(V3, (25, -102.5, 1497.5)), gap=4, name='lingual', avoid=('Left submandibular gland',), **kw)
    add(TN, [(29, -108.5, 1493), (33.5, -116, 1486), (35, -125, 1478.5), (36.6, -134, 1472), (38, -142, 1467), (37, -150, 1463)], [(0, 1.5), (.7, 1.65), (1, .8)], src=(V3, (24.4, -101.8, 1500)), gap=3, name='long nerve of the cheek (buccal)', **kw)
    add(TN, [(29, -97.5, 1494.5), (33.5, -95.3, 1489.5), (38, -93.4, 1485.6), (42, -91.4, 1483.6), (46, -90.4, 1485), (51, -90.6, 1490.5), (55.5, -93, 1498), (59.4, -96.6, 1505), (62.2, -99.5, 1513)] + skin([3.2, 2.8, 2.6, 2.8, 3], (66, -99, 1526), (68.5, -98, 1543), (69, -98, 1562), (67, -97, 1580), (62, -93, 1600)), [(0, 1.3), (.35, 1.65), (.5, 1.5), (.65, 1.0), (1, .8)], src=(V3, (24.5, -102, 1498.5)), gap=3, name='nerve of the ear and temple (auriculotemporal)', depth=2.0, avoid=('External ear',), **kw)


def everything():
    """all nerves of both sides. The left side is built first and mirrored; the nerves of the chest wall and the phrenic and vagus nerves are built on each side from that side's own vessels"""
    N = Nerves(); G = {}
    for f in (spine, neck_arm, leg, neck, head, sympathetic): f(N, G)
    N.right()
    for f in (chest, phrenic, vagus): f(N, G)
    N.tuck(); return N, G
