"""Makes the piece "belly": python3 models/body/belly/build.py [bowel] [upper] [pelvis]  (all three without a name; about three minutes, no Blender).

  bowel    the arteries and veins of the small bowel (layout.py, settle.py) in the unfolded mesentery (grid.npz, made by mesentery.py)
  upper    the artery of the gallbladder and the short arteries of the stomach (upper.py)
  pelvis   the anal canal, its sphincter, the perineal body with its two bars, the urethra (pelvis.py)

Each stage leaves its meshes in tmp/, so that one can be made again alone. Writes belly.glb (new things, one object for each part), reshaped.npz (FJ2571, FJ3148 and the ends of the two pudendal nerves) and lines.json (what was laid where, for check.py)."""
import json, struct, sys, time
from body import *
from scipy.spatial import cKDTree
import net as N
from settle import settle, back, parts_near

T0 = time.time()
def say(*x): print(f'{time.time() - T0:5.0f} s', *x, flush=True)


def keep(stage, meshes, lines):
    np.savez_compressed(f'{HERE}/tmp/{stage}.npz', **{f'{k}|{a}': x for k, m in meshes.items() for a, x in zip('vfc', m)}); json.dump(lines, open(f'{HERE}/tmp/{stage}.json', 'w'))
    for k, m in meshes.items(): say(f'{k}: {len(m[1])} triangles, closed {N.closed(m[1])}, {G.volume(m[0], m[1]) / 1000:.2f} cm3')


def whole(net, sides, **how):
    """the closed skin of a net. Where two vessels still touch, both are drawn a little thinner there; if that is not enough, a straight one is left out"""
    left_out = 0; memo = {}
    for e in net.edge: e['least'] = .6 * float(np.median(e['r']))
    for turn in range(16):
        rep = {}; v, f = N.skin(net, sides, report=rep, memo=memo, **how); x = crossings(v, f)
        if len(x) and len(net.edge) < 40: say('touches itself at', x[0].round(1), len(x))
        if not len(x): assert not rep['flaws'], rep; say('mended in', turn, 'turns;', left_out, 'straight vessels left out', '; forks drawn thinner for want of room:', len(rep['narrowed']), [(x, net.node[n].round().tolist()) for n, x in sorted(rep['narrowed'].items(), key=lambda q: q[1])[:6]]); return v, f
        gone = []
        while len(x):
            near = np.linalg.norm(x - x[0], axis=1) < 3; m = x[near].mean(0); x = x[~near]; d = [np.linalg.norm(e['q'] - m, axis=1) for e in net.edge]; close = [k for k in np.argsort([a.min() for a in d]) if d[k].min() < 2.4]
            if turn > 3 and (s := [net.edge[k] for k in close if net.edge[k]['kind'] == 'straight']): gone += [s[0]] * all(e is not s[0] for e in gone); continue
            for k in close: e = net.edge[k]; e['r'] = np.maximum(e['r'] * (1 - .16 * np.exp(-(d[k] / 3) ** 2)), np.minimum(e['r'], e['least']))
        for e in gone:
            k = next((k for k, x in enumerate(net.edge) if x is e), None)
            if k is not None: net.drop(k); left_out += 1
    raise ValueError('the net still runs through itself')


def told(net, part, **ends):
    """the lines of a net for check.py: kind, row, length, half-widths, points every 2.5 mm, and both ends with what each belongs to"""
    n = [0] * len(net.node); out = []
    for e in net.edge: n[e['a']] += 1; n[e['b']] += 1
    for e in net.edge:
        s = N.arc(e['q']); r = e['r']; at = np.linspace(0, s[-1], max(3, int(s[-1] / 2.5) + 1))
        d = dict(part=part, kind=e['kind'], length=round(float(s[-1]), 1), r=[round(float(r[0]), 2), round(float(r[-1]), 2)], line=np.stack([np.interp(at, s, e['q'][:, k]) for k in range(3)], 1).round(1).tolist())
        for k in ('k', 'row', 'root', 'name'):
            if e.get(k) is not None: d[k] = e[k]
        for i, (k, w) in enumerate(((e['a'], 'from'), (e['b'], 'to'))): d[w] = np.round(net.node[k], 1).tolist(); d[w + '_in'] = (ends['wall'] if i or not e.get('root') else e['root']) if n[k] == 1 else None
        out.append(d)
    return out


def slimmer(arteries, veins, gap=.4):
    """draws an artery and a vein that still pass closer than gap a little thinner there, half of what is missing each and at most a quarter"""
    E = [e for n in (arteries, veins) for e in n.edge]; X, r = np.concatenate([e['q'] for e in E]), np.concatenate([e['r'] for e in E]); who = np.repeat([0, 1], [sum(len(e['q']) for e in n.edge) for n in (arteries, veins)])
    ij = cKDTree(X).query_pairs(2 * r.max() + gap, output_type='ndarray'); ij = ij[who[ij[:, 0]] != who[ij[:, 1]]]; miss = r[ij].sum(1) + gap - np.linalg.norm(X[ij[:, 0]] - X[ij[:, 1]], axis=1); k = miss > 0; less = np.zeros(len(r))
    for n in (0, 1): np.maximum.at(less, ij[k, n], miss[k] / 2)
    say('drawn thinner where artery and vein pass:', int((less > .02).sum()), 'points, by at most', round(float(less.max()), 2)); at = 0
    for e in E:
        w = who[at]; at += len(e['q']); out = np.zeros(len(e['q']))
        for n in np.nonzero((less > 0) & (who == w))[0]: out = np.maximum(out, less[n] * np.exp(-((e['q'] - X[n]) ** 2).sum(1) / 9))
        e['r'] = e['r'] - np.minimum(out, .25 * e['r'])


def bowel_vessels():
    from layout import Sheet, Trunk, arteries, veins
    grid = np.load(HERE + '/grid.npz')['grid'].astype(float); sheet, sma, smv = Sheet(grid), Trunk('FJ3644', (8, -112, 1054)), Trunk('FJ3647', (-5, -110, 1067)); wall = bowel()
    near = parts_near(np.vstack([grid[::3, ::4].reshape(-1, 3), sma.p, smv.p]), 7., {'jejunum', 'ileum', 'superior-mesenteric-artery', 'portal-vein', 'skin'}); F = {k: field(*part(k)) for k in near}; solid = [x for k, x in F.items() if 'nerve' not in k and 'chest' not in k]; say('beside the mesentery:', *near)
    blocked = lambda p: any(x(p, reach=5.)[0][0] < .9 for x in solid); nets = [arteries(sheet, sma, blocked), veins(sheet, smv, blocked)]
    organs = [('bowel', wall, .45, 'wall')] + [(k, x, .3) for k, x in F.items()] + [(k, field(*shape(k)), .35, *(['root'] if k in ('FJ3644', 'FJ3647') else [])) for k in now.SHAPES if now.SHAPES[k]['part'] in ('superior-mesenteric-artery', 'portal-vein')]
    X, r, _, ids, _ = settle(nets, organs, wall, turns=340, gap=.42, soft=16); say('settled'); nets = back(nets, X, r, ids); slimmer(*nets); out, lines = {}, []
    for net, k, trunk in zip(nets, ('superior-mesenteric-artery', 'portal-vein'), (sma, smv)):
        for e in net.edge: e['ease'] = {'straight': 1.4, 'main': .85}.get(e['kind'], 1.); e.update(into=trunk.F) if e.get('root') else None
        out[k] = whole(net, lambda r, e: 9 if e.get('root') and r > .8 else 8 if r > 1 else 6 if r > .72 else 5, tol=.11, most=8.5, turn=.315); lines += told(net, k, wall='bowel')
    keep('bowel', out, lines)


def upper_vessels():
    import upper
    out, lines = [], []
    for name, make, roots, skip, clear, wall, bend in (('cystic', upper.cystic, ('FJ3117',), {'gallbladder', 'liver', 'celiac-arteries', 'skin'}, -.35, 'gallbladder', 4.5), ('short gastric', upper.short_gastric, ('FJ3640', 'FJ3501'), {'stomach', 'liver', 'celiac-arteries', 'skin'}, .2, 'stomach', 2.4)):
        net, W = make(); P = np.concatenate([e['q'] for e in net.edge]); organs = [('wall', W, clear, 'wall')] + [(k, field(*part(k)), dict([('spleen', .5), ('portal-vein', .5)]).get(k, .3)) for k in parts_near(P, 5., skip)]
        organs += [(k, field(*shape(k)), .3, *(['root'] if k in roots else [])) for k in now.SHAPES if now.SHAPES[k]['part'] == 'celiac-arteries' and np.linalg.norm(shape(k)[0][:, None] - P[None, ::6], axis=2).min() < 5]
        X, r, _, ids, _ = settle([net], organs, W, turns=160, soft=1, bend=bend); net = back([net], X, r, ids)[0]; out.append(whole(net, lambda r, e: 7 if r > .7 else 6 if r > .45 else 5, tol=.1, most=5., turn=.3))
        for e in net.edge: e['name'] = name + (', ' + e['name'] if 'name' in e else '')
        lines += told(net, 'celiac-arteries', wall=wall)
    v = np.vstack([a for a, _ in out]); f = np.vstack([out[0][1], out[1][1] + len(out[0][0])]); keep('upper', {'celiac-arteries': (v, f)}, lines)


def pelvic_parts():
    import pelvis as Q
    box = lambda k, *b: field(*part(k), box=b); at = ((-70, -110, 730), (70, 40, 830)); floor = 'FJ1458M FJ2551 FJ1457M FJ2550 FJ1453M FJ2549'.split(); veins = [(field(*shape(k)), .3) for k in ('FJ3525', 'FJ3610')]; new = f'{ROOT}/models/body/pelvis-vessels/pelvis-vessels.glb'; new = read_glb(new) if os.path.exists(new) else {}
    def behind(k):
        v, f = new[k] if k in new else part(k); t = v[f]; f = f[((t.max(1) > [-45, -60, 770]) & (t.min(1) < [45, 10, 845])).all(1)]; t = v[f]; p = G.scatter(v, f, np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2, .5)[0]; return p if k == 'pelvic-floor' else p[(np.abs(p[:, 0]) < 17) & (p[:, 1] > -25)]
    presacral = ['pelvic-floor', 'sacrum', 'cauda-equina'] + [f'{s}-{k}' for s in ('left', 'right') for k in ('sympathetic-trunk', 'sacral-spinal-nerves', 'iliac-veins', 'pelvic-arteries')] + ['small-aorta-branches']
    v, f, info = Q.rectum(); v, most = Q.make_room(v, f, [behind(k) for k in presacral if k in new or k in now.PARTS]); say('canal', info, 'back wall moved by up to %.1f mm' % most); R = field(v, f); out = {'FJ2571': (v, f)}
    a, b = Q.sphincter(R, [(field(*shape(k)), .3) for k in floor] + veins + [(box(s + '-gluteus-maximus', *at), .3) for s in ('left', 'right')], [shape(k) for k in (*floor, 'FJ3525', 'FJ3610')], box('skin', *at), box('sacrum', *at)); S = field(a, b); band = np.clip((a[:, 2] - 766.5) / 5, 0, 1) * np.clip((a[:, 1] + 20.5) / 2, 0, 1); out['anal-sphincter'] = a, b, band
    for s in ('left', 'right'): n, m = part(s + '-pudendal-nerve'); d, g = S(n); i = d < d.min() + .5; n[i] -= (d.min() + .45) * N.unit(g[i].mean(0)); out[f'nerves:{s}-pudendal-nerve'] = n, m       # the lower rectal nerves ended on the half rings: their last points go on into the sleeve
    p, q, ends = Q.perineal(S, [box(s + '-hip-bone', *at) for s in ('left', 'right')], [(field(*shape('FJ3133')), 1.5), (field(*shape('FJ3132')), .5), (R, .3)] + veins + [(field(*shape(k)), .3) for k in floor[:4]])
    near = np.minimum(*[np.linalg.norm(p - e, axis=1) for e in ends]); out['perineal-muscles'] = p, q, np.maximum(1 - np.clip((near - 5) / 7, 0, 1), .75 * (1 - np.clip((np.abs(p[:, 0] - Q.MID) - 3) / 7, 0, 1)))
    u, w, line = Q.urethra(field(*shape('FJ3133'))); out['FJ3148'] = u, w
    keep('pelvis', out, dict(canal=Q.OUTLINE.tolist(), back_wall_moved=round(most, 1), bars=ends.round(1).tolist(), urethra=np.round(line, 2).tolist()))


def write_glb(parts, path):
    """plain glTF: y up, so (x, z, -y); nothing compressed, no transforms. parts: {id: (points mm, triangles, kind, share of tendon at every point or None)}"""
    up = lambda x: np.stack([x[:, 0], x[:, 2], -x[:, 1]], 1).astype('<f4'); blob, views, acc, meshes, nodes = b'', [], [], [], []; tint = dict(artery=(.647, .161, .137), portal=(.28, .30, .58), muscle=(.60, .20, .17)); kinds = list(tint)
    def put(a, target, **more):
        nonlocal blob
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target)); acc.append(dict(bufferView=len(views) - 1, count=len(a) if a.ndim > 1 else a.size, **more)); blob += a.tobytes(); blob += b'\0' * (-len(blob) % 4); return len(acc) - 1
    for name, (v, f, kind, share) in parts.items():
        n = np.zeros_like(v); w = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        for k in range(3): np.add.at(n, f[:, k], w)
        p = up(v / 1000); at = dict(POSITION=put(p, 34962, componentType=5126, type='VEC3', min=p.min(0).tolist(), max=p.max(0).tolist()), NORMAL=put(up(N.unit(n)), 34962, componentType=5126, type='VEC3'))
        if share is not None: at['COLOR_0'] = put(np.c_[share, np.zeros((len(v), 2)), np.ones(len(v))].astype('<f4'), 34962, componentType=5126, type='VEC4')
        meshes.append(dict(name=name, primitives=[dict(attributes=at, indices=put(f.ravel().astype('<u2'), 34963, componentType=5123, type='SCALAR'), material=kinds.index(kind), mode=4)])); nodes.append(dict(name=name, mesh=len(meshes) - 1, extras=dict(part=name, kind=kind)))
    g = dict(asset=dict(version='2.0', generator='models/body/belly/build.py'), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=meshes, accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(blob))], materials=[dict(name=k, pbrMetallicRoughness=dict(baseColorFactor=[*c, 1], metallicFactor=0, roughnessFactor=.45)) for k, c in tint.items()])
    j = json.dumps(g, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
    with open(path, 'wb') as h: h.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(j) + len(blob), len(j), 0x4E4F534A) + j + struct.pack('<II', len(blob), 0x004E4942) + blob)


if __name__ == '__main__':
    stages = dict(bowel=bowel_vessels, upper=upper_vessels, pelvis=pelvic_parts)
    for k in sys.argv[1:] or stages: stages[k]()
    M = {}
    for k in stages:
        z = np.load(f'{HERE}/tmp/{k}.npz')
        for name in dict.fromkeys(x.split('|')[0] for x in z.files): M[name] = [z[f'{name}|{a}'] for a in 'vfc' if f'{name}|{a}' in z.files]
    kind = {'superior-mesenteric-artery': 'artery', 'portal-vein': 'portal', 'celiac-arteries': 'artery', 'anal-sphincter': 'muscle', 'perineal-muscles': 'muscle'}
    write_glb({k: (M[k][0], M[k][1], c, M[k][2] if len(M[k]) > 2 else None) for k, c in kind.items()}, HERE + '/belly.glb'); np.savez_compressed(HERE + '/reshaped.npz', **{f'{k}|{a}': x / 1000 if a == 'v' else x.astype(np.int32) for k in M if k not in kind for a, x in zip('vf', M[k])})
    L = {k: json.load(open(f'{HERE}/tmp/{k}.json')) for k in stages}; json.dump(dict(vessels=L['bowel'] + L['upper'], pelvis=L['pelvis']), open(HERE + '/lines.json', 'w'), separators=(',', ':')); say('all:', sum(len(m[1]) for m in M.values()), 'triangles')
