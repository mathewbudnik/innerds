"""Makes the whole net and packs it: python3 models/body/nerve-net/build.py [out.glb]   (default web/_net/threads.glb)"""
import os, re, subprocess, sys, time

import numpy as np
from scipy.spatial import cKDTree

import body
import finish
import grow
import muscles
import organs
import skin as skins
import solids
import table
from areas import known

t0 = time.time(); say = lambda *a: print(f'{time.time() - t0:6.1f} s ', *a, flush=True)


def width_of(tubes):
    """half the width of the nerve on whose middle line a point lies (endless elsewhere): no branch may be thicker than what it comes from"""
    L = [skins.along(t['p'], 1.) for t in tubes]; w = np.concatenate([np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(t['r'])), t['r']) for q, t in zip(L, tubes)]); tree = cKDTree(np.vstack(L))
    def wide(q): d, i = tree.query(q); return np.where(d < .7, w[i], np.inf)
    return wide


def inner(tags, rows):
    """which threads go to the organs or into the muscles of the trunk's wall, the neck and the spine: from afar they make a fog of the belly, so the page can keep them back"""
    wall = {r['id'] for r in rows if r['kind'] == 'muscle' and r['mode'] == 'many'} - {'platysma', 'orbicularis-oculi', 'orbicularis-oris'}; return np.array([k == 'organ' or k == 'muscle' and re.sub('^(left|right)-', '', i) in wall for k, i, _ in (t.split('|') for t in tags)])


def main(out):
    routes = os.path.getmtime(body.ROOT + '/models/body/nerves/tmp/routes.pkl'); nerves = solids.drawn(); rows = table.main(); B = known(); say('skin and its areas'); bone = body.bones(); N = grow.Net(7); w = body.areas(B.v, B.f)
    K = skins.Skin(B, N, bone, rows); K.sow(); say('nerves and courses', N.n, 'points', *K.report)
    s = skins.spacing(B) / 1.55; e = grow.strew(N.rng, B.v, w, s); N.tag = 'skin|twigs|'; lost = N.grow(K.S, e, K.zone[e], s[e], rooms=K.rooms); say('skin', len(e), 'ends,', len(lost), 'not reached'); 
    if lost: z, c = np.unique(K.zone[e[lost]], return_counts=True); say('   not reached in', {B.names[a // 2] + (' right' if a % 2 else ' left'): int(k) for a, k in zip(z, c)})
    parts_ = [N.n]; n0, l0 = N.n, N.lines; M = muscles.Muscles(N, K.way, K.T, rows); M.run(); say('muscles', len(M.done), 'parts', N.n - n0, 'points', N.lines - l0, 'lines', *M.report)
    parts_.append(N.n); n0, l0 = N.n, N.lines; O = organs.Organs(N, M, K.way, K.T); O.run(); say('organs', N.n - n0, 'points', N.lines - l0, 'lines', O.done, M.bare, 'ends behind a hollow organ left out')
    load, _ = finish.loads(N); true = finish.settle(N, K.S, bone, load); net, of = finish.threads(N, true, load, lambda q, keep=.4: K.way.push(q, keep, .5), width_of(K.T), nerves, body.Exact(bone), K.way.under); net['sort'] = np.searchsorted(parts_, [k[-1] for k in of], 'right'); net['tag'] = np.array([N.tags[N.line[k[1]]] for k in of]); net['inner'] = inner(net['tag'], rows); net['routes'] = np.array(routes); net['points'] = net['points'] / 1000; net['radius'] = net['radius'] / 1000
    np.savez_compressed(body.HERE + '/net.npz', **net); say(len(net['starts']), 'threads', len(net['points']), 'points'); subprocess.run([sys.executable, body.HERE + '/pack.py', body.HERE + '/net.npz', out], check=True); say('packed'); say(solids.make(), 'triangles in the four new parts'); solids.trial(); say('trial page')


if __name__ == '__main__': main(sys.argv[1] if len(sys.argv) > 1 else body.ROOT + '/web/_net/threads.glb')
