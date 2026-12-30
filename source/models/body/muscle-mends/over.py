"""How deep a mesh lies in every other part of the body, and they in it: the measure build.py is corrected by and check.py reports.

    import over
    over.against(v, f, skip=('left-multifidus',))      [(depth mm, part, points, place, which way), ...] worst first, all over 0.5 mm
    over.newer('joints-upper', 'muscle-mends')         from now on also against what these pieces have added or moved since the map was last taken
"""
import json
import os
import struct

import numpy as np

import kit as K
import parts

_BOX = f'{K.HERE}/tmp/boxes.json'


def boxes():
    if not os.path.exists(_BOX):
        out = {}
        for sid in K.now.SHAPES:
            v = K.now.shape(sid)[0] * 1000
            out[sid] = [v.min(0).tolist(), v.max(0).tolist()]
        json.dump(out, open(_BOX, 'w'))
    return json.load(open(_BOX))


_boxes = boxes()
REACH = 14.  # mm
CHANGED = {}  # shape id: (v, f) as this piece leaves it (mm); build.py and check.py fill it, so that everything is measured against today's work


def glb(path):
    """every object of a .glb file: what it says of itself, points (mm, the body's frame), triangles, the red of its colour or None"""
    raw = open(path, 'rb').read()
    n = struct.unpack('<I', raw[12:16])[0]
    head, data = json.loads(raw[20:20 + n]), raw[28 + n:]

    def array(i):
        a = head['accessors'][i]
        at = head['bufferViews'][a['bufferView']].get('byteOffset', 0) + a.get('byteOffset', 0)
        kind = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a['componentType']]
        k = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[a['type']]
        got = np.frombuffer(data, kind, a['count'] * k, at).reshape(-1, k)
        return got / np.iinfo(kind).max if a.get('normalized') else got
    for node in head['nodes']:
        for m in head['meshes'][node['mesh']]['primitives'] if 'mesh' in node else ():
            p = array(m['attributes']['POSITION']).astype(float) * 1000
            red = array(m['attributes']['COLOR_0'])[:, 0].astype(float) if 'COLOR_0' in m['attributes'] else None
            yield node['extras'], np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1), array(m['indices']).reshape(-1, 3).astype(np.int64), red


def newer(*folders):
    nothing = np.zeros((0, 3)), np.zeros((0, 3), int)
    for folder in folders:
        at = f'{K.ROOT}/models/body/{folder}'
        if not os.path.exists(f'{at}/parts.json') or not os.path.exists(f'{at}/{folder}.glb'):
            continue
        own = {p['id']: p for p in json.load(open(f'{at}/parts.json'))}
        for sid, s in K.now.SHAPES.items():  # what it stands for in the map
            if s['part'] in own and sid in own[s['part']].get('in_place_of', [sid]):
                CHANGED[sid] = nothing
        if os.path.exists(f'{at}/reshaped.npz'):
            z = np.load(f'{at}/reshaped.npz')
            moved = {k[:-2]: K.weld(z[k] * 1000, z[k[:-1] + 'f'].astype(np.int64)) for k in z.files if k.endswith('|v')}
            for sid in list(K.now.SHAPES):
                key = sid.rsplit(':', 1)[0] if sid.count(':') == 2 else sid
                if key in moved:
                    CHANGED[sid] = moved[key]
            for pid, p in parts.parts()[0].items():  # a part that stands in the map as one skin made of several shapes
                ids = [sid for sid, _ in p['shapes']]
                if pid in K.now.SHAPES and set(ids) & set(moved):
                    CHANGED[pid] = K.joined([moved.get(sid) or K.source(sid) for sid in ids])
        for i, (says, v, f, _) in enumerate(glb(f'{at}/{folder}.glb')):
            sid = f'{folder}:{says["part"]}:{i}'
            K.now.SHAPES[sid], CHANGED[sid] = {'part': says['part'], 'material': says['kind']}, K.weld(v, f)
            _boxes[sid] = CHANGED[sid][0].min(0).tolist(), CHANGED[sid][0].max(0).tolist()


def local(part, lo, hi, step=1.5, room=6):
    """the shapes of a part that reach into a box, cut down to the triangles near it but whole pieces, as one field"""
    ms = []
    for sid, s in K.now.SHAPES.items():
        if s['part'] != part:
            continue
        a, b = _boxes[sid]
        if sid in CHANGED:
            v, f = CHANGED[sid]
            if not len(f): continue
        elif (np.array(a) > hi).any() or (np.array(b) < lo).any():
            continue
        else:
            v, f = K.shape(sid)
        v, f = K.weld(v, f)
        own = K.pieces(f, len(v))
        n = own.max() + 1
        pl, ph = np.full((n, 3), 1e9), np.full((n, 3), -1e9)
        np.minimum.at(pl, own, v), np.maximum.at(ph, own, v)
        ok = (pl < hi).all(1) & (ph > lo).all(1)
        f = f[ok[own[f[:, 0]]]]
        if len(f): ms.append(K.compact(v, f))
    return K.joined(ms) if ms else None


def beside(S, lo, hi, skip):
    """what lies in a box on one side of the body (seen as a left one), cut to the triangles that reach into it: {part: (v, f)}"""
    out = {}
    for sid, s in K.now.SHAPES.items():
        p = s['part']
        a, b = np.array(_boxes[sid]) if S.k > 0 else np.array(_boxes[sid])[::-1] * (-1, 1, 1)
        a, b = np.minimum(a, b), np.maximum(a, b)
        if p in skip or p.startswith('left-' if S.k < 0 else 'right-') or (a > hi).any() or (b < lo).any():
            continue
        v, f = CHANGED.get(sid) or K.shape(sid)
        if S.k < 0: v, f = K.mirrored(v, f)
        f = f[((v[f].min(1) < hi) & (v[f].max(1) > lo)).all(1)]
        if len(f): out.setdefault(p, []).append((v, f))
    return {p: K.joined(m) for p, m in out.items()}


def inside(v, f, p):
    """which points lie inside a mesh, counted piece by piece so that shapes that overlap do not cancel"""
    lo, hi = v.min(0), v.max(0)
    out = np.zeros(len(p), bool)
    k = np.flatnonzero(((p > lo) & (p < hi)).all(1))
    for i in range(0, len(k), 4000):
        out[k[i:i + 4000]] = K.G.inside(v, f, p[k[i:i + 4000]])
    return out


def depth(v, f, p, step=1.5, F=None):
    """for points their depth inside a closed mesh (0 outside)"""
    out = np.zeros(len(p))
    i = np.flatnonzero(inside(v, f, p))
    if len(i):
        F = F or K.Solid(v, f, step)
        out[i] = np.abs(F(p[i])[0])
    return out


def points(v, f, step=1.5):
    ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    return np.vstack([v, K.G.scatter(v, f, ar, step)[0]]) if len(f) else v


def against(v, f, skip=(), least=.5, only=None, step=1.5):
    lo, hi = v.min(0), v.max(0)
    parts = {}
    for sid, s in K.now.SHAPES.items():
        a, b = _boxes[sid] if sid not in CHANGED or not len(CHANGED[sid][1]) else (CHANGED[sid][0].min(0), CHANGED[sid][0].max(0))
        if (np.array(a) < hi).all() and (np.array(b) > lo).all():
            parts[s['part']] = 1
    mine, out = points(v, f, step), []
    tree = K.cKDTree(mine)
    for part in parts:
        if part in skip or part in ('skin',) or (only and part not in only):
            continue
        m = local(part, lo, hi)
        if m is None: continue
        pv, pf = m
        near = ((pv[pf].min(1) < hi) & (pv[pf].max(1) > lo)).all(1)
        if not near.any(): continue
        q = points(*K.compact(pv, pf[near]), step)
        q = q[tree.query(q, distance_upper_bound=REACH)[0] < REACH]  # what lies deeper than REACH has shallower points beside it
        if not len(q): continue
        d = np.zeros(len(mine))
        k = K.cKDTree(q).query(mine, distance_upper_bound=REACH)[0] < REACH
        d[k] = depth(pv, pf, mine[k])
        e = depth(v, f, q)
        a, b = d.max(initial=0), e.max(initial=0)
        if max(a, b) >= least:
            i = (mine[d.argmax()] if a >= b else q[e.argmax()]).round(0).astype(int).tolist()
            out.append((round(float(max(a, b)), 2), part, int((d > least).sum()), int((e > least).sum()), i, 'it lies in it' if a >= b else 'it holds it'))
    return sorted(out, reverse=True)
