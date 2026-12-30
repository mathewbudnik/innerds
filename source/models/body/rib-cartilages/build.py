"""The cartilages of ribs 8 to 12, which the source lacks: without them ribs 8 to 10 end in mid air and look like floating ribs.

    python3 models/body/rib-cartilages/build.py     writes rib-cartilages.glb and measure.json (Blender only writes the file)

Shape after Gray (1918, page 127): each of the three goes on with its rib for a short way, bends, climbs to the cartilage above
and ends in a point on its lower edge; broad at the rib, narrower toward the end. The tips of ribs 11 and 12 are short, pointed and
free. Every cartilage starts with the outline of the flat face in which its rib ends, as measured. Millimetres, the body's frame.
"""
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
try: import bpy
except ImportError: bpy = None
OUT = f'{HERE}/rib-cartilages.glb'

if bpy:
    bpy.ops.wm.read_factory_settings(use_empty=True); d = np.load(f'{HERE}/tmp/mesh.npz')
    me = bpy.data.meshes.new('rib-cartilages'); me.from_pydata((d['v'] / 1000).tolist(), [], d['f'].tolist()); assert not me.validate(); me.shade_smooth()
    ob = bpy.data.objects.new('rib-cartilages', me); ob['part'] = 'rib-cartilages'; ob['kind'] = 'cartilage'; bpy.context.scene.collection.objects.link(ob)
    bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_yup=True, export_extras=True, export_texcoords=False, export_normals=True, export_animations=False)
    sys.exit(0)

sys.path[:0] = [f'{ROOT}/tools', f'{ROOT}/models/body/nerves']
import bp3d, geom as G  # noqa: E402
unit = lambda x: np.asarray(x, float) / np.linalg.norm(x)
mesh = lambda name: (lambda v, f: (v * 1000, f))(*bp3d.arrays(bp3d.find(name)))


def cap(name, toward):
    """the flat face in which a rib ends: its middle, the way it faces, and the points of the rib within 2 mm of it"""
    v, f = mesh(name); d = unit(toward); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); a = np.linalg.norm(n, axis=1); u = n / a[:, None].clip(1e-9); c = v[f].mean(1)
    near = (np.linalg.norm(c - v[np.argmax(v @ d)], axis=1) < 24) & (u @ d > .72); best = (0, None)
    for i in np.flatnonzero(near):
        same = near & (u @ u[i] > .95) & (abs((c - c[i]) @ u[i]) < 1.2)
        if a[same].sum() > best[0]: best = a[same].sum(), same
    s = best[1]; k = np.average(c[s], axis=0, weights=a[s]); w = unit((u[s] * a[s, None]).sum(0))
    return k, w, v[(abs((v - k) @ w) < 2.2) & (np.linalg.norm(v - k, axis=1) < 14)]


def bar(line, high, thick, normal, start=None, sides=16, step=2.2, point=.35):
    """a rounded bar along a line: `high` across it in the chest wall, `thick` through the wall; it begins with the outline of `start`"""
    p = G.spline(np.array(line, float), .5); p = G.resample(G.soften(p, 5, 2), step); s = G.arc(p); u = s / s[-1]; t = G.tangent(p); at = np.linspace(0, 1, len(high))
    H, T = np.interp(u, at, high) / 2, np.interp(u, at, thick) / 2; N = np.stack([np.interp(u, np.linspace(0, 1, len(normal)), np.array(normal)[:, k]) for k in range(3)], 1)
    N -= (N * t).sum(1, keepdims=True) * t; N /= np.linalg.norm(N, axis=1, keepdims=True); W = np.cross(t, N); ph = np.arange(sides) * 2 * np.pi / sides; c, z = np.cos(ph), np.sin(ph)
    soft = lambda x: np.sign(x) * abs(x) ** .82                                                                      # between an ellipse and a rounded box
    ring = [soft(c)[:, None] * W[i] * H[i] + soft(z)[:, None] * N[i] * T[i] for i in range(len(p))]
    if start is not None:                                                                                              # the rib's own outline, eased into the bar over the first 12 mm
        q = start - p[0]; q -= (q @ t[0])[:, None] * t[0]; x, y = q @ W[0], q @ N[0]; a = np.arctan2(y, x); r = np.hypot(x, y)
        own = np.array([np.percentile(r[k], 92) if (k := abs((a - b + np.pi) % (2 * np.pi) - np.pi) < .3).sum() > 1 else np.nan for b in np.arctan2(soft(z) * T[0], soft(c) * H[0])])
        ok = np.isfinite(own); own = np.interp(np.arange(sides), np.flatnonzero(ok), own[ok], period=sides); own = (own + np.roll(own, 1) + np.roll(own, -1)) / 3
        for i in range(len(p)):
            k = np.clip(s[i] / 12, 0, 1); k = k * k * (3 - 2 * k); b = np.arctan2(soft(z) * T[0], soft(c) * H[0]); ring[i] = ring[i] * k + (1 - k) * (np.cos(b)[:, None] * W[i] + np.sin(b)[:, None] * N[i]) * own[:, None]
    end = [.9, .72, .45]                                                                                               # the last three rings close it like a fingertip
    for j, e in enumerate(end): ring[len(p) - 3 + j] = ring[len(p) - 3 + j] * e
    v = np.vstack([p[i] + ring[i] for i in range(len(p))] + [p[:1], p[-1:] + t[-1:] * point * H[-1]]); m, j = len(p), np.arange(sides); j1 = (j + 1) % sides
    f = [np.concatenate([np.stack([a + j, a + j1, a + sides + j1], 1), np.stack([a + j, a + sides + j1, a + sides + j], 1)]) for a in np.arange(m - 1) * sides]
    f = np.vstack(f + [np.stack([np.full(sides, m * sides), j1, j], 1), np.stack([np.full(sides, m * sides + 1), (m - 1) * sides + j, (m - 1) * sides + j1], 1)])
    if G.volume(v, f) < 0: f = f[:, ::-1]
    return v, f, p, s[-1]


# The way of each cartilage on the left, measured from the middle of its rib's end; the right side is its mirror image. The last point lies on the lower edge of the cartilage above.
WAY = {8: [(0, 0, 0), (-8.8, -7.8, -2.3), (-19, -18.6, -2.2), (-30, -30.2, 2.6), (-40.5, -38.4, 9.8), (-50.5, -43.6, 18), (-59, -46.2, 26)],
       9: [(0, 0, 0), (-5.8, -9.7, -4.1), (-12.5, -20.7, -5.6), (-19.5, -31.4, -3), (-26.5, -41.4, 3.4), (-32.7, -50.2, 12), (-37.4, -56.6, 21)],
       10: [(0, 0, 0), (-4.3, -7.7, -1.5), (-8.4, -16.8, -1.6), (-12.6, -26.2, 1.8), (-16.4, -35.2, 7.6), (-19.2, -43, 14.6)]}
HIGH = {8: [17.5, 17, 16, 14.5, 13, 10, 6], 9: [14.4, 14.2, 13.6, 12.5, 11, 9, 5.5], 10: [15.2, 14, 12.5, 11, 9, 5]}
THICK = {8: [7.8, 8.6, 8.8, 8.4, 7.8, 7, 5], 9: [8.4, 8.2, 7.8, 7.2, 6.6, 6, 4.4], 10: [7.1, 7.2, 6.8, 6.2, 5.6, 4]}
TIP = {11: (13, 7.4), 12: (9, 5.6)}  # length and height of the free tips

parts, report = [], {}
for side, x in (('Left', 1), ('Right', -1)):
    M = np.array([x, 1, 1.]); above = mesh(f'{side} seventh costal cartilage')[0]
    for n, name in ((8, 'eighth'), (9, 'ninth'), (10, 'tenth')):
        k, w, rim = cap(f'{side} {name} rib', M * (-.55, -.78, -.28)); line = k - w * .6 + np.array(WAY[n]) * M
        d = np.linalg.norm(above[:, None] - line[-1:], axis=2)[:, 0]; hit = above[d.argmin()]; line[-1] = hit + unit(hit - line[-2]) * 1.2; line[-2] += (line[-1] - (k + np.array(WAY[n][-1]) * M)) * .4   # the end goes a little into the edge above
        out = unit(np.cross(unit(np.linalg.svd(rim - rim.mean(0), full_matrices=False)[2][0]), w)); out *= np.sign(out @ (M * (.6, -.7, -.2)))
        v, f, p, long = bar(line, HIGH[n], THICK[n], [out, unit(M * (.75, -.65, -.12)), unit(M * (.5, -.85, -.15))], rim)
        parts.append((v, f)); above = v; report[f'{side} {n}'] = {'length_mm': round(long, 1), 'rib_end_mm': k.round(1).tolist(), 'joins_at_mm': hit.round(1).tolist(), 'way_from_planned_end_mm': round(float(d.min()), 1), 'volume_cm3': round(G.volume(v, f) / 1000, 2)}
    for n, name in ((11, 'eleventh'), (12, 'twelfth')):
        v, _ = mesh(f'{side} {name} rib'); tip = v[np.argmin(v[:, 1] + .6 * v[:, 2])]; near = v[np.linalg.norm(v - tip, axis=1) < 26]; w = np.linalg.svd(near - near.mean(0), full_matrices=False)[2][0]; w *= np.sign((tip - near.mean(0)) @ w)
        end = near[(near - tip) @ w > -4]; k = end.mean(0) - w * 1.5; long, high = TIP[n]; q = np.linalg.svd(end - end.mean(0), full_matrices=False)[2]; across = q[0] if abs(q[0] @ w) < .7 else q[1]; out = np.cross(across, w)
        v, f, p, l = bar([k, k + w * long * .5, k + w * long], [high, high * .8, high * .35], [high * .75, high * .6, high * .3], [out, out], sides=12, step=1.6); parts.append((v, f)); report[f'{side} {n}'] = {'length_mm': round(l, 1), 'rib_end_mm': k.round(1).tolist()}
at = 0; V, F = [], []
for v, f in parts: V.append(v); F.append(f + at); at += len(v)
V, F = np.vstack(V), np.vstack(F); np.savez(f'{HERE}/tmp/mesh.npz', v=V, f=F); json.dump({'made': report, 'triangles': len(F)}, open(f'{HERE}/tmp/made.json', 'w'), indent=1)
subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', f'{HERE}/build.py'], check=True, stdout=subprocess.DEVNULL); print(json.dumps(report), len(F), 'triangles')
