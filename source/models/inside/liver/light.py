"""Step 3 of the liver's page: models/body/build.py as it stands, with three things put in on the way that it has no switch for.

    tools/blender-run.sh -P models/inside/liver/light.py -- <the same words as for models/body/build.py>        (page.sh calls it)

1. Each piece is shaded by itself, so two pieces that meet at a cut came out differently bright there, and a step ran over the closed liver along the border.
   Here both sides get the same light along the border, and each finds back to its own over some 15 mm.
2. The thin sheets of the ligaments take no part in the shading: their feet stand in the liver, and what is dark there ran up into them in black wedges.
3. The lining of the gallbladder gets a picture of its relief, so that its ridges catch the light (bile.py draws it).
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHEETS = {'fold': (.93, .97), 'fold edge': (.95, 1.), 'shred': (.88, .95)}                        # their own shade, and the light left while everything lies together


def even(V, value, own, sheets, reach):
    """`value` with the same amount on both sides wherever two of the chosen parts (own: the part of each point, -1 for the rest) share a point; where one of
    them is in `sheets` it takes over what the other has. The change fades over `reach` metres."""
    at = np.flatnonzero(own >= 0)
    spot = np.unique(np.round(V[at], 5), axis=0, return_inverse=True)[1].ravel()
    many = np.zeros(spot.max() + 1, int)
    for p in np.unique(own[at]):
        many[np.unique(spot[own[at] == p])] += 1
    log = np.log(value.clip(.02))
    seam = many[spot] > 1
    leads = seam & ~np.isin(own[at], sheets)
    total = np.bincount(spot[leads], log[at[leads]], len(many)) / np.bincount(spot[leads], minlength=len(many)).clip(1)
    has = np.bincount(spot[leads], minlength=len(many)) > 0
    seam &= has[spot]
    out = log.copy()
    for p in np.unique(own[at]):
        mine, s = at[own[at] == p], at[seam & (own[at] == p)]
        if not len(s):
            continue
        change = total[spot[seam & (own[at] == p)]] - log[s]
        for part in np.array_split(mine, len(mine) // 400 + 1):
            d = np.linalg.norm(V[part][:, None] - V[s][None], axis=2)
            w = 1 / (d + 2e-5) ** 3
            out[part] = log[part] + (w * change).sum(1) / w.sum(1) * np.exp(-(d.min(1) / reach) ** 2)
    return np.exp(out), int(seam.sum())


def shaded(g):
    V, index, slices, ids, part_of, near, grey = (g[k] for k in ('V', 'index', 'slices', 'ids', 'part_of', 'near', 'grey'))
    kind = np.empty(len(V), object)
    for sid, s in index.items():
        kind[slices[sid][0]] = s['material']
    skin = np.isin(kind, ['liver skin', 'bare skin'])
    bare, seven = ids.index('bare-area'), ids.index('segment-7')
    grey, n = even(V, grey, np.where(skin & np.isin(part_of, [bare, seven]), part_of, -1), [bare], .02)
    light, m = even(V, grey * near, np.where(skin, part_of, -1), [bare], .015)
    near = np.where(skin, light / grey, near).clip(0, 1)
    for name, (own, left) in SHEETS.items():
        grey, near = np.where(kind == name, own, grey), np.where(kind == name, left, near)
    g['say']('light evened out at', n, 'and', m, 'points of the borders')
    g['paint'][:] = np.stack([grey ** .92, grey ** 1.06, grey ** 1.1, np.ones(len(V))], 1).clip(0, 1)
    g['near'] = near


def raised(g):
    import bpy
    m = bpy.data.materials['gall lining']
    nodes, links = m.node_tree.nodes, m.node_tree.links
    pic, bump = nodes.new('ShaderNodeTexImage'), nodes.new('ShaderNodeNormalMap')
    pic.image = bpy.data.images.load(f'{HERE}/tmp/lining-relief.png')
    pic.image.colorspace_settings.name = 'Non-Color'
    links.new(pic.outputs['Color'], bump.inputs['Color'])
    links.new(bump.outputs['Normal'], next(n for n in nodes if n.type == 'BSDF_PRINCIPLED').inputs['Normal'])


path = os.path.join(HERE, '../../body/build.py')
code = open(path).read()
for line, step in (("say('painted')\n", 'shaded'), ("say('objects made')\n", 'raised')):
    assert code.count(line) == 1, f'models/body/build.py has changed: {line!r}'
    code = code.replace(line, line + f'LIVER_{step}(globals())\n')
exec(compile(code, path, 'exec'), {**globals(), 'LIVER_shaded': shaded, 'LIVER_raised': raised})
