"""The kit's own last step (models/body/build.py), with two things added: where parts of this knee grow into one another, light is let in, and the synovial membrane is kept evenly lit (see below).
The kit works out how dark each point is while the parts lie together. A point just under the edge of a sheet gets no light at all, and pulls its
visible neighbors to black, so that every seam looks like a crack. In life there are no seams. Run by make.sh, in Blender, with the arguments of build.py."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
KIT = f'{HERE}/../../body/build.py'
source = open(KIT).read()
line = "    near = near[copy]\n"
assert source.count(line) == 1, 'the kit has changed: see where near is settled'
extra = '''
    from mathutils.kdtree import KDTree
    seams = read('seams', '<f4').reshape(-1, 3) / 1000
    tree = KDTree(len(seams))
    for i, p in enumerate(seams):
        tree.insert(p, i)
    tree.balance()
    gap = np.array([min(tree.find(p)[2] or 0, 1) for p in V]) * 1000
    ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    light = .80 * (1 - ease(gap, 2, 6))
    name = np.array(ids)[part_of]
    out = V * 1000 - [-76, -80, 0]
    out[:, 2] = 0
    facing = (N * out).sum(1) / np.linalg.norm(out, axis=1).clip(1)
    strap = np.isin(name, ['patella', 'patellar-ligament', 'quadriceps-tendon', 'patellar-retinacula'])
    light = np.where(strap, np.maximum(light, .92 * ease(facing, .0, .5)), light)      # one sheet of fibers in front
    light = np.where(name == 'synovial-membrane', .62, light)
    light = np.where(name == 'oblique-popliteal-ligament', .88, light)       # its upper end lies in the capsule, and must not look stained when shown alone
    light[np.isin(name, ['femoral-cartilage', 'patellar-cartilage'])] = 0
    near = np.maximum(near, light)
'''
grey = "grey = (.34 + .66 * shade)"
assert source.count(grey) == 1, 'the kit has changed: see where the shade is settled'
thin = '''shade = np.where(np.array(ids)[part_of] == 'synovial-membrane', .7 + .3 * shade, shade)      # a clear film: its dark inner face would show through the outer one in patches
'''
exec(compile(source.replace(line, line + extra).replace(grey, thin + grey), KIT, 'exec'), {'__name__': '__main__', '__file__': KIT})
