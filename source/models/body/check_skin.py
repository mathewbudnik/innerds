"""Does the inside of the skin show through, and is there a hole in an ear?
The skin is a shell 2 mm thick; where its two faces cross, dark slivers show.
Looks at the finished model from 24 sides, in steps of 5 mm; what is met first must be the outer face.
The cartilage of each ear is looked at from eight sides: only the way into the canal may be open.

    tools/blender-run.sh -P models/body/check_skin.py
"""
import sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path[:0] = ['models/body']
from arrays import meshes, weld  # noqa: E402

shapes = {ob.name: weld(a, b)[:2] for ob, a, b in meshes('web/body/model.glb') if ob.name in ('skin', 'ears')}
v, f = shapes['skin']
skin, looks, bad = BVHTree.FromPolygons(v.tolist(), f.tolist()), 0, []
for a in np.radians(np.arange(0, 360, 15)):
    way, side = Vector((np.cos(a), np.sin(a), 0)), Vector((-np.sin(a), np.cos(a), 0))
    for z in np.arange(-.07, 1.64, .005):
        for t in np.arange(-.34, .341, .005):
            at, facing, *_ = skin.ray_cast(side * t - way * .6 + Vector((0, -.1, z)), way, 1.4)
            looks += at is not None
            if at is not None and facing.dot(way) > 0:
                bad.append(at)
print(f'SKIN {looks} looks, {len(bad)} meet the inside first', *{tuple(round(x, 2) for x in p) for p in bad[:200]})


def openings(tree, middle, way, step=.0004, half=.036):
    """What one can look through, in square millimetres; not the space around it."""
    way = np.array(way) / np.linalg.norm(way)
    a = np.cross(way, (0, 0, 1))
    a /= np.linalg.norm(a)
    b, at = np.cross(a, way), np.arange(-half, half, step)
    free = {(i, j) for i, p in enumerate(at) for j, q in enumerate(at) if tree.ray_cast(Vector(middle - way * .1 + a * p + b * q), Vector(way), .3)[0] is None}
    found = []
    while free:
        todo, size, inside = [free.pop()], 0, True
        while todo:
            i, j = todo.pop()
            size += 1
            inside &= 0 < i < len(at) - 1 and 0 < j < len(at) - 1
            for near in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if near in free:
                    free.remove(near)
                    todo.append(near)
        if inside and size > 1:
            found.append(round(size * step * step * 1e6, 1))
    return found


v, f = shapes['ears']
for side in (1, -1):
    own = f[(v[f].mean(1)[:, 0] * side) > 0]
    tree, middle = BVHTree.FromPolygons(v.tolist(), own.tolist()), v[np.unique(own)].mean(0)
    seen = [openings(tree, middle, (-side, y, z)) for y, z in ((0, 0), (.6, 0), (-.6, 0), (0, -.6), (0, .6), (0, 1.2), (.6, .6), (-.6, .6))]
    print('EAR', 'left' if side > 0 else 'right', 'openings from eight sides, in square mm:', seen)
    bad += [1] * any(len(x) > 1 for x in seen)
sys.exit(1 if bad else 0)
