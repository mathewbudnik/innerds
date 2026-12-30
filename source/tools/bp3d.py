"""The whole body the map is built on: BodyParts3D 4.0 (CC BY 4.0), 2,234 shapes of one man, all in one frame.

Frame: metres, Blender axes. +X is the body's own left, -Y is its front, +Z is up. The soles are at about z = -0.078 and
the top of the head at about z = 1.641. Shapes whose id ends in M are mirror images of the other side.

    import sys; sys.path.insert(0, f'{ROOT}/tools'); import bp3d
    bp3d.CATALOG                      every shape: id, name, bounds (mm), faces, in (the groups it belongs to)
    bp3d.find('left femur')           the shapes with exactly this name (case does not matter)
    bp3d.search(r'tibial (artery|vein)')   the shapes whose name matches a pattern
    v, f = bp3d.arrays(shapes)        their points (metres) and triangles, joined; 'FJ1557*' is the mirror image of FJ1557
    ob = bp3d.mesh_object('femur', shapes)   the same as a Blender object, in the current scene (Blender only)
"""
import json, os, re
import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/research/body/bp3d-notes'
CATALOG = json.load(open(f'{_HERE}/catalog.json'))
_INDEX = json.load(open(f'{_HERE}/packed/index.json'))
_V = np.load(f'{_HERE}/packed/verts.npy', mmap_mode='r')
_F = np.load(f'{_HERE}/packed/faces.npy', mmap_mode='r')


def find(name):
    return [e for e in CATALOG if e['name'].lower() == name.lower()]


def search(pattern):
    return [e for e in CATALOG if re.search(pattern, e['name'], re.I)]


def arrays(shapes):
    """Points in metres and triangles of some shapes (catalogue entries or ids), joined into one."""
    vs, fs, at = [], [], 0
    for e in shapes if isinstance(shapes, (list, tuple)) else [shapes]:
        sid = e if isinstance(e, str) else e['id']
        a, n, b, m = _INDEX[sid.rstrip('*')]
        vs.append(np.asarray(_V[a:a + n], dtype=np.float64) / 1000 * ((-1, 1, 1) if sid.endswith('*') else 1))
        fs.append(np.asarray(_F[b:b + m])[:, ::-1 if sid.endswith('*') else 1] + at)
        at += n
    return np.concatenate(vs), np.concatenate(fs)


def mesh_object(name, shapes, weld=2e-5):
    """A Blender object made of some shapes, with points that coincide joined up and shaded smooth."""
    import bpy, bmesh
    v, f = arrays(shapes)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set('co', v.astype(np.float32).ravel())
    me.loops.add(f.size)
    me.loops.foreach_set('vertex_index', f.astype(np.int32).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start', np.arange(0, f.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    if weld:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=weld)
        bm.to_mesh(me)
        bm.free()
    me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob
