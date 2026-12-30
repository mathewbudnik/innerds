# bl_review.py: standard review renders and a measured report for whatever is in a .blend.
#
# Run it through the wrapper (background mode; the .blend is never saved or changed on disk):
#
#   tools/blender-run.sh <file.blend> --python tools/bl_review.py -- --out <dir>
#       [--views 8] [--res 768] [--engine cycles|eevee] [--samples 48] [--elev 20]
#       [--uv-checker] [--sections] [--section-x M] [--section-y M] [--section-z M]
#       [--exclude "Ground*,Backdrop*"] [--unit-scale 1.0] [--label "text"] [--cpu] [--report-only]
#
# What it writes into <dir>
#   beauty_azNNN.png   turntable, the scene's own materials, lights, world and colour management, seen through
#                      the review camera (50 mm) and rendered with the engine named by --engine, which need not be
#                      the engine saved in the file; the compositor is off.
#                      A neutral light rig is added only if the scene has no lights and no world light.
#   clay_azNNN.png     the same views, one grey material on everything, neutral rig, transparent film.
#   wire_azNNN.png     the same views, wireframe drawn over the clay, and the BACK of every face painted red.
#                      The lines are the TRIANGULATED mesh, as the renderer and glTF see it, not Edit Mode quads.
#                      Red means a flipped normal, or an open mesh seen from its inside.
#   uv_azNNN.png       (--uv-checker) Blender's colour grid mapped through each object's own UVs.
#                      An object with no UV map shows one flat colour.
#   ortho_top|front|side.png   orthographic clay views with a metric scale bar in a strip under the picture.
#   section_top|front|side.png   (--sections) the same views cut by a plane: everything in front of the plane is
#                      removed, what lies beyond is drawn in clay, and solids the plane passes through are filled red.
#                      section_top is a plan (cut at height Z, looking down), section_front is cut at Y, section_side
#                      at X. --sections cuts all three through the middle of the bounding box; --section-x/-y/-z
#                      (metres) place a cut, and given without --sections they render only those cuts.
#                      The red fill is "first surface seen is a back face", so it is right only for closed meshes
#                      with outward normals, and it fails where two parts touch on coincident faces.
#   report.json        every object: size in metres, triangles, materials, UVs, texel density, mesh defects,
#                      custom properties, hierarchy; every material (Principled values, Backface Culling) and
#                      texture (size, colour space, what it feeds, SOURCE.json licence); lights, world and colour
#                      management as saved (the beauty pass uses them); scale of each ortho view.
#                      "part" is the web kit's link between a model object and a part in manifest.json
#                      (web/kit/MANIFEST.md): the object's own custom property "part", or its nearest ancestor's.
#                      "inward_faces" is a ray test: from the middle of a face, along its normal, an odd number of
#                      hits on the object's own surface. On a closed mesh that finds flipped faces, and also faces
#                      buried inside the solid. On a mesh with open edges it means little ("closed_mesh": false;
#                      the totals keep those counts apart).
#
# Views: azimuth 0 is Blender's Front view (camera on -Y looking along +Y); 90 is the Right view (camera on +X).
# --exclude takes comma-separated name patterns (fnmatch), for ground planes and backdrops. Matching objects
# are rendered in the beauty pass only and are still listed in the report ("excluded": true), but they do
# not count towards framing, the bounding box or the totals.
# Instances (collection instances, geometry-nodes instances) are counted and framed. An object that is only ever
# instanced is listed with "instanced_only": true and checked like any other. Geometry made inside a node tree and
# then instanced has no object of its own: it is counted and framed but not checked ("checked": false).
# Curves, text, surfaces and metaballs are converted to meshes and checked like meshes.
# The mesh-defect counts are for a .blend. In a re-imported .glb the vertices are split at every hard edge and UV
# seam, so those edges count as boundaries and such meshes read as open (see the playbook); sizes, triangles, parts
# and textures still hold.
# Cycles renders on the GPU when there is one, with CYCLES_CONCURRENT_STATES_FACTOR=0.125 unless the caller set
# that variable (it keeps the GPU memory Cycles reserves small). If a GPU render still fails (seen here: Metal
# "Insufficient Memory" while other Blender jobs held the GPU) the script carries on with the CPU; --cpu uses
# the CPU from the start.
# report.json is written before the first render and again at the end, so a failed render does not lose it.
# Tested with Blender 5.3.0 on macOS (Metal). See research/playbooks/review-and-audit.md.
import bpy, sys, os, json, math, time, fnmatch, argparse, datetime
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

GEOM_TYPES = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
VIEW_NAMES_8 = ['front', 'front-right', 'right', 'back-right', 'back', 'back-left', 'left', 'front-left']
DEFAULT_NAME = ('Cube', 'Sphere', 'Icosphere', 'Cylinder', 'Cone', 'Torus', 'Plane', 'Circle', 'Grid', 'Suzanne',
                'Mesh', 'Object', 'Empty', 'Curve', 'BezierCurve', 'NurbsCurve', 'Text', 'Mball', 'Material')
STRIP_BG = (0.07, 0.07, 0.08, 1.0)


def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser(prog='bl_review.py')
    p.add_argument('--out', required=True)
    p.add_argument('--views', type=int, default=8)
    p.add_argument('--res', type=int, default=768)
    p.add_argument('--engine', choices=['cycles', 'eevee'], default='cycles')
    p.add_argument('--samples', type=int, default=48)
    p.add_argument('--elev', type=float, default=20.0, help='turntable camera elevation in degrees')
    p.add_argument('--uv-checker', action='store_true')
    p.add_argument('--sections', action='store_true')
    for ax in 'xyz':
        p.add_argument(f'--section-{ax}', type=float, default=None, help=f'place the cut plane at {ax.upper()} = this many metres')
    p.add_argument('--exclude', default='', help='comma-separated object name patterns left out of framing and totals')
    p.add_argument('--unit-scale', type=float, default=None, help='metres per Blender unit (default: the scene unit scale)')
    p.add_argument('--label', default='', help='one line saying what this review is of; shown at the top of the contact sheet')
    p.add_argument('--cpu', action='store_true', help='Cycles on the CPU (slower, but does not compete for GPU memory)')
    p.add_argument('--report-only', action='store_true')
    return p.parse_args(argv)


def rnd(x, n=5):
    """Round to n significant digits so the JSON stays readable."""
    if hasattr(x, '__len__'):                     # list, tuple, numpy array, mathutils Vector
        return [rnd(v, n) for v in x]
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, n - 1 - int(math.floor(math.log10(abs(x)))))


def jsonable(v):
    if hasattr(v, 'to_dict'):
        return v.to_dict()
    if hasattr(v, 'to_list'):
        return v.to_list()
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


# ---------------------------------------------------------------- what is in the scene

def render_visible_objects(scene, view_layer):
    """Objects that will be rendered: in a collection that is neither excluded nor render-disabled."""
    names = set()

    def walk(lc):
        if lc.exclude or lc.collection.hide_render:
            return
        names.update(o.name for o in lc.collection.objects)
        for child in lc.children:
            walk(child)

    walk(view_layer.layer_collection)
    return [o for o in scene.objects if o.name in names and not o.hide_render]


def world_light_level(world):
    """Rough brightness of the world lighting: strength x brightest colour channel. 0 when there is none."""
    if world is None:
        return 0.0
    nt = world.node_tree
    if nt is None:
        return max(world.color)
    out = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputWorld' and n.is_active_output), None)
    if out is None or not out.inputs['Surface'].is_linked:
        return 0.0
    node = out.inputs['Surface'].links[0].from_node
    if node.bl_idname not in ('ShaderNodeBackground', 'ShaderNodeEmission'):
        return 1.0  # a mix of shaders: assume it lights the scene
    strength = 1.0 if node.inputs['Strength'].is_linked else node.inputs['Strength'].default_value
    colour = 1.0 if node.inputs['Color'].is_linked else max(node.inputs['Color'].default_value[:3])
    return float(strength * colour)


def image_nodes(node_tree, seen=None):
    """Every Image Texture node in a node tree, including inside groups."""
    seen = seen if seen is not None else set()
    if node_tree is None or node_tree.name_full in seen:
        return
    seen.add(node_tree.name_full)
    for n in node_tree.nodes:
        if n.bl_idname == 'ShaderNodeTexImage' and n.image is not None:
            yield n
        elif n.bl_idname == 'ShaderNodeGroup' and n.node_tree is not None:
            yield from image_nodes(n.node_tree, seen)


def describe_image_node(n):
    img = n.image
    path = bpy.path.abspath(img.filepath, library=img.library) if img.filepath else ''
    packed = img.packed_file is not None
    on_disk = bool(path) and os.path.isfile(path)
    d = {
        'image': img.name, 'size_px': list(img.size), 'source': img.source,
        'colorspace': img.colorspace_settings.name, 'packed': packed, 'filepath': path,
        'missing': img.source == 'FILE' and not packed and not on_disk,
        'feeds': [f'{l.to_node.name}.{l.to_socket.name}' for o in n.outputs for l in o.links][:4],
        'coords': 'UV', 'mapping_scale': [1.0, 1.0],
    }
    vec = n.inputs['Vector']
    if vec.is_linked:
        src, sock = vec.links[0].from_node, vec.links[0].from_socket
        if src.bl_idname == 'ShaderNodeMapping':
            s = src.inputs['Scale'].default_value
            d['mapping_scale'] = [1.0 / s[0], 1.0 / s[1]] if src.vector_type == 'TEXTURE' else [s[0], s[1]]
            if src.inputs['Vector'].is_linked:
                l = src.inputs['Vector'].links[0]
                src, sock = l.from_node, l.from_socket
            else:
                sock = None
        if sock is not None:
            if src.bl_idname == 'ShaderNodeUVMap':
                d['coords'] = 'UV'
            elif src.bl_idname == 'ShaderNodeTexCoord':
                d['coords'] = sock.name
            else:
                d['coords'] = src.bl_idname
    src_json = os.path.join(os.path.dirname(path), 'SOURCE.json') if path else ''
    d['source_json'] = src_json if src_json and os.path.isfile(src_json) else None
    if d['source_json']:
        try:
            with open(src_json, encoding='utf-8') as f:
                sj = json.load(f)
            d['licence'], d['credit_line'] = sj.get('licence'), sj.get('credit_line')
        except (OSError, ValueError):
            d['source_json_unreadable'] = True
    return d


def describe_material(mat):
    d = {'name': mat.name, 'users': mat.users, 'backface_culling': mat.use_backface_culling, 'textures': [], 'principled': None}
    nt = mat.node_tree
    if nt is None:
        return d
    d['textures'] = [describe_image_node(n) for n in image_nodes(nt)]
    bsdf = next((n for n in nt.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)
    if bsdf is not None:
        vals = {}
        for name in ('Base Color', 'Metallic', 'Roughness', 'Alpha', 'Transmission Weight', 'Emission Strength'):
            sock = bsdf.inputs.get(name)
            if sock is None:
                continue
            if sock.is_linked:
                vals[name] = 'linked:' + sock.links[0].from_node.name
            else:
                v = sock.default_value
                vals[name] = rnd(list(v)[:3], 4) if hasattr(v, '__len__') else rnd(v, 4)
        d['principled'] = vals
        # the image that reaches Base Color (walk upstream a few nodes); texel density is quoted for it
        frontier, hops = [bsdf.inputs['Base Color']], 0
        while frontier and hops < 6 and 'base_color_image' not in d:
            nxt = []
            for sock in frontier:
                for l in sock.links:
                    if l.from_node.bl_idname == 'ShaderNodeTexImage' and l.from_node.image is not None:
                        d['base_color_image'] = l.from_node.image.name
                    nxt.extend(i for i in l.from_node.inputs if i.is_linked)
            frontier, hops = nxt, hops + 1
    return d


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    cw = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cw, q * cw[-1])])


def mesh_report(obj, ev, me, unit):
    """Numbers for one object from its evaluated mesh (modifiers applied as in the viewport)."""
    d = {}
    nv, ne, nl, npoly = len(me.vertices), len(me.edges), len(me.loops), len(me.polygons)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3).astype(np.float64)
    M = np.array(ev.matrix_world)
    world = (co @ M[:3, :3].T + M[:3, 3]) * unit                      # metres
    d['bbox_min_m'], d['bbox_max_m'] = rnd(world.min(axis=0)), rnd(world.max(axis=0))
    d['dimensions_m'] = rnd(world.max(axis=0) - world.min(axis=0))
    me.calc_loop_triangles()
    ntri = len(me.loop_triangles)
    ptot = np.empty(npoly, np.int32)
    me.polygons.foreach_get('loop_total', ptot)
    d.update(vertices=nv, faces=npoly, triangles=ntri, ngons=int((ptot > 4).sum()))

    # edges, by how many faces use them (the four cases of Blender's Select Non Manifold)
    lv = np.empty(nl, np.int32)
    le = np.empty(nl, np.int32)
    me.loops.foreach_get('vertex_index', lv)
    me.loops.foreach_get('edge_index', le)
    evs = np.empty(ne * 2, np.int32)
    me.edges.foreach_get('vertices', evs)
    evs = evs.reshape(-1, 2)
    uses = np.bincount(le, minlength=ne)
    direction = np.bincount(le, weights=np.where(lv == evs[le, 0], 1, -1), minlength=ne)
    nm = {'wire': int((uses == 0).sum()), 'boundary': int((uses == 1).sum()),
          'multi_face': int((uses > 2).sum()), 'non_contiguous': int(((uses == 2) & (direction != 0)).sum())}
    d['non_manifold_edges'] = sum(nm.values())
    d['non_manifold_detail'] = nm
    d['closed_mesh'] = nm['wire'] == nm['boundary'] == nm['multi_face'] == 0

    # faces whose normal points inward: a ray from the face centre along its normal hits the
    # object's own surface an odd number of times (it is inside a closed shell looking out).
    inward = degenerate = 0
    if npoly:
        pn = np.empty(npoly * 3, np.float32)
        pc = np.empty(npoly * 3, np.float32)
        me.polygons.foreach_get('normal', pn)
        me.polygons.foreach_get('center', pc)
        pn, pc = pn.reshape(-1, 3), pc.reshape(-1, 3)
        eps = max(float(np.ptp(co, axis=0).max()), 1e-9) * 1e-5
        tri_v = np.empty(ntri * 3, np.int32)
        me.loop_triangles.foreach_get('vertices', tri_v)
        bvh = BVHTree.FromPolygons(co.tolist(), tri_v.reshape(-1, 3).tolist())
        for i in range(npoly):
            n = Vector(pn[i])
            if n.length_squared < 0.25:
                degenerate += 1
                continue
            p, hits = Vector(pc[i]) + n * eps, 0
            while hits < 64:
                loc = bvh.ray_cast(p, n)[0]
                if loc is None:
                    break
                hits += 1
                p = loc + n * eps
            inward += hits & 1
    d['inward_faces'], d['degenerate_faces'] = inward, degenerate

    # UVs: how many times the 0-1 square repeats per metre of surface, and how uneven that is
    d['uv_maps'] = [l.name for l in me.uv_layers]
    d['has_uv'] = bool(me.uv_layers)
    d['uv'] = None
    if me.uv_layers and ntri:
        layer = next((l for l in me.uv_layers if l.active_render), me.uv_layers[0])
        uv = np.empty(nl * 2, np.float32)
        layer.uv.foreach_get('vector', uv)
        uv = uv.reshape(-1, 2).astype(np.float64)
        tl = np.empty(ntri * 3, np.int32)
        tm = np.empty(ntri, np.int32)
        me.loop_triangles.foreach_get('loops', tl)
        me.loop_triangles.foreach_get('material_index', tm)
        tl = tl.reshape(-1, 3)
        p0, p1, p2 = (world[lv[tl[:, k]]] for k in range(3))
        a3 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)          # m2
        u0, u1, u2 = (uv[tl[:, k]] for k in range(3))
        e1, e2 = u1 - u0, u2 - u0
        signed = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        a2 = np.abs(signed)
        ok = (a3 > 0) & (a2 > 1e-14)
        u = {'layer': layer.name, 'uv_min': rnd(uv.min(axis=0)), 'uv_max': rnd(uv.max(axis=0)),
             'zero_area_uv_triangles': int(((a3 > 0) & ~ok).sum()), 'flipped_uv_triangles': int((signed[ok] < 0).sum())}
        if ok.any():
            per_m = math.sqrt(a2[ok].sum() / a3[ok].sum())
            dens = np.sqrt(a2[ok] / a3[ok])
            lo, hi = weighted_quantile(dens, a3[ok], 0.05), weighted_quantile(dens, a3[ok], 0.95)
            u.update(uv_repeats_per_m=rnd(per_m), metres_per_uv_repeat=rnd(1.0 / per_m),
                     stretch_p95_over_p05=rnd(hi / lo if lo > 0 else float('inf'), 3))
            nslots = int(tm.max()) + 1
            s2 = np.bincount(tm[ok], weights=a2[ok], minlength=nslots)
            s3 = np.bincount(tm[ok], weights=a3[ok], minlength=nslots)
            u['repeats_per_m_by_slot'] = [rnd(math.sqrt(a / b)) if b > 0 else None for a, b in zip(s2, s3)]
        d['uv'] = u
    return d


def object_report(obj, dg, unit):
    d = {
        'name': obj.name, 'type': obj.type, 'data': obj.data.name if obj.data else None,
        'parent': obj.parent.name if obj.parent else None,
        'children': [c.name for c in obj.children],
        'collections': [c.name for c in obj.users_collection],
        'scale': rnd(obj.scale, 4), 'negative_scale': obj.matrix_world.determinant() < 0,
        'modifiers': [f'{m.type}:{m.name}' for m in obj.modifiers],
        'materials': [s.material.name if s.material else None for s in obj.material_slots],
        'custom_properties': {k: jsonable(obj[k]) for k in obj.keys()},
    }
    d['no_material'] = not any(d['materials'])
    d['modifier_viewport_render_mismatch'] = [
        m.name for m in obj.modifiers
        if m.show_viewport != m.show_render or getattr(m, 'levels', 0) != getattr(m, 'render_levels', getattr(m, 'levels', 0))]
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    if me is None or len(me.vertices) == 0:
        d['empty_geometry'] = True
    else:
        d.update(mesh_report(obj, ev, me, unit))
    ev.to_mesh_clear()
    return d


def instance_report(dg, unit, patterns):
    """Instances made by collection instancing or geometry nodes: per instancer and object, how many and how
    many triangles they add; their bounds in metres; and the names of the objects being instanced."""
    groups, lo, hi = {}, None, None
    for inst in dg.object_instances:          # an iterator: nothing from it may be kept past this loop
        ob = inst.object
        if not inst.is_instance or ob.type not in GEOM_TYPES:
            continue
        parent = inst.parent.name
        if any(fnmatch.fnmatchcase(parent, p) for p in patterns):
            continue
        if ob.name == parent and inst.parent.type != 'MESH':
            continue          # a curve, text, surface or metaball: Blender lists its own geometry as an instance
        M = np.array(inst.matrix_world)
        corners = (np.array([c[:] for c in ob.bound_box]) @ M[:3, :3].T + M[:3, 3]) * unit
        lo = corners.min(axis=0) if lo is None else np.minimum(lo, corners.min(axis=0))
        hi = corners.max(axis=0) if hi is None else np.maximum(hi, corners.max(axis=0))
        g = groups.setdefault((parent, ob.name), {'instancer': parent, 'object': ob.name, 'count': 0, 'triangles': 0,
                                                  'checked': ob.name != parent})   # same name: made inside the node tree
        g['count'] += 1
        if ob.type == 'MESH':
            g['triangles'] += len(ob.data.loops) - 2 * len(ob.data.polygons)
    return list(groups.values()), lo, hi


def part_of(name):
    """The web kit's part id for an object: its own custom property "part", or the nearest ancestor's."""
    ob = bpy.data.objects.get(name)
    while ob is not None:
        if 'part' in ob.keys():
            return str(ob['part'])
        ob = ob.parent
    return None


def collection_tree(coll):
    return {'name': coll.name, 'objects': [o.name for o in coll.objects],
            'children': [collection_tree(c) for c in coll.children]}


def build_report(scene, view_layer, args, unit):
    dg = bpy.context.evaluated_depsgraph_get()
    visible = render_visible_objects(scene, view_layer)
    patterns = [p.strip() for p in args.exclude.split(',') if p.strip()]
    objects, warnings = [], []
    for obj in sorted(visible, key=lambda o: o.name):
        if obj.type not in GEOM_TYPES:
            continue
        d = object_report(obj, dg, unit)
        d['excluded'] = any(fnmatch.fnmatchcase(obj.name, p) for p in patterns)
        if not obj.visible_get():
            warnings.append(f'{obj.name}: rendered but hidden in the viewport; its numbers may miss its modifiers')
        objects.append(d)
    instances, ilo, ihi = instance_report(dg, unit, patterns)
    listed = {o['name'] for o in objects}
    for name in sorted({g['object'] for g in instances} - listed):
        src = bpy.data.objects.get(name)
        if src is None:                        # geometry made inside a node tree has no object of its own
            continue
        d = object_report(src, dg, unit)
        d['excluded'], d['instanced_only'] = False, True
        objects.append(d)
        visible.append(src)
    boxes = [(o['bbox_min_m'], o['bbox_max_m']) for o in objects
             if not o['excluded'] and not o.get('instanced_only') and 'bbox_min_m' in o]
    if ilo is not None:
        boxes.append((ilo, ihi))
    if not boxes:
        raise SystemExit('bl_review: nothing to frame (no render-visible geometry left after --exclude)')
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    everything = boxes + [(o['bbox_min_m'], o['bbox_max_m']) for o in objects if o['excluded'] and 'bbox_min_m' in o]
    all_lo = np.min([b[0] for b in everything], axis=0)
    all_hi = np.max([b[1] for b in everything], axis=0)

    used = {}
    for obj in visible:
        for s in getattr(obj, 'material_slots', []):
            if s.material is not None:
                used[s.material.name] = s.material
    materials = [describe_material(m) for _, m in sorted(used.items())]
    by_name = {m['name']: m for m in materials}

    # texel density: UV repeats per metre x texture size, for the image that reaches Base Color
    for o in objects:
        td = []
        slots = (o.get('uv') or {}).get('repeats_per_m_by_slot') or []
        for i, mname in enumerate(o['materials']):
            m = by_name.get(mname)
            if m is None or i >= len(slots) or slots[i] is None:
                continue
            tex = [t for t in m['textures'] if t['coords'] == 'UV' and min(t['size_px']) > 0]
            main = next((t for t in tex if t['image'] == m.get('base_color_image')), None) \
                or max(tex, key=lambda t: t['size_px'][0] * t['size_px'][1], default=None)
            if main is None:
                continue
            scale = math.sqrt(abs(main['mapping_scale'][0] * main['mapping_scale'][1]))
            td.append({'material': mname, 'image': main['image'],
                       'px_per_m': rnd(slots[i] * scale * math.sqrt(main['size_px'][0] * main['size_px'][1]), 4)})
        o['texel_density'] = td

    lights = [o for o in visible if o.type == 'LIGHT']
    wl = world_light_level(scene.world)
    vs = scene.view_settings
    lighting = {'scene_lights': [o.name for o in lights],
                'lights': [{'name': o.name, 'type': o.data.type, 'energy': rnd(o.data.energy),      # W, or W/m2 for a sun
                            'color': rnd(o.data.color[:], 3)} for o in lights],
                'world': scene.world.name if scene.world else None,
                'world_light_level': rnd(wl, 3), 'neutral_rig_added_to_beauty': not lights and wl < 0.1,
                'colour_management_as_saved': {'display_device': scene.display_settings.display_device,
                                               'view_transform': vs.view_transform, 'look': vs.look,
                                               'exposure': rnd(vs.exposure), 'gamma': rnd(vs.gamma)}}

    counted = [o for o in objects if not o['excluded']]
    placed = [o for o in counted if not o.get('instanced_only')]        # drawn where they stand
    parts = {}
    for o in objects:
        o['part'] = part_of(o['name'])
    for g in instances:
        g['part'] = part_of(g['instancer']) or part_of(g['object'])
    for name, part in [(o['name'], o['part']) for o in placed] + [(g['instancer'], g['part']) for g in instances]:
        if part is not None and name not in parts.setdefault(part, []):
            parts[part].append(name)
    names = [o.name for o in scene.objects]
    naming = {
        'default_names': sorted(n for n in names if n.split('.')[0] in DEFAULT_NAME),
        'numeric_suffix_names': sorted(n for n in names if len(n) > 4 and n[-4] == '.' and n[-3:].isdigit()),
        'non_ascii_or_space_names': sorted(n for n in names if not n.isascii() or ' ' in n),
    }
    all_tex = [t for m in materials for t in m['textures']]
    totals = {
        'objects': len(placed), 'excluded_objects': [o['name'] for o in objects if o['excluded']],
        'triangles': sum(o.get('triangles', 0) for o in placed),
        'vertices': sum(o.get('vertices', 0) for o in placed),
        'ngons': sum(o.get('ngons', 0) for o in counted),
        'objects_without_part': sorted({o['name'] for o in placed if o['part'] is None}
                                       | {g['instancer'] for g in instances if g['part'] is None}),
        'instances': sum(g['count'] for g in instances),
        'instanced_triangles': sum(g['triangles'] for g in instances),
        'materials': len(materials), 'textures': len({t['image'] for t in all_tex}),
        'largest_texture_px': max((t['size_px'] for t in all_tex), key=lambda s: s[0] * s[1], default=None),
        'objects_without_material': [o['name'] for o in counted if o['no_material'] and not o.get('empty_geometry')],
        'objects_without_uv': [o['name'] for o in counted if o.get('has_uv') is False],
        'non_manifold_edges': sum(o.get('non_manifold_edges', 0) for o in counted),
        'objects_with_non_manifold_edges': [o['name'] for o in counted if o.get('non_manifold_edges')],
        'inward_faces': sum(o.get('inward_faces', 0) for o in counted if o.get('closed_mesh')),
        'objects_with_inward_faces': [o['name'] for o in counted if o.get('inward_faces') and o.get('closed_mesh')],
        'inward_faces_on_open_meshes': sum(o.get('inward_faces', 0) for o in counted if not o.get('closed_mesh')),
        'open_meshes_with_inward_faces': [o['name'] for o in counted if o.get('inward_faces') and not o.get('closed_mesh')],
        'missing_textures': sorted({t['image'] for t in all_tex if t['missing']}),
        'textures_without_source_json': sorted({t['image'] for t in all_tex
                                                if t['source'] == 'FILE' and t['filepath'] and not t['source_json']}),
        'textures_with_no_file_path': sorted({t['image'] for t in all_tex if t['source'] == 'FILE' and not t['filepath']}),
    }
    for o in counted:
        if o['negative_scale']:
            warnings.append(f"{o['name']}: negative scale (a mirrored object: check its facing and normal maps after export)")
        if o['modifier_viewport_render_mismatch']:
            warnings.append(f"{o['name']}: modifiers differ between viewport and render: "
                            f"{o['modifier_viewport_render_mismatch']} (counts here are viewport level)")
        if o.get('empty_geometry') and o['name'] not in {g['instancer'] for g in instances}:
            warnings.append(f"{o['name']}: no geometry")
    for g in instances:
        if not g['checked'] and not any(w.startswith(g['instancer'] + ': instances geometry') for w in warnings):
            warnings.append(f"{g['instancer']}: instances geometry made inside its node tree; it is counted but not checked")
    if scene.unit_settings.system == 'NONE':
        warnings.append('scene unit system is None: lengths are assumed to be metres x unit scale')

    return {
        'tool': 'bl_review.py', 'label': args.label, 'blend_file': bpy.data.filepath, 'blender': bpy.app.version_string,
        'written': datetime.datetime.now().isoformat(timespec='seconds'),
        'scene': scene.name, 'view_layer': view_layer.name, 'scene_engine_as_saved': scene.render.engine,
        'units': {'system': scene.unit_settings.system, 'scene_unit_scale': scene.unit_settings.scale_length,
                  'metres_per_blender_unit_used': unit},
        'bbox_m': {'min': rnd(lo), 'max': rnd(hi), 'size': rnd(hi - lo), 'center': rnd((lo + hi) / 2)},
        'bbox_all_m': {'min': rnd(all_lo), 'max': rnd(all_hi)},
        'totals': totals, 'lighting': lighting, 'naming': naming, 'warnings': warnings,
        'collections': collection_tree(scene.collection),
        'parts': parts, 'objects': objects, 'instances': instances, 'materials': materials, 'renders': {},
    }


# ---------------------------------------------------------------- rendering

def new_material(name):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:      # Blender 4.x; in 5.x a new material already has a node tree
        m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, m.node_tree


def clay_nodes(nt):
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.6, 0.6, 0.6, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.8
    return out, bsdf


def clay_red_backs(nt):
    """Clay on the front of a face, flat red on its back. Returns the output node and the mixed shader socket."""
    out, bsdf = clay_nodes(nt)
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    red = nt.nodes.new('ShaderNodeEmission')
    red.inputs['Color'].default_value = (0.78, 0.2, 0.1, 1.0)
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(geo.outputs['Backfacing'], mix.inputs[0])
    nt.links.new(bsdf.outputs[0], mix.inputs[1])
    nt.links.new(red.outputs[0], mix.inputs[2])
    return out, mix.outputs[0]


def make_override_materials(res):
    clay, nt = new_material('__review_clay')
    out, bsdf = clay_nodes(nt)
    nt.links.new(bsdf.outputs[0], out.inputs['Surface'])

    wire, nt = new_material('__review_wire')
    out, surface = clay_red_backs(nt)
    w = nt.nodes.new('ShaderNodeWireframe')
    w.use_pixel_size = True
    w.inputs['Size'].default_value = max(1.0, res / 640)
    line = nt.nodes.new('ShaderNodeEmission')
    line.inputs['Color'].default_value = (0.0, 0.03, 0.12, 1.0)
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(w.outputs['Factor'], mix.inputs[0])
    nt.links.new(surface, mix.inputs[1])
    nt.links.new(line.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])

    uvm, nt = new_material('__review_uv')
    out, bsdf = clay_nodes(nt)
    grid = bpy.data.images.new('__review_uvgrid', 1024, 1024)
    grid.generated_type = 'COLOR_GRID'
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = grid
    nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bsdf.outputs[0], out.inputs['Surface'])

    sec, nt = new_material('__review_section')         # a surface seen from behind is where the plane cut a solid
    out, surface = clay_red_backs(nt)
    nt.links.new(surface, out.inputs['Surface'])
    return {'clay': clay, 'wire': wire, 'uv': uvm, 'section': sec}


def setup_engine(scene, args):
    r = scene.render
    r.resolution_x = r.resolution_y = args.res
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.use_border = False
    r.use_compositing = r.use_sequencer = False
    r.use_stamp = False
    r.use_file_extension = r.use_overwrite = True
    ims = r.image_settings
    if hasattr(ims, 'media_type'):
        ims.media_type = 'IMAGE'
    ims.file_format, ims.color_mode, ims.color_depth = 'PNG', 'RGBA', '8'
    device = 'n/a'
    if args.engine == 'eevee':
        r.engine = 'BLENDER_EEVEE'
        scene.eevee.taa_render_samples = args.samples
    else:
        r.engine = 'CYCLES'
        r.use_persistent_data = True
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        device = 'CPU'
        scene.cycles.device = 'CPU'
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for kind in () if args.cpu else ('METAL', 'OPTIX', 'CUDA', 'HIP', 'ONEAPI'):     # --factory-startup leaves the GPU off
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type != 'CPU']
            if gpus:
                for d in prefs.devices:
                    d.use = d.type != 'CPU'
                scene.cycles.device = 'GPU'
                device = f'{kind}: {gpus[0].name}'
                # Cycles sizes its GPU path-state memory from the free memory it finds (5.3 GB here for a 326-triangle
                # scene), so a second render on the same machine can fail. This variable scales it down (to 680 MB here).
                # It is read from the Cycles source, not the manual: research/playbooks/blender-headless.md, section 5.2.
                os.environ.setdefault('CYCLES_CONCURRENT_STATES_FACTOR', '0.125')
                break
    return device


def make_rig(scene):
    """Review camera with two suns parented to it, so every view is lit the same way, and a grey world."""
    cam = bpy.data.objects.new('__review_cam', bpy.data.cameras.new('__review_cam'))
    scene.collection.objects.link(cam)
    scene.camera = cam
    suns = []
    for name, energy, direction, shadow in (('key', 1.3, (-0.55, 0.65, 0.75), True), ('fill', 0.45, (0.8, 0.1, 0.5), False)):
        light = bpy.data.lights.new('__review_' + name, 'SUN')
        light.energy, light.angle, light.use_shadow = energy, math.radians(15), shadow
        sun = bpy.data.objects.new('__review_' + name, light)
        scene.collection.objects.link(sun)
        sun.parent = cam
        sun.rotation_mode = 'QUATERNION'
        sun.rotation_quaternion = Vector(direction).to_track_quat('Z', 'Y')   # in camera space: +X right, +Y up, +Z back
        sun.hide_render = True
        suns.append(sun)
    world = bpy.data.worlds.new('__review_world')
    if world.node_tree is None:
        world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.bl_idname == 'ShaderNodeBackground')
    bg.inputs['Color'].default_value = (0.5, 0.5, 0.5, 1.0)
    bg.inputs['Strength'].default_value = 0.6
    return cam, suns, world


def aim_turntable(cam, centre, radius, far, azimuth, elev):
    cd = cam.data
    cd.type, cd.lens, cd.sensor_width, cd.sensor_fit = 'PERSP', 50.0, 36.0, 'AUTO'
    dist = radius / math.sin(math.atan(18.0 / 50.0)) * 1.05
    a, e = math.radians(azimuth), math.radians(elev)
    cam.location = centre + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = (centre - cam.location).to_track_quat('-Z', 'Y')
    cd.clip_start, cd.clip_end = max(dist - radius * 1.5, dist * 0.01), dist + far


ORTHO = {   # view: (euler rotation, axis the camera sits on, sign, right axis, up axis, label)
    'top': ((0, 0, 0), 2, 1, 0, 1, 'TOP, looking down'),
    'front': ((math.pi / 2, 0, 0), 1, -1, 0, 2, 'FRONT, looking along +Y'),
    'side': ((math.pi / 2, 0, math.pi / 2), 0, 1, 1, 2, 'RIGHT SIDE, looking along -X'),
}


def aim_ortho(cam, view, lo, hi, far, cut=None):
    """lo/hi in Blender units. Returns ortho scale. cut: coordinate of a section plane on the view axis."""
    rot, axis, sign, iu, iv, _ = ORTHO[view]
    centre, size = (lo + hi) / 2, hi - lo
    cd = cam.data
    cd.type = 'ORTHO'
    cd.ortho_scale = max(size[iu], size[iv]) * 1.10
    back = size[axis] / 2 + far
    loc = centre.copy()
    loc[axis] += sign * back
    cam.location = loc
    cam.rotation_mode = 'XYZ'
    cam.rotation_euler = rot
    cd.clip_start = far * 0.001 if cut is None else back - sign * (cut - centre[axis])
    cd.clip_end = back * 2 + far
    return cd.ortho_scale


def nice_length(target):
    """Largest of 1, 2, 5 x 10^k that is not longer than target."""
    k = math.floor(math.log10(target))
    for m in (5, 2, 1):
        if m * 10 ** k <= target:
            return m * 10 ** k
    return 10 ** k


def fmt_length(m):
    for factor, unit in ((1e3, 'km'), (1, 'm'), (1e-2, 'cm'), (1e-3, 'mm'), (1e-6, 'µm'), (1e-9, 'nm')):
        if m >= factor * 0.999:
            return f'{m / factor:g} {unit}'
    return f'{m:g} m'


def add_scale_bar(path, px_per_m, captions):
    """Append a strip under the picture with a metric scale bar and a caption. The picture itself is untouched.
    captions: longest first; the first that fits beside the bar is used, the last one shrunk if none does."""
    import blf, imbuf
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    strip = max(48, h // 12)
    out = np.empty((h + strip, w, 4), np.float32)
    out[strip:] = px.reshape(h, w, 4)            # image rows run bottom to top
    out[:strip] = STRIP_BG
    bar_m = nice_length(0.3 * w / px_per_m)
    bar_px, x0, y0, th = bar_m * px_per_m, strip // 4, int(strip * 0.58), max(4, strip // 8)
    for i in range(5):                            # five alternating segments
        a, b = int(round(x0 + bar_px * i / 5)), int(round(x0 + bar_px * (i + 1) / 5))
        out[y0:y0 + th, a:b] = (1, 1, 1, 1) if i % 2 == 0 else (0.45, 0.45, 0.45, 1)
    out[y0 - 2:y0 + th + 2, x0 - 1:x0 + 1] = (1, 1, 1, 1)
    end = int(round(x0 + bar_px))
    out[y0 - 2:y0 + th + 2, end - 1:end + 1] = (1, 1, 1, 1)
    res = bpy.data.images.new('__review_bar', w, h + strip, alpha=True)
    res.pixels.foreach_set(out.ravel())
    res.filepath_raw, res.file_format = path, 'PNG'
    res.save()
    bpy.data.images.remove(res)
    ib = imbuf.load(path)
    fs = max(11, strip // 4)
    with blf.bind_imbuf(0, ib):
        blf.size(0, fs)
        blf.color(0, 1, 1, 1, 1)
        blf.position(0, x0, int(strip * 0.14), 0)
        blf.draw_buffer(0, f'0 to {fmt_length(bar_m)}')
        room, size = w - end - fs - 4, fs
        caption = next((c for c in captions if blf.dimensions(0, c)[0] <= room), captions[-1])
        while size > 7 and blf.dimensions(0, caption)[0] > room:
            size -= 1
            blf.size(0, size)
        blf.position(0, end + fs, int(strip * 0.58), 0)
        blf.draw_buffer(0, caption)
        blf.size(0, fs)
        blf.position(0, end + fs, int(strip * 0.14), 0)
        blf.draw_buffer(0, f'1 px = {fmt_length(1.0 / px_per_m)}')
    imbuf.write(ib, filepath=path)
    return strip, bar_m


def render_all(scene, view_layer, args, report, unit):
    t0 = time.time()
    out = args.out
    bb = report['bbox_m']
    lo, hi = Vector(bb['min']) / unit, Vector(bb['max']) / unit           # Blender units
    centre, radius = (lo + hi) / 2, (hi - lo).length / 2
    alo, ahi = Vector(report['bbox_all_m']['min']) / unit, Vector(report['bbox_all_m']['max']) / unit
    far = max((Vector(c) - centre).length for c in
              ((x, y, z) for x in (alo.x, ahi.x) for y in (alo.y, ahi.y) for z in (alo.z, ahi.z))) + radius
    device = setup_engine(scene, args)
    mats = make_override_materials(args.res)
    cam, suns, world = make_rig(scene)
    azimuths = [360.0 * i / args.views for i in range(args.views)]
    labels = [VIEW_NAMES_8[round(a / 45)] if a % 45 == 0 else f'{a:.0f} deg' for a in azimuths]
    renders = {'engine': scene.render.engine, 'device': device, 'samples': args.samples, 'resolution_px': args.res,
               'elevation_deg': args.elev, 'azimuth_0': 'Front view: camera on -Y looking along +Y; 90 = camera on +X'}

    def shoot(name):
        scene.render.filepath = os.path.join(out, name)
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError as err:
            if scene.render.engine != 'CYCLES' or scene.cycles.device != 'GPU':
                raise
            print(f'bl_review: GPU render failed ({str(err).strip().splitlines()[0][:100]}); carrying on with the CPU', flush=True)
            scene.cycles.device = 'CPU'
            renders['device'] += f'; CPU from {name} on, after a GPU error'
            bpy.ops.render.render(write_still=True)
        print(f'bl_review: {name}  ({time.time() - t0:.0f} s)', flush=True)
        return name

    def turntable(prefix):
        shots = []
        for az, label in zip(azimuths, labels):
            aim_turntable(cam, centre, radius, far, az, args.elev)
            shots.append({'file': shoot(f'{prefix}_az{round(az):03d}.png'), 'azimuth_deg': rnd(az), 'label': label})
        return shots

    # 1. beauty: the scene as its author left it
    if report['lighting']['neutral_rig_added_to_beauty']:
        for s in suns:
            s.hide_render = False
        view_layer.world_override = world
    renders['beauty'] = turntable('beauty')

    # 2. neutral passes: scene lights off, grey world, literal colours, transparent film
    excluded = set(report['totals']['excluded_objects'])
    for o in scene.objects:
        if (o.type == 'LIGHT' and o not in suns) or o.name in excluded:
            o.hide_render = True
    for s in suns:
        s.hide_render = False
    view_layer.world_override = world
    scene.render.film_transparent = True
    vs = scene.view_settings
    vs.view_transform, vs.look, vs.exposure, vs.gamma = 'Standard', 'None', 0.0, 1.0
    passes = ['clay', 'wire'] + (['uv'] if args.uv_checker else [])
    for name in passes:
        view_layer.material_override = mats[name]
        renders[name] = turntable(name)

    # 3. orthographic clay views with a scale bar, and optional sections
    views = [(v, 'ortho', None) for v in ('top', 'front', 'side')]
    for view in ('top', 'front', 'side'):
        axis = ORTHO[view][1]
        given = getattr(args, 'section_' + 'xyz'[axis])
        if given is not None or args.sections:
            views.append((view, 'section', centre[axis] if given is None else given / unit))
    for view, kind, cut in views:
        _, axis, _, iu, iv, label = ORTHO[view]
        view_layer.material_override = mats['clay' if kind == 'ortho' else 'section']
        scale = aim_ortho(cam, view, lo, hi, far, cut)
        ppm = args.res / (scale * unit)
        name = shoot(f'{kind}_{view}.png')
        axes = f'right +{"XYZ"[iu]}, up +{"XYZ"[iv]}'
        captions = [f'{label}; {axes}', f'{label.split(",")[0]}: {axes}']
        if kind == 'section':
            where = f'{"XYZ"[axis]} = {rnd(cut * unit, 4):g} m'
            captions = [f'SECTION cut at {where}, {label.split(", ")[1]}, cut solids red; {axes}', f'SECTION at {where}: {axes}']
        strip, bar_m = add_scale_bar(os.path.join(out, name), ppm, captions)
        entry = {
            'file': name, 'px_per_m': rnd(ppm, 7), 'view_px': [args.res, args.res], 'scale_bar_strip_px': strip,
            'scale_bar_m': bar_m, 'right_axis': 'XYZ'[iu], 'up_axis': 'XYZ'[iv],
            'center_m': [rnd(centre[iu] * unit, 7), rnd(centre[iv] * unit, 7)],
            'pixel_of_point': 'x = view_px/2 + (right - center[0]) * px_per_m ; y = view_px/2 - (up - center[1]) * px_per_m',
        }
        if kind == 'section':
            entry['cut_axis'], entry['cut_at_m'] = 'XYZ'[axis], rnd(cut * unit, 7)
        renders.setdefault('ortho' if kind == 'ortho' else 'sections', {})[view] = entry
    renders['seconds'] = round(time.time() - t0, 1)
    return renders


def main():
    args = parse_args()
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)
    scene, view_layer = bpy.context.scene, bpy.context.view_layer
    unit = args.unit_scale or scene.unit_settings.scale_length
    t0 = time.time()
    report = build_report(scene, view_layer, args, unit)
    print(f'bl_review: report built in {time.time() - t0:.1f} s', flush=True)

    def write_report():
        with open(os.path.join(args.out, 'report.json'), 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=1, ensure_ascii=False)

    write_report()                # now, so that a failed render does not lose the numbers
    if not args.report_only:
        report['renders'] = render_all(scene, view_layer, args, report, unit)
        write_report()
    t = report['totals']
    print(f"bl_review: {t['objects']} objects, {t['triangles']} triangles (+{t['instanced_triangles']} in {t['instances']} instances), "
          f"size {report['bbox_m']['size']} m, "
          f"{len(t['objects_without_material'])} without material, {len(t['objects_without_uv'])} without UVs, "
          f"{t['non_manifold_edges']} non-manifold edges, {t['inward_faces']} inward faces")
    print('bl_review: wrote', os.path.join(args.out, 'report.json'))


try:
    main()
except Exception:                 # Blender exits 0 after a script error unless told otherwise
    import traceback
    traceback.print_exc()
    sys.exit(1)
