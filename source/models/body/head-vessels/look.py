"""Quick pictures of any shapes of the body together with the modelled pieces (Blender, Workbench).

    python3 look.py spec.json        spec: {"out": path, "size": [w, h], "views": [{"at": [x,y,z] mm, "way": [x,y,z], "wide": mm, "near": mm (cuts away what is closer than this to the plane through "at"; optional),
                                     "show": [["pattern or @piece:pattern or #file.npz", [r,g,b], alpha], ...]}], "columns": n}
A plain pattern names shapes of the source (or ids, FJ...); @nerves: @organs: @muscles: @mine: name parts of the finished pieces. What a piece has bent or moved (reshaped.npz) is shown where it lies now.
"""
import glob, json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.dont_write_bytecode = True
PIECE = {k: f'{ROOT}/models/body/{k}/{k}.glb' for k in ('nerves', 'organs', 'muscles')}; PIECE['mine'] = f'{HERE}/head-vessels.glb'


def render(spec):
    import bpy, numpy as np
    from mathutils import Matrix, Vector
    sys.path.insert(0, ROOT + '/tools'); import bp3d
    bpy.ops.wm.read_factory_settings(use_empty=True); made = {}; loaded = {}; bent = {k[:-2]: (d, k[:-1]) for d in map(np.load, sorted(glob.glob(f'{ROOT}/models/body/*/reshaped.npz'))) for k in d.files if k.endswith('|v')}
    def body(key): d, k = bent[key]; me = bpy.data.meshes.new(key); me.from_pydata(d[k + 'v'].tolist(), [], d[k + 'f'].tolist()); me.shade_smooth(); return me
    def objects(what):
        if what in made: return made[what]
        obs = []
        if what.startswith('@'):
            piece, pat = what[1:].split(':', 1)
            if piece not in loaded:
                before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=PIECE[piece]); loaded[piece] = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
                for o in loaded[piece]:
                    if f"{piece}:{o.get('part', o.name)}" in bent: o.data = body(f"{piece}:{o.get('part', o.name)}"); o.matrix_world = Matrix()
            for o in loaded[piece]:
                if re.search(pat, o.get('part', o.name)): c = o.copy(); bpy.context.scene.collection.objects.link(c); obs.append(c)
        elif what.startswith('#'):
            d = np.load(what[1:].split('|')[0]); pat = (what.split('|', 1) + ['.'])[1]
            for k in d['parts']:
                if not re.search(pat, str(k)): continue
                me = bpy.data.meshes.new(str(k)); me.from_pydata(d[f'{k}/v'].tolist(), [], d[f'{k}/f'].tolist()); me.shade_smooth()
                if f'{k}/n' in d: me.normals_split_custom_set_from_vertices(d[f'{k}/n'].tolist())
                o = bpy.data.objects.new(str(k), me); bpy.context.scene.collection.objects.link(o); obs.append(o)
        else:
            es = [e for e in bp3d.CATALOG if re.search(what, e['name'] or '', re.I) or re.fullmatch(what, e['id'])]
            for e in es:
                if e['id'] in bent: o = bpy.data.objects.new(e['id'], body(e['id'])); bpy.context.scene.collection.objects.link(o); obs.append(o)
            es = [e for e in es if e['id'] not in bent]
            if es: obs.append(bp3d.mesh_object(what[:40], es))
        if not obs: print('NOTHING for', what)
        made[what] = obs; return obs
    sc = bpy.context.scene; sc.render.engine = 'BLENDER_WORKBENCH'; sh = sc.display.shading; sh.light = 'STUDIO'; sh.color_type = 'OBJECT'; sh.show_cavity = True; sh.cavity_type = 'BOTH'; sc.display.render_aa = '16' if spec.get('fine', True) else '8'; sc.view_settings.view_transform = 'Standard'
    sh.show_backface_culling = bool(spec.get('cull', False)); sh.show_object_outline = False
    sc.world = bpy.data.worlds.new('w'); sc.world.color = (.012, .013, .017); cam = bpy.data.cameras.new('c'); eye = bpy.data.objects.new('c', cam); sc.collection.objects.link(eye); sc.camera = eye; cam.type = 'ORTHO'; cam.clip_end = 20
    sc.render.resolution_x, sc.render.resolution_y = spec.get('size', [900, 900])
    for i, w in enumerate(spec['views']):
        show = [(objects(n), c, a) for n, c, a in w['show']]
        for o in bpy.data.objects: o.hide_render = o.type == 'MESH'
        for obs, c, a in show:
            for o in obs: o.hide_render = False; o.color = (*c, a)
        sh.show_xray = False
        z = -Vector(w['way']).normalized(); up = Vector(w.get('up', (0, 0, 1) if abs(z.z) < .9 else (0, -1, 0))); x = up.cross(z).normalized(); cam.ortho_scale = w['wide'] / 1000
        cam.clip_start = 5 + w['near'] / 1000 if 'near' in w else .1; cam.clip_end = 5 + w['far'] / 1000 if 'far' in w else 20
        eye.matrix_world = Matrix.Translation(Vector(w['at']) / 1000 + z * 5) @ Matrix((x, z.cross(x), z)).transposed().to_4x4(); sc.render.filepath = f'{spec["tmp"]}/{i}.png'; bpy.ops.render.render(write_still=True)


def picture(out, views, size=(900, 900), columns=None, **k):
    """render the views and set them side by side"""
    import tempfile, shutil
    from PIL import Image
    d = f'{HERE}/tmp/look-{os.getpid()}'; os.makedirs(d, exist_ok=True); json.dump({'views': views, 'size': list(size), 'tmp': d, **k}, open(f'{d}/spec.json', 'w'))
    subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', os.path.abspath(__file__), '--', f'{d}/spec.json'], check=True, stdout=open(f'{d}/log', 'w'), cwd=ROOT)
    for l in open(f'{d}/log'):
        if 'NOTHING' in l: print(l.strip())
    ims = [Image.open(f'{d}/{i}.png').convert('RGB') for i in range(len(views))]; n = columns or len(ims); r = -(-len(ims) // n); W, H = ims[0].size; sheet = Image.new('RGB', (W * n + 8 * (n - 1), H * r + 8 * (r - 1)), (60, 62, 70))
    for i, m in enumerate(ims): sheet.paste(m, ((W + 8) * (i % n), (H + 8) * (i // n)))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); sheet.save(out, optimize=True); shutil.rmtree(d); return sheet.size


if __name__ == '__main__' and '--' in sys.argv: render(json.load(open(sys.argv[sys.argv.index('--') + 1])))
elif __name__ == '__main__':
    s = json.load(open(sys.argv[1])); print(picture(s['out'], s['views'], s.get('size', (900, 900)), s.get('columns')))
