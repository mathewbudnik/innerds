"""Inside Blender: draws the jobs that kit.render wrote."""
import sys, math
import bpy, numpy as np
from mathutils import Vector
d = np.load(sys.argv[-1]); s = bpy.context.scene
for i in range(int(d['n'])):
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    for j in range(int(d[f'{i}/k'])):
        me = bpy.data.meshes.new('m'); me.from_pydata(d[f'{i}/{j}/v'].tolist(), [], d[f'{i}/{j}/f'].tolist()); me.shade_smooth()
        n = d[f'{i}/{j}/n']
        if len(n) == len(me.loops): me.normals_split_custom_set(n.tolist())
        m = bpy.data.materials.new('x'); m.use_nodes = True; b = next(q for q in m.node_tree.nodes if q.type == 'BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value = (*d[f'{i}/{j}/c'].tolist(), 1); b.inputs['Roughness'].default_value = .45
        me.materials.append(m); s.collection.objects.link(bpy.data.objects.new('o', me))
    az, el, far, x, y, z = d[f'{i}/cam'].tolist(); a, e = math.radians(az), math.radians(el); t = Vector((x, y, z)); way = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); c.data.clip_start = .002; c.data.angle = math.radians(35); c.location = t + way * far; c.rotation_euler = (-way).to_track_quat('-Z', 'Y').to_euler(); s.collection.objects.link(c); s.camera = c
    for k, (turn, up, w) in enumerate(((-40, 40, 3.), (60, 10, 1.), (170, 20, 1.2))):
        L = bpy.data.objects.new('l', bpy.data.lights.new('l', 'SUN')); L.data.energy = w; L.data.angle = .05; q = Vector((math.sin(a + math.radians(turn)) * math.cos(math.radians(up)), -math.cos(a + math.radians(turn)) * math.cos(math.radians(up)), math.sin(math.radians(up)))); L.rotation_euler = q.to_track_quat('Z', 'Y').to_euler(); s.collection.objects.link(L)
    if not s.world: s.world = bpy.data.worlds.new('w')
    s.world.use_nodes = True; s.world.node_tree.nodes['Background'].inputs[0].default_value = (.35, .37, .4, 1); s.world.node_tree.nodes['Background'].inputs[1].default_value = .55
    s.render.engine = 'CYCLES'; s.cycles.samples = 24; s.cycles.use_denoising = False; s.cycles.max_bounces = 2; s.cycles.device = 'CPU'; s.view_settings.view_transform = 'Standard'
    s.render.resolution_x = s.render.resolution_y = int(d['size']); s.render.filepath = str(d[f'{i}/path']); s.render.image_settings.file_format = 'PNG'; bpy.ops.render.render(write_still=True)
