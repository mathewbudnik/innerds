"""The last step of build.py, run in Blender: tmp/mesh.npz becomes joints-lower.glb, one smooth object per part of parts.json."""
import json, os
import bpy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True)
d = np.load(f'{HERE}/tmp/mesh.npz')
for p in json.load(open(f'{HERE}/parts.json')):
    me = bpy.data.meshes.new(p['id']); me.from_pydata(d[p['id'] + '|v'].tolist(), [], d[p['id'] + '|f'].tolist()); me.update(); me.shade_smooth()
    ob = bpy.data.objects.new(p['id'], me); ob['part'], ob['kind'] = p['id'], p['kind']; bpy.context.scene.collection.objects.link(ob)
bpy.ops.export_scene.gltf(filepath=f'{HERE}/joints-lower.glb', export_format='GLB', export_yup=True, export_extras=True, export_texcoords=False, export_normals=True, export_animations=False)
