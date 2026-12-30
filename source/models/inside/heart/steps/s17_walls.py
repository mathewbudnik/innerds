# The conducting system, 1 of 4: takes the shapes of the finished heart (web/heart/model.glb, without an earlier conducting system) as they stand on the page. Writes walls.npz, in mm.
import sys, os, numpy as np, bpy
here, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=os.path.abspath(here + "/../../../../web/heart/model.glb")); D = {}
for o in bpy.data.objects:
    if o.type != "MESH" or o.data.materials[0].name.startswith("heart-conducting"): continue
    m = o.data; m.calc_loop_triangles(); M = np.array(o.matrix_world); v = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", v); f = np.empty(len(m.loop_triangles) * 3, np.int32); m.loop_triangles.foreach_get("vertices", f)
    D[o.name + "|v"] = (v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]) * 1000; D[o.name + "|f"] = f.reshape(-1, 3)
np.savez(out + "/walls.npz", **D); print("walls.npz", len(D) // 2, "shapes")
