# The shapes as a file for the web, still without pictures: names, normals, fiber directions and contact shade. Writes shapes.glb.
import sys; sys.path.insert(0, sys.argv[sys.argv.index("--") + 1]); from tl import *; import struct, json
here, out = args()[:2]; sys.path.insert(0, here + "/.."); import parts as PT; bpy.ops.wm.open_mainfile(filepath=out + "/layout.blend"); O = bpy.data.objects; L = np.load(out + "/layout.npz"); S = np.load(out + "/near.npz"); names = [str(n) for n in L["names"]]; off = 0; MM_ = 0.001
WALL = ("left-ventricle", "right-ventricle", "interventricular-septum"); VES = ("aorta", "arch-branches", "aortic-root", "aortic-sinuses", "pulmonary-root", "pulmonary-arteries", "superior-vena-cava", "inferior-vena-cava", "pulmonary-veins-left", "pulmonary-veins-right")
def kind(n):
    if n in WALL: return "heart-muscle"
    if n in ("right-atrium-front", "right-atrium-back", "oval-fossa", "left-atrium", "left-auricle"): return "heart-atrium"
    if n in VES: return "heart-vessel"
    if n.endswith("-valve"): return "heart-leaflet"
    if n == "surface-fat": return "heart-fat"
    return "heart-lining" if n.endswith("_lining") or n.startswith("papillary") or n.endswith("-cords") else "heart-coronary"
PART = {"aortic-root": "aortic-valve", "aortic-sinuses": "aorta", "pulmonary-root": "pulmonary-valve", "right-coronary-artery@end": "right-coronary-artery"}; GO = {"right-coronary-artery": PT.PAGE["explode"]["right-ventricle"], "right-coronary-artery@end": (0, 0, 0)}
for n in names:
    o = O[n]; m = o.data; k = len(m.vertices); cn = np.empty(len(m.loops) * 3, np.float32); m.attributes["cn"].data.foreach_get("vector", cn); m.polygons.foreach_set("use_smooth", np.ones(len(m.polygons), bool)); m.normals_split_custom_set(cn.reshape(-1, 3).tolist())
    for a in [a.name for a in m.attributes if a.name in ("cn", "fz", "zone", "inner", "depth", "cutf")]: m.attributes.remove(m.attributes[a])
    m.attributes.new("_near", "FLOAT", "POINT").data.foreach_set("value", S["near"][off:off + k].astype(np.float32)); K = kind(n)
    if K in ("heart-muscle", "heart-atrium"): d = S["fibre"][off:off + k]; m.attributes.new("_fibre", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.stack([d[:, 0], d[:, 2], -d[:, 1]], 1).astype(np.float32).ravel()); m.attributes.new("_tendon", "FLOAT", "POINT").data.foreach_set("value", np.zeros(k, np.float32))
    off += k; m.materials.clear(); t = bpy.data.materials.get(K)
    if not t: t = bpy.data.materials.new(K); t.use_backface_culling = True; nt = t.node_tree; i = nt.nodes.new("ShaderNodeTexImage"); i.image = bpy.data.images.get("dot") or bpy.data.images.new("dot", 1, 1); nt.links.new(i.outputs[0], next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED").inputs["Base Color"])          # a stand-in, so that the layout is written along
    m.materials.append(t); u = m.uv_layers["bake"]
    for x in [x.name for x in m.uv_layers if x.name != "bake"]: m.uv_layers.remove(m.uv_layers[x])
    m.uv_layers.active = m.uv_layers["bake"]; m.uv_layers["bake"].active_render = True; b = n.replace("_lining", ""); o["part"] = PART.get(b, b)
    if n in GO: o["explode"] = [x * MM_ for x in GO[n]]
for x in bpy.context.view_layer.objects: x.select_set(False)
for n in names: O[n].hide_set(False); O[n].select_set(True)
bpy.context.view_layer.objects.active = O[names[0]]
bpy.ops.export_scene.gltf(filepath=out + "/shapes.glb", export_format="GLB", use_selection=True, export_apply=True, export_yup=True, export_extras=True, export_cameras=False, export_lights=False, export_texcoords=True, export_normals=True, export_tangents=False, export_attributes=True, export_vertex_color="NONE", export_materials="EXPORT", export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6, export_draco_position_quantization=16, export_draco_normal_quantization=10, export_draco_texcoord_quantization=14, export_draco_generic_quantization=8, export_animations=False)
b = open(out + "/shapes.glb", "rb").read(); j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]]); print("shapes.glb", len(b), "bytes", len(j["meshes"]), "meshes", sum(j["accessors"][p["attributes"]["POSITION"]]["count"] for m in j["meshes"] for p in m["primitives"]), "points", sorted({a for m in j["meshes"] for p in m["primitives"] for a in p["attributes"]}), [m["name"] for m in j["materials"]])
