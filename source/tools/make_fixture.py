# A plain test object for developing the viewer: five named parts, a few materials, custom properties.
# It is a fixture, not a model of anything.
#   tools/blender-run.sh --python tools/make_fixture.py -- /abs/out/model.glb [/abs/texture-folder]
# With a Poly Haven texture folder (diff, nor_gl and arm maps) the base gets real textures and the drum
# becomes see-through, so the viewer is tested with image maps and blending too.
import bpy, glob, math, os, sys

rest = sys.argv[sys.argv.index("--") + 1:]
out = rest[0]
tex = rest[1] if len(rest) > 1 else None
bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, color, rough=0.6, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


def finish(name, mat, group, explode, part=None):
    o = bpy.context.object
    o.name = name
    o.data.name = name
    o.data.materials.append(mat)
    o["part"] = part or name
    o["group"] = group
    o["explode"] = explode
    for p in o.data.polygons:
        p.use_smooth = True
    return o


def textured(name, folder):
    """Base colour, normal and a packed occlusion-roughness-metal map, wired the way the glTF exporter reads them."""
    m = material(name, (0.8, 0.8, 0.8))
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")

    def image(kind, colour):
        n = nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(glob.glob(os.path.join(folder, f"*_{kind}_*.jpg"))[0])
        if not colour:
            n.image.colorspace_settings.name = "Non-Color"
        return n

    links.new(image("diff", True).outputs["Color"], b.inputs["Base Color"])
    normal = nodes.new("ShaderNodeNormalMap")
    links.new(image("nor_gl", False).outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], b.inputs["Normal"])
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(image("arm", False).outputs["Color"], split.inputs["Color"])
    links.new(split.outputs["Green"], b.inputs["Roughness"])
    links.new(split.outputs["Blue"], b.inputs["Metallic"])
    return m


stone = material("stone", (0.72, 0.66, 0.55), 0.85)
dark = material("dark", (0.10, 0.11, 0.13), 0.5)
if tex:
    dark = material("glass", (0.35, 0.55, 0.70), 0.08)
    next(n for n in dark.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Alpha"].default_value = 0.45
    dark.surface_render_method = "BLENDED"
metal = material("metal", (0.80, 0.80, 0.82), 0.3, 1.0)
gold = material("gold", (1.0, 0.77, 0.34), 0.25, 1.0)

bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=2.2, depth=0.4, location=(0, 0, 0.2))
finish("base", textured("marble", tex) if tex else stone, "ground", [0, 0, -0.8])
bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=1.5, depth=1.2, location=(0, 0, 1.0))
finish("drum", dark, "body", [0, 0, 0.0])
first = None
for i in range(8):
    a = i * math.tau / 8
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.14, depth=1.6, location=(1.9 * math.cos(a), 1.9 * math.sin(a), 1.2))
    o = finish(f"column-{i + 1}", metal, "columns", [math.cos(a) * 0.9, math.sin(a) * 0.9, 0.0], part="columns")
    if first is None:
        first = o
    else:
        o.data = first.data  # linked duplicate: one shared mesh
bpy.ops.mesh.primitive_torus_add(major_radius=1.9, minor_radius=0.16, major_segments=64, minor_segments=16, location=(0, 0, 2.1))
finish("ring", stone, "top", [0, 0, 1.0])
bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.7, location=(0, 0, 2.5))
finish("orb", gold, "top", [0, 0, 2.2])

bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_extras=True, export_apply=True, export_yup=True)
print("FIXTURE written", out)
