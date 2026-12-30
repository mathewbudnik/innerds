# T1: import both atlas files, flatten, weld, dump world-space meshes to one npz for numpy work; save a .blend for later tests
import bpy, bmesh, sys, os, numpy as np
heart, vess, out = sys.argv[sys.argv.index("--")+1:]
bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete()
for f in (heart, vess): bpy.ops.import_scene.gltf(filepath=f)
bpy.context.view_layer.update()
sys.path.insert(0, out)
want = open(os.path.join(out,"nodes.txt")).read().split()
data = {}
keep=set()
for n in want:
    o = bpy.data.objects.get("VH_M_"+n)
    if o is None: print("MISSING", n); continue
    mw = o.matrix_world.copy(); o.parent=None; o.matrix_world=mw
    bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-7, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    me = bpy.data.meshes.new(n); bm.to_mesh(me); 
    area=sum(f.calc_area() for f in bm.faces)*1e6; vol=bm.calc_volume(signed=True)*1e6
    be=sum(1 for e in bm.edges if e.is_boundary); nm=sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary)
    bm.free()
    ob = bpy.data.objects.new(n, me); bpy.context.scene.collection.objects.link(ob); keep.add(ob.name)
    v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get("co",v)
    f=np.empty(len(me.polygons)*3,np.int32); me.polygons.foreach_get("vertices",f)
    data[n+"_v"]=v.reshape(-1,3); data[n+"_f"]=f.reshape(-1,3)
    print("%-75s v %6d f %6d area %8.0f mm2 vol %7.2f cm3 boundary %4d nonman %3d"%(n,len(me.vertices),len(me.polygons),area,vol,be,nm))
for o in list(bpy.data.objects):
    if o.name not in keep: bpy.data.objects.remove(o, do_unlink=True)
np.savez(os.path.join(out,"atlas.npz"), **data)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out,"atlas.blend"))
print("DONE", len(keep))
