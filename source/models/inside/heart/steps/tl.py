# small helpers shared by the planner's tests (scratch only)
import bpy, bmesh, math, os, sys, time, numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
MM=0.001
def args(): return sys.argv[sys.argv.index("--")+1:]
def active(o):
    for x in bpy.context.view_layer.objects: x.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active=o
def newob(name,v,f,mat=None):
    me=bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in v],[],[tuple(int(i) for i in q) for q in f]); me.update()
    o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o)
    if mat: me.materials.append(mat)
    return o
def dup(o,name):
    d=o.copy(); d.data=o.data.copy(); d.name=name; bpy.context.scene.collection.objects.link(d); return d
def apply(o,t,name="M",**k):
    active(o); m=o.modifiers.new(name,t)
    for a,b in k.items(): setattr(m,a,b)
    bpy.ops.object.modifier_apply(modifier=m.name)
def co(o):
    v=np.empty(len(o.data.vertices)*3,np.float64); o.data.vertices.foreach_get("co",v); return v.reshape(-1,3)
def setco(o,v): o.data.vertices.foreach_set("co",np.asarray(v,np.float32).ravel()); o.data.update()
def smooth(o): o.data.polygons.foreach_set("use_smooth",[True]*len(o.data.polygons)); o.data.update()
def stats(o,label=None):
    bm=bmesh.new(); bm.from_mesh(o.data); t=sum(len(f.verts)-2 for f in bm.faces); a=sum(f.calc_area() for f in bm.faces)*1e6; vol=bm.calc_volume(signed=True)*1e6
    be=sum(1 for e in bm.edges if e.is_boundary); nm=sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary)
    # islands
    seen=set(); isl=0
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        if f.index in seen: continue
        isl+=1; st=[f]; seen.add(f.index)
        while st:
            c=st.pop()
            for e in c.edges:
                for g in e.link_faces:
                    if g.index not in seen: seen.add(g.index); st.append(g)
    bm.free()
    print("STAT %-34s tris %7d area %7.0f mm2 vol %7.2f cm3 open %4d nonman %4d pieces %d"%(label or o.name,t,a,vol,be,nm,isl),flush=True)
    return dict(tris=t,area=a,vol=vol,open=be,nonman=nm,pieces=isl)
def keep_biggest(o,minfaces=0,keep=1):
    bm=bmesh.new(); bm.from_mesh(o.data); bm.faces.ensure_lookup_table(); seen=set(); comps=[]
    for f in bm.faces:
        if f.index in seen: continue
        c=[]; st=[f]; seen.add(f.index)
        while st:
            x=st.pop(); c.append(x)
            for e in x.edges:
                for g in e.link_faces:
                    if g.index not in seen: seen.add(g.index); st.append(g)
        comps.append(c)
    comps.sort(key=len,reverse=True); dead=[f for c in comps[keep:] for f in c]
    if dead: bmesh.ops.delete(bm,geom=dead,context="FACES"); 
    lv=[v for v in bm.verts if not v.link_faces]
    if lv: bmesh.ops.delete(bm,geom=lv,context="VERTS")
    bm.to_mesh(o.data); bm.free(); o.data.update(); return len(comps)
def mat(name,rgb,rough=0.5,cull=False):
    m=bpy.data.materials.new(name); b=next(n for n in m.node_tree.nodes if n.type=="BSDF_PRINCIPLED")
    lin=[(c/12.92 if c<=0.04045 else ((c+0.055)/1.055)**2.4) for c in rgb]
    b.inputs["Base Color"].default_value=(*lin,1); b.inputs["Roughness"].default_value=rough; m.diffuse_color=(*lin,1); m.use_backface_culling=cull; return m
def hexc(h): return tuple(int(h[i:i+2],16)/255 for i in (1,3,5))
def setup(engine="BLENDER_EEVEE",res=(900,900),samples=32,hdr=None,strength=1.0,bg=(0.02,0.02,0.022)):
    s=bpy.context.scene; s.render.engine=engine; s.render.resolution_x,s.render.resolution_y=res; s.render.resolution_percentage=100
    s.view_settings.view_transform="Khronos PBR Neutral"; s.render.image_settings.file_format="PNG"
    if engine=="CYCLES":
        s.cycles.samples=samples; s.cycles.device="CPU"
    elif engine=="BLENDER_EEVEE": s.eevee.taa_render_samples=samples
    w=bpy.data.worlds.get("W") or bpy.data.worlds.new("W"); s.world=w; nt=w.node_tree; nt.nodes.clear()
    out=nt.nodes.new("ShaderNodeOutputWorld"); 
    if hdr:
        env=nt.nodes.new("ShaderNodeTexEnvironment"); env.image=bpy.data.images.load(hdr,check_existing=True); b1=nt.nodes.new("ShaderNodeBackground"); b1.inputs[1].default_value=strength; nt.links.new(env.outputs[0],b1.inputs[0])
        b2=nt.nodes.new("ShaderNodeBackground"); b2.inputs[0].default_value=(*bg,1); lp=nt.nodes.new("ShaderNodeLightPath"); mx=nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Camera Ray"],mx.inputs[0]); nt.links.new(b1.outputs[0],mx.inputs[1]); nt.links.new(b2.outputs[0],mx.inputs[2]); nt.links.new(mx.outputs[0],out.inputs[0])
    else:
        b=nt.nodes.new("ShaderNodeBackground"); b.inputs[0].default_value=(*bg,1); nt.links.new(b.outputs[0],out.inputs[0])
def sun(az,el,strength=3,angle=3):
    l=bpy.data.lights.new("Sun","SUN"); l.energy=strength; l.angle=math.radians(angle); o=bpy.data.objects.new("Sun",l); bpy.context.scene.collection.objects.link(o)
    a=math.radians(az); e=math.radians(el); d=Vector((math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e))); o.rotation_euler=d.to_track_quat("Z","Y").to_euler(); return o
def shot(path,obs,az=12,el=10,fov=26,pad=1.06,center=None,radius=None,roll=None):
    s=bpy.context.scene; pts=[]
    for o in obs:
        c=co(o)+np.array(o.location); pts.append(c)
    P=np.concatenate(pts); lo,hi=P.min(0),P.max(0); c=(lo+hi)/2 if center is None else np.array(center); r=np.linalg.norm(P-c,axis=1).max() if radius is None else radius
    cam=bpy.data.objects.get("Cam")
    if not cam: cam=bpy.data.objects.new("Cam",bpy.data.cameras.new("Cam")); s.collection.objects.link(cam)
    cam.data.sensor_fit="VERTICAL" if s.render.resolution_y<=s.render.resolution_x else "HORIZONTAL"; cam.data.angle=math.radians(fov)
    a=math.radians(az); e=math.radians(el); d=np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)]); D=r*pad/math.sin(math.radians(fov)/2)
    cam.location=Vector(c+d*D); cam.rotation_euler=Vector(d).to_track_quat("Z","Y").to_euler(); cam.data.clip_start=D*0.01; cam.data.clip_end=D*4; s.camera=cam
    vis=set(x.name for x in obs); hid=[]
    for o in s.objects:
        if o.type=="MESH":
            o.hide_render=o.name not in vis
    s.render.filepath=path; t=time.time(); bpy.ops.render.render(write_still=True); print("SHOT",os.path.basename(path),"r %.1f mm %.1fs"%(r*1000,time.time()-t),flush=True)
def bvh(o): 
    bm=bmesh.new(); bm.from_mesh(o.data); b=BVHTree.FromBMesh(bm); bm.free(); return b
