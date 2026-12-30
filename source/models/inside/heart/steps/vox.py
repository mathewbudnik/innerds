# distance fields on a dense numpy grid, through the openvdb module that ships in Blender 5.3's own Python
import numpy as np, openvdb as vdb, bpy, time
class Grid:
    def __init__(s,lo,hi,h):   # metres
        s.h=h; s.o=np.floor(np.asarray(lo)/h)*h; s.n=tuple(int(v) for v in np.ceil((np.asarray(hi)-s.o)/h).astype(int)+1)
    def tf(s):
        return vdb.createLinearTransform(voxelSize=s.h)
    def ijk0(s): return tuple(int(round(v)) for v in s.o/s.h)
    def pts(s,idx): return s.o+np.asarray(idx)*s.h
    def index(s,p): return (np.asarray(p)-s.o)/s.h
def mesh_arrays(o):
    me=o.data; me.calc_loop_triangles(); v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get("co",v)
    f=np.empty(len(me.loop_triangles)*3,np.int32); me.loop_triangles.foreach_get("vertices",f); return v.reshape(-1,3),f.reshape(-1,3).astype(np.uint32)
def sdf(g,v,f,band=8):
    """signed distance in metres, clamped to +-band voxels; negative inside a closed mesh"""
    gr=vdb.FloatGrid.createLevelSetFromPolygons(np.ascontiguousarray(v,np.float32),triangles=np.ascontiguousarray(f,np.uint32),transform=g.tf(),halfWidth=float(band))
    a=np.empty(g.n,np.float32); gr.copyToArray(a,ijk=g.ijk0()); return a
def to_mesh(g,a,name,iso=0.0,adapt=0.0,mat=None):
    pad=np.pad(a,1,constant_values=float(max(a.max(),g.h*3)))     # close whatever touches the grid edge
    gr=vdb.FloatGrid(float(pad.max())); gr.transform=g.tf(); gr.copyFromArray(pad.astype(np.float32),ijk=tuple(i-1 for i in g.ijk0()))
    p,t,q=gr.convertToPolygons(isovalue=float(iso),adaptivity=float(adapt))
    me=bpy.data.meshes.new(name); faces=[tuple(x) for x in t.tolist()]+[tuple(x) for x in q.tolist()]
    me.from_pydata(p.tolist(),[],faces); me.update()
    ob=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(ob)
    # openvdb winds its faces the other way round from Blender: flip if the volume comes out negative
    import bmesh; bm=bmesh.new(); bm.from_mesh(me)
    if bm.calc_volume(signed=True)<0: bmesh.ops.reverse_faces(bm,faces=bm.faces); bm.to_mesh(me)
    bm.free(); me.update()
    if mat: me.materials.append(mat)
    return ob
def blur(a,s):
    """separable Gaussian, sigma in voxels"""
    r=max(1,int(np.ceil(3*s))); k=np.exp(-0.5*(np.arange(-r,r+1)/s)**2); k=(k/k.sum()).astype(np.float32); out=a.astype(np.float32)
    for ax in range(3):
        p=[(0,0)]*3; p[ax]=(r,r); q=np.pad(out,p,mode="edge"); acc=np.zeros_like(out)
        for i,w in enumerate(k):
            sl=[slice(None)]*3; sl[ax]=slice(i,i+out.shape[ax]); acc+=w*q[tuple(sl)]
        out=acc
    return out
def flood(free,seed=None):
    """voxels of `free` (bool) that connect to the grid's faces, or to those of `seed`"""
    out=np.zeros_like(free) if seed is None else free&seed
    for ax in range(3 if seed is None else 0):
        for e in (0,-1):
            sl=[slice(None)]*3; sl[ax]=e; out[tuple(sl)]=free[tuple(sl)]
    n=-1
    while True:
        m=int(out.sum())
        if m==n: return out
        n=m
        for ax in range(3):
            f=np.moveaxis(free,ax,0); o=np.moveaxis(out,ax,0)
            for i in range(1,f.shape[0]): o[i]|=o[i-1]&f[i]
            for i in range(f.shape[0]-2,-1,-1): o[i]|=o[i+1]&f[i]
def grad(a):
    g=np.gradient(a); n=np.sqrt(g[0]**2+g[1]**2+g[2]**2)+1e-9; return [x/n for x in g]
def dist_from_mask(g,mask,name="tmp",band=60):
    """distance (metres) to the surface of a boolean region, negative inside; meshed first, so sub-voxel smooth"""
    f=blur(np.where(mask,-1.0,1.0),0.8)*g.h; ob=to_mesh(g,f,name); v,t=mesh_arrays(ob); bpy.data.objects.remove(ob,do_unlink=True); return sdf(g,v,t,band)
def hull(objs):
    import bmesh; bm=bmesh.new()
    for o in objs: bm.from_mesh(o.data)
    r=bmesh.ops.convex_hull(bm,input=bm.verts); 
    v=np.array([x.co[:] for x in bm.verts],np.float32); bm.verts.index_update()
    fs=[x for x in r["geom"] if isinstance(x,bmesh.types.BMFace)]; f=np.array([[w.index for w in q.verts] for q in fs],np.uint32); bm.free(); return v,f
