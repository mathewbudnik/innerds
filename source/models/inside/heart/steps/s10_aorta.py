# aorta and its arch branches: one solid from the atlas's capped pieces, a true distance field, and a wall that suits each vessel, so that every cut end shows an opening
import sys; sys.path.insert(0,sys.argv[sys.argv.index("--")+1]); from tl import *; from vox import *
here,out=args()[:2]; bpy.ops.wm.open_mainfile(filepath=out+"/atlas.blend"); O=bpy.data.objects; T0=time.time()
g=Grid((-0.032,-0.050,0.496),(0.036,0.046,0.592),0.0004); I=[g.o[i]+np.arange(g.n[i])*g.h for i in range(3)]
def plane(p,n): n=np.array(n,float); n/=np.linalg.norm(n); return ((I[0]-p[0]*MM)[:,None,None]*n[0]+(I[1]-p[1]*MM)[None,:,None]*n[1]+(I[2]-p[2]*MM)[None,None,:]*n[2]).astype(np.float32)
def capped(o):
    d=dup(o,"c_"+o.name); bm=bmesh.new(); bm.from_mesh(d.data); bmesh.ops.holes_fill(bm,edges=[e for e in bm.edges if e.is_boundary],sides=0); bmesh.ops.triangulate(bm,faces=bm.faces); bmesh.ops.recalc_face_normals(bm,faces=bm.faces); bm.to_mesh(d.data); bm.free(); return d
def smin(a,b,k): h=np.clip(0.5+0.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
MAIN=["ascending_aorta","aortic_arch","descending_aorta_a"]; BR={"brachiocephalic_artery_a":1.0,"brachiocephalic_artery_b":1.0,"left_common_carotid_artery_a":0.6,"left_subclavian_artery_a":0.75,"left_subclavian_artery_b":0.75}          # branch walls in mm: about a sixth of the atlas's own width, ours
sv={n:sdf(g,*mesh_arrays(capped(O[n])),band=12) for n in MAIN+list(BR)}; A=sv[MAIN[0]]
for n in MAIN[1:]+list(BR): A=smin(A,sv[n],0.0015)
A=blur(A,2.4); D=dist_from_mask(g,A<0,band=10)                                       # the true depth inside the union: no membranes where two pieces overlap
da=np.minimum.reduce([sv[n] for n in MAIN]); q=np.stack([sv[n] for n in BR]); t_=np.array(list(BR.values()),np.float32)[q.argmin(0)]; u=np.clip((da-0.0005)/0.0045,0,1); t=(1.5+(t_-1.5)*u*u*(3-2*u))*MM; wall=np.maximum(A,-(blur(D,0.7)+t))
for p,n in(((15,22,512),(0,0,-1)),((0,0,581.5),(0,0,1))): wall=np.maximum(wall,plane(p,n))
wall=np.where(I[0][:,None,None]<-0.002,np.maximum(wall,plane((-9.6,-23.3,576.5),(-0.50,-0.05,0.86))),wall)
ao=to_mesh(g,wall,"aorta"); keep_biggest(ao); apply(ao,"SMOOTH",factor=0.5,iterations=4); apply(ao,"TRIANGULATE"); smooth(ao); stats(ao,"aorta")
v=co(ao); q=np.clip(np.round(g.index(v)).astype(int),0,np.array(g.n)-1); d=D[tuple(q.T)]*1000; ao.data.attributes.new("zone","FLOAT","POINT").data.foreach_set("value",(d<-0.45*t[tuple(q.T)]*1000).astype(np.float32))          # 1 on the inside of the wall
so=to_mesh(g,D,"aorta-solid"); keep_biggest(so); apply(so,"TRIANGULATE")
bpy.data.batch_remove([o for o in O if o not in(ao,so)]); bpy.ops.wm.save_as_mainfile(filepath=out+"/aorta.blend"); print("AORTA built in %.0fs"%(time.time()-T0))
import measure as M_
tt=M_.tree([ao])
for lab,p,a in(("rising z 520",(-4.7,-28.5,520),(0,0,1)),("rising, just above its cut",(0.5,-28,513.5),(0,0,1)),("going down z 520",(11.7,28.1,520),(0,0,1)),("going down, just above its cut",(10.5,29.3,513.5),(0,0,1)),("brachiocephalic near its cut",(-9.2,-23.2,574.5),(-0.5,-0.05,0.86)),("carotid near its cut",(11.1,-18.6,580.3),(0.1,-0.1,1)),("subclavian near its cut",(16.9,-4.3,580.3),(0.1,-0.1,1))):
    n,uu,w=M_.ring(a); h=[M_.hits(tt,np.array(p,float),math.cos(k)*uu+math.sin(k)*w,30) for k in np.linspace(0,2*np.pi,48,endpoint=False)]; k=[x for x in h if len(x)>1]; print("AORTA %-34s %d of 48 rays through a wall; wall %.2f mm, outer width %.1f, opening %.1f"%(lab,len(k),np.median([x[1]-x[0] for x in k]) if k else -1,2*np.mean([x[1] for x in k]) if k else -1,2*np.mean([x[0] for x in k]) if k else -1))
