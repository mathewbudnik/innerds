# right atrium: a cavity that does not leak, a wall never thinner than a given amount, opened along the terminal crest (the oval fossa follows in s11, where both atria are at hand)
import sys; sys.path.insert(0,sys.argv[sys.argv.index("--")+1]); from tl import *; from vox import *
here,out,hdr=args()[:3]; bpy.ops.wm.open_mainfile(filepath=out+"/atlas.blend"); O=bpy.data.objects; T=time.time()
def tick(s):
    global T; print("TIME %-40s %.1fs"%(s,time.time()-T),flush=True); T=time.time()
g=Grid((-0.056,-0.078,0.398),(0.052,0.030,0.545),0.0005); I=[g.o[i]+np.arange(g.n[i])*g.h for i in range(3)]; X,Y,Z=I[0][:,None,None],I[1][None,:,None],I[2][None,None,:]; ml=lambda m: m.sum()*g.h**3*1e6
S=lambda n,b=16: sdf(g,*mesh_arrays(O[n]),band=b)
def lin(p,n): n=np.array(n,float); n/=np.linalg.norm(n); return ((X-p[0]*MM)*n[0]+(Y-p[1]*MM)*n[1]+(Z-p[2]*MM)*n[2]).astype(np.float32)
def rad(p,n): h=lin(p,n); return np.sqrt(np.maximum((X-p[0]*MM)**2+(Y-p[1]*MM)**2+(Z-p[2]*MM)**2-h*h,0)).astype(np.float32),h
def smin(a,b,k): h=np.clip(0.5+0.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
RA=S("right_cardiac_atrium"); sv,iv=co(O["superior_vena_cava"])*1000,co(O["inferior_vena_cava_a"])*1000; cs=co(O["coronary_sinus"])*1000
sc=sv[sv[:,2]<sv[:,2].min()+6].mean(0); ic=iv[iv[:,2]>iv[:,2].max()-6].mean(0); print("  SVC mouth",sc.round(1),"IVC mouth",ic.round(1),"coronary sinus right end",cs[cs[:,0]<cs[:,0].min()+3].mean(0).round(1))
tc,ta=(-3.5,-47.9,459.4),(.73,-.67,-.11); r,h=rad(tc,ta); disc=np.maximum(np.maximum(r-0.030,-(h+0.0065)),h-0.012)

def plug(v,grow):                                                          # the end of a vessel as a solid block, a little wider than the vessel
    bm=bmesh.new(); [bm.verts.new(q) for q in v[::3]*MM]; r=bmesh.ops.convex_hull(bm,input=bm.verts); me=bpy.data.meshes.new("p"); dead=[x for x in bm.verts if not x.link_faces]; bmesh.ops.delete(bm,geom=dead,context="VERTS"); bmesh.ops.recalc_face_normals(bm,faces=bm.faces); bm.to_mesh(me); bm.free(); o=bpy.data.objects.new("p",me); a=sdf(g,*mesh_arrays(o),band=16)-grow; bpy.data.objects.remove(o); return a
ps=plug(sv[sv[:,2]<sv[:,2].min()+14],0.002); pi_=plug(iv[iv[:,2]>iv[:,2].max()-14],0.0035)
ce=cs[cs[:,0]<cs[:,0].min()+3].mean(0); pc=np.sqrt((X-ce[0]*MM)**2+(Y-ce[1]*MM)**2+(Z-ce[2]*MM)**2).astype(np.float32)-0.0065
for nm,pl in (("mouth disc only",[disc]),("and both venae cavae",[disc,ps,pi_]),("and coronary sinus",[disc,ps,pi_,pc])):
    sol=RA<0.0004
    for p in pl: sol=sol|(p<0)
    fat_=dist_from_mask(g,sol,band=8)<0.0012; cav=~flood(~fat_)&~fat_; cav=(dist_from_mask(g,cav,band=8)<0.0012)&~sol if cav.any() else cav; print("  right atrium cavity, %s: %.1f mL"%(nm,ml(cav)),flush=True)
tick("cavity"); C=dist_from_mask(g,cav,band=24); Do=dist_from_mask(g,cav|(RA<0.0002),band=24)
lid=np.minimum.reduce([disc,ps,pi_])
R=0.0016; big=dist_from_mask(g,Do<R,band=24)+R; Do=np.where(lid<0.002,Do,np.minimum(Do,big))                 # pin-pricks up to 3 mm across are closed, the three mouths are not
C2=np.where(lid<0.0025,C,np.maximum(C,Do+0.0014)); W=blur(np.maximum(Do,-C2),0.8); tick("wall")                 # never thinner than 1.4 mm, except where a mouth begins
cs_=sdf(g,*mesh_arrays(O["coronary_sinus"]),band=16); print("  wall volume %.1f cm3 (atlas %.1f)"%(ml(W<0),ml(RA<0)))
# opened along the terminal crest: a plane just in front of both caval mouths
u=sc-ic; u/=np.linalg.norm(u); n=np.array([-0.45,-0.89,0.0]); n-=u*(n@u); n/=np.linalg.norm(n); q=(sc+ic)/2+n*13.0; cut=lin(q,n)
fr=to_mesh(g,np.maximum(W,-cut),"ra-front"); bk=to_mesh(g,np.maximum(W,cut),"ra-back")
for o in (fr,bk): c=keep_biggest(o); apply(o,"SMOOTH",factor=0.5,iterations=3); smooth(o); stats(o,o.name+" (pieces before %d)"%c)
b=bvh(fr); bb=bvh(bk); tick("meshes")
m=mat("atr",hexc("#b98d7c"),0.5)
for o in (fr,bk): o.data.materials.append(m)
setup(res=(760,760),samples=24,hdr=hdr,strength=0.9); sun(-35,50,2)
shot(out+"/r_whole.png",[fr,bk],az=0,el=5); shot(out+"/r_back_in.png",[bk],az=-30,el=5); shot(out+"/r_front_in.png",[fr],az=160,el=5); shot(out+"/r_mouth.png",[fr,bk],az=48,el=-8); fr.location=Vector((-0.012,-0.034,0.0)); bpy.context.view_layer.update(); shot(out+"/r_open.png",[fr,bk],az=12,el=10); shot(out+"/r_open2.png",[fr,bk],az=70,el=10); fr.location=(0,0,0)
bpy.ops.wm.save_as_mainfile(filepath=out+"/ra.blend"); tick("pictures")
