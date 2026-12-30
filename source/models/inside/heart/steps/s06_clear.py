# The three walls given a clear way out past the valves and cords, and a muscle sleeve round the pulmonary ring that stays with the core and runs out thin against the trunk.
import sys; sys.path.insert(0,sys.argv[sys.argv.index("--")+1]); from tl import *; from vox import *
here,out,hdr=args()[:3]; sys.path.insert(0,here+"/.."); import parts as PT; bpy.ops.wm.open_mainfile(filepath=out+"/core.blend"); O=bpy.data.objects; T=time.time()
def tick(s):
    global T; print("TIME %-40s %.1fs"%(s,time.time()-T),flush=True); T=time.time()
with bpy.data.libraries.load(out+"/cut.blend") as (a,b): b.objects=[n for n in a.objects if n in("LV_wall","RV_wall","septum")]
for o in b.objects: bpy.context.scene.collection.objects.link(o)
VAL=[o for o in O if o.name.split("_")[0] in("mitral-valve","tricuspid-valve","aortic-valve","pulmonary-valve")]
PL=[O["papillary_muscle_of_heart_anterolateral"],O["papillary_muscle_of_heart_posteromedial"]]; PR=[O["papillary_muscle_of_heart_"+k] for k in("anterior","medial","posterior")]
def ways(L):
    r=[]
    for az,el in L: a,e=math.radians(az),math.radians(el); r.append((az,el,np.array([math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)])))
    return r
def shifted(g,a,v,fill):                                                   # a at x+v
    k=np.round(np.asarray(v)/g.h).astype(int); r=np.full_like(a,fill); s=[];d=[]
    for n,q in zip(g.n,k):
        if abs(q)>=n: return r
        s.append(slice(max(q,0),n+min(q,0))); d.append(slice(max(-q,0),n+min(-q,0)))
    r[tuple(d)]=a[tuple(s)]; return r
def ahead(g,a,d,L):                                                        # the nearest anything of a comes, on the way from x to x+L*d
    m=np.full_like(a,9.0)
    for s in np.arange(g.h,L+g.h,g.h): np.minimum(m,shifted(g,a,d*s,9.0),out=m)
    return m
def fields(h,band):
    g=Grid((-0.042,-0.106,0.408),(0.100,0.024,0.536),h); S=lambda o: sdf(g,*mesh_arrays(o),band=band)
    val=np.minimum.reduce([S(o) for o in VAL]); return g,S(O["LV_wall"]),S(O["RV_wall"]),S(O["septum"]),val,np.minimum.reduce([S(o) for o in PL]+[S(O["mitral-cords"])]),np.minimum.reduce([S(o) for o in PR]+[S(O["tricuspid-cords"])])
EPS=0.0003
ml=lambda m,g: m.sum()*g.h**3*1e6
def tri(a,p):
    q=g.index(p); i=np.clip(np.floor(q).astype(int),0,np.array(g.n)-2); f=q-i; r=0
    for dx in (0,1):
        for dy in (0,1):
            for dz in (0,1): r=r+a[i[:,0]+dx,i[:,1]+dy,i[:,2]+dz]*np.where(dx,f[:,0],1-f[:,0])*np.where(dy,f[:,1],1-f[:,1])*np.where(dz,f[:,2],1-f[:,2])
    return r
g=Grid((-0.042,-0.106,0.408),(0.100,0.024,0.536),0.0006); AT_=["heart_left_ventricle","heart_right_ventricle","mitral_valve","tricuspid_valve","pulmonary_valve"]
with bpy.data.libraries.load(out+"/atlas.blend") as (a_,b_): b_.objects=list(AT_)
A_=dict(zip(AT_,b_.objects)); [bpy.context.scene.collection.objects.link(o) for o in A_.values()]; bpy.context.view_layer.update(); hu={k:sdf(g,*hull([A_[k]]),band=12) for k in AT_[2:]}; sh={k:sdf(g,*mesh_arrays(A_[k]),band=8)<0 for k in AT_[:2]}; bpy.data.batch_remove(list(A_.values()))
I0=[g.o[i]+np.arange(g.n[i])*g.h for i in range(3)]; Xm=(I0[0]-0.0261)[:,None,None]*0.493+(I0[1]+0.0145)[None,:,None]*-0.754+(I0[2]-0.4746)[None,None,:]*-0.433
def hollow(s): return ~flood(~s)&~s
room={"mitral":hollow(sh["heart_left_ventricle"]|(Xm<0.004))|(hu["mitral_valve"]<0),"tricuspid":hollow(sh["heart_right_ventricle"]|(hu["tricuspid_valve"]<0)|(hu["pulmonary_valve"]<0))|(hu["tricuspid_valve"]<0)}
for k,m in room.items():
    D=blur(dist_from_mask(g,m,band=16),1.5); G_=np.gradient(D,g.h)
    for o in [o for o in O if o.name==k+"-cords" or (o.name.startswith(k+"-valve_") and o.name[-1] in "0123")]:
        v=co(o); d0=tri(D,v); gap=0.0008 if "cords" in o.name else 0.0
        for _ in range(14): d=tri(D,v); n=np.stack([tri(a_,v) for a_ in G_],1); n/=np.linalg.norm(n,axis=1)[:,None]+1e-9; v=v-n*np.clip(d+gap,0,0.004)[:,None]*0.6
        d1=tri(D,v); o.data.vertices.foreach_set("co",v.astype(np.float32).ravel()); o.data.update(); print("  %-20s outside its chamber: %.1f%% of points, worst %.1f mm; after %.1f%%, %.1f mm"%(o.name,100*(d0>0.0003).mean(),1000*d0.max(),100*(d1>0.0003).mean(),1000*d1.max()))
tick("cords and leaflets kept inside")
g,LV,RV,SE,VA,CL,CR=fields(0.0006,14); tick("fine fields")
with bpy.data.libraries.load(out+"/atlas.blend") as (a_,b_): b_.objects=["aortic_valve"]
AR_=b_.objects[0]; bpy.context.scene.collection.objects.link(AR_); bpy.context.view_layer.update(); HA=sdf(g,*hull([AR_]),band=14); bpy.data.objects.remove(AR_,do_unlink=True)
def smin(a,b,k): h=np.clip(0.5+0.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
rc=np.array((17.5,-42.8,508.3))*MM; ax=np.array((-.13,.59,.80)); ax/=np.linalg.norm(ax); I_=[g.o[i]+np.arange(g.n[i])*g.h-rc[i] for i in range(3)]; x_,y_,z_=I_[0][:,None,None],I_[1][None,:,None],I_[2][None,None,:]
h_=(x_*ax[0]+y_*ax[1]+z_*ax[2]).astype(np.float32); r_=np.sqrt(np.maximum(x_**2+y_**2+z_**2-h_**2,0)).astype(np.float32); mx=lambda *q: np.maximum.reduce(q)
v0=[ml(RV<0,g),ml(SE<0,g)]; F_=np.minimum(RV,SE); sleeve=mx((r_-0.0140-0.42*np.maximum(-h_-0.0010,0))*0.92,-(h_+0.0125),h_-0.0012,-(HA-0.0003)); U=smin(F_,sleeve,0.006)
e_=np.cross(ax,(0,0,1.0)); e_/=np.linalg.norm(e_); f_=np.cross(ax,e_); ph_=np.arctan2(x_*f_[0]+y_*f_[1]+z_*f_[2],x_*e_[0]+y_*e_[1]+z_*e_[2]); away=np.abs((ph_-math.radians(104)+np.pi)%(2*np.pi)-np.pi); open_=np.clip((away-math.radians(55))/math.radians(35),0,1)          # 0 on the side of the aorta
smax=lambda a,b,k: -smin(-a,-b,k)
cone=(h_-(0.0014-0.72*np.maximum(r_-0.0134,0))).astype(np.float32); cone=np.where(r_<0.030,cone-(1-open_)*0.008,-0.02); U=smax(U,cone,0.0035); del ph_,away,open_                                         # no ledge: the muscle thins out against the trunk
hol=(F_<0)|(h_>-0.0065)|(h_<-0.0185); hol=~flood(~hol)&~hol&(r_<0.0145); lum=dist_from_mask(g,hol,band=14); full=dist_from_mask(g,(U<0)|hol,band=14)          # the atlas's own hollow just below the ring, and the sleeve without any hollow
lum=np.minimum(lum,mx((r_-0.0132-0.62*(h_+0.0095))*0.85,h_+0.0090,-(h_+0.0185),full+0.0030)); print("  way out of the right ventricle: %.2f cm3 of sleeve taken out of it"%ml((U<0)&(lum<0)&(h_<-0.0095),g)); wo=np.minimum(smin(lum,mx(r_-0.0129,-(h_+0.0095)),0.0015),mx(r_-0.0132,-(h_+0.0095),h_+0.0024)); U=mx(U,-wo); del hol,lum,full          # it stays open and widens evenly to the ring; at least 3 mm of wall are left where it is widened
# between this way and the root of the aorta (its shape by rule, as in s11 and s12) the atlas leaves no muscle: a thin wall is put there
ac_=np.array((9.3,-27.7,497.5))*MM; aa_=np.array((-.56,-.07,.83)); aa_/=np.linalg.norm(aa_); e1_=rc-ac_; e1_=e1_-(e1_@aa_)*aa_; e1_/=np.linalg.norm(e1_); p_=(x_+rc[0]-ac_[0],y_+rc[1]-ac_[1],z_+rc[2]-ac_[2]); dot=lambda v: p_[0]*v[0]+p_[1]*v[1]+p_[2]*v[2]; ha=(dot(aa_)*1000).astype(np.float32); ra=np.sqrt(np.maximum((p_[0]**2+p_[1]**2+p_[2]**2)*1e6-ha**2,0)).astype(np.float32); th=np.arctan2(dot(np.cross(aa_,e1_)),dot(e1_))
RA_=np.maximum(ra-(10.9-0.85*np.clip((ha-6)/6,0,1)+2.4*np.maximum(np.sin(np.pi*np.clip((ha+6)/18,0,1)),0)**1.2*(0.5-0.5*np.cos(3*th)))+0.5*np.clip(ha-12,0,None),-6.6-ha).astype(np.float32)*MM; v1=ml(U<0,g); U=smin(U,mx(0.0110-r_,r_-0.0142,RA_-0.0013,np.minimum(r_-0.0127,-(RA_+0.0004)),h_+0.0022,-(h_+0.0140)),0.0012); print("  thin wall between it and the root of the aorta: %.2f cm3"%(ml(U<0,g)-v1)); np.savez(out+"/outlet.npz",o=np.array(g.o),h=g.h,v=np.maximum(wo,-U).astype(np.float32)); del ha,ra,th,RA_,wo
zone=mx(r_-0.0185,-(h_+0.0100)); half=(RV-SE)/2; near=mx(r_-0.028,-(h_+0.026),h_-0.014)<0
RV=np.where(near,mx(U,half,-(zone-0.00015)),RV); SE=np.where(near,mx(U,np.minimum(-half,zone)),SE); print("  sleeve: right wall %.2f -> %.2f, core %.2f -> %.2f cm3"%(v0[0],ml(RV<0,g),v0[1],ml(SE<0,g)))
core=np.minimum.reduce([SE,VA,CL,CR]); tick("sleeve round the pulmonary ring")
def way(v): v=np.array(v); L=np.linalg.norm(v); return v/L,L
WAYS_L=[np.array(PT.PAGE[k][PT.LEFT])*MM for k in("explode","wide")]; WAYS_R=(np.array(PT.PAGE["explode"]["right-ventricle"])*MM,); ha,hd,hc=PT.PAGE["turn"][PT.LEFT]; ha,hc=np.array(ha)/np.linalg.norm(ha),np.array(hc)*MM                    # where the walls go when the heart is taken apart: on a phone, on a wide screen
def swing(p,off,step):                                                        # the left wall opens like a lid while it moves out: its points on the way, a small step at a time
    q=p-hc; a=(q@ha)[:,None]*ha; c=q-a; s=np.cross(ha,c); w=math.radians(hd)
    for t in np.linspace(0,1,int((w*np.linalg.norm(c,axis=1).max()+np.linalg.norm(off))/step)+1)[1:]: yield hc+a+c*math.cos(w*t)+s*math.sin(w*t)+off*t
def aheadL(a,near,off):                                                       # the nearest anything of a comes to each point of the wall on that way
    k=np.argwhere(near); m=np.full(len(k),9.0,np.float32); n=np.array(g.n)
    for x in swing(g.pts(k),off,1.5*g.h): i=np.round(g.index(x)).astype(int); q=((i>=0)&(i<n)).all(1); m[q]=np.minimum(m[q],a[tuple(i[q].T)])
    r=np.full_like(a,9.0); r[tuple(k.T)]=m; return np.minimum(r,0.0084)
AL=np.minimum.reduce([aheadL(core,LV<0.0015,v) for v in WAYS_L]); AR=np.minimum.reduce([ahead(g,core,*way(v)) for v in WAYS_R]); AL,AR=blur(AL,1.5),blur(AR,1.5); tick("two sweeps")
LV2=np.maximum(LV,-(AL+EPS)); RV2=np.maximum(RV,-(AR+EPS)); give=np.minimum(np.maximum(LV,AL+EPS),np.maximum(RV,AR+EPS)); 
sept2=np.minimum(SE,give)
print("  volumes cm3: LV %.2f -> %.2f, RV %.2f -> %.2f, septum %.2f -> %.2f"%(ml(LV<0,g),ml(LV2<0,g),ml(RV<0,g),ml(RV2<0,g),ml(SE<0,g),ml(sept2<0,g)))
new=[]
for nm,a,k in (("LV2",LV2,1),("RV2",RV2,1),("core2",sept2,1)):
    o=to_mesh(g,blur(a,0.6),nm); np_=keep_biggest(o,keep=k); apply(o,"SMOOTH",factor=0.5,iterations=3); smooth(o); stats(o,nm+" (pieces before %d)"%np_); new.append(o)
tick("meshes")
def tri(a,p):
    q=g.index(p); i=np.clip(np.floor(q).astype(int),0,np.array(g.n)-2); f=q-i; r=0
    for dx in (0,1):
        for dy in (0,1):
            for dz in (0,1): r=r+a[i[:,0]+dx,i[:,1]+dy,i[:,2]+dz]*np.where(dx,f[:,0],1-f[:,0])*np.where(dy,f[:,1],1-f[:,1])*np.where(dz,f[:,2],1-f[:,2])
    return r
def inside(p): return ((p>g.o)&(p<g.o+np.array(g.n)*g.h)).all(1)
def cross(nm,P,B,way_):
    d0=tri(B,P); w=np.zeros(len(P))
    for q in way_(P): k=inside(q); w[k]=np.maximum(w[k],np.minimum(d0[k],0)-tri(B,q[k]))
    print("  %-46s over 0.8 mm deeper: %.2f%%  worst %.2f mm"%(nm,100*(w>0.0008).mean(),1000*w.max()),flush=True)
C2=np.minimum.reduce([sdf(g,*mesh_arrays(new[2]),band=14),VA,CL,CR])
lid=lambda v: lambda P: swing(P,v,0.0012); off=lambda v: lambda P: (P+way(v)[0]*s for s in np.arange(0.001,way(v)[1],0.001))
for nm,o,W,w_ in [("LV wall as cut",O["LV_wall"],core,lid(v)) for v in WAYS_L]+[("LV wall, clear path",new[0],C2,lid(v)) for v in WAYS_L]+[("RV wall as cut",O["RV_wall"],core,off(v)) for v in WAYS_R]+[("RV wall, clear path",new[1],C2,off(v)) for v in WAYS_R]:
    P=co(o)[::9]; cross(nm+" against the core",P,W,w_)
[cross("RV clear path against the LV at rest",co(new[1])[::9],sdf(g,*mesh_arrays(new[0]),band=14),off(v)) for v in WAYS_R]; tick("crossings")
m1=mat("wall",hexc("#9a5f50"),0.55); m2=mat("core",hexc("#7d4a40"),0.55); lf=mat("leaflet2",hexc("#e9d8b6"),0.42); cd=mat("cord2",hexc("#efe6d2"),0.4)
for o,m in ((new[0],m1),(new[1],m1),(new[2],m2)): o.data.materials.append(m)
setup(res=(760,760),samples=24,hdr=hdr,strength=0.9); sun(-35,50,2); LC=[O["mitral-cords"],O["tricuspid-cords"]]
C=[new[2]]+VAL+PL+PR+LC
shot(out+"/e_core_front.png",C,az=-10,el=12); shot(out+"/e_shut.png",C+new[:2],az=12,el=10); shot(out+"/e_shut_top.png",C+new[:2],az=0,el=60); shot(out+"/e_core_top.png",C,az=0,el=75)
bpy.ops.wm.save_as_mainfile(filepath=out+"/clear.blend"); tick("pictures")
