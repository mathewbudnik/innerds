import sys; sys.path.insert(0,sys.argv[sys.argv.index("--")+1]); from tl import *; from vox import *
here,out,hdr=args()[:3]
bpy.ops.wm.open_mainfile(filepath=out+"/atlas.blend"); O=bpy.data.objects
T=time.time()
def tick(s): 
    global T; print("TIME %-40s %.2fs"%(s,time.time()-T),flush=True); T=time.time()
g=Grid((-0.032,-0.099,0.415),(0.089,0.013,0.530),0.0005); print("grid",g.n,"%.1fM voxels"%(np.prod(g.n)/1e6))
lv=sdf(g,*mesh_arrays(O["heart_left_ventricle"]),band=10); rv=sdf(g,*mesh_arrays(O["heart_right_ventricle"]),band=10); tick("2 mesh->sdf")
sp=sdf(g,*mesh_arrays(O["interventricular_septum"]),band=10)
hm=[sdf(g,*hull([O[n]]),band=4) for n in ("mitral_valve","aortic_valve","tricuspid_valve","pulmonary_valve")]; hl=np.minimum(sdf(g,*hull([O["mitral_valve"],O["aortic_valve"]]),band=4),0) if False else None; tick("septum and 5 plugs")
def cavity(shell,plugs):
    solid=shell<0
    for p in plugs: solid=solid|(p<0)
    ext=flood(~solid); return ~ext&~solid
X=np.stack(np.meshgrid(*[g.o[i]+np.arange(g.n[i])*g.h for i in range(3)],indexing="ij"),-1); M=np.array([26.1,-14.5,474.6])*MM; AX=np.array([0.493,-0.754,-0.433]); base=((X-M)@AX-0.004).astype(np.float32); del X   # below the ring plane only
lvc=cavity(lv,[base]); rvc=cavity(rv,hm[2:]); tick("flood fill, 2 cavities")
print("cavity volumes ml: LV %.1f RV %.1f (space inside the valve plugs not counted)"%(lvc.sum()*g.h**3*1e6,rvc.sum()*g.h**3*1e6))
inrv=lambda p:(p<0)
rvbody=(rv<0)|rvc|(hm[2]<0)|(hm[3]<0); lvbody=(lv<0)|lvc|(hm[0]<0)|(hm[1]<0)
np.savez_compressed(out+"/cav.npz",lvc=np.packbits(lvc),rvc=np.packbits(rvc),n=np.array(g.n),o=g.o,h=g.h)
Drv=dist_from_mask(g,rvbody,band=170); Dlv=dist_from_mask(g,lvbody,band=170); allb=dist_from_mask(g,rvbody|lvbody,band=60); tick("3 distance fields")
fl=blur(Drv+allb,2.0)                              # <0: this bit of the left wall is nearer to the right ventricle than to the outside air: septal
gr=grad(blur(Drv,4.0)); gl=grad(blur(Dlv,4.0)); cr=blur(sum(a*b for a,b in zip(gr,gl)),3.0); tick("cut fields")   # <0: this side of the right ventricle faces the left one
eps=0.00005
LVf=np.maximum(lv,-fl); LVs=np.maximum(lv,fl)
RVf=np.maximum(rv,-cr*0.002); RVs=np.maximum(rv,cr*0.002)
core=np.minimum(np.minimum(LVs,RVs),np.maximum(sp,np.maximum(np.minimum(Drv,1),-1)-0.0008))   # atlas septum only where it lies at the RV body, to fill the slit
core=np.minimum(LVs,RVs); slit=np.maximum(sp,np.maximum(Dlv-0.0012,Drv-0.0012)); core=np.minimum(core,slit); tick("booleans")
mu=mat("mu",(0.72,0.45,0.38),0.45); obs=[]
for n,a in (("LV_wall",LVf),("RV_wall",RVf),("septum",core)):
    o=to_mesh(g,a,n,mat=mu); k=keep_biggest(o); smooth(o); s=stats(o,n+" (pieces before %d)"%k); obs.append(o)
tick("3 meshes out")

src={n:bvh(O[n]) for n in ("heart_left_ventricle","heart_right_ventricle")}
for o,sn,tg in ((obs[0],"heart_left_ventricle",(16000,9000,6000)),(obs[1],"heart_right_ventricle",(16000,10000,7000)),(obs[2],None,(16000,10000,7000))):
    for tr in tg:
        d=dup(o,o.name+"_%d"%tr); apply(d,"SMOOTH",factor=0.5,iterations=3); apply(d,"DECIMATE",ratio=tr/ sum(len(p.vertices)-2 for p in d.data.polygons)); smooth(d)
        b=bvh(d); fb=bvh(o); v=co(o); r=np.random.default_rng(0).choice(len(v),4000,replace=False); e=np.array([b.find_nearest(Vector(v[i]))[3] for i in r])*1000
        me=d.data; ed=np.array([(me.vertices[a].co-me.vertices[c].co).length for a,c in (x.vertices for x in me.edges)])*1000
        print("DECIM %-16s tris %6d edge median %.2f mm | distance of the dense surface from it: mean %.3f p95 %.3f max %.3f mm"%(o.name,len(me.polygons),np.median(ed),e.mean(),np.percentile(e,95),e.max()))
bpy.data.batch_remove([o for o in O if o.name.split("_")[0] not in ("LV","RV","septum")])
bpy.ops.wm.save_as_mainfile(filepath=out+"/cut.blend")
setup(res=(700,700),samples=24,hdr=hdr,strength=0.9); sun(-35,50,2)
L,R,S=obs
D=[O["LV_wall_9000"],O["RV_wall_10000"],O["septum_10000"]]; shot(out+"/cut_dec.png",D); shot(out+"/cut_dec_sept.png",[D[2]],az=-35,el=5); shot(out+"/cut_all.png",obs); shot(out+"/cut_sept_front.png",[S],az=-35,el=5); shot(out+"/cut_sept_left.png",[S],az=125,el=5)
shot(out+"/cut_rv_out.png",[R],az=-20,el=10); shot(out+"/cut_rv_in.png",[R],az=150,el=5); shot(out+"/cut_lv_in.png",[L],az=-60,el=5); shot(out+"/cut_lv_out.png",[L],az=70,el=10)
