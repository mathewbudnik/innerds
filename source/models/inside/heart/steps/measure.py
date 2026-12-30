# the audit table's harder measurements, written once so that builder and auditor measure the same way.  Lengths in mm, body axes.
# run on the finished heart:  tools/blender-run.sh --python models/inside/heart/steps/measure.py -- "$PWD/models/inside/heart/steps" <work folder>
import bpy, bmesh, math, sys, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
M=np.array((26.1,-14.5,474.6)); A=np.array((71.4,-83.8,434.8)); AX=(A-M)/np.linalg.norm(A-M)          # mitral ring centre, apex, long axis [S36]
FR={"aortic":((-.56,-.07,.83),(9.3,-27.7,497.5)),"pulmonary":((-.13,.59,.80),(17.5,-42.8,508.3)),"mitral":((.493,-.754,-.433),(23.5,-16.1,474.4)),"tricuspid":((.73,-.67,-.11),(-3.5,-47.9,459.4))}
def tree(objs):
    bm=bmesh.new()
    for o in objs: me=o.data.copy(); me.transform(o.matrix_world); bm.from_mesh(me); bpy.data.meshes.remove(me)
    t=BVHTree.FromBMesh(bm); bm.free(); return t
def hits(t,p,d,far=200.0):
    """distances (mm) at which the ray meets the surface"""
    out=[]; o=Vector(p)*0.001; d=Vector(d).normalized(); go=0.0
    while go<far*0.001:
        h=t.ray_cast(o+d*go,d,far*0.001-go)
        if h[0] is None: break
        go+=h[3]+1e-6; out.append(go*1000)
    return out
def inside_len(h): return sum(b-a for a,b in zip(h[::2],h[1::2]))
def ring(n):
    n=np.array(n,float)/np.linalg.norm(n); u=np.cross(n,(0,0,1.0) if abs(n[2])<0.95 else (1.0,0,0)); u/=np.linalg.norm(u); return n,u,np.cross(n,u)
def around_axis(t,frac,k=72):
    """rays square to the long axis at a share `frac` of its length -> length inside the solid, distance to its near face"""
    c=M+(A-M)*frac; _,u,w=ring(AX); r=[]
    for a in np.linspace(0,2*np.pi,k,endpoint=False):
        d=math.cos(a)*u+math.sin(a)*w; h=hits(t,c,d,120); r.append((inside_len(h) if len(h)>1 else np.nan, h[0] if h else np.nan))
    return np.array(r)
def skin_wall(o,others):
    """thickness under the outer skin: from vertices that see open air, straight in to the first way out"""
    t=tree([o]); q=tree(others) if others else None; r=[]
    for v in o.data.vertices:
        p=np.array(v.co)*1000; n=np.array(v.normal)
        if hits(t,p+n*0.05,n,40) or (q and hits(q,p+n*0.05,n,40)): continue
        h=hits(t,p-n*0.05,-n,40)
        if h: r.append(h[0])
    return np.array(r)
def leak(objs,frame,R,step=0.5):
    """area of the straight holes through a shut valve, mm2: rays along the flow on a grid over the ring that meet no leaflet"""
    ax,c=FR[frame]; n,u,w=ring(ax); t=tree(objs); k=0; m=0
    for a in np.arange(-R,R,step):
        for b in np.arange(-R,R,step):
            if a*a+b*b<R*R: m+=1; k+=not hits(t,np.array(c)+a*u+b*w-n*30,n,60)
    return k*step*step,m*step*step
def box(objs):
    p=np.concatenate([np.array([o.matrix_world@v.co for v in o.data.vertices]) for o in objs])*1000; return p.min(0),p.max(0)
def tube_width(o,p,n,k=48):
    """outside width of a vessel at p, square to n: rays outward from the middle, last way out; the middle is found from the hits"""
    n,u,w=ring(n); t=tree([o]); p=np.array(p,float); ds=[math.cos(a)*u+math.sin(a)*w for a in np.linspace(0,2*np.pi,k,endpoint=False)]
    for _ in range(4):
        r=[(lambda h:h[-1] if h else np.nan)(hits(t,p,d,40)) for d in ds]; q=np.array([p+x*d for x,d in zip(r,ds)]); p=np.nanmean(q,0)
    r=np.linalg.norm(q-p,axis=1); return 2*np.nanmean(r),2*np.nanmin(r),2*np.nanmax(r),p
def rim(o,p,n,tol=0.9):
    """wall at a cut end lying in the plane (p, n): for every point of the outer edge the way to the nearest point of the inner one; median, and the outer edge's mean width"""
    n=np.array(n,float)/np.linalg.norm(n); v=np.array([o.matrix_world@x.co for x in o.data.vertices])*1000; m=(np.abs((v-np.array(p))@n)<tol)&(np.linalg.norm(v-np.array(p),axis=1)<22); v=v[m]; c=v.mean(0); r=np.linalg.norm(v-c-((v-c)@n)[:,None]*n,axis=1); mid=(r.max()+r.min())/2; o_,i_=v[r>mid],v[r<=mid]
    return np.median([np.linalg.norm(i_-x,axis=1).min() for x in o_]),2*np.linalg.norm(o_-c,axis=1).mean(),len(v)
def loops(o,p,R):
    """is there a hole through a wall near p? share of 200 rays from p to points on a small sphere that never meet o"""
    t=tree([o]); g=np.random.default_rng(1).normal(size=(200,3)); g/=np.linalg.norm(g,axis=1)[:,None]; return np.mean([not hits(t,p,d,R) for d in g])
def fat_sites(fat,walls):
    """mean height of the fat over the muscle's outer skin at S5's seven sites: from every outer face straight out to the fat's surface, nothing there counts as 0; weighted by area"""
    tf=tree([fat]); tw=tree(list(walls.values())); out={}
    for side,o in walls.items():
        R=[]
        for f in o.data.polygons:
            p=np.array(f.center)*1000; n=np.array(f.normal)
            if hits(tw,p+n*0.05,n,40): continue                                          # not the outside
            h=hits(tf,p+n*0.02,n,16); R.append((*p,*n,f.area,h[-1] if h else 0.0))
        R=np.array(R); x,y,z,nx,ny,nz,w,t=R.T
        S={"rv-front":(ny<-0.7)&(z<485),"rv-side":(nx<-0.6)&(z<485),"rv-under":nz<-0.7,"rv-outflow":(z>490)&(ny<-0.5)} if side=="right" else {"lv-front":(ny<-0.6)&(nx<0.6),"lv-side":nx>0.75,"lv-under":nz<-0.7}
        for k,m in S.items(): out[k]=(float((w[m]*t[m]).sum()/w[m].sum()),float((w[m]*(t[m]>0.3)).sum()/w[m].sum()))
    return out
if __name__=="__main__":
    a=sys.argv[sys.argv.index("--")+1:]; sys.path[:0]=[a[0],a[0]+"/.."]; from tl import *; from vox import *; import parts as PT
    F=a[1]; bpy.ops.wm.open_mainfile(filepath=F+"/parts_a.blend"); O=bpy.data.objects; W3=("left-ventricle","right-ventricle","interventricular-septum")
    for v,R in(("aortic",9.0),("pulmonary",11.0),("mitral",17.0),("tricuspid",20.0)): print(v,"valve: straight holes %.1f of %.0f mm2"%leak([O[v+"-valve"]],v,R),flush=True)
    b=box([O[n] for n in W3]); print("ventricles, box",(b[1]-b[0]).round(1)); b=box([q for q in O if q.type=="MESH"]); print("everything, box",(b[1]-b[0]).round(1))
    tl_,tr_,tc_=tree([O[W3[0]]]),tree([O[W3[1]]]),tree([O[W3[2]]])
    for f in(.35,.5,.65):
        x,c=around_axis(tl_,f),around_axis(tc_,f); L=np.isfinite(x[:,0])&~np.isfinite(c[:,0]); S=np.isfinite(c[:,0])&~np.isfinite(x[:,0]); print("at %.2f of the long axis: left wall median %.1f mm, septum median %.1f mm"%(f,np.median(x[L,0]),np.median(c[S,0])))
    w=skin_wall(O["right-ventricle"],[O[W3[0]],O[W3[2]]]); print("right ventricle's wall p10 %.1f p25 %.1f median %.1f p75 %.1f mm"%tuple(np.percentile(w,[10,25,50,75])))
    for n in("right-atrium-front","right-atrium-back","left-atrium"): w=skin_wall(O[n],[]); print(n,"wall p10 %.1f median %.1f p90 %.1f mm"%tuple(np.percentile(w,[10,50,90])))
    # the fat, at the seven places where S5 measured it
    G=np.load(F+"/grid.npz"); o,h=G["o"],float(G["h"]); at=lambda k,p: (lambda A: A[tuple(np.clip(np.round((p-o)/h).astype(int),0,np.array(A.shape)-1).T)].astype(float))(np.load(F+"/f_%s.npy"%k)); tf=tree([O["surface-fat"]]); P=[];N=[];A_=[]
    for n in W3: q=O[n].data.polygons; P+=[np.array(x.center)*1000 for x in q]; N+=[np.array(x.normal) for x in q]; A_+=[x.area for x in q]
    P,N,A_=np.array(P),np.array(N),np.array(A_); dv,rv,lv=at("Dv",P),at("Drvb",P),at("Dlvb",P); gx=np.array([at("Dv",P+np.eye(3)[k]*1.2)-at("Dv",P-np.eye(3)[k]*1.2) for k in range(3)]).T; ok=(np.abs(dv)<0.8)&((gx*N).sum(1)>0.5*np.linalg.norm(gx,axis=1)); R_=ok&(np.abs(rv)<1.4)&(lv>4); L_=ok&(np.abs(lv)<1.4)&(rv>4); x,y,z=P.T; nx,ny,nz=N.T
    for k,m,s in(("RV front",R_&(ny<-.7)&(z<485),(1.2,1.3)),("RV side",R_&(nx<-.6)&(z<485),(2.8,2.2)),("RV underside",R_&(nz<-.7),(.2,.6)),("RV outflow",R_&(z>490)&(ny<-.5),(.9,1.2)),("LV front",L_&(ny<-.6)&(nx<.6),(.7,1.3)),("LV side",L_&(nx>.75),(.3,.8)),("LV underside",L_&(nz<-.7),(.1,.6))):
        j=np.flatnonzero(m); t=np.array([(lambda q:q[-1] if q else 0.0)(hits(tf,P[i]+N[i]*0.02,N[i],16)) for i in j]); w=A_[j]; print("fat %-13s mean %.2f mm, covers %.0f%% (S5: %.1f +- %.1f)"%(k,(w*t).sum()/w.sum(),100*(w*(t>.3)).sum()/w.sum(),*s),flush=True)
    # do the parts run into one another on their way out? 0.8 mm deeper than at rest counts
    ID=lambda n:{"aortic-root":"aortic-valve","aortic-sinuses":"aorta","pulmonary-root":"pulmonary-valve"}.get(n,n.split("@")[0]); ALL=[q.name for q in O if q.type=="MESH" and q.name!="surface-fat" and not q.name.endswith("-cords")]; V={n:co(O[n])*1000 for n in ALL}; g=Grid((-0.062,-0.102,0.400),(0.096,0.046,0.600),0.0008); grp={p:k for k,v in PT.GROUPS.items() for p in v}
    def field(ns):
        q=np.full(g.n,0.0084,np.float32)
        for n in ns: np.minimum(q,sdf(g,*mesh_arrays(O[n]),band=10),out=q)
        return q
    def deep(q,p): i=np.round(g.index(p*MM)).astype(int); ok=((i>=0)&(i<np.array(g.n))).all(1); d=np.zeros(len(p)); d[ok]=np.clip(-q[tuple(i[ok].T)]*1000,0,None); return d
    PG=PT.PAGE; mv=lambda n,wide: np.array((wide and (PG["wide"].get(ID(n)) or PG["wide"].get(grp[ID(n)]))) or PG["explode"].get(ID(n)) or PG["explode"].get(grp[ID(n)]) or (0,0,0),float)
    def way(n,p,d,t):                                                             # where its points are when it is a share t of the way out; a group with a turn swings on its hinge meanwhile, as in the viewer
        if grp[ID(n)] not in PG["turn"]: return p+d*t
        a,w,c=PG["turn"][grp[ID(n)]]; a,c=np.array(a)/np.linalg.norm(a),np.array(c); q=p-c; u=(q@a)[:,None]*a; w=math.radians(w)*t; return c+u+(q-u)*math.cos(w)+np.cross(a,q-u)*math.sin(w)+d*t
    for wide in(0,1):
        gone=set()
        for st in(PT.GREAT,PT.ATRIA,PT.RIGHT,PT.LEFT):
            m=[n for n in ALL if grp[ID(n)]==st]; q=field([n for n in ALL if n not in gone and n not in m]); bad=tot=0; per=[]
            for n in m:
                p=V[n][::3]; d=mv(n,wide); r0=deep(q,p); w=np.zeros(len(p)); k=max(1,int(np.linalg.norm(d)/1.2),200*(st in PG["turn"]))
                for s in range(1,k+1): w=np.maximum(w,deep(q,way(n,p,d,s/k))-r0)
                bad+=(w>.8).sum(); tot+=len(p)
                if (w>.8).mean()>.002: per.append("%s %.1f%%, worst %.1f mm"%(n,100*(w>.8).mean(),w.max()))
            gone|=set(m); print("lift %s %-16s %.2f%% of %d points touch |"%(("phone","wide ")[wide],st,100*bad/tot,tot)," ; ".join(per),flush=True)
