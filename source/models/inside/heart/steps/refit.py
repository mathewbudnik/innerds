# a whole round tube from a vessel whose wall is only partly there: march along it, fit the outside slice by slice, loft
from tl import *
def faces(o):
    me=o.data; n=np.empty(len(me.polygons)*3); a=np.empty(len(me.polygons)); c=np.empty(len(me.polygons)*3); me.polygons.foreach_get("normal",n); me.polygons.foreach_get("area",a); me.polygons.foreach_get("center",c); return c.reshape(-1,3)*1000,n.reshape(-1,3),a*1e6
def axis_of(n,a): w,v=np.linalg.eigh((n*a[:,None]).T@n); return v[:,0]                     # the direction the wall's normals avoid
def frame(a): e=np.cross(a,(0.0,0.0,1.0)) if abs(a[2])<0.9 else np.cross(a,(1.0,0.0,0.0)); e/=np.linalg.norm(e); return e,np.cross(a,e)
def circle(p,w):
    A=np.stack([2*p[:,0],2*p[:,1],np.ones(len(p))],1)*w[:,None]; b=(p**2).sum(1)*w; x=np.linalg.lstsq(A,b,rcond=None)[0]; return x[:2],math.sqrt(max(x[2]+x[0]**2+x[1]**2,1e-6))
def march(o,start,axis=None,R0=None,step=1.5,win=2.5,least=0.30,keep=(0.8,1.25)):
    """centre, axis, radius and share of the circle that has wall, from `start` (mm) both ways"""
    c,n,ar=faces(o); a0=np.array(axis,float) if axis is not None else axis_of(n,ar); a0/=np.linalg.norm(a0); res={0:[],1:[]}
    for way,sg in ((0,1),(1,-1)):
        x=np.array(start,float); a=a0*sg; R=R0
        for it in range(200):
            d=(c-x)@a; q=c-x-d[:,None]*a; rr=np.linalg.norm(q,axis=1); m=(np.abs(d)<win)&(rr<(1.6*R if R else 25)); m2=(np.abs(d)<win*2)&(rr<(1.6*R if R else 25))
            if m.sum()<20: break
            if it: a_=axis_of(n[m2],ar[m2]); a_=a_*np.sign(a_@a); a=a+0.35*(a_-a) if a_@a>0.8 else a; a/=np.linalg.norm(a)
            e1,e2=frame(a); P=np.stack([(c[m]-x)@e1,(c[m]-x)@e2],1); N=np.stack([n[m]@e1,n[m]@e2],1); w=np.sqrt(ar[m])
            z,r=circle(P,w)
            for _ in range(3):
                out_=((P-z)*N).sum(1)>0                                                 # the outer skin only
                if out_.sum()<12: break
                z,r=circle(P[out_],w[out_])
            if R: r=float(np.clip(r,0.85*R,1.15*R))
            if R0: r=float(np.clip(r,keep[0]*R0,keep[1]*R0))
            th=np.arctan2(*(P[out_]-z).T[::-1]); cov=len(np.unique(((th+np.pi)/(2*np.pi)*36).astype(int)%36))/36
            if cov<least: break
            x=x+z[0]*e1+z[1]*e2; R=r; res[way].append((x.copy(),a*sg,r,cov)); x=x+a*step
    s=res[1][::-1]+res[0][1:]; C=np.array([q[0] for q in s]); return C,np.array([q[1] for q in s]),np.array([q[2] for q in s]),np.array([q[3] for q in s])
def gsm(x,s):
    x=np.asarray(x,float); n=len(x); i=np.arange(n)[:,None]; w=np.exp(-0.5*((i-i.T)/s)**2)
    if x.ndim==1: x=x[:,None]
    o=np.empty_like(x)
    for k in range(n):                                                                 # local straight line, so that ends are not pulled in
        A=np.stack([np.ones(n),np.arange(n)-k],1)*np.sqrt(w[k])[:,None]; o[k]=np.linalg.lstsq(A,x*np.sqrt(w[k])[:,None],rcond=None)[0][0]
    return o.squeeze()
def course(C,R,s=3.0,before=0,after=0,step=1.0,down=None):
    C=gsm(C,s); R=gsm(R,s); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]; T=np.arange(-before,t[-1]+after+1e-6,step); P=np.stack([np.interp(T,t,C[:,i]) for i in range(3)],1); r=np.interp(T,t,R); k=min(4,len(C)-1); d0=(C[k]-C[0])/np.linalg.norm(C[k]-C[0]); d1=(C[-1]-C[-1-k])/np.linalg.norm(C[-1]-C[-1-k])
    d0=d0 if down is None else np.array(down,float); P[T<0]=C[0]+T[T<0][:,None]*d0; m=T>t[-1]; P[m]=C[-1]+(T[m]-t[-1])[:,None]*d1; return P,r
def loft(name,P,r,wall=None,seg=40,hold=None):
    """tube with a wall and square cut ends (wall in mm, one number or one for each point), or a closed solid (wall None); with hold (points in mm -> is it in the muscle?) each side of its first end begins where the muscle takes hold of it"""
    n=len(P); tg=np.gradient(P,axis=0); tg/=np.linalg.norm(tg,axis=1)[:,None]; e=frame(tg[0])[0]; V=[]; F=[]; E=[]
    for i in range(n): e=e-tg[i]*(e@tg[i]); e/=np.linalg.norm(e); E.append((e.copy(),np.cross(tg[i],e)))
    th=np.arange(seg)*2*np.pi/seg; ring=lambda i,rad: P[i]+rad*(np.cos(th)[:,None]*E[i][0]+np.sin(th)[:,None]*E[i][1]); L=[0,1] if wall is not None else [0]; wl=np.broadcast_to(0.0 if wall is None else wall,n)
    if hold is not None:
        a_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; E1,E2=np.array([x[0] for x in E]),np.array([x[1] for x in E]); at=lambda A,s: np.stack([np.interp(s,a_,A[:,j]) for j in range(3)],1); side=lambda s,rad: at(P,s)+rad[:,None]*(np.cos(th)[:,None]*at(E1,s)+np.sin(th)[:,None]*at(E2,s))
        x=np.arange(0,13,0.5); h=np.stack([hold(side(np.full(seg,q),np.interp(np.full(seg,q),a_,r)+0.8)) for q in x]); lead=np.where(h.any(0),x[h.argmax(0)],x[-1]); lead=np.maximum(lead-0.7,0)
        for _ in range(4): lead=np.minimum(lead+0.8,(np.roll(lead,1)+2*lead+np.roll(lead,-1))/4)
        fade=max(10.0,2.4*lead.max()); print("    %s: its sides begin %.1f to %.1f mm along it"%(name,lead.min(),lead.max())); ring=lambda i,rad: (lambda s: side(s,rad-r[i]+np.interp(s,a_,r)))(a_[i]+lead*max(0,1-a_[i]/fade)**2)
    for s in L: V+=[ring(i,r[i]-(wl[i] if s else 0)) for i in range(n)]
    V=np.concatenate(V); q=lambda s,i,k: s*n*seg+i*seg+k%seg
    for s in L:
        for i in range(n-1):
            for k in range(seg): f=[q(s,i,k),q(s,i,k+1),q(s,i+1,k+1),q(s,i+1,k)]; F.append(f if not s else f[::-1])
    if wall is not None:
        for k in range(seg): F.append([q(0,0,k+1),q(0,0,k),q(1,0,k),q(1,0,k+1)]); F.append([q(0,n-1,k),q(0,n-1,k+1),q(1,n-1,k+1),q(1,n-1,k)])
    else: F+= [[q(0,0,k) for k in range(seg)][::-1],[q(0,n-1,k) for k in range(seg)]]
    me=bpy.data.meshes.new(name); me.from_pydata((V*MM).tolist(),[],F); me.update(); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o)
    if wall is not None: me.attributes.new("zone","FLOAT","POINT").data.foreach_set("value",np.r_[np.zeros(n*seg),np.ones(n*seg)].astype(np.float32))          # 0 outside, 1 inside
    bm=bmesh.new(); bm.from_mesh(me)
    if bm.calc_volume(signed=True)<0: bmesh.ops.reverse_faces(bm,faces=bm.faces); bm.to_mesh(me)
    bm.free(); return o
