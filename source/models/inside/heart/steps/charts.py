# UV charts for organic meshes: grow regions of like-facing triangles (on smoothed normals), seams between them, unwrap, pack
from tl import *
import heapq
def _arr(o):
    me=o.data; me.calc_loop_triangles(); n=len(me.polygons); f=np.empty(n*3,np.int64); me.polygons.foreach_get("vertices",f); f=f.reshape(-1,3); v=co(o)*1000
    N=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); a=np.linalg.norm(N,axis=1); return v,f,N/(a[:,None]+1e-12),a/2,v[f].mean(1)
def _adj(f):
    e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),1); t=np.tile(np.arange(len(f)),3); k=np.lexsort((e[:,1],e[:,0])); e,t=e[k],t[k]; s=(e[1:]==e[:-1]).all(1); return t[:-1][s],t[1:][s],e[:-1][s]
def charts(o,dev=60.0,smooth_it=14,most=40,small=0.02,zone=None):
    """face -> chart number. dev: how far (degrees) a triangle's smoothed normal may turn from its chart's mean"""
    v,f,N,A,C=_arr(o); i,j,_=_adj(f); n=len(f); S=N.copy(); w=A[:,None]
    for _ in range(smooth_it):
        q=S*w; np.add.at(q,i,S[j]*w[j]); np.add.at(q,j,S[i]*w[i]); S=q/(np.linalg.norm(q,axis=1)[:,None]+1e-12)
    nb=[[] for _ in range(n)]
    for a,b in zip(i.tolist(),j.tolist()): nb[a].append(b); nb[b].append(a)
    size=math.sqrt(A.sum()); lim=math.cos(math.radians(dev)); L=np.full(n,-1)
    if zone is not None: nb=[[y for y in nb[x] if zone[y]==zone[x]] for x in range(n)]      # charts never cross from skin to lining
    comp=np.full(n,-1); k=0                                             # loose pieces first: each gets its own seeds
    for s in range(n):
        if comp[s]>=0: continue
        st=[s]; comp[s]=k
        while st:
            x=st.pop()
            for y in nb[x]:
                if comp[y]<0: comp[y]=k; st.append(y)
        k+=1
    seeds=[]                                                            # two per loose piece, back to back: a closed piece with no seam cannot be unwrapped
    for c in range(k):
        m=np.flatnonzero(comp==c); q=int(m[np.argmax(A[m])]); seeds.append(q)
        if len(m)>3: r=m[m!=q]; seeds.append(int(r[np.argmin(S[r]@S[q]-0.05*np.linalg.norm(C[r]-C[q],axis=1)/size)]))   # on a flat piece: the farthest one
    def grow(seeds,mean,cen):
        L[:]=-1; h=[]
        for c,s in enumerate(seeds): heapq.heappush(h,(0.0,s,c))
        Sl=S.tolist(); Cl=C.tolist(); ml=mean.tolist(); cl=cen.tolist()
        while h:
            d,x,c=heapq.heappop(h)
            if L[x]>=0: continue
            L[x]=c; m=ml[c]; z=cl[c]
            for y in nb[x]:
                if L[y]<0:
                    s=Sl[y]; p=Cl[y]; heapq.heappush(h,(max(d,(1-(s[0]*m[0]+s[1]*m[1]+s[2]*m[2])))+0.02*math.dist(p,Cl[x])/size,y,c))
    def refit():
        m=np.zeros((len(seeds),3)); z=np.zeros((len(seeds),3)); ar=np.zeros(len(seeds)); np.add.at(m,L,S*w); np.add.at(z,L,C*w); np.add.at(ar,L,A); m/=np.linalg.norm(m,axis=1)[:,None]+1e-12; return m,z/(ar[:,None]+1e-12),ar
    mean=S[seeds]; cen=C[seeds]
    while True:
        for _ in range(2):
            grow(seeds,mean,cen); mean,cen,ar=refit(); dv=(S*mean[L]).sum(1); d2=1-dv+0.05*np.linalg.norm(C-cen[L],axis=1)/size
            for c in range(len(seeds)): m=np.flatnonzero(L==c); seeds[c]=int(m[np.argmin(d2[m])])
        bad=dv<lim; bad[seeds]=False                                       # a face that already is a seed cannot start a second chart
        if not bad.any() or A[bad].sum()<0.01*A.sum() or len(seeds)>=most: break
        seeds.append(int(np.argmin(np.where(bad,dv,9)))); mean=np.vstack([mean,S[seeds[-1]]]); cen=np.vstack([cen,C[seeds[-1]]])
    stuck=set()
    while True:                                                        # small charts join the neighbour they share the longest edge with
        ar=np.bincount(L,A,minlength=len(seeds)); live=np.flatnonzero(ar>0); own=np.full(len(seeds),-1); own[L]=comp; two=np.bincount(own[live],minlength=k)
        ok=[c for c in live if two[own[c]]>2 and c not in stuck]
        if not ok: break
        c=ok[int(np.argmin(ar[ok]))]
        if ar[c]>small*A.sum(): break
        m=(L[i]==c)^(L[j]==c)
        if not m.any(): stuck.add(c); continue
        o_=np.where(L[i][m]==c,L[j][m],L[i][m]); L[L==c]=np.bincount(o_).argmax()
    _,L=np.unique(L,return_inverse=True); return L
def unwrap(o,L,layer="bake",method="ANGLE_BASED"):
    me=o.data; u=me.uv_layers.get(layer) or me.uv_layers.new(name=layer); me.uv_layers.active=u; u.active_render=True
    bm=bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    for e in bm.edges: e.seam=bool(len(e.link_faces)!=2 or L[e.link_faces[0].index]!=L[e.link_faces[1].index])
    bm.to_mesh(me); bm.free(); active(o); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); r=bpy.ops.uv.unwrap(method=method,margin=0.0); bpy.ops.object.mode_set(mode="OBJECT"); return r
def folded(q,L):
    """triangles whose middle lies on another triangle of their own chart: the chart overlaps itself there"""
    out=np.zeros(len(q),bool); o_=np.argsort(L,kind="stable"); cut=np.flatnonzero(np.diff(L[o_]))+1
    for m in np.split(o_,cut):
        c=q[m].mean(1); t=q[m]; s=np.sign((t[:,1,0]-t[:,0,0])*(t[:,2,1]-t[:,0,1])-(t[:,1,1]-t[:,0,1])*(t[:,2,0]-t[:,0,0]))
        for a in range(0,len(m),400):
            p=c[a:a+400,None]; k=np.ones((p.shape[0],len(m)),bool)
            for i in range(3): u,v=t[:,i],t[:,(i+1)%3]; k&=((v[:,0]-u[:,0])*(p[:,:,1]-u[:,1])-(v[:,1]-u[:,1])*(p[:,:,0]-u[:,0]))*s>0
            out[m[a:a+400]]=k.sum(1)>1
    return out
def fair(o,L,rounds=20,layer="bake"):
    """unwraps; a chart that comes out much coarser in one place than in another (a lobe, a ridge, a tube) or overlaps itself is halved, until all get their share of the picture"""
    v,f,N,A,C=_arr(o); i,j,_=_adj(f); S=N.copy(); w=A[:,None]; size=math.sqrt(A.sum())
    for _ in range(6): q=S*w; np.add.at(q,i,S[j]*w[j]); np.add.at(q,j,S[i]*w[i]); S=q/(np.linalg.norm(q,axis=1)[:,None]+1e-12)
    X=np.concatenate([S,C*(1.5/size)],1); nb=[[] for _ in f]
    for a,b in zip(i.tolist(),j.tolist()): nb[a].append(b); nb[b].append(a)
    for r in range(rounds):
        unwrap(o,L,layer); uv=np.empty(len(f)*6); o.data.uv_layers[layer].data.foreach_get("uv",uv); q=uv.reshape(-1,3,2); a=q[:,1]-q[:,0]; b=q[:,2]-q[:,0]; ua=np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2; n=L.max()+1; d=np.sqrt(ua/(A+1e-9)); m=np.sqrt(np.bincount(L,ua,n)/(np.bincount(L,A,n)+1e-9)); low=d<0.6*m[L]; fold=folded(q,L); bad=np.bincount(L[low],A[low],n); k=np.flatnonzero(((bad>1.5)&(bad>0.02*np.bincount(L,A,n)))|(np.bincount(L[fold],A[fold],n)>0.2))
        if r==rounds-1 or not len(k): break
        for c in k.tolist():
            m_=np.flatnonzero(L==c)
            if len(m_)<8: continue
            x=X[m_]; s0=m_[np.argmax(((x-x.mean(0))**2).sum(1))]; s1=m_[np.argmax(((x-X[s0])**2).sum(1))]; h=[(0.0,int(s0),c),(0.0,int(s1),n)]; done={}
            while h:
                t,y,g=heapq.heappop(h)
                if y in done: continue
                done[y]=g
                for z in nb[y]:
                    if z not in done and L[z]==c: heapq.heappush(h,(t+float(np.linalg.norm(X[z]-X[y])),z,g))
            for y,g in done.items(): L[y]=g
            n+=1
        _,L=np.unique(L,return_inverse=True)
    print("    %-34s %3d charts, %.1f%% of it too coarse, %.1f mm2 overlap"%(o.name,L.max()+1,100*A[low].sum()/A.sum(),A[fold].sum()),flush=True); return L
def pack(objs,margin,shape="CONCAVE"):
    for x in bpy.context.view_layer.objects: x.select_set(False)
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active=objs[0]; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(rotate=True,margin_method="FRACTION",margin=margin,shape_method=shape); bpy.ops.object.mode_set(mode="OBJECT")
def quality(objs,px,layer="bake"):
    """fill of the texture, pixels per mm, and per triangle: the longer over the shorter stretch, and its density against the mean"""
    U=0; R=0; an=[]; de=[]; W=[]; per={}
    for o in objs:
        v,f,N,A,C=_arr(o); uv=np.empty(len(f)*6); o.data.uv_layers[layer].data.foreach_get("uv",uv); q=uv.reshape(-1,3,2)*px; a=q[:,1]-q[:,0]; b=q[:,2]-q[:,0]; e1=v[f[:,1]]-v[f[:,0]]; e2=v[f[:,2]]-v[f[:,0]]; x1=np.linalg.norm(e1,axis=1)+1e-9; x2=(e1*e2).sum(1)/x1; y2=2*A/x1+1e-9
        J=np.stack([a/x1[:,None],(b-a*(x2/x1)[:,None])/y2[:,None]],2); s=np.linalg.svd(J,compute_uv=False); ua=np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/2; U+=ua.sum(); R+=A.sum(); an.append(s[:,0]/(s[:,1]+1e-9)); de.append(np.sqrt(ua/(A+1e-9))); W.append(A); per[o.name]=math.sqrt(ua.sum()/A.sum())
    an,de,W=map(np.concatenate,(an,de,W)); k=np.argsort(an); cw=np.cumsum(W[k])/W.sum(); p=lambda q: an[k][min(len(k)-1,np.searchsorted(cw,q))]
    m=math.sqrt(U/R); return dict(fill=U/px/px,px_per_mm=m,aniso50=p(.5),aniso95=p(.95),over2=float(W[an>2].sum()/W.sum()),dens_lo=float(W[de<m/2].sum()/W.sum()),dens_hi=float(W[de>m*2].sum()/W.sum()),per_lo=min(per.values()),per_hi=max(per.values()))
