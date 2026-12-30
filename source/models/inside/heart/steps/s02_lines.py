# centre lines from the atlas's thread-like vessel meshes: geodesic bins along the tube, centroid of each bin piece
import numpy as np, sys, json
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
d=np.load(sys.argv[1]+"/atlas.npz")
names=[k[:-2] for k in d.files if k.endswith("_v")]
want=["left_coronary_artery","left_anterior_descending_artery","diagonal_branch_of_anterior_descending_branch_of_left_coronary_artery","diagonal_branch_of_left_anterior_descending_artery","left_marginal_branch","right_coronary_artery","right_marginal_artery","right_posterior_descending_artery","coronary_sinus","great_cardiac_vein","middle_cardiac_vein","small_cardiac_vein","posterior_vein_of_left_ventricle","oblique_vein_of_left_atrium","anterior_cardiac_vein"]
res={}
for n in want:
    v=d[n+"_v"].astype(float)*1000; f=d[n+"_f"]
    e=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); w=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1)+1e-9
    G=coo_matrix((w,(e[:,0],e[:,1])),shape=(len(v),)*2).tocsr(); G=G.maximum(G.T)
    nc,lab=connected_components(G,directed=False); sizes=np.bincount(lab)
    out=[]
    for c in np.argsort(-sizes):
        idx=np.where(lab==c)[0]
        if len(idx)<12: continue
        ext=v[idx].max(0)-v[idx].min(0)
        if np.linalg.norm(ext)<3: continue
        a=idx[0]; D=dijkstra(G,directed=False,indices=a); a=idx[np.argmax(np.where(np.isfinite(D[idx]),D[idx],-1))]; D=dijkstra(G,directed=False,indices=a)
        L=D[idx].max(); step=1.0; b=(D[idx]/step).astype(int); nodes=[]; 
        sub=G[idx][:,idx]
        prev=None; pieces=[]
        for k in range(b.max()+1):
            m=np.where((b==k))[0]
            if len(m)<3: continue
            # join bins k..k for connectivity
            nb,lb=connected_components(sub[m][:,m],directed=False); 
            for q in range(nb):
                mm=m[lb==q]
                if len(mm)<3: continue
                p=v[idx[mm]].mean(0); r=np.median(np.linalg.norm(v[idx[mm]]-p,axis=1)); pieces.append((k,*p,r,len(mm)))
        P=np.array(pieces); multi=np.mean(np.bincount(P[:,0].astype(int))>1)
        out.append(dict(verts=int(len(idx)),length=float(L),pieces=P.tolist(),multi=float(multi)))
    res[n]=out
    print("%-72s comps %2d kept %d | "%(n,nc,len(out))+"; ".join("L %.0f mm, r med %.2f, bins with >1 piece %.0f%%, from (%.0f,%.0f,%.0f) to (%.0f,%.0f,%.0f)"%(o["length"],np.median([p[4] for p in o["pieces"]]),100*o["multi"],*o["pieces"][0][1:4],*o["pieces"][-1][1:4]) for o in out))
json.dump(res,open(sys.argv[1]+"/cl.json","w"))
