import numpy as np
def normals_of(v,f):
    c=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); n=np.stack([np.bincount(f.ravel(),np.repeat(c[:,k],3),len(v)) for k in range(3)],1); return n/np.linalg.norm(n,axis=1,keepdims=True).clip(1e-12)
