# Both atria and the great veins, after plan-tests/t20_veins.py. Each vein is filled to a solid on its own fine grid and seated in its atrium with a fillet that hugs it.
# New here: lobes along the free edges of both auricles and comb-like ridges inside the front of the right atrium (both by rule: the atlas draws plain cones), a clean ring
# round the mitral valve, the left auricle as a part of its own, and room for the new coronary courses. Meshes stay dense; s12 thins them out.
import sys; sys.path.insert(0,sys.argv[sys.argv.index("--")+1]); from tl import *; from vox import *; from refit import *
here,out=args()[:2]; sys.path.insert(0,here+"/.."); import parts as PT; WAY=lambda p:[np.array(PT.PAGE[k][p])*MM for k in("explode","wide")]; bpy.ops.wm.open_mainfile(filepath=out+"/ra.blend"); O=bpy.data.objects; T=time.time()
def tick(s):
    global T; print("TIME %-40s %.1fs"%(s,time.time()-T),flush=True); T=time.time()
def gr(lo,hi,h): return Grid(np.array(lo)*MM,np.array(hi)*MM,h*MM)
def xyz(g): I=[g.o[i]+np.arange(g.n[i])*g.h for i in range(3)]; return I[0][:,None,None],I[1][None,:,None],I[2][None,None,:]
def plane(g,p,n): X,Y,Z=xyz(g); n=np.array(n,float); n/=np.linalg.norm(n); return ((X-p[0]*MM)*n[0]+(Y-p[1]*MM)*n[1]+(Z-p[2]*MM)*n[2]).astype(np.float32)
def rod(g,p,n,r): X,Y,Z=xyz(g); h=plane(g,p,n); return (np.sqrt(np.maximum((X-p[0]*MM)**2+(Y-p[1]*MM)**2+(Z-p[2]*MM)**2-h*h,0))-r*MM).astype(np.float32),h
def S(g,o,b=16): return sdf(g,*mesh_arrays(o),band=b)
def smin(a,b,k): k=np.maximum(k,1e-6); h=np.clip(0.5+0.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def fill(g,o,ends,thr=0.0003):
    """a double-skinned tube -> one solid with the tube's outside; beyond each end plane counts as solid while the outside is flooded"""
    sol=S(g,o)<thr
    for e in ends: sol=sol|(plane(g,*e)>0)
    b=~flood(~sol)
    for e in ends: b&=plane(g,*e)<0
    return dist_from_mask(g,b,band=16)+thr
def h_t(g): return rod(g,(-3.5,-47.9,459.4),(.73,-.67,-.11),30)[1]*1000          # mm past the ring of the tricuspid valve, toward the apex
RC,RA=np.array((17.5,-42.8,508.3)),(np.array((9.3,-27.7,497.5)),np.array((-.56,-.07,.83))/np.linalg.norm((-.56,-.07,.83)))
def root_of(g):                                                                # the outside of the root of the aorta, its shape by rule, as in s06 and s12
    r,h=rod(g,*RA,0); r,h=r*1000,h*1000; e=RC-RA[0]; e=e-(e@RA[1])*RA[1]; e/=np.linalg.norm(e); th=np.arctan2(plane(g,RA[0],np.cross(RA[1],e)),plane(g,RA[0],e)); b=np.clip((h+6)/18,0,1)
    return np.maximum(r-(10.9-0.85*np.clip((h-6)/6,0,1)+2.4*np.maximum(np.sin(np.pi*b),0)**1.2*(0.5-0.5*np.cos(3*th)))+0.5*np.clip(h-12,0,None),-6.6-h).astype(np.float32)*MM
FO,FF=np.array((0.5,-9.9,477.6)),np.array((-.753,-.675,-.36)); FF/=np.linalg.norm(FF); F1=np.cross(FF,(0,0,1.0)); F1/=np.linalg.norm(F1); F2=np.cross(FF,F1)
def tri(F,g,p): q=np.clip(g.index(p*MM),0,np.array(g.n)-1.001); j=q.astype(int); w=q-j; return sum(F[j[...,0]+a,j[...,1]+b,j[...,2]+c]*(w[...,0] if a else 1-w[...,0])*(w[...,1] if b else 1-w[...,1])*(w[...,2] if c else 1-w[...,2]) for a in(0,1) for b in(0,1) for c in(0,1))
def fossa(g):                                                                  # the oval fossa, 15 by 14 mm. Height over the middle of its floor, toward the right atrium; two ways along it; way outside its outline, all in mm. BK: where the back of the wall runs there, on a raster of 0.5 mm; the floor lies in line with it and swells it by 0.8 mm at most
    t,a,b=(plane(g,FO,v)*1000 for v in(FF,F1,F2)); d=(np.sqrt((a/7.0)**2+(b/7.5)**2)-1)*7.25; i,j=(np.clip((x+14)*2,0,len(BK)-1.001) for x in(a,b)); m,n=i.astype(int),j.astype(int); i,j=i-m,j-n
    return t-(BK[m,n]*(1-i)*(1-j)+BK[m+1,n]*i*(1-j)+BK[m,n+1]*(1-i)*j+BK[m+1,n+1]*i*j)+0.8*sst(d,1.5,-5)-0.75,a,b,d
sst=lambda x,a,b:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
def smax(a,b,k): return -smin(-a,-b,k)
def ringcut(g,U,c,ax,r0,r1,lab):                                               # the rim round a valve: cut square to the valve where nearly all of it still stands, instead of leaving the atlas's torn edge
    r,h=rod(g,c,ax,0); n,u,w=(lambda a:(a,*(lambda e:(e,np.cross(a,e)))(np.cross(a,(0,0,1.0))/np.linalg.norm(np.cross(a,(0,0,1.0))))))(np.array(ax)/np.linalg.norm(ax)); X_,Y_,Z_=xyz(g); th=np.arctan2((X_-c[0]*MM)*w[0]+(Y_-c[1]*MM)*w[1]+(Z_-c[2]*MM)*w[2],(X_-c[0]*MM)*u[0]+(Y_-c[1]*MM)*u[1]+(Z_-c[2]*MM)*u[2]); m=(U<0)&(r>r0*MM)&(r<r1*MM)&(np.abs(h)<0.012); k=((th[m]+np.pi)/(2*np.pi)*48).astype(int)%48; top=np.full(48,-9.0); np.maximum.at(top,k,h[m]*1000); x=float(np.percentile(top[top>-9],32)); print("  rim round the %s ring: reaches %s mm past the ring, cut at %.1f"%(lab,np.percentile(top[top>-9],[5,18,50,90]).round(1),x)); return np.where(r<(r1+6)*MM,np.maximum(U,h-x*MM),U).astype(np.float32)
def seat(W,V,k,dive=0.0008): return np.maximum.reduce([smin(W,V+0.0002,k),W-0.9*k,-(V+dive)]).astype(np.float32)                 # the wall grows a fillet round the vessel, dives under its skin and ends in the middle of its wall: they meet where two smooth faces cross, not along a feathered edge
def width(g,V,z):                                                             # mean width of a solid at a height, from its area
    a=(V[:,:,int(round((z*MM-g.o[2])/g.h))]<0).sum()*(g.h*1000)**2; return 2*math.sqrt(a/math.pi)
def solidmesh(g,V,n): o=to_mesh(g,V,n); keep_biggest(o); return o
# ---- both caval veins: whole tubes fitted to the atlas's pierced ones, drawn on into the atrium
def fit(n,start,ax,R0,lo=None,hi=None,before=0,after=0,down=None,**k):                       # lo, hi: keep only slices whose centre lies in this range of z
    C,A,r,cov=march(O[n],start,ax,R0,**k); m=np.ones(len(C),bool)
    if lo is not None: m=(C[:,2]>lo)&(C[:,2]<hi)
    P,rr=course(C[m],r[m],before=before,after=after,down=down); print("  %-22s width %.1f to %.1f mm, wall present %.0f%% of the way round, course"%(n,2*rr.min(),2*rr.max(),100*cov[m].mean()),P[0].round(0),P[-1].round(0)); return P,rr
def part_of(P,r,f): m=f(P); return P[m],r[m]
Ps,rs=fit("superior_vena_cava",(-26,-20,524),(0,0,1),11,510,556,before=14); ms=loft("svc-solid",*part_of(Ps,rs,lambda p:(p[:,2]>498.7)))
Pi,ri=fit("inferior_vena_cava_a",(-22,-1,430),(0.1,-0.57,0.82),10,406,443,after=18); mi=loft("ivc-solid",*part_of(Pi,ri,lambda p:(p[:,2]<460))); print("  widths for the audit: upper vena cava at z 530 %.1f, lower one square to its axis at z 436 %.1f mm"%(2*rs[np.argmin(np.abs(Ps[:,2]-530))],2*ri[np.argmin(np.abs(Pi[:,2]-436))])); tick("caval solids")
# ---- pulmonary trunk and its two arteries, as one solid
gP=gr((-34,-64,490),(60,34,552),0.3); lp=[]
rc,ra_=np.array((17.5,-42.8,508.3)),np.array((-.13,.59,.80)); ra_=ra_/np.linalg.norm(ra_); C,A,r,cov=march(O["pulmonary_trunk"],(18,-34,520),(0,0.5,0.86),11); m=(C-rc)@ra_>8.5; C=np.vstack([[rc+ra_*t for t in(-5,-3.5,-2,-0.5,1,2.5,4,5.5)],C[m]]); r=np.r_[[13.2]*7,12.9,r[m]]; P,rr=course(C,r); print("  trunk from its valve ring: width %.1f to %.1f mm, course"%(2*rr.min(),2*rr.max()),P[0].round(0),P[-1].round(0)); print("  trunk, width every 3 mm from the ring:"," ".join("%.0f:%.1f"%((p-rc)@ra_,2*q) for p,q in zip(P[::3],rr[::3]))); P_tr=P; lp.append(S(gP,loft("s_trunk",P,rr),20))
for n_,st,ax,R0,be in (("pulmonary_artery_R",(-8,-8,524),(-1,0.1,0),8.5,9),("pulmonary_artery_L",(32,2,532),(0.76,0.64,-0.13),8,0)): P,rr=fit(n_,st,ax,R0,before=be); print("    mean width %.1f mm"%(2*rr[len(rr)//4:].mean())); lp.append(S(gP,loft("s_"+n_,P,rr),20)); P_r,P_l=(P,None) if n_[-1]=="R" else (P_r,P)
PA_=blur(smin(smin(lp[0],lp[1],0.003),lp[2],0.003),1.0); q_=xyz(gP); w_=np.clip((0.022-np.sqrt(sum((q_[i]-P_tr[-1][i]*MM)**2 for i in range(3))))/0.006,0,1).astype(np.float32); cl_=np.minimum(PA_,dist_from_mask(gP,dist_from_mask(gP,PA_<0,band=24)<0.0045,band=24)+0.0045); print("  creases filled at the fork: %.2f cm3"%(((PA_*(1-w_)+cl_*w_<0).sum()-(PA_<0).sum())*(gP.h*1000)**3/1000)); PA_=blur((PA_*(1-w_)+cl_*w_).astype(np.float32),1.5); del q_,w_,cl_          # where the three tubes meet no crease is left
# the ring of the trunk and the root of the aorta (its shape by rule, as in s12) would stand 4 mm deep in each other: here the trunk's wall gives way by half of that, in s12 the aorta by the other half
RA_=root_of(gP); h_a=rod(gP,*RA,0)[1]*1000; n0_=(PA_<0).sum(); PA_=np.maximum(PA_,np.where(h_a<22,(PA_-RA_)/2+0.00015,-1)).astype(np.float32); PA_=blur(dist_from_mask(gP,PA_<0,band=16),1.2); print("  the trunk gives %.2f cm3 to the root of the aorta"%((n0_-(PA_<0).sum())*(gP.h*1000)**3/1000)); del h_a,RA_
with bpy.data.libraries.load(out+"/aorta.blend") as (a_,b_): b_.objects=["aorta-solid"]
ao_=b_.objects[0]; bpy.context.scene.collection.objects.link(ao_); pa_=solidmesh(gP,PA_,"pa-solid"); bpy.context.view_layer.update(); tick("pulmonary trunk")
# ---- right atrium: fillets round both veins, mouth of the coronary sinus, opened along the crest
gR=gr((-50,-72,426),(14,6,535),0.4); X,Y,Z=xyz(gR); W=np.minimum(S(gR,O["ra-front"]),S(gR,O["ra-back"])); W=np.minimum(W,dist_from_mask(gR,W<0.001,band=16)+0.001)          # heals the groove of the first cut
s_,i_=S(gR,ms),S(gR,mi)
ks=(0.007*np.clip(1-np.abs(Z-0.504)/0.013,0,1)).astype(np.float32); ki=(0.008*np.clip(1-np.abs(Z-0.451)/0.014,0,1)).astype(np.float32); U=seat(seat(W,s_,ks),i_,ki,0.0007); Pv,rv=part_of(Pi[::2],ri[::2],lambda p:(p[:,2]>424)&(p[:,2]<453)); ie=int(np.argmax(Pv[:,2])); U=np.maximum(U,np.minimum(-i_,plane(gR,Pv[ie],Pv[ie]-Pv[abs(ie-2)])-0.0003))          # past the end of the lower vein no skin of the wall is left in its way
low=np.where(Z<0.4987,1.0,s_).astype(np.float32); acc=np.minimum.accumulate(low,axis=2); U=np.maximum(U,-(acc+0.0008))          # the vein leaves straight up: its mouth keeps clear all that its lower end sweeps
C0=np.load(out+"/courses.npz")
def swept(g,n_,d,L,upto=None):                                                  # a vessel and everything it would meet if the atrium above it left along d
    P,r=C0["P_"+n_],C0["r_"+n_]
    if upto: k=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]<upto; P,r=P[k],r[k]
    v=S(g,loft("sw",P[::2],r[::2]),20); d=np.array(d,float); L_=np.linalg.norm(d); d=d/L_; o=v.copy(); n=int(L/1.2)
    for k in range(1,n+1): sh=np.round(-d*k*1.2*MM/g.h).astype(int); q=np.full_like(v,v.max()); sl=lambda a,m:(slice(max(a,0),m+min(a,0)),slice(max(-a,0),m-max(a,0))); (x0,x1),(y0,y1),(z0,z1)=(sl(int(a),m) for a,m in zip(sh,v.shape)); q[x0,y0,z0]=v[x1,y1,z1]; np.minimum(o,q,out=o)
    return o
def fringe(g,E,pitch,rise,reach,seed):                                          # by rule: rounded lobes along a free edge, creases between them that run on down both faces; metres to grow outward
    E=np.array(E,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(E,axis=0),axis=1))]; t=np.arange(0,s[-1],0.25); P=np.stack([np.interp(t,s,E[:,i]) for i in range(3)],1); rng=np.random.default_rng(seed); b=[-2.0]
    while b[-1]<s[-1]+3: b.append(b[-1]+pitch*rng.uniform(0.5,1.9))
    b=np.array(b); am=rng.uniform(0.45,1.35,len(b)); lo=np.maximum(np.floor(g.index((P.min(0)-3*reach)*MM)).astype(int),0); hi=np.minimum(np.ceil(g.index((P.max(0)+3*reach)*MM)).astype(int),np.array(g.n)); ax=[(g.o[i]+np.arange(lo[i],hi[i])*g.h)*1000 for i in range(3)]; best=np.full([len(a) for a in ax],9e9,np.float32); at=np.zeros_like(best)
    for q,T_ in zip(P,t): d=(ax[0][:,None,None]-q[0])**2+(ax[1][None,:,None]-q[1])**2+(ax[2][None,None,:]-q[2])**2; m=d<best; best[m]=d[m]; at[m]=T_
    d=np.sqrt(best); wav=at+0.9*np.sin(d*0.55)+0.5*np.sin(d*1.1+1); i=np.clip(np.searchsorted(b,wav.ravel()).reshape(wav.shape)-1,0,len(b)-2); x=np.clip((wav-b[i])/(b[i+1]-b[i]),0,1); lob=np.sin(np.pi*x)**0.55*am[i]
    end=np.clip((at-0.2)/5,0,1)*np.clip((s[-1]-0.2-at)/5,0,1); lob=lob*end+0.35*(1-end); D=np.zeros(g.n,np.float32); D[lo[0]:hi[0],lo[1]:hi[1],lo[2]:hi[2]]=(rise*(lob-0.35)*np.exp(-(d/reach)**2)+0.42*rise*(lob-0.62)*end*np.exp(-(d/(2.6*reach))**2))*MM; return D
def grow(U,C,D): return np.maximum(np.minimum(U,C)-D,-C)                          # the outside grows, the hollow stays
def dent(U,C,V,wall=1.4,gap=0.2):                                               # the outside gives way to V, the hollow behind it moves back, the wall stays
    solid=np.minimum(U,C); so=np.maximum(solid,-(V-gap*MM)); C2=np.where(V<(wall+gap+1.5)*MM,np.maximum(C,so+wall*MM),C); return np.maximum(so,-C2),C2      # only near the vessel: the mouths stay open
disc,h=rod(gR,(-3.5,-47.9,459.4),(.73,-.67,-.11),30); disc=np.maximum(np.maximum(disc,-(h+0.0065)),h-0.012); sol=(U<0.0003)|(s_<0)|(acc<0)|(i_<0)|(disc<0); print("  right atrium with its veins in place, no gap closed, holds %.1f mL"%((~flood(~sol)&~sol).sum()*(gR.h*100)**3)); cav=~flood(~sol)&~sol; C=dist_from_mask(gR,cav,band=24); print("  right atrium holds %.1f mL"%(cav.sum()*(gR.h*100)**3))
RAE=[(-6,-46,516),(-3.5,-51.5,511.5),(-4,-54,506.5),(-6,-56.5,501.5),(-9.5,-59,496),(-13.5,-61,490.5),(-18,-63,485),(-22,-64.5,479)]; U=grow(U,C,fringe(gR,RAE,5.6,2.6,4.2,3)); U=grow(U,C,0.7*fringe(gR,[(-24,-39,513.5),(-17,-43,514),(-11,-46,514.5),(-7,-47.5,514)],5.2,2.4,4.0,12)); U,C=dent(U,C,np.minimum.reduce([S(gR,ao_),S(gR,pa_),root_of(gR)]),gap=0.35)
v4=np.minimum.reduce([swept(gR,"right-coronary",(0,0,1),0)]+[swept(gR,"right-coronary",d,6,upto=32) for d in WAY("right-atrium-front")]); sf=S(gR,ms,46); cap=((Z-0.5125)*0.8+np.where(sf<0.005,sf*0.55,0.00275-(sf-0.005)*1.15)).astype(np.float32); U,C=dent(U,C,v4); a0=(C<0).sum(); U,C=dent(U,C,0.0002-cap); print("  spur in front of the upper vena cava lowered to a collar, the hollow gives up %.1f mL"%((a0-(C<0).sum())*(gR.h*100)**3)); cav=C<0; print("  right atrium after giving way to the right coronary: %.1f mL"%(cav.sum()*(gR.h*100)**3))
cs=C0["P_great-vein"][-1]; d=cs-C0["P_great-vein"][-4]; d/=np.linalg.norm(d); at_=lambda F,p: F[tuple(np.round(gR.index(np.array(p)*MM)).astype(int).T)]; ln=cs+np.arange(-6,6,0.1)[:,None]*d; ce=ln[int(np.argmax(at_(C,ln)<0.0010))]; Cb=blur(C,2.0); n_=-np.array([at_(Cb,ce+e)-at_(Cb,ce-e) for e in np.eye(3)*1.2]); n_/=np.linalg.norm(n_); np.savez(out+"/sinus.npz",c=ce,n=n_)
print("  coronary sinus opens at",ce.round(1),"looking along",d.round(2),"%.0f degrees askew to the wall there, %.1f mm before the end of its course"%(math.degrees(math.acos(d@n_)),(cs-ce)@d)); Vx=S(gR,loft("sinus-end",np.vstack([C0["P_great-vein"][-24:],cs+np.arange(1,15)[:,None]*0.6*d]),np.r_[C0["r_great-vein"][-24:],np.full(14,C0["r_great-vein"][-1])])); pn=plane(gR,ce,n_)
ax_=plane(gR,ce,d); so_=np.minimum(U,C); so_=smin(so_,np.maximum.reduce([Vx-0.0010*np.sqrt(np.clip(1-(np.clip(-ax_-0.0024,0,None)/0.0014)**2,0,1)),pn-0.0035,-(ax_+0.0038)]),0.003); U=np.maximum(so_,-C); full=dist_from_mask(gR,(U<0)|(C<0)|(i_<0),band=12); cm=np.maximum.reduce([Vx+0.0003,pn-0.008,np.where(pn>0,full+0.0020,-1)]).astype(np.float32); U=np.maximum(U,-cm); op=blur(dist_from_mask(gR,dist_from_mask(gR,U<0,band=10)<-0.0007,band=10)-0.0007,0.6); U=np.where((np.sqrt((X-ce[0]*MM)**2+(Y-ce[1]*MM)**2+(Z-ce[2]*MM)**2)<0.013)&(pn>-0.0005),np.maximum(U,op),U).astype(np.float32); del full,Cb,op          # the muscle of the atrium reaches 4 mm out over the sinus, hugs it and ends in a round lip; the vein ends 1 mm inside the wall, cut off level with it (s12), and from there on the way is open
q=C0["P_small-vein"].astype(float); a_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; down=np.array((.321,-.383,-.866)); so_=np.minimum(U,C); t_=np.arange(0,5,0.1); cv_=np.array([np.max(np.where(at_(so_,p+t_[:,None]*down)<0,t_+0.1,0)) for p in q]); w_=np.clip((a_-0.5)/3,0,1)*np.clip((19-a_)/4,0,1); li=(np.ravel(gsm(np.where(cv_>0,cv_+0.5,0)*w_,4))*w_)[:,None]; q=q+li*down; m=a_<22; q[m]=gsm(q,2)[m]*np.clip(a_[m]/1.5,0,1)[:,None]+q[m]*(1-np.clip(a_[m]/1.5,0,1))[:,None]; np.savez(out+"/small.npz",P=q); print("  the small vein's last 19 mm are lifted by up to %.1f mm, so that it runs half sunk over the muscle into the sinus; before, the muscle hid it"%li.max())
sc,ic=np.array((-29.0,-19.4,502.3)),np.array((-25.4,-6.7,454.1)); u=sc-ic; u/=np.linalg.norm(u); n=np.array([-0.25,-0.965,-0.06]); n/=np.linalg.norm(n); crest=(np.array((-30,-35.5,508.0)),n)          # just in front of the upper vein's seat, behind the whole auricle
cut=plane(gR,*crest); er=dist_from_mask(gR,U<-0.0005,band=8); U2=np.maximum(U,er-0.0005); s2=(U2<0.0003)|(cm<0.0008)|(s_<0)|(acc<0)|(i_<0)|(disc<0); c2=~flood(~s2)&~s2; w2=c2.sum()*(gR.h*100)**3; print("  sheets thinner than 1 mm taken off the right atrium: %.2f cm3, it still holds %.1f mL"%(((U<0)&(U2>=0)).sum()*(gR.h*100)**3,w2)); U=U2 if w2>60 else U
wc=np.clip((Z-0.5035)/0.003,0,1)*np.clip((0.0065-sf)/0.002,0,1); so_=np.minimum(U,C); so_=(so_*(1-wc)+blur(so_,2.2)*wc).astype(np.float32); C=np.where(wc>0,np.maximum(C,so_+0.0013),C).astype(np.float32); U=np.maximum.reduce([so_,-C,-(s_+0.0008),-(acc+0.0008)])          # the collar round the upper vein, evened out
w_=((X-0.001*sc[0])*u[0]+(Y-0.001*sc[1])*u[1]+(Z-0.001*sc[2])*u[2])*1000; wob=1.1*np.sin(X*260+Z*90)+0.8*np.sin(Y*330-X*170+2)+0.5*np.sin(Z*520+Y*210); ph=(w_+wob)/4.3; tri_=np.abs(2*(ph-np.floor(ph))-1); fan=np.clip((cut*1000-1.5)/4,0,1)*np.clip((-h_t(gR)-7)/4,0,1); so_=np.minimum(U,C); C=C+(1.7*MM*np.clip(1.25*tri_-0.25,0,1)**0.8*fan).astype(np.float32); C=blur(C,0.7)
am=Ps[0]-Ps[4]; am/=np.linalg.norm(am); mo=np.maximum(S(gR,loft("svc-mouth",np.vstack([Ps[0]+am*(9-1.5*k) for k in range(9)]),np.full(9,rs[0]-1.7))),dist_from_mask(gR,(so_<0)|(s_<0)|(acc<0),band=12)+0.0015); print("  the mouth of the upper vena cava is opened by %.2f mL"%(((mo<0)&(C>0)&(s_>0)).sum()*(gR.h*100)**3)); C=smin(C,mo,0.0015).astype(np.float32); U=np.maximum(so_,-C)          # the atlas's wall juts half across the mouth of the upper vena cava: opened to the width of the vein. The comb: ridges 4 to 5 mm apart, up to 1.7 mm high, from the terminal crest round the front wall; the back wall stays smooth
U=blur(U,0.6); U=ringcut(gR,U,(-3.5,-47.9,459.4),(.73,-.67,-.11),17,28,"tricuspid")          # the atlas's atrium runs up in front of the upper vena cava as a thin spur to z 530; the cap above turns it into a collar with a whole wall
X,Y,Z=xyz(gR); dep=dist_from_mask(gR,(U<0)|(C<0)|(s_<0)|(i_<0)|(disc<0),band=24)          # depth under the outside
def joint(U,p,n,r,w):                                                         # atrium and vein are cut along one plane square to the vein (n leads out of the atrium): below it the atrium carries a short end of the vein's own wall, which runs over into it
    cy,h=rod(gR,p,n,r); ring=np.maximum.reduce([cy,-(cy+w*MM),h,-(h+0.0075)]); lum=np.maximum.reduce([cy+w*MM-0.8*np.clip(-h-0.004,0,0.008),h-0.002,-(h+0.013),dep+0.0025-9*np.clip(-cy-0.0015,0,1)]); U=smax(smin(U,ring,0.003),-lum,0.0012); top=np.interp(cy*1000,[-9,.1,1.3,3,6,10,14],[0,0,-1.6,-.4,2.5,9,30]).astype(np.float32)*MM; return np.maximum(U,np.where(h>-0.012,(h-top)*0.7,-0.02)).astype(np.float32)
k_s=int(np.argmin(np.abs(Ps[:,2]-506))); n_s=Ps[k_s+2]-Ps[k_s]; n_s/=np.linalg.norm(n_s); k_i=int(np.argmin(np.abs(Pi[:,2]-445.2))); n_i=Pi[k_i-2]-Pi[k_i]; n_i/=np.linalg.norm(n_i); U=joint(joint(U,Ps[k_s],n_s,rs[k_s],1.5),Pi[k_i],n_i,ri[k_i],1.4); np.savez(out+"/caval.npz",svc=np.array([Ps[k_s],n_s]),ivc=np.array([Pi[k_i],n_i]),r=np.array([rs[k_s],ri[k_i]])); print("  the upper vein is cut at",Ps[k_s].round(1),"square to",n_s.round(2),", the lower one at",Pi[k_i].round(1),"square to",n_i.round(2))
ih=np.maximum(dep,-U); c1=dist_from_mask(gR,dist_from_mask(gR,ih<0,band=12)<0.003,band=14)+0.003; c1=np.maximum(blur(np.maximum(np.minimum(c1,ih),dep+0.0017),7),dep+0.0017); w_=sst(cut*1000,4,0.5)*sst(-h_t(gR),6,10)*sst(-plane(gR,Pi[k_i],n_i)*1000,4,8)*sst(-plane(gR,Ps[k_s],n_s)*1000,4,8)*sst(Vx*1000,2,5.5); U=(U+w_*(np.maximum(dep,-c1)-np.maximum(dep,-ih))).astype(np.float32); print("  the back wall evened out: %.2f cm3 taken off, %.2f laid on"%(((ih>=0)&(U>=0)&(dep<0)).sum()*(gR.h*100)**3,((ih<0)&(U<0)).sum()*(gR.h*100)**3))          # behind the crest it is smooth (Gray 1918, p. 530): what the atlas leaves standing into the hollow as a finger or a leaf goes, its ledges run out over 5 mm and more; 1.7 mm of wall stay at least
w_=sst(np.sqrt((X+0.0015)**2+(Y+0.018)**2+(Z-0.452)**2)*1000,12,8)*sst(Vx*1000,1,2.5); fl=np.maximum(dist_from_mask(gR,dist_from_mask(gR,U<0,band=12)<0.002,band=12)+0.002,dep+0.0003); U=np.where(w_>0,U+w_*(blur(np.minimum(U,fl),1.5)-U),U).astype(np.float32); del ih,c1,fl          # the cleft beside the lip of the coronary sinus is filled
u_=np.arange(-14,14.1,0.5); v_=np.arange(-6,13,0.1); dp=blur(dep,1.5); BK=v_[np.argmax(tri(dp,gR,FO+u_[:,None,None,None]*F1+u_[None,:,None,None]*F2+v_[None,None,:,None]*FF)<0,2)]; k_=np.exp(-0.5*(np.arange(-9,10)/3)**2)
for _ in(0,1): BK=np.apply_along_axis(lambda x:np.convolve(np.pad(x,9,mode="edge"),k_/k_.sum(),mode="valid"),0,BK).T
t,a,b,d=fossa(gR); t0_=plane(gR,FO,FF)*1000; e=np.clip(d/7.25+1,0,1.5); near=(d<10)&(np.abs(t0_-2)<14); hi_=1.6*np.exp(-((d-4.2)/2.2)**2)*(0.55-0.45*(a+b)/(np.hypot(a,b)+1e-6)/1.4142)*sst(np.abs(t0_-2),13,8); H_=smin(blur(dist_from_mask(gR,(dep<-0.0001)&(U>0),band=16),1.0)+hi_*MM,np.maximum((0.8-(t-3*e**5)/np.sqrt(1+(2.07*e**4)**2))*MM,dep+0.0026*sst(d,0.8,2.8)),0.0022); U=np.where(near,U+(np.maximum(dp-0.0008*sst(d,1.5,-5),-H_)-U)*sst(d,9.9,7.5),U).astype(np.float32); U=blur(U,0.5); w_=sst(d,11,8)*sst(np.abs(t0_-2),14,11); U=(U+w_*(blur(U,1.4)-U)).astype(np.float32); print("  oval fossa: floor 1.5 mm thick, middle at",FO.round(1),"looking along",FF.round(2)); del H_,hi_,near,dp          # its floor is the one thin wall between the two atria (H34: 1.5 mm); from behind it lies in line with the wall, from inside sunk below a rounded rim, which stands highest above and in front
mu=solidmesh(gR,U,"ra-wall"); lk=(U<0.0003)|(cm<0.0008)|(s_<0)|(acc<0)|(i_<0)|(disc<0); print("  right atrium as finished, its mouths plugged, holds %.1f mL"%((~flood(~lk)&~lk).sum()*(gR.h*100)**3)); Cra,Ura=C,U; tick("right atrium")
tip=lambda x: 0.3+0.45*x; Pu,ru=part_of(Ps[k_s::2],rs[k_s::2],lambda p:p[:,2]<552); iu=0; svc=loft("superior-vena-cava",Pu,ru,wall=1.5); Pv,rv=part_of(Pi[k_i::-2][::-1],ri[k_i::-2][::-1],lambda p:p[:,2]>424); ie=len(Pv)-1; inner=lambda x,a,b: np.minimum(0.8+0.6*np.clip((b-x)/(b-a),0,1),tip(x)); ivc=loft("inferior-vena-cava",Pv,rv,wall=0.8+0.6*np.clip((17-np.linalg.norm(Pv-Pv[ie],axis=1))/5,0,1)); tick("caval walls")
in_=lambda g,f,p,d: (f<0.0004)&(plane(g,p,d)<0); lk=(U<0.0003)|in_(gR,np.minimum(s_,acc),Pu[iu],Pu[iu]-Pu[abs(iu-1)])|in_(gR,i_,Pv[ie],Pv[ie]-Pv[abs(ie-2)])|(disc<0)
for back in(4,3,2,0):                                                         # the sinus's way through the muscle counts as inside as far out as the muscle closes round it
    lk_=lk|in_(gR,Vx,ce-back*n_,n_); fl=flood(~lk_); hz=~fl&~lk_; vz=hz.sum()*(gR.h*100)**3
    if vz>40: break
print("  the sinus's way counts as inside for %d mm"%back); print("  right atrium up to the very ends of its veins: %.1f mL"%vz); assert vz>40; Cra=dist_from_mask(gR,hz,band=24)-dist_from_mask(gR,fl,band=24)+0.0006; del fl          # a wall that lies nearer to this hollow than to the air outside is lining
# ---- left atrium with the four lung veins
gL=gr((-48,-40,450),(56,32,540),0.4); L=S(gL,O["left_cardiac_atrium"]); PV=[]; mid=np.array((4.0,-8.0,490.0))
for nm,R0,w in (("L_sup",5.6,1.0),("L_inf",6.5,1.0),("R_sup",5.0,1.0),("R_inf",5.9,1.0)):
    o=O["pulmonary_vein_"+nm]; c_,n_,a_=faces(o); a=axis_of(n_,a_); c=np.average(c_,0,a_); a=a if (c-mid)@a>0 else -a; C,A,r,cov=march(o,c,a,R0,keep=(0.9,1.12)); flip=(C[-1]-C[0])@a<0
    if flip: C,r=C[::-1],r[::-1]
    P,rr=course(C,r,before=9); ob=loft("pv-"+nm,P,rr); PV.append((nm,P,rr,ob)); print("    mean width of the free stretch %.1f mm"%(2*r[len(r)//4:].mean())); print("  lung vein %s: %d slices, width %.1f to %.1f mm, wall present %.0f%%, axis"%(nm,len(C),2*rr.min(),2*rr.max(),100*cov.mean()),a.round(2),"from",P[0].round(0),"to",P[-1].round(0))
mr,mh=rod(gL,(23.5,-16.1,474.4),(.493,-.754,-.433),30); pvs=[S(gL,x[3]) for x in PV]
for x,v_,e in zip(PV,pvs,(13,14.5,12,12.5)):                                  # e: where the atlas's own wall round this vein ends, mm along it; the muscle ends there under the vein's skin, and what follows is vein alone
    P=x[1]; k=int(np.argmin(np.abs(np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]-e))); L=np.maximum(L,-(v_-0.00012)); L=np.maximum(smin(L,np.maximum(v_+0.0002,plane(gL,P[k],P[k+1]-P[k-1])),0.006),-(v_+0.0007)).astype(np.float32)
X,Y,Z=xyz(gL); L=smin(L,(np.sqrt((X+0.0145)**2+(Y-0.0091)**2+(Z-0.4869)**2)-0.0017).astype(np.float32),0.0012)          # the atlas's wall is pierced beside the lower right vein
L=blur(L,0.6); ml_=to_mesh(gL,L,"left-atrium"); keep_biggest(ml_); tick("left atrium with fillets")
V=S(gL,ml_); hm=np.maximum(np.maximum(mr,-(mh+0.0065)),mh-0.012); Xl=xyz(gL)
def holds(extra=(),close=0.0):
    sol=(V<0.0003)|(hm<0)
    for x in PV: sol=sol|(S(gL,x[3])<0)
    for e in extra: sol=sol|e
    if close: f_=dist_from_mask(gL,sol,band=12)<close; c_=~flood(~f_)&~f_; return ((dist_from_mask(gL,c_,band=12)<close)&~sol) if c_.any() else c_
    return ~flood(~sol)&~sol
vol=lambda m: m.sum()*(gL.h*100)**3; ball=lambda c,r: (np.sqrt((Xl[0]-c[0]*MM)**2+(Xl[1]-c[1]*MM)**2+(Xl[2]-c[2]*MM)**2)<r*MM)
cv=next((c for c in(holds(close=k) for k in(0.0,0.0004,0.0008,0.0012,0.0016,0.0025)) if vol(c)>5),None); print("  left atrium: as it is %.1f mL, with its pin-holes closed %.1f"%(vol(holds()),vol(cv)))
lid=np.minimum.reduce([hm]+pvs); Cc=dist_from_mask(gL,cv,band=16); Do=dist_from_mask(gL,cv|(V<0.0002),band=16); big=dist_from_mask(gL,Do<0.0016,band=16)+0.0016; smo=np.minimum(V,Cc-0.0005); Do=np.where(lid<0.002,Do,np.minimum(smo,big+0.00015)); C2=np.where(lid<0.0025,Cc,np.maximum(Cc,Do+0.0014)); L=blur(np.maximum(Do,-C2),0.7)     # least wall 1.4 mm except at the mouths, as in the right atrium
Cc=C2; FP=np.array([(33,-19,517),(33.5,-26,519),(34.8,-33,516.5),(35,-39.5,512.5),(33.2,-45,508)],float); FR=np.array([7.0,6.2,5.4,4.6,3.2]); t_=np.linspace(0,4,33); FC=np.stack([np.interp(t_,range(5),FP[:,i]) for i in range(3)],1); Fr=np.interp(t_,range(5),FR); fin=S(gL,loft("finger",gsm(FC,3),gsm(Fr,3)),24)          # by rule: the atlas draws the left auricle as a stub half as long as measured
so_=smin(np.minimum(L,Cc),fin,0.004); L=np.maximum(so_,-Cc); LAE=[(38,-23,526),(39.2,-30,521.5),(39.4,-36.5,516),(37.8,-42.5,510.5),(33.5,-47.5,506)]; L=grow(L,Cc,fringe(gL,LAE,5.6,2.5,4.4,8)); L=grow(L,Cc,0.6*fringe(gL,[(30,-28,526),(31,-35,521.5),(31,-42,515.5),(31,-47,510)],5.0,2.2,3.6,5))
with np.load(out+"/grid.npz") as G_: go,gh=G_["o"],float(G_["h"])
Dv_=np.load(out+"/f_Dv.npy").astype(np.float32); ix=[np.clip(np.round(((a_.ravel()*1000)-go[i])/gh).astype(int),0,Dv_.shape[i]-1) for i,a_ in enumerate(xyz(gL))]; Vn=(Dv_[np.ix_(*ix)]*MM); inz=(xyz(gL)[1]<-0.021); L=np.where(inz,np.maximum(L,-(Vn-0.0012)),L).astype(np.float32)
for i in("left-anterior-descending","left-main","diagonal"): L=np.where(inz,np.maximum(L,-(S(gL,loft("sw",C0["P_"+i][::2],C0["r_"+i][::2]),20)-0.0004)),L).astype(np.float32)
L,Cc=dent(L,Cc,np.minimum(S(gL,pa_),root_of(gL)),gap=0.35)
for i in("circumflex","great-vein"): L,Cc=dent(L,Cc,np.minimum.reduce([swept(gL,i,d,5) for d in WAY("left-atrium")]))                       # circumflex and great vein
for x in pvs: L=np.maximum(L,-(x+0.0007))
so_=np.minimum(L,Cc); r_o=0.0021; op=blur(dist_from_mask(gL,dist_from_mask(gL,so_<0,band=14)<-r_o,band=14)-r_o,0.8); w_=np.clip((-0.027-xyz(gL)[1])/0.006,0,1)*np.clip((xyz(gL)[0]-0.022)/0.004,0,1)*np.clip((xyz(gL)[2]-0.494)/0.005,0,1); so_=np.maximum(so_,op-(1-w_)*0.01).astype(np.float32); Cc=np.where(w_>0.02,np.maximum(Cc,so_+0.0014),Cc).astype(np.float32); L=np.maximum(so_,-Cc)          # the auricle's tip: nothing thinner than 4 mm is left between the trunk, the artery and the muscle
L=ringcut(gL,L,(23.5,-16.1,474.4),(.493,-.754,-.433),12,24,"mitral")
# the atlas draws the wall shut behind each lung vein, and thicker than measured: the hollow now reaches to 4 mm under the outside (roof 4.5, side 3.9 mm, X7), to 2.2 mm where the lung veins enter and in the auricle, and every vein opens into it
so_=np.minimum(L,Cc); dep=dist_from_mask(gL,np.minimum.reduce([so_,np.maximum(np.maximum(mr,-(mh+0.008)),mh-0.012)]+pvs)<0,band=24); thick=0.0022+0.0018*np.minimum(sst(np.minimum.reduce(pvs),0.0025,0.0075),sst(-plane(gL,(33,-20.5,514),(-.15,-.93,.35)),-0.001,0.005)); deep=(dep+thick).astype(np.float32); mo=np.full_like(L,0.02)
for nm,P,rr,_ in PV:
    a=P[0]-P[4]; a/=np.linalg.norm(a); Q=P[0]+np.arange(-1,17)[:,None]*a; dq=np.array([np.minimum(deep,Cc)[tuple(np.clip(np.round(gL.index(p*MM)).astype(int),0,np.array(gL.n)-1))] for p in Q]); k=int(np.argmax(dq[1:]<-0.0015))+1; print("  lung vein %s opens into the atrium %.0f mm further in"%(nm,k-1)); np.minimum(mo,S(gL,loft("mouth",Q[:k+3],np.full(k+3,rr[0]-0.7))),out=mo)
h0=(Cc<0).sum(); Cc=blur(smin(np.minimum(Cc,deep),np.maximum(mo,dep+0.0015),0.0025),0.7); L=np.maximum(so_,-Cc)
for x in pvs: L=np.maximum(L,-(x+0.0007))
print("  left atrium: the hollow gains %.1f mL"%(((Cc<0)&(so_<0)).sum()*(gL.h*100)**3-h0*(gL.h*100)**3))
bpy.data.objects.remove(ml_,do_unlink=True); ml_=to_mesh(gL,L,"left-atrium"); keep_biggest(ml_); V=S(gL,ml_); la=ml_
for up in (6.5,8,10,12):                                                       # is it the wall that leaks, or only my plug that does not reach the rim?
    hm=np.maximum(np.maximum(mr,-(mh+up*MM)),mh-0.012); q_=holds(); print("  left atrium after the cure, nothing closed, mouth plug reaching %.1f mm up: %.1f mL"%(up,vol(q_)),flush=True)
    if vol(q_)>5: break
cv=q_
print("  left atrium holds %.1f mL"%(cv.sum()*(gL.h*100)**3)); lc=to_mesh(gL,dist_from_mask(gL,cv,band=16),"la-cavity"); tick("left atrium hollow")
bits={"left":[],"right":[]}; plug=hm<0
an=np.arange(16)*np.pi/8
for (nm,P,rr,ob),e_ in zip(PV,(13,14.5,12,12.5)):                              # each tube starts where the atrium's wall takes hold of it
    w=[]
    for k in range(len(P)): t=P[min(k+1,len(P)-1)]-P[max(k-1,0)]; t=t/np.linalg.norm(t); a=np.cross(t,(.3,.2,.9)); a/=np.linalg.norm(a); q=P[k]+(rr[k]+0.9)*(np.cos(an)[:,None]*a+np.sin(an)[:,None]*np.cross(t,a)); w.append((V[tuple(np.clip(np.round(gL.index(q*MM)).astype(int),0,np.array(gL.n)-1).T)]<0).mean())
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; k0=int(np.argmin(np.abs(s-e_+2)))
    while k0>0 and w[k0]>0.3: k0-=1          # from outside inward, so that the wall opposite does not count
    print("    share of its girth held by the wall, every 2 mm:"," ".join("%.1f"%w[int(np.argmin(np.abs(s-x)))] for x in range(0,18,2))); so_=S(gL,ob); plug|=in_(gL,so_,P[k0],P[k0]-P[k0+2]); V=np.maximum(V,np.minimum(-so_,plane(gL,P[k0],P[k0]-P[k0+2])-0.0003)); Q,q_=P[k0:][::2],rr[k0:][::2]; bits["left" if nm[0]=="L" else "right"].append(loft("p_"+nm,Q,q_,wall=np.minimum(inner(s[k0:][::2],e_+1.5,e_+6),tip(s[k0:][::2]-s[k0])),seg=30,hold=lambda x: V[tuple(np.clip(np.round(gL.index(x*MM)).astype(int),0,np.array(gL.n)-1).T)]<0)); print("  lung vein",nm,"tube %.0f mm long, starts %.0f mm along its course"%(np.linalg.norm(Q[-1]-Q[0]),s[k0]))
def join_(obs,name):
    for x in bpy.context.view_layer.objects: x.select_set(False)
    for x in obs: x.select_set(True)
    bpy.context.view_layer.objects.active=obs[0]; bpy.ops.object.join(); obs[0].name=name; return obs[0]
pl=join_(bits["left"],"pulmonary-veins-left"); pr=join_(bits["right"],"pulmonary-veins-right"); la=ml_
W_=np.maximum(PA_,-(PA_+0.0008))
for e in ((tuple(rc-ra_*2.6),tuple(-ra_)),(tuple(P_r[-6]),tuple(P_r[-1]-P_r[-6])),((37,6,531.5),(0.76,0.64,-0.13))): W_=np.maximum(W_,plane(gP,*e))
wh=to_mesh(gP,W_,"pulmonary-arteries"); keep_biggest(wh); apply(wh,"SMOOTH",factor=0.5,iterations=5); apply(wh,"TRIANGULATE")
wh.name="trunk-whole"; tick("pulmonary arteries")
# ---- parts of their own: the oval fossa with its rim, the left auricle at its neck
t,a,b,d=fossa(gL); t0_=plane(gL,FO,FF)*1000; Rs=S(gL,mu,20); win=np.maximum(d-0.8,np.abs(t0_+1)-7)*MM; dep=dist_from_mask(gL,(V<0)|cv|plug|(Rs<0.0002)|((d<9)&(t>-1)&(t0_<10)),band=24); hc=dist_from_mask(gL,cv,band=24)
hn=np.maximum(smin(hc,np.maximum.reduce([(d-0.7-1.4*np.clip(-t-0.75,0,12))*0.58,t+0.75,-(t0_+12)])*MM,0.0040),np.where(d<0.7,-1,dep+0.0011+0.0011*sst(d,1,5))); n0_=np.minimum(hn,hc)          # the hollow with a wide, soft way down to the floor
shell=np.maximum.reduce([dist_from_mask(gL,n0_<0,band=16)-0.0022,(d-10)*MM,-(t0_+15)*MM,np.where(hm<0,V-0.0006,-1)]); V=np.where((d<14)&(np.abs(t0_+6)<14),np.maximum.reduce([smin(np.minimum(V,shell),np.maximum.reduce([0.0001-Rs,(d-3.4)*MM,(t-1.5)*MM,(t0_-4.5)*MM,-(t+3)*MM]),0.0016),-n0_,0.0001-Rs]),V); w_=np.clip((9-d)/3,0,1)*np.clip((8-np.abs(t0_))/2,0,1)*np.clip(hm/0.002,0,1); V=np.maximum.reduce([V*(1-w_)+blur(V,1.3)*w_,-win,np.where(d<9,0.0001-Rs,-1)]).astype(np.float32); plug|=(win<0)|((d<6)&(Rs<0.0004)); print("  the left atrium opens behind the oval fossa: its floor closes both hollows"); del Rs,dep,hc,hn,n0_,shell          # its wall ends round the floor and hugs the wall of the right atrium there
# the wall ends inside the closed front leaflet: what hung through the mitral opening below it goes
with bpy.data.libraries.load(out+"/clear.blend") as (a_,b_): b_.objects=[n for n in a_.objects if n.startswith("mitral-valve_")]
c_,x_=np.array((23.5,-16.1,474.4)),np.array((.493,-.754,-.433)); x_/=np.linalg.norm(x_); u_=np.cross(x_,(0,0,1.0)); u_/=np.linalg.norm(u_); v_=np.cross(x_,u_); k_=np.arange(-24,24.1,0.5); B_=[bvh(o) for o in b_.objects]
top=np.array([[min((b.ray_cast(Vector((c_+p*u_+q*v_-16*x_)*MM),Vector(x_),0.030)[3] or 9.0) for b in B_) for q in k_] for p in k_])*1000-16; ok=top<20; e=np.zeros(top.shape)
for _ in range(10): e+=0.5*ok; ok=ok&np.roll(ok,1,0)&np.roll(ok,-1,0)&np.roll(ok,1,1)&np.roll(ok,-1,1)
i=np.argwhere((V<0.002)&(np.abs(mh)<0.014)&(mr<-0.007)); p=(gL.o+i*gL.h)*1000-c_; q=np.stack([(p@u_+24)/0.5,(p@v_+24)/0.5],1); j=np.clip(q.astype(int),0,len(k_)-2); w=q-j; at=lambda m:sum(m[j[:,0]+a,j[:,1]+b]*(w[:,0] if a else 1-w[:,0])*(w[:,1] if b else 1-w[:,1]) for a in(0,1) for b in(0,1)); y=np.minimum(p@x_-at(np.where(top<20,top,0))+0.1,at(e)-2)*MM; n_=(V<0).sum(); V[tuple(i.T)]=np.maximum(V[tuple(i.T)],y); plug[tuple(i.T)]|=y>-0.0008
print("  %.2f cm3 of its wall hung under the closed mitral valve and is cut away"%((n_-(V<0).sum())*(gL.h*100)**3))
np.savez(out+"/cuts.npz",crest=np.array(crest),oval=np.array([FO,FF,F1,F2]),neck=np.array([(33,-20.5,514),(-0.15,-0.93,0.35)]))          # s12 parts the finished, thinned atria there, so that both pieces keep the same points along the cut
sol=(V<0.0003)|plug; fl=flood(~sol); hz=~fl&~sol; print("  left atrium up to the very ends of its veins: %.1f mL"%vol(hz)); assert vol(hz)>20; Cl=dist_from_mask(gL,hz,band=16)-dist_from_mask(gL,fl,band=16)+0.0006; del fl
# the test: a ball of 6 mm gets from each lung vein to the middle of the atrium. Each vein is stopped up 13 mm along its course, so that no way leads round outside
wa_=np.minimum.reduce([V,hm,S(gL,mu,20),S(gL,pl),S(gL,pr)]); one=np.zeros(gL.n,bool); one[tuple(np.round(gL.index(np.array((6,-4,498.0))*MM)).astype(int))]=True; al=[np.r_[0,np.cumsum(np.linalg.norm(np.diff(x[1],axis=0),axis=1))] for x in PV]
for x,v_,s in zip(PV,pvs,al): k=int(np.argmin(np.abs(s-13))); wa_=np.minimum(wa_,np.maximum(v_-0.002,-plane(gL,x[1][k],x[1][k+1]-x[1][k-1])))
way=flood(dist_from_mask(gL,wa_<0,band=12)>0.003,one); ok=[bool(way[tuple(np.round(gL.index(x[1][(s>5)&(s<11)]*MM)).astype(int).T)].any()) for x,s in zip(PV,al)]; print("  a ball of 6 mm gets from the lung veins to the middle of the atrium:"," ".join("%s %s"%(x[0],o) for x,o in zip(PV,ok))); assert all(ok); del wa_,way,one
def zone(o,g,hollow,cuts):                                                      # 0 outside, 1 lining, 2 where it is cut
    v=co(o); q=np.clip(np.round(g.index(v)).astype(int),0,np.array(g.n)-1); z=np.where(hollow[tuple(q.T)]<0.0006,1.0,0.0)
    for c in cuts: z[np.abs(c[tuple(q.T)])<0.00028]=2
    o.data.attributes.new("zone","FLOAT","POINT").data.foreach_set("value",z.astype(np.float32)); print("  %-20s outside %.0f%%, lining %.0f%%, cut %.0f%%"%(o.name,*(100*(z==k).mean() for k in(0,1,2))))
rw,lw=to_mesh(gR,Ura,"ra-whole"),to_mesh(gL,V,"la-whole")
for o,g_,h_ in((rw,gR,Cra),(lw,gL,Cl)): keep_biggest(o); apply(o,"SMOOTH",factor=0.5,iterations=7); apply(o,"TRIANGULATE"); smooth(o); zone(o,g_,h_,()); stats(o,o.name)
for o in(wh,): smooth(o); stats(o,o.name); v=co(o); q=np.clip(np.round(gP.index(v)).astype(int),0,np.array(gP.n)-1); z=np.where(PA_[tuple(q.T)]<-0.0004,1.0,0.0); o.data.attributes.new("zone","FLOAT","POINT").data.foreach_set("value",z.astype(np.float32))
for o in(svc,ivc,pl,pr): apply(o,"TRIANGULATE"); smooth(o); stats(o,o.name)
OUT=[wh,svc,ivc,pl,pr,rw,lw]
np.savez(out+"/axes.npz",svc=Ps,ivc=Pi,trunk=P_tr,rpa=P_r,lpa=P_l,**{"pv_"+nm:P for nm,P,_,_ in PV})          # centre lines, for the fibers painted along and around each wall
for n_ in("superior-vena-cava","inferior-vena-cava","pulmonary-veins-left","pulmonary-veins-right"):
    b=[bvh(k) for k in((lw,) if "pulm" in n_ else(rw,))]; v=co(O[n_]); dd=np.array([min(x.find_nearest(Vector(p))[3] for x in b) for p in v])*1000; near=dd<1.5; print("  gap %-22s nearest %.2f mm, seat points %d, their median %.2f mm"%(n_,dd.min(),near.sum(),np.median(dd[near]) if near.any() else -1))
bpy.data.batch_remove([o for o in O if o not in OUT]); bpy.context.view_layer.update(); bpy.ops.wm.save_as_mainfile(filepath=out+"/veins.blend"); print("  caval mouths %.1f mm apart"%np.linalg.norm(np.array([-1,1])@np.stack([Pi[np.argmin(np.abs(Pi[:,2]-453))],Ps[np.argmin(np.abs(Ps[:,2]-502))]]))); tick("saved")
