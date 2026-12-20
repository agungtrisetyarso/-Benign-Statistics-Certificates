import json, math, time, numpy as np
import core
from cert import *
T=time.time(); out={}
def Rcert(L,N,kap,mod,tol=1e-5):
    T0=core.T_of(L); _,m=core.keyrate_kappa(N,kap,T0,mod,k=80)
    r,qU,qL=rwc_safe(m)
    if mod=='B': r=up(arb(r)/(1-arb(kap)))
    LB,UB=(worst_k_mv(L,r,kap,'A',tol=tol) if mod=='A' else worst_k_B1(L,r,kap,tol=tol)); n=N-m
    R=max(p_ec*(n*LB-math.sqrt(n)*DAEP+THETA)/N,0.0)
    if R>0:   # record largest boundary-fiber excess noise at positive-key points (cap check)
        T0f=core.T_of(L); N0f=core.N_of(T0f,core.xi0); u=1+kap
        Tmin_= T0f*(1-kap)/(1+kap) if mod=='B' else T0f
        xi=max((u*r*N0f-(1+core.vel))/(core.eta*u*T0f), (u*r*N0f-(1+core.vel))/(core.eta*Tmin_))
        Rcert.ximax=max(getattr(Rcert,'ximax',0.0),xi)
    return R
def kap_threshold(L,N,mod,frac,lo_=1e-5,hi_=0.05,it=14):
    R0=Rcert(L,N,0.0,'A'); target=frac*R0
    a,b=math.log(lo_),math.log(hi_)
    for _ in range(it):
        c=0.5*(a+b)
        if Rcert(L,N,math.exp(c),mod)>target: a=c
        else: b=c
    return math.exp(a), math.exp(b), R0     # certified: rate>target at exp(a), <=target at exp(b)
# ---------- Table 3 ----------
t3={}
for L,N in [(25,1e8),(50,1e9)]:
    for mod in ['A','B']:
        h=kap_threshold(L,N,mod,0.5); z=kap_threshold(L,N,mod,0.0)
        t3[f'{L}{mod}']=(h,z); print(f"L={L} N={N:.0e} {mod}: R0={h[2]:.5f} kappa_1/2 in [{h[0]:.3e},{h[1]:.3e}]  kappa_0 in [{z[0]:.3e},{z[1]:.3e}]  [{time.time()-T:.0f}s]",flush=True)
out['t3']=t3
# joint vs separate (model B, float, budget re-optimized)
js={}
for kap in [1e-3,3e-3]:
    T0=core.T_of(25)
    j=core.keyrate_kappa(1e8,kap,T0,'B',True)[0]; s=core.keyrate_kappa(1e8,kap,T0,'B',False)[0]
    ja=core.keyrate_kappa(1e8,kap,T0,'A',True)[0]; sa=core.keyrate_kappa(1e8,kap,T0,'A',False)[0]
    js[str(kap)]=(j,s,ja,sa); print(f"joint/separate kappa={kap}: B {j:.5f}/{s:.5f}  A {ja:.5f}/{sa:.5f}",flush=True)
out['js']=js
json.dump(out,open('phase5.json','w'),default=float)
# ---------- phase fill (model A, certified) + certified zero boundaries (A,B) ----------
kaps=np.logspace(-5,-1.5,15)
grids={}
for L,Ng in [(25,np.logspace(6.9,9.6,14)),(50,np.logspace(8.2,9.8,12))]:
    G=np.array([[Rcert(L,N,k,'A') for N in Ng] for k in kaps]); grids[f'{L}A']=(Ng.tolist(),G.tolist())
    print(f"fill L={L} done [{time.time()-T:.0f}s]",flush=True)
    for mod in ['A','B']:
        bd=[]
        for N in Ng:
            if Rcert(L,N,1e-5,mod)<=0: bd.append((N,None,None)); continue
            if Rcert(L,N,0.03,mod)>0: bd.append((N,0.03,None)); continue
            a,b=math.log(1e-5),math.log(0.03)
            for _ in range(11):
                c=0.5*(a+b)
                if Rcert(L,N,math.exp(c),mod)>0: a=c
                else: b=c
            bd.append((N,math.exp(a),math.exp(b)))
        grids[f'{L}{mod}_bd']=bd
        print(f"boundary L={L} {mod} done [{time.time()-T:.0f}s]",flush=True)
    out['grids']=grids; out['kaps']=kaps.tolist()
    json.dump(out,open('phase5.json','w'),default=float)
out['ximax']=getattr(Rcert,'ximax',0.0); json.dump(out,open('phase5.json','w'),default=float)
print('max fiber xi at positive-key points:',out['ximax'],flush=True)
print("ALL DONE",flush=True)
