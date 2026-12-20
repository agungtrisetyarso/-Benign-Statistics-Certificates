import json, math, time, numpy as np
from scipy.stats import norm
import core
from cert import *
out={}
T=time.time()
# ---------- certified Chernoff worst case ----------
def psi_arb(r): r=arb(r); return (1/r-1+r.log())/2
def psi_inv_up(u):
    lo_,hi_=1.0,10.0
    for _ in range(90):
        c=0.5*(lo_+hi_)
        if lower(psi_arb(c))>=u: hi_=c
        else: lo_=c
    return hi_
def r_chern_safe(m):
    r,qU,qL=rwc_safe(m); t=qU/m
    return up(arb(t)*arb(psi_inv_up(math.log(1/eps_PE)/m)))
def cert_rate_r(L,N,m,r):
    LB,UB=worst_k_mv(L,r,0.0,'A'); n=N-m
    return max(p_ec*(n*LB-math.sqrt(n)*DAEP+THETA)/N,0.0)
# ---------- Table 2 ----------
tab=[]
for L,Ns in [(25,[1e7,3e7,1e8,1e9]),(50,[3e8,1e9,3e9])]:
    T0=core.T_of(L)
    for N in Ns:
        Rf,m=core.keyrate_trusted(N,core.rwc_exact,T0,300)
        Rg,_=core.keyrate_trusted(N,core.rwc_gauss,T0,300)
        _,mc=core.keyrate_trusted(N,core.rwc_chern,T0,300)
        Rc,_,_,_=certified_rate_mv(L,N,m,0.0,'A')
        Rch=cert_rate_r(L,N,mc,r_chern_safe(mc))
        tab.append(dict(L=L,N=N,m=m,R_float=Rf,R_cert=Rc,R_gauss=Rg,R_chern_cert=Rch))
        print(f"L={L} N={N:.0e} m={m:.3e}: certified exact={Rc:.5f} (float {Rf:.5f})  Gaussian={Rg:.5f}  certified Chernoff={Rch:.5f}")
out['tab']=tab; print(f"[{time.time()-T:.0f}s]")
# ---------- lambda: certified slopes ----------
lam={}
for L,N in [(25,1e8),(25,1e9),(50,1e9)]:
    T0=core.T_of(L); _,m=core.keyrate_trusted(N,core.rwc_exact,T0,300)
    r,_,_=rwc_safe(m); n=N-m
    LB0,UB0=worst_k_mv(L,r,0.0,'A',tol=1e-10)
    LB1,UB1=worst_k_mv(L,r,1e-4,'A',tol=1e-10)
    # certified slope bracket of the fixed-budget rate
    s_lo=p_ec*(n/N)*(LB0-UB1)/1e-4; s_hi=p_ec*(n/N)*(UB0-LB1)/1e-4
    # analytic (float) fiber derivative
    N0=core.N_of(T0,core.xi0); du=1e-6
    def kf(u): Tt=u*T0; xi=(u*r*N0-(1+core.vel))/(core.eta*Tt); I,X=core.gg02(Tt,xi); return core.beta*I-X
    pred=p_ec*(n/N)*abs((kf(1+du)-kf(1-du))/(2*du))
    lam[f"{L}_{N:.0e}"]=(pred,s_lo,s_hi)
    print(f"lambda L={L} N={N:.0e}: analytic={pred:.4f}  certified finite-difference bracket [{s_lo:.4f},{s_hi:.4f}] (kappa=1e-4, fixed m)")
out['lam']=lam; print(f"[{time.time()-T:.0f}s]")
# ---------- budget law and penalty (float, constants updated) ----------
T0=core.T_of(25); N0=core.N_of(T0,core.xi0); I0,X0=core.gg02(T0,core.xi0); ln2=math.log(2); h=1e-6
I1,X1=core.gg02(T0,core.xi0+h); dI=(I1-I0)/h*ln2; dX=(X1-X0)/h*ln2; Kinf=(core.beta*I0-X0)*ln2
cK=(core.beta*abs(dI)+dX)*N0/(core.eta*T0); a=math.sqrt(2)*(norm.isf(eps_rob)+norm.isf(eps_PE))
coef=(cK*a/(2*Kinf))**(2/3)
Ns=np.logspace(7.2,9.6,11); ms=[core.keyrate_trusted(N,core.rwc_exact,T0,600)[1] for N in Ns]
fit=math.exp(np.mean(np.log(np.array(ms)/Ns**(2/3))))
pen={}
for N in [1e8,1e9]:
    pred=p_ec*(Kinf/ln2-3*2**(-2/3)*(cK*a)**(2/3)*Kinf**(1/3)*N**(-1/3)/ln2)-p_ec*DAEP/math.sqrt(N)
    obs=[t['R_cert'] for t in tab if t['L']==25 and t['N']==N][0]; pen[N]=(pred,obs)
print(f"budget law: predicted {coef:.1f}, fitted {fit:.1f}; penalty check {pen}")
out.update(mcoef=coef,mfit=fit,pen={str(k):v for k,v in pen.items()},Ns=Ns.tolist(),ms=[int(x) for x in ms])
# ---------- detection cost: certified brackets ----------
alpha,delta=1e-3,1e-10
T0a=T0_of(25)
def chi_nats(xi): return gg02(T0a,arb(xi))[1]*LN2
chi_ben=chi_nats(0.005)
def r1_bracket(dchi):
    tgt=chi_ben+arb(dchi)
    lo_,hi_=0.005,0.5
    for _ in range(70):
        c=0.5*(lo_+hi_); v=chi_nats(c)
        if lower(v)>upper(tgt): hi_=c
        elif upper(v)<lower(tgt): lo_=c
        else: break
    # lo_: certified chi<target ; hi_: certified chi>target  -> xi1 in (lo_,hi_)
    N0a=N0_of(T0a); rlo=lo((1+VEL+ETA*T0a*arb(lo_))/N0a); rhi=up((1+VEL+ETA*T0a*arb(hi_))/N0a)
    return rlo,rhi
def q_low_alpha(m):     # certified q <= q_{1-alpha}(m): SF(q) >= alpha
    lo_,hi_=m*(1+1e-9),m*(1+12*math.sqrt(2/m))
    for _ in range(80):
        c=0.5*(lo_+hi_)
        if chi2_sf_lower(c,m)>=alpha: lo_=c
        else: hi_=c
    return lo_
def m_bracket(dchi):
    rlo,rhi=r1_bracket(dchi)
    ok_hi=lambda m: chi2_cdf_upper(q_upper_safe(alpha,m)/rlo,m)<=delta     # achievable (certified)
    not_lo=lambda m: chi2_cdf_lower(q_low_alpha(m)/rhi,m)>delta           # certainly insufficient
    loc=2*(norm.isf(alpha)+norm.isf(delta))**2
    T0f=core.T_of(25); N0f=core.N_of(T0f,core.xi0)
    chiNp=(core.gg02(T0f,core.xi0+1e-7)[1]-core.gg02(T0f,core.xi0)[1])*ln2/1e-7/(core.eta*T0f)
    guess=loc*(N0f*chiNp)**2/dchi**2
    a_,b_=int(guess*0.5),int(guess*1.6)
    while not ok_hi(b_): b_*=2
    lo2,hi2=a_,b_
    while hi2-lo2>max(1,int(hi2*2e-4)):
        c=(lo2+hi2)//2
        if ok_hi(c): hi2=c
        else: lo2=c
    mhi=hi2
    a2,b2=int(guess*0.5),mhi
    while a2>1 and not not_lo(a2): a2//=2
    while b2-a2>max(1,int(b2*2e-4)):
        c=(a2+b2)//2
        if not_lo(c): a2=c
        else: b2=c
    mlo=a2+1
    dKL=(1-alpha)*math.log((1-alpha)/delta)+alpha*math.log(alpha/(1-delta))
    kl=dKL/float(psi_arb(rhi).mid())
    sig=(core.eta*T0f*core.VA+N0f)/N0f
    uni=dKL/float(psi_arb(1+sig*(math.exp(2*dchi)-1)).mid())
    return mlo,mhi,guess,kl,uni
det={}
for dchi in [1e-3,1e-2]:
    t0=time.time(); r=m_bracket(dchi); det[str(dchi)]=r
    print(f"dchi={dchi:.0e}: certified m* in [{r[0]:.4e},{r[1]:.4e}]  local={r[2]:.4e}  KL-converse={r[3]:.4e}  universal={r[4]:.4e}  ({time.time()-t0:.0f}s)")
out['det']=det
json.dump(out,open('run5.json','w'),default=float)
print(f"done [{time.time()-T:.0f}s]")
