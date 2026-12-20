"""Certified numerics (ball arithmetic, python-flint/Arb).
 - chi-square tail enclosures: lower tail by positive series with rigorous geometric remainder;
   upper tail by Arb's rigorous regularized upper incomplete gamma.
 - conservative quantiles by bracketed bisection with certified acceptance checks.
 - interval branch-and-bound for the gauge worst case (models A and B).
All returned 'certified' numbers are rigorous bounds in the conservative (secure) direction."""
import math, numpy as np
from flint import arb, ctx
ctx.prec = 160
LN2 = arb(2).log()

# ---------------- model constants (exact decimal balls) ----------------
VA=arb(4); ETA=arb('0.7'); VEL=arb('0.01'); BETA=arb('0.95'); XI0=arb('0.005'); XIMAX=arb('0.2')
def T0_of(L): return arb(10)**(-arb(L)*arb('0.02'))     # 0.2 dB/km -> 10^(-0.02 L)
def N0_of(T0): return 1+VEL+ETA*T0*XI0

# ---------------- chi-square tails ----------------
def P_lower_enclosure(a, x, K=4000):
    """Rigorous [L,U] for P(a,x)=gamma(a,x)/Gamma(a), x<a, as arb balls (endpoints are rigorous)."""
    a=arb(a); x=arb(x)
    lp = -x + a*x.log() - (a+1).lgamma()
    T=arb(1); S=arb(1)
    for k in range(1,K+1):
        T = T*x/(a+k); S = S+T
    rho = x/(a+K+1)
    tail = T*rho/(1-rho)
    pref = lp.exp()
    return pref*S, pref*(S+tail)
def upper(b): return float(b.mid()+b.rad())  # conservative float upper (rounded via +rad; use next float)
def lower(b): return float(b.mid()-b.rad())
def up(b):  return math.nextafter(upper(b), math.inf)
def lo(b):  return math.nextafter(lower(b), -math.inf)

def chi2_cdf_upper(xq, m, K=4000):
    """certified upper bound on F_{chi2_m}(xq), xq<m."""
    _,U = P_lower_enclosure(arb(m)/2, arb(xq)/2, K); return up(U)
def chi2_cdf_lower(xq, m, K=None):
    if K is None: K=min(400000, int(25/max(1e-12,1-xq/m))+100)   # adaptive: series decays over ~1/(1-t) terms
    L,_ = P_lower_enclosure(arb(m)/2, arb(xq)/2, K); return lo(L)
def chi2_sf_upper(xq, m):
    Q = (arb(xq)/2).gamma_upper(arb(m)/2, regularized=1); return up(Q)
def chi2_sf_lower(xq, m):
    Q = (arb(xq)/2).gamma_upper(arb(m)/2, regularized=1); return lo(Q)

def _bisect(pred, a, b, it=80):
    """pred monotone False->True on [a,b]; return smallest b' with pred True found (b side), and a' False."""
    assert pred(b) and not pred(a)
    for _ in range(it):
        c=0.5*(a+b)
        if c in (a,b): break
        if pred(c): b=c
        else: a=c
    return a,b
def q_lower_safe(eps, m):
    """q_L <= F^{-1}(eps): largest x found with certified F(x) <= eps."""
    z=6.5; c=m*(1-math.sqrt(2/m)*(abs(math.log(eps))**0.5)*1.6)
    lo_=max(c,1e-9); hi_=m*(1-1e-12)
    pred=lambda x: chi2_cdf_upper(x,m) > eps          # True once x too large
    a,b=_bisect(pred, lo_, min(hi_, m*(1-0.2*math.sqrt(2/m))))
    assert chi2_cdf_upper(a,m) <= eps
    return a
def q_upper_safe(eps, m):
    """q_U >= upper quantile: smallest x found with certified SF(x) <= eps."""
    lo_=m*(1+1e-9); hi_=m*(1+12*math.sqrt(2/m))
    pred=lambda x: chi2_sf_upper(x,m) <= eps
    a,b=_bisect(pred, lo_, hi_)
    assert chi2_sf_upper(b,m) <= eps
    return b
_rc={}
def rwc_safe(m, eps_PE=1e-10, eps_rob=1e-3):
    m=int(m)
    """certified r_wc^safe = q_U/q_L (rounded up), plus q_U for t_thr."""
    if m in _rc: return _rc[m]
    qU=q_upper_safe(eps_rob,m); qL=q_lower_safe(eps_PE,m)
    r=up(arb(qU)/arb(qL)); _rc[m]=(r,qU,qL); return _rc[m]

# ---------------- interval GG02 ----------------
def _xlogx(y):
    """rigorous enclosure of y*log(y) for y >= 0 (continuous extension 0*log0=0)."""
    if lower(y) > 0: return y*y.log()
    b=upper(y)
    if b <= 0: return arb(0)
    if b < math.exp(-1):        # decreasing on [0,1/e]: range [b log b, 0]
        v=arb(b)*arb(b).log(); lo_=lower(v)
        return box(lo_, 0.0)
    return box(-math.exp(-1), max(0.0, upper(arb(b)*arb(b).log())))
def gfun(x):
    xp=(x+1)/2; xm=(x-1)/2
    return (_xlogx(xp)-_xlogx(xm))/LN2
def gg02(T, xi):
    V=VA+1; cl=1/T-1+xi; ch=(1+VEL)/ETA-1; ct=cl+ch/T
    IAB=((V+ct)/(1+ct)).log()/(2*LN2)
    A=V*V+T*T*(V+cl)**2-2*T*(V*V-1); B=T*T*(V*cl+1)**2
    dA=(A*A-4*B).sqrt()
    l1=((A+dA)/2).sqrt(); l2=((A-dA)/2).sqrt()
    sB=B.sqrt()
    C=(V*sB+T*(V+cl)+A*ch)/(T*(V+ct)); D=sB*(V+sB*ch)/(T*(V+ct))
    dC=(C*C-4*D).sqrt()
    l3=((C+dC)/2).sqrt(); l4=((C-dC)/2).sqrt()
    return IAB, gfun(l1)+gfun(l2)-gfun(l3)-gfun(l4)
def box(a,b):  # arb ball containing [a,b]
    a=float(a); b=float(b); m=0.5*(a+b); r=0.5*(b-a)
    return arb(m, r*(1+1e-12)+1e-300)

def _kbox(T, xi_f):
    """lower/upper enclosure of k=beta*I-chi (bits) with xi_cap=min(xi_max,xi_f), clipped at 0; None if infeasible."""
    if upper(xi_f) < 0: return None
    if lower(xi_f) < 0: xi_f = box(0.0, upper(xi_f))
    if upper(xi_f) <= float(XIMAX.mid()): xi=xi_f
    elif lower(xi_f) >= float(XIMAX.mid()): xi=XIMAX
    else: xi=xi_f   # conservative: k decreasing in xi and xi_cap <= xi_f
    I,X=gg02(T,xi); k=BETA*I-X
    return k
def worst_k_certified(L, r_up, kap, model='A', tol=2e-6, maxit=4000):
    """certified LOWER bound on min k over the accepted set (bits/symbol); returns (LB, UB)."""
    T0=T0_of(L); N0=N0_of(T0)
    umax=min(1+kap, float((1/T0).mid())*(1-1e-12)); umin=1-kap
    if model=='A': wint=[(1.0,1.0)]
    else: wint=[(1-kap,1+kap)]
    r=arb(r_up)
    def ev(ub,wb):
        u=box(*ub); w=box(*wb) if wb[1]>wb[0] else arb(wb[0])
        T=u*T0/w
        xi_f=(u*r*N0-(1+VEL))/(ETA*T)
        return _kbox(T,xi_f)
    def pt(ub,wb):
        um=0.5*(ub[0]+ub[1]); wm=0.5*(wb[0]+wb[1])
        k=ev((um,um),(wm,wm)); return None if k is None else upper(k)
    boxes=[]; UB=math.inf
    for wb in wint:
        if kap==0:
            k=ev((1.0,1.0),(1.0,1.0)); return lower(k), upper(k)
        b=((umin,umax),wb); k=ev(*b)
        if k is not None: boxes.append((lower(k),b))
        p=pt(*b);  UB=min(UB,p) if p is not None else UB
    it=0
    while it<maxit:
        it+=1
        boxes.sort(key=lambda z:z[0])
        LB=boxes[0][0]
        if UB-LB<tol: break
        lb,(ub,wb)=boxes.pop(0)
        # split along widest dimension
        if (ub[1]-ub[0]) >= (wb[1]-wb[0]) or model=='A':
            m_=0.5*(ub[0]+ub[1]); kids=[((ub[0],m_),wb),((m_,ub[1]),wb)]
        else:
            m_=0.5*(wb[0]+wb[1]); kids=[(ub,(wb[0],m_)),(ub,(m_,wb[1]))]
        for kb in kids:
            k=ev(*kb)
            if k is None: continue
            l=lower(k)
            if math.isnan(l): l=-math.inf
            boxes.append((l,kb))
            p=pt(*kb)
            if p is not None: UB=min(UB,p)
        boxes=[z for z in boxes if z[0]<=UB]
    boxes.sort(key=lambda z:z[0])
    worst_k_certified.last=(it,len(boxes))
    return boxes[0][0], UB

# ---------------- composable rate (probability-weighted security; p_ec = performance only) ----------------
eps_PE=eps_s=eps_h=eps_cor=1e-10; eps_rob=1e-3; p_ec=0.9; dalph=32
DAEP = up(4*(2*arb(dalph).sqrt()+1).log()/LN2 * ((arb(2)/arb(eps_s)**2).log()/LN2).sqrt())
THETA = lo(-2*((1/(2*arb(eps_h))).log()/LN2) - (1/arb(eps_cor)).log()/LN2)
EPS_TOT = eps_PE+eps_cor+2*eps_s+eps_h
def certified_rate(L, N, m, kap=0.0, model='A'):
    r,qU,qL = rwc_safe(m)
    if model=='B': r = up(arb(r)/(1-arb(kap)))
    LB,UB = worst_k_certified(L, r, kap, model)
    n=N-m
    ell = n*LB - math.sqrt(n)*DAEP + THETA     # DAEP rounded up, THETA rounded down, LB certified
    return max(p_ec*ell/N, 0.0), LB, UB, r

# ---------------- forward-mode AD over arb balls (for rigorous mean-value enclosures) ----------------
class AD:
    __slots__=('v','g')
    def __init__(s,v,g): s.v=v; s.g=g
    @staticmethod
    def c(x,n): return AD(x if isinstance(x,arb) else arb(x), [arb(0)]*n)
    def _w(s,o): return o if isinstance(o,AD) else AD.c(o,len(s.g))
    def __add__(s,o): o=s._w(o); return AD(s.v+o.v,[a+b for a,b in zip(s.g,o.g)])
    __radd__=__add__
    def __sub__(s,o): o=s._w(o); return AD(s.v-o.v,[a-b for a,b in zip(s.g,o.g)])
    def __rsub__(s,o): return s._w(o)-s
    def __mul__(s,o): o=s._w(o); return AD(s.v*o.v,[a*o.v+s.v*b for a,b in zip(s.g,o.g)])
    __rmul__=__mul__
    def __truediv__(s,o):
        o=s._w(o); q=s.v/o.v
        return AD(q,[(a-q*b)/o.v for a,b in zip(s.g,o.g)])
    def __rtruediv__(s,o): return s._w(o)/s
    def __pow__(s,p):
        assert p==2; return s*s
    def sqrt(s): r=s.v.sqrt(); return AD(r,[a/(2*r) for a in s.g])
    def log(s): return AD(s.v.log(),[a/s.v for a in s.g])
def _xlogx_ad(y):
    if lower(y.v)>0: return y*y.log()
    raise ValueError('xlogx near 0')
def gg02_ad(T,xi):
    V=VA+1; cl=1/T-1+xi; ch=(1+VEL)/ETA-1; ct=cl+ch/T
    IAB=((V+ct)/(1+ct)).log()/(2*LN2)
    A=V*V+T*T*(V+cl)**2-2*T*(V*V-1); B=T*T*(V*cl+1)**2
    dA=(A*A-4*B).sqrt(); l1=((A+dA)/2).sqrt(); l2=((A-dA)/2).sqrt(); sB=B.sqrt()
    C=(V*sB+T*(V+cl)+A*ch)/(T*(V+ct)); D=sB*(V+sB*ch)/(T*(V+ct))
    dC=(C*C-4*D).sqrt(); l3=((C+dC)/2).sqrt(); l4=((C-dC)/2).sqrt()
    def g(x): xp=(x+1)/2; xm=(x-1)/2; return (_xlogx_ad(xp)-_xlogx_ad(xm))/LN2
    return IAB, g(l1)+g(l2)-g(l3)-g(l4)

def _k_ad(L,uB,wB,rB,model,xi_mode):
    """k (bits) as AD over variables (u[,w]) evaluated on balls uB,wB."""
    T0=T0_of(L); N0=N0_of(T0); n=1 if model=='A' else 2
    u=AD(uB,[arb(1)]+([arb(0)] if n==2 else []))
    w=AD(wB,[arb(0),arb(1)]) if n==2 else AD.c(arb(1),1)
    T=u*T0/w
    if xi_mode=='fiber': xi=(u*arb(rB)*N0-(1+VEL))/(ETA*T)
    else: xi=AD.c(XIMAX,n)
    I,X=gg02_ad(T,xi); return BETA*I-X, xi
def mv_enclosure(L,ub,wb,rB,model):
    """rigorous lower bound of k over box via mean-value form; None if infeasible. Returns (LB, UBpoint)."""
    n=1 if model=='A' else 2
    uc=0.5*(ub[0]+ub[1]); wc=0.5*(wb[0]+wb[1])
    uB=box(*ub); wB=box(*wb) if n==2 else arb(1)
    # determine xi regime on box via plain interval of xi_f
    T0=T0_of(L); N0=N0_of(T0)
    Tb=uB*T0/wB; xif=(uB*arb(rB)*N0-(1+VEL))/(ETA*Tb)
    if upper(xif) < 0: return None
    mv_enclosure.grad=None
    if lower(xif) <= 0:                                          # straddles feasibility boundary xi=0:
        k=_kbox(Tb,xif)                                          # naive enclosure with xi clipped to [0,xi_f]
        return (lower(k) if not math.isnan(lower(k)) else -math.inf, math.inf)
    if upper(xif) <= float(XIMAX.mid()): mode='fiber'
    elif lower(xif) >= float(XIMAX.mid()): mode='cap'
    else: mode='fiber'   # conservative (k decreasing in xi, xi_cap<=xi_f)
    try:
        kb,_=_k_ad(L,uB,wB,rB,model,mode)          # gradient enclosure over the whole box
        kc,_=_k_ad(L,arb(uc),arb(wc) if n==2 else arb(1),rB,model,mode)  # value at center
    except ValueError:
        return (-math.inf, math.inf)
    lb=kc.v
    halfs=[ (ub[1]-ub[0])/2 ] + ([(wb[1]-wb[0])/2] if n==2 else [])
    for gi,h in zip(kb.g,halfs): lb = lb - arb(h)*abs(gi)
    nat=kb.v   # naive enclosure, also valid
    mv_enclosure.grad=[(lower(g),upper(g)) for g in kb.g]
    return (max(lower(lb), lower(nat)), upper(kc.v))
def worst_k_mv(L, r_up, kap, model='A', tol=2e-6, maxit=20000):
    T0=T0_of(L); umax=min(1+kap, float((1/T0).mid())*(1-1e-12)); umin=1-kap
    if kap==0:
        _,ub=mv_enclosure(L,(1.0,1.0),(1.0,1.0),r_up,'A'); lb,_=mv_enclosure(L,(1.0,1.0),(1.0,1.0),r_up,'A'); return lb,ub
    wb0=(1.0,1.0) if model=='A' else (1-kap,1+kap)
    e=mv_enclosure(L,(umin,umax),wb0,r_up,model)
    boxes=[(e[0],(umin,umax),wb0)]; UB=e[1]; it=0
    while it<maxit:
        it+=1; boxes.sort(key=lambda z:z[0]); LB=boxes[0][0]
        if UB-LB<tol or UB<0: break          # UB<0: certified zero key
        _,ub,wb=boxes.pop(0)
        if ub[1]==ub[0] and wb[1]==wb[0]: boxes.append((LB,ub,wb)); break   # fully degenerate box: enclosure exact up to ball radius
        if model=='A' or (ub[1]-ub[0])>=(wb[1]-wb[0]):
            mm=0.5*(ub[0]+ub[1]); kids=[((ub[0],mm),wb),((mm,ub[1]),wb)]
        else:
            mm=0.5*(wb[0]+wb[1]); kids=[(ub,(wb[0],mm)),(ub,(mm,wb[1]))]
        for kub,kwb in kids:
            e=mv_enclosure(L,kub,kwb,r_up,model)
            if e is None: continue
            g=mv_enclosure.grad
            if g is not None:                     # monotonicity pruning: collapse to the minimizing face
                nb_u,nb_w=kub,kwb
                if kub[1]>kub[0]:
                    if g[0][1]<0: nb_u=(kub[1],kub[1])
                    elif g[0][0]>0: nb_u=(kub[0],kub[0])
                if model=='B' and kwb[1]>kwb[0] and len(g)>1:
                    if g[1][1]<0: nb_w=(kwb[1],kwb[1])
                    elif g[1][0]>0: nb_w=(kwb[0],kwb[0])
                if (nb_u,nb_w)!=(kub,kwb):
                    e2=mv_enclosure(L,nb_u,nb_w,r_up,model)
                    if e2 is not None: kub,kwb,e=nb_u,nb_w,e2
            boxes.append((e[0],kub,kwb)); UB=min(UB,e[1])
        boxes=[z for z in boxes if not (z[1][0]==z[1][1] and (z[2][0]==z[2][1]) and z[0]>UB)]
        boxes=[z for z in boxes if z[0]<=UB]
    boxes.sort(key=lambda z:z[0]); worst_k_mv.last=(it,len(boxes))
    return boxes[0][0], UB
def certified_rate_mv(L, N, m, kap=0.0, model='A'):
    m=int(m); N=float(N)
    r,qU,qL = rwc_safe(m)
    if model=='B': r = up(arb(r)/(1-arb(kap)))
    LB,UB = worst_k_mv(L, r, kap, model)
    n=N-m; ell = n*LB - math.sqrt(n)*DAEP + THETA
    return max(p_ec*ell/N, 0.0), LB, UB, r

# ---------------- model B reduced to 1-D (worst gauge at fixed T is u*(T)=min{1+kap, t(1+kap)}) ----------------
def _kB_ad(L, tB, rB, kap, piece, xi_mode):
    T0=T0_of(L); N0=N0_of(T0)
    t=AD(tB,[arb(1)])
    u = t*(1+arb(kap)) if piece=='lo' else AD.c(1+arb(kap),1)
    T=t*T0
    xi=(u*arb(rB)*N0-(1+VEL))/(ETA*T) if xi_mode=='fiber' else AD.c(XIMAX,1)
    I,X=gg02_ad(T,xi); return BETA*I-X
def mvB(L, tb, rB, kap, piece):
    T0=T0_of(L); N0=N0_of(T0)
    tB=box(*tb); uB = tB*(1+arb(kap)) if piece=='lo' else 1+arb(kap)
    Tb=tB*T0; xif=(uB*arb(rB)*N0-(1+VEL))/(ETA*Tb)
    if upper(xif)<0: return None
    if lower(xif)<=0:
        k=_kbox(Tb,xif); return (lower(k) if not math.isnan(lower(k)) else -math.inf, math.inf)
    mode='fiber' if upper(xif)<=float(XIMAX.mid()) else ('cap' if lower(xif)>=float(XIMAX.mid()) else 'fiber')
    try:
        kb=_kB_ad(L,tB,rB,kap,piece,mode); kc=_kB_ad(L,arb(0.5*(tb[0]+tb[1])),rB,kap,piece,mode)
    except ValueError:
        return (-math.inf, math.inf)
    lb=kc.v-arb((tb[1]-tb[0])/2)*abs(kb.g[0])
    return (max(lower(lb),lower(kb.v)), upper(kc.v))
def worst_k_B1(L, rB, kap, tol=1e-6, maxit=20000):
    T0f=float(T0_of(L).mid())
    tmin=(1-kap)/(1+kap); tmax=min((1+kap)/(1-kap), (1/T0f)*(1-1e-12))
    pieces=[('lo',(tmin,1.0)),('hi',(1.0,tmax))]
    boxes=[]; UB=math.inf
    for pc,tb in pieces:
        if tb[1]<=tb[0]: continue
        e=mvB(L,tb,rB,kap,pc)
        if e is not None: boxes.append((e[0],pc,tb)); UB=min(UB,e[1])
    it=0
    while it<maxit and boxes:
        it+=1; boxes.sort(key=lambda z:z[0]); LB=boxes[0][0]
        if UB-LB<tol or UB<0: break
        _,pc,tb=boxes.pop(0); mm=0.5*(tb[0]+tb[1])
        for kt in [(tb[0],mm),(mm,tb[1])]:
            e=mvB(L,kt,rB,kap,pc)
            if e is None: continue
            boxes.append((e[0],pc,kt)); UB=min(UB,e[1])
        boxes=[z for z in boxes if z[0]<=UB]
    boxes.sort(key=lambda z:z[0]); worst_k_B1.last=(it,len(boxes))
    return (boxes[0][0] if boxes else -math.inf), UB
