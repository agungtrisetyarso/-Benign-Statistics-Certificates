"""Core GG02 model + composable framework (Pirandola PRR 3, 043014 (2021); Mountogiannakis et al. PRR 4, 013099 (2022))."""
import numpy as np
from scipy.stats import chi2, norm
np.seterr(all='ignore')
VA, eta, vel, beta, xi0 = 4.0, 0.7, 0.01, 0.95, 0.005
p_ec, dalph = 0.9, 32            # EC success prob, 5-bit ADC alphabet
eps_PE = eps_s = eps_h = eps_cor = 1e-10
eps_rob = 1e-3
XIMAX = 0.2
# probability-weighted composable security (TCR AEP + leftover hash); p_ec is a throughput figure only
DAEP  = 4*np.log2(2*np.sqrt(dalph)+1)*np.sqrt(np.log2(2/eps_s**2))
THETA = -2*np.log2(1/(2*eps_h)) - np.log2(1/eps_cor)
EPS_TOT = eps_PE + eps_cor + 2*eps_s + eps_h

def gfun(x):
    x = np.maximum(x, 1+1e-12)
    return ((x+1)/2)*np.log2((x+1)/2) - ((x-1)/2)*np.log2((x-1)/2)

def gg02(T, xi):
    """Vectorized: returns (I_AB, chi_BE) in bits. Homodyne, RR, trusted detector."""
    T = np.asarray(T, float); xi = np.asarray(xi, float)
    V = VA+1; cl = 1/T-1+xi; ch = (1+vel)/eta-1; ct = cl+ch/T
    IAB = 0.5*np.log2((V+ct)/(1+ct))
    A = V**2+T**2*(V+cl)**2-2*T*(V**2-1); B = T**2*(V*cl+1)**2
    dA = np.sqrt(np.maximum(A*A-4*B,0))
    l1 = np.sqrt(0.5*(A+dA)); l2 = np.sqrt(0.5*(A-dA))
    sB = np.sqrt(B)
    C = (V*sB+T*(V+cl)+A*ch)/(T*(V+ct)); D = sB*(V+sB*ch)/(T*(V+ct))
    dC = np.sqrt(np.maximum(C*C-4*D,0))
    l3 = np.sqrt(0.5*(C+dC)); l4 = np.sqrt(0.5*(C-dC))
    return IAB, gfun(l1)+gfun(l2)-gfun(l3)-gfun(l4)

def N_of(T, xi): return 1+vel+eta*T*xi
def T_of(L): return 10**(-0.2*L/10)

from tails import q_upper, lr_logcdf_lower
from scipy.optimize import brentq
def _q_lower(p, m):
    if m < 2e6: return chi2.ppf(p, m)
    z=norm.isf(p); t0=1-z*np.sqrt(2/m)
    f=lambda t: lr_logcdf_lower(t,m)-np.log(p)
    return m*brentq(f, t0-3*np.sqrt(2/m), min(t0+2*np.sqrt(2/m), 1-1e-9))
_cache={}
def _qpair(m):
    m=int(m)
    if m not in _cache: _cache[m]=(q_upper(eps_rob,m), _q_lower(eps_PE,m))
    return _cache[m]
def t_thr(m):
    m=np.atleast_1d(m); return np.array([_qpair(x)[0]/x for x in m]).reshape(np.shape(m))
def rwc_exact(m):
    shp=np.shape(m); ma=np.atleast_1d(m).ravel()
    out=np.array([_qpair(x)[0]/_qpair(x)[1] for x in ma])
    return out.reshape(shp) if shp else out[0]
def rwc_gauss(m): return np.asarray(t_thr(m)).reshape(np.shape(m))*(1+norm.ppf(1-eps_PE)*np.sqrt(2/m))
def psi(r): return 0.5*(1/r-1+np.log(r))
def psi_inv(u):
    u = np.atleast_1d(u); out = np.ones_like(u, float)
    lo = np.ones_like(u)*(1+1e-15); hi = np.ones_like(u)*1e4
    for _ in range(200):
        mid = 0.5*(lo+hi); f = psi(mid)-u
        hi = np.where(f>0, mid, hi); lo = np.where(f>0, lo, mid)
    return 0.5*(lo+hi)
def rwc_chern(m): return np.asarray(t_thr(m)).reshape(np.shape(m))*psi_inv(np.log(1/eps_PE)/np.asarray(m,float))

def rate(N, Rpe_bits, m):
    """R = p_ec * ell / N, ell = n R_pe - sqrt(n) Delta + Theta."""
    n = N-m
    return (n*p_ec/N)*(Rpe_bits - DAEP/np.sqrt(n) + THETA/n)

def mgrid(N, k=200):
    return np.unique(np.logspace(3.3, np.log10(0.95*N), k).astype(np.int64))

def keyrate_trusted(N, rule, T0, k=300):
    m = mgrid(N, k); r = rule(m); N0 = N_of(T0, xi0)
    xw = xi0 + (r-1)*N0/(eta*T0)
    I, X = gg02(T0, xw); R = rate(N, beta*I-X, m)
    i = np.nanargmax(R); return max(R[i],0.0), m[i]

def keyrate_kappa(N, kap, T0, model='A', joint=True, k=60, ku=21, kw=15):
    """Calibration-aware composable rate. Model A: adversarial gauge, honest u0=1.
       Model B: honest drift within kappa; threshold rescaled; correlation window."""
    m = mgrid(N, k)[:,None,None]; N0 = N_of(T0, xi0)
    r = rwc_exact(m)
    if model=='B': r = r/(1-kap)
    u = np.linspace(1-kap, 1+kap, ku)[None,:,None]
    w = (np.linspace(1-kap, 1+kap, kw) if model=='B' else np.array([1.0]))[None,None,:]
    T = u*T0/w
    xi = (u*r*N0 - (1+vel))/(eta*T)
    xi = np.minimum(xi, XIMAX)                    # capped fiber (physical domain), Lemma 5
    ok = (T<=1) & (T>=1e-3) & (xi>=0)
    I, X = gg02(np.where(ok,T,T0), np.where(ok,xi,xi0))
    if joint:
        kv = np.where(ok, beta*I-X, np.inf); Rpe = kv.min(axis=(1,2))
    else:
        Rpe = np.where(ok,I,np.inf).min(axis=(1,2))*beta - np.where(ok,X,-np.inf).max(axis=(1,2))
    Rpe = np.where(np.isfinite(Rpe), Rpe, -np.inf)   # worst case outside physical domain: no key
    mm = m[:,0,0]; R = rate(N, Rpe, mm)
    i = int(np.nanargmax(R)); return max(R[i], 0.0), int(mm[i])
