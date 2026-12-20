"""Accurate chi-square tails for large m: Lugannani-Rice saddlepoint (Gamma family)."""
import numpy as np
from scipy.stats import norm, chi2
from scipy.optimize import brentq
def lr_logcdf_lower(t, m):
    """log P[chi2_m/m <= t] for t<1 (lower tail)."""
    th = 0.5*(1-1/t)                          # saddlepoint (<0)
    phi = 0.5*(t-1-np.log(t))
    w = -np.sqrt(2*m*phi); u = th*np.sqrt(2*m)*t
    # P = Phi(w) + pdf(w)(1/w - 1/u)  -> compute in log space via ratio
    lp = norm.logcdf(w); lpdf = norm.logpdf(w)
    corr = np.exp(lpdf-lp)*(1/w-1/u)
    return lp + np.log1p(corr)
def lr_logsf_upper(t, m):
    th = 0.5*(1-1/t); phi = 0.5*(t-1-np.log(t))
    w = np.sqrt(2*m*phi); u = th*np.sqrt(2*m)*t
    lp = norm.logsf(w); lpdf = norm.logpdf(w)
    corr = np.exp(lpdf-lp)*(1/u-1/w)
    return lp + np.log1p(-corr) if corr<1 else lp
def q_upper(p, m):
    """x with P[chi2_m > x] = p."""
    if m < 2e6: return chi2.isf(p, m)
    f = lambda t: lr_logsf_upper(t, m) - np.log(p)
    z = norm.isf(p); t0 = 1+z*np.sqrt(2/m)
    return m*brentq(f, 1+1e-12, t0*1.5+1e-3)
def logcdf(x, m):
    if m < 2e6: return chi2.logcdf(x, m)
    return lr_logcdf_lower(x/m, m)
