import json, math, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullFormatter, FixedLocator
from scipy.stats import norm
import core
from cert import *
from tails import q_upper, logcdf
P=json.load(open('phase5.json')); R5=json.load(open('run5.json'))
BLUE,ORANGE,AQUA='#257de0','#f47230','#00b894'; INK,SUB,GRID='#191919','#666666','#e8e8e8'
plt.rcParams.update({'font.size':9,'text.color':INK,'axes.edgecolor':SUB,'axes.labelcolor':INK,'xtick.color':SUB,'ytick.color':SUB,
 'axes.titlesize':9.5,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
cmap=LinearSegmentedColormap.from_list('b',['#cce3fd','#9dc8f7','#6aabf1','#519ced','#338ced','#2370cd','#1b64be','#0f4a96','#0e3d7e'])
kaps=np.array(P['kaps']); G=P['grids']
# ---------- frontier fit on certified grid ----------
Ng,K=np.array(G['25A'][0]),np.array(G['25A'][1])
X=[];Y=[]
for i,k in enumerate(kaps):
    for j,N in enumerate(Ng):
        if K[i,j]>=0.02: X.append([1,N**(-1/3),k]); Y.append(K[i,j])
X=np.array(X);Y=np.array(Y); c,*_=np.linalg.lstsq(X,Y,rcond=None); res=np.max(abs(Y-X@c))
print(f"fit: R = {c[0]:.4f} - {-c[1]:.1f} N^-1/3 - {-c[2]:.2f} kappa ; max res {res:.4f} over {len(Y)}")
# ---------- design example (certified) ----------
def Rc(L,N,kap,mod):
    T0=core.T_of(L); _,m=core.keyrate_kappa(N,kap,T0,mod,k=80); r,_,_=rwc_safe(m)
    if mod=='B': r=up(arb(r)/(1-arb(kap)))
    LB,UB=(worst_k_mv(L,r,kap,'A',tol=1e-6) if mod=='A' else worst_k_B1(L,r,kap,tol=1e-6)); n=N-m
    return max(p_ec*(n*LB-math.sqrt(n)*DAEP+THETA)/N,0.0)
target=Rc(25,1e8,1e-3,'A'); lo_,hi_=8.0,9.5
for _ in range(30):
    mid=0.5*(lo_+hi_)
    if Rc(25,10**mid,5e-3,'A')>=target: hi_=mid
    else: lo_=mid
print(f"design: R(1e8,0.1%)={target:.5f}; needs N={10**hi_:.3e} at kappa=0.5%")
json.dump(dict(fit=c.tolist(),res=res,n=len(Y),design=(target,10**hi_)),open('figs5.json','w'))
# ---------- f10 phase diagrams (certified) ----------
fig,axes=plt.subplots(1,2,figsize=(7.4,3.0),dpi=300)
for ax,L,lev,xt in [(axes[0],25,[0.02,0.04,0.06,0.08],[1e7,1e8,1e9]),(axes[1],50,[0.004,0.008,0.012,0.016],[3e8,1e9,3e9])]:
    Ng,KA=np.array(G[f'{L}A'][0]),np.array(G[f'{L}A'][1]); NN,KK=np.meshgrid(Ng,kaps)
    cf=ax.contourf(NN,KK,KA,levels=np.linspace(0,KA.max()*1.001,9),cmap=cmap)
    cs=ax.contour(NN,KK,KA,levels=lev,colors='white',linewidths=1.1); ax.clabel(cs,fmt='%.3f',fontsize=6.5)
    for mod,col,ls in [('A',INK,'-'),('B',ORANGE,'--')]:
        bd=[(N,a) for N,a,b in G[f'{L}{mod}_bd'] if a is not None and b is not None]
        if bd: ax.plot([x[0] for x in bd],[x[1] for x in bd],color=col,lw=1.8,ls=ls,marker='o',ms=2.5)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(kaps[0],kaps[-1]); ax.set_xlim(Ng[0],Ng[-1])
    ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r'block length $N$'); ax.set_title(f'{L} km',loc='left',color=INK)
    cb=fig.colorbar(cf,ax=ax,fraction=0.05,pad=0.03); cb.ax.tick_params(labelsize=6.5)
axes[0].text(0.025,0.985,'zero\nkey',transform=axes[0].transAxes,fontsize=7,color=INK,va='top')
axes[1].text(0.03,0.93,'zero key',transform=axes[1].transAxes,fontsize=7.5,color=INK)
axes[0].set_ylabel(r'calibration tolerance $\kappa$')
axes[0].plot([],[],color=INK,lw=1.8,label='zero-key boundary, model A')
axes[0].plot([],[],color=ORANGE,lw=1.8,ls='--',label='zero-key boundary, model B')
axes[0].legend(frameon=False,fontsize=6.5,loc='lower left')
fig.text(0.985,0.5,'certified key rate (bits/symbol)',rotation=90,va='center',fontsize=8,color=INK)
fig.tight_layout(rect=[0,0,0.975,1]); fig.savefig('f10.png',bbox_inches='tight'); plt.close(fig)
# ToC graphic (square, 25 km panel)
fig,ax=plt.subplots(figsize=(3.2,3.2),dpi=300)
Ng,KA=np.array(G['25A'][0]),np.array(G['25A'][1]); NN,KK=np.meshgrid(Ng,kaps)
ax.contourf(NN,KK,KA,levels=np.linspace(0,KA.max()*1.001,9),cmap=cmap)
for mod,col,ls in [('A',INK,'-'),('B',ORANGE,'--')]:
    bd=[(N,a) for N,a,b in G[f'25{mod}_bd'] if a is not None and b is not None]
    ax.plot([x[0] for x in bd],[x[1] for x in bd],color=col,lw=2,ls=ls)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'block length $N$'); ax.set_ylabel(r'calibration tolerance $\kappa$')
ax.set_title('certified key, 25 km',loc='left',color=INK,fontsize=9)
fig.tight_layout(); fig.savefig('toc.png',bbox_inches='tight'); plt.close(fig)
# ---------- f8 key vs N (curves: float; markers: certified Table 2) ----------
Ngr=np.logspace(6.6,9.6,26)
fig,axes2=plt.subplots(1,2,figsize=(7.0,2.9),dpi=300)
for ax,L in [(axes2[0],25),(axes2[1],50)]:
    T0=core.T_of(L); I0,X0=core.gg02(T0,core.xi0); Kinf=p_ec*(core.beta*I0-X0)
    e=[core.keyrate_trusted(N,core.rwc_exact,T0,150)[0] for N in Ngr]
    g=[core.keyrate_trusted(N,core.rwc_gauss,T0,150)[0] for N in Ngr]
    ch=[core.keyrate_trusted(N,core.rwc_chern,T0,150)[0] for N in Ngr]
    ax.axhline(Kinf,color=SUB,lw=1.2,ls=(0,(4,3))); ax.text(Ngr[-1],Kinf*0.965,r'$p_{\rm ec}K_\infty/\ln 2$',color=SUB,va='top',ha='right',fontsize=8)
    ax.plot(Ngr,ch,color=AQUA,lw=2,label='Chernoff certificate')
    ax.plot(Ngr,g,color=ORANGE,lw=2,label='Gaussian quantile (approx.)')
    ax.plot(Ngr,e,color=BLUE,lw=2,label='exact quantile')
    pts=[(t['N'],t['R_cert']) for t in R5['tab'] if t['L']==L]
    ax.plot([p[0] for p in pts],[p[1] for p in pts],'o',color=INK,ms=4,label='certified (Table 2)')
    ax.set_xscale('log'); ax.grid(True,color=GRID,lw=0.7); ax.set_axisbelow(True)
    ax.set_xlabel(r'block length $N$'); ax.set_title(f'{L} km',loc='left',color=INK); ax.set_ylim(0,Kinf*1.18)
axes2[0].set_ylabel('secret key rate  (bits/symbol)'); axes2[0].legend(frameon=False,fontsize=7,loc='center left')
fig.tight_layout(); fig.savefig('f8.png',bbox_inches='tight'); plt.close(fig)
# ---------- f9 ----------
T0=core.T_of(25); N0=core.N_of(T0,core.xi0); ln2=math.log(2); alpha,delta=1e-3,1e-10
Ns=np.array(R5['Ns']); ms=np.array(R5['ms'])
xig=np.linspace(core.xi0,core.xi0+0.3,3000001); chig=core.gg02(T0,xig)[1]*ln2
def rstar(dc): return core.N_of(T0,np.interp(chig[0]+dc,chig,xig))/N0
def mstar(r):
    lo_,hi_=10.0,1e14
    for _ in range(110):
        mid=math.sqrt(lo_*hi_); okv=logcdf(q_upper(alpha,mid)/r,mid)<=math.log(delta)
        hi_,lo_=(mid,lo_) if okv else (hi_,mid)
    return hi_
chiNp=(core.gg02(T0,core.xi0+1e-7)[1]-core.gg02(T0,core.xi0)[1])*ln2/1e-7/(core.eta*T0); sig=(core.eta*T0*core.VA+N0)/N0
C=2*(norm.isf(alpha)+norm.isf(delta))**2*(N0*chiNp)**2
dKL=(1-alpha)*math.log((1-alpha)/delta)+alpha*math.log(alpha/(1-delta))
def psi(r): return 0.5*(1/r-1+math.log(r))
dcs=np.logspace(-4.5,-1.0,22); ex=[mstar(rstar(d)) for d in dcs]
kl=[dKL/psi(rstar(d)) for d in dcs]; un=[dKL/psi(1+sig*(math.exp(2*d)-1)) for d in dcs]
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.0,2.9),dpi=300)
a1.plot(Ns,ms,'o-',color=BLUE,lw=2,ms=4.5,label=r'optimal $m^\star$ (numerical)')
a1.plot(Ns,R5['mcoef']*Ns**(2/3),color=SUB,lw=1.4,ls=(0,(4,3)),label=r'predicted $51\,N^{2/3}$')
a1.set_xscale('log');a1.set_yscale('log');a1.grid(True,color=GRID,lw=0.7);a1.set_axisbelow(True)
a1.set_xlabel(r'block length $N$');a1.set_ylabel(r'estimation budget $m^\star$')
a1.set_title('(a) optimal estimation budget, 25 km',loc='left',color=INK);a1.legend(frameon=False,fontsize=7.5,loc='upper left')
a2.plot(dcs,ex,color=BLUE,lw=2,label='exact optimum (UMP test)')
a2.plot(dcs,C/dcs**2,color=SUB,lw=1.4,ls=(0,(4,3)),label=r'local law $C_{\rm det}\,\Delta\chi^{-2}$')
a2.plot(dcs,kl,color=ORANGE,lw=2,label='binary-divergence converse')
a2.plot(dcs,un,color=AQUA,lw=2,label='universal converse')
for k,v in R5['det'].items(): a2.errorbar([float(k)],[0.5*(v[0]+v[1])],fmt='s',color=INK,ms=4)
a2.plot([],[],'s',color=INK,ms=4,label='certified bracket')
a2.set_xscale('log');a2.set_yscale('log');a2.grid(True,color=GRID,lw=0.7);a2.set_axisbelow(True)
a2.set_xlabel(r'hidden leakage to exclude $\Delta\chi$ (nats)');a2.set_ylabel(r'estimation rounds $N_{\rm PE}$')
a2.set_title(r'(b) detection cost, $\alpha=10^{-3}$, $\delta=10^{-10}$',loc='left',color=INK)
a2.legend(frameon=False,fontsize=6.5,loc='lower left')
fig.tight_layout(); fig.savefig('f9.png',bbox_inches='tight'); plt.close(fig)
print('figures done')
