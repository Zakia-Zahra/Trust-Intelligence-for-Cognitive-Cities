import pandas as pd, numpy as np, pickle, itertools, warnings; warnings.filterwarnings('ignore')
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.preprocessing import StandardScaler
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
sig=lambda z:1/(1+np.exp(-np.clip(z,-30,30)))
def fit_lr(X,y,nonneg,C=0.5):
    sc=StandardScaler().fit(X); Xs=sc.transform(X); d=Xs.shape[1]
    def f(w):
        z=Xs@w[:d]+w[d]; l=np.sum(np.logaddexp(0,z)-y*z)*C+0.5*np.sum(w[:d]**2)
        g=np.r_[Xs.T@(sig(z)-y)*C+w[:d],np.sum(sig(z)-y)*C]; return l,g
    bounds=[(0,None) if nonneg else (None,None)]*d+[(None,None)]
    r=minimize(f,np.zeros(d+1),jac=True,method='L-BFGS-B',bounds=bounds); w=r.x
    return (lambda Xn: sig(sc.transform(Xn)@w[:d]+w[d])), w[:d]
def ece(y,s,b=15):
    q=pd.qcut(s,b,duplicates='drop'); d=pd.DataFrame({'s':s,'y':y,'q':q}).groupby('q',observed=True).agg(s=('s','mean'),y=('y','mean'),n=('y','size')); return (d.n*(d.s-d.y).abs()).sum()/d.n.sum()
def per_txn(score,y,amt,tb,ts,cfp,csu,q=.9):
    block=score>=tb; step=(score>=ts)&~block; allow=~(block|step)
    return (allow&(y==1))*amt+(block&(y==0))*cfp+step*csu+(step&(y==1))*(1-q)*amt
def tune(score,y,amt,cfp,csu):
    qs=np.quantile(score,[.90,.93,.95,.96,.97,.98,.985,.99,.993,.996,.998]); best=None
    for ts,tb in itertools.product(qs,qs):
        if tb<ts: continue
        v=per_txn(score,y,amt,tb,ts,cfp,csu).sum()
        if best is None or v<best[0]: best=(v,tb,ts)
    return best[1],best[2]
V4=['behavioral','device','context','reputation_graph']
rows=[]; wts=[]; boots=[]; confcorr=[]
for k in [1,2,3,4]:
    G=pickle.load(open(f'fold{k}_global.pkl','rb')); W=pickle.load(open(f'fold{k}_views.pkl','rb')); P={**G,**W}; y=G['y']; amt_t=G['amt_te']; amt_v=G['amt_vb']
    X=lambda names,part:np.c_[tuple(lg(P[n][part]) for n in names)]
    models={}
    f,_=fit_lr(X(['raw'],'vb'),y['vb'],False); models['XGBoost (tuned, calibrated)']=(f(X(['raw'],'vb')),f(X(['raw'],'te')))
    f,_=fit_lr(X(['raw','union'],'vb'),y['vb'],False); models['Stacking (2 GBM)']=(f(X(['raw','union'],'vb')),f(X(['raw','union'],'te')))
    nm=['raw']+V4
    f,w1=fit_lr(X(nm,'vb'),y['vb'],False); models['TrustScore v2 (free weights)']=(f(X(nm,'vb')),f(X(nm,'te')))
    f,w2=fit_lr(X(nm,'vb'),y['vb'],True); models['TrustScore v2 (non-negative weights)']=(f(X(nm,'vb')),f(X(nm,'te'))); wts.append(dict(fold=k,**dict(zip(nm,w2.round(3))),free_device=round(w1[2],3)))
    f,_=fit_lr(X(V4,'vb'),y['vb'],True); models['4 agents only (non-negative)']=(f(X(V4,'vb')),f(X(V4,'te')))
    tmp={}
    for name,(sv,st) in models.items():
        tb,ts=tune(sv,y['vb'],amt_v,10,1); c=per_txn(st,y['te'],amt_t,tb,ts,10,1); tmp[name]=(st,c)
        rows.append(dict(fold=k,model=name,auc=roc_auc_score(y['te'],st),pr_auc=average_precision_score(y['te'],st),brier=brier_score_loss(y['te'],st),ece=ece(y['te'],st),cost_per_1000=c.mean()*1000))
    # paired bootstrap inside fold: TrustScore(non-neg) vs XGBoost / vs stacking
    rng=np.random.RandomState(k); n=len(y['te']); idxs=[rng.randint(0,n,n) for _ in range(100)]
    a,ca=tmp['TrustScore v2 (non-negative weights)']; 
    for ref in ['XGBoost (tuned, calibrated)','Stacking (2 GBM)']:
        b,cb=tmp[ref]; dpr=np.array([average_precision_score(y['te'][i],a[i])-average_precision_score(y['te'][i],b[i]) for i in idxs]); dc=np.array([(cb[i].sum()-ca[i].sum())/len(i)*1000 for i in idxs])
        boots.append(dict(fold=k,vs=ref,d_pr_mean=dpr.mean(),d_pr_lo=np.percentile(dpr,2.5),d_pr_hi=np.percentile(dpr,97.5),cost_saving=dc.mean(),cs_lo=np.percentile(dc,2.5),cs_hi=np.percentile(dc,97.5)))
    yf=y['te']==1; 
    p,r,t=precision_recall_curve(y['vb'],P['raw']['vb']); th=t[np.nanargmax((2*p*r/(p+r+1e-12))[:-1])]
    miss=(P['raw']['te'][yf]<th).astype(int); confcorr.append(dict(fold=k,corr=np.corrcoef(G['raw']['conf_te'][yf],miss)[0,1],miss_low=miss[G['raw']['conf_te'][yf]<=np.quantile(G['raw']['conf_te'][yf],.2)].mean(),miss_high=miss[G['raw']['conf_te'][yf]>=np.quantile(G['raw']['conf_te'][yf],.8)].mean(),n_fraud=int(yf.sum())))
R=pd.DataFrame(rows); pd.set_option('display.width',220)
print(R.pivot(index='model',columns='fold',values='auc').round(4).assign(mean=lambda d:d.mean(1)).to_string()); print()
print(R.pivot(index='model',columns='fold',values='pr_auc').round(4).assign(mean=lambda d:d.mean(1)).to_string()); print()
print(R.pivot(index='model',columns='fold',values='cost_per_1000').round(0).assign(mean=lambda d:d.mean(1)).to_string()); print()
print(R.groupby('model')[['auc','pr_auc','brier','ece','cost_per_1000']].agg(['mean','std']).round(4).to_string()); print()
B=pd.DataFrame(boots); print(B.round(4).to_string(index=False)); print(); print(pd.DataFrame(wts).to_string(index=False)); print(); print(pd.DataFrame(confcorr).round(3).to_string(index=False))
R.to_csv('ieee_folds_results.csv',index=False); B.to_csv('ieee_folds_bootstrap.csv',index=False)
