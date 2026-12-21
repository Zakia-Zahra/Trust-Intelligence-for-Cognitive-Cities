"""Seed repetitions / label-poisoning evaluation (fold 1) and the edge-to-cloud cascade (four folds).
Run after fold_run.py has produced fold1{,_s2,_s3,_f30}_{global,views}.pkl and fold{1..4}_{global,views}.pkl."""
import pandas as pd, numpy as np, pickle, itertools, warnings; warnings.filterwarnings('ignore')
exec(open('fuse_eval.py').read().split("V4=['behavioral'")[0])
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
NAMES=['raw','union','behavioral','device','context','reputation_graph']
# ---- seeds and label poisoning (fold 1) ----
rows=[]
for tag,lab in [('','seed 1 (reported)'),('_s2','seed 2'),('_s3','seed 3'),('_f30','30% fraud labels flipped')]:
    G=pickle.load(open(f'fold1{tag}_global.pkl','rb')); W=pickle.load(open(f'fold1{tag}_views.pkl','rb')); P={**G,**W}; y=P['y']; yt=y['te']; at,av=P['amt_te'],P['amt_vb']
    Z=lambda nm,part:np.c_[tuple(lg(P[n][part]) for n in nm)]
    for name,(nm,nn) in {'XGBoost':(['raw'],False),'Stacking':(['raw','union'],False),'Agents only':(NAMES[2:],True),'TrustScore':(NAMES,True)}.items():
        f,w=fit_lr(Z(nm,'vb'),y['vb'],nn); st=f(Z(nm,'te')); sv=f(Z(nm,'vb')); tb,ts=tune(sv,y['vb'],av,10,1); c=per_txn(st,yt,at,tb,ts,10,1)
        rows.append(dict(run=lab,model=name,auc=roc_auc_score(yt,st),pr=average_precision_score(yt,st),brier=brier_score_loss(yt,st),cost=c.mean()*1000))
pd.DataFrame(rows).to_csv('seeds_flip_results.csv',index=False)
# ---- edge-to-cloud cascade (capacity-constrained thresholds) ----
RATES=[.10,.07,.05,.04,.03,.02,.015,.01,.007,.004,.002]
def tune_cap(s,esc,y,amt,cfp,csu):
    best=None; er=esc.mean()
    for fs_tot,fb in itertools.product(RATES,RATES):
        if fb>fs_tot or fs_tot>er+1e-9: continue
        tb=np.quantile(s,1-fb); ts=np.quantile(s,1-fs_tot); v=per_txn(s,y,amt,tb,ts,cfp,csu).sum()
        if best is None or v<best[0]: best=(v,tb,ts)
    return best[1],best[2]
rows=[]
for k in [1,2,3,4]:
    G=pickle.load(open(f'fold{k}_global.pkl','rb')); W=pickle.load(open(f'fold{k}_views.pkl','rb')); P={**G,**W}; y=P['y']; yt=y['te']; at,av=P['amt_te'],P['amt_vb']
    Z=lambda nm,part:np.c_[tuple(lg(P[n][part]) for n in nm)]
    fT,_=fit_lr(Z(NAMES,'vb'),y['vb'],True); fE,_=fit_lr(Z(NAMES[2:],'vb'),y['vb'],True)
    Tv,Tt=fT(Z(NAMES,'vb')),fT(Z(NAMES,'te')); Ev,Et=fE(Z(NAMES[2:],'vb')),fE(Z(NAMES[2:],'te'))
    for e in [0.02,0.05,0.10,0.20,0.40,1.0]:
        t_e=np.quantile(Ev,1-e) if e<1 else -1.0; escv=Ev>=t_e; esct=Et>=t_e
        sv=np.where(escv,Tv,-1.0); st=np.where(esct,Tt,-1.0); tb,ts=tune_cap(sv,escv,y['vb'],av,10,1); c=per_txn(st,yt,at,tb,ts,10,1)
        rows.append(dict(fold=k,escalate=e,cost=c.mean()*1000,esc_rate=esct.mean(),fraud_escalated=esct[yt==1].mean()))
pd.DataFrame(rows).to_csv('cascade.csv',index=False)
