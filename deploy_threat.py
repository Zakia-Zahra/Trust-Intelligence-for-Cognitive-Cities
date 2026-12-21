import pandas as pd, numpy as np, pickle, time, warnings, xgboost as xgb; warnings.filterwarnings('ignore')
exec(open('fuse_eval.py').read().split("V4=['behavioral'")[0])
import fold_run
from sklearn.metrics import average_precision_score, precision_recall_curve
NAMES=['raw','union','behavioral','device','context','reputation_graph']
Zs=fold_run.setup(1); U=Zs['Uun']; te=Zs['te']; trs=Zs['trs']; y=Zs['y']
M={**pickle.load(open('models_fold1_global.pkl','rb')),**pickle.load(open('models_fold1_views.pkl','rb'))}
G=pickle.load(open('fold1_global.pkl','rb')); W=pickle.load(open('fold1_views.pkl','rb')); P={**G,**W}; yv=P['y']['vb']; yt=P['y']['te']
for n,(b,cols,bi) in M.items(): b.set_param({'nthread':1})
def predict(name,A):  # A: DataFrame of all columns for rows
    b,cols,bi=M[name]; return b.inplace_predict(A[cols].values.astype('float32'),iteration_range=(0,bi+1))
lgz=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
Zv=lambda nm:np.c_[tuple(lgz(P[n]['vb']) for n in nm)]
fX,_=fit_lr(Zv(['raw']),yv,False); fS,_=fit_lr(Zv(['raw','union']),yv,False); fT,wT=fit_lr(Zv(NAMES),yv,True); fA,_=fit_lr(Zv(NAMES[2:]),yv,True)
def all_scores(A):
    pr={n:predict(n,A) for n in NAMES}; z={n:lgz(pr[n]) for n in NAMES}
    return {'XGBoost':fX(z['raw'][:,None]),'Stacking':fS(np.c_[z['raw'],z['union']]),'TrustScore':fT(np.c_[tuple(z[n] for n in NAMES)]),'Agents only':fA(np.c_[tuple(z[n] for n in NAMES[2:])])}
def thr(y_,s):
    p,r,t=precision_recall_curve(y_,s); f=2*p*r/(p+r+1e-12); return t[np.nanargmax(f[:-1])]
S0v=all_scores(U.iloc[Zs['vb_']]); TH={k:thr(yv,v) for k,v in S0v.items()}
Ute=U.iloc[te].reset_index(drop=True); S0=all_scores(Ute)
print('check PR-AUC (should match fold-1 results):',{k:round(average_precision_score(yt,v),4) for k,v in S0.items()},flush=True)
# ---------------- deployment: latency at batch size 1, model size ----------------
rng=np.random.RandomState(0); samp=rng.choice(len(Ute),1000,replace=False)
rows=[];  
def bench(fn,n=1000,warm=100):
    for i in range(warm): fn(samp[i%len(samp)])
    t=[]
    for i in range(n):
        s=time.perf_counter_ns(); fn(samp[i%len(samp)]); t.append((time.perf_counter_ns()-s)/1000)
    return np.median(t),np.percentile(t,95)
arrs={n:Ute[M[n][1]].values.astype('float32') for n in NAMES}
for n in NAMES:
    b,cols,bi=M[n]; A=arrs[n]; med,p95=bench(lambda i:b.inplace_predict(A[i:i+1],iteration_range=(0,bi+1)))
    kb=len(b[:bi+1].save_raw('ubj'))/1024; rows.append(dict(component=n,trees=bi+1,features=len(cols),size_kb=round(kb,1),latency_us_median=round(med,1),latency_us_p95=round(p95,1)))
def full(i):
    z=np.empty(6)
    for j,n in enumerate(NAMES):
        b,cols,bi=M[n]; z[j]=b.inplace_predict(arrs[n][i:i+1],iteration_range=(0,bi+1))[0]
    zz=np.log(np.clip(z,1e-6,1-1e-6)/(1-np.clip(z,1e-6,1-1e-6))); return fT(zz[None,:])
med,p95=bench(full,500,50); rows.append(dict(component='TrustScore end-to-end (6 models + fusion)',trees=sum(M[n][2]+1 for n in NAMES),features='-',size_kb=round(sum(r['size_kb'] for r in rows),1),latency_us_median=round(med,1),latency_us_p95=round(p95,1)))
def edge(i):
    z=np.empty(4)
    for j,n in enumerate(NAMES[2:]):
        b,cols,bi=M[n]; z[j]=b.inplace_predict(arrs[n][i:i+1],iteration_range=(0,bi+1))[0]
    zz=np.log(np.clip(z,1e-6,1-1e-6)/(1-np.clip(z,1e-6,1-1e-6))); return fA(zz[None,:])
med,p95=bench(edge,500,50); rows.append(dict(component='Edge subset (4 agents + fusion)',trees=sum(M[n][2]+1 for n in NAMES[2:]),features='-',size_kb=round(sum(r['size_kb'] for r in rows[2:6]),1),latency_us_median=round(med,1),latency_us_p95=round(p95,1)))
b,cols,bi=M['raw']; A=Ute[cols].values.astype('float32')
def shapone(i): b.predict(xgb.DMatrix(A[i:i+1]),pred_contribs=True,iteration_range=(0,bi+1))
med,p95=bench(shapone,300,30); rows.append(dict(component='SHAP (pred_contribs) for the explainability agent',trees=bi+1,features=len(cols),size_kb='-',latency_us_median=round(med,1),latency_us_p95=round(p95,1)))
D=pd.DataFrame(rows); D.to_csv('deploy_measurements.csv',index=False); print(D.to_string(index=False),flush=True)
# ---------------- simulated feature drift (test window) ----------------
num=[c for c in U.columns if U[c].iloc[trs].nunique()>20]; mu=U[num].iloc[trs].mean(); sd=U[num].iloc[trs].std().replace(0,1)
dr=[]; base=S0
for s in [0.0,0.1,0.2,0.4]:
    A=Ute.copy(); rr=np.random.RandomState(11); A[num]=A[num].values+rr.normal(0,1,A[num].shape)*sd.values*s
    S=all_scores(A)
    for k in ['XGBoost','Stacking','TrustScore']: dr.append(dict(drift=s,model=k,pr=average_precision_score(yt,S[k]),mean_abs_shift=np.mean(np.abs(S[k]-base[k]))))
DR=pd.DataFrame(dr); DR.to_csv('drift_ieee.csv',index=False); print(DR.round(4).pivot(index='drift',columns='model',values='pr').to_string()); print(DR.round(5).pivot(index='drift',columns='model',values='mean_abs_shift').to_string(),flush=True)
# ---------------- A1: feature-space evasion on the final design ----------------
legit=U.iloc[trs][yv[:0].tolist() or slice(None)]  # placeholder
ytr=y[trs]; mu_l=U[num].iloc[trs][ytr==0].mean()
fi=np.where(yt==1)[0]; mim=[]
for a in [0.0,0.25,0.5,0.75,0.9]:
    A=Ute.iloc[fi].copy(); A[num]=(1-a)*A[num].values+a*mu_l.values; S=all_scores(A)
    mim.append(dict(alpha=a,**{k:(S[k]>=TH[k]).mean() for k in ['XGBoost','Stacking','TrustScore','Agents only']}))
MI=pd.DataFrame(mim); MI.to_csv('mimicry_ieee.csv',index=False); print(MI.round(3).to_string(index=False),flush=True)
# ---------------- A3: explanation manipulation (targeted search on low-importance features) ----------------
b,cols,bi=M['raw']; imp=pd.Series(b.get_score(importance_type='gain')); allc=[f'f{i}' for i in range(len(cols))]
gain=np.array([imp.get(f'f{i}',0.0) for i in range(len(cols))]); order=np.argsort(gain); lowc=[cols[i] for i in order[:len(cols)//2] if cols[i] in num]
sdl=sd[lowc].values; Af=Ute.iloc[fi][cols].values.astype('float32'); 
def kappa(Am):
    c=b.predict(xgb.DMatrix(Am),pred_contribs=True,iteration_range=(0,bi+1))[:,:-1]; a=np.abs(c); return np.sort(a,1)[:,::-1][:,:3].sum(1)/(a.sum(1)+1e-9)
k0=kappa(Af); z0=b.predict(xgb.DMatrix(Af),output_margin=True,iteration_range=(0,bi+1)); best_k=k0.copy(); best=Af.copy(); lowi=[cols.index(c) for c in lowc]
rr=np.random.RandomState(5)
for t in range(15):
    cand=Af.copy(); msk=rr.rand(len(Af),len(lowi))<0.5; cand[:,lowi]=cand[:,lowi]+msk*rr.normal(0,1,(len(Af),len(lowi)))*sdl
    z=b.predict(xgb.DMatrix(cand),output_margin=True,iteration_range=(0,bi+1)); kk=kappa(cand); ok=(np.abs(z-z0)<0.25)&(kk>best_k); best[ok]=cand[ok]; best_k[ok]=kk[ok]
z1=b.predict(xgb.DMatrix(best),output_margin=True,iteration_range=(0,bi+1)); q=np.quantile(k0,[.2,.8])
A3=dict(kappa_before=k0.mean(),kappa_after=best_k.mean(),mean_abs_logit_change=np.mean(np.abs(z1-z0)),share_lowest_quintile_before=(k0<=q[0]).mean(),share_lowest_quintile_after=(best_k<=q[0]).mean(),share_top_quintile_before=(k0>=q[1]).mean(),share_top_quintile_after=(best_k>=q[1]).mean(),moved_from_lowest_to_above_median=((k0<=q[0])&(best_k>np.median(k0))).sum()/max((k0<=q[0]).sum(),1))
print('A3',{k:round(float(v),3) for k,v in A3.items()}); pd.Series(A3).to_csv('kappa_attack.csv')
