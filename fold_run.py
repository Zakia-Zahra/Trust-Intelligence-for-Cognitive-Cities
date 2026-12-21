import pandas as pd, numpy as np, time, pickle, sys, xgboost as xgb, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score
FOLDS={1:(.40,.48,.62),2:(.52,.60,.74),3:(.64,.72,.86),4:(.74,.82,1.0)}
VFILE='ieee_V40.pkl'; UNION_DEPTHS=[6]
def load():
    S=pickle.load(open('ieee_stage1.pkl','rb')); df,X=S['df'],S['X']
    F=pickle.load(open('ieee_stage3_feats.pkl','rb')); F=F[[c for c in F.columns if not c.startswith('rep_') and c!='hour']].reset_index(drop=True)
    V=pd.read_pickle(VFILE).reset_index(drop=True); F['has_identity']=df.DeviceInfo.notna().astype('float32').values
    return df.reset_index(drop=True),X.reset_index(drop=True),F,V
def reputation(df,tr,y,a=20.0):
    n=len(df); prior=y[tr].mean(); out={}; fold=np.random.RandomState(0).randint(0,5,len(tr))
    for name,col in {'rep_card':'card_key','rep_uid':'uid','rep_dev':'dev','rep_email':'P_emaildomain','rep_addr':'addr1','rep_card1':'card1'}.items():
        kv=df[col].astype(str).where(df[col].notna(),'NA_').values; dtr=pd.DataFrame({'k':kv[tr],'y':y[tr],'f':fold}); st=dtr.groupby('k').y.agg(['sum','count'])
        rate=np.full(n,np.nan,dtype='float32'); cnt=np.zeros(n,dtype='float32'); nt=np.setdiff1d(np.arange(n),tr); ks=pd.Series(kv[nt])
        rate[nt]=(ks.map(st['sum']).fillna(0).values+a*prior)/(ks.map(st['count']).fillna(0).values+a); cnt[nt]=ks.map(st['count']).fillna(0).values
        o=np.zeros(len(tr)); c=np.zeros(len(tr))
        for f in range(5):
            stf=dtr[dtr.f!=f].groupby('k').y.agg(['sum','count']); mk=dtr.f.values==f
            mm=dtr.k[mk].map(stf['sum']).fillna(0).values; cc=dtr.k[mk].map(stf['count']).fillna(0).values; o[mk]=(mm+a*prior)/(cc+a); c[mk]=cc
        rate[tr]=o; cnt[tr]=c; out[name]=rate; out[name+'_n']=cnt
    return pd.DataFrame(out)
def fit_best(Xtr,ytr,Xa,ya,depths,t0,rounds=250,eta=.12,label='',xseed=42):
    best=None
    for d in depths:
        P=dict(objective='binary:logistic',max_depth=d,eta=eta,subsample=.8,colsample_bytree=.6,tree_method='hist',max_bin=128,nthread=1,seed=xseed,eval_metric='aucpr')
        dtr=xgb.DMatrix(Xtr,label=ytr); da=xgb.DMatrix(Xa,label=ya)
        b=xgb.train(P,dtr,rounds,evals=[(da,'a')],early_stopping_rounds=25,verbose_eval=False)
        sc=b.best_score
        if best is None or sc>best[0]: best=(sc,d,b)
        print(f'   {label} depth {d}: val_a aucpr {sc:.4f} (iter {b.best_iteration}) t={time.time()-t0:.0f}s',flush=True)
    return best
def setup(k,seed=1,flip=0.0):
    df,X,F,V=load(); n=len(df); y=df.isFraud.values; a,b,c=[int(n*f) for f in FOLDS[k]]
    tr=np.arange(0,a); vi=np.arange(a,b); te=np.arange(b,c); va_,vb_=vi[:len(vi)//2],vi[len(vi)//2:]
    ylab=y.copy()
    if flip>0:
        fr=tr[y[tr]==1]; ylab[np.random.RandomState(7).choice(fr,int(flip*len(fr)),replace=False)]=0
    rng=np.random.RandomState(seed); neg=tr[y[tr]==0]; trs=np.sort(np.r_[tr[y[tr]==1],rng.choice(neg,int(len(neg)*.4),replace=False)])
    R=reputation(df,tr,ylab); H=pd.concat([F,R],axis=1)
    Uraw=pd.concat([X,V],axis=1); Uun=pd.concat([Uraw,H],axis=1)
    cols=list(Uun.columns); D=[c_ for c_ in cols if c_[0]=='D' and c_[1:].isdigit()]; C=[c_ for c_ in cols if c_[0]=='C' and c_[1:].isdigit()]; M=[c_ for c_ in cols if c_[0]=='M' and c_[1:].isdigit()]
    views={'behavioral':['TransactionAmt','hour','card_prior_n','card_dt_prev','card_amt_prev_ratio','card_amt_z','uid_prior_n','uid_dt_prev']+D+C,
     'device':['DeviceType','id_30','id_31','id_14','id_17','id_19','id_20','has_identity','dev_new_for_uid','uid_prior_devs','dev_fanout_cards','dev_prior_n','rep_dev','rep_dev_n'],
     'context':['addr1','addr2','dist1','dist2','P_emaildomain','R_emaildomain','ProductCD','card4','card6','hour','addr_new_for_card','email_new_for_card','TransactionAmt']+M,
     'reputation_graph':['rep_card','rep_card_n','rep_uid','rep_uid_n','rep_dev','rep_dev_n','rep_email','rep_email_n','rep_addr','rep_addr_n','rep_card1','rep_card1_n','dev_fanout_cards','uid_prior_n']}
    views={kk:[c_ for c_ in v if c_ in Uun.columns] for kk,v in views.items()}
    return dict(df=df,y=y,ylab=ylab,trs=trs,va_=va_,vb_=vb_,te=te,Uraw=Uraw,Uun=Uun,views=views,amt=df.TransactionAmt.values)
def run(k,stage,seed=1,flip=0.0,save=False,tag=''):
    t0=time.time(); Z=setup(k,seed,flip); y=Z['y']; ylab=Z['ylab']; trs,va_,vb_,te=Z['trs'],Z['va_'],Z['vb_'],Z['te']; print(f'fold {k} setup {time.time()-t0:.0f}s train rows (down-sampled) {len(trs)}',flush=True)
    fn=f'fold{k}{tag}_{stage}.pkl'; pred={}; models={}
    def go(name,U,cols,depths,**kw):
        sc,d,b=fit_best(U.iloc[trs][cols].values.astype('float32'),ylab[trs],U.iloc[va_][cols].values.astype('float32'),y[va_],depths,t0,label=name,xseed=41+seed,**kw)
        pred[name]={p:b.predict(xgb.DMatrix(U.iloc[i][cols].values.astype('float32')),iteration_range=(0,b.best_iteration+1)) for p,i in [('va',va_),('vb',vb_),('te',te)]}; pred[name]['depth']=d
        models[name]=(b,cols,b.best_iteration)
        if name=='raw':
            for p,i in [('vb',vb_),('te',te)]:
                a=np.abs(b.predict(xgb.DMatrix(U.iloc[i][cols].values.astype('float32')),pred_contribs=True,iteration_range=(0,b.best_iteration+1))[:,:-1]); pred[name]['conf_'+p]=np.sort(a,1)[:,::-1][:,:3].sum(1)/(a.sum(1)+1e-9)
    if stage=='global':
        go('raw',Z['Uraw'],list(Z['Uraw'].columns),[5,7]); go('union',Z['Uun'],list(Z['Uun'].columns),UNION_DEPTHS)
    else:
        for name,cs in Z['views'].items(): go(name,Z['Uun'],cs,[3,5])
    pred['y']={p:y[i] for p,i in [('va',va_),('vb',vb_),('te',te)]}; pred['amt_te']=Z['amt'][te]; pred['amt_vb']=Z['amt'][vb_]; pred['has_te']=Z['Uun']['has_identity'].values[te]
    pickle.dump(pred,open(fn,'wb'))
    if save: pickle.dump(models,open(f'models_fold{k}{tag}_{stage}.pkl','wb'))
    print('saved',fn,f'{time.time()-t0:.0f}s',flush=True)
if __name__=='__main__':
    import argparse; ap=argparse.ArgumentParser(); ap.add_argument('fold',type=int); ap.add_argument('stage'); ap.add_argument('--seed',type=int,default=1); ap.add_argument('--flip',type=float,default=0.0); ap.add_argument('--save',action='store_true'); ap.add_argument('--tag',default='')
    ap.add_argument('--union_depths',default='6',help='depths searched for the all-fields model (chapter: 6; revision check: 5,6,7)')
    ap.add_argument('--vfile',default='ieee_V40.pkl',help='V-column file (revision check: ieee_V40_sel40.pkl)')
    a=ap.parse_args(); VFILE=a.vfile; UNION_DEPTHS=[int(d) for d in a.union_depths.split(',')]
    run(a.fold,a.stage,a.seed,a.flip,a.save,a.tag)
