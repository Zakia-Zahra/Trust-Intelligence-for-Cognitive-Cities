"""Consolidated data preparation for the IEEE-CIS experiments (run once).
Input : ieee/train_transaction.csv, ieee/train_identity.csv (Kaggle IEEE-CIS Fraud Detection, labelled part only)
Output: ieee_stage1.pkl (df, X), ieee_stage3_feats.pkl (causal history features), ieee_V40.pkl (40 selected V columns)
"""
import pandas as pd, numpy as np, pickle, time, sys, argparse, xgboost as xgb, warnings; warnings.filterwarnings('ignore')
ap=argparse.ArgumentParser(); ap.add_argument('--sel_frac',type=float,default=0.45,help='share of the earliest transactions used to select the 40 V columns (chapter: 0.45)')
ap.add_argument('--v_only',action='store_true',help='only redo the V-column selection (stage 1 and history files must exist)')
ap.add_argument('--vout',default='ieee_V40.pkl'); ARGS=ap.parse_args()
if ARGS.v_only:
    hdr=pd.read_csv('ieee/train_transaction.csv',nrows=0).columns.tolist(); t0=time.time()
    y=pd.read_csv('ieee/train_transaction.csv',usecols=['isFraud']).isFraud.values
    vc=[c for c in hdr if c.startswith('V') and c[1:].isdigit()]; parts=[]
    for ch in pd.read_csv('ieee/train_transaction.csv',usecols=vc,chunksize=100000,dtype='float32'): parts.append(ch)
    V=pd.concat(parts,ignore_index=True).astype('float32'); n=len(V); a=int(n*ARGS.sel_frac)
    rng=np.random.RandomState(0); idx=np.where(y[:a]==1)[0].tolist()+rng.choice(np.where(y[:a]==0)[0],60000,replace=False).tolist()
    b=xgb.train(dict(objective='binary:logistic',max_depth=5,eta=.15,subsample=.8,colsample_bytree=.5,tree_method='hist',nthread=1,max_bin=64),xgb.DMatrix(V.iloc[idx],label=y[idx]),80)
    keepV=list(pd.Series(b.get_score(importance_type='gain')).sort_values(ascending=False).head(40).index)
    V[keepV].to_pickle(ARGS.vout); print('V40 (sel_frac=%.2f)'%ARGS.sel_frac,keepV[:8],round(time.time()-t0),'s'); sys.exit(0)
t0=time.time()
hdr=pd.read_csv('ieee/train_transaction.csv',nrows=0).columns.tolist()
keep=['TransactionID','isFraud','TransactionDT','TransactionAmt','ProductCD','card1','card2','card3','card4','card5','card6','addr1','addr2','dist1','dist2','P_emaildomain','R_emaildomain']
keep+=[c for c in hdr if c.startswith('C') and c[1:].isdigit()]+[c for c in hdr if c.startswith('D') and c[1:].isdigit()]+[c for c in hdr if c.startswith('M') and c[1:].isdigit()]
tr=pd.read_csv('ieee/train_transaction.csv',usecols=keep)
idn=pd.read_csv('ieee/train_identity.csv',usecols=['TransactionID','DeviceType','DeviceInfo','id_30','id_31','id_33','id_34','id_14','id_17','id_19','id_20'])
df=tr.merge(idn,on='TransactionID',how='left')
for c in ['card4','P_emaildomain']: df[c]=df[c].astype('category')
assert df.TransactionDT.is_monotonic_increasing
f=lambda c: df[c].astype(str)
df['card_key']=f('card1')+'|'+f('card2')+'|'+f('card3')+'|'+f('card5')
df['uid']=df['card_key']+'|'+f('addr1')
df['dev']=np.where(df.DeviceInfo.notna(),f('DeviceInfo')+'|'+f('id_30')+'|'+f('id_31')+'|'+f('id_33'),None)
df['hour']=((df.TransactionDT//3600)%24).astype(int); df['logamt']=np.log1p(df.TransactionAmt)
cat=['ProductCD','card4','card6','P_emaildomain','R_emaildomain','DeviceType','id_30','id_31','M1','M2','M3','M4','M5','M6','M7','M8','M9']
X=df.drop(columns=['TransactionID','isFraud','TransactionDT','card_key','uid','dev','DeviceInfo','id_33','id_34','logamt'],errors='ignore').copy()
for c in cat:
    if c in X: X[c]=X[c].astype('category').cat.codes.replace(-1,np.nan)
for c in X.columns:
    if X[c].dtype==object: X[c]=pd.to_numeric(X[c],errors='coerce')
X=X.astype('float32'); print('X',X.shape,round(time.time()-t0),'s',flush=True)
dfs=df.drop(columns=[c for c in df.columns if c.startswith(('M','D')) and c[1:].isdigit()])
pickle.dump(dict(df=dfs,X=X),open('ieee_stage1.pkl','wb'))
df['dev']=df['dev'].where(df['DeviceInfo'].notna(),None)
g=df.groupby('card_key',sort=False); F={}
F['card_prior_n']=g.cumcount().values; F['card_dt_prev']=g.TransactionDT.diff().values; F['card_amt_prev_ratio']=(df.logamt-g.logamt.shift(1)).values
cm=g.logamt.transform(lambda v:v.shift(1).expanding().mean()); cs=g.logamt.transform(lambda v:v.shift(1).expanding().std())
F['card_amt_z']=((df.logamt-cm)/(cs.fillna(0)+0.5)).values
gu=df.groupby('uid',sort=False); F['uid_prior_n']=gu.cumcount().values; F['uid_dt_prev']=gu.TransactionDT.diff().values
hasd=df.dev.notna(); first_ud=(~df.duplicated(['uid','dev']))&hasd
F['dev_new_for_uid']=np.where(hasd,first_ud.astype(float),np.nan)
F['uid_prior_devs']=first_ud.astype(int).groupby(df.uid).cumsum().where(hasd).values
first_cd=(~df.duplicated(['dev','card_key']))&hasd
F['dev_fanout_cards']=first_cd.astype(int).groupby(df.dev).cumsum().where(hasd).values
F['dev_prior_n']=df.groupby('dev').cumcount().where(hasd).values
F['addr_new_for_card']=(~df.duplicated(['card_key','addr1'])).astype(float).values
F['email_new_for_card']=(~df.duplicated(['card_key','P_emaildomain'])).astype(float).values
F['hour']=df.hour.values
pickle.dump(pd.DataFrame(F).astype('float32'),open('ieee_stage3_feats.pkl','wb')); print('history',round(time.time()-t0),'s',flush=True)
vc=[c for c in hdr if c.startswith('V') and c[1:].isdigit()]; parts=[]
for ch in pd.read_csv('ieee/train_transaction.csv',usecols=vc,chunksize=100000,dtype='float32'): parts.append(ch)
V=pd.concat(parts,ignore_index=True).astype('float32'); y=df.isFraud.values; n=len(V); a=int(n*ARGS.sel_frac)
rng=np.random.RandomState(0); idx=np.where(y[:a]==1)[0].tolist()+rng.choice(np.where(y[:a]==0)[0],60000,replace=False).tolist()
b=xgb.train(dict(objective='binary:logistic',max_depth=5,eta=.15,subsample=.8,colsample_bytree=.5,tree_method='hist',nthread=1,max_bin=64),xgb.DMatrix(V.iloc[idx],label=y[idx]),80)
keepV=list(pd.Series(b.get_score(importance_type='gain')).sort_values(ascending=False).head(40).index)
V[keepV].to_pickle(ARGS.vout); print('V40',keepV[:8],round(time.time()-t0),'s')
