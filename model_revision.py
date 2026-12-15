"""Nested repeated cross-validation and held-out design-based validation of original tiers."""
import argparse, json, time, warnings
import numpy as np, pandas as pd
from scipy.special import expit,logit
from scipy.linalg import hadamard
from scipy.stats import t
from sklearn.model_selection import train_test_split,StratifiedKFold,RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler,OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from audit_data import ROOT,TIERS,TIER3
warnings.filterwarnings('ignore',message='X does not have valid feature names')
PARAMS={'LR':[{'C':c} for c in [.1,.5,1,2]],'RF':[{'max_depth':d,'n_estimators':100,'min_samples_leaf':4,'max_features':'sqrt'} for d in [6,10]],'XGB':[{'max_depth':d,'n_estimators':200,'learning_rate':.05,'min_child_weight':3} for d in [3,5]],'LGBM':[{'max_depth':d,'num_leaves':l,'n_estimators':200,'learning_rate':.04,'min_child_samples':20} for d,l in [(3,7),(5,31)]]}

def transform(m,X,tr,va):
    cat=X.select_dtypes(include=['object','category','string']).columns.tolist();num=[c for c in X if c not in cat]
    ns=[('impute',SimpleImputer(strategy='median'))]+([('scale',StandardScaler())] if m=='LR' else [])
    cs=[('impute',SimpleImputer(strategy='most_frequent' if m!='LGBM' else 'constant',fill_value='Missing')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False) if m=='LR' else OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))]
    pp=ColumnTransformer([('num',Pipeline(ns),num),('cat',Pipeline(cs),cat)],sparse_threshold=0)
    return pp.fit_transform(X.iloc[tr]),pp.transform(X.iloc[va])

def weights(y,w,balance=True):
    v=w.astype(float).copy();v/=v.mean()
    if balance:
        for k in [0,1]:v[y==k]*=len(v)/(2*v[y==k].sum())
    return v

def predict(m,p,xt,xv,y,w,balance=True):
    if m=='LR':mdl=LogisticRegression(solver='liblinear',max_iter=2000,random_state=42,**p)
    elif m=='RF':mdl=RandomForestClassifier(random_state=42,n_jobs=1,**p)
    elif m=='XGB':
        from xgboost import XGBClassifier
        mdl=XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=1,random_state=42,verbosity=0,**p)
    else:
        from lightgbm import LGBMClassifier
        mdl=LGBMClassifier(objective='binary',verbosity=-1,n_jobs=1,random_state=42,**p)
    mdl.fit(xt,y,sample_weight=weights(y,w,balance));return mdl.predict_proba(xv)[:,1]

def recall(y,p,w):return np.average(p[y==1]>=.5,weights=w[y==1])
def tune(m,X,y,w,tr,nfold=3,seed=42):
    ps=PARAMS[m];scores=np.zeros((len(ps),2));oof=np.full((len(ps),len(tr)),np.nan)
    for a,b in StratifiedKFold(nfold,shuffle=True,random_state=seed).split(tr,y[tr]):
        ta,va=tr[a],tr[b];xt,xv=transform(m,X,ta,va)
        for j,p in enumerate(ps):
            pr=predict(m,p,xt,xv,y[ta],w[ta]);oof[j,b]=pr;scores[j,0]+=recall(y[va],pr,w[va])/nfold;scores[j,1]+=recall(y[va],pr,np.ones(len(va)))/nfold
    a,b=np.argmax(scores,axis=0);return int(a),int(b),oof,scores

def calibration(y,p,w):
    z=logit(np.clip(p,1e-6,1-1e-6));w=w/w.sum();a=0.
    for i in range(80):
        q=expit(z+a);step=np.clip(np.sum(w*(y-q))/max(np.sum(w*q*(1-q)),1e-12),-5,5);a+=step
        if abs(step)<1e-9:break
    X=np.column_stack([np.ones(len(z)),z]);b=np.array([0.,1.])
    for i in range(80):
        q=expit(X@b);h=X.T@((w*q*(1-q))[:,None]*X);g=X.T@(w*(y-q));step=np.clip(np.linalg.pinv(h)@g,-5,5);b+=step
        if np.max(np.abs(step))<1e-9:break
    bins=np.minimum((10*p).astype(int),9);ece=sum(abs(np.sum(w[bins==k]*(y[bins==k]-p[bins==k]))) for k in range(10))
    return {'Intercept':float(a),'Slope':float(b[1]),'ECE':float(ece),'Mean_probability':float(np.sum(w*p))}

def measures(y,p,w,thr=.5,cal=True):
    yh=p>=thr;tp=w[(y==1)&yh].sum();fp=w[(y==0)&yh].sum();tn=w[(y==0)&~yh].sum();fn=w[(y==1)&~yh].sum();div=lambda a,b:a/b if b else np.nan
    d={'AUC':roc_auc_score(y,p,sample_weight=w),'AP':average_precision_score(y,p,sample_weight=w),'Brier':np.average((p-y)**2,weights=w),'Sensitivity':div(tp,tp+fn),'Specificity':div(tn,tn+fp),'PPV':div(tp,tp+fp),'NPV':div(tn,tn+fn),'Accuracy':div(tp+tn,w.sum()),'F1':div(2*tp,2*tp+fp+fn),'F2':div(5*tp,5*tp+4*fn+fp)}
    if cal:d.update(calibration(y,p,w))
    return d

def threshold(y,p,w):
    df=pd.DataFrame([dict(threshold=float(th),**measures(y,p,w,th,False)) for th in np.round(np.arange(.1,.91,.05),2)]);ok=df[(df.Sensitivity>=.9)&(df.NPV>=.95)]
    return (ok.sort_values(['Specificity','F2'],ascending=False) if len(ok) else df.sort_values(['Sensitivity','NPV','Specificity','F2'],ascending=False)).iloc[0].threshold

def repweights(s,u,w):
    unique=np.unique(s);H=hadamard(64)[:,1:len(unique)+1];ids=np.searchsorted(unique,s);sgn=np.zeros(len(w))
    for h in unique:
        mask=s==h;v=np.unique(u[mask]);assert len(v)==2;sgn[mask]=np.where(u[mask]==v[0],1,-1)
    return (1+.5*H[:,ids]*sgn[None,:])*w[None,:]

def brr(y,p,w,rw,thr=.5):
    pt=measures(y,p,w,thr);rep=pd.DataFrame([measures(y,p,r,thr) for r in rw]);se=np.sqrt(((rep-pt)**2).mean()/.5**2);q=t.ppf(.975,50);d={}
    for k in pt:d.update({k:pt[k],k+'_SE':se[k],k+'_low':pt[k]-q*se[k],k+'_high':pt[k]+q*se[k]})
    return d,rep

def association(d):
    w=d.ANALWT2_C.to_numpy();arr=pd.DataFrame(index=TIER3,columns=TIER3,dtype=float)
    for a in TIER3:
        for b in TIER3:
            if a==b:arr.loc[a,b]=1.;continue
            x=pd.factorize(d[a].astype(object).where(d[a].notna(),'Missing/skip'))[0];z=pd.factorize(d[b].astype(object).where(d[b].notna(),'Missing/skip'))[0];obs=np.zeros((x.max()+1,z.max()+1));np.add.at(obs,(x,z),w);p=obs/obs.sum();ex=p.sum(1)[:,None]*p.sum(0)[None,:];arr.loc[a,b]=np.sqrt(np.sum((p-ex)**2/ex)/min(p.shape[0]-1,p.shape[1]-1))
    arr.to_csv(ROOT/'weighted_cramers_v.csv')

def run(m,tiers,n_repeats):
    d=pd.read_pickle(ROOT/'prepared.pkl');y=d.IRAMDEYR.to_numpy();w=d.ANALWT2_C.to_numpy();idx=np.arange(len(d));tr,te=train_test_split(idx,test_size=.2,stratify=y,random_state=42);rw=repweights(d.VESTR_C.to_numpy()[te],d.VEREP.to_numpy()[te],w[te]);cv=[];hold=[];sens=[];ths=[];pars=[];br=[];bins=[]
    for tier in tiers:
        start=time.time();X=d[TIERS[tier]]
        from joblib import Parallel, delayed
        def cv_one(k,a,b):
            ta,va=tr[a],tr[b];j,ju,_,_=tune(m,X,y,w,ta,seed=42+k);xt,xv=transform(m,X,ta,va);p=predict(m,PARAMS[m][j],xt,xv,y[ta],w[ta]);pu=p if j==ju else predict(m,PARAMS[m][ju],xt,xv,y[ta],w[ta]);return {'Model':m,'Tier':tier,'Repeat':k//5+1,'Fold':k%5+1,'Candidate':j,'UnweightedCandidate':ju,**measures(y[va],p,w[va]),'UnweightedTuning_AUC':roc_auc_score(y[va],pu,sample_weight=w[va]),'UnweightedTuning_AP':average_precision_score(y[va],pu,sample_weight=w[va])}
        cv.extend(Parallel(n_jobs=4)(delayed(cv_one)(k,a,b) for k,(a,b) in enumerate(RepeatedStratifiedKFold(n_splits=5,n_repeats=n_repeats,random_state=42).split(tr,y[tr]))))
        j,ju,oof,sc=tune(m,X,y,w,tr,nfold=5);xt,xv=transform(m,X,tr,te);p=predict(m,PARAMS[m][j],xt,xv,y[tr],w[tr]);pu=p if j==ju else predict(m,PARAMS[m][ju],xt,xv,y[tr],w[tr]);pn=predict(m,PARAMS[m][j],xt,xv,y[tr],w[tr],False);thr=threshold(y[tr],oof[j],w[tr]);ci,rep=brr(y[te],p,w[te],rw);hold.append({'Model':m,'Tier':tier,'Threshold':.5,**ci});ci2,_=brr(y[te],p,w[te],rw,thr);ths.append({'Model':m,'Tier':tier,'Threshold':thr,**ci2})
        for name,prob in [('Weighted recall tuning',p),('Unweighted recall tuning',pu),('Survey weights only, same hyperparameters',pn)]:sens.append({'Model':m,'Tier':tier,'Scenario':name,**measures(y[te],prob,w[te])})
        obs=d.IIAMDEYR.to_numpy()[te]==1;sens.append({'Model':m,'Tier':tier,'Scenario':'Questionnaire-observed MDE in held-out evaluation',**measures(y[te][obs],p[obs],w[te][obs])})
        for z in range(10):
            ix=np.minimum((p*10).astype(int),9)==z
            if ix.any():bins.append({'Model':m,'Tier':tier,'Bin':z,'Mean_pred':np.average(p[ix],weights=w[te][ix]),'Observed':np.average(y[te][ix],weights=w[te][ix]),'n':ix.sum(),'Weight':w[te][ix].sum()})
        pars.append({'Model':m,'Tier':tier,'WeightedCandidate':j,'UnweightedCandidate':ju,'WeightedParams':json.dumps(PARAMS[m][j]),'UnweightedParams':json.dumps(PARAMS[m][ju]),'CandidateScores':json.dumps(sc.tolist())})
        for i,r in rep.iterrows():br.append({'Model':m,'Tier':tier,'Replicate':i,**r.to_dict()})
        for name,rows in [('cv',cv),('holdout_brr',hold),('sensitivity',sens),('thresholds_brr',ths),('params',pars),('replicates',br),('calibration_bins',bins)]:
            dest=ROOT/f'{m}_{name}.csv';new=pd.DataFrame(rows)
            if dest.exists():
                old=pd.read_csv(dest);new=pd.concat([old[~old.Tier.isin(new.Tier)],new],ignore_index=True)
            new.to_csv(dest,index=False)
        print(m,tier,'completed',round(time.time()-start,1),'s',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=PARAMS);ap.add_argument('--repeats',type=int,default=5);ap.add_argument('--tiers',nargs='+',default=list(TIERS));ap.add_argument('--association',action='store_true');a=ap.parse_args()
    if a.association:association(pd.read_pickle(ROOT/'prepared.pkl'))
    if a.model:run(a.model,a.tiers,a.repeats)
