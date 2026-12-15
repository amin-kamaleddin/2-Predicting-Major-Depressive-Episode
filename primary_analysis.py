"""Nested repeated survey-weighted AUC validation and class-balanced sensitivity."""
import os
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[var]='1'
import argparse,json,time
import numpy as np,pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve,precision_recall_curve
from sklearn.model_selection import StratifiedKFold,RepeatedStratifiedKFold,train_test_split
from joblib import Parallel,delayed
from model_revision import PARAMS,transform,weights,recall,measures,threshold,repweights,brr,calibration,predict
from audit_data import ROOT,TIERS
# Limited candidate grid; same grid in primary and sensitivity analyses.
for m in ['XGB','LGBM']:
    for p in PARAMS[m]: p['n_estimators']=120
# 60 trees in each forest, fixed in both candidate configurations.
for p in PARAMS['RF']: p['n_estimators']=60

def tune(m,X,y,w,tr,nfold=3,seed=42,balance=False):
    ps=PARAMS[m];scores=np.zeros((len(ps),2));oof=np.full((len(ps),len(tr)),np.nan)
    for a,b in StratifiedKFold(nfold,shuffle=True,random_state=seed).split(tr,y[tr]):
        ta,va=tr[a],tr[b];xt,xv=transform(m,X,ta,va)
        for j,params in enumerate(ps):
            p=predict(m,params,xt,xv,y[ta],w[ta],balance);oof[j,b]=p
            if balance:
                scores[j,0]+=recall(y[va],p,w[va])/nfold;scores[j,1]+=recall(y[va],p,np.ones(len(va)))/nfold
            else:
                scores[j,0]+=roc_auc_score(y[va],p,sample_weight=w[va])/nfold;scores[j,1]+=roc_auc_score(y[va],p)/nfold
    j,ju=np.argmax(scores,axis=0);return int(j),int(ju),oof,scores

def auc_iid_influence(y,p,w):
    order=np.argsort(p,kind='stable');p=p[order];y=y[order];w=w[order]
    _,i=np.unique(p,return_index=True);n0=np.add.reduceat(w*(1-y),i);n1=np.add.reduceat(w*y,i);g=np.repeat(np.arange(len(i)),np.diff(np.r_[i,len(y)]))
    a=(np.cumsum(n0)-.5*n0)/n0.sum();b=(n1.sum()-np.cumsum(n1)+.5*n1)/n1.sum();A=np.sum(n1*a)/n1.sum()
    infl=w*(y*(a[g]-A)/n1.sum()+(1-y)*(b[g]-A)/n0.sum());v=np.empty_like(infl);v[order]=infl;return v

def outer(m,X,y,w,tr,k,a,b):
    ta,va=tr[a],tr[b];j,ju,_,_=tune(m,X,y,w,ta,seed=42+k);xt,xv=transform(m,X,ta,va);p=predict(m,PARAMS[m][j],xt,xv,y[ta],w[ta],False)
    fpr,tpr,_=roc_curve(y[va],p,sample_weight=w[va]);pr,re,_=precision_recall_curve(y[va],p,sample_weight=w[va]);g=np.linspace(0,1,201)
    return {'Repeat':k//5+1,'Fold':k%5+1,'Candidate':j,**measures(y[va],p,w[va])},np.interp(g,fpr,tpr),np.interp(g,re[::-1],pr[::-1])

def run(m,tier,workers=4,repeats=5):
    start=time.time();d=pd.read_pickle(ROOT/'prepared.pkl');y=d.IRAMDEYR.to_numpy();w=d.ANALWT2_C.to_numpy();idx=np.arange(len(d));tr,te=train_test_split(idx,test_size=.2,stratify=y,random_state=42);X=d[TIERS[tier]];stem=f'{m}_{tier.replace(" ","")}'
    dest=ROOT/'results';dest.mkdir(exist_ok=True)
    if (dest/f'{stem}_done.json').exists():return
    splits=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=repeats,random_state=42).split(tr,y[tr]))
    out=Parallel(n_jobs=workers)(delayed(outer)(m,X,y,w,tr,k,a,b) for k,(a,b) in enumerate(splits))
    pd.DataFrame([{'Model':m,'Tier':tier,**r} for r,_,_ in out]).to_csv(dest/f'{stem}_cv.csv',index=False);np.savez_compressed(dest/f'{stem}_curves.npz',roc=np.array([r for _,r,_ in out]),pr=np.array([r for _,_,r in out]))
    print(stem,'CV done',round(time.time()-start,1),flush=True)
    j,ju,oof,sc=tune(m,X,y,w,tr,nfold=5);jb,jbu,boof,bsc=tune(m,X,y,w,tr,nfold=5,balance=True);xt,xv=transform(m,X,tr,te)
    p=predict(m,PARAMS[m][j],xt,xv,y[tr],w[tr],False);pu=p if j==ju else predict(m,PARAMS[m][ju],xt,xv,y[tr],w[tr],False);pb=predict(m,PARAMS[m][jb],xt,xv,y[tr],w[tr],True);pbu=pb if jb==jbu else predict(m,PARAMS[m][jbu],xt,xv,y[tr],w[tr],True)
    rw=repweights(d.VESTR_C.to_numpy()[te],d.VEREP.to_numpy()[te],w[te]);ci,rep=brr(y[te],p,w[te],rw)
    iid=auc_iid_influence(y[te],p,w[te]);v_iid=(iid**2).sum();ci['AUC_iid_SE']=np.sqrt(v_iid);ci['AUC_design_effect_vs_weighted_iid']=ci['AUC_SE']**2/v_iid
    pd.DataFrame([{'Model':m,'Tier':tier,**ci}]).to_csv(dest/f'{stem}_holdout.csv',index=False);rep.to_csv(dest/f'{stem}_replicates.csv',index=False);np.savez_compressed(dest/f'{stem}_private.npz',iid=iid,p=p,idx=te)
    sens=[]
    for name,prob in [('Primary',p),('Unweighted AUC tuning',pu),('Balanced weighted recall tuning',pb),('Balanced unweighted recall tuning',pbu)]:sens.append({'Model':m,'Tier':tier,'Scenario':name,**measures(y[te],prob,w[te])})
    obs=d.IIAMDEYR.to_numpy()[te]==1;sens.append({'Model':m,'Tier':tier,'Scenario':'Questionnaire-observed MDE in held-out evaluation',**measures(y[te][obs],p[obs],w[te][obs])});pd.DataFrame(sens).to_csv(dest/f'{stem}_sensitivity.csv',index=False)
    thr=threshold(y[tr],boof[jb],w[tr]);ct,_=brr(y[te],pb,w[te],rw,thr);pd.DataFrame([{'Model':m,'Tier':tier,'Threshold':thr,**ct}]).to_csv(dest/f'{stem}_threshold.csv',index=False)
    bins=[]
    for z in range(10):
        ix=np.minimum((p*10).astype(int),9)==z
        if ix.any():bins.append({'Model':m,'Tier':tier,'Bin':z,'Mean_pred':np.average(p[ix],weights=w[te][ix]),'Observed':np.average(y[te][ix],weights=w[te][ix]),'n':ix.sum(),'Weight':w[te][ix].sum()})
    pd.DataFrame(bins).to_csv(dest/f'{stem}_bins.csv',index=False)
    if m=='XGB' and tier=='Tier 3':
        import xgboost as xgb
        model=xgb.XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=1,random_state=42,verbosity=0,**PARAMS[m][j]);model.fit(xt,y[tr],sample_weight=weights(y[tr],w[tr],False));assert np.allclose(model.predict_proba(xv)[:,1],p)
        contrib=model.get_booster().predict(xgb.DMatrix(xv),pred_contribs=True)[:,:-1]
        cat=X.select_dtypes(include=['object','category','string']).columns.tolist();names=[c for c in X if c not in cat]+cat
        pd.DataFrame({'feature':names,'mean_abs_SHAP':np.average(abs(contrib),weights=w[te],axis=0)}).sort_values('mean_abs_SHAP',ascending=False).to_csv(dest/'XGB_Tier3_shap.csv',index=False)
        rec=[]
        for k,f in enumerate(names):
            for level in np.unique(xv[:,k]):
                ix=xv[:,k]==level;rec.append({'feature':f,'encoded_level':level,'n':int(ix.sum()),'mean_SHAP':np.average(contrib[ix,k],weights=w[te][ix])})
        pd.DataFrame(rec).to_csv(dest/'XGB_Tier3_shap_levels.csv',index=False)
    meta={'Model':m,'Tier':tier,'primary':PARAMS[m][j],'unweighted':PARAMS[m][ju],'balanced':PARAMS[m][jb],'balanced_unweighted':PARAMS[m][jbu],'auc_scores':sc.tolist(),'recall_scores':bsc.tolist(),'n_train':len(tr),'n_test':len(te),'repeats':repeats,'inner_folds':3,'final_folds':5}
    (dest/f'{stem}_done.json').write_text(json.dumps(meta,indent=2));print(stem,'completed',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--models',nargs='+',default=['LR','XGB','LGBM','RF']);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--tiers',nargs='+');ap.add_argument('--repeats',type=int,default=5);a=ap.parse_args()
    for m in a.models:
        tiers=a.tiers or (['Tier 1A','Tier 1','Tier 2','Tier 3'] if m=='LR' else ['Tier 1','Tier 2','Tier 3'])
        for tier in tiers:run(m,tier,a.workers,a.repeats)
