"""Refit the fixed Tier 3 XGBoost model and verify its held-out TreeSHAP summaries.
Usage: python recreate_shap.py RAW_TSV_ZIP AGGREGATE_DIRECTORY OUTPUT_NPZ
The local respondent-level output is used only to render figures and is not distributed.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier,DMatrix
from audit_data import load_data,prepare,TIER3
from model_revision import transform,weights

def recreate(raw_path,data_path,output):
    d=prepare(load_data(raw_path)); y=d.IRAMDEYR.to_numpy(); w=d.ANALWT2_C.to_numpy(); X=d[TIER3]
    tr,te=train_test_split(np.arange(len(d)),test_size=.2,stratify=y,random_state=42)
    xt,xv=transform('XGB',X,tr,te)
    R=Path(data_path)/'model_outputs'; params=json.loads((R/'XGB_Tier3_done.json').read_text())['primary']
    m=XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=1,random_state=42,verbosity=0,**params)
    m.fit(xt,y[tr],sample_weight=weights(y[tr],w[tr],False)); pred=m.predict_proba(xv)[:,1]
    c=m.get_booster().predict(DMatrix(xv),pred_contribs=True)[:,:-1]
    cat=X.select_dtypes(include=['object','category','string']).columns.tolist(); names=[f for f in X if f not in cat]+cat
    means=pd.Series(np.average(abs(c),weights=w[te],axis=0),index=names)
    archived=pd.read_csv(R/'XGB_Tier3_shap.csv').set_index('feature').mean_abs_SHAP
    hold=pd.read_csv(R/'XGB_Tier3_holdout.csv').iloc[0]
    auc=roc_auc_score(y[te],pred,sample_weight=w[te]); ap=average_precision_score(y[te],pred,sample_weight=w[te])
    err=np.max(abs(means.loc[archived.index]-archived)); print('N',len(d),'test',len(te),'AUC',auc,'AP',ap,'max SHAP difference',err,flush=True)
    assert np.allclose([auc,ap],[hold.AUC,hold.AP],atol=1e-8,rtol=1e-6)
    assert np.allclose(means.loc[archived.index],archived,atol=1e-7,rtol=1e-6)
    lev=pd.read_csv(R/'XGB_Tier3_shap_levels.csv'); errs=[]
    for row in lev.itertuples():
        k=names.index(row.feature); mask=xv[:,k]==row.encoded_level
        assert mask.sum()==row.n; errs.append(abs(np.average(c[mask,k],weights=w[te][mask])-row.mean_SHAP))
    print('max category mean difference',max(errs),flush=True);assert max(errs)<1e-6
    np.savez_compressed(output,contrib=c,features=np.array(names),encoded=xv,weights=w[te])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw');p.add_argument('data');p.add_argument('output');a=p.parse_args();recreate(a.raw,a.data,a.output)
