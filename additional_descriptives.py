"""Survey-domain descriptives and coding sensitivity on the original split."""
from pathlib import Path
import os
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[var]='1'
import pandas as pd,numpy as np
from scipy.stats import t
from scipy.special import expit,logit
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from audit_data import ROOT,TIER3,mean_design
from model_revision import measures,weights
import json
R=ROOT/'results'; d=pd.read_pickle(ROOT/'prepared.pkl');y=d.IRAMDEYR.to_numpy();w=d.ANALWT2_C.to_numpy();s=d.VESTR_C.to_numpy();u=d.VEREP.to_numpy();q=t.ppf(.975,50);tr,te=train_test_split(np.arange(len(d)),test_size=.2,stratify=y,random_state=42)
def domain(x,mask):
 p=np.average(x[mask],weights=w[mask]);den=w[mask].sum();z=w*mask*(x-p)/den;g=pd.DataFrame({'s':s,'u':u,'z':z}).groupby(['s','u']).z.sum().unstack();var=((g.iloc[:,0]-g.iloc[:,1])**2).sum();se=np.sqrt(var);neff=p*(1-p)/var if var>0 else np.nan
 if 0<p<1 and se>0:
  lo,hi=expit(logit(p)+np.array([-1,1])*q*se/(p*(1-p)));rse_log=(se/(min(p,1-p)))/(-np.log(min(p,1-p)));suppress=bool(p<.00005 or p>.99995 or rse_log>.175 or neff<68 or mask.sum()<100)
 else:lo=hi=p;suppress=True
 return p,se,lo,hi,neff,suppress
rows=[]
for f in TIER3:
 vals=d[f].astype(object).where(d[f].notna(),'Missing');
 for k in sorted(vals.unique(),key=str):
  x=(vals==k).to_numpy(float);row={'variable':f,'level':k}
  for c in [0,1]:
   mask=y==c; p,se,lo,hi,neff,sup=domain(x,mask); row.update({f'n_{c}':int(x[mask].sum()),f'weighted_pct_{c}':100*p,f'lower_pct_{c}':100*lo,f'upper_pct_{c}':100*hi,f'effective_n_{c}':neff,f'suppressed_{c}':sup})
  rows.append(row)
pd.DataFrame(rows).to_csv(ROOT/'baseline_design.csv',index=False)
rows=[]
for partition,ids in [('Full adult cohort',np.arange(len(d))),('Training partition',tr),('Held-out partition',te)]:
 for group in ['All','MDE','No MDE']:
  k=ids if group=='All' else ids[y[ids]==(1 if group=='MDE' else 0)]; v=w[k];rows.append({'Partition':partition,'Group':group,'n':len(k),'Weighted_Kish_n':v.sum()**2/(v**2).sum(),'Weighted_MDE_prevalence':np.average(y[k],weights=v)})
pd.DataFrame(rows).to_csv(ROOT/'effective_sample_sizes.csv',index=False)
# Sensitivity: all categorical, structural missing retained as level. Fixed primary Tier 3 C.
meta=json.loads((R/'LR_Tier3_done.json').read_text());X=d[TIER3].astype('string').fillna('Missing/skip').astype(str);enc=OneHotEncoder(handle_unknown='ignore');xt=enc.fit_transform(X.iloc[tr]);xv=enc.transform(X.iloc[te]);model=LogisticRegression(solver='liblinear',max_iter=2000,random_state=42,**meta['primary']);model.fit(xt,y[tr],sample_weight=weights(y[tr],w[tr],False));p=model.predict_proba(xv)[:,1];pd.DataFrame([{'Scenario':'All categorical, missing/inapplicable separate, fixed C',**measures(y[te],p,w[te])}]).to_csv(ROOT/'coding_sensitivity.csv',index=False)
print(pd.read_csv(ROOT/'effective_sample_sizes.csv').to_string(index=False));print(pd.read_csv(ROOT/'coding_sensitivity.csv').to_string(index=False));print('Suppression flags',pd.DataFrame(rows).shape)
