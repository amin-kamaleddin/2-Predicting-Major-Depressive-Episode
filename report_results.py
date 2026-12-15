"""Aggregate model outputs and compute paired design contrasts."""
from pathlib import Path
import json, numpy as np,pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent;R=ROOT/'results';O=ROOT/'computed_results';O.mkdir(exist_ok=True)
MODELS=['LR','RF','XGB','LGBM'];TIERS=['Tier 1A','Tier 1','Tier 2','Tier 3'];NAMES={'LR':'Logistic regression','RF':'Random forest','XGB':'XGBoost','LGBM':'LightGBM'}
complete=[p.stem.removesuffix('_done') for p in sorted(R.glob('*_done.json'))]
cv=pd.concat([pd.read_csv(R/f'{s}_cv.csv') for s in complete],ignore_index=True)
hold=pd.concat([pd.read_csv(R/f'{s}_holdout.csv') for s in complete],ignore_index=True)
sens=pd.concat([pd.read_csv(R/f'{s}_sensitivity.csv') for s in complete],ignore_index=True)
ths=pd.concat([pd.read_csv(R/f'{s}_threshold.csv') for s in complete],ignore_index=True)
metrics=['AUC','AP','Brier','Intercept','Slope','ECE','Mean_probability']
summary=cv.groupby(['Model','Tier'])[metrics].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index()
for name,df in [('cv_summary',summary),('cv_folds',cv),('heldout_brr',hold),('weighting_sensitivity',sens),('balanced_thresholds_brr',ths)]:df.to_csv(O/f'{name}.csv',index=False)
q=t.ppf(.975,50);rows=[]
comparisons=[('LR_Tier1','LR_Tier1A'),('LR_Tier2','LR_Tier1'),('LR_Tier3','LR_Tier2')]+[(f'{m}_Tier{tier}',f'LR_Tier{tier}') for m in MODELS[1:] for tier in [1,2,3]]+[(f'{m}_Tier{hi}',f'{m}_Tier{lo}') for m in MODELS[1:] for lo,hi in [(1,2),(2,3)]]
for a,b in comparisons:
    if a not in complete or b not in complete:continue
    aa=pd.read_csv(R/f'{a}_holdout.csv').iloc[0];bb=pd.read_csv(R/f'{b}_holdout.csv').iloc[0];ar=pd.read_csv(R/f'{a}_replicates.csv');br=pd.read_csv(R/f'{b}_replicates.csv')
    ap=np.load(R/f'{a}_private.npz');bp=np.load(R/f'{b}_private.npz');assert np.array_equal(ap['idx'],bp['idx'])
    for k in ['AUC','AP']:
        v=aa[k]-bb[k];se=np.sqrt(np.mean((ar[k]-br[k]-v)**2)/.25);iid=np.sqrt(np.sum((ap['iid']-bp['iid'])**2)) if k=='AUC' else np.nan
        rows.append({'Contrast':f'{a} minus {b}','Metric':k,'Difference':v,'SE':se,'Low':v-q*se,'High':v+q*se,'Weighted_iid_SE':iid,'Variance_ratio':(se/iid)**2 if iid>0 else np.nan})
paired=pd.DataFrame(rows);paired.to_csv(O/'paired_contrasts.csv',index=False)

# Copy only public aggregate outputs. Respondent-linked arrays remain local.
import shutil
M=O/'model_outputs';M.mkdir(exist_ok=True)
for p in R.iterdir():
    if p.is_file() and not p.name.endswith('_private.npz') and p.suffix in ('.csv','.npz','.json'): shutil.copy2(p,M/p.name)
for name in ['baseline.csv','baseline_design.csv','weighted_cramers_v.csv','effective_sample_sizes.csv','coding_sensitivity.csv']:
    if (ROOT/name).exists():shutil.copy2(ROOT/name,O/name)
print('Completed',len(complete),'/ 13')
