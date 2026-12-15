"""Export publication figures from aggregate results and verified held-out TreeSHAP arrays.
Usage: python export_figures.py AGGREGATE_DIR FIGURE_DIR LOCAL_SHAP_NPZ
Install Arial before rendering. SVG text remains editable.
"""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from PIL import Image
from matplotlib.ticker import MaxNLocator
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('data',type=Path);parser.add_argument('output',type=Path);parser.add_argument('shap',type=Path);args=parser.parse_args()
R=args.data/'model_outputs';O=args.output;O.mkdir(parents=True,exist_ok=True)
FONT = 'Arial'
try:
    font_manager.findfont(FONT, fallback_to_default=False)
except ValueError as exc:
    raise SystemExit('Install Arial before exporting figures.') from exc
plt.rcParams.update({'font.family':FONT,'font.size':10,'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75,'xtick.major.width':.65,'ytick.major.width':.65,'svg.fonttype':'none','savefig.facecolor':'white','axes.facecolor':'white','text.color':'#20262b','axes.labelcolor':'#20262b','xtick.color':'#20262b','ytick.color':'#20262b'})
MODELS=['LR','RF','XGB','LGBM'];NAMES=dict(zip(MODELS,['Logistic regression','Random forest','XGBoost','LightGBM']))
colors=['#0072B2','#D55E00','#009E73','#7A5195'];styles=['-','--','-.',':'];markers=['o','s','^','D'];summary=pd.read_csv(args.data/'cv_summary.csv')
labels={'CATAG3':'Age group','IRSEX':'Sex assigned at birth','IRMARIT_ABS':'Marital status','IRPINC3_ABS':'Personal income','SVYRDUDANY':'Drug use disorder severity','WRKDRGHLP_ABS':'Workplace drug/alcohol assistance','IRSUICTHNK':'Serious suicidal thoughts','KSSLR6MAX_ABS':'Maximum K6 distress','RCVYMHPRB':'Perceived mental health recovery','IRIMPGOUT_ABS':'Difficulty going out alone','ILLEMFLAG':'Lifetime non-marijuana illicit drug use','WHODASDASC_ABS':'Alternative WHODAS score','MJCMOTHYR':'Other marijuana modes (past year)','MJSMKYR':'Marijuana smoking (past year)','ILLEMMON':'Non-marijuana illicit drug use (past month)','COCLALCUSE_ABS':'COVID-related alcohol amount change','DIFOBTCRK':'Perceived ease of obtaining crack','MHNTENFCV':'Insufficient insurance coverage','MHNTINSCV':'No insurance coverage'}
def save(fig,num):
    stem=O/f'Fig{num}'
    fig.savefig(stem.with_suffix('.svg'))
    fig.savefig(stem.with_suffix('.png'),dpi=300)
    with Image.open(stem.with_suffix('.png')) as im: im.convert('RGB').save(stem.with_suffix('.tif'),compression='tiff_lzw',dpi=(300,300))
    plt.close(fig)
def grid(ax):ax.grid(axis='y',color='#e1e5e8',lw=.55);ax.set_axisbelow(True)
for num,curve,xlabel,ylabel in [(1,'roc','False positive rate','Sensitivity'),(2,'pr','Recall','Precision')]:
    fig,ax=plt.subplots(figsize=(5.8,4.45));g=np.linspace(0,1,201);grid(ax)
    if curve=='roc':ax.plot([0,1],[0,1],ls='--',color='#999999',lw=.9,zorder=1)
    else:ax.axhline(.0859975077,ls='--',color='#777777',lw=.9,label='Adult prevalence (0.086)',zorder=1)
    for m,c,s in zip(MODELS,colors,styles):
        z=np.load(R/f'{m}_Tier3_curves.npz')[curve];v=summary[(summary.Model==m)&(summary.Tier=='Tier 3')].iloc[0];metric='AUC' if curve=='roc' else 'AP';avg=z.mean(0);sd=z.std(0,ddof=1)
        ax.fill_between(g,np.maximum(0,avg-sd),np.minimum(1,avg+sd),color=c,alpha=.07,lw=0)
        ax.plot(g,avg,label=f'{NAMES[m]} ({metric} {v[metric+"_mean"]:.3f})',color=c,ls=s,lw=1.65)
    ax.set(xlim=(0,1),ylim=(0,1.01),xlabel=xlabel,ylabel=ylabel,xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6));ax.legend(loc='lower right' if curve=='roc' else 'upper right',frameon=True,facecolor='white',edgecolor='none',framealpha=.94);fig.tight_layout(pad=1.0);save(fig,num)
fig,ax=plt.subplots(figsize=(5.8,5.1));grid(ax);ax.plot([0,1],[0,1],ls='--',color='#777777',lw=1,label='Perfect calibration')
for m,c,s,mk in zip(MODELS,colors,styles,markers):
    df=pd.read_csv(R/f'{m}_Tier3_bins.csv');ax.plot(df.Mean_pred,df.Observed,marker=mk,ls=s,color=c,ms=4.1,lw=1.4,label=NAMES[m],markerfacecolor='white',markeredgewidth=1)
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Survey-weighted mean predicted probability',ylabel='Survey-weighted observed MDE proportion',xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6));ax.legend(loc='upper left',frameon=False);fig.tight_layout(pad=1);save(fig,3)
# Feature association matrix. Numbered columns refer to the labeled rows.
d=pd.read_csv(args.data/'weighted_cramers_v.csv',index_col=0);d=d.loc[list(d.index),list(d.index)];n=len(d);mat=d.to_numpy();masked=np.ma.masked_where(np.triu(np.ones_like(mat,dtype=bool),1),mat)
fig,ax=plt.subplots(figsize=(7.45,4.85));fig.subplots_adjust(left=.34,right=.88,top=.93,bottom=.065);cmap=matplotlib.colormaps['Blues'].copy();cmap.set_bad('#ffffff');im=ax.pcolormesh(np.arange(n+1)-.5,np.arange(n+1)-.5,masked,cmap=cmap,vmin=0,vmax=1,shading='flat',rasterized=False);ax.set(xlim=(-.5,n-.5),ylim=(n-.5,-.5),aspect='equal');ax.set_xticks(range(n),[str(i+1) for i in range(n)],fontsize=8);ax.xaxis.tick_top();ax.set_yticks(range(n),[f'{i+1:02d}  {labels[k]}' for i,k in enumerate(d.index)],fontsize=8);ax.tick_params(length=0,pad=3);ax.set_xticks(np.arange(-.5,n,1),minor=True);ax.set_yticks(np.arange(-.5,n,1),minor=True);ax.grid(which='minor',color='white',lw=.55);ax.tick_params(which='minor',length=0)
for i in range(n):
    for j in range(i+1):
        if i!=j and mat[i,j]>=.30: ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if mat[i,j]>.65 else '#152637')
for spine in ax.spines.values():spine.set_visible(False)
cax=fig.add_axes([.90,.16,.018,.68]);cb=fig.colorbar(im,cax=cax,ticks=[0,.25,.5,.75,1]);cb.set_label("Weighted Cramér's V",fontsize=9);cb.ax.tick_params(labelsize=8,length=2);cb.outline.set_linewidth(.5);cb.solids.set_rasterized(False);save(fig,4)
# SHAP figures. Sample points uniformly for visual clarity. Weighted rankings and means use all held-out observations.
z=np.load(args.shap);contrib=z['contrib'];names=list(z['features']);enc=z['encoded'];w=z['weights'];rank=np.argsort(-np.average(abs(contrib),weights=w,axis=0),kind='stable');rng=np.random.default_rng(42);ix=np.sort(rng.choice(len(w),size=2000,replace=False));blue='#0072B2';red='#D55E00'
beeswarm_rows=[];dependence_rows=[];fig,ax=plt.subplots(figsize=(7.4,6.25));fig.subplots_adjust(left=.40,right=.97,top=.98,bottom=.10)
for i,j in enumerate(rank):
    x=contrib[ix,j];bins=np.floor((x-x.min())/max((x.max()-x.min())/45,1e-7)).astype(int);counts=np.bincount(bins);yy=np.zeros(len(x))
    for b in np.unique(bins):
        idx=np.where(bins==b)[0];idx=rng.permutation(idx);half=np.linspace(-1,1,len(idx)) if len(idx)>1 else np.array([0]);yy[idx]=half*.34*np.sqrt(len(idx)/counts.max())
    ax.scatter(x,i+yy,s=4.5,alpha=.36,linewidths=0,color=blue)
    # No respondent identifiers or cross-feature row linkage are exported.
    for k in rng.permutation(len(x)): beeswarm_rows.append((names[j],i,float(x[k]),float(yy[k])))
ax.axvline(0,color='#757575',lw=.85,zorder=0);ax.set_yticks(range(len(rank)),[labels[names[j]] for j in rank],fontsize=8);ax.set_ylim(len(rank)-.4,-.6);ax.set_xlabel('TreeSHAP attribution (log odds)');ax.grid(axis='x',lw=.55,color='#e1e5e8');ax.set_axisbelow(True);ax.tick_params(axis='y',length=0);save(fig,5)
fig,ax=plt.subplots(figsize=(7.4,6.0));fig.subplots_adjust(left=.40,right=.95,top=.98,bottom=.11);vals=np.average(abs(contrib),weights=w,axis=0)[rank];ax.barh(range(len(rank)),vals,height=.66,color=[blue if i<2 else '#80B6CF' for i in range(len(rank))]);ax.set_yticks(range(len(rank)),[labels[names[j]] for j in rank],fontsize=8);ax.invert_yaxis();ax.set_xlim(0,max(vals)*1.19);ax.set_xlabel('Survey-weighted mean absolute TreeSHAP attribution (log odds)');ax.grid(axis='x',lw=.55,color='#e1e5e8');ax.set_axisbelow(True);ax.tick_params(axis='y',length=0)
for i,v in enumerate(vals):ax.text(v+.016,i,f'{v:.3f}',va='center',fontsize=8)
save(fig,6)
# Categorical dependence: encoded values decoded to their actual model-input levels.
level_labels={'KSSLR6MAX_ABS':['0–6','7–12','13–18','19–24'],'WHODASDASC_ABS':['0','1–2','3–4','5–6','7–8'],'IRIMPGOUT_ABS':['Did not go\nout / skip','None','Mild','Moderate','Severe'],'RCVYMHPRB':['No /\nno issue','Yes'],'IRSEX':['Male','Female'],'IRSUICTHNK':['No','Yes'],'IRMARIT_ABS':['Married','Never\nmarried','Widowed /\ndiv. / sep.'],'COCLALCUSE_ABS':['Skip /\nunknown','Less','Same','More']}
fig,axes=plt.subplots(4,2,figsize=(7.45,8.65));fig.subplots_adjust(left=.115,right=.985,top=.965,bottom=.075,wspace=.34,hspace=.83)
for i,(ax,j) in enumerate(zip(axes.flat,rank[:8])):
    f=names[j];levels=np.unique(enc[:,j]);tick=level_labels[f];assert len(levels)==len(tick)
    for k,l in enumerate(levels):
        mask=enc[:,j]==l;pts=ix[enc[ix,j]==l]; jitter=rng.uniform(-.15,.15,len(pts)); ax.scatter(k+jitter,contrib[pts,j],s=5,alpha=.28,linewidths=0,color=blue);mean=np.average(contrib[mask,j],weights=w[mask]);ax.scatter(k,mean,s=24,marker='D',color=red,edgecolor='white',linewidth=.6,zorder=4)
        for a in rng.permutation(len(pts)):dependence_rows.append((f,tick[k].replace('\n',' '),k,float(jitter[a]),float(contrib[pts[a],j]),'Displayed point'))
        dependence_rows.append((f,tick[k].replace('\n',' '),k,0.,float(mean),'Weighted category mean'))
    ax.axhline(0,color='#8b9297',lw=.7);ax.set_xticks(range(len(levels)),tick,fontsize=8);ax.set_xlim(-.38,len(levels)-.62);ax.yaxis.set_major_locator(MaxNLocator(nbins=4));grid(ax);ax.set_title(f'{chr(65+i)}  {labels[f]}',loc='left',fontsize=9,fontweight='bold',pad=6)
    if i%2==0:ax.set_ylabel('TreeSHAP (log odds)',fontsize=9)
fig.text(.5,.016,'Blue dots: displayed observations     Orange diamonds: survey-weighted category means',ha='center',fontsize=8.5);save(fig,7)
pd.DataFrame(beeswarm_rows,columns=['feature','rank_zero_based','TreeSHAP_log_odds','vertical_jitter']).to_csv(O/'Fig5_plot_data.csv',index=False)
pd.DataFrame(dependence_rows,columns=['feature','category','category_position','horizontal_jitter','TreeSHAP_log_odds','point_type']).to_csv(O/'Fig7_plot_data.csv',index=False)
print('Exported',len(list(O.glob('*.svg'))),'SVG files. Raster font:',FONT)
