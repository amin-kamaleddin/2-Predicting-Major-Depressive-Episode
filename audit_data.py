import zipfile, pathlib, sys
import numpy as np, pandas as pd
from scipy.stats import t
ROOT=pathlib.Path(__file__).parent
RAW=['AGE3','IRAMDEYR','IIAMDEYR','ANALWT2_C','VESTR_C','VEREP','CATAG3','IRSEX','IRMARIT','IRPINC3','SVYRDUDANY','WRKDRGHLP','IRSUICTHNK','KSSLR6MAX','RCVYMHPRB','IRIMPGOUT','ILLEMFLAG','WHODASDASC','MJCMOTHYR','MJSMKYR','ILLEMMON','COCLALCUSE','DIFOBTCRK','MHNTENFCV','MHNTINSCV']
def load_data(path):
    with zipfile.ZipFile(path) as z:
        with z.open('NSDUH_2023_Tab.txt') as f:
            d=pd.read_csv(f,sep='\t',usecols=RAW,na_values=['.'],low_memory=False)
    for c in RAW:d[c]=pd.to_numeric(d[c],errors='coerce')
    return d

def prepare(raw):
    d=raw.loc[(raw.AGE3>=4)&raw.IRAMDEYR.isin([0,1])].copy()
    # preserve original feature recodings; never apply response codes to design or weights
    d['IRMARIT_ABS']=d.IRMARIT.map({1:'Married',2:'Widowed/divorced/separated',3:'Widowed/divorced/separated',4:'Never married'})
    d['IRPINC3_ABS']=d.IRPINC3.map({1:'<10000',2:'10000-39999',3:'10000-39999',4:'10000-39999',5:'40000-74999',6:'40000-74999',7:'75000+'})
    d['WRKDRGHLP_ABS']=d.WRKDRGHLP.map({1:'Yes',2:'No'}).fillna('Skip/unknown/other')
    d['KSSLR6MAX_ABS']=pd.cut(d.KSSLR6MAX,[-1,6,12,18,24],labels=['0-6','07-12','13-18','19-24']).astype(object)
    d['IRIMPGOUT_ABS']=d.IRIMPGOUT.map({1:'No difficulty',2:'Mild difficulty',3:'Moderate difficulty',4:'Severe difficulty',5:'Did not go out alone/skip'}).fillna('Did not go out alone/skip')
    d['WHODASDASC_ABS']=d.WHODASDASC.map({0:'0',1:'1-2',2:'1-2',3:'3-4',4:'3-4',5:'5-6',6:'5-6',7:'7-8',8:'7-8'})
    d['COCLALCUSE_ABS']=d.COCLALCUSE.map({1:'Less',2:'Same',3:'More'}).fillna('Skip/unknown/other')
    # match original categorical labels' lexicographic ordering for ordinal encoder
    d['IRIMPGOUT_ABS']=d['IRIMPGOUT_ABS'].map({'Did not go out alone/skip':'a_Did not go out alone/skip','No difficulty':'b_No difficulty','Mild difficulty':'c_Mild difficulty','Moderate difficulty':'d_Moderate difficulty','Severe difficulty':'e_Severe difficulty'})
    d['COCLALCUSE_ABS']=d['COCLALCUSE_ABS'].map({'Skip/unknown/other':'a_Skip/unknown/other','Less':'b_Less','Same':'c_Same','More':'d_More'})
    d['IRPINC3_ABS']=d['IRPINC3_ABS'].map({'<10000':'a_<10000','10000-39999':'b_10000-39999','40000-74999':'c_40000-74999','75000+':'d_75000+'})
    # original workplace order: Having access, No need or unknown, Not having access
    d['WRKDRGHLP_ABS']=d['WRKDRGHLP_ABS'].map({'Yes':'a_Yes','Skip/unknown/other':'b_Skip/unknown/other','No':'c_No'})
    d['IRMARIT_ABS']=d['IRMARIT_ABS'].map({'Married':'a_Married','Never married':'b_Never married','Widowed/divorced/separated':'c_Widowed/divorced/separated'})
    d['IRAMDEYR']=d.IRAMDEYR.astype(int)
    return d
TIER1A=['CATAG3','IRSEX','IRMARIT_ABS','IRPINC3_ABS']
TIER1=TIER1A+['SVYRDUDANY','WRKDRGHLP_ABS']
TIER2=TIER1+['IRSUICTHNK','KSSLR6MAX_ABS','RCVYMHPRB','IRIMPGOUT_ABS']
TIER3=TIER2+['ILLEMFLAG','WHODASDASC_ABS','MJCMOTHYR','MJSMKYR','ILLEMMON','COCLALCUSE_ABS','DIFOBTCRK','MHNTENFCV','MHNTINSCV']
TIERS={'Tier 1A':TIER1A,'Tier 1':TIER1,'Tier 2':TIER2,'Tier 3':TIER3}

def mean_design(d, x):
    w=d.ANALWT2_C.to_numpy(); x=np.asarray(x,float); p=np.average(x,weights=w)
    # WR Taylor linearization over 50 strata, two pseudo-PSUs each
    u=d[['VESTR_C','VEREP']].copy();u['z']=w*(x-p)/w.sum()
    g=u.groupby(['VESTR_C','VEREP']).z.sum();var=sum(len(v)/(len(v)-1)*((v-v.mean())**2).sum() for _,v in g.groupby(level=0))
    se=np.sqrt(var); deff=var/(p*(1-p)/len(x)) if 0<p<1 else np.nan
    neff=len(x)/deff if deff>0 else np.nan
    if 0<p<1 and se>0:
        z=np.log(p/(1-p)); delta=t.ppf(.975,50)*se/(p*(1-p)); lo,hi=1/(1+np.exp(-np.array([z-delta,z+delta])))
    else:lo=hi=p
    return p,se,lo,hi,deff,neff

if __name__=='__main__':
    raw=load_data(sys.argv[1]);d=prepare(raw);d.to_pickle(ROOT/'prepared.pkl')
    y=d.IRAMDEYR;w=d.ANALWT2_C
    print('shape',raw.shape,'adult',len(d),'events',y.sum(),'weight range',w.min(),w.max(),'design',d.groupby('VESTR_C').VEREP.nunique().value_counts().to_dict())
    print('weights with global original missing codes',w.isin([94,97,98,85,994,997,998,985,9994,9997,9998,9985,99,999,9999,89,989,9989]).sum())
    print('prevalence,SE,CI,DEFF,neff',mean_design(d,y),'Kish neff',w.sum()**2/(w**2).sum());print('imputation',d.IIAMDEYR.value_counts(dropna=False))
    print('Raw values and missing counts')
    for col in RAW[6:]: print(col,d[col].value_counts(dropna=False).sort_index().to_dict())
    out=[]
    for f in TIER3:
        s=d[f].astype(object).where(d[f].notna(),'Missing')
        for k in sorted(s.unique(),key=str):
            row={'variable':f,'level':k}
            for case in [0,1]:
                mask=y==case; row[f'n_{case}']=int((mask&(s==k)).sum());row[f'weighted_pct_{case}']=100*w[mask&(s==k)].sum()/w[mask].sum()
            out.append(row)
    pd.DataFrame(out).to_csv(ROOT/'baseline.csv',index=False)
