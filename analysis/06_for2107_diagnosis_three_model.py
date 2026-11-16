#!/usr/bin/env python3
"""
FOR2107 diagnosis-stratified sensitivity analysis.

Compares each diagnosis group with the frozen FOR2107 healthy reference for
the three models. Groups with fewer than 20 cases are listed but not tested.
"""
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd

SEED=20260807
MODELS={'Full_CNM':'full_CNM_BAG_corrected','Healthy_only_CNM':'healthy_CNM_BAG_corrected','DNM':'frozen_DNM_BAG_corrected'}
GROUPS=[
 ('individual','FOR2107_is_mdd','Major depressive disorder'),('individual','FOR2107_is_bipolar','Bipolar disorder'),
 ('individual','FOR2107_is_psychotic','Psychotic disorder'),('individual','FOR2107_is_gad','Generalized anxiety disorder'),
 ('individual','FOR2107_is_panic','Panic disorder'),('individual','FOR2107_is_social_anxiety','Social anxiety disorder'),
 ('individual','FOR2107_is_specific_phobia','Specific phobia'),('individual','FOR2107_is_agoraphobia','Agoraphobia'),
 ('individual','FOR2107_is_ocd','Obsessive-compulsive disorder'),('individual','FOR2107_is_ptsd','Post-traumatic stress disorder'),
 ('individual','FOR2107_is_eating_disorder','Eating disorder'),('individual','FOR2107_is_alcohol_use','Alcohol-use disorder'),
 ('individual','FOR2107_is_other_substance','Other substance-use disorder'),
 ('composite','FOR2107_is_affective_any','Any affective disorder'),('composite','FOR2107_is_anxiety_any','Any anxiety disorder'),
 ('composite','FOR2107_is_substance_any','Any substance-use disorder'),
]

def as_bool(s):
    if pd.api.types.is_bool_dtype(s):return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin({'true','1','yes'})

def hg(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float); n1=len(x);n0=len(y)
    if n1<2 or n0<2:return np.nan
    df=n1+n0-2; sp=math.sqrt(((n1-1)*x.var(ddof=1)+(n0-1)*y.var(ddof=1))/df)
    if sp<=0:return np.nan
    return float((1-3/(4*(n1+n0)-9))*((x.mean()-y.mean())/sp))

def perm(x,y,n,seed):
    x=np.asarray(x,float); y=np.asarray(y,float); pool=np.concatenate([x,y]); nx=len(x); ny=len(y); total=pool.sum(); obs=x.mean()-y.mean();rng=np.random.default_rng(seed);exc=0
    for _ in range(n):
        ix=rng.choice(len(pool),nx,replace=False); sx=pool[ix].sum(); d=sx/nx-(total-sx)/ny; exc+=abs(d)>=abs(obs)-1e-15
    return float((exc+1)/(n+1))

def bh(vals):
    a=np.asarray(vals,float); out=np.full(a.shape,np.nan);ok=np.isfinite(a)
    if not ok.any():return out
    ix=np.where(ok)[0];v=a[ok];o=np.argsort(v);r=v[o];m=len(r);q=np.minimum.accumulate((r*m/np.arange(1,m+1))[::-1])[::-1];tmp=np.empty(m);tmp[o]=np.clip(q,0,1);out[ix]=tmp;return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--frame',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--permutations',type=int,default=2000);args=ap.parse_args();args.out_dir.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.frame,low_memory=False);s=df[df.cohort=='FOR2107'].copy();s['fixed_primary_healthy']=as_bool(s.fixed_primary_healthy);ref=s.fixed_primary_healthy
    rows=[];direct=[]
    for gi,(family,flag,label) in enumerate(GROUPS):
        if flag not in s:continue
        case=as_bool(s[flag]) & ~ref; ncase=int(case.sum()); overlap=int((case&ref).sum())
        for mi,(model,col) in enumerate(MODELS.items()):
            r={'family':family,'diagnosis_flag':flag,'diagnosis':label,'model':model,'n_reference':int(ref.sum()),'n_case':ncase,'reference_case_overlap':overlap}
            if ncase>=20:
                x=s.loc[case,col].astype(float).to_numpy();y=s.loc[ref,col].astype(float).to_numpy();r.update({'mean_difference_years':float(x.mean()-y.mean()),'hedges_g':hg(x,y),'permutation_p':perm(x,y,args.permutations,SEED+gi*100+mi)})
            else:r.update({'mean_difference_years':np.nan,'hedges_g':np.nan,'permutation_p':np.nan,'reason':'n_case<20'})
            rows.append(r)
        for ci,(comparison,cnmcol) in enumerate([('Full_CNM_minus_DNM',MODELS['Full_CNM']),('Healthy_only_CNM_minus_DNM',MODELS['Healthy_only_CNM'])]):
            r={'family':family,'diagnosis_flag':flag,'diagnosis':label,'comparison':comparison,'n_reference':int(ref.sum()),'n_case':ncase}
            if ncase>=20:
                delta=s[cnmcol].astype(float)-s[MODELS['DNM']].astype(float);x=delta[case].to_numpy();y=delta[ref].to_numpy();r.update({'delta_BAG_years':float(x.mean()-y.mean()),'hedges_g_delta':hg(x,y),'permutation_p':perm(x,y,args.permutations,SEED+50000+gi*100+ci)})
            else:r.update({'delta_BAG_years':np.nan,'hedges_g_delta':np.nan,'permutation_p':np.nan,'reason':'n_case<20'})
            direct.append(r)
    rdf=pd.DataFrame(rows);ddf=pd.DataFrame(direct);rdf['q_BH']=np.nan;ddf['q_BH']=np.nan
    for (model,fam),idx in rdf.groupby(['model','family']).groups.items():rdf.loc[idx,'q_BH']=bh(rdf.loc[idx,'permutation_p'])
    for (comp,fam),idx in ddf.groupby(['comparison','family']).groups.items():ddf.loc[idx,'q_BH']=bh(ddf.loc[idx,'permutation_p'])
    rdf.to_csv(args.out_dir/'Table_FOR2107_diagnosis_three_models.csv',index=False);ddf.to_csv(args.out_dir/'Table_FOR2107_diagnosis_direct_comparisons.csv',index=False)
    print('Saved',len(rdf),'within-model rows and',len(ddf),'direct rows')

if __name__=='__main__':main()
