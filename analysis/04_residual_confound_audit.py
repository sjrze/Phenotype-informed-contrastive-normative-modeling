#!/usr/bin/env python3
"""
Residual-confound audit on corrected BAG (diagnostic only; BAG is not changed).

In the frozen healthy reference, separately for each model:

    corrected_BAG ~ age + age^2 + TIV + sex + sex*age + sex*age^2 + site

HC3 robust covariance for coefficient and block tests; BH-FDR across blocks
within cohort and model.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

MODELS = {
    "Full_CNM": "full_CNM_BAG_corrected",
    "Healthy_only_CNM": "healthy_CNM_BAG_corrected",
    "DNM": "frozen_DNM_BAG_corrected",
}
COHORTS = ("UKB", "NAKO", "FOR2107")


def as_bool(s):
    if pd.api.types.is_bool_dtype(s): return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin({"true","1","yes"})


def bh(p):
    p=np.asarray(p,float); out=np.full(p.shape,np.nan); ok=np.isfinite(p)
    if not ok.any(): return out
    ix=np.where(ok)[0]; v=p[ok]; order=np.argsort(v); r=v[order]; m=len(r)
    q=np.minimum.accumulate((r*m/np.arange(1,m+1))[::-1])[::-1]
    tmp=np.empty(m); tmp[order]=np.clip(q,0,1); out[ix]=tmp
    return out


def design(frame):
    age=pd.to_numeric(frame.age,errors='coerce').to_numpy(float)
    tiv=pd.to_numeric(frame.TIV,errors='coerce').to_numpy(float)
    sex=pd.to_numeric(frame.sex_numeric,errors='coerce').to_numpy(float)
    # Normalize common codings to a 0/1 contrast without changing membership.
    vals=sorted(set(sex[np.isfinite(sex)].tolist()))
    if len(vals)==2 and vals != [0.0,1.0]:
        sex=(sex==vals[-1]).astype(float)
    elif len(vals)>2:
        # Invalid/missing values were already excluded by finite mask below.
        sex=np.where(sex==vals[-1],1.0,0.0)
    sites=frame.site.astype(str).fillna('NA')
    site_dummies=pd.get_dummies(sites,prefix='site',drop_first=True,dtype=float)
    X=pd.DataFrame({
        'age':age, 'age2':age**2, 'TIV':tiv, 'sex':sex,
        'sex_x_age':sex*age, 'sex_x_age2':sex*(age**2),
    },index=frame.index)
    X=pd.concat([X,site_dummies.set_axis(frame.index)],axis=1)
    X=sm.add_constant(X,has_constant='add')
    blocks={
        'age_age2':['age','age2'],
        'TIV':['TIV'],
        'sex_interactions':['sex','sex_x_age','sex_x_age2'],
        'site_main_effects':[c for c in X.columns if c.startswith('site_')],
    }
    return X.astype(float),blocks


def wald_block(result, names):
    names=[n for n in names if n in result.params.index]
    if not names: return np.nan,0,np.nan
    R=np.zeros((len(names),len(result.params)))
    for i,n in enumerate(names): R[i,result.params.index.get_loc(n)]=1
    wt=result.wald_test(R,scalar=True)
    return float(wt.statistic),len(names),float(wt.pvalue)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--frame',type=Path,required=True); ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.frame,low_memory=False); df['fixed_primary_healthy']=as_bool(df['fixed_primary_healthy'])
    summaries=[]; blocks=[]; univ=[]
    for cohort in COHORTS:
        h=df[(df.cohort==cohort)&df.fixed_primary_healthy].copy()
        for model,col in MODELS.items():
            X,bmap=design(h); y=pd.to_numeric(h[col],errors='coerce')
            ok=np.isfinite(y.to_numpy(float)) & np.isfinite(X.to_numpy(float)).all(axis=1)
            yy=y.loc[ok].astype(float); XX=X.loc[ok]
            fit=sm.OLS(yy,XX).fit(cov_type='HC3')
            summaries.append({'cohort':cohort,'model':model,'n':int(ok.sum()),'R2':float(fit.rsquared),'adjusted_R2':float(fit.rsquared_adj),
                              'formula':'BAG ~ age + age^2 + TIV + sex + sex*age + sex*age^2 + site'})
            for bn,names in bmap.items():
                stat,dfree,p=wald_block(fit,names); blocks.append({'cohort':cohort,'model':model,'block':bn,'wald_chi2':stat,'df':dfree,'p':p})
            # Simple diagnostics reported separately from the joint model.
            for var in ('age','TIV'):
                x=pd.to_numeric(h.loc[ok,var],errors='coerce').to_numpy(float); yv=yy.to_numpy(float)
                pr=stats.pearsonr(x,yv); sr=stats.spearmanr(x,yv)
                univ.append({'cohort':cohort,'model':model,'variable':var,'effect':float(pr.statistic),'p':float(pr.pvalue),'spearman_rho':float(sr.statistic),'spearman_p':float(sr.pvalue)})
    bdf=pd.DataFrame(blocks); bdf['q_BH']=np.nan
    for (c,m),idx in bdf.groupby(['cohort','model']).groups.items(): bdf.loc[idx,'q_BH']=bh(bdf.loc[idx,'p'])
    udf=pd.DataFrame(univ); udf['q_BH']=np.nan
    for (c,m),idx in udf.groupby(['cohort','model']).groups.items(): udf.loc[idx,'q_BH']=bh(udf.loc[idx,'p'])
    pd.DataFrame(summaries).to_csv(args.out_dir/'Table_residual_confound_summary.csv',index=False)
    bdf.to_csv(args.out_dir/'Table_residual_confound_blocks.csv',index=False)
    udf.to_csv(args.out_dir/'Table_residual_confound_univariate.csv',index=False)
    print('Saved residual-confound audit to',args.out_dir)

if __name__=='__main__': main()
