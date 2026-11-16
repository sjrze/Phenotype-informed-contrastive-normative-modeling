#!/usr/bin/env python3
"""
Pooled subject-clustered sensitivity analysis (Supplementary Methods S17).

GEE across the six stacked UKB/NAKO contrasts:
  outcome    z(BAG_CNM) - z(BAG_DNM), each standardized to its cohort/model
             frozen healthy reference
  predictor  case status
  clusters   participants; exchangeable working correlation; robust SEs

Also exports an inverse-variance fixed-effect pool of the contrast-level
standardized Hedges g (descriptive).
"""
from __future__ import annotations
import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
import statsmodels.api as sm

INSTRUMENTS=('PHQ9','GAD7','AUDIT')
COMPARISONS={
    'Full_CNM_minus_DNM':'full_CNM_BAG_corrected',
    'Healthy_only_CNM_minus_DNM':'healthy_CNM_BAG_corrected',
}
DNM='frozen_DNM_BAG_corrected'


def as_bool(s):
    if pd.api.types.is_bool_dtype(s): return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin({'true','1','yes'})


def hedges_g(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float); x=x[np.isfinite(x)]; y=y[np.isfinite(y)]
    if len(x)<2 or len(y)<2:return np.nan
    df=len(x)+len(y)-2; sp=math.sqrt(((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/df)
    if sp<=0:return np.nan
    d=(x.mean()-y.mean())/sp; return float((1-3/(4*(len(x)+len(y))-9))*d)


def g_variance(g,n1,n0):
    return float((n1+n0)/(n1*n0) + (g*g)/(2*(n1+n0-2)))


def standardized_delta(s,cnm_col):
    ref=s.fixed_primary_healthy
    rc=pd.to_numeric(s.loc[ref,cnm_col],errors='coerce'); rd=pd.to_numeric(s.loc[ref,DNM],errors='coerce')
    zc=(pd.to_numeric(s[cnm_col],errors='coerce')-rc.mean())/rc.std(ddof=1)
    zd=(pd.to_numeric(s[DNM],errors='coerce')-rd.mean())/rd.std(ddof=1)
    return zc-zd


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--frame',type=Path,required=True); ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.frame,low_memory=False); df['fixed_primary_healthy']=as_bool(df.fixed_primary_healthy)
    for inst in INSTRUMENTS: df[f'{inst}_primary_case']=as_bool(df[f'{inst}_primary_case'])

    gee_rows=[]; contrast_rows=[]; pool_rows=[]
    for comparison,cnm_col in COMPARISONS.items():
        stacked=[]
        for cohort in ('UKB','NAKO'):
            s=df[df.cohort==cohort].copy(); ref=s.fixed_primary_healthy; dz=standardized_delta(s,cnm_col)
            for inst in INSTRUMENTS:
                case=s[f'{inst}_primary_case']; use=ref|case
                t=pd.DataFrame({'delta_z':dz[use].values,'case':case[use].astype(int).values,
                                'cluster':(cohort+':'+s.loc[use,'ID'].astype(str)).values,
                                'cohort':cohort,'instrument':inst})
                stacked.append(t)
        st=pd.concat(stacked,ignore_index=True).dropna(subset=['delta_z'])
        X=sm.add_constant(st[['case']].astype(float),has_constant='add')
        model=GEE(st.delta_z.astype(float),X,groups=st.cluster,cov_struct=Exchangeable(),family=Gaussian())
        fit=model.fit()
        beta=float(fit.params['case']); se=float(fit.bse['case']); p=float(fit.pvalues['case'])
        gee_rows.append({'comparison':comparison,'n_stacked_observations':len(st),'n_unique_participant_clusters':st.cluster.nunique(),
                         'beta_case_SD':beta,'robust_SE':se,'CI95_low':beta-1.959963984540054*se,'CI95_high':beta+1.959963984540054*se,
                         'p':p,'working_correlation':'exchangeable','formula':'standardized_deltaBAG ~ case'})

        # Contrast-level standardized g for all nine cohort-instrument contrasts.
        for cohort in ('UKB','NAKO','FOR2107'):
            s=df[df.cohort==cohort].copy(); ref=s.fixed_primary_healthy; dz=standardized_delta(s,cnm_col)
            for inst in INSTRUMENTS:
                case=s[f'{inst}_primary_case']; x=dz[case].dropna().to_numpy(float); y=dz[ref].dropna().to_numpy(float)
                g=hedges_g(x,y); v=g_variance(g,len(x),len(y))
                contrast_rows.append({'comparison':comparison,'cohort':cohort,'instrument_key':inst,'n_case':len(x),'n_reference':len(y),
                                      'hedges_g_delta_z':g,'sampling_variance_approx':v,'inverse_variance_weight':1/v})
        part=[r for r in contrast_rows if r['comparison']==comparison]
        gs=np.array([r['hedges_g_delta_z'] for r in part]); vv=np.array([r['sampling_variance_approx'] for r in part]); w=1/vv
        pooled=float(np.sum(w*gs)/np.sum(w)); sepool=float(np.sqrt(1/np.sum(w)))
        Q=float(np.sum(w*(gs-pooled)**2)); dfq=len(gs)-1; I2=float(max(0,(Q-dfq)/Q)*100) if Q>0 else 0.0
        pool_rows.append({'comparison':comparison,'k':len(gs),'fixed_effect_pooled_g_delta_z_current_manifest':pooled,
                          'analytic_CI95_low':pooled-1.959963984540054*sepool,'analytic_CI95_high':pooled+1.959963984540054*sepool,
                          'Q':Q,'I2_percent':I2})

    gdf=pd.DataFrame(gee_rows); gdf.to_csv(args.out_dir/'Table_pooled_GEE_current_manifest.csv',index=False)
    pd.DataFrame(contrast_rows).to_csv(args.out_dir/'Table_pooled_standardized_g_contrasts_current_manifest.csv',index=False)
    pd.DataFrame(pool_rows).to_csv(args.out_dir/'Table_pooled_standardized_g_fixed_effect_current_manifest.csv',index=False)
    print(gdf.to_string(index=False))

if __name__=='__main__': main()
