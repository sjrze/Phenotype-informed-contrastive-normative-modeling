#!/usr/bin/env python3
"""
Balanced-sample robustness for Full CNM, healthy-only CNM and DNM.

- 1:1 nearest-age matching without replacement (5-year caliper), with and
  without exact sex matching
- repeated equal-n undersampling within 5-year age bins and within
  sex x 5-year age bins (1,000 draws)
- the same participants are used for every model in each draw
- paired CNM-minus-DNM differences on the balanced samples

Seed: 20260804.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260804
CALIPER = 5.0
COHORTS = ("UKB", "NAKO", "FOR2107")
INSTRUMENTS = ("PHQ9", "GAD7", "AUDIT")
DISPLAY = {
    ("UKB", "PHQ9"): "PHQ-9", ("UKB", "GAD7"): "GAD-7", ("UKB", "AUDIT"): "Derived alcohol score",
    ("NAKO", "PHQ9"): "PHQ-9", ("NAKO", "GAD7"): "GAD-7", ("NAKO", "AUDIT"): "AUDIT-C",
    ("FOR2107", "PHQ9"): "BDI-II", ("FOR2107", "GAD7"): "STAI-S", ("FOR2107", "AUDIT"): "AUDIT",
}
MODEL_COL = {
    "Full_CNM": "full_CNM_BAG_corrected",
    "Healthy_only_CNM": "healthy_CNM_BAG_corrected",
    "DNM": "frozen_DNM_BAG_corrected",
}


def as_bool(s):
    if pd.api.types.is_bool_dtype(s): return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def hedges_g(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    x=x[np.isfinite(x)]; y=y[np.isfinite(y)]
    if len(x)<2 or len(y)<2: return np.nan
    df=len(x)+len(y)-2
    sp=math.sqrt(((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/df)
    if sp<=0:return np.nan
    return float((1-3/(4*(len(x)+len(y))-9))*(x.mean()-y.mean())/sp)


def bh(p):
    a=np.asarray(p,float); out=np.full(len(a),np.nan); ok=np.isfinite(a)
    if not ok.any():return out
    ii=np.where(ok)[0]; v=a[ok]; o=np.argsort(v); r=v[o]
    q=np.minimum.accumulate((r*len(r)/np.arange(1,len(r)+1))[::-1])[::-1]
    t=np.empty(len(r)); t[o]=np.clip(q,0,1); out[ii]=t; return out


def make_arrays(sub, mask):
    s=sub.loc[mask].copy().reset_index(drop=True)
    sex = (s["sex_label"].astype(str).str.lower() == "female").astype(int).to_numpy()
    return {
        "ids": s.ID.astype(str).to_numpy(object),
        "age": pd.to_numeric(s.age,errors="coerce").to_numpy(float),
        "sex": sex,
        "tiv": pd.to_numeric(s.TIV,errors="coerce").to_numpy(float),
        "site": s.site.astype(str).to_numpy(object),
        **{m: pd.to_numeric(s[c],errors="coerce").to_numpy(float) for m,c in MODEL_COL.items()},
    }


def nearest_match(case, ref, exact_sex, seed):
    rng=np.random.default_rng(seed); groups={}
    for sx in ([0,1] if exact_sex else [-1]):
        idx=np.where(ref["sex"]==sx)[0] if exact_sex else np.arange(len(ref["ids"]))
        order=idx[np.argsort(ref["age"][idx])]
        groups[sx]=(ref["age"][order],order)
    order=np.arange(len(case["ids"])); rng.shuffle(order)
    med=np.median(ref["age"])
    order=sorted(order,key=lambda i:(-abs(case["age"][i]-med),rng.random()))
    used=set(); ci=[]; ri=[]; dist=[]
    for i in order:
        sx=int(case["sex"][i]) if exact_sex else -1
        ages,idxs=groups[sx]; pos=bisect.bisect_left(ages.tolist(),float(case["age"][i])); best=None
        for d in range(0,min(250,len(idxs))):
            for k in (pos-d-1,pos+d):
                if 0<=k<len(idxs):
                    j=int(idxs[k])
                    if j in used: continue
                    dd=abs(float(ref["age"][j]-case["age"][i]))
                    if best is None or dd<best[0]: best=(dd,j)
            if best is not None and best[0]<=CALIPER: break
        if best is not None and best[0]<=CALIPER:
            used.add(best[1]); ci.append(i);ri.append(best[1]);dist.append(best[0])
    return np.asarray(ci,int),np.asarray(ri,int),np.asarray(dist,float)


def signflip_p(values, n, seed):
    d=np.asarray(values,float); d=d[np.isfinite(d)]
    obs=abs(d.mean());rng=np.random.default_rng(seed);exc=0
    for _ in range(n):
        exc += abs(np.mean(d*rng.choice([-1.0,1.0],size=len(d)))) >= obs-1e-15
    return (exc+1)/(n+1)


def agebin(age):return (np.floor(np.asarray(age,float)/5)*5).astype(int)


def strata(arr, include_sex):
    ab=agebin(arr["age"]); out=collections.defaultdict(list)
    for i in range(len(arr["ids"])):
        key=(int(arr["sex"][i]),int(ab[i])) if include_sex else (int(ab[i]),)
        out[key].append(i)
    return {k:np.asarray(v,int) for k,v in out.items()}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--frame",type=Path,required=True)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--matching-resamples",type=int,default=2000)
    parser.add_argument("--undersampling-iterations",type=int,default=1000)
    args=parser.parse_args();args.out_dir.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.frame,low_memory=False)
    df["fixed_primary_healthy"]=as_bool(df["fixed_primary_healthy"])
    for inst in INSTRUMENTS:df[f"{inst}_primary_case"]=as_bool(df[f"{inst}_primary_case"])

    matched=[]; under=[]; pair_rows=[]
    contrast_no=0
    for cohort in COHORTS:
      sub=df[df.cohort==cohort].copy()
      for inst in INSTRUMENTS:
        case=make_arrays(sub,sub[f"{inst}_primary_case"]);ref=make_arrays(sub,sub.fixed_primary_healthy)
        for exact_sex,method in [(False,"age_only"),(True,"age_exact_sex")]:
            ci,ri,dist=nearest_match(case,ref,exact_sex,SEED+100*contrast_no+(1 if exact_sex else 0))
            for model in MODEL_COL:
                matched.append({"cohort":cohort,"instrument_key":inst,"instrument":DISPLAY[(cohort,inst)],"method":method,
                                "model":model,"n_per_group":len(ci),"case_n_before":len(case["ids"]),"reference_n_before":len(ref["ids"]),
                                "mean_abs_age_difference":float(dist.mean()),"max_abs_age_difference":float(dist.max()),
                                "hedges_g":hedges_g(case[model][ci],ref[model][ri])})
            for i,j in zip(ci,ri):
                pair_rows.append({"cohort":cohort,"instrument":DISPLAY[(cohort,inst)],"method":method,
                                  "case_ID":case["ids"][i],"reference_ID":ref["ids"][j],
                                  "case_age":case["age"][i],"reference_age":ref["age"][j],
                                  "case_sex":case["sex"][i],"reference_sex":ref["sex"][j]})
            for comparison,cnm in [("Full_CNM_minus_DNM","Full_CNM"),("Healthy_only_CNM_minus_DNM","Healthy_only_CNM")]:
                pair_delta=(case[cnm][ci]-case["DNM"][ci])-(ref[cnm][ri]-ref["DNM"][ri])
                matched.append({"cohort":cohort,"instrument_key":inst,"instrument":DISPLAY[(cohort,inst)],"method":method,
                                "model":comparison,"n_per_group":len(ci),"case_n_before":len(case["ids"]),"reference_n_before":len(ref["ids"]),
                                "mean_abs_age_difference":float(dist.mean()),"max_abs_age_difference":float(dist.max()),
                                "mean_direct_delta_BAG_years":float(pair_delta.mean()),
                                "paired_signflip_p":signflip_p(pair_delta,args.matching_resamples,SEED+50_000+100*contrast_no+(1 if exact_sex else 0)+(0 if cnm=="Full_CNM" else 10))})

        # Repeated equal-n undersampling within age bins and within sex x age bins.
        for include_sex,method in [(False,"5-year age-bin equal-n undersampling"),(True,"sex x 5-year age-bin equal-n undersampling")]:
            cs=strata(case,include_sex);rs=strata(ref,include_sex);common=sorted(set(cs)&set(rs),key=str)
            target={s:min(len(cs[s]),len(rs[s])) for s in common}; n=sum(target.values())
            rng=np.random.default_rng(SEED+100_000+100*contrast_no+(1 if include_sex else 0))
            model_g={m:np.empty(args.undersampling_iterations) for m in MODEL_COL}
            direct_full=np.empty(args.undersampling_iterations); direct_healthy=np.empty(args.undersampling_iterations)
            for it in range(args.undersampling_iterations):
                cidx=[];ridx=[]
                for s in common:
                    take=target[s];cidx.extend(rng.choice(cs[s],take,replace=False));ridx.extend(rng.choice(rs[s],take,replace=False))
                cidx=np.asarray(cidx,int);ridx=np.asarray(ridx,int)
                for model in MODEL_COL:model_g[model][it]=hedges_g(case[model][cidx],ref[model][ridx])
                direct_full[it]=(case["Full_CNM"][cidx]-case["DNM"][cidx]).mean()-(ref["Full_CNM"][ridx]-ref["DNM"][ridx]).mean()
                direct_healthy[it]=(case["Healthy_only_CNM"][cidx]-case["DNM"][cidx]).mean()-(ref["Healthy_only_CNM"][ridx]-ref["DNM"][ridx]).mean()
            for model,gvals in model_g.items():
                under.append({"cohort":cohort,"instrument_key":inst,"instrument":DISPLAY[(cohort,inst)],"method":method,
                              "model":model,"iterations":args.undersampling_iterations,"equal_n_per_group":n,
                              "median_g":float(np.median(gvals)),"mean_g":float(np.mean(gvals)),
                              "g_distribution_ci_low":float(np.quantile(gvals,.025)),"g_distribution_ci_high":float(np.quantile(gvals,.975))})
            for comparison,vals in [("Full_CNM_minus_DNM",direct_full),("Healthy_only_CNM_minus_DNM",direct_healthy)]:
                under.append({"cohort":cohort,"instrument_key":inst,"instrument":DISPLAY[(cohort,inst)],"method":method,
                              "model":comparison,"iterations":args.undersampling_iterations,"equal_n_per_group":n,
                              "median_direct_delta_BAG_years":float(np.median(vals)),"mean_direct_delta_BAG_years":float(np.mean(vals)),
                              "direct_delta_ci_low":float(np.quantile(vals,.025)),"direct_delta_ci_high":float(np.quantile(vals,.975)),
                              "fraction_draws_direct_delta_positive":float(np.mean(vals>0))})
        contrast_no+=1

    match=pd.DataFrame(matched)
    # FDR for matched direct sign-flip tests, separately six population and three FOR, per method/comparison.
    match["paired_signflip_q_BH"]=np.nan
    direct_names=["Full_CNM_minus_DNM","Healthy_only_CNM_minus_DNM"]
    for method in ["age_only","age_exact_sex"]:
      for comp in direct_names:
        for cohorts in [("UKB","NAKO"),("FOR2107",)]:
            idx=match.index[(match.method==method)&(match.model==comp)&match.cohort.isin(cohorts)]
            match.loc[idx,"paired_signflip_q_BH"]=bh(match.loc[idx,"paired_signflip_p"])
    match.to_csv(args.out_dir/"Table_balanced_exact_matching.csv",index=False)
    pd.DataFrame(under).to_csv(args.out_dir/"Table_balanced_equal_n_undersampling.csv",index=False)
    # Matched pair IDs are participant-level data; keep this output private.
    pd.DataFrame(pair_rows).to_csv(args.out_dir/"PRIVATE_matching_pairs.csv",index=False)
    print("Saved balanced robustness tables to",args.out_dir)

if __name__=="__main__":main()
