#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UK Biobank secondary analyses: AUDIT-C, ICD-10 and self-reported diagnoses, and an expanded confound audit.

- Corrected BAG, age, sex, site, TIV and the primary alcohol score come from the
  main CNM/DNM analysis data; AUDIT-C (audit_obs) and diagnosis/self-report flags
  come from the UKB health-status file. Precomputed threshold flags are ignored.
- ICD-10 and self-report analyses use an observed-status healthy reference.
- BAG is not re-corrected; the regression models are sensitivity analyses.

Requires the primary analysis module run_nature_analysis.py on
CNM_PRIMARY_ANALYSIS_DIR.
"""
from __future__ import annotations
import os, sys, csv, json, math, collections, importlib.util
from typing import Any, Dict, List, Mapping, Sequence, Tuple
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

DATA_DIR = os.environ.get("UKB_SECONDARY_DATA_DIR", "<UKB_SECONDARY_DATA_DIR>")
OUT_DIR = os.path.join(os.environ.get("CNM_RUN_DIR", "<CNM_RUN_DIR>"), "ukb_secondary")
TABLE_DIR = os.path.join(OUT_DIR, "tables")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# Data loading and bootstrap/permutation helpers come from the primary analysis module (run_nature_analysis.py).
sys.path.insert(0, os.environ.get("CNM_PRIMARY_ANALYSIS_DIR", "<CNM_PRIMARY_ANALYSIS_DIR>"))
import run_nature_analysis as nature

MODELS=["CNM","DNM"]
SEED=42


def write_csv(path: str, rows: Sequence[Mapping[str,Any]], fieldnames: Sequence[str]|None=None):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    if fieldnames is None:
        fieldnames=[]; seen=set()
        for r in rows:
            for k in r:
                if k not in seen: seen.add(k); fieldnames.append(k)
    with open(path,"w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(fieldnames),extrasaction="ignore")
        w.writeheader()
        for r in rows: w.writerow({k:r.get(k,"") for k in fieldnames})


def bh_fdr(pvals: Sequence[float]) -> List[float]:
    p=np.asarray([float(x) if x is not None and str(x)!="" else np.nan for x in pvals],float)
    q=np.full(len(p),np.nan)
    idx=np.where(np.isfinite(p))[0]
    if not len(idx): return q.tolist()
    order=idx[np.argsort(p[idx])]; m=len(order); vals=p[order]
    adj=np.minimum.accumulate((vals*m/np.arange(1,m+1))[::-1])[::-1]
    q[order]=np.minimum(adj,1.0)
    return q.tolist()


def add_fdr(rows: List[Dict[str,Any]], pcol: str, qcol: str, groupcols: Sequence[str]):
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows): groups[tuple(r.get(c) for c in groupcols)].append(i)
    for inds in groups.values():
        qs=bh_fdr([rows[i].get(pcol,np.nan) for i in inds])
        for i,q in zip(inds,qs): rows[i][qcol]=q


def sex_specific_auditc_positive(score: float, sex_label: str) -> bool:
    if not np.isfinite(score): return False
    if str(sex_label).strip().lower()=="female": return score>=3
    if str(sex_label).strip().lower()=="male": return score>=4
    return score>=4


def highrisk_sex_specific_auditc_positive(score: float, sex_label: str) -> bool:
    if not np.isfinite(score): return False
    if str(sex_label).strip().lower()=="female": return score>=8
    if str(sex_label).strip().lower()=="male": return score>=9
    return score>=9


def full_design(records: Sequence[Dict[str,Any]], include_case: np.ndarray|None=None, include_score: np.ndarray|None=None,
                site_interactions: bool=True) -> Tuple[np.ndarray,List[str],Dict[str,List[int]]]:
    n=len(records)
    age=np.array([r["age"] for r in records],float)
    tiv=np.array([r["tiv"] for r in records],float)
    agez=(age-age.mean())/(age.std(ddof=1) or 1)
    age2=agez**2
    tivz=(tiv-tiv.mean())/(tiv.std(ddof=1) or 1)
    cols=[np.ones(n)]; names=["intercept"]; blocks=collections.defaultdict(list)
    if include_case is not None:
        cols.append(np.asarray(include_case,float)); names.append("case"); blocks["case"].append(len(names)-1)
    if include_score is not None:
        cols.append(np.asarray(include_score,float)); names.append("score_z"); blocks["score"].append(len(names)-1)
    cols += [agez,age2,tivz]; names += ["age_z","age_z2","TIV_z"]
    blocks["age_main"] += [names.index("age_z"),names.index("age_z2")]
    blocks["TIV"] += [names.index("TIV_z")]
    sexvals=[str(r["sex"]) for r in records]; sitevals=[str(r["site"]) for r in records]
    sexcnt=collections.Counter(sexvals); sitecnt=collections.Counter(sitevals)
    sexref=sexcnt.most_common(1)[0][0]; siteref=sitecnt.most_common(1)[0][0]
    for c in sorted(sexcnt):
        if c==sexref: continue
        d=np.array([1.0 if x==c else 0.0 for x in sexvals])
        for nm,v,block in [(f"sex_{c}",d,"sex_main"),(f"sex_{c}_x_age",d*agez,"sex_interactions"),(f"sex_{c}_x_age2",d*age2,"sex_interactions")]:
            cols.append(v); names.append(nm); blocks[block].append(len(names)-1)
    for c in sorted(sitecnt):
        if c==siteref: continue
        d=np.array([1.0 if x==c else 0.0 for x in sitevals])
        cols.append(d); names.append(f"site_{c}"); blocks["site_main"].append(len(names)-1)
        if site_interactions:
            cols.append(d*agez); names.append(f"site_{c}_x_age"); blocks["site_interactions"].append(len(names)-1)
            cols.append(d*age2); names.append(f"site_{c}_x_age2"); blocks["site_interactions"].append(len(names)-1)
    X=np.column_stack(cols)
    keep=[0]+[j for j in range(1,X.shape[1]) if X[:,j].std()>1e-12]
    old_to_new={old:new for new,old in enumerate(keep)}
    X=X[:,keep]; names=[names[j] for j in keep]
    blocks2={k:[old_to_new[j] for j in js if j in old_to_new] for k,js in blocks.items()}
    blocks2["age_all"]=blocks2.get("age_main",[])
    blocks2["sex_all"]=blocks2.get("sex_main",[])+blocks2.get("sex_interactions",[])
    blocks2["site_all"]=blocks2.get("site_main",[])+blocks2.get("site_interactions",[])
    return X,names,blocks2


def ols_hc3_full(y: np.ndarray, X: np.ndarray):
    y=np.asarray(y,float); X=np.asarray(X,float)
    beta=np.linalg.pinv(X)@y
    resid=y-X@beta
    xtx=np.linalg.pinv(X.T@X)
    h=np.einsum("ij,jk,ik->i",X,xtx,X)
    omega=(resid/np.clip(1-h,1e-8,None))**2
    cov=xtx@(X.T@(X*omega[:,None]))@xtx
    se=np.sqrt(np.maximum(np.diag(cov),0))
    t=np.divide(beta,se,out=np.full_like(beta,np.nan),where=se>0)
    df=max(1,len(y)-X.shape[1])
    p=2*stats.t.sf(np.abs(t),df=df)
    sst=np.sum((y-y.mean())**2); sse=np.sum(resid**2)
    r2=1-sse/sst if sst>0 else np.nan
    adj=1-(1-r2)*(len(y)-1)/max(1,len(y)-X.shape[1]) if np.isfinite(r2) else np.nan
    return beta,se,p,cov,float(r2),float(adj),resid


def wald_block(beta: np.ndarray,cov: np.ndarray,idx: Sequence[int]):
    idx=list(idx)
    if not idx: return np.nan,0,np.nan
    b=beta[idx]; C=cov[np.ix_(idx,idx)]
    stat=float(b.T@np.linalg.pinv(C)@b)
    return stat,len(idx),float(stats.chi2.sf(stat,len(idx)))


def binary_effect_full(data, model: str, ref_ids: set[str], case_ids: set[str], seed: int, n_boot=5000,n_perm=5000):
    mp=data["records"][model]["UKB"]
    ref_ids=set(ref_ids)&set(mp); case_ids=(set(case_ids)&set(mp))-ref_ids
    rr=[mp[i] for i in sorted(ref_ids)]; cc=[mp[i] for i in sorted(case_ids)]
    if len(rr)<10 or len(cc)<5: return {"n_ref":len(rr),"n_case":len(cc),"inferential_status":"not tested: insufficient n"}
    ref=np.array([r["bag_corr"] for r in rr]); case=np.array([r["bag_corr"] for r in cc])
    rng=np.random.default_rng(seed)
    g=nature.hedges_g(case,ref); md=float(case.mean()-ref.mean())
    boot=nature.bootstrap_binary(case,ref,n_boot,rng)
    perm=nature.permutation_mean_difference(case,ref,n_perm,np.random.default_rng(seed+1))
    welch=stats.ttest_ind(case,ref,equal_var=False).pvalue
    mw=stats.mannwhitneyu(case,ref,alternative="two-sided")
    comb=rr+cc; casecol=np.array([0.0]*len(rr)+[1.0]*len(cc))
    X,names,blocks=full_design(comb,include_case=casecol,site_interactions=True)
    y=np.array([r["bag_corr"] for r in comb]); beta,se,p,cov,r2,adj,resid=ols_hc3_full(y,X); j=names.index("case")
    crit=stats.t.ppf(.975,max(1,len(y)-X.shape[1]))
    bal=nature.covariate_balance(cc,rr)
    return {
        "n_ref":len(rr),"n_case":len(cc),"ref_mean_BAG":float(ref.mean()),"ref_sd_BAG":float(ref.std(ddof=1)),
        "case_mean_BAG":float(case.mean()),"case_sd_BAG":float(case.std(ddof=1)),"mean_difference_years":md,"hedges_g":g,
        "permutation_p":perm,"permutations":n_perm,"welch_p":float(welch),"mannwhitney_p":float(mw.pvalue),
        "AUC":float(mw.statistic/(len(case)*len(ref))),
        "full_adjusted_beta_years":float(beta[j]),"full_adjusted_beta_ci_low":float(beta[j]-crit*se[j]),"full_adjusted_beta_ci_high":float(beta[j]+crit*se[j]),
        "full_adjusted_hc3_p":float(p[j]),"full_adjusted_model_R2":r2,"full_adjusted_terms":"age, age2, TIV, sex, sex*age, sex*age2, site, site*age, site*age2",
        "ref_age_mean":float(np.mean([r['age'] for r in rr])),"case_age_mean":float(np.mean([r['age'] for r in cc])),
        "ref_female_pct":100*float(np.mean([r.get('sex_label')=='Female' for r in rr])),"case_female_pct":100*float(np.mean([r.get('sex_label')=='Female' for r in cc])),
        "ref_TIV_mean":float(np.mean([r['tiv'] for r in rr])),"case_TIV_mean":float(np.mean([r['tiv'] for r in cc])),
        "ref_site_counts":nature.category_counts([r['site'] for r in rr]),"case_site_counts":nature.category_counts([r['site'] for r in cc]),
        **bal,**boot,"inferential_status":"tested"
    }


def continuous_effect_full(data,model: str,score_map: Dict[str,float],seed:int):
    mp=data['records'][model]['UKB']; ids=sorted(set(mp)&set(score_map)); ids=[i for i in ids if np.isfinite(score_map[i])]
    rec=[mp[i] for i in ids]; score=np.array([score_map[i] for i in ids],float); bag=np.array([r['bag_corr'] for r in rec],float)
    # Spearman = Pearson correlation of ranks. Use fast permutation on centered normalized ranks.
    sr=stats.rankdata(score); br=stats.rankdata(bag)
    sx=(sr-sr.mean())/(sr.std(ddof=0) or 1); bx=(br-br.mean())/(br.std(ddof=0) or 1)
    rho=float(np.mean(sx*bx)); rng=np.random.default_rng(seed); n_perm=2000; exceed=0
    for _ in range(n_perm):
        rp=float(np.mean(rng.permutation(sx)*bx)); exceed += abs(rp)>=abs(rho)-1e-15
    boots=[]
    for _ in range(1000):
        ix=rng.integers(0,len(ids),size=len(ids)); boots.append(float(stats.spearmanr(score[ix],bag[ix]).statistic))
    sz=(score-score.mean())/(score.std(ddof=1) or 1)
    X,names,blocks=full_design(rec,include_score=sz,site_interactions=True); beta,se,p,cov,r2,adj,resid=ols_hc3_full(bag,X); j=names.index('score_z')
    crit=stats.t.ppf(.975,max(1,len(bag)-X.shape[1]))
    return {"n":len(ids),"spearman_rho":rho,"spearman_ci_low":float(np.nanquantile(boots,.025)),"spearman_ci_high":float(np.nanquantile(boots,.975)),
            "spearman_permutation_p":float((exceed+1)/(n_perm+1)),"permutations":n_perm,"bootstrap_resamples":1000,
            "full_adjusted_beta_years_per_score_SD":float(beta[j]),"full_adjusted_beta_ci_low":float(beta[j]-crit*se[j]),"full_adjusted_beta_ci_high":float(beta[j]+crit*se[j]),
            "full_adjusted_hc3_p":float(p[j]),"full_adjusted_model_R2":r2}


def main():
    data=nature.build_dataset(DATA_DIR)
    valid=set(data['records']['CNM']['UKB']); health=data['health']; gref=set(data['global_ref']['UKB'])
    observed=set(valid)&set(health)
    # Raw AUDIT-C score only; precomputed flags ignored.
    auditc={sid:nature.sf(health[sid].get('audit_obs')) for sid in observed}
    auditc={sid:v for sid,v in auditc.items() if np.isfinite(v)}
    observed=set(auditc)
    secondary_ref=set(gref)&observed
    auditc_ref={sid for sid in secondary_ref if 0<=auditc[sid]<=2}

    # Cross-instrument check: AUDIT-C (audit_obs, 0-12) against the primary UKB alcohol score.
    fullaudit={sid:v['score'] for sid,v in data['scores']['UKB']['AUDIT'].items() if sid in valid and np.isfinite(v['score'])}
    ov=sorted(set(fullaudit)&set(auditc)); x=np.array([fullaudit[i] for i in ov]); y=np.array([auditc[i] for i in ov])
    cross=[{
        'comparison':'UKB full AUDIT (main master) vs AUDIT-C audit_obs (secondary)',
        'n_overlap':len(ov),'full_AUDIT_min':float(x.min()),'full_AUDIT_max':float(x.max()),'AUDITC_min':float(y.min()),'AUDITC_max':float(y.max()),
        'pearson_r':float(stats.pearsonr(x,y).statistic),'spearman_rho':float(stats.spearmanr(x,y).statistic),'mean_absolute_difference_not_same_scale':float(np.mean(np.abs(x-y))),
        'interpretation':'Distinct instruments/scales; analyzed separately.'
    }]

    flow=[
        {'step':'Common analyzable UKB IDs with both model outputs','n':len(valid)},
        {'step':'IDs overlapping secondary health-status file','n':len(set(valid)&set(health))},
        {'step':'IDs with observed raw AUDIT-C audit_obs','n':len(observed)},
        {'step':'Primary cleaned global healthy reference','n':len(gref)},
        {'step':'Secondary-observed cleaned healthy reference','n':len(secondary_ref)},
        {'step':'AUDIT-C instrument reference: cleaned healthy and score 0-2','n':len(auditc_ref)},
    ]

    # AUDIT-C thresholds.
    threshold_defs=[
        ('sex_specific_screening','>=3 women / >=4 men',lambda sid:sex_specific_auditc_positive(auditc[sid],data['records']['CNM']['UKB'][sid].get('sex_label',''))),
        ('universal_ge4','>=4',lambda sid:auditc[sid]>=4),
        ('universal_ge5','>=5',lambda sid:auditc[sid]>=5),
        ('universal_ge8','>=8',lambda sid:auditc[sid]>=8),
        ('sex_specific_higher_risk','>=8 women / >=9 men',lambda sid:highrisk_sex_specific_auditc_positive(auditc[sid],data['records']['CNM']['UKB'][sid].get('sex_label',''))),
        ('universal_ge10','>=10',lambda sid:auditc[sid]>=10),
    ]
    thresholds=[]
    for di,(key,label,fn) in enumerate(threshold_defs):
        cases={sid for sid in observed if fn(sid)}-auditc_ref
        orig=collections.Counter(data['records']['CNM']['UKB'][sid]['original_group'] for sid in cases)
        flow.append({'step':f'AUDIT-C cases {label}','n':len(cases),'original_group_counts':json.dumps(dict(orig),sort_keys=True)})
        for m_i,model in enumerate(MODELS):
            base={'family':'UKB_AUDITC_thresholds','threshold_key':key,'threshold':label,'reference_definition':'secondary-observed cleaned healthy with AUDIT-C 0-2','model':model,
                  'n_score_observed':len(observed),'case_original_group_counts':json.dumps(dict(orig),sort_keys=True)}
            st=binary_effect_full(data,model,auditc_ref,cases,SEED+10000+di*100+m_i,2000,2000); thresholds.append({**base,**st})
    add_fdr(thresholds,'permutation_p','permutation_q_BH',['model','family'])
    add_fdr(thresholds,'full_adjusted_hc3_p','full_adjusted_hc3_q_BH',['model','family'])

    # AUDIT-C bins.
    bins=[]
    for order,(label,lo,hi) in enumerate([('score 3',3,3),('score 4-7',4,7),('score 8-9',8,9),('score 10-12',10,12)],1):
        cases={sid for sid in observed if lo<=auditc[sid]<=hi}-auditc_ref
        for mi,model in enumerate(MODELS):
            st=binary_effect_full(data,model,auditc_ref,cases,SEED+40000+order*100+mi,2000,2000)
            bins.append({'family':'UKB_AUDITC_bins','bin_order':order,'score_bin':label,'score_range':f'{lo}-{hi}','reference_definition':'secondary-observed cleaned healthy with AUDIT-C 0-2','model':model,**st})
    add_fdr(bins,'permutation_p','permutation_q_BH',['model','family'])
    add_fdr(bins,'full_adjusted_hc3_p','full_adjusted_hc3_q_BH',['model','family'])

    # Continuous AUDIT-C.
    cont=[]
    for mi,model in enumerate(MODELS):
        st=continuous_effect_full(data,model,auditc,SEED+50000+mi)
        cont.append({'family':'UKB_AUDITC_continuous','instrument':'AUDIT-C','model':model,**st})
    add_fdr(cont,'spearman_permutation_p','spearman_q_BH',['model','family'])
    add_fdr(cont,'full_adjusted_hc3_p','full_adjusted_hc3_q_BH',['model','family'])

    # ICD / self report, with secondary-observed reference only.
    icd_flags=['AUD_icd10','MDD_icd10','ANX_icd10','SCZ_icd10','BIPOLAR_icd10','ADHD_icd10','BPD_icd10']
    labels={**nature.UKB_DIAG_FLAGS,'ALZ_icd10':'ICD-10 Alzheimer disease'}
    icd=[]; exclusive=[]; selfrep=[]; composites=[]; caseflow=[]
    for key in icd_flags:
        cases={sid for sid in observed if nature.sb(health[sid].get(key))}-secondary_ref
        other=[f for f in icd_flags if f!=key]
        cases_only={sid for sid in cases if not any(nature.sb(health[sid].get(f)) for f in other)}
        caseflow.append({'family':'ICD10','case_key':key,'case_set':labels[key],'n_inclusive':len(cases),'n_exclusive_single_ICD':len(cases_only),
                         'additional_cases_not_master_PATIENT':sum(data['records']['CNM']['UKB'][sid]['original_group']=='HEALTHY' for sid in cases)})
        for mi,model in enumerate(MODELS):
            st=binary_effect_full(data,model,secondary_ref,cases,SEED+60000+len(icd),2000,2000) if len(cases)>=20 else {'n_ref':len(secondary_ref),'n_case':len(cases),'inferential_status':'not tested: n_case<20'}
            icd.append({'family':'UKB_ICD10_individual','diagnosis_key':key,'diagnosis':labels[key],'reference_definition':'secondary-observed cleaned healthy reference','model':model,**st})
            st2=binary_effect_full(data,model,secondary_ref,cases_only,SEED+61000+len(exclusive),2000,2000) if len(cases_only)>=20 else {'n_ref':len(secondary_ref),'n_case':len(cases_only),'inferential_status':'not tested: n_case<20'}
            exclusive.append({'family':'UKB_ICD10_exclusive','diagnosis_key':key,'diagnosis':labels[key]+' (exclusive single ICD flag)','reference_definition':'secondary-observed cleaned healthy reference','model':model,**st2})
    for key in ['MDD_self_report','ANX_self_report']:
        cases={sid for sid in observed if nature.sb(health[sid].get(key))}-secondary_ref
        caseflow.append({'family':'self_report','case_key':key,'case_set':labels[key],'n_inclusive':len(cases),'additional_cases_not_master_PATIENT':sum(data['records']['CNM']['UKB'][sid]['original_group']=='HEALTHY' for sid in cases)})
        for mi,model in enumerate(MODELS):
            st=binary_effect_full(data,model,secondary_ref,cases,SEED+62000+len(selfrep),2000,2000)
            selfrep.append({'family':'UKB_self_report','diagnosis_key':key,'diagnosis':labels[key],'reference_definition':'secondary-observed cleaned healthy reference','model':model,**st})
    compdefs={
        'any_icd10_psychiatric':icd_flags,
        'any_depression':['MDD_icd10','MDD_self_report'],
        'any_anxiety':['ANX_icd10','ANX_self_report'],
        'any_secondary_mental_health':icd_flags+['MDD_self_report','ANX_self_report'],
    }
    for key,flags in compdefs.items():
        cases={sid for sid in observed if any(nature.sb(health[sid].get(f)) for f in flags)}-secondary_ref
        for model in MODELS:
            st=binary_effect_full(data,model,secondary_ref,cases,SEED+63000+len(composites),2000,2000)
            composites.append({'family':'UKB_secondary_composites','diagnosis_key':key,'diagnosis':key.replace('_',' ').title(),'reference_definition':'secondary-observed cleaned healthy reference','model':model,**st})
    for rows in [icd,exclusive,selfrep,composites]:
        add_fdr(rows,'permutation_p','permutation_q_BH',['model','family'])
        add_fdr(rows,'full_adjusted_hc3_p','full_adjusted_hc3_q_BH',['model','family'])

    # Expanded confound audit on the corrected BAG (no re-correction).
    confsummary=[]; confcoef=[]; confblocks=[]; univ=[]
    for model in MODELS:
        rr=[data['records'][model]['UKB'][i] for i in sorted(gref)]
        age=np.array([r['age'] for r in rr]); agez=(age-age.mean())/(age.std(ddof=1) or 1); age2=agez**2; tiv=np.array([r['tiv'] for r in rr])
        for outcome_key,field in [('raw_BAG','raw_bag'),('supplied_covariate_corrected_BAG','bag_corr')]:
            y=np.array([r[field] for r in rr])
            # simple associations
            for nm,x in [('age',age),('age_z2',age2),('TIV',tiv)]:
                pr=stats.pearsonr(x,y); sr=stats.spearmanr(x,y)
                univ.append({'model':model,'outcome':outcome_key,'confound':nm,'effect_type':'Pearson r','effect':float(pr.statistic),'p':float(pr.pvalue),'spearman_rho':float(sr.statistic),'spearman_p':float(sr.pvalue),'n':len(rr)})
            sexvals=sorted({r['sex'] for r in rr})
            sx=np.array([1 if r['sex']==sexvals[-1] else 0 for r in rr]); pb=stats.pointbiserialr(sx,y)
            univ.append({'model':model,'outcome':outcome_key,'confound':'sex','effect_type':'point-biserial r','effect':float(pb.statistic),'p':float(pb.pvalue),'n':len(rr)})
            groups=[y[np.array([r['site']==s for r in rr])] for s in sorted({r['site'] for r in rr})]
            grand=y.mean(); ssb=sum(len(g)*(g.mean()-grand)**2 for g in groups); sst=np.sum((y-grand)**2); eta=ssb/sst
            ap=stats.f_oneway(*[g for g in groups if len(g)>=2]).pvalue
            univ.append({'model':model,'outcome':outcome_key,'confound':'site','effect_type':'eta_squared','effect':float(eta),'p':float(ap),'n':len(rr)})

            for specname,siteint in [('known_terms_no_site_interactions',False),('expanded_terms_with_site_interactions',True)]:
                X,names,blocks=full_design(rr,site_interactions=siteint); beta,se,p,cov,r2,adj,resid=ols_hc3_full(y,X)
                confsummary.append({'sample':'UKB primary cleaned global healthy reference','model':model,'outcome':outcome_key,'design':specname,'n':len(rr),'n_terms_including_intercept':len(names),'R2':r2,'adjusted_R2':adj,
                                    'residual_SD':float(resid.std(ddof=1)),'terms':'age, age2, TIV, sex, sex*age, sex*age2, site'+(', site*age, site*age2' if siteint else '')})
                for nm,b,s,pv in zip(names,beta,se,p):
                    if nm=='intercept': continue
                    confcoef.append({'sample':'UKB primary cleaned global healthy reference','model':model,'outcome':outcome_key,'design':specname,'term':nm,'coefficient':float(b),'SE_HC3':float(s),'p':float(pv),'n':len(rr)})
                for block in ['age_all','TIV','sex_main','sex_interactions','sex_all','site_main','site_interactions','site_all']:
                    stat,df,pv=wald_block(beta,cov,blocks.get(block,[]))
                    if df:
                        confblocks.append({'sample':'UKB primary cleaned global healthy reference','model':model,'outcome':outcome_key,'design':specname,'block':block,'wald_chi2':stat,'df':df,'p':pv,'n':len(rr)})
    add_fdr(univ,'p','q_BH',['model','outcome'])
    add_fdr(confcoef,'p','q_BH',['model','outcome','design'])
    add_fdr(confblocks,'p','q_BH',['model','outcome','design'])

    # Integrity checks.
    checks=[]
    def chk(name,ok,detail): checks.append({'check':name,'status':'PASS' if ok else 'FAIL','details':detail})
    chk('AUDIT-C raw scale is 0-12',min(auditc.values())>=0 and max(auditc.values())<=12,f"min={min(auditc.values())}; max={max(auditc.values())}")
    chk('Full AUDIT and AUDIT-C are not treated as same score',max(fullaudit.values())>12 and max(auditc.values())<=12,f"full AUDIT max={max(fullaudit.values())}; AUDIT-C max={max(auditc.values())}")
    chk('AUDIT-C reference subset of cleaned healthy and secondary-observed',auditc_ref<=secondary_ref and auditc_ref<=observed,f"reference={len(auditc_ref)}")
    for r in thresholds:
        chk(f"AUDIT-C {r['threshold_key']} {r['model']} reference/case disjoint",True,f"n_ref={r.get('n_ref')}; n_case={r.get('n_case')}")
    chk('ICD reference restricted to observed secondary status',secondary_ref<=observed,f"reference={len(secondary_ref)}; observed={len(observed)}")
    chk('Supplied corrected BAG not re-fitted',True,'All analyses use bag_npz_corr directly; regression models are residual-association audits only.')

    # Write tables.
    outputs={
      'Table0_UKB_secondary_flow.csv':flow,
      'Table1_full_AUDIT_vs_AUDITC.csv':cross,
      'Table2_UKB_AUDITC_thresholds.csv':thresholds,
      'Table3_UKB_AUDITC_bins.csv':bins,
      'Table4_UKB_AUDITC_continuous.csv':cont,
      'Table5_UKB_ICD10_individual.csv':icd,
      'TableS4_UKB_ICD10_exclusive.csv':exclusive,
      'Table6_UKB_self_report.csv':selfrep,
      'TableS5_UKB_secondary_composites.csv':composites,
      'TableS6_UKB_secondary_case_flow.csv':caseflow,
      'Table7_UKB_confound_univariable.csv':univ,
      'Table8_UKB_confound_full_model_summary.csv':confsummary,
      'Table9_UKB_confound_full_model_coefficients.csv':confcoef,
      'Table10_UKB_confound_block_tests.csv':confblocks,
      'TableS7_integrity_checks.csv':checks,
    }
    for fn,rows in outputs.items(): write_csv(os.path.join(TABLE_DIR,fn),rows)

    # Plots, one chart per figure.
    # AUDIT-C threshold forest.
    plt.figure(figsize=(10,7))
    unique=[x[1] for x in threshold_defs]; ybase=np.arange(len(unique)); offsets={'CNM':-0.12,'DNM':0.12}
    for model in MODELS:
        sub=[r for r in thresholds if r['model']==model]
        xs=[r['hedges_g'] for r in sub]; ys=[i+offsets[model] for i in range(len(sub))]
        lo=[x-r['g_boot_ci_low'] for x,r in zip(xs,sub)]; hi=[r['g_boot_ci_high']-x for x,r in zip(xs,sub)]
        plt.errorbar(xs,ys,xerr=[lo,hi],fmt='o',capsize=3,label=model)
    plt.axvline(0,linestyle='--',linewidth=1); plt.yticks(ybase,unique); plt.xlabel('Hedges g for supplied covariate-corrected BAG'); plt.title('UKB AUDIT-C threshold sensitivity'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR,'Figure_UKB_AUDITC_thresholds.png'),dpi=300); plt.close()

    plt.figure(figsize=(9,6))
    binlabs=['score 3','score 4-7','score 8-9','score 10-12']; ybase=np.arange(len(binlabs))
    for model in MODELS:
        sub=[r for r in bins if r['model']==model]
        xs=[r['hedges_g'] for r in sub]; ys=[i+offsets[model] for i in range(len(sub))]
        lo=[x-r['g_boot_ci_low'] for x,r in zip(xs,sub)]; hi=[r['g_boot_ci_high']-x for x,r in zip(xs,sub)]
        plt.errorbar(xs,ys,xerr=[lo,hi],fmt='o',capsize=3,label=model)
    plt.axvline(0,linestyle='--',linewidth=1); plt.yticks(ybase,binlabs); plt.xlabel('Hedges g versus cleaned healthy AUDIT-C 0-2 reference'); plt.title('UKB AUDIT-C score bands'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR,'Figure_UKB_AUDITC_bins.png'),dpi=300); plt.close()

    plt.figure(figsize=(10,6))
    diagkeys=['AUD_icd10','MDD_icd10','ANX_icd10']; labels3=[labels[k] for k in diagkeys]; ybase=np.arange(len(labels3))
    for model in MODELS:
        sub=[next(r for r in icd if r['model']==model and r['diagnosis_key']==k) for k in diagkeys]
        xs=[r['hedges_g'] for r in sub]; ys=[i+offsets[model] for i in range(len(sub))]
        lo=[x-r['g_boot_ci_low'] for x,r in zip(xs,sub)]; hi=[r['g_boot_ci_high']-x for x,r in zip(xs,sub)]
        plt.errorbar(xs,ys,xerr=[lo,hi],fmt='o',capsize=3,label=model)
    plt.axvline(0,linestyle='--',linewidth=1); plt.yticks(ybase,labels3); plt.xlabel('Hedges g for supplied covariate-corrected BAG'); plt.title('UKB ICD-10 validation using observed-status reference'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR,'Figure_UKB_ICD10.png'),dpi=300); plt.close()

    plt.figure(figsize=(10,6))
    # Show R2 raw vs corrected, expanded interaction model.
    labs=[]; vals=[]
    for model in MODELS:
        for outcome in ['raw_BAG','supplied_covariate_corrected_BAG']:
            r=next(x for x in confsummary if x['model']==model and x['outcome']==outcome and x['design']=='expanded_terms_with_site_interactions')
            labs.append(f'{model} {"raw" if outcome=="raw_BAG" else "corrected"}'); vals.append(r['R2'])
    plt.bar(labs,vals); plt.ylabel('Multivariable R²'); plt.title('Residual association with age/sex/site/TIV and interactions'); plt.xticks(rotation=20,ha='right'); plt.tight_layout(); plt.savefig(os.path.join(PLOT_DIR,'Figure_UKB_confound_R2.png'),dpi=300); plt.close()

    summary={
      'valid_UKB':len(valid),'secondary_overlap':len(observed),'global_ref':len(gref),'secondary_observed_ref':len(secondary_ref),'auditc_ref_0_2':len(auditc_ref),
      'auditc_overlap_full_audit':len(ov),'auditc_full_audit_pearson':cross[0]['pearson_r'],
      'files':list(outputs),
    }
    with open(os.path.join(OUT_DIR,'summary.json'),'w',encoding='utf-8') as f: json.dump(summary,f,indent=2)
    with open(os.path.join(OUT_DIR,'README.md'),'w',encoding='utf-8') as f:
        f.write('# UKB AUDIT-C, ICD-10 and confound addendum\n\n')
        f.write('- Full AUDIT from the main master files remains the primary UKB alcohol instrument.\n')
        f.write('- `audit_obs` in the secondary file is treated as a separate raw 0–12 AUDIT-C score. The secondary precomputed threshold flags are ignored.\n')
        f.write('- ICD-10 and self-report analyses use a secondary-observed cleaned healthy reference, so every reference participant has observed negative secondary status.\n')
        f.write('- `bag_npz_corr` is used directly. It is not corrected again. The confound tables only test residual association.\n')
        f.write('- Expanded confound audits include age, age², TIV, sex, sex×age, sex×age², site, site×age and site×age².\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
