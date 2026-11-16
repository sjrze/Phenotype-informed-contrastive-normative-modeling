#!/usr/bin/env python3
"""Figures 6-11 of the exploratory directional analysis, redrawn from its tables.
"""

from __future__ import annotations

import json
import shutil
import zipfile
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from PIL import Image, ImageDraw, ImageFont

OUT = Path(os.environ.get("CNM_DIRECTIONAL_DIR", "<CNM_DIRECTIONAL_DIR>")) / "exploratory"
FIG = OUT / 'figures'
PANELS = OUT / 'panels'
TAB = OUT / 'tables'
for folder in [FIG, PANELS, TAB]:
    folder.mkdir(parents=True, exist_ok=True)

STAGES = ['A_latent', 'B_latent']
MODEL = {'A_latent': 'CNM', 'B_latent': 'DNM'}
N_BOOT = 2000
N_PERM_GROUP = 5000
N_PERM_ANGLE = 2000
N_BOOT_ROBUST = 300
MIN_N = 20


def qlabel(q):
    return '<.001' if float(q) < .001 else f'{float(q):.3f}'


def stitch(paths, rows, cols, output, title):
    images = [Image.open(path).convert('RGB') for path in paths]
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    title_height = 80
    canvas = Image.new('RGB', (cols * width, rows * height + title_height), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        title_font = ImageFont.truetype('DejaVuSans.ttf', 30)
        panel_font = ImageFont.truetype('DejaVuSans-Bold.ttf', 27)
    except OSError:
        title_font = ImageFont.load_default()
        panel_font = ImageFont.load_default()
    box = draw.textbbox((0, 0), title, font=title_font)
    draw.text(((canvas.width - (box[2] - box[0])) / 2, 18), title, fill='black', font=title_font)
    for index, image in enumerate(images):
        x = (index % cols) * width
        y = title_height + (index // cols) * height
        canvas.paste(image, (x, y))
        draw.text((x + 14, y + 10), chr(65 + index), fill='black', font=panel_font)
    canvas.save(output, dpi=(300, 300))


def markdown_table(frame: pd.DataFrame, digits=3):
    if frame.empty:
        return 'None.'
    f = frame.copy()
    for column in f.columns:
        if pd.api.types.is_float_dtype(f[column]):
            f[column] = f[column].map(lambda x: '' if pd.isna(x) else f'{x:.{digits}f}')
    headers = list(f.columns)
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in f.astype(str).itertuples(index=False, name=None):
        lines.append('| ' + ' | '.join(value.replace('|', '/') for value in row) + ' |')
    return '\n'.join(lines)


group_df = pd.read_csv(TAB / 'Table_group_inference_full20D.csv')
angle_df = pd.read_csv(TAB / 'Table_group_pairwise_angles_full20D.csv')
composition_df = pd.read_csv(TAB / 'Table_overlap_additive_composition_angles.csv')
severity_df = pd.read_csv(TAB / 'Table_exclusive_severity_inference_full20D.csv')

# Figure 6: group inference forest using hlines (bootstrap norm interval can be shifted above observed norm).
panel_paths=[]
for stage in STAGES:
    data=group_df[(group_df['stage']==stage)&(group_df['included']==True)].copy()
    data['label']=data['cohort']+' — '+data['group']
    data=data.sort_values(['cohort','group'],ascending=[False,False]).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(9.4,8.2))
    for i,row in data.iterrows():
        ax.hlines(i,row['bootstrap_norm_ci_low'],row['bootstrap_norm_ci_high'],linewidth=1.4)
        ax.plot(row['direction_norm_20D'],i,marker='o')
        ax.text(row['bootstrap_norm_ci_high']+data['bootstrap_norm_ci_high'].max()*.015,i,
                f"q={qlabel(row['permutation_q_across_all_groups_per_model'])}, cos={row['bootstrap_cosine_median']:.2f}",
                va='center',fontsize=6.5)
    ax.set_yticks(range(len(data)),data['label'],fontsize=7)
    ax.set_xlabel('Full 20-PC centroid distance')
    ax.set_title(f'{MODEL[stage]} — mutually exclusive group inference')
    ax.set_xlim(0,data['bootstrap_norm_ci_high'].max()*1.58)
    fig.tight_layout()
    path=PANELS/f'group_forest_{MODEL[stage]}.png'
    fig.savefig(path,dpi=230,facecolor='white');plt.close(fig);panel_paths.append(path)
stitch(panel_paths,1,2,FIG/'Figure6_group_significance_and_stability.png','Full 20-PC significance and bootstrap stability of mutually exclusive groups')

# Figure 7: overlap composition angles.
if not composition_df.empty:
    panel_paths=[]
    for stage in STAGES:
        data=composition_df[composition_df['stage']==stage].copy()
        data['label']=data['cohort']+' — '+data['overlap_group']
        data=data.sort_values('observed_angle_to_additive_sum_degrees').reset_index(drop=True)
        fig,ax=plt.subplots(figsize=(9.2,6.8))
        for i,row in data.iterrows():
            ax.hlines(i,row['bootstrap_angle_ci_low'],row['bootstrap_angle_ci_high'],linewidth=1.4)
            ax.plot(row['observed_angle_to_additive_sum_degrees'],i,marker='o')
            ax.text(row['bootstrap_angle_ci_high']+3,i,f"ratio={row['norm_ratio_overlap_to_additive']:.2f}",va='center',fontsize=7)
        ax.set_yticks(range(len(data)),data['label'],fontsize=7)
        ax.set_xlabel('Angle to additive sum of exclusive component directions (degrees)')
        ax.set_title(f'{MODEL[stage]} — overlap composition')
        ax.set_xlim(0,min(180,data['bootstrap_angle_ci_high'].max()+20))
        fig.tight_layout()
        path=PANELS/f'composition_{MODEL[stage]}.png'
        fig.savefig(path,dpi=230,facecolor='white');plt.close(fig);panel_paths.append(path)
    stitch(panel_paths,1,2,FIG/'Figure7_overlap_composition_angles.png','Do overlap groups follow the additive sum of exclusive directions?')

# Figure 8: exclusive severity 2-D.
panel_paths=[]
markers={'PHQ-9':'o','BDI-II':'o','GAD-7':'s','STAI-S':'s','AUDIT':'^','AUDIT-C':'^'}
for stage in STAGES:
    for cohort in ['UKB','NAKO','FOR2107']:
        data=severity_df[(severity_df['stage']==stage)&(severity_df['cohort']==cohort)].copy()
        fig,ax=plt.subplots(figsize=(8.8,6.5));ax.axhline(0,linewidth=.8);ax.axvline(0,linewidth=.8)
        extent=[[0,0]];handles=[];instrument_colors={}
        for _,row in data.iterrows():
            endpoint=np.array([row['delta_PC1'],row['delta_PC2']],float)
            label=f"{row['instrument_label']} — {row['severity_bin']} (n={int(row['n_bin'])}, q={qlabel(row['permutation_q_within_model_cohort_instrument'])})"
            marker=markers[row['instrument_label']]
            if row['instrument_label'] not in instrument_colors:
                line=ax.plot([0,endpoint[0]],[0,endpoint[1]],marker=marker,linewidth=1.7,label=label)[0]
                instrument_colors[row['instrument_label']]=line.get_color()
            else:
                line=ax.plot([0,endpoint[0]],[0,endpoint[1]],marker=marker,linewidth=1.7,color=instrument_colors[row['instrument_label']],label=label)[0]
            ax.add_patch(Ellipse(endpoint,width=row['ellipse_width_95_PC1_PC2'],height=row['ellipse_height_95_PC1_PC2'],angle=row['ellipse_angle_degrees_PC1_PC2'],fill=False,linewidth=.8,edgecolor=line.get_color()))
            theta=np.linspace(0,2*np.pi,100)
            extent.extend(np.column_stack([endpoint[0]+.5*row['ellipse_width_95_PC1_PC2']*np.cos(theta),endpoint[1]+.5*row['ellipse_height_95_PC1_PC2']*np.sin(theta)]).tolist())
            handles.append(line)
        if len(data):
            vals=np.asarray(extent); xspan=max(vals[:,0].max()-vals[:,0].min(),.01); yspan=max(vals[:,1].max()-vals[:,1].min(),.01)
            ax.set_xlim(vals[:,0].min()-.15*xspan,vals[:,0].max()+.15*xspan);ax.set_ylim(vals[:,1].min()-.15*yspan,vals[:,1].max()+.15*yspan)
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('Principal component 1 score (healthy-reference SD)')
        ax.set_ylabel('Principal component 2 score (healthy-reference SD)')
        ax.set_title(f'{MODEL[stage]} — {cohort}')
        ax.legend(handles=handles,title='Exclusive severity bins',fontsize=6.0,title_fontsize=7.0,loc='center left',bbox_to_anchor=(1.01,.5))
        fig.subplots_adjust(left=.14,right=.67,bottom=.15,top=.90)
        path=PANELS/f'severity_2D_{MODEL[stage]}_{cohort}.png';fig.savefig(path,dpi=230,facecolor='white');plt.close(fig);panel_paths.append(path)
stitch(panel_paths,2,3,FIG/'Figure8_exclusive_severity_2D.png','Exclusive instrument severity-bin directions in frozen PCA space')

# Figure 9: exclusive severity 3-D.
def ellipsoid_surface(center,covariance):
    eigenvalues,eigenvectors=np.linalg.eigh(covariance+1e-12*np.eye(3));eigenvalues=np.clip(eigenvalues,0,None);radii=np.sqrt(eigenvalues*7.814727903)
    u=np.linspace(0,2*np.pi,24);v=np.linspace(0,np.pi,12)
    sphere=np.stack([np.outer(np.cos(u),np.sin(v)),np.outer(np.sin(u),np.sin(v)),np.outer(np.ones_like(u),np.cos(v))],axis=-1)
    t=sphere@np.diag(radii)@eigenvectors.T+center
    return t[...,0],t[...,1],t[...,2]

panel_paths=[]
for stage in STAGES:
    for cohort in ['UKB','NAKO','FOR2107']:
        data=severity_df[(severity_df['stage']==stage)&(severity_df['cohort']==cohort)].copy()
        fig=plt.figure(figsize=(8.5,6.4));ax=fig.add_subplot(111,projection='3d');extent=[[0,0,0]];handles=[];instrument_colors={}
        for _,row in data.iterrows():
            endpoint=np.array([row['delta_PC1'],row['delta_PC2'],row['delta_PC3']],float);label=f"{row['instrument_label']} — {row['severity_bin']}";marker=markers[row['instrument_label']]
            if row['instrument_label'] not in instrument_colors:
                line=ax.plot([0,endpoint[0]],[0,endpoint[1]],[0,endpoint[2]],marker=marker,linewidth=1.7,label=label)[0];instrument_colors[row['instrument_label']]=line.get_color()
            else:
                line=ax.plot([0,endpoint[0]],[0,endpoint[1]],[0,endpoint[2]],marker=marker,linewidth=1.7,color=instrument_colors[row['instrument_label']],label=label)[0]
            cov3=np.array([[row['cov3_11'],row['cov3_12'],row['cov3_13']],[row['cov3_12'],row['cov3_22'],row['cov3_23']],[row['cov3_13'],row['cov3_23'],row['cov3_33']]],float)
            x,y,z=ellipsoid_surface(endpoint,cov3);ax.plot_wireframe(x,y,z,rstride=4,cstride=4,linewidth=.25,alpha=.20,color=line.get_color())
            extent.extend([[np.nanmin(x),np.nanmin(y),np.nanmin(z)],[np.nanmax(x),np.nanmax(y),np.nanmax(z)]]);handles.append(line)
        if len(data):
            vals=np.asarray(extent);limits=[]
            for d in range(3):
                span=max(vals[:,d].max()-vals[:,d].min(),.01);limits.append((vals[:,d].min()-.15*span,vals[:,d].max()+.15*span))
            ax.set_xlim(*limits[0]);ax.set_ylim(*limits[1]);ax.set_zlim(*limits[2]);ax.set_box_aspect([b-a for a,b in limits])
        ax.view_init(elev=23,azim=-58);ax.set_xlabel('Principal component 1');ax.set_ylabel('Principal component 2');ax.set_zlabel('Principal component 3');ax.set_title(f'{MODEL[stage]} — {cohort}')
        ax.legend(handles=handles,title='Exclusive severity bins',fontsize=5.8,title_fontsize=6.8,loc='center left',bbox_to_anchor=(.98,.5));fig.subplots_adjust(left=.02,right=.70,bottom=.10,top=.90)
        path=PANELS/f'severity_3D_{MODEL[stage]}_{cohort}.png';fig.savefig(path,dpi=230,facecolor='white');plt.close(fig);panel_paths.append(path)
stitch(panel_paths,2,3,FIG/'Figure9_exclusive_severity_3D.png','Exclusive instrument severity-bin directions in three-dimensional PCA space')

# Figure 10: severity significance forest.
panel_paths=[]
for stage in STAGES:
    data=severity_df[severity_df['stage']==stage].copy();data['label']=data['cohort']+' — '+data['instrument_label']+' — '+data['severity_bin'];data=data.sort_values(['cohort','instrument_label','severity_bin'],ascending=[False,True,False]).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(9.8,9.4))
    for i,row in data.iterrows():
        ax.hlines(i,row['bootstrap_norm_ci_low'],row['bootstrap_norm_ci_high'],linewidth=1.3);ax.plot(row['direction_norm_20D'],i,marker='o')
        ax.text(row['bootstrap_norm_ci_high']+data['bootstrap_norm_ci_high'].max()*.012,i,
                f"q={qlabel(row['permutation_q_across_all_exclusive_severity_bins_per_model'])}, cos={row['bootstrap_cosine_median']:.2f}",va='center',fontsize=6.2)
    ax.set_yticks(range(len(data)),data['label'],fontsize=7);ax.set_xlabel('Full 20-PC centroid distance');ax.set_title(f'{MODEL[stage]} — exclusive severity-bin inference');ax.set_xlim(0,data['bootstrap_norm_ci_high'].max()*1.64);fig.tight_layout()
    path=PANELS/f'severity_forest_{MODEL[stage]}.png';fig.savefig(path,dpi=230,facecolor='white');plt.close(fig);panel_paths.append(path)
stitch(panel_paths,1,2,FIG/'Figure10_exclusive_severity_significance.png','Full 20-PC significance and stability of exclusive severity-bin directions')

# Figure 11: projection collapse.
panel_paths=[]
for stage in STAGES:
    data=angle_df[angle_df['stage']==stage].copy();data['label']=data['cohort']+' — '+data['group_1']+' vs '+data['group_2'];data=data.sort_values('angle_hidden_by_PC1_PC2',ascending=False).head(18).sort_values('angle_hidden_by_PC1_PC2').reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(10,8.2))
    for i,row in data.iterrows():
        ax.hlines(i,row['angle_PC1_PC2_degrees'],row['angle_full20D_degrees'],linewidth=1.2);ax.plot(row['angle_PC1_PC2_degrees'],i,marker='o',label='PC1-PC2 angle' if i==0 else None);ax.plot(row['angle_full20D_degrees'],i,marker='s',label='Full 20-PC angle' if i==0 else None)
    ax.set_yticks(range(len(data)),data['label'],fontsize=6.4);ax.set_xlabel('Angle (degrees)');ax.set_title(f'{MODEL[stage]} — largest PC1-PC2 projection collapses');ax.legend();fig.tight_layout()
    path=PANELS/f'projection_collapse_{MODEL[stage]}.png';fig.savefig(path,dpi=230,facecolor='white');plt.close(fig);panel_paths.append(path)
stitch(panel_paths,1,2,FIG/'Figure11_angle_projection_collapse.png','Direction differences hidden by the PC1-PC2 projection')
