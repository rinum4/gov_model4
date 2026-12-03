"""Static scientific figures: no smoothing, fitting, or model execution."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUTPUT=Path(__file__).resolve().parents[1]
OUT=OUTPUT.parents[2]/'data/rev519/architecture'
M='CAND_MARKET_LIKE';C='CAND_COORDINATED_LIKE'
COLOR={M:'#b35b2d',C:'#16718b'};LABEL={M:'Market configuration (A)',C:'Coordinated configuration (B)'}
REG=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18})
def finish(fig,name,source,scope):
    fig.tight_layout(rect=(0,0,.995,.93))
    name = {'F01_baseline_and_best':'S09','F02_matched_levels':'S10','F03_distributions':'S16','F04_own_control_quadrants':'S13','F05_energy_vs_investment':'S11','F06_score_decomposition':'S12'}[name]+'_EN'
    for ext in ['svg','png']: fig.savefig(OUTPUT/ext/f'{name}.{ext}',dpi=220,metadata={'Creator':'archived-only cross-regime audit'} if ext=='svg' else None)
    plt.close(fig);REG.append(dict(figure=name,source=source,scope=scope,interpolation='straight segments / empirical points; no smoothing'))
def diag(ax):
    lim=[min(ax.get_xlim()[0],ax.get_ylim()[0]),max(ax.get_xlim()[1],ax.get_ylim()[1])];ax.plot(lim,lim,color='.35',lw=.8,ls='--');ax.set_xlim(lim);ax.set_ylim(lim)

def main():
    base=pd.read_csv(OUT/'02_REGIME_BASELINE_LEVELS.csv');best=pd.read_csv(OUT/'data/TOP10_AND_MAXIMIN.csv')
    p=pd.read_csv(OUT/'08_SCENARIO_ROBUSTNESS.csv');p=p[p.h==.03125]
    fig,axes=plt.subplots(1,2,figsize=(13,5.3))
    for ax,ver in zip(axes,['V9/P0','V9.1']):
        for arch in [M,C]:
            b=base[(base.version==ver)&(base.arch==arch)&(base.h==.03125)].sort_values('tau')
            a=best[(best.version==ver)&(best.arch==arch)&(best.h==.03125)&(best['rank']==1)&(best.objective=='mean_U_n')].sort_values('tau')
            ax.plot(b.tau,b.mean_U_n,'o--',color=COLOR[arch],label=LABEL[arch]+': p000')
            ax.plot(a.tau,a.value,'s-',color=COLOR[arch],label=LABEL[arch]+': highest scenario mean')
        ax.set_title(ver+(' / OFF' if ver=='V9/P0' else ' / DISPLACEMENT'));ax.set_xlabel('Initial resource endowment τ (years)');ax.set_ylabel('Cumulative population index at T = 100');ax.legend(fontsize=8)
    fig.suptitle('Common W0 scale, mean across four fixed scenarios, 221 policies\nh = 1/32 year. The same policies maximize the mean at h/2.',fontsize=11)
    finish(fig,'F01_baseline_and_best','02_REGIME_BASELINE_LEVELS.csv; data/TOP10_AND_MAXIMIN.csv','T100, all five tau, mean4, h=1/32')
    pairs=pd.read_csv(OUT/'03_MATCHED_POLICY_LEVELS.csv');pairs=pairs[pairs.h==.03125]
    fig,axes=plt.subplots(2,5,figsize=(18,7.7))
    for i,ver in enumerate(['V9/P0','V9.1']):
        for j,tau in enumerate([25,50,100,200,400]):
            ax=axes[i,j];g=pairs[(pairs.version==ver)&(pairs.tau==tau)]
            assert len(g)==884 and not g.duplicated(['world','policy']).any()
            for world,w in g.groupby('world'): ax.scatter(w.U_n_M,w.U_n_C,s=7,alpha=.45,label=world)
            diag(ax);ax.set_title(f'{ver}, τ={tau}');ax.set_xlabel('Population index, configuration A');ax.set_ylabel('Population index, configuration B')
            if i==0 and j==0: ax.legend(fontsize=7)
    fig.suptitle('Matched population index levels for the same policy and scenario, T = 100 years, h = 1/32 year\nEach panel: 221 policies × 4 fixed scenarios = 884 pairs. Dashed line: equality.',fontsize=12)
    finish(fig,'F02_matched_levels','03_MATCHED_POLICY_LEVELS.csv','T100, all tau, each world, h=1/32, 221 unique policies')
    # The REV5.19 S16 renderer was unavailable. Check its plotted distributions
    # against the matched primary table used for the manuscript figure.
    primary=pd.read_csv(OUTPUT.parents[2]/'data/rev519/03_MATCHED_POLICY_LEVELS.csv')
    primary=primary[(primary.h==.03125)&(primary['T']==100)&(primary.tau==100)&primary.policy.ne('p000')]
    fig,axes=plt.subplots(2,2,figsize=(2996/220,1808/220))
    for i,ver in enumerate(['V9/P0','V9.1']):
        for j,metric in enumerate(['mean_U_n','mean_d_n']):
            ax=axes[i,j]
            for arch in [M,C]:
                g=p[(p.version==ver)&(p.arch==arch)&(p.tau==100)&(p.policy!='p000')];x=np.sort(g[metric])
                assert len(x)==220 and g.policy.nunique()==220
                column=('U_n' if j==0 else 'd_n')+('_M' if arch==M else '_C')
                means=primary[primary.version.eq(ver)].groupby('policy')[column].mean()
                np.testing.assert_allclose(g.set_index('policy')[metric].sort_index(),means.sort_index(),rtol=0,atol=1e-12)
                ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label='Configuration '+('A' if arch==M else 'B'),color='#b35b2d' if arch==M else '#1f77b4')
            ax.set_title(ver);ax.set_xlabel('Mean cumulative population index (index-years)' if j==0 else 'Mean population index gain over own p000 (index-years)');ax.set_ylabel('Share of policies at or below x');ax.legend(fontsize=8)
    fig.suptitle('Empirical distributions over a fixed policy grid\n220 nonzero policies, four-scenario means, T = 100 years, τ = 100 years, h = 1/32 year',fontsize=12)
    finish(fig,'F03_distributions','08_SCENARIO_ROBUSTNESS.csv','T100,tau100,h=1/32, mean4, 220 noncontrol policies')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i,ver in enumerate(['V9/P0','V9.1']):
        for j,tau in enumerate([100,400]):
            ax=axes[i,j]
            for arch in [M,C]:
                g=p[(p.version==ver)&(p.arch==arch)&(p.tau==tau)&(p.policy!='p000')]
                ax.scatter(g.mean_d_n,g.mean_d_e,s=12,alpha=.6,color=COLOR[arch],label=LABEL[arch])
            ax.axvline(0,c='.3',lw=.8);ax.axhline(0,c='.3',lw=.8);ax.set_title(f'{ver}, τ={tau}');ax.set_xlabel('Mean population index gain');ax.set_ylabel('Mean capital-owner index gain');ax.legend(fontsize=8)
    fig.suptitle('Investment gains relative to each configuration\'s baseline: T = 100 years, h = 1/32 year\n220 nonzero policies per configuration, four-scenario means. Upper-right quadrant: joint gains.',fontsize=11)
    finish(fig,'F04_own_control_quadrants','08_SCENARIO_ROBUSTNESS.csv','T100,tau100/400,h=1/32,mean4,220 noncontrol policies')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for j,arch in enumerate([M,C]):
        a=p[(p.version=='V9/P0')&(p.arch==arch)&(p.tau==100)]
        b=p[(p.version=='V9.1')&(p.arch==arch)&(p.tau==100)]
        g=a.merge(b,on='policy',suffixes=('_V9','_V91'))
        for i,metric in enumerate(['mean_U_n','mean_d_n']):
            ax=axes[i,j];ax.scatter(g[metric+'_V9'],g[metric+'_V91'],s=16,alpha=.65,color=COLOR[arch]);z=g[g.policy=='p000'];ax.scatter(z[metric+'_V9'],z[metric+'_V91'],marker='*',s=130,color='black',label='p000');diag(ax)
            ax.set_title(LABEL[arch]);ax.set_xlabel('V9: '+('index level' if i==0 else 'gain over V9 p000'));ax.set_ylabel('V9.1: '+('index level' if i==0 else 'gain over V9.1 p000'));ax.legend(fontsize=8)
    fig.suptitle('External energy displacement and investment gains\nT = 100 years, τ = 100 years, h = 1/32 year, four-scenario means, 221 policies. Dashed line: equality.',fontsize=11)
    finish(fig,'F05_energy_vs_investment','07_V91_SEPARATE_ESTIMANDS.csv; 08_SCENARIO_ROBUSTNESS.csv','T100,tau100,h=1/32,mean4,221 policies')
    c=pd.read_csv(OUT/'06_MECHANISM_CONTRASTS.csv');names=['n_consumption','n_food','n_trust','n_conflict','n_collapse_risk']
    fig,axes=plt.subplots(1,2,figsize=(13,5.8))
    for ax,policy in zip(axes,['p000','p052']):
        means=c[(c.tau==100)&(c.policy==policy)][[x+'_C_minus_M' for x in names]].mean()
        ax.bar(np.arange(5),means,color=['#16718b','#49967e','#8376a8','#b48a44','#ac6471']);ax.set_xticks(range(5),['Consumption','Food','Trust','Conflict','Risk'],rotation=20);ax.set_ylabel('Contribution to population index (B − A)');ax.set_title(policy+f'; sum = {means.sum():.4f}')
    fig.suptitle('Arithmetic decomposition of cumulative score differences\nV9/P0, T = 100 years, τ = 100 years, h = 1/32 year, four-scenario means, two selected policies.',fontsize=11)
    finish(fig,'F06_score_decomposition','06_MECHANISM_CONTRASTS.csv; source/saved_component_nodes.csv.gz','T100,tau100,h=1/32,mean4,two addressed policies, no grid inference')

if __name__=='__main__':
    main()
