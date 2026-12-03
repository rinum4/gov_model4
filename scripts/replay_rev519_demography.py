from pathlib import Path
import hashlib, json, re, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'_replay_rev519_demography'
OUT.mkdir(exist_ok=True)
E=ROOT/'sources/major_revision/evidence'
D=ROOT/'data/rev519/demography'
IP=E/'v9_1_ip02_full_displacement'
ARCH=['CAND_MARKET_LIKE','CAND_COORDINATED_LIKE']
KEY=['variant','mode','tau','world','policy','h']
AKEY=KEY+['arch']
H=1/32
sources=[]
def source(p,role,kind):
    if not any(x['path']==p.relative_to(ROOT).as_posix() for x in sources):
        with p.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
        sources.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha,bytes=p.stat().st_size,role=role,grain=kind))
    return p
def read(p,role,kind):
    x=pd.read_csv(source(p,role,kind),float_precision='round_trip')
    rec=next(row for row in sources if row['path']==p.relative_to(ROOT).as_posix())
    rec.update(rows=len(x),columns=';'.join(x.columns))
    for k in ('variant','tech','energy','arm','arch','h','tau','world','world_id','policy','t','year'):
        if k in x:
            vals=x[k].dropna()
            if len(vals): rec[k]=f'{vals.nunique()} distinct; {min(vals)}..{max(vals)}'
    return x
def write(n,x):
    pd.DataFrame(x).to_csv(OUT/f'{n}.csv',index=False)
def wide(x,cols):
    a,b=(x[x.arch.eq(k)].set_index(KEY)[cols] for k in ARCH)
    assert a.index.is_unique and b.index.is_unique
    z=a.add_suffix('_A').join(b.add_suffix('_B'),how='inner')
    for k in cols: z[k+'_B_minus_A']=z[k+'_B']-z[k+'_A']
    return z.reset_index()
cfg=read(ROOT/'config/archetypes.csv','frozen A/B parameters','parameters').set_index('archetype')
dempars=['b0','cb12','xi_b','d0','delta_f','fd12','delta_E','Ed12','delta_C','sK','eps','ww_cm','ww_f','ww_cr','cm0','food_pc0']
assert cfg.loc[ARCH,dempars].nunique().eq(1).all()
p=cfg.loc[ARCH[0]]
cross=read(ROOT/'data/rev519/architecture/03_MATCHED_POLICY_LEVELS.csv','prior independent endpoint contrasts','pair endpoints')
base=[]
annual=read(IP/'IP02_MECHANISM_TRAJECTORIES.csv','addressed annual Birth and Deaths','annual snapshots')
for arm in ('V0','DISPLACEMENT'):
    raw=read(IP/f'IP02_{arm}_H.csv','archived endpoint and left integrals','endpoint and integrals')
    keep=['index','arch','tau','world','policy','h','P0','P','R','Ph','U_pop','U_elit','integral_Y','integral_Eavail','integral_Eg','integral_Food','integral_Etech']
    x=raw[keep].copy().rename(columns={'P':'P100','R':'R100','Ph':'Ph100','U_pop':'Un','U_elit':'Ue'})
    x['variant']='P0' if arm=='V0' else 'V9.1'
    x['mode']='OFF' if arm=='V0' else arm
    base.append(x)
    a=annual[annual.energy.eq(arm)].merge(x,on=['index','h'],validate='m:1',suffixes=('','_end'))
    a['annual_source']='IP02'
    if arm=='V0': annual0=a
    else: annual1=a
ip=pd.concat(base,ignore_index=True)
ipairs=wide(ip,['P100','Un','Ue']).merge(cross,left_on=['tau','world','policy','h','mode'],right_on=['tau','world','policy','h','mode'],how='left',validate='1:1')
# Compare by normalized energy arm, independently of spelling in the earlier registry.
cross['check_mode']=np.where(cross['mode'].str.upper().eq('DISPLACEMENT'),'DISPLACEMENT','OFF')
for mode,x in ip.groupby('mode'):
    q=wide(x,['P100','Un','Ue']).merge(cross[cross.check_mode.eq(mode)],on=['tau','world','policy','h'],validate='1:1')
    assert len(q)==4420
    for a,b in [('P100','P'),('Un','U_n'),('Ue','U_e')]:
        np.testing.assert_allclose(q[a+'_B_minus_A'],q[b+'_C_minus_M'],atol=1e-10,rtol=0)
pf=read(E/'v9_pf_robustness/V9_PF_POLICY_LEVEL.csv','P0/P1/P2 structural grid','endpoint and integrals')
pf=pf[pf.tech.eq('base')].copy()
pf['policy']=[f'p{a*13+b:03}' for a,b in zip(np.rint(pf.private*40).astype(int),np.rint(pf.public*40).astype(int))]
pf['mode']='OFF'; pf['h']=H; pf['P0']=1.0
pf=pf.rename(columns={'end_P':'P100','end_R':'R100','end_Ph':'Ph100','W0_pop':'Un','W0_owners':'Ue','int_Y':'integral_Y','int_Eavail':'integral_Eavail','int_Eg':'integral_Eg','int_P':'PY'})
dp=read(D/'demography_world_policy_contrasts.csv','full structural demographic endpoints','endpoint and year 50').rename(columns={'policy_id':'policy','world_id':'world'})
dp['mode']='OFF'; dp['h']=H
idx=read(D/'score_flow_components.csv','weighted left-integrated index terms','integrated components').rename(columns={'policy_id':'policy','world_id':'world'})
idx['mode']='OFF';idx['h']=H
pop=idx[idx.group.eq('n')].pivot(index=AKEY,columns='component',values='integral').reset_index()
elite=idx[idx.group.eq('e')].groupby(AKEY).integral.sum().rename('Ue').reset_index()
pop['Un']=pop[['cm','food','trust','nonconflict','negative_risk']].sum(axis=1)
index=pop[AKEY+['Un']].merge(elite,on=AKEY,validate='1:1')
b1=dp[dp.variant.eq('B1')][AKEY+['P0','P50','P100']].merge(index[index.variant.eq('B1')],on=AKEY,validate='1:1')
cols=['P0','P100','R100','Ph100','Un','Ue','integral_Y','integral_Eavail','integral_Eg','PY']
runs=pd.concat([ip[ip.variant.eq('V9.1')],pf[pf.variant.eq('P0')][AKEY+[c for c in cols if c in pf]],pf[pf.variant.isin(['P1','P2'])][AKEY+cols],b1],ignore_index=True)
assert len(runs)==38896 and not runs.duplicated(AKEY).any()
assert np.allclose(dp.P0,1)
check=runs.merge(ip[ip.variant.eq('P0')],on=AKEY,suffixes=('','_ip'))
for k in ['P0','P100','Un','Ue']: np.testing.assert_allclose(check[k],check[k+'_ip'],atol=1e-9,rtol=0)
runs=runs.merge(dp[AKEY+['P50']],on=AKEY,how='left',suffixes=('','_dp'))
runs['P50']=runs.P50.fillna(runs.pop('P50_dp'))
runs['P_change']=runs.P100-runs.P0
runs['P_ratio']=runs.P100/runs.P0
runs['P100_below_initial']=runs.P_change.lt(0)
runs['Y_per_person_year']=runs.integral_Y/runs.PY
runs['fossil_per_person_year']=runs.integral_Eg/runs.PY
runs['Y_per_energy']=runs.integral_Y/runs.integral_Eavail
controls=runs[runs.policy.eq('p000')][[k for k in AKEY if k!='policy']+['Un','Ue']]
runs=runs.merge(controls,on=[k for k in AKEY if k!='policy'],suffixes=('','_control'),validate='m:1')
for k in ['Un','Ue']: runs['delta_'+k]=runs[k]-runs[k+'_control']
pairs=wide(runs,cols+['P50','delta_Un','delta_Ue','fossil_per_person_year','Y_per_person_year'])
assert len(pairs)==19448
x=pairs[pairs.tau.eq(400)&pairs['mode'].eq('OFF')]
assert len(x)==3536 and x.P100_B_minus_A.lt(0).all()
assert pairs.Un_B_minus_A.gt(0).all() and pairs.Ue_B_minus_A.lt(0).all()
write('05_DEMOGRAPHIC_ACCOUNTING_BY_RUN',runs)
write('06_MATCHED_DEMOGRAPHIC_CONTRASTS',pairs)
blocks=pairs.groupby(['variant','mode','tau']).agg(pairs=('policy','size'),B_lower_P=('P100_B_minus_A',lambda s:int(s.lt(0).sum())),B_below_P0=('P100_B',lambda s:int(s.lt(1).sum())),mean_delta_P=('P100_B_minus_A','mean'),mean_delta_Un=('Un_B_minus_A','mean'),B_lower_fossil_per_PY=('fossil_per_person_year_B_minus_A',lambda s:int(s.lt(0).sum())),fossil_per_PY_known=('fossil_per_person_year_B_minus_A','count')).reset_index()
write('07_DEMOGRAPHIC_SUMMARY_BY_BLOCK',blocks)
comp=wide(pop,['cm','food','trust','nonconflict','negative_risk','Un'])
comp['material_share']=(comp.cm_B_minus_A+comp.food_B_minus_A)/comp.Un_B_minus_A
write('13_INDEX_COMPONENT_ATTRIBUTION',comp)
c=comp[comp.variant.eq('P0')&comp.tau.eq(100)&comp.policy.eq('p000')]
share=(c.cm_B_minus_A+c.food_B_minus_A).sum()/c.Un_B_minus_A.sum()
assert round(100*share,1)==82.1

def summarize_node(x,dt):
    return x[:-1].sum(axis=0)*dt

node_rows=[]; standard=[]; trace=[]
files=sorted(D.glob('observe_*.npz'))
node_cache={}
for path in files:
    m=re.fullmatch(r'observe_(P[012]|B1)_(CAND_.+_LIKE)_(100|400)_([0-9.]+)',path.stem)
    if not m: continue
    variant,arch,tau,h=m.groups(); tau=int(tau);h=float(h)
    with np.load(source(path,'archived address observations','calculation nodes')) as z:
        pp=z['policies']; labels=list(z['labels']); arr=z['series']
    vals={k:arr[:,i] for i,k in enumerate(labels)}
    P=vals['P']; pk=vals['PK']; n=vals['wn']; e=vals['we']; nt=round(100/h)
    assert len(P)==nt+1 and (P>p.eps).all() and (pk>0).all()
    assert np.array_equal(vals['Un'][:-1]+h*n[:-1],vals['Un'][1:])
    assert np.array_equal(vals['Ue'][:-1]+h*e[:-1],vals['Ue'][1:])
    args={}
    if 'cm_numerator' in vals:
        cm=np.minimum(vals['cm_numerator']/P,1)
        b=p.b0/(1+np.minimum(np.maximum(cm,0)/p.cb12,1000)**p.xi_b)
        # With no active population floor, the archived consecutive states identify net flow.
        d=b[:-1]-np.diff(P,axis=0)/(h*P[:-1])
        args=dict(B_total=summarize_node(b*P,h),D_total=(d*P[:-1]).sum(axis=0)*h,
                  int_b=summarize_node(b,h),int_d=d.sum(axis=0)*h)
        node_cache[variant,arch,tau,h]=(pp,vals)
    for w in range(4):
        for j,k in enumerate(pp):
            row=dict(variant=variant,mode='OFF',arch=arch,tau=tau,h=h,world=f'world-{w:03}',policy=f'p{k:03}',basis='solver nodes',P0=P[0,w,j],P100=P[-1,w,j],Un=vals['Un'][-1,w,j],Ue=vals['Ue'][-1,w,j])
            q=P[:,w,j]; py=h*q[:-1].sum()
            row.update({f'P{t}':q[round(t/h)] for t in (25,50,75)})
            row.update(P_min=q.min(),P_max=q.max(),peak_t=q.argmax()*h,PY=py,
                Un_PW=h*np.dot(n[:-1,w,j],q[:-1]/q[0]),Ue_PW=h*np.dot(e[:-1,w,j],pk[:-1,w,j]/pk[0,w,j]),
                mean_n=q[:-1]@n[:-1,w,j]*h/py,mean_time_n=row['Un']/100,
                fossil=summarize_node(vals['resource_use'][:,w,j],h),R100=vals['R'][-1,w,j])
            row.update({key:v[w,j] for key,v in args.items()})
            if args:
                row['rate_log_check']=np.log(q[-1]/q[0])-np.log1p(np.diff(q)/q[:-1]).sum()
                row['balance_error']=q[-1]-q[0]-row['B_total']+row['D_total']
            node_rows.append(row)
node=pd.DataFrame(node_rows)
for (v,a,t,h),(pp,av) in node_cache.items():
    if a!=ARCH[0] or (v,ARCH[1],t,h) not in node_cache: continue
    qq,bv=node_cache[v,ARCH[1],t,h]
    for k in sorted(set(pp)&set(qq)):
        ai=list(pp).index(k);bi=list(qq).index(k)
        P=[av['P'][:-1,:,ai],bv['P'][:-1,:,bi]]
        def material(obs,i,ref):
            cm=np.minimum(obs['cm_numerator'][:-1,:,i]/ref,1)/p.cm0
            food=obs['food_net'][:-1,:,i]/ref/p.food_pc0
            risk=0.4*0.5/(food+0.5)
            return p.ww_cm*cm+p.ww_f*food-p.ww_cr*risk
        original=[material(av,ai,P[0]),material(bv,bi,P[1])]
        for refname,ref in [('P0',np.broadcast_to(P[0][0],P[0].shape)),('P_A',P[0]),('P_B',P[1])]:
            changes=[h*(material(av,ai,ref)-original[0]).sum(axis=0),h*(material(bv,bi,ref)-original[1]).sum(axis=0)]
            for w in range(4):
                delta=bv['Un'][-1,w,bi]-av['Un'][-1,w,ai]
                adjustment=changes[1][w]-changes[0][w]
                standard.append(dict(variant=v,mode='OFF',tau=t,h=h,world=f'world-{w:03}',policy=f'p{k:03}',reference=refname,original_gap=delta,standardized_gap=delta+adjustment,denominator_share=-adjustment/delta))
std=pd.DataFrame(standard)
write('12_DENOMINATOR_STANDARDIZATION',std)
wp=wide(node,['Un','Un_PW','Ue','Ue_PW','mean_time_n','mean_n'])
write('11_DEMOGRAPHIC_WEIGHTED_INDICES',wp)
prior=read(D/'D1_alternative_score_by_world.csv','independent historical weighted index export','integrated indices').rename(columns={'archetype':'arch','policy_id':'policy','world_id':'world'})
prior['mode']='OFF'
par=node.merge(prior,on=AKEY,validate='1:1')
for k,v in [('Un_PW','alternative_Un'),('Ue_PW','alternative_Ue')]:
    np.testing.assert_allclose(par[k],par[v],atol=1e-9,rtol=0)
ps=read(E/'v9_physical_services_ps05_demographic_regimes/PS05_V9_ANNUAL.csv','annual V9 archive controls','annual snapshots')
ps['mode']='OFF'; ps['variant']='P0'; ps['annual_source']='PS05'
aal=pd.concat([annual0,annual1,ps],ignore_index=True)
aal=aal.drop_duplicates(AKEY+['t'],keep='first')
annual_stats=[]
for key,g in aal.groupby(AKEY):
    g=g.sort_values('t'); h=g.h.iloc[0]; t=g.t.to_numpy()
    if not np.array_equal(t,np.arange(101)): continue
    P=g.P.to_numpy(); b=g.Birth.to_numpy()/P; d=g.Deaths.to_numpy()/P
    base=np.full(len(P),p.d0)
    food=p.d0*p.delta_f*p.fd12/(g.food_pc.to_numpy()+p.fd12)
    energy=p.d0*p.delta_E*p.Ed12/(g.Ehouse.to_numpy()+p.Ed12)
    conflict=p.d0*p.delta_C*g.Ceff.to_numpy()
    np.testing.assert_allclose(d,base+food+energy+conflict,atol=1e-12,rtol=0)
    row=dict(zip(AKEY,key))|dict(basis='annual left approximation',annual_source=g.annual_source.iloc[0],P0=P[0],P100=P[-1],
        P_min=P.min(),P_max=P.max(),peak_t=t[P.argmax()],PY=P[:-1].sum(),B_total=g.Birth.iloc[:-1].sum(),D_total=g.Deaths.iloc[:-1].sum(),int_b=b[:-1].sum(),int_d=d[:-1].sum())
    row.update({f'P{y}':P[y] for y in (25,50,75)})
    for tag,x in [('base',base),('food',food),('energy',energy),('conflict',conflict)]:
        row.update({'D_'+tag:(P*x)[:-1].sum(),'int_d_'+tag:x[:-1].sum()})
    for tag in ['Y','Eavail','Ehouse','Eag','Food','food_pc','Etech','ResourceUse']:
        if tag in g and g[tag].notna().all(): row['ann_'+tag]=g[tag].iloc[:-1].sum()
    for tag in ['Y','Eavail','Ehouse','Food']:
        row['ann_pc_'+tag]=(g[tag].to_numpy()/P)[:-1].sum()
    deficit=(p.eP*P+p.eY*g.Y.to_numpy())>g.Enet.to_numpy() if g.Enet.notna().all() else None
    if deficit is not None: row['ann_energy_shortage_years']=int(deficit[:-1].sum())
    row['annual_balance_discretization']=P[-1]-P[0]-row['B_total']+row['D_total']
    row['B_rate_PY']=row['B_total']/row['PY']; row['D_rate_PY']=row['D_total']/row['PY']
    annual_stats.append(row)
    trace.extend([dict(zip(AKEY,key))|dict(t=t[i],P=P[i],b=b[i],d=d[i],food=food[i],energy=energy[i],conflict=conflict[i],R=g.R.iloc[i],energy_pc=g.Eavail.iloc[i]/P[i],food_pc=g.food_pc.iloc[i]) for i in range(len(t))])
ast=pd.DataFrame(annual_stats)
node['B_rate_PY']=node.B_total/node.PY; node['D_rate_PY']=node.D_total/node.PY
write('05_DEMOGRAPHIC_ACCOUNTING_BY_RUN',pd.concat([runs.assign(basis='historical endpoints and archived integrals'),node,ast]))
mc=[]
for f in (node.dropna(subset=['int_b','int_d']),ast):
    cols2=['P0','P100','PY','B_total','D_total','int_b','int_d','B_rate_PY','D_rate_PY']
    if f is ast: cols2+=['D_'+k for k in ['base','food','energy','conflict']]+['int_d_'+k for k in ['base','food','energy','conflict']]
    w=wide(f,cols2)
    w['basis']=f.basis.iloc[0]
    w['closure_gap']=w.P100_B_minus_A-w.P0_B_minus_A-w.B_total_B_minus_A+w.D_total_B_minus_A
    w['mechanism']='Not applicable'
    mask=w.P100_B_minus_A.lt(0)
    db=w.int_b_B_minus_A; dd=w.int_d_B_minus_A
    w.loc[mask,'mechanism']='D5'
    w.loc[mask&(db< -1e-9)&(dd<=0),'mechanism']='D1'
    w.loc[mask&(db< -1e-9)&(dd< -1e-9)&(db<dd),'mechanism']='D4 (D1)'
    w.loc[mask&(db>=0)&(dd>1e-9),'mechanism']='D2'
    w.loc[mask&(db< -1e-9)&(dd>1e-9),'mechanism']='D3'
    mc.append(w)
mech=pd.concat(mc,ignore_index=True)
write('08_DEMOGRAPHIC_MECHANISM_CLASSIFICATION',mech)
write('06_MATCHED_DEMOGRAPHIC_CONTRASTS',pairs.merge(mc[0],on=KEY,how='left',suffixes=('','_nodes'),validate='1:1'))
write('09_MORTALITY_COMPONENT_ATTRIBUTION',mc[1])
write('10_RESOURCE_BURDEN_AND_PRODUCTIVITY',pd.concat([runs.assign(basis='historical integrals'),node.assign(fossil_per_person_year=node.fossil/node.PY),ast]))
tr=pd.DataFrame(trace)
write('annual_trace',tr)
print('MECHANISMS',mech.groupby(['basis','tau','mechanism']).size().to_string())
print('WEIGHTED',len(wp),(wp.Un_PW_B_minus_A>0).sum(),'DENOM',len(std),std.groupby('reference').denominator_share.agg(['min','median','max']).to_string())
print('QB',len(par),len(node),len(ast), 'markers',len(x), 'share',share, 'range',comp.material_share.agg(['min','median','max']).to_dict())

write('00_EVIDENCE_INVENTORY',sources)
write('01_DATA_COVERAGE_MATRIX',[
 dict(metric='P100 and W0',pairs=len(pairs),basis='historical endpoints',scope='all requested cells, main step'),
 dict(metric='P and W0 alternate weights',pairs=len(wp),basis='solver nodes',scope='addressed structural pairs'),
 dict(metric='int_b, int_d, Birth and Deaths',pairs=len(mc[0]),basis='solver nodes',scope='addresses with population and consumption numerator'),
 dict(metric='int_b, int_d, Birth and Deaths, mortality components',pairs=len(mc[1]),basis='annual left approximation',scope='addressed IP02 and PS05 pairs'),
 dict(metric='denominator standardization',pairs=len(std)//3,basis='solver nodes',scope='addresses with consumption numerator and net food'),
 dict(metric='index components',pairs=len(comp),basis='historical node integrals',scope='P0/P1/P2/B1, tau 100 and 400'),
 dict(metric='fossil per person-year',pairs=pairs.fossil_per_person_year_B_minus_A.count(),basis='archived node integrals',scope='P0/P1/P2'),
])
q=mc[1].merge(mc[1][mc[1].h.eq(H/2)],on=[k for k in KEY if k!='h'],suffixes=('','_half'))
q=q[q.h.eq(H)]
control_key=[k for k in AKEY if k!='policy']
weighted=node.merge(node[node.policy.eq('p000')][control_key+['Un_PW']],on=control_key,validate='m:1',suffixes=('','_control'))
wt=wide(weighted.assign(weighted_delta=weighted.Un_PW-weighted.Un_PW_control),['weighted_delta'])
assert node[node.policy.eq('p000')].shape[0]==node.groupby([k for k in AKEY if k!='policy']).ngroups
wp=wp.merge(wt,on=KEY,validate='1:1')
wp['canonical_delta_gap']=wp.merge(pairs[KEY+['delta_Un_B_minus_A']],on=KEY,how='left')['delta_Un_B_minus_A']
write('11_DEMOGRAPHIC_WEIGHTED_INDICES',wp)
foss=pairs[pairs.P100_B_minus_A.lt(0)&pairs.fossil_per_person_year_B_minus_A.notna()]
f400=foss[foss.tau.eq(400)]
facts=dict(endpoint_pairs=len(pairs),structural_400_pairs=3536,structural_400_below_initial=int(pairs[(pairs.tau==400)&(pairs['mode']=='OFF')].P100_B.lt(1).sum()),
 node_runs=len(node),annual_runs=len(ast),node_mechanisms={k:int(v) for k,v in mc[0].mechanism.value_counts().items()},
 annual_mechanisms={k:int(v) for k,v in mc[1].mechanism.value_counts().items()},
 annual_main_half_pairs=len(q),annual_main_half_mechanism_changes=int(q.mechanism.ne(q.mechanism_half).sum()),
 node_balance_max_abs=float(node.balance_error.abs().max()),node_log_max_abs=float(node.rate_log_check.abs().max()),
 annual_quadrature_balance_max_abs=float(ast.annual_balance_discretization.abs().max()),
 weighted_pairs=len(wp),weighted_b_higher=int(wp.Un_PW_B_minus_A.gt(0).sum()),weighted_b_higher_smaller_investment_gap=int(wp.weighted_delta_B_minus_A.lt(0).sum()),
 comparable_weighted_delta_main=int(wp.canonical_delta_gap.notna().sum()),
 D1_recovered_runs=len(par),standardized_pairs=len(std)//3,standardized_b_higher=int(std.standardized_gap.gt(0).sum()),
 denominator_share_ranges={k:list(g.denominator_share.agg(['min','median','max'])) for k,g in std.groupby('reference')},
 material_control_share=share,material_share_range=list(comp.material_share.agg(['min','median','max'])),material_pairs=len(comp),
 smaller_B_fossil_per_PY_comparable=len(foss),smaller_B_fossil_per_PY_lower=int(foss.fossil_per_person_year_B_minus_A.lt(0).sum()),
 smaller_B_400_fossil_per_PY_comparable=len(f400),smaller_B_400_fossil_per_PY_lower=int(f400.fossil_per_person_year_B_minus_A.lt(0).sum()),
 new_integrations=0)
(OUT/'14_NUMERICAL_VALIDATION.json').write_text(json.dumps(facts,indent=2),encoding='utf-8')
(OUT/'source_manifest.json').write_text(json.dumps(sources,indent=2,ensure_ascii=False),encoding='utf-8')

figdir=OUT/'figures'; figdir.mkdir(exist_ok=True)
example=tr[(tr.variant=='P0')&(tr.tau==400)&(tr.h==H)&(tr.policy=='p000')&(tr.world=='world-000')]
assert set(example.arch)==set(ARCH)
mt=mc[0][mc[0].mechanism.ne('Not applicable')]
for lang in ('RU','EN'):
    def L(ru,en):return ru if lang=='RU' else en
    def fig(code,title,xlabel,ylabel,draw):
        f,ax=plt.subplots(figsize=(7.4,4.2),layout='constrained')
        draw(ax)
        ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
        ax.grid(alpha=.18)
        for ext in ('png','svg'): f.savefig(figdir/f'{code}_{lang}.{ext}',dpi=320)
        plt.close(f)
    ex=L('P0 · 400 лет · контроль · сценарий 000 · годовые снимки','P0 · 400 years · control · scenario 000 · annual snapshots')
    def lines(ax,fields):
        for name,g in example.groupby('arch'):
            for j,(k,lab) in enumerate(fields):
                ax.plot(g.t,g[k],ls=['-','--',':'][j],label=('A' if name==ARCH[0] else 'B')+' '+lab)
        ax.legend(fontsize=8)
    time=L('Время, лет','Time, years')
    fig('F01',ex,time,L('Численность населения','Population'),lambda ax:lines(ax,[('P','')]))
    fig('F02',ex,time,L('Интенсивность, 1/год','Rate, 1/year'),lambda ax:lines(ax,[('b',L('рождения','births')),('d',L('смерти','deaths'))]))
    fig('F03',ex,time,L('Добавка к смертности, 1/год','Mortality increment, 1/year'),lambda ax:lines(ax,[('food',L('продовольствие','food')),('energy',L('энергия','energy')),('conflict',L('конфликт','conflict'))]))
    def demo(ax):
        g=mt[mt.tau==400]
        ax.scatter(g.B_total_B_minus_A,-g.D_total_B_minus_A,s=15)
        xx=np.linspace(g.B_total_B_minus_A.min(),g.B_total_B_minus_A.max(),100)
        ax.plot(xx,-xx,ls=':',color='gray')
    fig('F04',L('Вклады в разность населения B − A · адресные узлы, 400 лет','Contributions to population gap B − A · addressed nodes, 400 years'),L('Разность рождений','Birth difference'),L('Разность смертей с обратным знаком','Negative death difference'),demo)
    fig('F05',L('Конечная численность и накопленный индекс · 19 448 пар','Terminal population and cumulative index · 19,448 pairs'),'Δ P(100), B − A','Δ W₀, B − A',lambda ax:ax.scatter(pairs.P100_B_minus_A,pairs.Un_B_minus_A,s=3,alpha=.2))
    fig('F06',L('Ресурсная нагрузка · P0/P1/P2','Fossil resource burden · P0/P1/P2'),'Δ P(100), B − A',L('Δ извлечения на человеко-год','Δ extraction per person-year'),lambda ax:ax.scatter(pairs.P100_B_minus_A,pairs.fossil_per_person_year_B_minus_A,s=3,alpha=.2))
    def provisioning(ax):
        lines(ax,[('energy_pc',L('энергия','energy'))])
        other=ax.twinx()
        lines(other,[('food_pc',L('продовольствие','food'))])
        other.legend(loc='upper right',fontsize=8)
        ax.legend(loc='lower left',fontsize=8)
        other.set_ylabel(L('Продовольствие на душу','Food per person'))
    fig('F07',ex,time,L('Доступная энергия на душу','Available energy per person'),provisioning)
    fig('F08',L('Взвешивание по населению · адресные пары','Population weighting · addressed pairs'),'Δ W₀, B − A','Δ Wₚw, B − A',lambda ax:ax.scatter(wp.Un_B_minus_A,wp.Un_PW_B_minus_A,s=16))
    def classification(ax):
        for j,g in enumerate([mc[0],mc[1]]):
            counts=g[g.mechanism.eq('D4 (D1)')].groupby('tau').size()
            ax.bar(counts.index+5*j,counts,width=5,label=[L('Расчётные узлы','Solver nodes'),L('Годовое приближение','Annual approximation')][j])
        ax.legend()
    fig('F09',L('D4 (подтип D1) среди классифицированных пар с меньшим населением B','D4 (D1 subtype) among classified pairs with lower population in B'),L('Исходная обеспеченность, лет','Initial endowment, years'),L('Пары','Pairs'),classification)
    fig('F10',L('Доля исходного разрыва, связанная со знаменателями','Share of the original gap associated with denominators'),L('Общий знаменатель','Common denominator'),L('Доля разрыва','Share of gap'),lambda ax:ax.boxplot([std[std.reference.eq(k)].denominator_share for k in ['P0','P_A','P_B']],tick_labels=['P(0)','P(A)','P(B)']))
    def components(ax):
        cols=['cm','food','trust','nonconflict','negative_risk']
        tab=comp.groupby(['variant','tau'])[[k+'_B_minus_A' for k in cols]].mean()
        tab.columns=[L('Потребление','Consumption'),L('Продовольствие','Food'),L('Доверие','Trust'),L('Отсутствие конфликта','Absence of conflict'),L('Риск','Risk')]
        tab.index=[f'{v}/{t}' for v,t in tab.index]
        tab.plot.bar(ax=ax,stacked=True,rot=0)
        ax.legend(fontsize=7)
    fig('F11',L('Среднее разложение разности индекса B − A','Mean decomposition of index gap B − A'),L('Форма / обеспеченность','Form / endowment'),L('Индекс·год','Index·year'),components)

# Symmetric midpoint decomposition of each flow: exposure plus intensity.
decomp=[]
def midpoint(key,basis,PA,PB,bA,bB,dA,dB,dt):
    row=dict(zip(KEY,key))|dict(basis=basis)
    for tag,a,b in [('birth',bA,bB),('death',dA,dB)]:
        row[tag+'_intensity']=dt*np.dot((PA+PB)/2,b-a)
        row[tag+'_exposure']=dt*np.dot((a+b)/2,PB-PA)
        np.testing.assert_allclose(row[tag+'_intensity']+row[tag+'_exposure'],dt*np.sum(PB*b-PA*a),atol=1e-12,rtol=0)
    row['nodes_higher_mortality_B']=int(np.sum(dB>dA))
    row['max_mortality_B_minus_A']=float(np.max(dB-dA))
    decomp.append(row)
for (v,a,t,h),(pp,av) in node_cache.items():
    if a!=ARCH[0] or (v,ARCH[1],t,h) not in node_cache:
        continue
    qq,bv=node_cache[v,ARCH[1],t,h]
    for k in sorted(set(pp)&set(qq)):
        for w in range(4):
            obs=[]
            for values,j in [(av,list(pp).index(k)),(bv,list(qq).index(k))]:
                P=values['P'][:,w,j]
                cm=np.minimum(values['cm_numerator'][:-1,w,j]/P[:-1],1)
                b=p.b0/(1+np.minimum(np.maximum(cm,0)/p.cb12,1000)**p.xi_b)
                obs.append((P[:-1],b,b-np.diff(P)/(h*P[:-1])))
            (PA,bA,dA),(PB,bB,dB)=obs
            midpoint((v,'OFF',t,f'world-{w:03}',f'p{k:03}',h),'solver nodes',PA,PB,bA,bB,dA,dB,h)
for key,g in tr.groupby(KEY):
    a,b=(g[g.arch.eq(k)].sort_values('t').iloc[:-1] for k in ARCH)
    if len(a)==len(b)==100:
        midpoint(key,'annual left approximation',a.P.to_numpy(),b.P.to_numpy(),a.b.to_numpy(),b.b.to_numpy(),a.d.to_numpy(),b.d.to_numpy(),1)
write('flow_intensity_exposure_decomposition',decomp)

