from run import *
from importlib import import_module
keys=['energy','arch','tau','world']
w=['U_pop','U_elit']
def contrasts(x):
    x=x.copy()
    base=x[x.policy.eq('p000')].set_index(keys)
    x['control_index']=x.set_index(keys).index.map(base['index'])
    for k in w+['P','Food','food_pc','Eavail','R','Ph','available_integral','fossil_integral']:
        x['delta_'+k]=x[k]-x.set_index(keys).index.map(base[k])
    x['delta_energy_pc']=x.Eavail/x.P-x.set_index(keys).index.map(base.Eavail/base.P)
    x['attrition']=(x.delta_P<0)&(((x.delta_food_pc>0)&(x.delta_Food<=0))|((x.delta_energy_pc>0)&(x.delta_Eavail<=0)))
    x['conflict_energy_gain']=(x.delta_U_pop*x.delta_U_elit<0)&(x.delta_available_integral>0)
    x['joint_world']=(x[['delta_'+k for k in w]]>0).all(axis=1)
    return x

def surfaces(x):
    gkeys=['energy','arch','tau','policy','private','public']
    group=x.groupby(gkeys,sort=True)
    y=group[w+['delta_'+k for k in w]].mean().join(group.joint_world.sum().rename('world_wins'))
    for k in w:
        y['min_delta_'+k]=group['delta_'+k].min()
    y['mean_joint']=(y[['delta_'+k for k in w]]>0).all(axis=1)
    y['all_joint']=y.world_wins.eq(4)
    assert group.size().eq(4).all()
    rows=[]
    for _,z in y.reset_index().groupby(gkeys[:3]):
        a=z[w].to_numpy()
        d=a[:,None,:]-a[None,:,:]
        dom=(d>=0).all(axis=2)&(d>0).any(axis=2)
        if np.any(dom.diagonal()):raise AssertionError()
        off=~np.eye(len(a),dtype=bool)
        z['pareto']=~dom.any(axis=0)
        z['dominator_count']=dom.sum(axis=0)
        z['dominance_margin']=np.where(off,d.min(axis=2),-np.inf).max(axis=0)
        z['nearest_frontier_policy_distance']=np.sqrt(((z[['private','public']].to_numpy()[:,None]-z.loc[z.pareto,['private','public']].to_numpy())**2).sum(axis=2)).min(axis=1)
        rows.append(z)
    return pd.concat(rows,ignore_index=True)
def read(tag):
    return contrasts(pd.concat([pd.read_csv(o/f'IP02_{arm}_{tag}.csv') for arm in ['V0','DISPLACEMENT']],ignore_index=True))
x=read('H'); y=read('H2')
a=surfaces(x); b=surfaces(y)
# Compare originally published V0 frontier, keyed by original cell.
old=pd.read_csv(e/'v8_2_r_pareto/cells.csv').query("dt==.03125 and world=='mean'")
old=old.rename(columns={'archetype':'arch','theta_private':'private','s_public':'public'})
m=a.query("energy=='V0'").merge(old,on=['arch','tau','private','public'],suffixes=('','_archive'),validate='one_to_one')
assert len(m)==2210 and m.pareto.eq(m.pareto_archive).all()
for k,v in zip(w,['w0_population','w0_owners']): assert max(abs(m[k]-m[v]))<1e-9
k=['energy','arch','tau','policy']
num=a.merge(b,on=k,suffixes=('_h','_half'),validate='one_to_one')
for col in ['pareto','mean_joint','all_joint']:
    num[col+'_flip']=num[col+'_h']!=num[col+'_half']
d=x.merge(y,on=['energy','index'],suffixes=('_h','_half'),validate='one_to_one')
for field in w:
    d[field+'_flip']=np.sign(d['delta_'+field+'_h'])!=np.sign(d['delta_'+field+'_half'])
flipcols=['pareto_flip','mean_joint_flip','all_joint_flip']
bad=set(map(tuple,num.loc[num[flipcols].any(axis=1),['arch','tau']].to_numpy()))
bad |=set(map(tuple,d.loc[d[[k+'_flip' for k in w]].any(axis=1),['arch_h','tau_h']].to_numpy()))
print('H/4 blocks:',sorted(bad),flush=True)
if bad:
    quarter=[]
    for arm in ['V0','DISPLACEMENT']:
        path=o/f'IP02_{arm}_H4.csv'
        ids=[i for (arch,tau,_),v in blocks.items() if (arch,tau) in bad for i in v]
        if path.exists():
            r=pd.read_csv(path);assert set(r['index'])==set(ids)
        else:
            r=panel(ids,h/4,arm);r.to_csv(path,index=False)
        quarter.append(r)
    q=contrasts(pd.concat(quarter,ignore_index=True))
    c=surfaces(q)
    num=num.merge(c[k+['pareto','mean_joint','all_joint']+w].rename(columns={j:j+'_quarter' for j in ['pareto','mean_joint','all_joint']+w}),on=k,how='left')
    d=d.merge(q[['energy','index']+['delta_'+j for j in w]].rename(columns={'delta_'+j:'delta_'+j+'_quarter' for j in w}),on=['energy','index'],how='left')
num['borderline']=(num[['min_delta_U_pop_h','min_delta_U_elit_h','delta_U_pop_h','delta_U_elit_h','dominance_margin_h']].abs()<=eps).any(axis=1)&num.policy.ne('p000')
for col in ['pareto','mean_joint','all_joint']:
    tail=num[col+'_quarter'] if bad else num[col+'_half']
    num[col+'_unresolved']=num[col+'_flip']|(tail.notna()&tail.ne(num[col+'_half']))
num.to_csv(o/'IP02_BOUNDARY_NUMERICS.csv',index=False)
d[['energy','index']+[c for c in d if c.startswith('delta_U') or c.endswith('_flip')]].to_csv(o/'IP02_WORLD_NUMERICS.csv',index=False)
a.merge(num[k+['borderline']+[c+'_unresolved' for c in ['pareto','mean_joint','all_joint']]],on=k).to_csv(o/'IP02_FULL_PARETO.csv',index=False)
a[a.pareto].to_csv(o/'IP02_FRONTIER_MEMBERS.csv',index=False)
p=x.pivot(index=k,columns='world',values=['delta_'+j for j in w])
p.columns=['_'.join(j) for j in p]
a.merge(p.reset_index(),on=k).merge(num[k+['borderline','mean_joint_unresolved','all_joint_unresolved']],on=k).to_csv(o/'IP02_FULL_JOINT_WIN.csv',index=False)
v=x.query("energy=='V0'").set_index('index'); u=x.query("energy=='DISPLACEMENT'").set_index('index')
out=u.copy()
for col in w:
    out['same_policy_change_'+col]=u[col]-v[col]
    out['DID_'+col]=u['delta_'+col]-v['delta_'+col]
out=out.join(v.drop(columns=['index'],errors='ignore').add_suffix('_V0'))
out.reset_index().to_csv(o/'IP02_FULL_PAIRED_CONTRASTS.csv',index=False)
u.reset_index().to_csv(o/'IP02_FULL_GRID_ENDPOINTS.csv',index=False)
counts=[]
for (arch,tau),g in a.groupby(['arch','tau']):
    meta=dict(arch=arch,tau=tau)
    for flag in ['pareto','mean_joint','all_joint']:
        sets=[set(g.loc[g.energy.eq(arm)&g[flag],'policy']) for arm in ['V0','DISPLACEMENT']]
        old,new=sets
        meta.update({flag+'_V0':len(old),flag+'_DISPLACEMENT':len(new),flag+'_jaccard':len(old&new)/len(old|new) if old|new else 1,
           flag+'_add':' '.join(sorted(new-old)),flag+'_lost':' '.join(sorted(old-new))})
    for arm,z in x[(x.arch==arch)&(x.tau==tau)].groupby('energy'):
        for f in ['R','Ph','P','Food','fossil_integral','available_integral','conflict_energy_gain','attrition']:
            meta[f+'_'+arm]=z[f].sum() if f in ['conflict_energy_gain','attrition'] else z[f].mean()
        meta['depletion_'+arm]=z.R_zero.notna().sum()
    counts.append(meta)
tot=pd.DataFrame(counts)
for arm in ['V0','DISPLACEMENT']:
    for f in ['mean_joint','all_joint']:
        lookup=tot[tot[f+'_'+arm]>0].groupby('arch').tau.min()
        tot[f+'_first_tau_'+arm]=tot.arch.map(lookup)
tot.to_csv(o/'IP02_R4_RESOURCE_TRANSITIONS.csv',index=False)
r=pd.read_csv(o/'IP02_R3_RAW.csv')
untreated=pd.concat([x,y]).set_index(['energy','index','h'])
idx=r.set_index(['energy','index','h']).index
for f in w+['PW','PA','aplha','wagePool','Y','Eavail']:
    r['control_'+f]=idx.map(untreated[f])
    r['tech_delta_'+f]=r[f]-r['control_'+f]
r['sign_pop']=np.sign(r.tech_delta_U_pop);r['sign_owner']=np.sign(r.tech_delta_U_elit)
r.to_csv(o/'IP02_R3_TECHNOLOGY_CHECK.csv',index=False)
print(tot.iloc[:,:11].to_string(index=False))
print('flips:',num[flipcols].sum().to_dict(),d[[k+'_flip' for k in w]].sum().to_dict())
print(r.query('h==.03125').groupby(['tech','energy','tau','sign_pop','sign_owner']).size().to_string())
