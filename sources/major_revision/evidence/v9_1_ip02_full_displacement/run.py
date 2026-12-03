from pathlib import Path
import hashlib,json,subprocess,time
import numpy as np
import pandas as pd
o=Path(__file__).resolve().parent
e=o.parent
root=e.parents[1]
ip=e/'v9_1_investment_paradox_attribution'
ep=e/'v9_1_energy_transition_investment_paradoxes'
am=e/'v9_am'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
iplock=json.loads((ip/'IP01_MANIFEST.json').read_bytes())
for k,v in iplock['outputs'].items():assert sha(ip/k)==v,k
ep_lock=json.loads((ep/'V91_EP_MANIFEST.json').read_bytes())
for k,v in ep_lock['outputs'].items():assert sha(ep/k)==v,k
for p,v in iplock['inputs'].items():assert sha(Path(p))==v,p
scope={'__file__':str(ip/'run.py')}
src=(ip/'run.py').read_text(encoding='utf-8-sig').split('all_rows=[]')[0]
exec(compile(src,'<IP01 pinned definitions>','exec'),scope)
cfg=scope['cfg']; state=scope['scope']['state']
h=.03125
grid=[(i/40,j/40) for i in range(17) for j in range(13)]
assert len(cfg)==8840
assert len(set(c['run_id'] for c in cfg))==8840
blocks={}
for i,c in enumerate(cfg):
    blocks.setdefault((c['regime_id'],c['tau_resource0'],c['world_id']),[]).append(i)
assert len(blocks)==40 and all([(cfg[i]['theta_private'],cfg[i]['theta_public']) for i in v]==grid for v in blocks.values())
prior=pd.read_csv(ip/'IP01_ENDPOINTS.csv')
p=prior.query("tech=='BASE' and b0==.02 and energy=='DISPLACEMENT'").set_index(['h','index'])
base=prior.query("tech=='BASE' and b0==.02 and energy=='V0'").set_index(['h','index'])
paired=pd.read_csv(ip/'IP01_PAIRWISE_POLICY_RESULTS.csv')
eps=max(1e-9,float(max((paired['delta_'+k]-paired['half_delta_'+k]).abs().max() for k in ('U_pop','U_elit'))))
g0=sorted({v[k] for v in blocks.values() for k in (0,52,220)})
r3=sorted({v[grid.index(key)] for (a,t,w),v in blocks.items() if t in (25,100,400)
           for key in [(0,0),(.1,0),(0,.025),(.125,0),(.15,0),(.375,0),(.05,.05)]})
inputs={**iplock['inputs'],str(ip/'IP01_MANIFEST.json'):sha(ip/'IP01_MANIFEST.json'),
        str(ep/'V91_EP_MANIFEST.json'):sha(ep/'V91_EP_MANIFEST.json')}
for f in [Path.home()/'Downloads/V91_IP02_FULL_221_DISPLACEMENT_RETEST_CODEX_PROMPT.md',e/'v9_1_hv3_fossil_capacity_vs_access/HV3_MANIFEST.json',
          e/'v8_2_r_pareto/cells.csv',e/'v9_ch6_mechanism_audit/main_trajectories.npz']:
    inputs[str(f.resolve())]=sha(f)
freeze=dict(steps=[h,h/2,h/4],T=100,grid={f'p{i:03}':g for i,g in enumerate(grid)},
    scenarios=[dict(index=i,policy=f'p{i%221:03}',run_id=c['run_id'],state_hash=c['initial_state_hash'],
       parameters_sha=hashlib.sha256(json.dumps(c['effective_parameters'],sort_keys=True).encode()).hexdigest(),
       arch=c['regime_id'],world=c['world_id'],tau=c['tau_resource0']) for i,c in enumerate(cfg)],
    own_control=['arch','world','tau','arm','h','tech','b0','d0'],engine=scope['scope']['engine'],inputs=inputs,
    dominant='exact mean absolute W0 coordinatewise >= and one >',win='exact >0 in each coordinate, independently by aggregation',
    borderline=eps,parity_atol=1e-9,normalized_ledger_atol=1e-9,
    refinement='entire full surfaces at h/2 both arms; full affected archetype x tau blocks at h/4 if any mean, all-world, local sign or Pareto class flips',
    r3=r3,g0=g0,secondary='reuse exact IP01 ADDITION and demography; EP V2 isolated efficiency on common archived six-policy subset only')
f=o/'IP02_PROTOCOL_FREEZE.json'
if f.exists():assert json.loads(f.read_bytes())==json.loads(json.dumps(freeze))
else:f.write_text(json.dumps(freeze,indent=2)+'\n')
# Record every-step integrals and endpoint observations without retaining substeps.
body=scope['body']
scope=scope['scope']
body=body.replace("        act=a['Eg']", """        assert np.isfinite(np.stack(list(vars(s).values()))).all()
        expected=np.minimum(a['Eg_requested'],s.R/(h*p.kR_gross))
        assert np.max(abs(a['FossilUnchanged']-expected))<1e-10
        assert np.max(abs(a['Displaced']-np.minimum(m.ren,expected*(1-1/a['eta']))*m.displace))<1e-10
        assert min(a[k].min() for k in ('Ehouse','Eag','Esec','ER'))>=0
        act=a['Eg']""")
body=body.replace("if j%round(1/h)==0:","if annual and j%round(1/h)==0 or j==N or j==0:")
scope.update(annual=False)
exec(compile(body,'<IP02 observed IP01 engine>','exec'),scope)
def run(ids,step,arm,tech='BASE',annual=False):
    mode='OFF' if arm=='V0' else 'DISPLACEMENT'
    design=[scope['opt'](i,'V0' if arm=='V0' else 'V1',mode) for i in ids]
    scope.update(ip_tech=[tech]*len(ids),annual=annual)
    d,tot,evt,led,amin,amax,wmin,cap=scope['run'](design,step)
    assert amin.min()>=0 and amax.max()<=1 and wmin.min()>=-1e-12
    cols=scope['columns']
    df=pd.DataFrame(d[-1].T,columns=cols).drop(columns='qM_shadow')
    meta=pd.DataFrame([scope['metadata'](q,step) for q in design])
    values=['food_early','energy_early','food_late','energy_late','fossil_integral','renewable_integral','avoided_gross','available_integral']+['integral_'+k for k in scope['ip_integrals']]
    res=pd.concat([meta,df,pd.DataFrame(tot.T,columns=values)],axis=1)
    res=res.assign(energy=arm,tech=tech,policy=[f'p{i%221:03}' for i in ids],
      R_zero=evt[0],Ph_zero=evt[1],first_breach=evt[2],fossil_cap_bound=cap,
      alpha_min=amin,alpha_max=amax,wage_min=wmin,ledger=led.max(axis=0),
      Food0=d[0,cols.index('Food')],Eavail0=d[0,cols.index('Eavail')],P0=d[0,cols.index('P')])
    traces=[]
    if annual:
        for j,i in enumerate(ids):
            traces.append(pd.DataFrame(d[:,:,j],columns=cols).drop(columns='qM_shadow').assign(t=np.arange(len(d)),index=i,h=step,energy=arm,tech=tech))
    return res,traces
def compare(z,archive,cols):
    a=z.set_index(['h','index']).sort_index()
    b=archive.loc[a.index]
    err=float(np.max(abs(a[cols].to_numpy()-b[cols].to_numpy())))
    assert err<1e-9
    return err
def gate():
    z,_=run(g0,h,'V0')
    assert np.max(abs(z[state].to_numpy().T-scope['endpoints'][:,g0]))<1e-9
    assert np.max(abs(z[['U_pop','U_elit']].to_numpy().T-scope['w0'][:,g0]))<1e-9
    from importlib import import_module
    audit=import_module('audit')
    manifest=audit.manifest['main']
    pick=sorted({q['archive_index'] for q in manifest if q['policy']=='x0'})
    _,tr=run(pick,h,'V0',annual=True)
    cols=['Y','Food','Eg','R','Ph','P','Bg','Eavail']
    with np.load(audit.arch) as ar:
        for t in tr:
            i=t['index'].iloc[0]; k=next(q['grad_id'] for q in manifest if q['archive_index']==i)
            j=list(ar['grad_id']).index(k); steps=np.flatnonzero(ar['time']%1==0)
            for c in cols: assert max(abs(t[c]-ar[c][steps,j]))<1e-9
    checks=[]
    for step in (h,h/2):
        a,_=run(list(p.loc[step].index),step,'DISPLACEMENT')
        err=compare(a,p,state+['Eavail','Food','fossil_integral','available_integral','renewable_integral'])
        checks.append(dict(h=step,IP01_error=err,ledger=a.ledger.max()))
    pd.DataFrame(checks).to_csv(o/'IP02_GATE_RESIDUALS.csv',index=False)
def panel(ids,step,arm,tech='BASE'):
    return pd.concat([run(ids[i:i+2210],step,arm,tech)[0] for i in range(0,len(ids),2210)],ignore_index=True)
if __name__=='__main__':
    gate()
    print('G0/G1 pass',flush=True)
    for step,tag in [(h,'H'),(h/2,'H2')]:
        for arm in ['V0','DISPLACEMENT']:
            a=panel(list(range(len(cfg))),step,arm)
            assert len(a)==8840 and a['index'].is_unique
            if arm=='V0' and step==h:assert np.max(abs(a[state].to_numpy().T-scope['endpoints']))<1e-9
            a.to_csv(o/f'IP02_{arm}_{tag}.csv',index=False)
            print(tag,arm,a.ledger.max(),flush=True)
    techs=[]
    for step in [h,h/2]:
        for arm in ['V0','DISPLACEMENT']:
            for tech in ['LABOR','CAPITAL']:
                a=panel(r3,step,arm,tech)
                old=prior.query("tech==@tech and energy==@arm and h==@step").set_index(['h','index'])
                match=a[a['index'].isin(old.index.get_level_values('index'))]
                assert len(match)==48
                compare(match,old,state+['PW','PA','aplha','wagePool'])
                techs.append(a)
    pd.concat(techs).to_csv(o/'IP02_R3_RAW.csv',index=False)
    ids=[i for i in g0 if cfg[i]['world_id']=='world-000']+[884+grid.index((.1,0)),884+grid.index((0,.1))]
    traces=[]
    for arm in ['V0','DISPLACEMENT']:traces+=run(sorted(set(ids)),h,arm,annual=True)[1]
    pd.concat(traces).to_csv(o/'IP02_MECHANISM_TRAJECTORIES.csv',index=False)
