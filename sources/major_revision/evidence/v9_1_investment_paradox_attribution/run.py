from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
o=Path(__file__).resolve().parent
e=o.parent
ep=e/'v9_1_energy_transition_investment_paradoxes'
am=e/'v9_am'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for folder,manifest,field in [(ep,'V91_EP_MANIFEST.json','outputs'),(am,'manifest.json','files'),
 (e/'v9_1_hv3_fossil_capacity_vs_access','HV3_MANIFEST.json','outputs')]:
    for f,v in json.loads((folder/manifest).read_bytes())[field].items():assert sha(folder/f)==v,f
s=json.loads((o/'IP01_PROTOCOL_FREEZE.json').read_text(encoding='utf-8-sig'))
text=(ep/'run.py').read_text(encoding='utf-8-sig').split('\nledger=[]')[0]
scope={'__file__':str(ep/'run.py')}
exec(compile(text,'<EP locked definitions>','exec'),scope)
cfg=scope['cfg']
ep_archive=pd.read_csv(ep/'V91_EP_INVESTMENT_ENDPOINTS.csv').query("arm in ['V0','V1']").set_index(['index','h','mode','b0','d0'])
with np.load(am/'full.npz') as z:
    amap={i:j for j,i in enumerate(z['archive_indices'])}; aw=z['w0']
extra='wagePool wagePool_net Rent_net I_priv_A I_priv_H I_priv_Q aplha PW PA Eg_requested eta qR'.split()
scope['fields']+=extra
scope['columns']=scope['state']+scope['fields']+['xi','YA_ceiling','YA_energy_elasticity','qM_shadow']
integrate='Y wagePool Rent Rent_pop TaxW TaxK TU SVC SEC Itot Div_priv I_priv I_priv_A I_priv_H I_priv_Q Food Eavail Eg RenNet Etech'.split()
scope['ip_integrals']=integrate
body=text[text.index('def run('):text.index('\ncolumns=')]
body=body.replace('    p.dt=h','''    p.dt=h
    for key in ('kA','kH','kQ','aplhaA','aplhaH','aplhaQ'):
        setattr(p,key,getattr(p,key)*np.array([1.5 if key in tech_map[t] else 1 for t in ip_tech]))''')
body=body.replace('totals=np.zeros((8,n))','totals=np.zeros((8+len(ip_integrals),n)); alpha_max=np.full(n,-np.inf); alpha_min=np.full(n,np.inf); wage_min=np.full(n,np.inf); cap=np.full(n,np.nan)')
body=body.replace("        act=a['Eg']", """        alpha_max=np.maximum(alpha_max,a['aplha'])
        alpha_min=np.minimum(alpha_min,a['aplha'])
        wage_min=np.minimum(wage_min,a['wagePool'])
        assert np.max(abs(a['wagePool']-(1-a['aplha'])*a['Y']))<1e-9
        assert np.max(abs(a['Rent_net']+a['I_priv']-a['Rent']+a['TaxK']+a['Div_priv']))<1e-9
        cap[np.isnan(cap)&(a['Eg_requested']*p.kR_gross>s.R/h+1e-12)]=t
        act=a['Eg']""")
body=body.replace('        totals[4]+=h*act','        totals[8:]+=h*np.stack([a[k] for k in ip_integrals])\n        totals[4]+=h*act')
body=body.replace('return np.stack(rows),totals,first,led','return np.stack(rows),totals,first,led,alpha_min,alpha_max,wage_min,cap')
exec(compile(body,'<IP01 calculation and observation>','exec'),scope)
scope['tech_map']={
  'BASE':[],'LABOR':s['technology']['LABOR'],'CAPITAL':s['technology']['CAPITAL']}
pol=set(map(tuple,s['policies']))
ids=[i for i,c in enumerate(cfg) if c['tau_resource0'] in s['tau'] and (c['theta_private'],c['theta_public']) in pol]
assert len(ids)==312
techpol=set(map(tuple,s['technology']['policies']))
tids=[i for i in ids if cfg[i]['tau_resource0'] in s['technology']['tau'] and (cfg[i]['theta_private'],cfg[i]['theta_public']) in techpol]
assert len(tids)==48
all_rows=[]; ts=[]
for h in s['steps']:
    for block,tech,inds,b,d in [('MAIN','BASE',ids,.02,.01),('DEMO','BASE',ids,.024,.006),('R3','LABOR',tids,.02,.01),('R3','CAPITAL',tids,.02,.01)]:
        for hand,mode in s['hands'].items():
            for start in range(0,len(inds),104):
                ix=inds[start:start+104]
                design=[scope['opt'](i,'V0' if mode=='OFF' else 'V1',mode,b,d) for i in ix]
                scope['ip_tech']=[tech]*len(ix)
                data,tot,evt,led,amin,amax,wmin,cap=scope['run'](design,h)
                for j,i in enumerate(ix):
                    x=pd.DataFrame(data[:,:,j],columns=scope['columns'])
                    v=x.iloc[-1]; z=x.iloc[0]
                    if mode=='OFF' and tech=='BASE' and b==.02 and h==.03125:
                        assert np.max(abs(v[scope['state']].to_numpy()-scope['endpoints'][:,i]))<1e-10
                    if tech=='BASE' and (i,h,mode,b,d) in ep_archive.index:
                        old=ep_archive.loc[(i,h,mode,b,d)]
                        cols=[k for k in scope['state'] if k in old]
                        assert max(abs(v[cols]-old[cols]))<1e-10
                    if tech!='BASE' and mode=='OFF' and h==.03125:
                        assert np.max(abs(v[['U_pop','U_elit']].to_numpy()-aw[2 if tech=='LABOR' else 4,amap[i]]))<1e-9
                    meta=scope['metadata'](design[j],h)|dict(tech=tech,energy=hand,block=block)
                    all_rows.append(meta|v.drop(['qM_shadow','YA_energy_elasticity']).to_dict()|
                        dict(zip(['food_early','energy_early','food_late','energy_late','fossil_integral','renewable_integral','avoided_gross','available_integral']+
                                 ['integral_'+k for k in integrate],tot[:,j]))|
                        dict(R_zero=evt[0,j],Ph_zero=evt[1,j],first_breach=evt[2,j],fossil_cap_bound=cap[j],
                             Food0=z.Food,Eavail0=z.Eavail,P0=z.P,alpha_min=amin[j],alpha_max=amax[j],wage_min=wmin[j],ledger=led[:,j].max()))
                    if h==.03125 and block=='MAIN' and meta['world']=='world-000' and meta['arch']=='CAND_MARKET_LIKE' and (
                        (meta['tau']==400 and (meta['private'],meta['public']) in [(0,0),(.1,0),(0,.1)]) or
                        (meta['tau']==25 and (meta['private'],meta['public'])==(0,0))):
                        ts.append(x.assign(t=np.arange(len(x)),**meta))
            print(block,tech,hand,h,flush=True)
pd.DataFrame(all_rows).to_csv(o/'IP01_ENDPOINTS.csv',index=False)
pd.concat(ts).to_csv(o/'IP01_MECHANISM_TRAJECTORIES.csv',index=False)
