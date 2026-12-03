from pathlib import Path
import inspect, sys, json
from types import SimpleNamespace
import numpy as np
import pandas as pd
o=Path(__file__).resolve().parent
e=o.parent
sys.path.insert(0,str(e/'v9_physical_services_semantics'))
from audit import parity, engine, base, ref, state, mr08_batch, digest
_, audit=parity()
cfg=json.loads(base.read_bytes())['configs']
with np.load(ref) as z:
    endpoints=z['end']; w0=z['integral'][2,0,0]

# Clone the verified compiler locally. Frozen source is verified before substitution.
original=inspect.getsource(mr08_batch.kernel)
marker='    cls=next('
hook="""    source=model.replace_once(source,'        Enet = Eg * (1.0 - 1.0 / eta)',
        '''        FossilUnchanged = Eg
        RenNet = self.ren
        FossilNetOriginal = Eg * (1.0 - 1.0 / eta)
        Displaced = min(RenNet, FossilNetOriginal) * self.displace
        Eg = where(Displaced > 0, max(0.0, Eg - Displaced / (1.0 - 1.0 / eta)), Eg)
        ResourceUse = where(Displaced > 0, p.kR_gross * Eg, ResourceUse)
        FossilNet = Eg * (1.0 - 1.0 / eta)
        Enet = FossilNet + RenNet
        EserviceA = 0.0''')
    source=model.replace_once(source,'        YA = p.yyA * m * (safe_div(Ehouse, Ehouse + p.EH12, p.eps)',
        '        EserviceA = self.xi * Ehouse\\n        YA = p.yyA * m * (safe_div(EserviceA, EserviceA + p.EH12, p.eps)')
    source=model.replace_once(source,'            "Enet": Enet,',
        '            "Enet": Enet, "FossilUnchanged": FossilUnchanged, "RenNet": RenNet,\\n'
        '            "FossilNet": FossilNet, "Displaced": Displaced, "EserviceA": EserviceA,')
"""
assert original.count(marker)==1
ns=dict(vars(mr08_batch))
exec(compile(original.replace(marker,hook+marker),'<experimental compiler>','exec'),ns)
_,ep_aux,ep_step=ns['kernel']()
_,old_aux,old_step=mr08_batch.KERNEL
fields='Y YA YR Food food_pc Eg RenNet FossilNet FossilUnchanged Displaced Etech Enet Eavail Ehouse Eag ER Esec EserviceA ResourceUse Pext Ceff Birth Deaths TU SVC SEC Itot I_priv Rent Rent_pop Div_priv TaxK TaxW'.split()
picks=[i for i,c in enumerate(cfg) if c['tau_resource0'] in (25,100,400) and
       (c['theta_private'],c['theta_public']) in [(0,0),(0,.025),(0,.1),(.1,0),(.125,0),(.15,0)]]
assert len(picks)==144

def run(design,h,baseline=False):
    cs=[cfg[i] for i,*_ in design]
    get=lambda key:np.array([c['effective_parameters'][key] for c in cs])
    p=SimpleNamespace(**{k:get(k) for k in cs[0]['effective_parameters']})
    p.dt=h
    p.b0=np.array([b for _,_,_,b,d,_ in design])
    p.d0=np.array([d for _,_,_,b,d,_ in design])
    s=SimpleNamespace(**{k:np.array([c['initial_state'][k] for c in cs]) for k in state})
    amp=np.array([.4*c['Eg_reference'] if mode!='OFF' else 0 for c,(_,arm,mode,b,d,shadow) in zip(cs,design)])
    xi=np.array([.5 if arm in ['V2','V3','V4','V5'] else 0 for _,arm,*_ in design])
    m=SimpleNamespace(p=p,s=s,displace=np.array([a[2]=='DISPLACEMENT' for a in design]))
    shadow=np.array([a[-1] for a in design])
    n=len(cs); N=round(100/h)
    led=np.zeros((8,n)); totals=np.zeros((8,n))
    first=np.full((3,n),np.nan); rows=[]
    start=None
    for j in range(N+1):
        t=j*h; ramp=-np.expm1(-t/35)
        m.ren=amp*ramp; m.xi=1+xi*ramp
        a=old_aux(m) if baseline else ep_aux(m)
        if baseline:
            a.update(RenNet=np.zeros(n),FossilNet=a['Enet'],FossilUnchanged=a['Eg'],
                     Displaced=np.zeros(n),EserviceA=a['Ehouse'])
        act=a['Eg']; orig=a['FossilUnchanged']; net=a['FossilNet']; en=a['Enet']
        eta_factor=1-1/a['eta']
        checks=[en-net-m.ren,
                a['Eavail']-np.maximum(0,en-a['Etech']),
                a['Eavail']-sum(a[k] for k in ['Eag','ER','Ehouse','Esec']),
                a['ResourceUse']-p.kR_gross*act,
                en-(orig*eta_factor+m.ren-a['Displaced'])]
        escale=np.maximum.reduce([np.abs(en),np.abs(orig),np.array([c['Eg_reference'] for c in cs])])
        for k,error in enumerate(checks): led[k]=np.maximum(led[k],abs(error)/escale)
        assert (act>=0).all() and (net<=act).all() and (act<=orig+1e-12).all()
        assert (s.R>=0).all() and (s.Ph>=0).all() and np.isfinite(np.stack(list(vars(s).values()))).all()
        assert (m.xi>=1).all() and (m.xi<=1.5).all()
        f=a['food_pc']; ep=a['Eavail']/s.P
        if start is None: start=(f.copy(),ep.copy())
        status=[s.R<=0,s.Ph<=0,(f<.9*start[0])|(ep<.9*start[1])]
        for row,mask in zip(first,status): row[np.isnan(row)&mask]=t
        if j%round(1/h)==0:
            peak=p.yyA*a['m']/(1+p.kappaC*a['Ceff'])
            elast=np.where(a['EserviceA']>0,p.alphaA*p.EH12/(a['EserviceA']+p.EH12),np.nan)
            rows.append(np.stack([vars(s)[k] for k in state]+[a[k] for k in fields]+[
                m.xi,peak,elast,np.where(shadow,np.minimum(s.A+s.A_pop,a['ER']),np.nan)]))
        if j==N: break
        k=0 if t<50 else 2
        totals[k]+=h*np.maximum(0,.9-f/start[0])/50
        totals[k+1]+=h*np.maximum(0,.9-ep/start[1])/50
        totals[4]+=h*act
        totals[5]+=h*m.ren
        totals[6]+=h*(orig-act)
        totals[7]+=h*a['Eavail']
        predicted=(np.maximum(0,s.R-h*a['ResourceUse']),np.maximum(0,s.Ph-h*a['Pext']),
          np.maximum(0,s.Bg+h*(a['TaxK']+a['TaxW']+a['Rent_pop']-np.where(s.Bg>0,a['TU']+a['SVC']+a['SEC']+a['Itot'],0))))
        wp=s.U_pop+h*a['welfare_flow']; we=s.U_elit+h*a['elite_flow']
        (old_step if baseline else ep_step)(m,a)
        for k,(u,v) in enumerate(zip([s.R,s.Ph,s.Bg],predicted),5):
            led[k]=np.maximum(led[k],abs(u-v)/np.maximum(1,abs(v)))
        assert np.max(abs(s.U_pop-wp))<1e-10 and np.max(abs(s.U_elit-we))<1e-10
    assert led.max()<1e-9
    return np.stack(rows),totals,first,led

columns=state+fields+['xi','YA_ceiling','YA_energy_elasticity','qM_shadow']
opt=lambda i,arm,mode,b=.02,d=.01,shadow=False:(i,arm,mode,b,d,shadow)
control=[442,884]
ep1=[]
for i in control:
    ep1 += [opt(i,'V0','OFF'),opt(i,'V2','OFF'),opt(i,'V0','OFF',shadow=True)]
    for mode in ('ADDITION','DISPLACEMENT'):
        ep1 += [opt(i,'V1',mode),opt(i,'V3',mode),opt(i,'V4',mode,.024,.006),
                opt(i,'V4',mode,.028,.006),opt(i,'V5',mode,shadow=True)]

def metadata(row,h):
    i,arm,mode,b,d,shadow=row;c=cfg[i]
    return dict(index=i,arm=arm,mode=mode,b0=b,d0=d,shadow=shadow,h=h,world=c['world_id'],
      arch=c['regime_id'],tau=int(c['tau_resource0']),private=c['theta_private'],public=c['theta_public'],parent=c['run_id'])

def collect(design,h,save_annual):
    rows,tot,evt,led=run(design,h)
    traces=[]; results=[]
    for j,row in enumerate(design):
        meta=metadata(row,h)
        frame=pd.DataFrame(rows[:,:,j],columns=columns)
        frame['t']=np.arange(len(frame))
        if save_annual: traces.append(frame.assign(**meta))
        end=frame.iloc[-1]
        results.append(meta|{k:end[k] for k in state+fields}|dict(zip(
            'food_early energy_early food_late energy_late fossil_integral renewable_integral immediate_fossil_avoided available_integral'.split(),tot[:,j]))|
            dict(R_zero=evt[0,j],Ph_zero=evt[1,j],first_breach=evt[2,j],ledger=led[:,j].max()))
    return rows,traces,results

ledger=[]
for h in [.03125,.015625]:
    d,tr,s=collect(ep1,h,True)
    ledger.extend(tr)
    for j,i in enumerate(control):
        ident=ep1.index(opt(i,'V0','OFF'))
        old,*_=run([opt(i,'V0','OFF')],h,True)
        assert np.array_equal(old[:,:,0],d[:,:,ident],equal_nan=True)
        if h==.03125:
            assert np.max(abs(d[-1,:16,ident]-endpoints[:,i]))<1e-10
            assert np.max(abs(d[-1,[state.index('U_pop'),state.index('U_elit')],ident]-w0[:,i]))<1e-10
        ident_shadow=ep1.index(opt(i,'V0','OFF',shadow=True))
        assert np.array_equal(d[:,:-1,ident],d[:,:-1,ident_shadow],equal_nan=True)
        for mode in ['ADDITION','DISPLACEMENT']:
            v3=ep1.index(opt(i,'V3',mode));v5=ep1.index(opt(i,'V5',mode,shadow=True))
            assert np.array_equal(d[:,:-1,v3],d[:,:-1,v5],equal_nan=True)
pd.concat(ledger).to_csv(o/'V91_EP_ENERGY_LEDGER.csv',index=False)

# Boundary tests of actual auxiliary equations.
from copy import deepcopy
c=cfg[442]
p=SimpleNamespace(**{k:np.array([v]) for k,v in c['effective_parameters'].items()});p.dt=.03125
s=SimpleNamespace(**{k:np.array([v]) for k,v in c['initial_state'].items()})
s.R[:]=0
m=SimpleNamespace(p=p,s=s,xi=np.array([1.]),ren=np.array([0.]),displace=np.array([True]))
a=ep_aux(m)
assert a['Eg']==a['Enet']==a['Eavail']==a['Food']==a['YA']==a['YR']==0
m.ren[:]=.2
a=ep_aux(m)
assert a['Eg']==0 and a['Enet']==.2 and a['Eavail']>0
test=SimpleNamespace(p=p,s=deepcopy(s),xi=np.array([1.]),ren=np.array([.05]),displace=np.array([True]))
test.s.R[:]=c['initial_state']['R']
a=ep_aux(test)
assert a['Eg']<a['FossilUnchanged'] and abs(a['Enet']-a['FossilUnchanged']*(1-1/a['eta']))<1e-14
print('EP0/EP1 passed')
# EP3 conditional scenario pilot. EP2 disposition is frozen before execution.
arms=[('V0','OFF'),('V2','OFF'),*list((a,m) for a in ['V1','V3'] for m in ['ADDITION','DISPLACEMENT'])]
design=[opt(i,a,m,b,d) for i in picks for b,d in [(.02,.01),(.024,.006)] for a,m in arms]
assert len(design)==1728
trial=[q for q in design if cfg[q[0]]['world_id']=='world-000' and q[0] in [442,884]]
_,_,coarse=collect(trial,.03125,False)
_,_,fine=collect(trial,.015625,False)
assert max(abs(a['U_pop']-b['U_pop']) for a,b in zip(coarse,fine))<.01
assert max(abs(a['U_pop']-b['U_pop']) for a,b in zip(coarse[::6],coarse[1::6]))>.001
results=[]
for h in [.03125,.015625]:
    for start in range(0,len(design),144):
        part=design[start:start+144]
        _,_,rs=collect(part,h,False)
        results.extend(rs)
        if h==.03125:
            for row in rs:
                if row['arm']=='V0' and row['b0']==.02:
                    i=row['index']
                    assert max(abs(row[k]-endpoints[j,i]) for j,k in enumerate(state))<1e-10
pd.DataFrame(results).to_csv(o/'V91_EP_INVESTMENT_ENDPOINTS.csv',index=False)
print('EP3 main and half steps',len(results))
