"""V9-muU-GRAD-01 using pinned Euler aux/step. No frozen writes."""
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import numpy as np

from major_revision.runner import mr08_batch, canonical

P=Path(__file__).resolve().parent
E=P.parent
ROOT=E.parent.parent
H=.03125
BASE=E/"mr08/full.manifest.json"
CV=E/"v9_ch4_critical/labor.npz"
AM=E/"v9_am/full.npz"
BLOCKS=[(a,t) for a in ("CAND_MARKET_LIKE","CAND_COORDINATED_LIKE") for t in (100,400)]
GRID=[(i/40,j/40) for i in range(17) for j in range(13)]
MET=("Y","YA","YR","wagePool","U","m","Lctrl","C","T","G","Eavail","aplha","ResourceUse","Pext")
ST=("m_min","m_max","lower_steps","upper_steps","alpha_max","X_min","R_cap_steps","Ph_cap_steps",
    "alpha_ge1_steps","wage_negative_steps","R_min","Ph_min","guard_steps")
EPS=1e-8

def dig(p): return sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_bytes())
def dump(p,o): p.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n",encoding="utf8")
def require(b,msg):
    if not b: raise ValueError(msg)
def load(p):
    with np.load(p,allow_pickle=False) as f: return {k:f[k] for k in f.files}
def path(r,b=None,h=H):
    return P/(f"r{r:.3f}.npz" if b is None else f"ref_b{b}_r{r:.3f}_h{h}.npz")

def contexts():
    cvm=read(E/"v9_ch4_critical/manifest.json")
    am=read(E/"v9_am/manifest.json")
    for f in (BASE,AM):
        require(dig(f)==cvm["inputs"][f.relative_to(ROOT).as_posix()],f"input hash {f}")
    require(dig(CV)==cvm["files"][CV.name],"CV hash")
    for f in (ROOT/"major_revision/runner/mr08_batch.py",ROOT/"major_revision/runner/canonical.py",
              ROOT/"_archive/python_versions/noocracy_regime_model_python55.py"):
        require(dig(f)==cvm["inputs"][f.relative_to(ROOT).as_posix()],f"engine input {f}")
    lock=read(E/"v8_2_r/manifest.json")
    require(canonical.engine()[1]==lock["engine_hash"],"engine hash")
    c=read(BASE)["configs"]; cv=load(CV); ix=np.array(cv["archive_indices"])
    ids=[]
    for a,t in BLOCKS:
        block=np.array([i for i in ix if (c[i]["regime_id"],c[i]["tau_resource0"])==(a,t)]).reshape(4,221)
        for w,row in enumerate(block):
            require(all(c[i]["world_id"]==f"world-{w:03}" for i in row),"world mismatch")
            require([(c[i]["theta_private"],c[i]["theta_public"]) for i in row]==GRID,"grid mismatch")
        ids.append(block)
    ids=np.array(ids)
    require(all(c[i]["model_version"]=="CANONICAL-CANDIDATE/0.2.1"
                and c[i]["model_hash"]==lock["engine_hash"] and c[i]["funding"]=="POLICY_PACKAGE"
                and c[i]["time_horizon"]==100 for i in ids.ravel()),"bad source config")
    return c,ids,cv,lock

def simulate(c,ids,r,h):
    module,aux,step=mr08_batch.KERNEL
    ids=np.array(ids)
    base=[c[i] for i in ids.ravel()]
    n=len(base)
    cfg=base+base
    pp=NS(**{k:np.array([q["effective_parameters"][k] for q in cfg],dtype=float)
             for k in base[0]["effective_parameters"]})
    pp.dt=h
    names=[f.name for f in fields(module.State)]
    require(len(names)==16,"state count")
    s=NS(**{k:np.array([q["initial_state"][k] for q in cfg],dtype=float) for k in names})
    inst=NS(p=pp,s=s)
    original=aux(inst)
    uref=original["U"][:n].copy()
    mref=np.clip(pp.m0[:n]+pp.muU[:n]*uref,pp.mmin[:n],pp.mmax[:n])
    if ids.ndim>=2:
        grid_n=ids.shape[-1]
        require(np.all(mref.reshape(-1,grid_n)==mref.reshape(-1,grid_n)[:,:1])
                and np.all(uref.reshape(-1,grid_n)==uref.reshape(-1,grid_n)[:,:1]),"policy-dependent anchor")
    weight=np.tile(np.broadcast_to(r,(n,)),2)
    pp.m0=(1-weight)*np.tile(mref,2)+weight*pp.m0
    pp.muU=weight*pp.muU
    for k in ("kA","kH","kQ"):
        getattr(pp,k)[n:]*=1.5
    a=aux(inst); m_initial=a["m"].copy()
    np.testing.assert_allclose(m_initial[:n],mref,atol=1e-14,rtol=0)
    require(np.all(original["qR"]==1) and np.array_equal(a["Eg_requested"],[q["Eg_reference"] for q in cfg]),
            "resource initial check")
    totals=np.zeros((2*n,len(MET)))
    w0=np.zeros((2*n,2))
    stat=np.zeros((2*n,len(ST))); stat[:,[0,5,10,11]]=np.inf
    ledger=np.zeros((2*n,3))
    max_budget=0.
    steps=round(100/h)
    initial=np.stack((np.tile(uref,2),np.tile(mref,2),m_initial,a["U"]),axis=1)
    with np.errstate(divide="raise",invalid="raise",over="raise"):
        for i in range(steps+1):
            m=a["m"]; al=a["aplha"]; x=s.A+s.A_pop
            stat[:,0]=np.minimum(stat[:,0],m)
            stat[:,1]=np.maximum(stat[:,1],m)
            stat[:,4]=np.maximum(stat[:,4],al)
            stat[:,5]=np.minimum(stat[:,5],x)
            stat[:,10]=np.minimum(stat[:,10],s.R)
            stat[:,11]=np.minimum(stat[:,11],s.Ph)
            stat[:,8]+=al>=1; stat[:,9]+=a["wagePool"]<0; stat[:,12]+=abs(x)<=pp.eps
            if i==steps: break
            stat[:,2]+=m==pp.mmin; stat[:,3]+=m==pp.mmax
            stat[:,6]+=a["ResourceUse_requested"]>a["ResourceUse"]*(1+1e-12)
            stat[:,7]+=a["Pext_requested"]>a["Pext"]*(1+1e-12)
            for j,k in enumerate(MET):
                totals[:,j]+=h*(getattr(s,k) if k in ("C","T","G") else a[k])
            w0[:,0]+=h*a["welfare_flow"]; w0[:,1]+=h*a["elite_flow"]
            out=a["TU"]+a["SVC"]+a["SEC"]+a["Itot"]
            max_budget=max(max_budget,float(np.max(h*out-s.Bg)))
            old=[s.R.copy(),s.Ph.copy(),s.Bg.copy()]
            outflow=[a["ResourceUse"],a["Pext"],out-a["TaxK"]-a["TaxW"]-a["Rent_pop"]]
            require(np.all(h*outflow[0]<=old[0]+4*np.spacing(old[0])) and
                    np.all(h*outflow[1]<=old[1]+4*np.spacing(old[1])),"resource step cap")
            step(inst,a)
            for j,k in enumerate(("R","Ph","Bg")):
                ledger[:,j]=np.maximum(ledger[:,j],abs(getattr(s,k)-(old[j]-h*outflow[j])))
            a=aux(inst)
    require(np.isfinite(totals).all() and np.isfinite(w0).all(),"nonfinite")
    np.testing.assert_allclose(w0,np.stack((s.U_pop,s.U_elit),axis=1),rtol=0,atol=1e-9)
    shape=(2,*ids.shape)
    return dict(w0=w0.reshape(*shape,2),metrics=totals.reshape(*shape,len(MET)),
                stats=stat.reshape(*shape,len(ST)),ledger=ledger.reshape(*shape,3),
                ids=ids,initial=initial.reshape(*shape,4),rho=r,h=h,steps=steps,
                metrics_fields=MET,stats_fields=ST,max_budget_excess=max_budget)

def execute(c,ids,r,h=H,b=None):
    f=path(r,b,h)
    if not f.exists():
        result=simulate(c,ids,r,h)
        tmp=f.with_suffix(".tmp")
        with tmp.open("wb") as s: np.savez_compressed(s,**result)
        tmp.replace(f)
    z=load(f)
    np.testing.assert_array_equal(z["ids"],ids)
    require(float(z["rho"])==r and float(z["h"])==h,"checkpoint coordinate")
    require(float(z["ledger"].max())<1e-9 and float(z["max_budget_excess"])<1e-9,"ledger")
    print(f.name,flush=True)
    return z

def endpoint(c,ids,cv,lock):
    orig=load(AM)
    ix=[list(cv["archive_indices"]).index(i) for i in ids.ravel()]
    np.testing.assert_array_equal(cv["archive_indices"],orig["archive_indices"])
    np.testing.assert_allclose(cv["w0"][:2],orig["w0"][[0,2]],rtol=0,atol=1e-9)
    gates=[]
    for r,sel,expected in (
        (0.,[2,3],[(0,0,0),(0,0,0),(0,0,210),(0,0,209)]),
        (1.,[0,1],[(0,1,26),(8,9,19),(0,0,221),(1,1,221)])):
        z=execute(c,ids,r)
        w=z["w0"]; ref=cv["w0"][sel][:,ix].reshape(w.shape)
        err=float(abs(w-ref).max())
        require(err<=1e-9,"endpoint W0 mismatch")
        mi=cv["initial_u_m"][sel][:,ix,1].reshape(w.shape[:-1])
        np.testing.assert_allclose(z["initial"][...,2],mi,atol=1e-13,rtol=0)
        v=w.mean(axis=2)
        j=v-v[:,:,:1]; tech=v[1]-v[0]
        count=[tuple(map(int,[*((j[:,b]>0).all(axis=-1).sum(axis=-1)),
                               (tech[b]>0).all(axis=-1).sum()])) for b in range(4)]
        require(count==expected,f"section 5 mismatch {count}")
        gates.append(dict(rho=r,max_w0_error=err,counts=count,rows=int(w.size/2)))
    dump(P/"endpoint.json",gates)
    version=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    dump(P/"V9_MU_GRADIENT_DESIGN.json",dict(id="V9-μU-GRAD-01",status="EXPLORATORY STRUCTURAL SENSITIVITY",
          git_head=version,engine=lock["engine"],engine_sha256=lock["engine_hash"],states=16,
          h=H,horizon=100,rho_grid=[i/10 for i in range(11)],lambda_labor=[1,1.5],
          worlds=[f"world-{j:03}" for j in range(4)],blocks=BLOCKS,grid=GRID,measurement="W0, undiscounted",
          anchor="u_ref at lambda=1; m_ref=clip(m0+muU*u_ref); m0_rho=(1-rho)*m_ref+rho*m0; muU_rho=rho*muU",
          source_ids=[c[i]["run_id"] for i in ids.ravel()],
          input_sha256={f.relative_to(ROOT).as_posix():dig(f) for f in (BASE,CV,AM,P/"protocol.md")},
          near_zero=EPS,numerical_rule="h/2 then h/4 and h/8 if sign/class changes or step change >= 0.5*|finer contrast|"))

def refine(c,ids):
    plan=read(P/"refinement_design.json")
    todo=[(b,r) for b,r in plan if not path(r,b).exists()]
    for i in range(0,len(todo),4):
        jobs=todo[i:i+4]
        arr=np.stack([ids[b] for b,r in jobs])
        scale=np.array([r for b,r in jobs])[:,None,None]
        scale=np.broadcast_to(scale,arr.shape).ravel()
        z=simulate(c,arr,scale,H)
        for j,(b,r) in enumerate(jobs):
            fields={k:z[k][:,j] for k in ("w0","metrics","stats","ledger","initial")}
            fields.update({k:z[k] for k in ("h","steps","metrics_fields","stats_fields","max_budget_excess")})
            fields.update(ids=ids[b],rho=r)
            np.savez_compressed(path(r,b),**fields)
            print("ref",b,r,flush=True)



def main():
    c,ids,cv,lock=contexts()
    phase=sys.argv[1]
    if phase=="endpoint":
        endpoint(c,ids,cv,lock)
    elif phase=="main":
        require((P/"endpoint.json").is_file(),"endpoint gate required")
        for i in map(int,sys.argv[2:]): execute(c,ids,i/10)
    elif phase=="ref":
        require((P/"endpoint.json").is_file(),"endpoint gate required")
        refine(c,ids)
    else:
        raise ValueError(phase)

if __name__=="__main__": main()

