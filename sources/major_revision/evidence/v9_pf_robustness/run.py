"""V9-PF-ROB-01 isolated replay and production adapter."""
import csv
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace as NS

import numpy as np

OUT = Path(__file__).resolve().parent
E = OUT.parent
ROOT = E.parent.parent
sys.path.insert(0,str(ROOT))
from major_revision.runner import canonical, mr08_batch, reserve

H = .03125
TAUS = (25,50,100,200,400)
CELLS = (0,2,4,13,39,52,65,78,117,182,66,14)
ARCH = tuple(canonical.REGIMES)
MODULE, AUX, STEP = mr08_batch.KERNEL
STATE = tuple(f.name for f in fields(MODULE.State))
KEYS = ("YA","YR","Y","A_tot","Leff","Ldemand","Ehouse","Eavail","U","m","aplha",
        "wagePool","Rent","Rent_pop","Rent_net","TaxK","TaxW","Bg","P","G","T","C",
        "Eg","Itot","TU","SVC","SEC")
BASE = E/"mr08/full.manifest.json"
REF = E/"mr08/full_0.03125.npz"
PROTOCOL = Path.home()/"Downloads/V9_PF_ROBUSTNESS_CODEX_PROMPT.md"
DIGEST = canonical.engine()[1]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def table(name,rows):
    with (OUT/name).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def factor(k,l,e,bk,bl,be,sigma):
    valid = (k>0)&(l>0)&(e>0)
    k,l,e = (np.log(np.where(valid,x,1.)) for x in (k,l,e))
    if sigma == 1:
        result = bk*k+bl*l+be*e
    else:
        nu = bk+bl+be
        we = be/nu
        r = 1-1/sigma
        z = (bk*k+bl*l)/(bk+bl)
        result = (nu/r)*np.logaddexp(np.log(we)+r*e,np.log1p(-we)+r*z)
    return np.where(valid,np.exp(result),0.)


def alternative():
    # Reuse the same compiled vectorization and every original expression except the YA factor.
    import ast
    source = Path(MODULE.__file__).read_text(encoding="utf8")
    original = "(safe_div(Ehouse, Ehouse + p.EH12, p.eps) ** p.alphaA)"
    replacement = "p.Fref * factor(A_tot/p.Kref, ((PW+PA) if p.demand else (s.P-PK))/p.Lref, Ehouse/p.Eref, p.bk,p.bl,p.be,p.sigma)"
    cls = next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=="RegimeModel")
    node = next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="aux")
    original_ast = ast.parse(original,mode="eval").body
    replacement_ast = ast.parse(replacement,mode="eval").body
    # Obtain pinned canonical substitutions from the same adapter as mr08_batch.
    tree = ast.parse(Path(canonical.__file__).read_text(encoding="utf8"))
    engine = next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="engine")
    declarations = [x for x in engine.body if isinstance(x,(ast.Assign,ast.AugAssign)) and
                    any(isinstance(n,ast.Name) and n.id=="replacements" for n in ast.walk(x.targets[0] if isinstance(x,ast.Assign) else x.target))]
    scope = {"SHARES":canonical.SHARES}
    exec(compile(ast.Module(body=declarations,type_ignores=[]),"<canonical substitutions>","exec"),scope)
    source = Path(MODULE.__file__).read_bytes().decode("utf8")
    for old,new in scope["replacements"]:
        source = canonical.model.replace_once(source,old,new)
    assert sha256(source.encode()).hexdigest()==DIGEST
    assert source.count(original)==1
    tree = ast.parse(source.replace(original,replacement))
    cls = next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="RegimeModel")
    node = next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="aux")
    node.returns = None
    env = AUX.__globals__ | {"factor":factor}
    # The scalar choice of labor proxy is constant over a batch; where is equivalent.
    ast_tree = mr08_batch.ArrayBranches().visit(ast.Module(body=[node],type_ignores=[]))
    exec(compile(ast.fix_missing_locations(ast_tree),"<PF variant aux>","exec"),env)
    return env["aux"]


def instance(configs,h):
    p = NS(**{k:np.array([c["effective_parameters"][k] for c in configs]) for k in configs[0]["effective_parameters"]})
    s = NS(**{k:np.array([c["initial_state"][k] for c in configs]) for k in STATE})
    p.dt = h
    return NS(p=p,s=s)


def load():
    m = read(BASE)
    c = m["configs"]
    assert len(STATE)==16 and len(c)==8840
    lock = read(E/"v8_2_r/manifest.json")
    assert reserve.VERSION==lock["engine"] and DIGEST==lock["engine_hash"]
    assert digest(REF)==read(REF.with_suffix(".json"))["sha256"]
    ids = {}
    for i,r in enumerate(c):
        assert r["model_version"]==reserve.VERSION and r["model_hash"]==DIGEST and r["funding"]=="POLICY_PACKAGE"
        assert r["time_horizon"]==100
        p = round(r["theta_private"]*40)*13+round(r["theta_public"]*40)
        key = (r["regime_id"],int(r["tau_resource0"]),r["world_id"],p)
        assert key not in ids
        ids[key] = i
    assert set(x[1] for x in ids)==set(TAUS)
    return c,ids


def anchors(c,ids):
    out = {}
    error = 0.
    for a,t,w,cell in ids:
        if cell!=0:
            continue
        i = ids[a,t,w,0]
        q = instance([c[i]],H)
        z = AUX(q)
        k,l,e = (float(x[0]) for x in (z["A_tot"],q.s.P-z["PK"],z["Ehouse"]))
        assert min(k,l,e)>0 and z["qR"][0]==1.
        v = float(q.p.alphaA[0]*q.p.EH12[0]/(e+q.p.EH12[0]))
        f = float((e/(e+q.p.EH12[0]))**q.p.alphaA[0])
        key = a,w
        if t==100:
            out[key] = (k,l,e,v,f)
    for a,t,w,cell in ids:
        if cell!=0:
            continue
        q = instance([c[ids[a,t,w,0]]],H)
        z = AUX(q)
        got = (z["A_tot"][0],(q.s.P-z["PK"])[0],z["Ehouse"][0])
        error = max(error,max(abs(np.array(got)-out[a,w][:3])))
    assert error<1e-12
    for k,l,e,be,f in out.values():
        for b in (.05,.15,.25):
            for sig in (.3,.5,.7,1.):
                args = [1.,1.,1.]
                assert abs(factor(*args,b,b,be,sig)-1)<1e-14
                for j,expected in enumerate((b,b,be)):
                    plus,minus = args.copy(),args.copy()
                    plus[j],minus[j] = np.exp(1e-5),np.exp(-1e-5)
                    slope = (np.log(factor(*plus,b,b,be,sig))-np.log(factor(*minus,b,b,be,sig)))/2e-5
                    assert abs(slope-expected)<1e-9
                    plus[j] = 0.
                    assert factor(*plus,b,b,be,sig)==0.
    return out,error


def run(c,ids,anchor,variant,h=H,tech="base",b=.15,sigma=.5,demand=False,trace=False):
    batch = [c[i] for i in ids]
    q = instance(batch,h)
    p,s = q.p,q.s
    aux = AUX if variant=="P0" else ALT
    if variant!="P0":
        values = np.array([anchor[r["regime_id"],r["world_id"]] for r in batch]).T
        p.Kref,p.Lref,p.Eref,p.be,p.Fref = values
        if demand:
            p.Lref = AUX(q)["PW"]+AUX(q)["PA"]
        p.bk = p.bl = b
        p.sigma = 1. if variant=="P1" else sigma
        p.demand = demand
    for k in {"base":(),"labor":("kA","kH","kQ"),"income":("aplhaA","aplhaH","aplhaQ")}[tech]:
        getattr(p,k)[:] *= 1.5
    n = len(ids)
    totals = np.zeros((len(KEYS),n))
    mins = np.full((5,n),np.inf)
    alpha = np.zeros(n)
    events = np.zeros((7,n),int)
    first = np.full((2,n),-1.)
    snaps = []
    worst = 0.
    steps = round(100/h)
    for step in range(steps+1):
        z = aux(q)
        l = s.P-z["PK"]
        ld = z["PW"]+z["PA"]
        if step==0:
            baseline = AUX(q)
            # A fixed base-technology demand anchor deliberately transmits the labor shock at t0.
            if not (demand and tech=="labor"):
                np.testing.assert_allclose(z["YA"],baseline["YA"],atol=1e-12,rtol=0)
            np.testing.assert_array_equal(z["YR"],baseline["YR"])
        obs = z | vars(s) | {"Leff":l,"Ldemand":ld}
        mins = np.minimum(mins,np.stack((z["A_tot"],l,ld,z["Ehouse"],z["Y"])))
        alpha = np.maximum(alpha,z["aplha"])
        if trace and (step%round(.25/h)==0 or step==steps):
            snaps.append(np.stack([obs[k] for k in KEYS]))
        if step==steps:
            break
        caps = (z["ResourceUse_requested"]>z["ResourceUse"],z["Pext_requested"]>z["Pext"])
        for j,cap in enumerate(caps):
            first[j] = np.where((first[j]<0)&cap,step*h,first[j])
        events += np.stack((*caps,z["m"]==p.mmin,z["m"]==p.mmax,z["A_tot"]<=p.eps,
                            z["Ehouse"]==0,z["Y"]==0))
        totals += h*np.stack([obs[k] for k in KEYS])
        spending = sum(z[k] for k in ("TU","SVC","SEC","Itot"))
        revenue = sum(z[k] for k in ("TaxK","TaxW","Rent_pop"))
        checks = {
            "Bg":s.Bg+h*(revenue-np.where(s.Bg>0,spending,0.)),
            "R":s.R-h*z["ResourceUse"],"Ph":s.Ph-h*z["Pext"],
            "A":s.A+h*(z["I_priv_A"]-s.A/p.tauA),
            "A_pop":s.A_pop+h*(z["Itot"]-s.A_pop/p.tauA),
            "H":s.H+h*(z["I_priv_H"]-s.H/p.tauH),"Q":s.Q+h*(z["I_priv_Q"]-s.Q/p.tauQ),
        }
        residuals = [abs(z["Eavail"]-np.maximum(0,z["Enet"]-z["Etech"])).max(),
                     abs(z["Rent"]-sum(z[k] for k in ("TaxK","Div_priv","I_priv","Rent_net"))).max(),
                     abs(z["Y"]-z["YA"]-z["YR"]).max(),max(0.,np.max(h*spending-s.Bg))]
        STEP(q,z)
        residuals.extend(abs(getattr(s,k)-np.maximum(0,v)).max() for k,v in checks.items())
        worst = max(worst,*residuals)
    end = np.stack([getattr(s,k) for k in STATE])
    assert np.isfinite(totals).all() and np.isfinite(end).all()
    assert np.min(mins)>=0 and alpha.max()<1 and worst<1e-9
    return dict(ids=np.array(ids),w0=np.stack((s.U_pop,s.U_elit),axis=1),totals=totals,
                mins=mins,alpha=alpha,events=events,first=first,end=end,worst=np.array(worst),
                snaps=np.array(snaps),fields=KEYS,states=STATE)


ALT = alternative()


def save(label,result):
    np.savez_compressed(OUT/(label+".npz"),**result)


def prepare():
    c,ids = load()
    a,err = anchors(c,ids)
    subset = [i for k,i in ids.items() if k[1] in (25,100,400) and k[3] in CELLS]
    assert len(subset)==288
    p0 = run(c,subset,a,"P0",trace=True)
    ref = np.load(REF)
    delta = float(abs(p0["w0"]-ref["integral"][2,0,0].T[subset]).max())
    stock_delta = float(abs(p0["end"]-ref["end"][:,subset]).max())
    assert max(delta,stock_delta)<1e-9
    q = instance([c[i] for i in subset],H)
    # Independent scalar snapshot comparison, including the actual production outputs.
    production_delta = 0.
    for j in range(len(subset)):
        p = MODULE.Params(**{k:(float(v[j]) if isinstance(v,np.ndarray) else v) for k,v in vars(q.p).items()})
        s = MODULE.State(**{k:float(v[j]) for k,v in vars(q.s).items()})
        exact = MODULE.RegimeModel(p,s).aux()
        for k in ("YA","YR","Y"):
            production_delta = max(production_delta,abs(exact[k]-p0["snaps"][0,KEYS.index(k),j]))
    assert production_delta<1e-12
    save("pilot_P0",p0)
    rows = []
    for (arch,world),(k,l,e,be,f) in a.items():
        for var,b,sig in (("P0",0.,None),("P1",.15,1.),("P2",.15,.5)):
            rows.append(dict(variant=var,archetype=arch,world=world,reference_tau=100,Kref=k,Lref=l,Eref=e,
                             bK=b,bL=b,bE=be,nu=2*b+be if var!="P0" else "",sigma_E=sig,F0_ref=f,
                             L_proxy="P-PK" if var!="P0" else "none"))
    table("V9_PF_PARAMETER_REGISTER.csv",rows)
    write("pre_freeze.json",dict(status="PRE_FREEZE_READY",reference_error=err,w0_error=delta,
          stock_error=stock_delta,scalar_initial_production_error=production_delta,pilot_cells=CELLS,
          b=[.05,.15,.25],sigma_E=[.3,.5,.7],limit_test=.999,primary_L="P-PK",
          secondary_L="PW+PA",source_sha256=digest(Path(__file__)),pilot_indices=subset))
    return c,ids,a,subset


if __name__=="__main__":
    c,ids,a,subset = prepare()
    for v in ("P1","P2"):
        z = run(c,subset,a,v,trace=True)
        save("pilot_"+v,z)
        print(v,z["mins"].min(1),z["events"].sum(1),z["worst"],flush=True)

