"""Vectorized Euler using the pinned scalar equations. MR-0.8 development only."""
import ast
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from . import canonical, model


class ArrayBranches(ast.NodeTransformer):
    def visit_If(self, node):
        if node.orelse or len(node.body)!=1 or not isinstance(node.body[0],ast.Assign):
            raise ValueError("Unsupported scalar branch")
        assignment=node.body[0]
        target=assignment.targets[0]
        previous=ast.Name(id=target.id,ctx=ast.Load())
        assignment.value=ast.Call(func=ast.Name(id="where",ctx=ast.Load()),
                                  args=[node.test,assignment.value,previous],keywords=[])
        return self.generic_visit(assignment)

    def visit_IfExp(self,node):
        return self.generic_visit(ast.Call(func=ast.Name(id="where",ctx=ast.Load()),
                                          args=[node.test,node.body,node.orelse],keywords=[]))


def kernel():
    # Recover the declared substitutions without changing the historical source or its hash.
    tree=ast.parse(Path(canonical.__file__).read_text(encoding="utf-8"))
    engine=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="engine")
    declarations=[n for n in engine.body if isinstance(n,(ast.Assign,ast.AugAssign)) and (
        any(isinstance(t,ast.Name) and t.id=="replacements" for t in n.targets)
        if isinstance(n,ast.Assign) else isinstance(n.target,ast.Name) and n.target.id=="replacements")]
    scope={"SHARES":canonical.SHARES}
    exec(compile(ast.Module(body=declarations,type_ignores=[]),"<pinned substitutions>","exec"),scope)
    source=model.LEGACY_PATH.read_bytes().decode("utf-8")
    for old,new in scope["replacements"]:
        source=model.replace_once(source,old,new)
    module,digest,_=canonical.engine()
    if sha256(source.encode()).hexdigest()!=digest:
        raise RuntimeError("Batch equations differ from canonical engine")
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=="RegimeModel")
    aux,step=[next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==key) for key in ("aux","step")]
    # Only a cached aux and omission of the unused scalar step return change the execution path.
    assert ast.unparse(step.body[2])=="a = self.aux()" and isinstance(step.body[-1],ast.Return)
    step.args.args.append(ast.arg(arg="a"))
    step.body=step.body[:2]+step.body[3:-2]
    for f in (aux,step):
        f.returns=None
    prog=ast.fix_missing_locations(ArrayBranches().visit(ast.Module(body=[aux,step],type_ignores=[])))
    env={"max":np.maximum,"min":np.minimum,"where":np.where,"clamp":np.clip,
         "math":SimpleNamespace(exp=np.exp),
         "safe_div":lambda a,b,eps=1e-9:a/np.where(np.abs(b)>eps,b,eps)}
    exec(compile(prog,"<vectorized pinned model>","exec"),env)
    return module,env["aux"],env["step"]


def simulate(configs, dt, *, full=False):
    module,aux,step=KERNEL
    names=[f.name for f in fields(module.State)]
    arr=lambda values:np.asarray(values,dtype=np.float64)
    p=SimpleNamespace(**{key:arr([c["effective_parameters"][key] for c in configs])
                         for key in configs[0]["effective_parameters"]})
    p.dt=dt
    initial={key:arr([c["initial_state"][key] for c in configs]) for key in names}
    s=SimpleNamespace(**{key:v.copy() for key,v in initial.items()})
    instance=SimpleNamespace(p=p,s=s)
    n=len(configs)
    first_cap=np.full(n,-1.)
    first_ph=np.full(n,-1.)
    collapse=np.full(n,-1.)
    balance=np.zeros((2,n))
    totals=np.zeros((3,4,2,n))
    vector_keys=("cm","food_pc","yy_elit","T","C","SEC","SEC_core","Y","P")
    vector=np.zeros((len(vector_keys)+2,n))
    minima=np.stack([s.R,s.Ph,s.Bg])
    feasible=np.ones(n,dtype=bool)
    summaries=[]
    rows=[]
    steps=round(100/dt)
    with np.errstate(over="raise",divide="raise",invalid="raise"):
        for i in range(steps+1):
            t=i*dt
            a=aux(instance)
            if i==0:
                if not (np.all(a["qR"]==1.) and np.array_equal(a["Eg_requested"],arr([c["Eg_reference"] for c in configs]))):
                    raise RuntimeError("Resource reference mismatch")
            w=np.stack(((a["welfare_flow"],a["elite_flow"]),
                        (a["welfare_flow"]-p.ww_c*(1-s.C),a["elite_flow"]+p.wc*s.C),
                        (a["welfare_flow"]+p.ww_cr*a["CollapseRisk"],a["elite_flow"]+p.wr*a["CollapseRisk"]),
                        (a["welfare_flow"],a["elite_flow"]+p.wy*a["I_priv"]/((a["PK"]+p.eps)*p.yy_elit0))))
            minima=np.minimum(minima,np.stack([s.R,s.Ph,s.Bg]))
            if full:
                rows.append({**{k:np.broadcast_to(v,(n,)).copy() for k,v in a.items()},
                             **{k:getattr(s,k).copy() for k in names}})
            if t in (25,50,100):
                summaries.append((totals.copy(),w.copy(),np.concatenate((vector/i,minima.copy(),feasible[None,:]))))
            if i==steps:
                break
            cap=a["ResourceUse_requested"]>a["ResourceUse"]*(1+1e-12)
            ph=a["Pext_requested"]>a["Pext"]*(1+1e-12)
            first_cap=np.where((first_cap<0)&cap,t,first_cap)
            first_ph=np.where((first_ph<0)&ph,t,first_ph)
            collapse=np.where((collapse<0)&(a["Y"]==0.),t,collapse)
            balance+=dt*np.stack((a["ResourceUse"],a["Pext"]))
            feasible &= ((dt*a["ResourceUse"]<=s.R+4*np.spacing(s.R)) &
                         (dt*a["Pext"]<=s.Ph+4*np.spacing(s.Ph)) &
                         (dt*(a["TU"]+a["SVC"]+a["SEC"]+a["Itot"])<=s.Bg+4*np.spacing(s.Bg)))
            vector+=np.stack([getattr(s,k) if k in ("T","C","P") else a[k] for k in vector_keys]
                             +[a["Enet"]<a["Eneed"],a["food_pc"]<p.food_pc0])
            for j,r in enumerate((0.,.01,.03)):
                totals[j]+=dt*np.exp(-r*t)*w
            step(instance,a)
    end={key:getattr(s,key) for key in names}
    return {"integral":np.stack([x[0] for x in summaries]),"terminal":np.stack([x[1] for x in summaries]),
            "outcomes":np.stack([x[2] for x in summaries]),
            "initial":np.stack(list(initial.values())), "end":np.stack(list(end.values())),
            "events":np.stack((first_cap,first_ph,collapse,*balance,
                               initial["R"]-end["R"]-balance[0],initial["Ph"]-end["Ph"]-balance[1])),
            "state_fields":names,"outcome_fields":[*vector_keys,"energy_shortfall","food_shortfall","min_R","min_Ph","min_Bg","feasible"],
            "rows":rows}


KERNEL=kernel()
