"""Rebuild policy-level contrasts, Pareto sets and selected refinement diagnostics."""
from run import *
from collections import defaultdict


def frontier(y):
    return ~(np.all(y[:,None,:]>=y[None,:,:],axis=2)&np.any(y[:,None,:]>y[None,:,:],axis=2)).any(axis=0)


def arrays(path):
    with np.load(path) as z:
        return dict(z)


def build(c,ids,refine=False):
    inverse = {i:k for k,i in ids.items()}
    panel,surfaces = [],[]
    near = set()
    for v in ("P0","P1","P2"):
        base = arrays(OUT/(v+"_base.npz"))
        base_rows = {int(i):j for j,i in enumerate(base["ids"])}
        for tech in ("base","labor","income"):
            z = arrays(OUT/(v+"_"+tech+".npz")) if tech!="base" else base
            pos = {int(i):j for j,i in enumerate(z["ids"])}
            p0 = arrays(OUT/("P0_"+tech+".npz"))
            assert np.array_equal(p0["ids"],z["ids"])
            blocks = sorted(set(inverse[i][:2] for i in pos))
            for a,t in blocks:
                ix = np.array([[ids[a,t,f"world-{w:03}",j] for j in range(221)] for w in range(4)])
                lookup = np.vectorize(pos.__getitem__)(ix)
                y = z["w0"][lookup]
                y0 = p0["w0"][lookup]
                j = y-y[:,:1]
                avg = y.mean(0)
                m = j.mean(0)
                change = y-base["w0"][np.vectorize(base_rows.__getitem__)(ix)]
                tech_mean = change.mean(0)
                f,f0 = frontier(avg),frontier(y0.mean(0))
                win = (m>0).all(1)
                all_win = (j>0).all((0,2))
                best = avg.argmax(0)
                pbest = y0.mean(0).argmax(0)
                surfaces.append(dict(variant=v,tech=tech,arch=a,tau=t,pareto=int(f.sum()),
                    pareto_ids=";".join(map(str,np.flatnonzero(f))),jaccard=(f&f0).sum()/(f|f0).sum(),
                    n_joint=int(win.sum()),joint_ids=";".join(map(str,np.flatnonzero(win))),
                    n_all=int(all_win.sum()),all_ids=";".join(map(str,np.flatnonzero(all_win))),
                    pop_best=int(best[0]),owners_best=int(best[1]),
                    regret_pop_at_P0_best=avg[best[0],0]-avg[pbest[0],0],
                    regret_owners_at_P0_best=avg[best[1],1]-avg[pbest[1],1],
                    reverse_regret_pop=y0.mean(0)[pbest[0],0]-y0.mean(0)[best[0],0],
                    reverse_regret_owners=y0.mean(0)[pbest[1],1]-y0.mean(0)[best[1],1],
                    tech_pp=int(((tech_mean>0).all(1)).sum()),tech_nn=int(((tech_mean<0).all(1)).sum()),
                    tech_np=int(((tech_mean[:,0]<0)&(tech_mean[:,1]>0)).sum()),
                    tech_pn=int(((tech_mean[:,0]>0)&(tech_mean[:,1]<0)).sum()),
                    tech_pop_min=float(tech_mean[:,0].min()),tech_pop_max=float(tech_mean[:,0].max()),
                    tech_owners_min=float(tech_mean[:,1].min()),tech_owners_max=float(tech_mean[:,1].max()),
                    tech_Y_min=float((z["totals"][KEYS.index("Y"),lookup]-base["totals"][KEYS.index("Y"),np.vectorize(base_rows.__getitem__)(ix)]).mean(0).min()),
                    tech_Y_max=float((z["totals"][KEYS.index("Y"),lookup]-base["totals"][KEYS.index("Y"),np.vectorize(base_rows.__getitem__)(ix)]).mean(0).max()),
                    max_alpha=float(z["alpha"][lookup].max()),min_X=float(z["mins"][0,lookup].min()),
                    R_cap_steps=int(z["events"][0,lookup].sum()),Ph_cap_steps=int(z["events"][1,lookup].sum()),
                    m_saturation_fraction=float(z["events"][2:4,lookup].sum()/(4*221*3200))))
                # Select closest sign-bearing cells, adjacent frontier candidates and benchmark policies.
                # This ranks checks and does not modify strict positivity or dominance.
                check = {0,13,52,65,78}
                for arr in (m,j.reshape(4,221,2)[0],*j[1:]):
                    check.update((np.argsort(abs(arr[1:]),axis=0)[:2]+1).ravel())
                if tech!="base":
                    for arr in (tech_mean,*change):
                        check.update(np.argsort(abs(arr),axis=0)[:2].ravel())
                if f.any() and (~f).any():
                    near_front = np.flatnonzero(~f)
                    distances = abs(avg[near_front,None]-avg[None,f]).max(2).min(1)
                    check.update(near_front[np.argsort(distances)[:2]])
                    ordered = np.flatnonzero(f)[np.argsort(avg[f,0])]
                    if len(ordered)>1:
                        edge = np.argmin(abs(np.diff(avg[ordered],axis=0)).min(1))
                        check.update(ordered[edge:edge+2])
                for cell in check:
                    near.add((v,tech,a,t,int(cell)))
                    if tech!="base":
                        near.add((v,"base",a,t,int(cell)))
                for w in range(4):
                    fw = frontier(y[w])
                    for cell in range(221):
                        q = lookup[w,cell]
                        i = ix[w,cell]
                        panel.append(dict(variant=v,tech=tech,arch=a,tau=t,world=f"world-{w:03}",cell=cell,
                             private=cell//13/40,public=cell%13/40,source_id=c[i]["run_id"],W0_pop=y[w,cell,0],
                             W0_owners=y[w,cell,1],J_pop=j[w,cell,0],J_owners=j[w,cell,1],
                             T_pop=change[w,cell,0],T_owners=change[w,cell,1],
                             structural_pop=y[w,cell,0]-y0[w,cell,0],structural_owners=y[w,cell,1]-y0[w,cell,1],
                             pareto_world=int(fw[cell]),pareto_mean=int(f[cell]),mean_win=int(win[cell]),
                             all_world_win=int(all_win[cell]),max_alpha=z["alpha"][q],first_R_cap=z["first"][0,q],
                             first_Ph_cap=z["first"][1,q],
                             **{k:z["events"][r,q] for r,k in enumerate(("R_cap_steps","Ph_cap_steps","m_low_steps","m_high_steps","capital_guard_steps","E_zero_steps","Y_zero_steps"))},
                             **{f"min_{k}":z["mins"][r,q] for r,k in enumerate(("X","L","L_demand","E","Y"))},
                             **{f"int_{k}":z["totals"][r,q] for r,k in enumerate(KEYS)},
                             **{f"end_{k}":z["end"][r,q] for r,k in enumerate(STATE)}))
    table("V9_PF_POLICY_LEVEL.csv",panel)
    table("V9_PF_SURFACES.csv",surfaces)
    write("refinement_design.json",sorted(near))
    return near


def numerical(c,ids,near):
    a,_ = anchors(c,ids)
    details = []
    selections = defaultdict(set)
    for v,tech,arch,t,cell in near:
        selections[v,tech].add((arch,t,cell))
    results = {}
    for (v,tech),sel in selections.items():
        subset = [ids[arch,t,f"world-{w:03}",cell] for arch,t,cell in sorted(sel) for w in range(4)]
        fine = run(c,subset,a,v,h=H/2,tech=tech)
        save(v+"_"+tech+"_half",fine)
        coarse = arrays(OUT/(v+"_"+tech+".npz"))
        results[v,tech] = ({int(i):coarse["w0"][j] for j,i in enumerate(coarse["ids"])},
                           {int(i):fine["w0"][j] for j,i in enumerate(subset)})
    quarters = defaultdict(set)
    for (v,tech),sel in selections.items():
        for arch,t,cell in sorted(sel):
            subset = [ids[arch,t,f"world-{w:03}",cell] for w in range(4)]
            base = [ids[arch,t,f"world-{w:03}",0] for w in range(4)]
            for kind in (("J",) if tech=="base" else ("J","T")):
                dst = results[v,tech]
                src = results[v,"base"] if kind=="T" else dst
                ctr = subset if kind=="T" else base
                d = np.array([[x[i]-y[j] for i,j in zip(subset,ctr)] for x,y in zip(dst,src)])
                d = np.concatenate((d,d.mean(axis=1,keepdims=True)),axis=1)
                if t<=50 or np.any(d[0]*d[1]<0):
                    quarters[v,tech].add((arch,t,cell))
                    quarters[v,tech].add((arch,t,0))
                    if kind=="T":
                        quarters[v,"base"].add((arch,t,cell))
                for w in range(5):
                    for g in range(2):
                        u,f=d[:,w,g]
                        details.append(dict(variant=v,tech=tech,arch=arch,tau=t,cell=cell,contrast=kind,
                            world=w if w<4 else "mean4",group=g,coarse=u,half=f,quarter="",
                            status="sign_robust" if u*f>0 else "zero_control" if u==f==0 else "numerically_ambiguous"))
    # Refine resource and sign-sensitive selected cells one more level.
    qout = {}
    for (v,tech),sel in quarters.items():
        subset = [ids[arch,t,f"world-{w:03}",cell] for arch,t,cell in sorted(sel) for w in range(4)]
        q = run(c,subset,a,v,h=H/4,tech=tech)
        save(v+"_"+tech+"_quarter",q)
        qout[v,tech] = {i:q["w0"][j] for j,i in enumerate(subset)}
    for row in details:
        v,tech,arch,t,cell,kind,w,g = (row[k] for k in ("variant","tech","arch","tau","cell","contrast","world","group"))
        dst = qout.get((v,tech),{})
        src = qout.get((v,"base"),{}) if kind=="T" else dst
        worlds = range(4) if w=="mean4" else (w,)
        i = [ids[arch,t,f"world-{n:03}",cell] for n in worlds]
        j = i if kind=="T" else [ids[arch,t,f"world-{n:03}",0] for n in worlds]
        if all(k in dst for k in i) and all(k in src for k in j):
            q = float(np.mean([dst[k][g]-src[l][g] for k,l in zip(i,j)]))
            row["quarter"]=q
            if np.sign(q)!=np.sign(row["half"]):
                row["status"]="numerically_ambiguous"
    table("V9_PF_REFINEMENT.csv",details)


if __name__=="__main__":
    c,ids = load()
    near = build(c,ids)
    numerical(c,ids,near)

