"""V9-muU-GRAD-01 analysis, refinements, and auditable tabular exports."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from .run import (P,E,ROOT,H,GRID,BLOCKS,ST,EPS,contexts,path,load,dump,read,simulate,dig,require)

def flags(x): return (x>0).all(axis=-1)
def sign(x): return np.sign(x).astype(int)
def name(b): return f"{'market' if b<2 else 'coord'}{BLOCKS[b][1]}"
def count(w):
    v=w.mean(axis=1)
    j=v-v[:,:1]
    t=v[1]-v[0]
    return (*map(int,flags(j).sum(axis=1)),int(flags(t).sum()))

def coarse():
    return {i/10:load(path(i/10)) for i in range(11)}

def prepare():
    z=coarse()
    plan=[]
    for b in range(4):
        for i in range(10):
            a,d=count(z[i/10]["w0"][:,b]),count(z[(i+1)/10]["w0"][:,b])
            # Count change in either investment arm, or a technology presence transition.
            if a[:2]!=d[:2] or bool(a[2])!=bool(d[2]):
                plan.extend((b,(4*i+j)/40) for j in (1,2,3))
    dump(P/"refinement_design.json",plan)
    print("refinement blocks",len(plan),flush=True)

def panels():
    base=coarse()
    groups=[{r: {k:z[k][:,b] for k in ("w0","stats","metrics","initial","ledger")}|
                  {"ids":z["ids"][b],"steps":z["steps"],"stage":"MAIN"}
             for r,z in base.items()} for b in range(4)]
    for b,r in read(P/"refinement_design.json"):
        z=load(path(r,b))
        groups[b][r]=z|{"stage":"EXPLORATORY_REFINEMENT"}
    return groups

def front(v):
    d=v[:,None]-v[None,:]
    return np.flatnonzero(~((d>=0).all(axis=-1)&(d>0).any(axis=-1)).any(axis=0))

def csv_writer(f,keys):
    s=f.open("w",encoding="utf8",newline="")
    w=csv.DictWriter(s,fieldnames=keys)
    w.writeheader()
    return s,w

def candidates(groups):
    out={}
    for b,g in enumerate(groups):
        prev=np.zeros((3,221),bool)
        previous_r=None
        for r,z in sorted(g.items()):
            w=z["w0"]; v=w.mean(axis=1)
            j=v-v[:,:1]; t=v[1]-v[0]
            profiles=np.concatenate((j,t[None]))
            pos=flags(profiles)
            pos[:2,0]=False
            inds=set()
            for i,q in enumerate(profiles):
                score=q.min(axis=1)
                valid=np.arange(221) if i==2 else np.arange(1,221)
                for is_pos in (False,True):
                    order=valid[(score[valid]>0)==is_pos]
                    if len(order): inds.add(int(order[np.argmin(abs(score[order]))]))
                inds.update(np.flatnonzero(pos[i]&~prev[i]).tolist())
                # Also track changes in all-world investment status.
                if i<2:
                    per=w[i]-w[i,:,:1]
                    all_pos=flags(per).all(axis=0)
                    old=np.zeros(221,bool) if r==min(g) else last_world[i]
                    inds.update(np.flatnonzero(all_pos!=old).tolist())
                    if i==0: now=[]
                    now.append(all_pos)
            last_world=now
            changed=set(np.flatnonzero((pos!=prev).any(axis=0)).tolist())
            if previous_r is not None:
                out[b,previous_r]=sorted(set(out[b,previous_r])|changed)
                inds.update(changed)
            prev=pos
            out[b,r]=sorted(inds)
            previous_r=r
    return out

def contrasts(w):
    return np.concatenate((w-w[:,:,:1],(w[1]-w[0])[None]),axis=0)

def numerical(groups):
    c,ids,_,_=contexts()
    choices=candidates(groups)
    dump(P/"numerical_design.json",[dict(block=b,rho=r,cells=i) for (b,r),i in sorted(choices.items())])
    records=[]
    pending={k:set(v) for k,v in choices.items()}
    for h in (H/2,H/4,H/8):
        flat=[]; rr=[]; jobs=[]
        for (b,r),cells in sorted(pending.items()):
            if not cells: continue
            sel=[0,*sorted(cells-{0})]
            current=ids[b][:,sel].ravel()
            start=len(flat)
            flat.extend(current); rr.extend([r]*len(current))
            jobs.append((b,r,sel,start,len(flat)))
        if not flat: continue
        file=P/f"numerical_h{h}.npz"
        if file.exists():
            result=load(file)
            np.testing.assert_array_equal(result["ids"],flat)
            np.testing.assert_array_equal(result["rho"],rr)
        else:
            result=simulate(c,np.array(flat),np.array(rr),h)
            np.savez_compressed(file,**result)
        require(result["ledger"].max()<1e-9 and float(result["max_budget_excess"])<1e-9,"numerical ledger")
        lookup={(q["block"],q["rho"],q["cell"]):q for q in records if q["h"]==2*h}
        for b,r,sel,start,end in jobs:
            fine=result["w0"][:,start:end].reshape(2,4,len(sel),2)
            coarse_w=groups[b][r]["w0"][:,:,sel]
            fd=contrasts(fine); cd=contrasts(coarse_w)
            nxt=set()
            for i,k in enumerate(sel):
                if k not in pending[b,r]: continue
                f=fd[:,:,i]
                p=cd[:,:,i] if h==H/2 else np.array(lookup[b,r,k]["fine"])
                fm=f.mean(axis=1); pm=p.mean(axis=1)
                active=np.array([k!=0,k!=0,True])
                material=lambda a,d: ((sign(a)!=sign(d)) | ((abs(a-d)>=.5*abs(a)) &
                                      (abs(a-d)>1e-12)))
                touched=material(f,p)[active].any() or material(fm,pm)[active].any()
                change=(sign(fm[active])!=sign(pm[active])).any() or (sign(f[active])!=sign(p[active])).any()
                joint_change=bool((flags(fm)[active]!=flags(pm)[active]).any())
                if touched: nxt.add(k)
                sstat=result["stats"][:,start:end].reshape(2,4,len(sel),len(ST))[:,:,i]
                records.append(dict(block=b,rho=r,cell=k,h=h,fine=f.tolist(),
                    previous=p.tolist(),mean=fm.tolist(),mean_previous=pm.tolist(),
                    unresolved=bool(touched),sign_change=bool(change),joint_change=joint_change,
                    stats=sstat.tolist()))
            pending[b,r]=nxt
        print("numerical",h,len(flat),flush=True)
    dump(P/"numerical.json",records)


def reporting(groups):
    pfields=["level","block","tau","rho","stage","lambda","cell","private","public","world",
             "source_id","run_id","w0_pop","w0_owners","j_pop","j_owners","t_pop","t_owners",
             "frontier","j_joint","t_joint","j_all_worlds"]
    sf=["block","tau","rho","stage","lambda","N_inv","N_tech","N_inv_all_worlds","N_tech_all_worlds","frontier_n",
        "frontier_cells","jaccard_to_rho1","peak_pop","peak_owners","cross_regret_pop_fixed",
        "cross_regret_owners_fixed","J_pop_min_norm","J_pop_max_norm","J_owners_min_norm",
        "J_owners_max_norm","near_zero","upper_saturation","lower_saturation","alpha_max","X_min",
        "R_cap_trajectories","Ph_cap_trajectories","alpha_ge1_points","wage_negative_points","guard_points"]
    manifest=read(P/"V9_MU_GRADIENT_DESIGN.json")
    source=manifest["source_ids"]
    _,ids,_,_=contexts()
    index={int(i):s for i,s in zip(ids.ravel(),source)}
    f,wr=csv_writer(P/"V9_MU_GRADIENT_POLICY_LEVEL.csv",pfields)
    g,ws=csv_writer(P/"V9_MU_GRADIENT_SURFACES.csv",sf)
    results=[]
    try:
        for b,group in enumerate(groups):
            ref=group[1]["w0"].mean(axis=1)
            ranges=np.ptp(ref[0],axis=0)
            for r,z in sorted(group.items()):
                w=z["w0"]; v=w.mean(axis=1); jd=w-w[:,:,:1]; td=w[1]-w[0]
                j=v-v[:,:1]; t=v[1]-v[0]; st=z["stats"]
                for k,lam in enumerate((1.,1.5)):
                    frontiers=[set(front(a)) for a in w[k]]
                    ft=set(front(v[k]))
                    rt=set(front(ref[k]))
                    peaks=v[k].argmax(axis=0)
                    cross=(v[k].max(axis=0)-v[k][peaks[::-1],np.arange(2)])/ranges
                    joint=flags(j[k]); alljoint=flags(jd[k]).all(axis=0)
                    tpos=flags(t)
                    cand=np.flatnonzero(joint)
                    ws.writerow(
                         dict(zip(sf,[name(b),BLOCKS[b][1],r,z["stage"],lam,int(joint.sum()),int(tpos.sum()),
                            int(alljoint.sum()),int(flags(td).all(axis=0).sum()),len(ft),";".join(map(str,sorted(ft))),len(ft&rt)/len(ft|rt),
                            *map(int,peaks),*map(float,cross),j[k,:,0].min()/ranges[0],j[k,:,0].max()/ranges[0],
                            j[k,:,1].min()/ranges[1],j[k,:,1].max()/ranges[1],
                            int((abs(j[k,1:])<=EPS).any(axis=1).sum()),
                            st[k,...,3].sum()/(884*int(z["steps"])),st[k,...,2].sum()/(884*int(z["steps"])),
                            st[k,...,4].max(),st[k,...,5].min(),int((st[k,...,6]>0).sum()),
                            int((st[k,...,7]>0).sum()),*map(int,st[k,...,[8,9,12]].sum(axis=(1,2)))])))
                    results.append(dict(block=b,rho=r,lambda_=lam,N_inv=int(joint.sum()),N_tech=int(tpos.sum()),
                         N_inv_all_worlds=int(alljoint.sum()),N_tech_all_worlds=int(flags(td).all(axis=0).sum()),inv=cand.tolist(),all_worlds=np.flatnonzero(alljoint).tolist(),
                         tech=np.flatnonzero(tpos).tolist(),front=sorted(map(int,ft)),peaks=peaks.tolist(),
                         fixed_ranges=ranges.tolist(),minima={str(i):jd[k,:,i].min(axis=0).tolist() for i in cand}))
                    for q in range(5):
                        mean=q==4
                        ww=v[k] if mean else w[k,q]
                        jj=j[k] if mean else jd[k,q]
                        tt=t if mean else td[q]
                        ff=ft if mean else frontiers[q]
                        for i,(a,pub) in enumerate(GRID):
                            sid="" if mean else index[int(z["ids"][q,i])]
                            rid=f"GRAD-b{b}-r{r:.3f}-l{lam:.1f}-w{q}-p{i:03d}"
                            wr.writerow(dict(zip(pfields,["mean4" if mean else "world",name(b),BLOCKS[b][1],
                                r,z["stage"],lam,i,a,pub,"mean4" if mean else f"world-{q:03d}",sid,rid,
                                *ww[i],*jj[i],*tt[i],int(i in ff),int(flags(jj[i])),int(flags(tt[i])),int(alljoint[i])])))
    finally:
        f.close();g.close()
    dump(P/"results.json",results)

def main():
    mode=sys.argv[1]
    if mode=="prepare": prepare()
    elif mode=="report": reporting(panels())
    elif mode=="numerical": numerical(panels())
    else: raise ValueError(mode)

if __name__=="__main__":main()

