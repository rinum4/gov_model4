"""Run the predeclared full and targeted grids after the pilot gate."""
import numpy as np
from run import *

c,ids = load()
a,_ = anchors(c,ids)
assert read(OUT/"pre_freeze.json")["status"]=="PRE_FREEZE_READY"
for v in ("P0","P1","P2"):
    with np.load(OUT/f"pilot_{v}.npz") as p:
        assert p["worst"]<1e-9 and p["mins"][:3].min()>0
        assert np.array_equal(p["events"][5],p["events"][6])
full = list(ids.values())
tech_ids = [i for k,i in ids.items() if k[1] in (100,400)]
small = [i for k,i in ids.items() if k[1] in (25,100,400) and k[3] in (0,13,52,65,78,66,14)]
for v in ("P0","P1","P2"):
    if not (OUT/(v+"_base.npz")).exists():
        save(v+"_base",run(c,full,a,v))
    print(v,"base",flush=True)
    for tech in ("labor","income"):
        if not (OUT/(v+"_"+tech+".npz")).exists():
            save(v+"_"+tech,run(c,tech_ids,a,v,tech=tech))
    print(v,"tech",flush=True)
    if v=="P0":
        continue
    for b in (.05,.25):
        save(v+f"_b{b}",run(c,small,a,v,b=b))
    for tech in ("base","labor","income"):
        save(v+"_demand_"+tech,run(c,[i for i in small if int(c[i]["tau_resource0"]) in (100,400)],
                                   a,v,tech=tech,demand=True))
    if v=="P2":
        for sigma in (.3,.7,.999):
            save(v+f"_sigma{sigma}",run(c,small,a,v,sigma=sigma,trace=sigma==.999))
        save("P1_limit_comparator",run(c,small,a,"P1",trace=True))
    print(v,"sensitivity",flush=True)

