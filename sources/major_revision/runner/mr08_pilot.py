"""Locked DEVELOPMENT_ONLY full-grid pilot, binary evidence and replay."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter
import numpy as np
from . import canonical, paired, reserve, mr08_batch

HERE=Path(__file__).resolve().parents[1]
OUT=HERE/"evidence/mr08"
GRID=[(i/40,j/40) for i in range(17) for j in range(13)]
SUB=[(0.,0.),(.1,.15),(.125,.15),(.4,.3)]
TAUS=(25,50,100,200,400)
DT=(.125,.0625,.03125)
FULL=paired.draw_worlds(808,4)
DIAG={f"diag-{i:03}":next(iter(paired.draw_worlds(80801+i,1).values())) for i in range(24)}
for w in (*FULL.values(),*DIAG.values()):
    w["R0"]=3.  # Adapter anchor only. No variation or inferential role in reserve size.
DESIGN={"label":paired.LABEL,"schema":"MR08/1","full_seed":808,"diagnostic_seed_start":80801,
        "full_worlds":FULL,"diagnostic_worlds":DIAG,"grid":GRID,"subgrid":SUB,"tau":TAUS,
        "steps":DT,"holdout_step":.015625,"eps":.005,"delta":.025,
        "primary":"A1_EXPECTED_W0_INTEGRAL_100","policy":"POLICY_PACKAGE",
        "numerical_margin":"2 * maximum of last two contrast changes",
        "audit_dtype":"Float64","confirmatory_enabled":False}

def hashes():
    return {f:sha256((HERE/f).read_bytes()).hexdigest() for f in (
        "runner/mr08_pilot.py","runner/mr08_batch.py","runner/reserve.py","runner/canonical.py",
        "runner/paired.py","runner/model.py","measurement/family.py","measurement/scorers.py")}

def cases(worlds, cells, taus=TAUS, policy="POLICY_PACKAGE"):
    module=mr08_batch.KERNEL[0]
    for world,params in worlds.items():
        anchors={}
        for base in canonical.configurations({world:params},[(0.,.1)],policy=policy):
            # Funding is always relative to the registered archetype base shares.
            archetype=canonical.archetypes(module)[base["regime_id"]]
            for tau in taus:
                anchor=reserve.configuration(base,years=tau)
                if anchors.setdefault(tau,anchor["Eg_reference"])!=anchor["Eg_reference"]:
                    raise RuntimeError("Mismatched gross-energy reference")
                for private,public in cells:
                    p=module.Params(**(anchor["effective_parameters"]|{k:archetype[k] for k in canonical.SHARES}))
                    p.theta_priv_inv=private
                    canonical.paired.spend(module,p,public,policy)
                    cfg=anchor|{"theta_private":private,"theta_public":public,
                                "effective_parameters":vars(p).copy()}
                    cfg.pop("run_id")
                    yield cfg|{"run_id":paired.fingerprint(cfg)}


def retime(config,dt):
    cfg=config|{"dt":dt,"effective_parameters":config["effective_parameters"]|{"dt":dt}}
    cfg.pop("run_id")
    return cfg|{"run_id":paired.fingerprint(cfg)}


def record(name,configs,dts, *, full=False):
    manifests=[]
    if not (OUT/f"{name}.manifest.json").exists():
        paired.write_json(OUT/f"{name}.manifest.json",{"label":paired.LABEL,"schema":"MR08-config/1",
                        "mode":"FULL_AUDIT_TRAJECTORY" if full else "VERIFIED_SUMMARY",
                        "configs":configs,"dt":dts,"configuration_hash":paired.fingerprint(configs)})
    for dt in dts:
        target=OUT/f"{name}_{dt}.npz"
        if target.exists():
            continue
        start=perf_counter()
        result=mr08_batch.simulate(configs,dt,full=full)
        rows=result.pop("rows")
        if full:
            result["trajectory_fields"]=list(rows[0])
            result["trajectory"]=np.stack([np.stack(list(row.values())) for row in rows])
        elapsed=perf_counter()-start
        start=perf_counter()
        tmp=target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**result)
        tmp.replace(target)
        writing=perf_counter()-start
        start=perf_counter()
        with np.load(target,allow_pickle=False) as check:
            for key,value in result.items():
                if not np.array_equal(check[key],np.asarray(value)):
                    raise RuntimeError(f"Serialization drift: {key}")
        reading=perf_counter()-start
        report={"label":paired.LABEL,"mode":"FULL_AUDIT_TRAJECTORY" if full else "VERIFIED_SUMMARY",
                "path":target.name,"sha256":sha256(target.read_bytes()).hexdigest(),"bytes":target.stat().st_size,
                "sim_seconds":elapsed,"write_seconds":writing,"read_seconds":reading,"runs":len(configs)}
        paired.write_json(target.with_suffix(".json"),report)
        print(name,dt,len(configs),round(elapsed,2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock=DESIGN|{"implementation_sha256":hashes(),"python":platform.python_version(),"numpy":np.__version__}
    lock=json.loads(json.dumps(lock))
    path=OUT/"design_lock.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8"))!=lock:
        raise RuntimeError("Pilot lock differs")
    if not path.exists():
        paired.write_json(path,lock)
    if args.replay:
        cfg=list(cases({"anchor":next(iter(FULL.values()))},[(.1,.15)],(25,100)))
        batch=mr08_batch.simulate(cfg,.03125)
        for i,c in enumerate(cfg):
            direct=reserve.run(retime(c,.03125))
            last=direct["trajectory"][-1]
            for field in ("R","Ph","Bg","U_pop","U_elit"):
                j=batch["state_fields"].index(field)
                np.testing.assert_allclose(last[field],batch["end"][j,i],rtol=5e-12,atol=5e-12)
        print("Independent scalar replay verified for four anchor trajectories.")
        return
    record("full",list(cases(FULL,GRID)),DT)
    record("diagnostic",list(cases(DIAG,SUB)),DT+(.015625,))
    record("stress",list(cases(FULL,[(.1,.15),(.125,.15)],(37.5,43.75,47.5))),DT+(.015625,))
    record("tu",list(cases(DIAG,SUB,policy="TU_OFFSET")),(.03125,))
    record("audit",list(cases({"anchor":next(iter(FULL.values()))},[(.1,.15)],(25,100))),(.03125,),full=True)

if __name__=="__main__":
    main()
