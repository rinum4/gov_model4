"""Energy-equivalent coordinate adapter for the pinned MR-0.6 gross engine."""
from copy import deepcopy
from math import isfinite
from . import canonical, paired

VERSION = "CANONICAL-CANDIDATE/0.2.1"
CLOCKS = (.25,.125,.0625,.03125)


def rehash(config):
    return config | {"initial_state_hash":paired.fingerprint(config["initial_state"])}


def gross_run(base, scale=1., *, initial_fraction=1., dt=None):
    if not isfinite(scale) or scale <= 0. or not 0. <= initial_fraction <= 1.:
        raise ValueError("Invalid resource transformation")
    cfg = deepcopy(base)
    p = cfg["effective_parameters"]
    p["R0"] *= scale
    p["kR_gross"] *= scale
    cfg["initial_state"]["R"] = p["R0"]*initial_fraction
    if dt is not None:
        if dt not in CLOCKS:
            raise ValueError("Unsupported timestep")
        cfg["dt"] = p["dt"] = dt
    cfg = rehash(cfg)
    cfg["run_id"] = paired.fingerprint({k:v for k,v in cfg.items() if k!="run_id"})
    return canonical.run(cfg)


def configuration(base, *, years=None, initial_fraction=1., dt=None):
    if not 0. <= initial_fraction <= 1.:
        raise ValueError("Invalid initial fraction")
    params = base["effective_parameters"]
    k = params["kR_gross"]
    if params["R0"] <= params["eps"] or k <= 0.:
        raise ValueError("Outside the exact coordinate-equivalence domain")
    module, digest, _ = canonical.engine()
    state = base["initial_state"]
    # Use the identical fully endowed reference state, before policy or reserve shocks.
    anchor = module.RegimeModel(module.Params(**params),module.State(**(state | {"R":params["R0"]}))).aux()
    reference = anchor["Eg_requested"]
    stock = params["R0"]/k if years is None else years*reference
    if not isfinite(stock) or stock <= params["eps"] or reference <= 0.:
        raise ValueError("Invalid energy-equivalent reserve")
    dt = params["dt"] if dt is None else dt
    if dt not in CLOCKS:
        raise ValueError("Unsupported timestep")
    cfg = {
        "label":paired.LABEL,"model_version":VERSION,"model_hash":digest,
        "parent_run_id":base["run_id"],"world_id":base["world_id"],"world_parameters":base["world_parameters"],
        "regime_id":base["regime_id"],"funding":base["funding"],"shocks":base["shocks"],
        "theta_private":base["theta_private"],"theta_public":base["theta_public"],
        "dt":dt,"time_horizon":params["final_time"],"Eg_reference":reference,
        "tau_resource0":stock/reference,"coordinate":"gross-energy-equivalent",
        "effective_parameters":params | {"R0":stock,"kR_gross":1.,"dt":dt},
        "initial_state":state | {"R":stock*initial_fraction},
    }
    cfg = rehash(cfg)
    return cfg | {"run_id":paired.fingerprint(cfg)}


def run(config):
    module, digest, _ = canonical.engine()
    p = config["effective_parameters"]
    state = config["initial_state"]
    if (config["label"] != paired.LABEL or config["model_version"] != VERSION or config["model_hash"] != digest
        or config["run_id"] != paired.fingerprint({k:v for k,v in config.items() if k!="run_id"})
        or config["initial_state_hash"] != paired.fingerprint(state)
        or p["kR_gross"] != 1. or p["R0"] <= p["eps"] or not 0. <= state["R"] <= p["R0"]):
        raise ValueError("Invalid energy-equivalent configuration")
    engine_cfg = config | {"model_version":canonical.VERSION}
    engine_cfg["run_id"] = paired.fingerprint({k:v for k,v in engine_cfg.items() if k!="run_id"})
    rows = canonical.run(engine_cfg)["trajectory"]
    # Preserve source fields for the scorer and make the coordinate explicit in exports.
    for row in rows:
        row["E_res"] = row["R"]
    return {"label":paired.LABEL,"config":config,"run_status":"COMPLETED",
            "trajectory_hash":paired.fingerprint(rows),"trajectory":rows}
