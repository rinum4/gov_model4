"""MR-0.6 prospective model. The gross-resource calibration is development only."""
from dataclasses import asdict
from hashlib import sha256
from math import isclose
import sys
from types import ModuleType

from . import model, paired

VERSION = "CANONICAL-CANDIDATE/0.2.0"
REGIMES = {"CAND_MARKET_LIKE": "make_cyberpunk", "CAND_COORDINATED_LIKE": "make_noocracy_opt"}
SHARES = ("thetaU", "thetaSVC", "theta_sec", "thta_inv")
CALIBRATION = "DEV_GROSS_INITIAL_NET_EQUIVALENCE/1"


def engine():
    legacy, _ = model.load(model.LEGACY)
    source = model.LEGACY_PATH.read_bytes().decode("utf-8")
    replacements = [
        ("    dt: float = 0.25", "    lambda_spend: float = 1.0\n    kR_gross: float = 0.0\n    dt: float = 0.25"),
        ("        Eg = p.e0 * (KE ** p.phi) * qR\n        Enet = Eg * (1.0 - 1.0 / eta)",
         "        Eg_requested = p.e0 * (KE ** p.phi) * qR\n"
         "        ResourceUse_requested = p.kR_gross * Eg_requested\n"
         "        ResourceUse = min(ResourceUse_requested, s.R / p.dt)\n"
         "        Eg = ResourceUse / p.kR_gross\n"
         "        Enet = Eg * (1.0 - 1.0 / eta)"),
        ("        Efert = p.ro_fert * Eag",
         "        Pext_requested = Pext\n        Pext = min(Pext_requested, s.Ph / p.dt)\n        Efert = p.ro_fert * Eag"),
        ('            "Enet": Enet,',
         '            "Enet": Enet,\n            "Eg_requested": Eg_requested,\n'
         '            "ResourceUse_requested": ResourceUse_requested,\n'
         '            "ResourceUse": ResourceUse,\n            "Pext_requested": Pext_requested,'),
        ('        dR = -p.kR * a["Enet"]', '        dR = -a["ResourceUse"]'),
    ]
    replacements += [(f"p.{k} * Bg_plus", f"p.lambda_spend * p.{k} * Bg_plus")
                     for k in SHARES]
    for old, new in replacements:
        source = model.replace_once(source, old, new)
    digest = sha256(source.encode("utf-8")).hexdigest()
    name = f"_mr06_engine_{digest}"
    if name not in sys.modules:
        module = ModuleType(name)
        module.__file__ = str(model.LEGACY_PATH)
        sys.modules[name] = module
        try:
            exec(compile(source, module.__file__, "exec"), module.__dict__)
        except Exception:
            del sys.modules[name]
            raise
        module.pd = None
    return sys.modules[name], digest, legacy


def archetypes(module):
    profiles = {}
    for name, factory in REGIMES.items():
        p = getattr(module, factory)()
        total = sum(getattr(p, key) for key in SHARES)
        for key in SHARES:
            setattr(p, key, getattr(p, key)/total)
        profiles[name] = asdict(p)
    return profiles


def public_limit(profiles):
    return min(p["thetaU"] + p["thta_inv"] for p in profiles.values())


def configurations(worlds, grid, *, dt=.25, horizon=100., policy="POLICY_PACKAGE", overrides=None):
    module, digest, legacy = engine()
    profiles = archetypes(module)
    cells = list(grid)
    if not worlds or not cells or len(worlds)*len(cells)*len(profiles) > 64:
        raise ValueError("Expected a small development batch")
    if dt not in (.25,.125,.0625) or horizon not in (1.,25.,50.,100.):
        raise ValueError("Unsupported diagnostic clock")
    if len(set(map(tuple,cells))) != len(cells):
        raise ValueError("Duplicate cell")
    if policy not in ("POLICY_PACKAGE","TU_OFFSET"):
        raise ValueError("Unknown funding policy")
    for world_id, world in sorted(worlds.items()):
        if set(world) != set(paired.WORLD_SUPPORT) or any(
            not lo <= world[key] <= hi for key,(lo,hi) in paired.WORLD_SUPPORT.items()
        ):
            raise ValueError("Unsupported world")
        # The historical initial efficiency for the pre-policy, unperturbed common state
        # is the only reference used. Boundary tests do not recalibrate this coefficient.
        p0 = legacy.Params(**world)
        anchor = legacy.RegimeModel(p0).aux()
        gross = p0.kR * (1. - 1./anchor["eta"])
        for regime_id, baseline in profiles.items():
            for private, public in sorted(cells):
                if not 0 <= private <= .4 or not 0 <= public <= public_limit(profiles):
                    raise ValueError("Cell outside joint policy support")
                params = module.Params(**(baseline | world))
                params.kR_gross, params.theta_priv_inv = gross, private
                params.dt, params.final_time = dt, horizon
                if policy == "TU_OFFSET":
                    # Use the sum to avoid cancellation at the upper feasible bound.
                    params.thetaU = (params.thetaU + params.thta_inv) - public
                    params.thta_inv = public
                else:
                    paired.spend(module, params, public, policy)
                state = asdict(module.State(R=params.R0))
                for key, value in (overrides or {}).items():
                    if key not in ("R","Ph") or not 0 <= value <= state[key]:
                        raise ValueError("Only nonnegative resource-depletion overrides are supported")
                    state[key] = value
                cfg = dict(label=paired.LABEL, experiment_id="MR06-canonical-development",
                           model_version=VERSION, model_hash=digest, legacy_hash=model.LEGACY_HASH,
                           world_id=world_id, world_parameters=world, regime_id=regime_id,
                           regime_parameters=baseline, effective_parameters=asdict(params),
                           initial_state=state, initial_state_hash=paired.fingerprint(state),
                           theta_private=private, theta_public=public, time_horizon=horizon, dt=dt,
                           funding=policy, shocks="NONE_DETERMINISTIC", calibration=CALIBRATION,
                           scorer_version="MR06-WELFARE-FAMILY/1",
                           calibration_anchor={"eta":anchor["eta"],"kR_net":p0.kR,
                                               "kR_gross":gross,"R0":p0.R0})
                yield cfg | {"run_id":paired.fingerprint(cfg)}


def run(config):
    module, digest, _ = engine()
    if (config["label"] != paired.LABEL or config["model_version"] != VERSION or config["model_hash"] != digest
        or config["run_id"] != paired.fingerprint({k:v for k,v in config.items() if k != "run_id"})
        or config["initial_state_hash"] != paired.fingerprint(config["initial_state"])):
        raise ValueError("Invalid development configuration or replay checksum")
    p = module.Params(**config["effective_parameters"])
    if p.kR_gross <= 0 or p.lambda_spend != 1. or any(getattr(p,k)<0 for k in SHARES) or not isclose(
        sum(getattr(p,k) for k in SHARES),1.,rel_tol=0.,abs_tol=1e-14
    ):
        raise ValueError("Invalid resource coefficient or budget envelope")
    trajectory = module.RegimeModel(p,module.State(**config["initial_state"])).run()
    for row in trajectory:
        row["BudgetRevenue"] = row["TaxK"] + row["TaxW"] + row["Rent_pop"]
        row["BudgetOutflow"] = sum(row[key] for key in ("TU","SVC","SEC","Itot"))
        row["I_pub_over_Y"] = row["Itot"]/row["Y"] if row["Y"] > 0 else None
        row["I_pub_over_revenue"] = row["Itot"]/row["BudgetRevenue"] if row["BudgetRevenue"] > 0 else None
    return {"label":paired.LABEL,"config":config,"run_status":"COMPLETED",
            "trajectory_hash":paired.fingerprint(trajectory),"trajectory":trajectory}
