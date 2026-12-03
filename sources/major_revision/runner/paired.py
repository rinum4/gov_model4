"""Matched deterministic development runner. Run from repository root with -m."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
import platform
from random import Random

from ..measurement.scorers import SCORERS, measurement_schema, score
from . import model

LABEL = "DEVELOPMENT_ONLY"
REGIMES = {"ARCHETYPE-CYBERPUNK": "make_cyberpunk", "ARCHETYPE-NOOCRACY-OPT": "make_noocracy_opt"}
WORLD_SUPPORT = {"yyA": (.225, .675), "yyR": (.5, 1.5), "R0": (1.5, 4.5), "Yld0": (25., 75.)}


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def draw_worlds(seed, count):
    if not 1 <= count <= 8:
        raise ValueError("Development panel supports 1–8 worlds")
    worlds = {}
    for index in range(count):
        world_id = f"world-{index:03}"
        # Independent keyed draws. Adding a variable or changing order preserves existing draws.
        worlds[world_id] = {
            parameter: Random(int(fingerprint([seed, world_id, parameter]), 16)).uniform(*bounds)
            for parameter, bounds in WORLD_SUPPORT.items()
        }
    return worlds


def spend(engine, parameters, target, funding):
    if funding == "POLICY_PACKAGE":
        engine.rebalance_public_budget_shares(parameters, target)
        return
    if funding != "TU_OFFSET":
        raise ValueError("Unknown public funding intervention")
    if target == parameters.thta_inv:
        return
    # Compensated substitution: rates for SVC and SEC are fixed, TU is residual.
    transfer = parameters.thetaU + parameters.thta_inv - target
    if transfer < 0:
        raise ValueError("Target is infeasible with transfers as sole funding source")
    parameters.thetaU = transfer
    parameters.thta_inv = target


def configurations(experiment_id, worlds, regimes, grid, *, version=model.CANDIDATE,
                   risk=model.RISK, resource=model.RESOURCE, horizon=4., dt=.25,
                   scorer="LEGACY-WELFARE/1", funding="POLICY_PACKAGE", initial_overrides=None):
    engine, equation_hash = model.load(version, risk, resource)
    regimes, grid = list(regimes), [tuple(cell) for cell in grid]
    if (not worlds or len(worlds) > 8 or not regimes or not grid
            or len(worlds) * len(regimes) * len(grid) > 64):
        raise ValueError("Expected a nonempty development panel with at most 64 runs")
    if len(set(regimes)) != len(regimes) or len(set(grid)) != len(grid):
        raise ValueError("Duplicate regime or investment cell")
    if (scorer not in SCORERS or not all(map(isfinite, (dt, horizon))) or dt <= 0
            or not 0 < horizon <= 100 or not 1 <= round(horizon/dt) <= 800
            or not isclose(round(horizon/dt)*dt, horizon, rel_tol=0, abs_tol=1e-10)):
        raise ValueError("Invalid scorer or diagnostic time grid")
    for world_id, regime_id, cell in product(worlds, regimes, grid):
        world = worlds[world_id]
        if (set(world) != set(WORLD_SUPPORT)
                or any(not WORLD_SUPPORT[key][0] <= value <= WORLD_SUPPORT[key][1]
                       for key, value in world.items())):
            raise ValueError(f"Unsupported world {world_id}")
        private, public = cell
        if not 0 <= private <= 1 or not 0 <= public <= 1:
            raise ValueError("Shares/rates must be between zero and one")
        params = getattr(engine, REGIMES[regime_id])()
        regime_parameters = asdict(params)
        for key, value in world.items():
            setattr(params, key, value)
        params.dt, params.final_time = dt, horizon
        params.theta_priv_inv = private
        spend(engine, params, public, funding)
        state_values = asdict(engine.State(R=params.R0))
        for key, value in (initial_overrides or {}).items():
            if key not in state_values or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid initial state override: {key}")
            state_values[key] = value
        if state_values["U_pop"] != 0 or state_values["U_elit"] != 0:
            raise ValueError("Scorer contract requires zero initial welfare")
        if resource == "FINITE_NET_PH" and (params.kR <= 0 or state_values["R"] < 0 or state_values["Ph"] < 0):
            raise ValueError("Finite-resource arm requires positive kR and nonnegative stocks")
        cfg = dict(label=LABEL, experiment_id=experiment_id, model_version=version,
                   model_hash=equation_hash, legacy_source_hash=model.LEGACY_HASH,
                   world_id=world_id, world_parameters=dict(world), regime_id=regime_id,
                   regime_parameters=regime_parameters, effective_parameters=asdict(params),
                   theta_private=private, theta_public=public, initial_state=state_values,
                   initial_state_hash=fingerprint(state_values), scorer_version=scorer,
                   time_horizon=horizon, dt=dt, risk=risk, resource=resource, funding=funding,
                   shocks="NONE_DETERMINISTIC")
        yield {**cfg, "run_id": fingerprint(cfg)}


def run(config):
    if config["label"] != LABEL:
        raise ValueError("Only DEVELOPMENT_ONLY execution is implemented")
    if fingerprint({k: v for k, v in config.items() if k != "run_id"}) != config["run_id"]:
        raise ValueError("Run configuration hash mismatch")
    engine, equation_hash = model.load(config["model_version"], config["risk"], config["resource"])
    if equation_hash != config["model_hash"] or fingerprint(config["initial_state"]) != config["initial_state_hash"]:
        raise ValueError("Replay checksum mismatch")
    p = config["effective_parameters"]
    trajectory = engine.RegimeModel(engine.Params(**p), engine.State(**config["initial_state"])).run()
    measured = score(trajectory, p, config["scorer_version"])
    endpoint = measured[-1]
    summaries = {
        "U_population": endpoint["U_population"], "U_elite": endpoint["U_elite"],
        "w_population_terminal": endpoint["w_population"], "w_elite_terminal": endpoint["w_elite"],
        "average_w_population": endpoint["U_population"]/p["final_time"],
        "average_w_elite": endpoint["U_elite"]/p["final_time"],
    }
    for row in trajectory:
        revenue = row["TaxK"] + row["TaxW"] + row["Rent_pop"]
        row["BudgetRevenue"] = revenue
        row["I_pub_over_revenue"] = row["Itot"]/revenue if revenue > 0 else None
        row["I_pub_over_Y"] = row["Itot"]/row["Y"] if row["Y"] > 0 else None
        row["I_priv_over_Y"] = row["I_priv"]/row["Y"] if row["Y"] > 0 else None
    return {"label": LABEL, "config": config, "run_status": "COMPLETED",
            "trajectory_hash": fingerprint(trajectory), "trajectory": trajectory,
            "measurement": measured, "summary": summaries}


def write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def implementation_hashes():
    base = Path(__file__).resolve().parents[1]
    files = ("runner/paired.py", "runner/model.py", "measurement/scorers.py")
    return {file: sha256((base/file).read_bytes()).hexdigest() for file in files}


def execute(output, manifest):
    configs = sorted(manifest["configs"], key=lambda c: c["run_id"])
    if manifest["label"] != LABEL or not 1 <= len(configs) <= 64:
        raise ValueError("Invalid development manifest")
    if len({c["run_id"] for c in configs}) != len(configs):
        raise ValueError("Repeated run_id")
    if (manifest["schema"] != "MR05-paired/1" or manifest["implementation_sha256"] != implementation_hashes()
            or manifest["python"] != platform.python_version()
            or any(manifest["worlds"][c["world_id"]] != c["world_parameters"] for c in configs)):
        raise ValueError("Manifest does not match the runner, runtime or world vectors")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", manifest)
    summaries = []
    failures = 0
    for cfg in configs:
        try:
            result = run(cfg)
            write_json(output / f'{cfg["run_id"]}.json', result)
        except (ArithmeticError, ValueError, RuntimeError, KeyError) as exc:
            failures += 1
            result = {"label": LABEL, "config": cfg, "run_status": "FAILED",
                      "error": f"{type(exc).__name__}: {exc}"}
            write_json(output / f'{cfg["run_id"]}.json', result)
        summaries.append({k: v for k, v in result.items() if k not in ("trajectory", "measurement")})
    write_json(output / "summaries.json", {"label": LABEL, "runs": summaries})
    return failures


def demo_manifest():
    worlds = draw_worlds(seed=505, count=2)
    grid = [(a, b) for a, b in product((0., .1), repeat=2)]
    configs = list(configurations("MR05-development-demo", worlds, REGIMES, grid))
    return dict(label=LABEL, schema="MR05-paired/1", root_seed=505,
                randomization="SHA256 seed/world/parameter -> Python Random.uniform",
                python=platform.python_version(), implementation_sha256=implementation_hashes(),
                measurement_schema=measurement_schema(), worlds=worlds, configs=configs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else demo_manifest()
    raise SystemExit(bool(execute(args.output, manifest)))


if __name__ == "__main__":
    main()
