"""Independent measurement of saved model trajectories."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Component:
    source: str
    unit: str
    scale: str | None = None


# CU, food, resource and population units are model units.
COMPONENTS = {
    "consumption": Component("cm", "CU/(person year)", "cm0"),
    "food": Component("food_pc", "food/(person year)", "food_pc0"),
    "trust": Component("T", "1"),
    "conflict": Component("C", "1"),
    "governance": Component("G", "1"),
    "rent": Component("Rent", "CU/year"),
    "rent_before_investment": Component("Rent_net_pre_priv", "CU/year"),
    "disposable_rent": Component("Rent_net", "CU/year"),
    "elite_income": Component("yy_elit", "CU/(person year)", "yy_elit0"),
    "elite_population": Component("PK", "person"),
    "security": Component("SEC", "CU/year", "SEC0"),
    "risk": Component("CollapseRisk", "1"),
    "population": Component("P", "person"),
}
TRANSFORMATION_VERSION = "PY55-NORMALIZATION/1"


def component_schema():
    return {
        key: {"source_variable": item.source, "raw_unit": item.unit,
              "normalized_unit": "1" if item.scale else item.unit,
              "scale_parameter": item.scale, "transformation_version": TRANSFORMATION_VERSION}
        for key, item in COMPONENTS.items()
    }


def components(row, parameters):
    values = {}
    for key, item in COMPONENTS.items():
        raw = row[item.source]
        normalized = raw
        if item.scale:
            scale, floor = parameters[item.scale], parameters["eps"]
            if not all(map(isfinite, (scale, floor))) or floor <= 0:
                raise ValueError("Invalid normalization parameters")
            normalized = raw / (scale if abs(scale) > floor else floor)
        if not isfinite(raw) or not isfinite(normalized):
            raise ValueError(f"Nonfinite component: {key}")
        values[key] = {"raw": raw, "normalized": normalized}
    raw_security = values["security"]["raw"]
    if not isfinite(parameters["SEC12"]) or parameters["SEC12"] <= 0 or raw_security < 0:
        raise ValueError("Invalid security scale or expenditure")
    values["security_core"] = {"raw": raw_security,
                               "normalized": raw_security / (raw_security + parameters["SEC12"])}
    return values


def measurement_schema():
    return {**component_schema(), "security_core": {
        "source_variable": "SEC", "raw_unit": "CU/year", "normalized_unit": "1",
        "scale_parameter": "SEC12", "transformation_version": TRANSFORMATION_VERSION,
        "formula": "SEC/(SEC+SEC12)",
    }}


def legacy_flows(values, p):
    n = {key: component["normalized"] for key, component in values.items()}
    return (
        p["ww_cm"] * n["consumption"] + p["ww_f"] * n["food"] + p["ww_t"] * n["trust"]
        + p["ww_c"] * (1.0 - n["conflict"]) - p["ww_cr"] * n["risk"],
        p["wy"] * n["elite_income"] + p["ws"] * n["security_core"] - p["wc"] * n["conflict"]
        - p["wsec"] * n["security"] - p["wr"] * n["risk"],
    )


def symmetric_diagnostic(values, p):
    population, _ = legacy_flows(values, p)
    return population, population


SCORERS = {
    "LEGACY-WELFARE/1": legacy_flows,
    "DEVELOPMENT-SYMMETRIC/1": symmetric_diagnostic,
}


def score(trajectory, parameters, scorer_version="LEGACY-WELFARE/1"):
    """Reconstruct stocks via left-Euler, with all timestamps independently checked."""
    scorer = SCORERS[scorer_version]
    dt = parameters["dt"]
    horizon = parameters["final_time"]
    if not isfinite(dt) or dt <= 0 or not isfinite(horizon) or horizon <= 0:
        raise ValueError("Expected positive finite dt and horizon")
    steps = round(horizon / dt)
    if steps < 1 or abs(steps * dt - horizon) > 1e-10 or len(trajectory) != steps + 1:
        raise ValueError("Expected a complete fixed-step trajectory")
    accumulated_pop = accumulated_elite = 0.0
    rows = []
    for index, row in enumerate(trajectory):
        if row["time"] != round(index * dt, 10):
            raise ValueError(f"Invalid time at index {index}")
        values = components(row, parameters)
        w_pop, w_elite = scorer(values, parameters)
        if not isfinite(w_pop) or not isfinite(w_elite):
            raise ValueError("Nonfinite welfare flow")
        rows.append({"time": row["time"], "components": values,
                     "w_population": w_pop, "w_elite": w_elite,
                     "U_population": accumulated_pop, "U_elite": accumulated_elite})
        if index < steps:
            accumulated_pop += dt * w_pop
            accumulated_elite += dt * w_elite
    return rows


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scorer", choices=SCORERS, default="LEGACY-WELFARE/1")
    args = parser.parse_args()
    saved = json.loads(args.run.read_text(encoding="utf-8"))
    if saved["label"] != "DEVELOPMENT_ONLY" or saved["run_status"] != "COMPLETED":
        raise ValueError("Expected a completed DEVELOPMENT_ONLY run")
    print(json.dumps({"label": saved["label"], "scorer_version": args.scorer,
                      "measurement_schema": measurement_schema(),
                      "rows": score(saved["trajectory"], saved["config"]["effective_parameters"], args.scorer)},
                     allow_nan=False))
