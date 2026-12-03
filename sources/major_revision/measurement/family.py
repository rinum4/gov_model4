"""MR-0.6 author-specified welfare family and time estimands."""
from math import exp, fsum, ulp
from .scorers import components, legacy_flows

SCALARS = ("W0_LEGACY","W1_NO_DIRECT_CONFLICT_PENALTY","W2_NO_EXPLICIT_RISK_PENALTY")
RATES = (0.,.01,.03)
HORIZONS = (25,50,100)


def flow(row, parameters):
    c = components(row,parameters)
    pop, elite = legacy_flows(c,parameters)
    conflict, risk = row["C"],row["CollapseRisk"]
    return {
        SCALARS[0]:(pop,elite),
        SCALARS[1]:(pop-parameters["ww_c"]*(1.-conflict),elite+parameters["wc"]*conflict),
        SCALARS[2]:(pop+parameters["ww_cr"]*risk,elite+parameters["wr"]*risk),
    }


def measure(run, horizons=HORIZONS):
    p = run["config"]["effective_parameters"]
    rows = run["trajectory"]
    dt = p["dt"]
    if any(row["time"] != round(i*dt,10) for i,row in enumerate(rows)):
        raise ValueError("Time grid mismatch")
    instantaneous = [flow(row,p) for row in rows]
    summaries = {}
    for horizon in horizons:
        steps = round(horizon/dt)
        if steps < 1 or steps >= len(rows) or rows[steps]["time"] != horizon:
            raise ValueError("Horizon not present in trajectory")
        scalars = {}
        for name in SCALARS:
            points = [x[name] for x in instantaneous[:steps]]
            totals = {}
            for r in RATES:
                weights = [dt*exp(-r*row["time"]) for row in rows[:steps]]
                integral = [fsum(w*x[g] for w,x in zip(weights,points,strict=True)) for g in (0,1)]
                totals[str(r)] = {"integral":integral, "average":[u/fsum(weights) for u in integral]}
            scalars[name] = {"terminal":instantaneous[steps][name],"discount":totals}
        vector = {
            k: fsum(r[k] for r in rows[:steps])/steps
            for k in ("cm","food_pc","yy_elit","T","C","SEC","SEC_core","Y","P")
        }
        vector["minimum_R"] = min(r["R"] for r in rows[:steps+1])
        vector["minimum_Ph"] = min(r["Ph"] for r in rows[:steps+1])
        vector["minimum_Bg"] = min(r["Bg"] for r in rows[:steps+1])
        vector["fraction_with_energy_shortfall"] = sum(r["Enet"]<r["Eneed"] for r in rows[:steps])/steps
        vector["fraction_with_food_below_reference"] = sum(r["food_pc"]<p["food_pc0"] for r in rows[:steps])/steps
        vector["stock_budget_feasible"] = all(
            dt*r[flow] <= r[stock] + 4*ulp(r[stock])
            for r in rows[:steps]
            for stock,flow in (("R","ResourceUse"),("Ph","Pext"),("Bg","BudgetOutflow"))
        )
        summaries[str(horizon)] = {"scalars":scalars,"W3_OUTCOME_VECTOR":vector}
    return {"instantaneous":[{"time":row["time"],"values":values} for row,values in zip(rows,instantaneous,strict=True)],
            "horizons":summaries}


def pareto(vectors, directions, feasible):
    """Explicitly oriented objectives, with feasibility decided separately."""
    oriented = {x:tuple(vector[key]*sign for key,sign in directions.items())
                for x,vector in vectors.items() if x in feasible}
    if not directions or any(sign not in (-1,1) for sign in directions.values()):
        raise ValueError("Explicit Pareto directions required")
    return sorted(x for x,a in oriented.items() if not any(
        all(bi>=ai for ai,bi in zip(a,b)) and any(bi>ai for ai,bi in zip(a,b))
        for b in oriented.values()))
