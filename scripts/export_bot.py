"""Replay the pinned V9 kernel and the original V9.1 energy hook."""
import ast
import inspect
from dataclasses import fields
from types import SimpleNamespace
import numpy as np
import pandas as pd

from common import ARCHIVE, EP, IP, MR, OUT, digest, dump, read
from major_revision.runner import canonical, mr08_batch

h = 0.03125
module, old_aux, old_step = mr08_batch.KERNEL
state = [field.name for field in fields(module.State)]
_, engine, _ = canonical.engine()
ip_lock = read(IP / "IP02_MANIFEST.json")
assert engine == ip_lock["engine"]
configs = read(ARCHIVE)["configs"]
assert len(configs) == 8840
ref = MR / "full_0.03125.npz"
assert digest(ref) == read(ref.with_suffix(".json"))["sha256"]
for arm in ("V0", "DISPLACEMENT"):
    path = IP / f"IP02_{arm}_H.csv"
    assert digest(path) == ip_lock["outputs"][path.name]

# Extract the literal compiler hook from the historical EP adapter.
tree = ast.parse((EP / "run.py").read_text(encoding="utf-8-sig"))
constants = {node.targets[0].id: ast.literal_eval(node.value)
             for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id in {"marker", "hook"}}
source = inspect.getsource(mr08_batch.kernel)
marker = constants["marker"]
assert source.count(marker) == 1
namespace = dict(vars(mr08_batch))
exec(compile(source.replace(marker, constants["hook"] + marker), "<EP compiler>", "exec"), namespace)
_, ep_aux, ep_step = namespace["kernel"]()
figures = {
    "BOT_A_tau100": [("V0", 100, 0, 0), ("V0", 100, 0, .1), ("V0", 100, .075, 0)],
    "BOT_B_tau400": [("V0", 400, 0, 0), ("V0", 400, .125, 0), ("V0", 400, .15, 0)],
    "BOT_C_displacement_tau25": [("V0", 25, 0, 0), ("DISPLACEMENT", 25, 0, 0)],
}
flow_names = dict(Y="Y", Y_A="YA", Y_R="YR", E_g="Eg", E_avail="Eavail",
                  w_n="welfare_flow", w_e="elite_flow", q_R="qR", eta="eta",
                  alpha="aplha", I_p="I_priv", I_g="Itot", ResourceUse="ResourceUse",
                  Eg_requested="Eg_requested", ResourceUse_requested="ResourceUse_requested")
state_alias = dict(E_res="R", A_pub="A_pop", U_n="U_pop", U_e="U_elit")
data = {arm: pd.read_csv(IP / f"IP02_{arm}_H.csv").set_index("index")
        for arm in ("V0", "DISPLACEMENT")}
checks = []
with np.load(ref) as saved:
    endpoint = saved["end"]
    baseline_w0 = saved["integral"][2, 0, 0]
for figure, scenarios in figures.items():
    rows = []
    for arm, tau, private, public in scenarios:
        idx, cfg = next((i, c) for i, c in enumerate(configs)
                        if (c["regime_id"], c["world_id"], c["tau_resource0"],
                            c["theta_private"], c["theta_public"]) ==
                        ("CAND_MARKET_LIKE", "world-000", tau, private, public))
        displaced = arm == "DISPLACEMENT"
        aux, step = (ep_aux, ep_step) if displaced else (old_aux, old_step)
        expected = data[arm].loc[idx]
        p = SimpleNamespace(**{k: np.array([v], float) for k, v in cfg["effective_parameters"].items()})
        assert p.b0[0] == expected.b0 and p.d0[0] == expected.d0
        p.dt = h
        s = SimpleNamespace(**{k: np.array([cfg["initial_state"][k]], float) for k in state})
        instance = SimpleNamespace(p=p, s=s, displace=np.array([displaced]), xi=np.array([1.]))
        amp = .4 * cfg["Eg_reference"] if displaced else 0.
        initial = np.array([s.U_pop.item(), s.U_elit.item()])
        total = initial.copy()
        available = 0.
        depleted, capped = None, None
        for j in range(round(cfg["time_horizon"] / h) + 1):
            t = j * h
            instance.ren = np.array([amp * -np.expm1(-t / 35)])
            a = aux(instance)
            record = {k: getattr(s, k).item() for k in state}
            record.update({out: np.asarray(a[key]).item() for out, key in flow_names.items()})
            record.update({out: record[key] for out, key in state_alias.items()})
            record.update(RenNet=instance.ren.item(), Enet=np.asarray(a["Enet"]).item())
            rows.append(dict(model_version="V9.1 DISPLACEMENT" if displaced else "V9",
                             commit="NOT_RECOVERED", repo_head_context=ip_lock["git_commit"],
                             engine_sha256=engine, run_id=f"{arm}:{cfg['run_id']}",
                             parent_run_id=cfg["run_id"], archive_index=idx,
                             archetype=cfg["regime_id"], omega=1, world_id=cfg["world_id"],
                             tau_R0=tau, theta_p=private, s_g=public, h=h, t=t, **record))
            if depleted is None and record["R"] <= 0:
                depleted = t
            if capped is None and record["Eg_requested"] * p.kR_gross.item() > record["R"]/h + 1e-12:
                capped = t
            if t < cfg["time_horizon"]:
                total += h * np.array([record["w_n"], record["w_e"]])
                available += h * record["E_avail"]
                step(instance, a)
        numeric = np.array([getattr(s, k).item() for k in state])
        residual = float(max(abs(numeric - expected[state].to_numpy(float))))
        flow_end = {"Y": "Y", "Y_A": "YA", "Y_R": "YR", "E_g": "Eg", "E_avail": "Eavail"}
        endpoint_flow = max(abs(record[key] - expected[value]) for key, value in flow_end.items())
        cumulative_error = float(max(abs(total - [record["U_n"], record["U_e"]])))
        available_error = abs(available - expected.available_integral)
        assert max(residual, endpoint_flow, cumulative_error, available_error) <= 1e-9
        mr08_error = None
        if not displaced:
            mr08_error = float(max(max(abs(numeric - endpoint[:, idx])),
                                   max(abs(total - baseline_w0[:, idx]))))
            assert mr08_error <= 1e-9
        assert (depleted is None and pd.isna(expected.R_zero)) or depleted == expected.R_zero
        checks.append(dict(figure=figure, arm=arm, index=idx, state_max_error=residual,
                           flow_max_error=endpoint_flow, left_integral_max_error=cumulative_error,
                           available_integral_error=available_error, mr08_max_error=mr08_error,
                           first_zero_R=depleted, first_pre_displacement_cap=capped,
                           final_R=record["R"], final_E_avail=record["E_avail"], final_Y=record["Y"]))
    path = OUT / "bot" / "raw" / f"{figure}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
dump("validation/bot_parity.json", checks)


