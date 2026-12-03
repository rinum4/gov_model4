"""Render Figures 2–5 from archived results using the REV5.19 panels."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent
REPO = OUTPUT.parents[2]
INPUT = REPO / "data/rev519"
NODE_DATA = REPO / "data/rev519/architecture/source/saved_component_nodes.csv.gz"
ARCHETYPES = ("CAND_MARKET_LIKE", "CAND_COORDINATED_LIKE")
VERSIONS = ("V9/P0", "V9.1")
H = 1 / 32
TAUS = (25, 50, 100, 200, 400)
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                     "svg.hashsalt": "SDR_REV5_19_figures_EN", "path.simplify": False})


def save(fig, name, dpi=300):
    fig.savefig(OUTPUT / f"{name}.png", dpi=dpi)
    fig.savefig(OUTPUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def matched_levels(pairs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharex=True, sharey=True)
    summary = {}
    for ax, version, expected in zip(axes, VERSIONS, (3724, 3806)):
        group = pairs.loc[pairs.version.eq(version)]
        x, y = group.d_n_C_minus_M, group.U_n_C_minus_M
        negative_increment = int(((x < 0) & (y > 0)).sum())
        assert len(group) == 4420 and negative_increment == expected
        assert not group.duplicated(["tau", "world", "policy"]).any()
        ax.scatter(x, y, s=4, alpha=.45, color="#1f77b4", linewidths=0)
        ax.axhline(0, color="black", lw=.8)
        ax.axvline(0, color="black", lw=.8)
        ax.grid(alpha=.22)
        ax.set_title(f"{version}: {negative_increment:,} of {len(group):,} in the upper-left quadrant")
        ax.set_xlabel("Difference in investment gains (B − A)")
        summary[version] = {"points": len(group), "upper_left": negative_increment}
    axes[0].set_ylabel("Difference in population index levels (B − A)")
    fig.suptitle("Matched comparison: 8,840 pairs, h = 1/32 year, T = 100 years\n"
                 "Both axes in index-years; four scenarios and five resource endowments")
    fig.tight_layout()
    fig.canvas.draw()
    summary["xlim"] = list(axes[0].get_xlim())
    summary["ylim"] = list(axes[0].get_ylim())
    save(fig, "Fig02_matched_population_indices_EN")
    return summary


def distribution(pairs):
    fig, axes = plt.subplots(2, 2, figsize=(9.9, 6.5533333333), sharex=True, sharey=True)
    colors = ("#25865b", "#dc8b37", "#4779a0", "#cdcdcd")
    labels = ("Both groups gain", "Population gains; owners lose",
              "Population gains; owners unchanged", "No mean gain in the population index")
    terminal = pd.read_csv(INPUT / "04_RESULTS_BY_BLOCK.csv").query(
        "h == @H and T == 100 and grid == 'FULL_221' and mode != 'ADDITION'")
    terminal = terminal.set_index(["version", "arch", "tau"])
    assert terminal.index.is_unique
    summary = {}
    for i, version in enumerate(VERSIONS):
        for j, suffix in enumerate(("M", "C")):
            ax = axes[i, j]
            raw = pairs.loc[pairs.version.eq(version) & pairs.policy.ne("p000")]
            means = raw.groupby(["tau", "policy"])[[f"d_n_{suffix}", f"d_e_{suffix}"]].mean()
            pop, owners = means.iloc[:, 0], means.iloc[:, 1]
            flags = [(pop > 0) & (owners > 0), (pop > 0) & (owners < 0),
                     (pop > 0) & (owners == 0), pop <= 0]
            heights = [s.groupby(level="tau").sum().reindex(TAUS).to_numpy() for s in flags]
            assert np.all(np.sum(heights, axis=0) == 220)
            reference = terminal.loc[(version, ARCHETYPES[j]), :].reindex(TAUS)
            np.testing.assert_array_equal(
                heights, reference[["B_MEAN", "D_MEAN", "OWNER_NEUTRAL_EXACT", "SOCIAL_NON_GAIN"]].to_numpy().T
            )
            bottom = np.zeros(len(TAUS), dtype=int)
            for height, color, label in zip(heights, colors, labels):
                ax.bar(range(len(TAUS)), height, bottom=bottom, color=color, label=label)
                bottom += height
            ax.set_title(f"{version} / Configuration {'AB'[j]}")
            ax.set_ylim(0, 225)
            ax.set_xticks(range(len(TAUS)), TAUS)
            ax.tick_params(labelbottom=True)
            if i == 1:
                ax.set_xlabel("Initial resource endowment (years)")
            if j == 0:
                ax.set_ylabel("Policies out of 220")
            summary[f"{version}/{'AB'[j]}"] = [h.tolist() for h in heights]
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, frameon=False, fontsize=9)
    fig.suptitle("Gains relative to each configuration’s own baseline (p000)\n"
                 "T = 100 years, h = 1/32 year, mean across four scenarios")
    fig.tight_layout(rect=(0, .10, 1, .93))
    fig.canvas.draw()
    summary["ylim"] = list(axes[0, 0].get_ylim())
    save(fig, "Fig03_distributional_outcomes_EN")
    return summary


def trajectories():
    # F07_saved_trajectories in the cross-regime audit is the plot source.
    nodes = pd.read_csv(NODE_DATA)
    matplotlib.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                                "axes.grid": True, "grid.alpha": .18})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    labels = ["Cumulative population index", "Instantaneous population score",
              "Population P", "Available energy (flow)"]
    metrics = ["U_pop", "w_n", "P", "E_avail"]
    for ax, metric, label in zip(axes.flat, metrics, labels):
        for arch, name, color in zip(ARCHETYPES, ("Market (A)", "Coordinated (B)"), ("#b35b2d", "#16718b")):
            for policy, ls in [("p000", "-"), ("p052", "--")]:
                g = nodes.loc[(nodes.tau == 100) & (nodes.world == "world-000")
                              & (nodes.arch == arch) & (nodes.policy == policy)].sort_values("t")
                np.testing.assert_array_equal(g.t.to_numpy(), np.arange(3201) * H)
                ax.plot(g.t, g[metric], ls=ls, c=color, label=f"{name} {policy}", lw=1.35)
        ax.set_xlabel("Time (years)")
        ax.set_ylabel(label)
        ax.legend(fontsize=7)
    fig.suptitle("Archived V9/P0 trajectories: 100-year resource endowment, scenario 1, h = 1/32 year\n"
                 "Two investment policies. Each line shows all 3,201 recorded nodes.", fontsize=11)
    fig.tight_layout(rect=(0, 0, .995, .93))
    fig.canvas.draw()
    limits = {metric: [list(ax.get_xlim()), list(ax.get_ylim())] for ax, metric in zip(axes.flat, metrics)}
    save(fig, "Fig04_saved_trajectories_EN", dpi=220)
    matplotlib.rcParams.update({"axes.spines.top": True, "axes.spines.right": True, "axes.grid": False})
    return {"nodes_per_curve": 3201, "curves": 16, "limits": limits}


def episode_counts():
    episodes = pd.read_csv(INPUT / "temporal_episodes.csv").query(
        "version == 'V9/P0' and mode == 'OFF' and h == @H and policy != 'p000'")
    terminal = pd.read_csv(INPUT / "04_RESULTS_BY_BLOCK.csv").query(
        "version == 'V9/P0' and mode == 'OFF' and h == @H and T == 100 and grid == 'FULL_221'")
    terminal = terminal.set_index(["arch", "tau"])
    assert terminal.index.is_unique
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    time = np.arange(3201) * H
    summary = []
    for i, arch in enumerate(ARCHETYPES):
        for j, tau in enumerate((100, 400)):
            ax = axes[i, j]
            scope = episodes.loc[episodes.arch.eq(arch) & episodes.tau.eq(tau)]
            for criterion, label in [
                ("S_MEAN", "Population: mean across scenarios"),
                ("S_ALL_WORLDS", "Population: all four scenarios"),
                ("B_MEAN", "Both groups: mean across scenarios"),
            ]:
                runs = scope.loc[scope.criterion.eq(criterion)]
                start = np.rint(runs.start / H).astype(int)
                end = np.rint(runs.end / H).astype(int) + runs.terminal.astype(int)
                jump = np.zeros(len(time) + 1, dtype=int)
                np.add.at(jump, start, 1)
                np.add.at(jump, end, -1)
                counts = np.cumsum(jump[:-1])
                assert np.all(counts[:2] == 0) and np.all((0 <= counts) & (counts <= 220))
                assert counts[-1] == terminal.loc[(arch, tau), criterion]
                summary.append(int(counts[-1]))
                ax.plot(time, counts, label=label, lw=1.25)
            ax.set(title=f"Configuration {'AB'[i]}, τ = {tau} years",
                   xlim=(0, 100), ylim=(0, 225), yticks=np.arange(0, 226, 25))
            ax.grid(alpha=.22)
            if i == 1:
                ax.set_xlabel("Time (years)")
            if j == 0:
                ax.set_ylabel("Policies out of 220")
    axes[0, 0].legend(loc="lower right", fontsize=7)
    fig.suptitle("Positive cumulative gains from investment\n"
                 "V9/P0, h = 1/32 year; first positive gains at t = 2h")
    fig.tight_layout()
    save(fig, "Fig05_investment_gains_over_time_EN")
    return {"nodes": len(time), "terminal_counts_in_panel_order": summary}


if __name__ == "__main__":
    pairs = pd.read_csv(INPUT / "03_MATCHED_POLICY_LEVELS.csv").query("h == @H and T == 100")
    checks = {"Fig02": matched_levels(pairs), "Fig03": distribution(pairs),
              "Fig04": trajectories(), "Fig05": episode_counts()}
    (OUTPUT / "plot_checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf8")
