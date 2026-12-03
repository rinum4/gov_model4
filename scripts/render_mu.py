import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import OUT

rows = pd.read_csv(OUT/"validation/mu_primary_contrasts.csv").query("block=='market400'").copy()
for name, a, b in (("joint","j_pop","j_owners"),("technology","t_pop","t_owners")):
    rows[name]=rows[a].gt(0)&rows[b].gt(0)
totals=rows.groupby(["coefficient","rho"])[["joint","technology","j_all_worlds"]].sum()
plt.rcParams["font.family"]="DejaVu Sans"
fig, axes=plt.subplots(1,2,figsize=(11,4.5),sharex=True)
fig.subplots_adjust(top=.77,bottom=.16,wspace=.3)
fig.suptitle("Градуированный отклик m(u), рыночный архетип, 400 лет",x=.125,ha="left",fontweight="bold")
fig.text(.125,.87,"Реконструкция по сохранённым результатам · 221 политика на каждом узле",fontsize=10)
colors=["#145981","#b34b21"]
for i,(label,data) in enumerate(totals.groupby(level=0)):
    data=data.droplevel(0)
    axes[0].plot(data.index, data.joint, "o-" if i==0 else "s--", ms=3,
                 color=colors[i],label=f"λ = {label:g}")
    axes[1].plot(data.index,data.j_all_worlds, "o-" if i==0 else "s--", ms=3,
                 color=colors[i],label=f"λ = {label:g}")
    if i==0:
        axes[0].plot(data.index,data.technology,"^:",ms=3,color="#62447d",
                     label="Смена технологии")
axes[0].set_title("Совместный средний выигрыш",loc="left",fontsize=11)
axes[1].set_title("Инвестиционный выигрыш во всех мирах",loc="left",fontsize=11)
for ax in axes:
    ax.set_ylabel("Число политик")
    ax.set_xlabel("Проверенный узел ρ")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.25)
    ax.legend(frameon=False)
for ext in ("png","svg","pdf"):
    fig.savefig(OUT/"figures"/f"V9_FIG4_MU_GRADIENT_MARKET400_RECONSTRUCTED.{ext}",dpi=220)

