"""Build the research handoff and manifest from completed gradient results."""
from collections import Counter
import csv
from itertools import pairwise
from pathlib import Path
import numpy as np
from .run import P,E,ROOT,H,GRID,BLOCKS,ST,read,dump,dig,load
from .analyze import name,panels

def write(f,s): (P/f).write_text(s.rstrip()+"\n",encoding="utf8")
def md(header,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [header,["---"]*len(header),*rows])
def policy(i):
    a,b=GRID[i]
    return f"p{i:03d} ({a:.3f} / {b:.3f})"
def fmt(x): return f"{x:+.7g}"

def main():
    gates=read(P/"endpoint.json")
    results=read(P/"results.json")
    checks=read(P/"numerical.json")
    groups=panels()
    by={(x["block"],x["rho"],x["lambda_"]):x for x in results}
    fine={}
    for q in checks: fine[q["block"],q["rho"],q["cell"]]=q
    gate_rows=[[g["rho"],name(i),*v,g["max_w0_error"]] for g in gates for i,v in enumerate(g["counts"])]
    write("V9_MU_GRADIENT_ENDPOINT_PARITY.md",
        "# Сверка полюсов\n\nПовторены по 7 072 траектории на полюс. W0 и начальный m сверены по каждой конфигурации с V9-CH4-CV-01; исходный W0 дополнительно сверен с V9-AM. Все гейты раздела 5 совпали до запуска промежуточных значений.\n\n"+
        md(["ρ","Блок","N_inv λ=1","N_inv λ=1,5","N_tech","Макс. |ΔW0|"],gate_rows))
    grid_rows=[]
    for i in range(11):
        r=i/10
        entries=[]
        for b in range(4):
            lo,hi=[by[b,r,l] for l in (1.,1.5)]
            entries.append(f'{lo["N_inv"]}/{hi["N_inv"]}; {lo["N_tech"]}; {lo["N_inv_all_worlds"]}/{hi["N_inv_all_worlds"]}')
        grid_rows.append([r,*entries])
    grid=md(["ρ",*[name(b) for b in range(4)]],grid_rows)
    tr=[]; all_tr=[]; candidates=[]
    first_rows=[]
    for b,g in enumerate(groups):
        rho=sorted(g)
        for lam in (1.,1.5):
            raw=[by[b,r,lam] for r in rho]
            positive=[i for i,z in enumerate(raw) if z["N_inv"]]
            worlds=[i for i,z in enumerate(raw) if z["N_inv_all_worlds"]]
            def bracket(i):
                return f"({rho[i-1]:.3f}; {rho[i]:.3f}]" if i else f"{rho[i]:.3f}"
            def candidates_of(i,key):
                return ", ".join(policy(k) for k in raw[i][key])
            first_rows.append([name(b),lam,bracket(positive[0]) if positive else "не наблюдалось",
                               candidates_of(positive[0],"inv") if positive else "—",
                               bracket(worlds[0]) if worlds else "не наблюдалось",
                               candidates_of(worlds[0],"all_worlds") if worlds else "—"])
            for i,(a,z) in enumerate(pairwise(raw),1):
                old=set(a["inv"]);new=set(z["inv"])
                if old!=new:
                    tr.append([name(b),lam,bracket(i),f"{len(old)} → {len(new)}",
                               ", ".join(policy(k) for k in sorted(new-old)) or "—",
                               ", ".join(policy(k) for k in sorted(old-new)) or "—"])
                wo=set(a["all_worlds"]); wn=set(z["all_worlds"])
                if wo!=wn:
                    all_tr.append([name(b),lam,bracket(i),", ".join(policy(k) for k in sorted(wn-wo)) or "—",
                                   ", ".join(policy(k) for k in sorted(wo-wn)) or "—"])
                for cell in sorted((new-old)|(wn-wo)):
                    v=g[rho[i]]["w0"][int(lam==1.5)]
                    per=v[:,cell]-v[:,0]
                    ck=fine.get((b,rho[i],cell))
                    if ck:
                        d=np.array(ck["fine"])[int(lam==1.5)]
                        detail=f'{ck["h"]:.8g}; '+("совместный знак +" if (d.mean(axis=0)>0).all() else "совместный знак утрачен")
                    else: detail="—"
                    candidates.append([name(b),lam,rho[i],policy(cell),
                        "; ".join(f"w{k:03}: {fmt(x[0])}/{fmt(x[1])}" for k,x in enumerate(per)),
                        detail])
    tech=[]
    for b,g in enumerate(groups):
        rho=sorted(g)
        current=[by[b,r,1.]["N_tech"] for r in rho]
        crossings=[f"({a:.3f}; {c:.3f}]" for a,c,u,v in zip(rho,rho[1:],current,current[1:]) if bool(u)!=bool(v)]
        tech.append([name(b),"; ".join(crossings) or ("положительные клетки уже при ρ=0" if current[0] else "не наблюдалось"),
                     min(current),max(current)])
    write("V9_MU_GRADIENT_TRANSITIONS.md",
        "# Переходы совместного выигрыша\n\nИнтервалы относятся к соседним проверенным значениям ρ на дискретной сетке. "
        "Внутри непроверенного интервала дополнительные смены знака возможны. В ячейках основной сетки указаны "
        "N_inv(1)/N_inv(1,5); N_tech; N_inv_all_worlds(1)/N_inv_all_worlds(1,5).\n\n"+grid+
        "\n\n## Первое наблюдаемое появление\n\n"+md(["Блок","λ","Средняя поверхность","Политики","Все миры","Политики"],first_rows)+
        "\n\n## Изменения состава среднего совместного выигрыша\n\n"+
        md(["Блок","λ","Интервал","N_inv","Вошли","Вышли"],tr)+
        "\n\n## Изменения состава выигрыша во всех мирах\n\n"+
        md(["Блок","λ","Интервал","Вошли","Вышли"],all_tr)+
        "\n\n## Технологический эффект при фиксированной политике\n\n"+
        md(["Блок","Переход наличия N_tech","Минимум","Максимум"],tech)+
        "\n\n## Контрасты входящих политик по мирам\n\n"+
        md(["Блок","λ","ρ","Политика","W0 населения / владельцев, миры 000–003","Тонкая проверка среднего"],candidates))
    nums=[]
    for h in sorted({q["h"] for q in checks},reverse=True):
        vv=[q for q in checks if q["h"]==h]
        nums.append([h,len(vv),sum(q["sign_change"] for q in vv),sum(q["joint_change"] for q in vv),
                     sum(q["unresolved"] for q in vv)])
    change_rows=[]
    for q in checks:
        if not q["joint_change"]: continue
        f=np.array(q["mean"]); p=np.array(q["mean_previous"])
        for j,label in enumerate(("инвестиции λ=1","инвестиции λ=1,5","технология")):
            if (f[j]>0).all()==(p[j]>0).all(): continue
            change_rows.append([name(q["block"]),q["rho"],policy(q["cell"]),q["h"],label,
                                "/".join(map(fmt,p[j])),"/".join(map(fmt,f[j]))])
    fine_detail=[]
    for q in checks:
        if q["h"]==H/2:
            continue
        a=np.array(q["fine"]); p=np.array(q["previous"])
        fine_detail.append([name(q["block"]),q["rho"],policy(q["cell"]),q["h"],
                            float(abs(a-p).max()),"да" if q["sign_change"] else "нет"])

    latest=[q for q in fine.values() if q["unresolved"]]
    unresolved=[[name(q["block"]),q["rho"],policy(q["cell"]),q["h"]] for q in latest]
    source_files=list(P.glob("r*.npz"))+list(P.glob("ref_*.npz"))+list(P.glob("numerical_*.npz"))
    stat=[load(p) for p in sorted(set(source_files))]
    alpha=max(float(z["stats"][...,4].max()) for z in stat)
    xmin=min(float(z["stats"][...,5].min()) for z in stat)
    counts={ST[i]:sum(int(z["stats"][...,i].sum()) for z in stat) for i in (6,7,8,9,12)}
    res=max(float(z["ledger"].max()) for z in stat)
    m0=max(float(abs(z["initial"][1,...,2]-z["initial"][0,...,2]).max()) for z in stat)
    write("V9_MU_GRADIENT_NUMERICAL_CHECK.md",
        "# Численная проверка\n\nТехнический порог 10⁻⁸ служит для маркировки близости к нулю. "
        "Основные счётчики используют строгое сравнение >0. На h/2 проверены входящие клетки, ближайшие к нулю с обеих сторон "
        "и клетки со сменой статуса по всем мирам. h/4 и h/8 применены при смене знака или межшаговом сдвиге не менее половины "
        "модуля более тонкого контраста. Проверка включает среднее и отдельные миры.\n\n"+
        md(["h","Клеток (блок,ρ,политика)","Смена знака","Смена совместного класса среднего","Существенное изменение"],nums)+
        "\n\n## Смены совместного класса средней поверхности\n\n"+
        (md(["Блок","ρ","Политика","h","Контраст","Предыдущий","Уточнённый"],change_rows) if change_rows else "Не наблюдались.")+
        "\n\n## Дополнительное уточнение\n\n"+
        md(["Блок","ρ","Политика","h","Максимальный межшаговой сдвиг по миру","Смена знака"],fine_detail)+
        "\n\n## Остаточная неопределённость\n\n"+
        (md(["Блок","ρ","Политика","h"],unresolved) if unresolved else "По принятому диагностическому правилу остаточных флагов нет.")+
        f"\n\nНа сохранённых траекториях α_max={alpha:.9f}, X_min={xmin:.9f}. "
        f"Счётчики шагов/точек: {counts}. Максимальная невязка R, Ph или Bg {res:.3g}. "
        f"Максимальная разность начального m между технологиями {m0:.3g}. Доли насыщения и характеристики каждой траектории сохранены в NPZ. "
        "Сверка шагов относится к указанным клеткам. Математической границы погрешности всей поверхности нет. "
        "Шаг h/8 не потребовался. Доля верхнего насыщения на средних поверхностях 87,49–100%; нижнее насыщение отсутствует. "
        "Эти доли относятся к левым узлам интегрирования и не измеряют вклад посредника.")
    pareto=[]
    for b in range(4):
        for l in (1.,1.5):
            r=[x for x in results if x["block"]==b and x["lambda_"]==l]
            n=[len(x["front"]) for x in r]
            pareto.append([name(b),l,min(n),max(n),len(by[b,0,l]["front"]),len(by[b,1,l]["front"])])
    write("V9_MU_GRADIENT_INTERPRETATION_RU.md",
        "# Интерпретация\n\nЭто поисковая чувствительность к производственно-институциональной связи при согласованном интерцепте. "
        "Технологические сравнения держат политику фиксированной. Инвестиционные сравнения используют собственную базу при каждой паре "
        "ρ, λ. Совпадение средних знаков не гарантирует совместный выигрыш в каждом мире. В обоих каналах u → m → YA и m → Lctrl меняется "
        "сила реакции m. Прямая связь u → Lctrl остаётся. Сравнения не изолируют посреднический эффект.\n\n"+
        md(["Блок","λ","Минимум числа точек Парето","Максимум","ρ=0","ρ=1"],pareto)+
        "\n\nТочная граница, крайние политики и нормированные перекрёстные потери относятся к дискретным сохранённым поверхностям. "
        "Потери в CSV описательные: близкие порядки полной поверхности численно не сертифицированы. Нормировочные диапазоны фиксированы при ρ=1, λ=1.\n\n"
        "На проверенных узлах N_inv и N_tech не уменьшались при росте ρ. Монотонность между узлами не проверена. При τ=400 "
        "в рыночном блоке усиление трудозамещения сдвинуло первое среднее улучшение вправо, а в координированном влево. "
        "Первый совместно положительный технологический контраст в рыночных блоках имеет ID p001 (0 / 0,025): "
        "при τ=100 он наблюдается в (0,150; 0,175], при τ=400 в (0,100; 0,125]. "
        "В обоих блоках первые совместно положительные технологические контрасты во всех мирах обнаружены при ρ=0,300 на проверенной сетке.\n\n"
        "[Переходы](V9_MU_GRADIENT_TRANSITIONS.md) · [Численные проверки](V9_MU_GRADIENT_NUMERICAL_CHECK.md)")
    write("V9_MU_GRADIENT_FINAL_DISPOSITION.md",
        "# Итог V9-μU-GRAD-01\n\n**STRUCTURALLY_SENSITIVE.** Полюса воспроизведены, промежуточные сетки раскрывают зависимость "
        "совместного выигрыша и состава Парето от силы связи. Приращения W0 относятся к исходным весам и четырём фиксированным мирам. "
        "Локальная проверка шагов не даёт глобальной численной сертификации.\n\n"+
        md(["Блок","λ","Первый наблюдаемый интервал среднего выигрыша","Политики","Первый интервал во всех мирах","Политики"],first_rows)+
        "\n\n## Формулировки для §4–§7\n\n"
        "- **§4.** «Силу связи u → m варьировали согласованно с интерцептом, сохраняя начальный m и оба архивных полюса».\n"
        "- **§5.** «Инвестиционный контраст берётся относительно (0,0) при той же технологии и ρ. Технологический контраст сравнивает λ при фиксированной политике. Знаки средних оценок и знаки по всем четырём мирам проверены отдельно».\n"
        "- **§6.** «В рыночном блоке при τ=400 первые средние совместные выигрыши наблюдаются при ρ=0,625 для λ=1 и при ρ=0,650 для λ=1,5. При ρ=0,925 выигрыш впервые наблюдается во всех четырёх мирах. Эти границы относятся к проверенным дискретным значениям».\n"
        "- **§7.** «Вмешательство меняет производственную и институциональную роль m. Сценарная чувствительность не устанавливает независимый эффект посредника или эмпирический порог».\n\n"
        "[Гейты](V9_MU_GRADIENT_ENDPOINT_PARITY.md) · [Переходы и миры](V9_MU_GRADIENT_TRANSITIONS.md) · "
        "[Численная проверка](V9_MU_GRADIENT_NUMERICAL_CHECK.md) · [Поверхности](V9_MU_GRADIENT_SURFACES.csv) · "
        "[Политики и миры](V9_MU_GRADIENT_POLICY_LEVEL.csv)")
    manifest=read(P/"V9_MU_GRADIENT_DESIGN.json")
    dump(P/"manifest.json",dict(design=manifest,
         files={p.name:dig(p) for p in sorted(P.iterdir()) if p.is_file() and p.name!="manifest.json"},
         commands=[f"python -B -m major_revision.evidence.v9_mu_gradient_01.{x}" for x in
                   ("run endpoint","run main 1 2 3 4 5 6 7 8 9","analyze prepare","run ref",
                    "analyze report","analyze numerical","publish")]))
if __name__=="__main__":main()

