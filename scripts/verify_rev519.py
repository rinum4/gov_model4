"""Check the REV5.19 evidence and optionally regenerate all 22 figures."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rev519"
EXPECTED = ROOT / "validation/rev519/demography"
FIGURES = ROOT / "figures/rev519"
ARCHETYPES = ("CAND_MARKET_LIKE", "CAND_COORDINATED_LIKE")


def run(path, *args):
    subprocess.run([sys.executable, "-B", str(ROOT / path), *args], cwd=ROOT, check=True)


def check_profiles():
    base = ROOT / "sources/rev519/profile_history"
    legacy = ast.parse((base / "noocracy_regime_model_python55.py").read_text(encoding="utf-8-sig"))
    search = ast.parse((base / "noocracy_regime_model_python5_optim_fast_parallel.py").read_text(encoding="utf-8-sig"))

    def factory(tree, name):
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        return {n.targets[0].attr: n.value.value for n in node.body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute)
                and isinstance(n.value, ast.Constant)}

    a, b = pd.read_csv(ROOT / "config/archetypes.csv").drop(columns="archetype").to_dict("records")
    changed = {k for k in a if a[k] != b[k]}
    a_source = factory(legacy, "make_cyberpunk")
    b_source = factory(legacy, "make_noocracy_opt")
    assert len(a) == 148 and len(changed) == 17 and a_source.keys() == changed
    assert len(b_source) == 14 and b_source == factory(search, "make_noocracy_opt")
    budget = {"thetaU", "thetaSVC", "theta_sec", "thta_inv"}
    budget_total = sum(b_source[k] for k in budget)
    defaults = next(n for n in legacy.body if isinstance(n, ast.ClassDef) and n.name == "Params")
    fallback = {n.target.id: n.value.value for n in defaults.body if isinstance(n, ast.AnnAssign)
                and isinstance(n.target, ast.Name) and isinstance(n.value, ast.Constant)}
    for k in changed:
        assert a[k] == a_source[k]
        expected = b_source[k] / budget_total if k in budget else b_source.get(k, fallback.get(k))
        np.testing.assert_allclose(b[k], expected, rtol=0, atol=1e-12)
    for file in sorted(DATA.glob("*_S13.csv")):
        t = pd.read_csv(file)
        assert t.field.is_unique and len(t) == 148
        assert set(t.loc[t.B_status == "mismatch", "field"]) == {"m0", "mu_sec"}
        assert Counter(t.A_status.tolist() + t.B_status.tolist()) == {"exact": 282, "rounded": 12, "mismatch": 2}
        for suffix, profile in (("A", a), ("B", b)):
            np.testing.assert_allclose(t[f"{suffix}_frozen"], t.field.map(profile), rtol=0, atol=1e-14)
    print("S13: 148 fields per profile; 282 exact cells, 12 rounded, 2 documented discrepancies per language")


def check_demography():
    run("scripts/replay_rev519_demography.py")
    output = ROOT / "_replay_rev519_demography"
    for name in ("05_DEMOGRAPHIC_ACCOUNTING_BY_RUN.csv", "06_MATCHED_DEMOGRAPHIC_CONTRASTS.csv",
                 "07_DEMOGRAPHIC_SUMMARY_BY_BLOCK.csv", "08_DEMOGRAPHIC_MECHANISM_CLASSIFICATION.csv",
                 "09_MORTALITY_COMPONENT_ATTRIBUTION.csv", "10_RESOURCE_BURDEN_AND_PRODUCTIVITY.csv",
                 "11_DEMOGRAPHIC_WEIGHTED_INDICES.csv", "12_DENOMINATOR_STANDARDIZATION.csv",
                 "13_INDEX_COMPONENT_ATTRIBUTION.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(output / name), pd.read_csv(EXPECTED / name),
                                      check_exact=False, rtol=1e-12, atol=1e-12)
    metrics = json.loads((output / "14_NUMERICAL_VALIDATION.json").read_text())
    assert metrics == json.loads((EXPECTED / "14_NUMERICAL_VALIDATION.json").read_text())
    contrasts = pd.read_csv(output / "06_MATCHED_DEMOGRAPHIC_CONTRASTS.csv")
    assert len(contrasts) == 19448 and contrasts.Un_B_minus_A.gt(0).all()
    assert contrasts.delta_Un_B_minus_A.lt(0).sum() == 17228
    print("DEM-01: 19,448 level comparisons, 17,228 smaller investment increments in B; "
          "44 weighted and 40 standardized pairs; 7,072 component decompositions")


def check_manuscript_tables():
    s1,s2,s3,s4,s5,s6 = json.loads((ROOT / "docs/REV519_MANUSCRIPT_TABLES.json").read_text())

    def close(actual, printed):
        text = printed.strip()
        digits = len(text.split(".")[1]) if "." in text else 0
        np.testing.assert_allclose(actual, float(text), rtol=0, atol=.5 * 10**(-digits) + 1e-12)

    worlds = pd.read_csv(ROOT / "config/worlds.csv").set_index("world_id")
    for world, *cells in s1[1:]:
        for key, value in zip(("yyA","yyR","Yld0"), cells):
            close(worlds.loc[world,key], value)
    cfg = pd.read_csv(ROOT / "config/archetypes.csv").set_index("archetype")
    for i, arch in enumerate(ARCHETYPES, 1):
        a = cfg.loc[arch]
        budget = a[["thetaU","thetaSVC","theta_sec"]]
        keys = (("taxK_rate",),("taxW_rate",),None,("rG","dG"),("sE_house",),("sE_ag",),("sE_R",),("mmax","m0"))
        for row, fields in zip(s2[1:], keys):
            printed = row[i].replace("(", "/").replace(")", "").replace(":", "/").split("/")
            values = budget/budget.sum() if fields is None else a[list(fields)]
            for value, text in zip(values, printed, strict=True):
                close(value, text)
    pairs = pd.read_csv(DATA/"03_MATCHED_POLICY_LEVELS.csv").query("T == 100 and h == 0.03125")
    base = pairs.query("version == 'V9/P0' and tau == 100")
    for i, suffix in enumerate(("M","C"),1):
        u = "U_n_"+suffix
        means, minimums = (base.groupby("policy")[u].agg(x) for x in ("mean","min"))
        for row,value in zip(s3[1:],(means["p000"],means.max(),minimums.max()),strict=True):
            close(value,row[i])
    blocks = pd.read_csv(DATA/"04_RESULTS_BY_BLOCK.csv").query(
        "h == 0.03125 and T == 100 and tau == 100 and grid == 'FULL_221' and mode != 'ADDITION'").set_index(["version","arch"])
    for printed,version in zip(s4[1:],("V9/P0","V9.1"),strict=True):
        cols = [(arch,x,y) for x,y in (("S_MEAN","S_ALL_WORLDS"),("B_MEAN","B_ALL_WORLDS")) for arch in ARCHETYPES]
        for s,(arch,x,y) in zip(printed[1:],cols,strict=True):
            assert list(map(int,s.split("/"))) == [blocks.loc[(version,arch),z] for z in (x,y)]
    metrics = pd.read_csv(ROOT/"visual/data/all_episode_metrics.csv")
    counts = metrics.groupby(["variant","arch","tau","criterion"]).y100.sum()
    for row,form in zip(s5[1:],("P0","P1","P2","B1"),strict=True):
        cells = [(a,t) for a in ARCHETYPES for t in (100,400)]
        for printed,(a,t) in zip(row[1:],cells,strict=True):
            assert list(map(int,printed.split("/"))) == [counts.loc[(form,a,t,k)] for k in ("mean","all4")]
    intervals = pd.read_csv(ROOT/"visual/data/all_intervals.csv").query(
        "arch == @ARCHETYPES[0] and tau == 400 and criterion == 'all4' and terminal").set_index(["policy_id","variant"])
    for row,policy in zip(s6[1:],("p052","p065","p078"),strict=True):
        for printed,form in zip(row[1:],("P0","P1","P2"),strict=True):
            for actual,text in zip(intervals.loc[(policy,form),["entry_right","duration"]],printed.split("/"),strict=True):
                close(actual,text)
    print("English manuscript Tables 1–6: all numeric cells match the archived values at printed precision")


def check_figures(render):
    docs = json.loads((ROOT / "docs/REV519_DOCUMENT_REGISTER.json").read_text())
    media = [m for d in docs if "_EN_" in d["document"] for m in d["media"]]
    assert len(media) == 22 and len({m["exact_deposit_match"] for m in media}) == 22
    for m in media:
        with (ROOT / m["exact_deposit_match"]).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == m["sha256"]
    print("Figures: all 22 English DOCX image members match the deposited PNGs byte for byte")
    if not render:
        return
    dot = FIGURES / "main/Fig01_baseline_causal_loops_EN.dot"
    for ext in ("svg", "png"):
        subprocess.run(["neato", "-n2", "-Gdpi=320", f"-T{ext}", str(dot),
                        "-o", str(dot.with_suffix(f".{ext}"))], check=True)
    run("figures/rev519/main/render_fig02_to_fig05.py")
    run("figures/rev519/main/Fig06_test_a_episode_timeline_EN.py")
    for script in sorted((FIGURES / "supplement/src").glob("render_*.py")):
        run(script.relative_to(ROOT))
    print("Figures: all 22 rendering procedures completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="overwrite figure outputs in a disposable copy")
    options = parser.parse_args()
    check_profiles()
    check_manuscript_tables()
    check_figures(options.render)
    check_demography()
