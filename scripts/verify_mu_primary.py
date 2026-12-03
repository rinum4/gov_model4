"""Rebuild the graded policy contrasts directly from the locked NPZ archives."""
import re
import numpy as np
import pandas as pd
from common import MU, OUT, digest, read

lock = read(MU/"manifest.json")["files"]
names = ("market100","market400","coord100","coord400")
rows = []
for name, expected in lock.items():
    if not re.fullmatch(r"r\d\.\d{3}\.npz|ref_b[0-3]_r\d\.\d{3}_h0\.03125\.npz", name):
        continue
    path = MU/name
    assert digest(path) == expected
    with np.load(path) as z:
        rho = float(z["rho"])
        w = z["w0"]
    blocks = zip(names, w.transpose(1,0,2,3,4)) if w.ndim==5 else [(names[int(name[5])],w)]
    for block, scores in blocks:
        mean = scores.mean(axis=1)
        invest = mean-mean[:,:1]
        tech = mean[1]-mean[0]
        allworlds = ((scores-scores[:,:,:1])>0).all(axis=-1).all(axis=1)
        for arm, lam in enumerate((1.,1.5)):
            for cell in range(221):
                rows.append(dict(block=block,rho=rho,coefficient=lam,cell=cell,
                                 j_pop=invest[arm,cell,0],j_owners=invest[arm,cell,1],
                                 t_pop=tech[cell,0],t_owners=tech[cell,1],
                                 j_all_worlds=int(allworlds[arm,cell]),source_npz=name))
raw = pd.DataFrame(rows)
csv = pd.read_csv(MU/"V9_MU_GRADIENT_POLICY_LEVEL.csv").query("level=='mean4'").rename(columns={"lambda":"coefficient"})
join = raw.merge(csv, on=["block","rho","coefficient","cell"],validate="one_to_one",suffixes=("","_csv"))
assert len(join)==len(raw)==len(csv)
for col in ["j_pop","j_owners","t_pop","t_owners","j_all_worlds"]:
    np.testing.assert_allclose(join[col],join[col+"_csv"],rtol=0,atol=1e-10)
raw.to_csv(OUT/"validation/mu_primary_contrasts.csv",index=False)

