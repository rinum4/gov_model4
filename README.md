# V9/V9.1 replication materials

This repository contains the computational evidence package for the System Dynamics Review manuscript on automation and investment trade-offs. It covers V9/P0, P1, P2, B1 and V9.1 DISPLACEMENT.

**Deposit status:** replication candidate aligned with manuscript REV5.19. A DOI has yet to be assigned. The English manuscript's six tables and all 22 English figures were checked against the evidence. Supplement Table S13 contains two discrepancies in the printed configuration B values. See the [REV5.19 audit](docs/REV519_AUDIT.md).

## Verify the archived evidence

In a disposable checkout, install the pinned Python dependencies and run:

```sh
python -m pip install -r env/requirements_lock.txt
python -B scripts/verify_release.py
python -B scripts/verify_rev519.py
```

The verifier checks file hashes, rebuilds the D1/D2 diagnostics from archived arrays, matches 8,840 V9.1 endpoints, runs one step for each of the five variants, and regenerates numerical figures. It writes diagnostic outputs into the checkout. See [verification coverage](docs/BLOCKERS.md) and the [file manifest](manifest/FILE_INDEX.csv).

The REV5.19 verifier checks the six printed tables, embedded English figure hashes, profile provenance and the DEM-01 replay. To rebuild all 22 English figures, install Graphviz and run `python -B scripts/verify_rev519.py --render` in a disposable copy.

| Path | Contents |
| --- | --- |
| `config/`, `model/`, `sources/` | Archived parameters, model documentation and selected executable sources |
| `data/`, `bot/`, `panels/` | Frozen numerical results, trajectories and policy panels |
| `scripts/`, `validation/`, `visual/` | Verification and figure-generation procedures |
| `docs/`, `manifest/` | Evidence mapping, provenance, limits and checksums |

## Citation and license

For the candidate, cite Rinat Yumasultanov, *V9/V9.1 replication materials*, using the exact Git commit. Use the version DOI after the archive assigns one.

The [license](LICENSE.md) specifies non-commercial research terms for code and models, CC BY-NC 4.0 for original non-software materials, and separate terms for third-party materials. DOI references in the license identify earlier publications.
