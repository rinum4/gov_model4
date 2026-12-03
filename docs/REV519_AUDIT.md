# REV5.19 manuscript and Supplement audit

The source documents are identified by SHA-256 in [REV519_DOCUMENT_REGISTER.json](REV519_DOCUMENT_REGISTER.json). The deposit contains their evidence and English figures. The manuscripts were retained outside the package.

| Evidence | Result | Deposit reference |
| --- | --- | --- |
| English manuscript Tables 1–6 | All numeric cells match at printed precision | `REV519_MANUSCRIPT_TABLES.json`, `scripts/verify_rev519.py` |
| English figures 1–6 and S1–S16 | All 22 deposited PNG files are byte-identical to the corresponding embedded images | `figures/rev519/`, document register and standalone rendering sources |
| Paired absolute and investment comparisons | All 19,448 cumulative population index contrasts favor B, and B has a smaller incremental investment effect in 17,228 cases | `validation/rev519/demography/06_MATCHED_DEMOGRAPHIC_CONTRASTS.csv` |
| DEM-01 | Nine numerical tables and the numerical summary reproduced from first-level archives. Scope includes 44 weighted pairs, 40 denominator-standardization pairs and 7,072 decomposition pairs | `scripts/replay_rev519_demography.py`, `data/rev519/demography/`, `validation/rev519/demography/` |
| PROFILE-01 | Factory literals and default assignments verify the 17 differences between the frozen profiles. The archived B factory has 14 literals and its four budget shares are normalized | `sources/rev519/profile_history/`, `validation/rev519/profiles/` |
| Supplement Table S13, each language | 282 exact cells, 12 correctly rounded cells and 2 discrepancies across 148 fields × 2 configurations | `data/rev519/*SUPPLEMENT_S13.csv` |

## Required S13 editorial corrections

| Configuration B parameter | Printed in S13 | Frozen parameter |
| --- | ---: | ---: |
| `m0` | 0.860 | 0.869727 |
| `mu_sec` | 0.973 | 0.973617 |

At three decimals these are 0.870 and 0.974. Main-text Table 2 already displays 0.870 for `m0`.

The PROFILE-01 statement about exact identity with the older S13 refers to the earlier document audited at that time. The updated S13 CSVs record the REV5.19 comparison.

## Verification scope

The DEM-01 reader was adapted to deposit-relative paths. Context-only archival file reads, original DOCX access and provenance-only reads were removed. The numerical replay uses the matched archives and its formula and selection logic are retained. See [input mapping](REV519_DEM_INPUT_MAP.json).

The rendering workflow reproduces the plotted data and checks numerical claims. Renderer, font and layout differences can affect regenerated file hashes. The DOCX hash comparison uses the supplied PNG snapshots before regeneration. Figure 2, Figure 3, Figure 5 and S16 were reconstructed from archived data because the exact historical plotting scripts were unavailable.

The package has a [file manifest](../manifest/FILE_INDEX.csv) and [added-file provenance](REV519_ADDED_FILE_PROVENANCE.json). Historical full-run coverage and remaining deposit issues are described in [BLOCKERS.md](BLOCKERS.md).
