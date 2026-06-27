# Valentine Leaderboard — Stabrium

Results on the **full public Valentine benchmark**: 551 dataset pairs across five sources
(ChEMBL, OpenData, TPC-DI, Magellan, WikiData) and four relatedness scenarios (Joinable,
Semantically-Joinable, Unionable, View-Unionable). All methods are run on the **same 551
pairs** with the same instance-sample size and the suite's standard metric implementations.
Stabrium is **unsupervised** (no per-pair training).

Metrics: **Precision / Recall / F1** are computed after a one-to-one (Hungarian) assignment
against ground truth; **Recall@GT** is recall when the candidate set is truncated to the
top-|GT| matches by score (Valentine's principal threshold-free metric).

## Overall (551 pairs)

| Method | Precision | Recall | F1 | Recall@GT |
|---|---|---|---|---|
| **Stabrium** (dense) | 0.561 | **0.923** | 0.641 | 0.801 |
| **Stabrium** (mutual-top) | 0.767 | 0.677 | **0.637** | **0.825** |
| **Stabrium** (mutual+margin) | **0.795** | 0.627 | 0.617 | 0.788 |
| COMA (schema+instance) | 0.704 | 0.528 | 0.553 | 0.683 |
| JaccardDistance | 0.622 | 0.512 | 0.523 | 0.453 |
| DistributionBased | 0.536 | 0.350 | 0.373 | 0.357 |

**Stabrium (mutual-top) Pareto-dominates COMA on all four metrics simultaneously.** The three
Stabrium rows are a single model at three operating points (`dense` → recall-max,
`mutual-top` → balanced, `mutual+margin` → precision-max), tracing a precision–recall frontier
above every baseline.

## Recall@GT by dataset family

| Method | ChEMBL | OpenData | TPC-DI | Magellan | WikiData |
|---|---|---|---|---|---|
| **Stabrium** (mutual-top) | **0.862** | **0.743** | 0.863 | 1.000 | 0.883 |
| COMA (schema+instance) | 0.681 | 0.488 | 0.863 | 1.000 | 0.873 |
| JaccardDistance | 0.532 | 0.257 | 0.547 | 0.842 | 0.804 |
| DistributionBased | 0.269 | 0.227 | 0.567 | 0.379 | 0.644 |

## Honest caveats (read these)

- **The win is concentrated on fabricated pairs** (ChEMBL/OpenData/TPC-DI), which inject
  schema + instance noise to mimic real enterprise chaos — the regime that degrades the
  baseline most. This is the intended target, but we name it explicitly.
- **TPC-DI is a tie** (Recall@GT 0.863 for both; COMA's F1 is marginally higher).
- **Magellan (7 pairs) and WikiData (4 pairs) are tiny and near-saturated** — methods there
  are statistically indistinguishable. Do not read these as wins.
- **This is the flat (single-table) setting.** Valentine pairs carry no foreign keys, so the
  relational/structural component is inactive; these numbers characterize the
  geometry-agnostic core, not a full relational pipeline.
- **Affine-invariant moments (skew/kurt) are neutral here**, because Valentine's value
  transformations are largely non-affine. They contribute specifically in unit/scale-shift
  settings, not on this benchmark.

## Reproduce

```bash
# Valentine data: Zenodo DOI 10.5281/zenodo.5084605
python experiments/stabrium_valentine.py --data ./Valentine-datasets --out results.json

# to reproduce the baseline rows (COMA schema+instance, JaccardDistance, DistributionBased)
# on the same 551 pairs and the same metrics (COMA needs a Java runtime):
python experiments/stabrium_valentine.py --data ./Valentine-datasets --out results.json --with-baselines
```

The script reports five Stabrium ablation configs; the three operating points in the table above
(`dense` = `name+VDP+OT`, `mutual-top`, `mutual+margin`) are emission rules over the same model.
Numbers above were produced by this script on the common set of 551 pairs. If you reproduce
different numbers, please open an issue with your environment and the produced `results.json`.
