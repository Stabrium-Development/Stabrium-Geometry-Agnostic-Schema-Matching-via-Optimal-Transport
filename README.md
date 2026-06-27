# Stabrium — Geometry-Agnostic Schema Matching via Optimal Transport

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](pyproject.toml)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/Stabrium_paper.pdf)


**Stabrium** finds correspondences between the columns of two relational schemas when
column names are renamed or obfuscated, keys are missing, and instance values are
reformatted or rescaled — the conditions under which both classical and LLM-based matchers
degrade. It fuses a **lexical name signal** with an **affine-invariant distribution-shape
profile** (skewness, kurtosis), aligns them with **entropic optimal transport**, and emits
matches via a **mutual-top** rule that gives a tunable precision–recall frontier.

On the full public **Valentine** benchmark (551 dataset pairs), Stabrium **Pareto-dominates
the strongest classical matcher, COMA (schema+instance), on all four metrics** — see
[`LEADERBOARD.md`](LEADERBOARD.md).

| | Precision | Recall | F1 | Recall@GT |
|---|---|---|---|---|
| **Stabrium** (mutual-top) | **0.767** | **0.677** | **0.637** | **0.825** |
| COMA (schema+instance) | 0.704 | 0.528 | 0.553 | 0.683 |

📄 Paper: *Stabrium: Geometry-Agnostic Schema Matching via Optimal Transport, with an Honest
Account of What Does and Does Not Help* — [PDF](paper/Stabrium_paper.pdf) (arXiv link to follow).

---

## ⚠️ This is a reference implementation, not a production system

This repository exists so anyone can **reproduce the numbers above** and understand the
method. It is intentionally a reference, not a deployable product.

**What is here:** the matching algorithm as a clean, readable reference package
(`stabrium/`), the exact scripts that produced the paper's numbers (`experiments/`), the
reproducible Valentine leaderboard, the corruption-benchmark generator, and the ontology
geometry control.

**What is *not* here (and is out of scope for this repo):** scale optimizations for very
large schemas, data-warehouse/transform connectors with SLAs, vertical domain adapters
(e.g., OMOP/FHIR, ERP key conventions), on-prem/air-gapped builds, per-vertical calibration,
and a human-in-the-loop UI. Those are the production layer; this repo is the open core.

---

## Install

Stabrium's core needs only **numpy**. Install in layers so you don't pull heavy dependencies you
won't use:

```bash
git clone https://github.com/Stabrium-Development/Stabrium-Geometry-Agnostic-Schema-Matching-via-Optimal-Transport.git
cd Stabrium-Geometry-Agnostic-Schema-Matching-via-Optimal-Transport
pip install -e .                 # core matcher (numpy only) — enough for the example + Python API
```

> **If `pip` hangs with a proxy / "connection refused" error**, you're behind a proxy. Clear it and
> retry: `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY`, then check the network with
> `curl -I https://pypi.org/simple/numpy/` (should return `200`).

Add extras only for the experiments you actually run (see [Reproducing the paper](#reproducing-the-paper)):

```bash
pip install scipy                           # drift_experiment.py
pip install scipy sentence-transformers     # decisive_encoder_experiment.py
pip install torch obonet networkx geoopt    # hyperbolic_omop_test.py
pip install valentine                       # stabrium_valentine.py (also needs the Valentine data)
```

## Run the worked example (no data, ~5 s)

Renamed **and** rescaled columns — the case classical/LLM matchers miss:

```bash
python examples/quickstart.py
# age→f_001, salary→f_002 (rescaled), city→town, ...
```

## Match your own pair of schemas (Python API)

```python
from stabrium import StabriumMatcher

# a "table" is a dict {column_name: values}, a pandas DataFrame, or a list of (name, values)
source = {"age": [...], "salary": [...], "city": [...]}
target = {"f_001": [...], "f_002": [...], "town": [...]}

matcher = StabriumMatcher(alpha=0.5, operating_point="mutual_top")  # or "dense" / "mutual_margin"
matches = matcher.match(source, target)   # -> [(source_col, target_col, score), ...]
```

`operating_point` selects where you sit on the precision–recall frontier: `dense`
(recall-maximizing, for migration completeness), `mutual_top` (balanced), or
`mutual_margin` (precision-maximizing, for audit/compliance).

---

## How it works (one paragraph)

For each column Stabrium computes a lexical name feature and a value-distribution profile
including the standardized third and fourth moments — skewness and excess kurtosis — which
are **invariant to affine value transforms** `v → a·v + b`, so a column rescaled to different
units still matches on shape. The two feature sets are standardized jointly (pooled over both
schemas, no target-side leakage) and combined into a cost matrix
`M = α·M_lex + (1−α)·M_vdp`. An entropic optimal-transport (Sinkhorn) solver computes a
globally consistent assignment, and the **mutual-top** rule emits only mutually-best pairs.
Full derivation and complexity are in the paper.

---

## What it's good for — and where *not* to use it

Stabrium wins when aligning **two noisy relational structures** where names are unreliable
and values are shifted: database migration, master-data management, catalog onboarding,
post-merger integration. The paper documents three boundaries as first-class results:

- **Do not accelerate with lexical/similarity blocking.** Pruning candidate pairs by name
  similarity *raises aggregate F1* (precision saturates to 1.0) while **zeroing recall on
  renamed columns** — exactly the case Stabrium exists to solve. Use **type-compatibility
  blocking** instead: it prunes ~half the search space and *improves* quality.
- **Hyperbolic geometry is not used.** It helps embed deep hierarchies only at very low
  dimension and is overtaken by Euclidean space once capacity is cheap; under the transport
  step it is washed out entirely. (We verify this with a positive control on the Human
  Phenotype Ontology — see `hyperbolic_omop_test.py`.)
- **Not for Text-to-SQL schema linking.** That task is asymmetric — a natural-language
  question has no relational structure to align against the database graph — so the
  structural transport does not transfer.

We consider these boundaries part of the contribution: a method you can trust is one whose
authors state, with evidence, where it must *not* be used.

---

## Reproducing the paper

`stabrium/` is the clean reference; `experiments/` holds the exact code behind the figures (details
in [`experiments/README.md`](experiments/README.md)). Every result below has been reproduced from
this code.

### Self-contained experiments (no external data — start here)

```bash
python experiments/drift_experiment.py                              # §5.4 value side  (needs scipy)
python experiments/decisive_encoder_experiment.py --encoder minilm  # §5.4 encoder side (needs sentence-transformers)
python experiments/blocking_experiment.py                           # Negative Results A (needs torch)
python experiments/hyperbolic_omop_test.py                          # Negative Results B (auto-downloads hp.obo)
```

### Valentine leaderboard (needs the public dataset)

1. **Get the data:** download the Valentine datasets — **Zenodo DOI `10.5281/zenodo.5084605`** — and
   unpack anywhere (e.g. `./Valentine-datasets`). Each scenario is a folder containing
   `<pair>_source.csv`, `<pair>_target.csv`, `<pair>_mapping.json`; the loader finds them
   recursively, so any nesting works.
2. **Run:**

```bash
# the three operating points of Table 1 (dense / mutual-top / mutual+margin):
python experiments/stabrium_valentine.py --data ./Valentine-datasets --out results.json

# add the baselines on the same pairs (COMA schema+instance, Jaccard, DistributionBased).
# COMA needs a Java runtime (JRE):
python experiments/stabrium_valentine.py --data ./Valentine-datasets --out results.json --with-baselines

# the five research ablations (name-only / VDP ± skew-kurt / name+VDP / name+VDP+OT):
python experiments/stabrium_valentine.py --data ./Valentine-datasets --ablation
```

The full Valentine run is heavy (551 pairs × configs) — expect minutes to tens of minutes. The line
`found 551 scenario pairs ...` prints before scoring starts, so you can confirm the data is found
immediately.

| Script | Reproduces | External data |
|---|---|---|
| `drift_experiment.py` | §5.4 value side (Fig. 5a) | none |
| `decisive_encoder_experiment.py` | §5.4 encoder side (Fig. 5b,c) | encoder model (downloaded at runtime) |
| `blocking_experiment.py` | Negative Results A (blocking trap) | none |
| `hyperbolic_omop_test.py` | Negative Results B (geometry control) | `hp.obo` (auto-downloaded) |
| `stabrium_valentine.py` | Table 1 / [`LEADERBOARD.md`](LEADERBOARD.md) | Valentine datasets (Zenodo) + `valentine` package |

---

## Citing

```bibtex
@misc{stabrium,
  title  = {Stabrium: Geometry-Agnostic Schema Matching via Optimal Transport,
            with an Honest Account of What Does and Does Not Help},
  author = {Dyussenov, Adambek},
  year   = {2026},
  note   = {Preprint. arXiv ID to appear},
  url    = {https://github.com/Stabrium-Development/Stabrium-Geometry-Agnostic-Schema-Matching-via-Optimal-Transport}
}
```

---

## Contributing

Issues and PRs are welcome — benchmarks, matchers to compare against, and reproducibility
reports especially. Substantial contributors are invited to get more deeply involved.

## Production & commercial

Connectors, scale, vertical adapters (OMOP/FHIR, ERP→1C, PIM), on-prem deployment, and
support are offered separately. Reach out at **stabrium.development@gmail.com** if you have a
real migration or integration problem.

## License

Apache-2.0 (suggested for the reference core). See `LICENSE`.
