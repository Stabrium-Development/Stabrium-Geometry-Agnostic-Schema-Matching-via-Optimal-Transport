# Experiments — exact code for the paper's results

These are the scripts that produced the numbers in the paper. The `stabrium/` package at the
repository root is the clean, readable reference implementation (and powers the quickstart and
Python API); the scripts here are the research prototype used for the published figures (a
richer distribution-feature set), kept for **exact reproducibility**.

## Setup

```bash
pip install -r ../requirements.txt   # torch, geoopt, valentine, obonet, networkx, ...
```

## What each script reproduces

| Script | Paper result | External data needed | Runs out-of-the-box |
|---|---|---|---|
| `stabrium_valentine.py` | Valentine leaderboard (Table 1, `../LEADERBOARD.md`) — prints the three operating points (dense / mutual-top / mutual+margin) by default; `--ablation` runs the five research configs | Valentine datasets (Zenodo DOI `10.5281/zenodo.5084605`) + the `valentine` PyPI package | no — needs the datasets |
| `blocking_experiment.py` | Lexical blocking trap (Negative Results A) | none (synthetic) | **yes** |
| `hyperbolic_omop_test.py` | Hyperbolic geometry positive control (Negative Results B) | downloads HPO itself | **yes** |
| `drift_experiment.py` | Invisible drift, value side (Section 5.4, Fig. 5a): raw vs. affine-invariant matchers under scale drift | none (synthetic) | **yes** |
| `decisive_encoder_experiment.py` | Invisible drift, encoder side (Section 5.4, Fig. 5b,c): real text encoders under scale drift + rename | downloads the encoder model at runtime | **yes** (with `sentence-transformers`) |
| `active_learning_phase1.py` | Active-learning setup (Section 5.5): cryptic-fraction distribution that motivates synthesizing mixed schemas | Valentine datasets (names only) | **yes** (with `pandas`) |
| `active_learning_phase2.py` | Active-learning curves (Section 5.5, Fig. 6): F1 vs. queries for entropy / margin / random over a cryptic-fraction sweep | none with `--synthetic`; Clean Valentine bases with `--data` | **yes** (numpy-only) |

Supporting modules: `schema_corruptor.py` (corrupted-schema generator),
`real_schema_loader.py`, `latent_relation_discovery.py` (distribution features),
`hard_eval.py` (lexical name scorer).

## Run

```bash
# Blocking ablation (self-contained; prints the dense / type / name-blocking table)
python blocking_experiment.py

# Hyperbolic geometry control (downloads the Human Phenotype Ontology; runs on any OBO file)
python hyperbolic_omop_test.py

# Valentine leaderboard (requires the datasets and the valentine package)
python stabrium_valentine.py --data ./Valentine-datasets --out results.json
# add --with-baselines to also run COMA/Jaccard/DistributionBased on the same pairs (COMA needs Java)

# Invisible drift, value side (self-contained; raw vs. affine-invariant matchers under scale drift)
python drift_experiment.py

# Invisible drift, encoder side (real text encoder; pip install sentence-transformers first)
python decisive_encoder_experiment.py --encoder minilm      # or: --encoder openai (needs OPENAI_API_KEY)
# --encoder mock runs fully offline as a self-test of the harness (not a result)

# Active learning, phase 1 (cheap; cryptic-fraction distribution that motivates phase 2)
python active_learning_phase1.py --data ./Valentine-datasets

# Active learning, phase 2 (F1 vs. queries; entropy / margin / random over a cryptic-fraction sweep)
python active_learning_phase2.py --synthetic                 # no data needed (self-test + figure)
python active_learning_phase2.py --data ./Valentine-datasets # uses clean Valentine schemas as bases
```

### Valentine data layout

`stabrium_valentine.py` expects `--data` to point at a folder with **one subfolder per scenario**,
each containing:

```
<scenario>/source_table.csv
<scenario>/target_table.csv
<scenario>/ground_truth.json     # {"matches": [{"source_column": "...", "target_column": "..."}, ...]}
```

The loader also accepts `*source*.csv` / `*target*.csv` / `*mapping*.json` as fallbacks. The raw
Valentine release (Zenodo DOI `10.5281/zenodo.5084605`) may use different filenames, so a small
one-time reshape into the layout above may be needed. If the folder is missing or empty, the script
prints exactly what it expects instead of a traceback.

## Note on exact reproduction

`blocking_experiment.py`, `hyperbolic_omop_test.py`, `drift_experiment.py`, and
`decisive_encoder_experiment.py` are self-contained and reproduce their paper numbers directly
(`drift_experiment.py` includes a $z$-normalized EMD baseline as the honest affine-invariant
competitor; `decisive_encoder_experiment.py` downloads the encoder model at runtime).
`stabrium_valentine.py` reproduces the leaderboard once the Valentine datasets are downloaded;
the public `valentine` package supplies the classical baselines (COMA, Cupid, Similarity
Flooding, distribution-based, Jaccard) and the metric implementations. If your run differs,
please open an issue with your environment and the produced output.
