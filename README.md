# MANGROVE

**M**ulti-source **A**nnotation of **N**atural products by **G**eneration, **R**etrieval and **O**rdering **V**ia shift **E**stimation.

MANGROVE proposes structures of natural products from a ¹³C peak list, optionally with HSQC (and HMBC) peaks, ¹H shifts and the
molecular formula. Candidates from four sources are merged and ranked on one scale of predicted chemical shifts:

- the lucy retrieval library of 495,894 structures with predicted ¹³C shifts;
- two screening routes over an offline index of 111.8 million PubChem compounds (lookup-table and GNN-predicted δC);
- a PRISM generator fine-tuned on natural-product NMR data;
- optionally, an index built from NP-MRD.

All candidates are scored with graph neural network (GNN) predictions of δC and δH, and the 50 best are reranked with XGBoost
ranking models. This repository contains the code of MANGROVE version 1.1, as used in the accompanying article (submitted to
*Digital Discovery*).

## Repository layout

```
mangrove/                  core package
  config.py                paths and parameters
  pipeline.py              candidate generation, merging and ranking (class StructureProposer)
  scoring.py               scoring with GNN-predicted shifts and Hungarian matching
  library.py               retrieval from the lucy library
  pubchem.py               screening of the offline PubChem index
  prism_runner.py          candidate generation with PRISM (run in a subprocess)
  proton_features.py       ¹H features for ranking
  fid_import.py            collection of Bruker experiments from a folder or an upload
  fid_processing.py        processing of Bruker 1D and 2D FIDs (nmrglue)
  gnn/                     δC (c13_gnn.py) and δH (h1_gnn.py) predictors: training, evaluation, prediction
  prism_finetune/          PRISM fine-tuning (train_prism.py), sampling (sample_prism.py) and evaluation (eval_prism.py)
    prism/                 PRISM model code (MIT License, A. Hoque; see mangrove/prism_finetune/prism/LICENSE)
    vocab/                 PRISM vocabulary and normalisation statistics
scripts/run_compound.py    command-line example: run MANGROVE on one compound
```

## Installation

Python 3.12 or 3.13 (tested on Windows 11 and Linux).

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip install -r requirements.txt
```

A GPU is recommended for candidate generation with PRISM.

## Data and models

The trained models and data files are archived on Zenodo at https://doi.org/10.5281/zenodo.24691120. Unzip all archives into the
repository root, which gives the following layout:

```
data/                                   (or the folder given by MANGROVE_DATA)
  ext/lucy_lib.npz, ext/lucy_lib_smiles.txt      lucy retrieval library
  pubchem_feat/                                  offline PubChem index (251 fragments)
  gnn_c13/m0/best.pt, gnn_c13/m1/best.pt         δC predictors
  gnn_h1/h0/best.pt, gnn_h1/h1/best.pt           δH predictors
  prism_formula/B/best.pt                        fine-tuned PRISM (used with a molecular formula)
  prism_noformula/best.pt                        fine-tuned PRISM (formula-free variant)
  npmrd_feat/                                    optional NP-MRD index (build it from the NP-MRD export)
models/                                          XGBoost ranking models (xgb_*.json) and their metadata (meta*.json)
cache/                                           created automatically (library histogram)
results/                                         created automatically
```

Environment variables: `MANGROVE_DATA` (data folder), `MANGROVE_NPMRD` (NP-MRD index folder), `MANGROVE_CACHE`,
`MANGROVE_RESULTS`, `MANGROVE_JOBS` (number of worker processes, default 8) and `MANGROVE_PRISM_PYTHON` (interpreter used to
run PRISM, default the current one).

## Quick start

`scripts/run_compound.py` runs MANGROVE on one compound described in a JSON file:

```json
{"id": "...", "smiles": "...", "smiles_2d": "...", "ik14": "first InChIKey block of the reference structure",
 "c13": [δC, ...], "hsqc": [[δC, δH], ...], "hmbc": [[δC, δH], ...]}
```

```
python scripts/run_compound.py compound.json --formula            # ¹³C + HSQC + HMBC + molecular formula (computed from "smiles")
python scripts/run_compound.py compound.json --formula --no_2d    # ¹³C + formula only
```

| Option | Meaning |
|---|---|
| `--formula` | give MANGROVE the molecular formula, computed from `"smiles"` (default: no formula) |
| `--no-2d` (or `--no_2d`) | ¹³C shifts only, without HSQC and HMBC (default: ¹³C + HSQC + HMBC) |
| `--fast` | keep 3,000 instead of 20,000 PubChem candidates per screening route (default: full mode) |
| `--solvent` | solvent label passed to the PRISM generator (default `CD3OD`; `""` for none, as in the MARINA-Bench evaluation) |

`python scripts/run_compound.py --help` lists the same options; an unknown option stops the script with an error. The
environment variable `MANGROVE_JOBS` sets the number of worker processes (default 8). The options of the run are printed at
the start. The script prints the rank of the reference structure and the five best candidates with their ranking score, shift score,
mean absolute error and source.

## Reproducing the article

The scripts below reproduce the evaluation on MARINA-Bench and the tables and figures of the article (run them from the
repository root; `--help` describes every option). MARINA-Bench (`data.json`, CC BY-NC 4.0,
https://doi.org/10.5281/zenodo.23467494) is not redistributed here.

| Script | Purpose |
|---|---|
| `scripts/precompute_prism.py` | PRISM candidates for each benchmark compound (GPU recommended), with the formula or formula-free (`--noformula`) |
| `scripts/run_benchmark.py` | MANGROVE on MARINA-Bench in the six input configurations of Table 1; one JSON line per compound and configuration; `--variant NPMRD` adds the NP-MRD index |
| `scripts/make_tables.py` | Tables 1, 3 and S15 (bootstrap confidence intervals), McNemar tests and the comparison with ChefNMR2 |
| `scripts/make_figures.py` | Figs. 1–6 and S1 (Fig. 7 was drawn with ChemDraw) |
| `scripts/build_npmrd_index.py` | the optional NP-MRD index from the NP-MRD structure export, with the δC lookup table of the Zenodo data record (`--lookup-table MANGROVE_dC_lookup_table.json.gz`; `build-table` rebuilds the table) |

```
python scripts/precompute_prism.py --bench data.json --out prism_formula
python scripts/precompute_prism.py --bench data.json --out prism_noformula --noformula
python scripts/run_benchmark.py --bench data.json --out results/marina.jsonl --prism-dir prism_formula --prism-noformula-dir prism_noformula
python scripts/make_tables.py --results results/marina.jsonl --bench data.json --groups TableS3_per_compound_ranks.csv --out results/tables.md
python scripts/make_tables.py --ranks TableS3_per_compound_ranks.csv --out results/tables.md       # from the published per-compound ranks
python scripts/make_figures.py --ranks TableS3_per_compound_ranks.csv --bench data.json --results results/marina.jsonl --out figures
```

`TableS3_per_compound_ranks.csv` (ESI Table S3, also in the Zenodo data record) holds the rank of the correct structure for every
compound and configuration, the MARINA, MARINA+F and ChefNMR2 ranks and the source group of each compound. Fig. 2a–c, Fig. 6a and
Fig. S1 need summaries of nmr_db, the curated training database, which is not redistributed; these panels take the summaries as input
files. Fig. 5 uses the values of Table 4.

## Citation

If you use MANGROVE, please cite the accompanying article (citation to be added on publication) and this software
(see `CITATION.cff`):

T. H. Tran, K. X. Nguyen, Q.-H. Le-Ngoc, N. D. D. Nguyen, N. T. Nguyen and P. H. Dang, MANGROVE: retrieval-augmented,
generation-assisted ranking of natural-product structures from ¹³C and HSQC data, Zenodo, 2026,
DOI: 10.5281/zenodo.24685609 (all versions).

## Contact

Phu Hoang Dang, Faculty of Chemistry, University of Science, Vietnam National University Ho Chi Minh City
(dhphu@hcmus.edu.vn).

## License

The MANGROVE code is released under the MIT License (see `LICENSE`). The PRISM model code in `mangrove/prism_finetune/prism/`
is distributed under its own MIT License.
