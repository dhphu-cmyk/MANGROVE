"""Paths and parameters of the structure-proposal tool. Edit here if the data location changes."""
import os
from pathlib import Path

import sys

APP = Path(__file__).resolve().parent.parent
# Data folder (PubChem index, retrieval library, GNN and PRISM weights): MANGROVE_DATA, default <repo>/data
_DATA_DIR = Path(os.environ.get("MANGROVE_DATA") or APP / "data")


def _data_path(rel):
    return _DATA_DIR / rel


NM = _DATA_DIR
PUB = _data_path("pubchem_feat")
# 27/11: NP-MRD fragments (fragment number >= NPMRD_SHARD_START, CC BY-NC) live in a separate folder; screened only when the request enables "npmrd"
NPMRD = Path(os.environ["MANGROVE_NPMRD"]) if os.environ.get("MANGROVE_NPMRD") else _data_path("npmrd_feat")  # Kaggle: set this variable
NPMRD_SHARD_START = 9000
LUCY_NPZ = _data_path("ext/lucy_lib.npz")
LUCY_SMI = _data_path("ext/lucy_lib_smiles.txt")
CKPT_C13 = ",".join(str(_data_path(f"gnn_c13/{m}/best.pt")) for m in ("m0", "m1"))
CKPT_H1 = ",".join(str(_data_path(f"gnn_h1/{m}/best.pt")) for m in ("h0", "h1"))
CKPT_PRISM = _data_path("prism_formula/B/best.pt")
# 26/11 (internal test B22): PRISM fine-tuned with the formula randomly dropped; used ONLY when there is NO formula and there IS HSQC
# (cross-validated mode); with a formula, version 4 is still used (B22 is not better). Separate ranking model: models/xgb_prism_noformula_2d.json.
CKPT_PRISM_NOFORMULA = _data_path("prism_noformula/best.pt")
# Python interpreter used to run PRISM in a subprocess (needs torch; a GPU is recommended): MANGROVE_PRISM_PYTHON, default current
PY_PRISM = Path(os.environ.get("MANGROVE_PRISM_PYTHON") or sys.executable)

MODELS_DIR = APP / "models"
RESULTS_DIR = Path(os.environ.get("MANGROVE_RESULTS", str(APP / "results")))
CACHE_DIR = Path(os.environ.get("MANGROVE_CACHE", str(APP / "cache")))  # cache computed once (lucy library histogram)

# parameters of the final hop20k + 2D version (internal reports: phase B, B14)
SIGMA = 2.0          # ppm, screening and Hungarian matching
PEN = 4.0            # ppm, penalty for an empty slot in Hungarian matching
FILTER_A, FILTER_B = 4.0, 0.2   # count-filter tolerance: t = A + B * n_dinh
TOP_SCREEN = 20000     # PubChem candidates kept per screening route (lookup table, GNN)
TOP_SCREEN_FAST = 3000
TOP_LIBRARY = 50    # lucy library candidates
TOPN_COSINE = 1000
RERANK_TOP = 50             # number of candidates passed to the ranking model
PRISM_BEAM, PRISM_NS, PRISM_T, PRISM_TOP_P = 50, 1024, 0.9, 0.95
# 25/11 (internal test B19): 128 -> 1 024 samples R@1 34,9 -> 36,8 %, R@10 39,2 -> 42,1 %; 4 096 samples 38,3 / 45,9 % (option "sau")
PRISM_NS_DEEP = 4096
PRISM_BATCH = 256       # sample in batches so the Arc GPU does not run out of memory (like the B19 sampler on Kaggle)
N_WORKERS = int(os.environ.get("MANGROVE_JOBS", "8"))  # > 8: OpenBLAS runs out of memory, Drive shuts down (internal status note B14)
PORT = int(os.environ.get("MANGROVE_PORT", "8766"))
