"""1H features for the ranking model: the input is a plain dH LIST (no integrals, no multiplicities), used as in
MARINA-Bench (h1 = dH column of the HSQC peak list) and as 1H signal centers picked from the FID (fid_processing).

Predicted dH: GNN h0 + h1 (scoring.predict_shifts), one value per H-bearing carbon [dH, H count, atom index].
Each observed dH and each predicted carbon counts as one unit (CH2 is not split into two H, since the observed list may hold one or two values).
  h_hung   mean min(|ddH|, 1) over Hungarian matched pairs (rectangular matrix, min(M, P) pairs matched)
  h_obs    mean distance from each observed dH to the nearest predicted dH (capped at 1,0)
  h_cov    fraction of predicted H-bearing carbons with an observed dH within 0,15 ppm;  h_cov3: within 0,30 ppm
  h_chenh  (P - M) / max(P, 1), P = number of predicted H-bearing carbons, M = number of observed dH
  h_w1     Wasserstein-1 (ppm) between the two uniform distributions (observed / predicted)
  h_vung   L1 between fractions over 8 dH regions
  *_tru_tot: minus the best value within the compound's top 50; h_thieu = 1 when the candidate has no dH prediction
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

REGIONS = [-1, 1.3, 2.2, 3.0, 4.4, 6.0, 7.0, 8.0, 20]
H1_NAMES = ["h_hung", "h_obs", "h_cov", "h_cov3", "h_diff", "h_w1", "h_region"]
REL = {"h_hung": min, "h_obs": min, "h_cov": max, "h_w1": min, "h_region": min}
H1_NAMES_FULL = H1_NAMES + [n + "_minus_best" for n in REL] + ["h_missing"]


def predict_h_batch(smis):
    """Runs in a Pool worker process (GNN already loaded by khoi_tao): -> [(smi, ph)]."""
    from . import scoring as SC
    return [(s, ph) for s, _, ph in SC.predict_shifts(list(smis), need_h=True)]


def _w1(a, b):
    x = np.concatenate([a, b]); o = np.argsort(x); x = x[o]
    c = np.cumsum(np.concatenate([np.full(len(a), 1 / len(a)), np.full(len(b), -1 / len(b))])[o])
    return float(np.sum(np.abs(c[:-1]) * np.diff(x)))


def h1_features(h1, ph):
    m = np.asarray(sorted(float(x) for x in h1), float)
    p = np.asarray([d for d, nh, _ in ph if nh > 0], float)
    if len(m) == 0 or len(p) == 0:
        return None
    D = np.abs(m[:, None] - p[None, :]); C = np.minimum(D, 1.0); r, c = linear_sum_assignment(C)
    hm = np.histogram(m, REGIONS)[0] / len(m); hp = np.histogram(p, REGIONS)[0] / len(p)
    f = dict(h_hung=float(C[r, c].mean()), h_obs=float(C.min(1).mean()), h_cov=float((D.min(0) < 0.15).mean()),
             h_cov3=float((D.min(0) < 0.30).mean()), h_diff=(len(p) - len(m)) / max(len(p), 1),
             h_w1=_w1(m, p), h_region=float(np.abs(hm - hp).sum()))
    return [f[k] for k in H1_NAMES]


def h1_features_top(h1, ph_by_key):
    """ph_by_key: {ik14: ph or None} in top-50 order -> {ik14: H1_NAMES_FULL feature vector}."""
    v = {k: h1_features(h1, ph) for k, ph in ph_by_key.items() if ph}
    v = {k: x for k, x in v.items() if x is not None}
    best = {n: fn((x[H1_NAMES.index(n)] for x in v.values()), default=0.0) for n, fn in REL.items()}
    out = {}
    for k in ph_by_key:
        x = v.get(k)
        out[k] = (x + [x[H1_NAMES.index(n)] - best[n] for n in REL] + [0.0]) if x is not None else [np.nan] * (len(H1_NAMES_FULL) - 1) + [1.0]
    return out
