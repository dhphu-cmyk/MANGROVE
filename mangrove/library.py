"""Search the lucy library (495 894 compounds, predicted dC) by 13C spectrum: histogram cosine -> top 1000 -> Hungarian score -> top 50.
The library histogram is computed once and stored in the cache folder (cache/).
"""
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

from . import config as CFG

GRID = np.arange(0, 241, 1.0)


def hist_rows(starts, ends, deltas):
    H = np.zeros((len(starts), len(GRID)), dtype=np.float32)
    for r, (a, b) in enumerate(zip(starts, ends)):
        idx = np.clip(np.rint(deltas[a:b]).astype(int), 0, len(GRID) - 1)
        np.add.at(H[r], idx, 1.0)
    H = gaussian_filter1d(H, CFG.SIGMA, axis=1)
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
    return H


def hung(q, c):
    """Gaussian match score (higher = better), as in b3a_mo_rong.hung."""
    if len(c) == 0:
        return 0.0
    D = np.abs(q[:, None] - c[None, :]); S = np.exp(-D ** 2 / (2 * CFG.SIGMA ** 2))
    r, k = linear_sum_assignment(-S)
    return float(S[r, k].sum() / max(len(q), len(c)))


class LucyLibrary:
    def __init__(self, report=print):
        t = time.time()
        L = np.load(CFG.LUCY_NPZ)
        self.ik14 = L["ik14"]; self.formula = L["formula"]; self.off = L["offsets"]; self.dl = L["deltas"]
        self.smiles = open(CFG.LUCY_SMI, encoding="utf-8").read().split("\n")
        CFG.CACHE_DIR.mkdir(exist_ok=True)
        p = CFG.CACHE_DIR / "lucy_hist.npy"
        if p.exists():
            self.LH = np.load(p, mmap_mode="r")
        else:
            report("Building the lucy library histogram (one-time, about 1–2 min)…")
            off, dl = self.off, self.dl
            self.LH = np.vstack([hist_rows(off[a:min(len(off) - 1, a + 50000)], off[a + 1:min(len(off) - 1, a + 50000) + 1], dl)
                                 for a in range(0, len(off) - 1, 50000)])
            np.save(p, self.LH)
            self.LH = np.load(p, mmap_mode="r")
        self.fi = {}
        for i, f in enumerate(self.formula):
            self.fi.setdefault(str(f), []).append(i)
        self.n = len(self.ik14)
        report(f"lucy library: {self.n:,} compounds ({time.time() - t:.0f} s)")

    def lib_d(self, i):
        return self.dl[self.off[i]:self.off[i + 1]].astype(np.float64)

    def lookup(self, q, mol_formula=None, n=CFG.TOP_LIBRARY):
        """-> [(ik14, smiles, hung)] best first. mol_formula: only consider compounds with exactly this formula."""
        q = np.asarray(q, float)
        qh = hist_rows([0], [len(q)], q.astype(np.float32))[0]
        if mol_formula:
            idx = np.array(self.fi.get(mol_formula, []), dtype=np.int64)
            if not len(idx):
                return []
            cos = np.asarray(self.LH[idx] @ qh)
            cand = idx[np.argsort(-cos)[:CFG.TOPN_COSINE]]
        else:
            cos = np.asarray(self.LH @ qh)
            cand = np.argpartition(-cos, CFG.TOPN_COSINE)[:CFG.TOPN_COSINE]
        hs = np.array([hung(q, self.lib_d(i)) for i in cand])
        o = np.argsort(-hs)[:n]
        return [(str(self.ik14[cand[j]]), str(self.smiles[cand[j]]), float(hs[j])) for j in o]
