"""Score candidates with dC GNN (m0 + m1) and dH GNN (h0 + h1); HSQC/HMBC features for ranking.

Score s (lower = better): Hungarian |dC observed - dC predicted| (empty slot PEN ppm) / number of peaks; with HSQC, add 0,5 x (mean min cost of HSQC pairs
+ 2 x fraction of predicted CH classes without an observed pair), cost = |ddC|/3 + |ddH|/0,3.
Runs in Pool worker processes (khoi_tao loads the GNN once per process).
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import config as CFG

sys.path.insert(0, str(Path(__file__).resolve().parent / "gnn"))
W = {}
N2D = ["hs_obs", "hs_obs_f", "hs_cov", "hs_diff", "q_diff", "hm_f", "hm_f2", "hm_n"]
REL = {"hs_obs": min, "hs_obs_f": max, "hs_cov": max, "hm_f": max, "hm_f2": max}


def init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    import c13_gnn as DG
    import h1_gnn as DH
    W.update(DG=DG, DH=DH, nc=DG.load_nets(CFG.CKPT_C13, torch.device("cpu")), nh=DH.load_nets(CFG.CKPT_H1, torch.device("cpu")))


def predict_shifts(smis, need_h=True):
    """-> [(smi, pc, ph)]; pc = [(dC class, n_H)], ph = [(dH, n_H, first atom)] or None."""
    if not W:
        init_worker()
    DG, DH = W["DG"], W["DH"]
    fs = [(DG.featurize(s), s) for s in smis]
    fs = [(f, s) for f, s in fs if f is not None]
    if not fs:
        return []
    na = max(len(f["x"]) for f, _ in fs)
    bs = 256 if na <= 60 else (64 if na <= 120 else 16)
    pcs = DG.predict_classes(W["nc"], [(f, 0) for f, _ in fs], "cpu", bs=bs)
    phs = DH.predict_h(W["nh"], [(f, 0) for f, _ in fs], "cpu", bs=bs) if need_h else [None] * len(fs)
    return [(s, pc, ph) for (f, s), pc, ph in zip(fs, pcs, phs)]


def score(f_cls, q, hs, pc, ph):
    c = np.array([p[0] for p in pc]); n = len(q); m = len(c); k = max(n, m)
    C = np.full((k, k), CFG.PEN); C[:n, :m] = np.abs(q[:, None] - c[None, :])
    r, cc = linear_sum_assignment(C); sc = C[r, cc].sum() / n
    assignment = {int(i): int(j) for i, j in zip(r, cc) if i < n and j < m}  # observed peak i <-> class j
    if len(hs):
        atom_cls = {}
        for j, (a, _) in enumerate(f_cls):
            for x in a:
                atom_cls[x] = j
        dh = {}
        for d, nh, at in ph:
            j = atom_cls.get(int(at))
            if j is not None:
                dh.setdefault(j, []).append(d)
        P = np.array([[c[j], np.mean(v)] for j, v in dh.items()]) if dh else np.zeros((0, 2))
        if len(P):
            Cm = np.abs(hs[:, None, 0] - P[None, :, 0]) / 3 + np.abs(hs[:, None, 1] - P[None, :, 1]) / 0.3
            sc += 0.5 * (float(np.minimum(Cm.min(1), 5).mean()) + 2 * float((Cm.min(0) >= 1.5).mean()))
        else:
            sc += 0.5 * 7
    return float(sc), assignment


def score_batch(args):
    """(smis, q, hs) -> [(smi, s, pc, ph, gan)]. Empty hs -> 13C only (no dH prediction)."""
    smis, q, hs = args
    q = np.asarray(q, float); hs = np.asarray(hs, float).reshape(-1, 2)
    DG = None
    out = []
    for s, pc, ph in predict_shifts(smis, need_h=bool(len(hs))):
        if not pc:
            continue
        DG = W["DG"]
        f = DG.featurize(s)
        sc, assignment = score(DG.classes(f), q, hs, pc, ph or [])
        out.append((s, sc, [[round(p[0], 2), p[1]] for p in pc], [[round(d, 3), nh, int(at)] for d, nh, at in (ph or [])], assignment))
    return out


def features_2d(smi, q, hsqc, hmbc, pc, ph):
    """14 - 6 = 8 base N2D features (the 'tru_tot' part and hd_thieu are computed outside, over the whole top-50 set)."""
    from rdkit import Chem
    if not W:
        import c13_gnn as DG
        W["DG"] = DG
    DG = W["DG"]
    f = DG.featurize(smi)
    if pc is None or ph is None or f is None:
        return None
    cl = DG.classes(f)
    if len(cl) != len(pc):
        return None
    cls_of_atom = {}
    for j, (a, nh) in enumerate(cl):
        for x in a:
            cls_of_atom[x] = j
    dh_cls = {}
    for d, nh, at in ph:
        j = cls_of_atom.get(int(at))
        if j is not None:
            dh_cls.setdefault(j, []).append(d)
    dC = np.array([p[0] for p in pc]); nH = np.array([nh for _, nh in cl])
    ch = [j for j in range(len(cl)) if nH[j] > 0 and j in dh_cls]
    out = {}
    hs = np.array([[x[0], x[1]] for x in hsqc]) if hsqc else np.zeros((0, 2))
    if len(ch) and len(hs):
        P = np.array([[dC[j], np.mean(dh_cls[j])] for j in ch])
        Cm = np.abs(hs[:, None, 0] - P[None, :, 0]) / 3 + np.abs(hs[:, None, 1] - P[None, :, 1]) / 0.3
        mn = Cm.min(1); am = Cm.argmin(1)
        nC_hsqc = len(set(np.round(hs[:, 0] / 0.3)))
        out.update(hs_obs=float(np.minimum(mn, 5).mean()), hs_obs_f=float((mn < 1.5).mean()),
                   hs_cov=float((Cm.min(0) < 1.5).mean()), hs_diff=float(len(ch) - nC_hsqc))
        h_cls = [(hs[i, 1], ch[am[i]]) for i in range(len(hs)) if mn[i] < 3.0]
    else:
        out.update(hs_obs=5.0, hs_obs_f=0.0, hs_cov=0.0, hs_diff=float(len(ch))); h_cls = []
    qa = np.array(q, float)
    qq = [x for x in qa if not len(hs) or np.min(np.abs(hs[:, 0] - x)) > 0.4]
    out["q_diff"] = float(int((nH == 0).sum()) - len(qq))
    Dm = np.abs(qa[:, None] - dC[None, :]); r, c = linear_sum_assignment(Dm)
    peak_cls = {int(i): int(j) for i, j in zip(r, c)}
    m = Chem.MolFromSmiles(smi)
    dist = Chem.GetDistanceMatrix(m) if m is not None and m.GetNumAtoms() == len(f["x"]) else None
    n_used = n_ok = n_ok2 = 0
    if dist is not None and hmbc and h_cls:
        for dc_, dh_ in [(x[0], x[1]) for x in hmbc]:
            ip = int(np.argmin(np.abs(qa - dc_)))
            if abs(qa[ip] - dc_) > 0.6 or ip not in peak_cls:
                continue
            ys = {j for h, j in h_cls if abs(h - dh_) < 0.03}
            if not ys:
                continue
            n_used += 1; X = cl[peak_cls[ip]][0]
            dd = min(dist[x][y] for j in ys for y in cl[j][0] for x in X)
            n_ok += int(1 <= dd <= 3); n_ok2 += int(1 <= dd <= 2)
    out.update(hm_f=n_ok / n_used if n_used else 0.0, hm_f2=n_ok2 / n_used if n_used else 0.0, hm_n=float(n_used))
    return [out[k] for k in N2D]
