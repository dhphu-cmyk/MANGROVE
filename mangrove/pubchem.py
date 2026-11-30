"""Screen 111.8 million PubChem compounds (offline, pubchem_feat/) for ONE spectrum.

Each fragment k: feat_k.npy (N x 11 counts), pred_k.npy (Morgan lookup-table dC, uint8 per C class), gnn_k.npy (GNN m0 dC, uint8),
smi_k.txt.gz (cid<TAB>smiles). Two screening routes (pred, gnn); each keeps the TOP highest-scoring candidates.
Score = 0,5 (s1 + s2): s1 = sum_class K[dC] / max(ns, n_dinh) (predicted dC falling on observed peaks), s2 = sum_peak max_class w(|peak - dC|) / ...
s2 is computed directly on the candidates that pass the filter (table T[v, peak]) -> same result as Hc of b14_sang, but without the N x 256 matrix.
"""
import gzip

import numpy as np

from . import config as CFG


def obs_counts(c13, hsqc):
    """Counts inferred from the spectrum (b14_hieu_chinh_loc.obs_counts)."""
    q = np.array(sorted(c13))
    hc = np.array([h[0] for h in hsqc]) if hsqc else np.zeros(0)
    nh = int(sum(1 for x in q if len(hc) and np.abs(hc - x).min() <= 0.6))
    return {"n_pk": len(q), "nh_obs": nh, "co_obs": int((q > 165).sum()), "sp2_obs": int(((q >= 100) & (q <= 165)).sum()),
            "sp3_obs": int((q < 100).sum()), "has_hsqc": bool(hsqc)}


def mask(F, o, A, Bt, mf=None):
    t = A + Bt * o["n_pk"]
    ns, nh, nco, nsp2, nac, nsp3 = F[:, 1], F[:, 2], F[:, 3], F[:, 4], F[:, 5], F[:, 6]
    d = ns - o["n_pk"]
    m = (d >= -t) & (d <= t + 1)
    if o["has_hsqc"]:  # no HSQC -> number of CH classes unknown
        m &= np.abs(nh - o["nh_obs"]) <= t
    m &= np.abs(nco - o["co_obs"]) <= max(1, A - 1)
    m &= np.abs(nsp2 - o["sp2_obs"]) <= t
    m &= np.abs(nsp3 + nac - o["sp3_obs"]) <= t
    if mf:
        m &= (F[:, 0] == mf["C"]) & (F[:, 10] == mf["heavy"])
    return m


def _tables(q):
    """K[d] (s1) and T[v, j] (s2, uint8 like Hc of b14_sang)."""
    d = np.arange(256)
    K = np.exp(-(d[:, None] - q[None, :]) ** 2 / (2 * CFG.SIGMA ** 2)).max(1).astype(np.float32); K[255] = 0
    qb = np.clip(np.rint(q), 0, 255).astype(np.int64)
    t = d[:, None] - qb[None, :]
    w = np.round(255 * np.exp(-t.astype(float) ** 2 / (2 * CFG.SIGMA ** 2)))
    T = np.where((np.abs(t) <= 6) & (d[:, None] < 251), w, 0).astype(np.uint8)
    return K, T


def screen_shard(args):
    """-> (k, {route: (row_indices, scores)}) top `top` per route in fragment k."""
    k, q, o, top, mf = args
    q = np.asarray(q, float)
    F = np.load(shard_dir(k) / f"feat_{k:04d}.npy").astype(np.int16)
    ns = F[:, 1].astype(np.int64); off = np.concatenate([[0], np.cumsum(ns)[:-1]])
    m = mask(F, o, CFG.FILTER_A, CFG.FILTER_B, mf)
    idx = np.flatnonzero(m)
    out = {}
    if not len(idx):
        return k, {"pred": (np.zeros(0, np.int32), np.zeros(0, np.float32)), "gnn": (np.zeros(0, np.int32), np.zeros(0, np.float32))}
    K, T = _tables(q)
    denom = np.maximum(ns[idx], o["n_pk"]).astype(np.float32)
    # positions of the C classes of filtered candidates in the flat array
    lens = ns[idx]; starts = off[idx]
    pos = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) + np.arange(lens.sum())
    seg = np.concatenate([[0], np.cumsum(lens)[:-1]])
    for route in ("pred", "gnn"):
        P = np.load(shard_dir(k) / f"{route}_{k:04d}.npy")
        Pm = P[pos].astype(np.int64)
        s1 = np.add.reduceat(K[Pm], seg) / denom
        s2 = np.maximum.reduceat(T[Pm], seg, axis=0).sum(1, dtype=np.float32) / 255.0 / denom
        s = 0.5 * (s1 + s2)
        ii = idx
        if len(ii) > top:
            j = np.argpartition(-s, top)[:top]; ii, s = ii[j], s[j]
        out[route] = (ii.astype(np.int32), s.astype(np.float32))
    return k, out


def fetch_smiles(args):
    """(k, rows) -> {row: (cid, smiles_2d, ik14, formula)}."""
    k, rows = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    want = set(rows); res = {}; mx = max(rows) if rows else -1
    p = shard_dir(k) / f"smi_{k:04d}.txt.gz"
    # Kaggle auto-extracts .gz when the dataset is uploaded (smi_k.txt): read both forms
    open_text = (lambda: gzip.open(p, "rt", encoding="utf-8")) if p.exists() else \
         (lambda: open(shard_dir(k) / f"smi_{k:04d}.txt", encoding="utf-8"))
    with open_text() as f:
        for i, l in enumerate(f):
            if i > mx:
                break
            if i in want:
                cid, s = l.rstrip("\n").split("\t", 1)
                m = Chem.MolFromSmiles(s)
                if m is None:
                    continue
                Chem.RemoveStereochemistry(m)
                for at in m.GetAtoms():
                    at.SetIsotope(0)
                try:
                    res[i] = (cid, Chem.MolToSmiles(m), Chem.MolToInchiKey(m)[:14], rdMolDescriptors.CalcMolFormula(m))
                except Exception:
                    pass
    return k, res


def shard_dir(k):
    """Fragments >= MANH_NPMRD live in a separate NP-MRD folder (27/11)."""
    return CFG.NPMRD if k >= CFG.NPMRD_SHARD_START else CFG.PUB


def list_shards(root=None):
    root = root or CFG.PUB
    if not root.exists():
        return []
    return sorted(int(p.stem[4:8]) for p in root.glob("gnn_*.npy") if (root / f"pred_{p.stem[4:8]}.npy").exists())
