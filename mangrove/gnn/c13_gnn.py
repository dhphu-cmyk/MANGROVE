"""dC predictor using a graph neural network (MPNN, plain PyTorch, no PyG needed).

Two-stage training:
  1) pretrain on ACD-predicted dC (Nuzillard, with atom indices): per-carbon L1 loss;
  2) fine-tune on experimental spectra WITHOUT atom assignment (NMRShiftDB + nmr_db): Hungarian matching between equivalent
     carbon classes (predicted) and experimental peaks, constrained by carbon type when n_h is known; 20 % ACD batches mixed in to retain the base.
Commands:
  python c13_gnn.py train --data DATA --out OUT [--seed 0] [--ep1 2] [--ep2 30] [--hours_limit 5] [--limit N]
  python c13_gnn.py eval  --data DATA --ckpt a.pt[,b.pt] --out results.jsonl         (MAE on test.jsonl.gz)
  python c13_gnn.py predict --ckpt a.pt[,b.pt] --smiles ds.txt --out predictions.jsonl   (per line: smi -> [[delta, n_h], ...] per class)
"""
import argparse, glob, gzip, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")
ELEM = {s: i for i, s in enumerate(["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se"])}
HYB = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1, Chem.HybridizationType.SP3: 2}
SOLV = ["", "CDCl3", "DMSO-d6", "CD3OD", "C5D5N", "acetone-d6", "D2O", "C6D6", "CD3CN", "other"]
SOLV_ALIAS = {"cdcl3": "CDCl3", "chloroform-d": "CDCl3", "dmso-d6": "DMSO-d6", "dmso": "DMSO-d6", "(cd3)2so": "DMSO-d6",
              "cd3od": "CD3OD", "methanol-d4": "CD3OD", "meod": "CD3OD", "c5d5n": "C5D5N", "pyridine-d5": "C5D5N",
              "acetone-d6": "acetone-d6", "(cd3)2co": "acetone-d6", "d2o": "D2O", "c6d6": "C6D6", "cd3cn": "CD3CN"}
NF = 10  # number of atom feature fields (one embedding table per field)
FDIM = [14, 8, 6, 4, 5, 3, 3, 7, 7, 3]
MU, SD = 100.0, 50.0


def solv_id(s):
    s = (s or "").strip()
    if not s:
        return 0
    v = SOLV_ALIAS.get(s.lower().replace(" ", ""))
    return SOLV.index(v) if v else SOLV.index("other")


def featurize(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None or m.GetNumAtoms() == 0 or m.GetNumAtoms() > 200:
        return None
    ri = m.GetRingInfo()
    X = np.zeros((m.GetNumAtoms(), NF), dtype=np.uint8)
    for a in m.GetAtoms():
        i = a.GetIdx()
        rs = [s for s in range(3, 9) if ri.IsAtomInRingOfSize(i, s)]
        X[i] = [ELEM.get(a.GetSymbol(), 12), min(a.GetDegree(), 7), min(a.GetTotalNumHs(), 5),
                HYB.get(a.GetHybridization(), 3), min(ri.NumAtomRings(i), 4), {-1: 0, 0: 1, 1: 2}.get(a.GetFormalCharge(), 1),
                int(a.GetIsAromatic()) + 1,
                min(rs) - 2 if rs else 0, max(rs) - 2 if rs else 0, int(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED) + 1]
    E, B = [], []
    for b in m.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        t = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3}.get(b.GetBondType(), 0)
        code = t * 4 + int(b.GetIsConjugated()) * 2 + int(b.IsInRing())
        E += [(u, v), (v, u)]; B += [code, code]
    rank = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    isc = np.array([a.GetSymbol() == "C" for a in m.GetAtoms()])
    nh = np.array([a.GetTotalNumHs() for a in m.GetAtoms()], dtype=np.int8)
    return {"x": X, "e": np.array(E, dtype=np.int32).reshape(-1, 2), "b": np.array(B, dtype=np.uint8),
            "rank": np.array(rank, dtype=np.int32), "isc": isc, "nh": nh}


class Net(nn.Module):
    def __init__(self, h=256, L=6):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(d, h) for d in FDIM])
        self.semb = nn.Embedding(len(SOLV), h)
        self.bemb = nn.Embedding(16, h)
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(L)])
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(3 * h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(L)])
        self.norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(L)])
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h // 2), nn.SiLU(), nn.Linear(h // 2, 1))

    def forward(self, x, ei, b, mol, solv, nmol):
        h = sum(e(x[:, k]) for k, e in enumerate(self.emb)) + self.semb(solv)[mol]
        be = self.bemb(b)
        cnt = torch.zeros(nmol, 1, device=h.device).index_add_(0, mol, torch.ones(len(mol), 1, device=h.device))
        for msg, upd, nrm in zip(self.msg, self.upd, self.norm):
            m = msg(torch.cat([h.index_select(0, ei[:, 0]), be], 1))
            agg = torch.zeros_like(h).index_add_(0, ei[:, 1], m)
            g = (torch.zeros(nmol, h.shape[1], device=h.device).index_add_(0, mol, h) / cnt).index_select(0, mol)
            h = nrm(h + upd(torch.cat([h, agg, g], 1)))
        g = (torch.zeros(nmol, h.shape[1], device=h.device).index_add_(0, mol, h) / cnt).index_select(0, mol)
        return self.head(torch.cat([h, g], 1)).squeeze(1) * SD + MU


def collate(items, dev):
    xs, es, bs, mols, solv, off = [], [], [], [], [], 0
    for k, (f, s) in enumerate(items):
        n = len(f["x"]); xs.append(f["x"]); es.append(f["e"] + off); bs.append(f["b"])
        mols.append(np.full(n, k, dtype=np.int64)); solv.append(s); off += n
    T = lambda a, dt: torch.from_numpy(np.concatenate(a)).to(dev, dt)
    e = np.concatenate(es) if es else np.zeros((0, 2), np.int32)
    return (T(xs, torch.long), torch.from_numpy(e).to(dev, torch.long), T(bs, torch.long), T(mols, torch.long),
            torch.tensor(solv, device=dev, dtype=torch.long), len(items))


def classes(f):
    """Equivalent carbon classes: list of (atom indices, n_h)."""
    d = {}
    for i in np.where(f["isc"])[0]:
        d.setdefault(int(f["rank"][i]), []).append(int(i))
    return [(v, int(f["nh"][v[0]])) for v in d.values()]


def set_loss(pred, items, starts, dev):
    """pred: dC per atom for the whole batch. Hungarian matching (predicted class <-> experimental peak), L1 on matched pairs + 0,3*L1 for unmatched classes."""
    pn = pred.detach().cpu().numpy(); idx_p, tgt, w = [], [], []
    for (f, obs), st in zip(items, starts):
        cl = classes(f)
        if not cl or not obs:
            continue
        pc = np.array([pn[st + np.array(a)].mean() for a, _ in cl])
        o = np.array([x[0] for x in obs]); ot = np.array([x[1] for x in obs])
        C = np.abs(pc[:, None] - o[None, :])
        nh = np.array([t for _, t in cl])
        C = C + 50.0 * ((ot[None, :] >= 0) & (nh[:, None] != ot[None, :]))
        r, c = linear_sum_assignment(C)
        used = set(r.tolist())
        for i, j in zip(r, c):
            idx_p.append([st + a for a in cl[i][0]]); tgt.append(o[j]); w.append(1.0)
        for i in range(len(cl)):
            if i not in used:
                idx_p.append([st + a for a in cl[i][0]]); tgt.append(o[np.argmin(np.abs(o - pc[i]))]); w.append(0.3)
    if not tgt:
        return None
    flat = torch.tensor([a for g in idx_p for a in g], device=dev)
    grp = torch.tensor([k for k, g in enumerate(idx_p) for _ in g], device=dev)
    s = torch.zeros(len(idx_p), device=dev).index_add_(0, grp, pred.index_select(0, flat))
    n = torch.zeros(len(idx_p), device=dev).index_add_(0, grp, torch.ones(len(flat), device=dev))
    tg = torch.tensor(tgt, device=dev, dtype=torch.float32); ww = torch.tensor(w, device=dev)
    return ((s / n - tg).abs() * ww).sum() / ww.sum()


def open_text(p):
    """Kaggle auto-extracts .gz on upload: accept both a.jsonl.gz and a.jsonl."""
    if os.path.exists(p):
        return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")
    q = p[:-3] if p.endswith(".gz") else p + ".gz"
    return open_text(q) if os.path.exists(q) else open(p)


def find_files(data, pattern):
    return sorted(set(glob.glob(f"{data}/{pattern}.jsonl.gz")) | set(glob.glob(f"{data}/{pattern}.jsonl")))


def load(paths, kind, limit=None):
    out = []
    for p in paths:
        for l in open_text(p):
            r = json.loads(l); f = featurize(r["smi"])
            if f is None:
                continue
            if kind == "nuz":
                a = np.array(r["a"]); ok = (a < len(f["x"]))
                if not ok.all() or not f["isc"][a].all():
                    continue
                out.append((f, (a, np.array(r["d"], dtype=np.float32)), 0))
            else:
                out.append((f, r["obs"], solv_id(r.get("solv", "")), r.get("id")))
            if limit and len(out) >= limit:
                return out
    return out


def _load_job(args):
    return load(*args)


def load_par(paths, kind, limit, jobs):
    if limit or jobs <= 1 or len(paths) == 1:
        return load(paths, kind, limit)
    from multiprocessing import Pool
    with Pool(min(jobs, len(paths))) as pool:
        parts = pool.map(_load_job, [([p], kind, None) for p in paths])
    return [x for p in parts for x in p]


def run_batch(net, batch, kind, dev):
    if kind == "nuz":
        x, ei, b, mol, solv, nm = collate([(f, s) for f, _, s in batch], dev)
        pred = net(x, ei, b, mol, solv, nm)
        idx, tg, st = [], [], 0
        for f, (a, d), _ in batch:
            idx.append(a + st); tg.append(d); st += len(f["x"])
        idx = torch.from_numpy(np.concatenate(idx)).to(dev); tg = torch.from_numpy(np.concatenate(tg)).to(dev)
        return (pred.index_select(0, idx) - tg).abs().mean()
    x, ei, b, mol, solv, nm = collate([(r[0], r[2]) for r in batch], dev)
    pred = net(x, ei, b, mol, solv, nm)
    starts = np.cumsum([0] + [len(r[0]["x"]) for r in batch[:-1]])
    return set_loss(pred, [(r[0], r[1]) for r in batch], starts, dev)


@torch.no_grad()
def predict_classes(nets, items, dev, bs=256):
    """items: [(feature, solv)] -> per molecule: list of (mean class delta, n_h)."""
    out = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        x, ei, b, mol, solv, nm = collate(chunk, dev)
        pred = torch.stack([n(x, ei, b, mol, solv, nm) for n in nets]).mean(0).cpu().numpy()
        st = 0
        for f, _ in chunk:
            out.append([(float(pred[st + np.array(a)].mean()), t) for a, t in classes(f)]); st += len(f["x"])
    return out


def mae_hung(pc, obs):
    if not pc or not obs:
        return None
    p = np.array([x[0] for x in pc]); o = np.array([x[0] for x in obs])
    D = np.abs(o[:, None] - p[None, :]); r, c = linear_sum_assignment(D)
    return float(D[r, c].mean())


def evaluate(nets, rows, dev):
    pcs = predict_classes(nets, [(r[0], r[2]) for r in rows], dev)
    v = [mae_hung(pc, r[1]) for pc, r in zip(pcs, rows)]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else float("nan"), pcs


def load_nets(ckpts, dev):
    nets = []
    for c in ckpts.split(","):
        sd = torch.load(c, map_location=dev); n = Net(**sd.get("cfg", {})).to(dev); n.load_state_dict(sd["model"]); n.eval()
        nets.append(n)
    return nets


def train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    log = lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True)
    nuz = load_par(find_files(a.data, "nuz_*"), "nuz", a.limit, a.jobs)
    exp = load_par([f"{a.data}/nsdb.jsonl.gz"], "exp", a.limit, 1) + load_par([f"{a.data}/nmrdb_train.jsonl.gz"], "exp", a.limit, 1)
    val = load([f"{a.data}/nmrdb_val.jsonl.gz"], "exp", a.limit)
    log(f"ACD {len(nuz)} | experimental {len(exp)} | val {len(val)} | load {time.time() - t0:.0f} s")
    cfg = {"h": a.h, "L": a.L}
    net = Net(**cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    hist, best = [], 1e9

    def save(name, extra):
        torch.save({"model": net.state_dict(), "cfg": cfg, **extra}, f"{a.out}/{name}")

    def epoch(rows, kind, mix=None, lr=None):
        if lr:
            for g in opt.param_groups:
                g["lr"] = lr
        net.train(); order = np.random.permutation(len(rows)); tot, k = 0.0, 0
        for i in range(0, len(order), a.bs):
            batch = [rows[j] for j in order[i:i + a.bs]]
            loss = run_batch(net, batch, kind, dev)
            if mix is not None and random.random() < 0.2:
                l2 = run_batch(net, [mix[j] for j in np.random.randint(0, len(mix), a.bs)], "nuz", dev)
                loss = l2 if loss is None else loss + 0.5 * l2
            if loss is None:
                continue
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
            tot += float(loss.detach()); k += 1
            if (time.time() - t0) / 3600 > a.hours_limit:
                break
        return tot / max(k, 1)

    for ep in range(a.ep1):
        lr = a.lr * (0.5 ** ep)
        l = epoch(nuz, "nuz", lr=lr); net.eval(); v, _ = evaluate([net], val, dev)
        hist.append({"stage": 1, "epoch": ep, "loss": l, "val_mae": v, "hours": (time.time() - t0) / 3600})
        log(f"[1] ep {ep} loss {l:.3f} | val MAE {v:.3f} ppm"); save("acd.pt", {"val_mae": v})
        if (time.time() - t0) / 3600 > a.hours_limit:
            break
    bad = 0
    for ep in range(a.ep2):
        lr = a.lr2 * 0.5 * (1 + math.cos(math.pi * ep / max(1, a.ep2)))
        l = epoch(exp, "exp", mix=nuz if nuz else None, lr=lr); net.eval(); v, _ = evaluate([net], val, dev)
        hist.append({"stage": 2, "epoch": ep, "loss": l, "val_mae": v, "hours": (time.time() - t0) / 3600})
        log(f"[2] ep {ep} loss {l:.3f} | val MAE {v:.3f} ppm")
        if v < best:
            best, bad = v, 0; save("best.pt", {"val_mae": v, "epoch": ep}); log("  -> best.pt")
        else:
            bad += 1
        json.dump(hist, open(f"{a.out}/history.json", "w"), indent=1)
        if bad >= a.patience or (time.time() - t0) / 3600 > a.hours_limit:
            break
    if not os.path.exists(f"{a.out}/best.pt"):
        save("best.pt", {"val_mae": best})
    json.dump(hist, open(f"{a.out}/history.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["train", "eval", "predict"])
    ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--ckpt"); ap.add_argument("--smiles")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ep1", type=int, default=2); ap.add_argument("--ep2", type=int, default=30)
    ap.add_argument("--hours_limit", type=float, default=5.0); ap.add_argument("--limit", type=int); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr2", type=float, default=3e-4)
    ap.add_argument("--h", type=int, default=256); ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--patience", type=int, default=5); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "train":
        return train(a)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = load_nets(a.ckpt, dev)
    if a.mode == "eval":
        rows = load([f"{a.data}/test.jsonl.gz"], "exp", a.limit)
        m, pcs = evaluate(nets, rows, dev)
        with open(a.out, "w", encoding="utf-8") as fo:
            for r, pc in zip(rows, pcs):
                fo.write(json.dumps({"id": r[3], "mae": mae_hung(pc, r[1]), "pred": [[round(d, 2), t] for d, t in pc]}) + "\n")
        print(f"test MAE (Hungary, {len(rows)} compounds): {m:.3f} ppm")
    else:
        smis = [s.strip() for s in open(a.smiles, encoding="utf-8") if s.strip()]
        with open(a.out, "w", encoding="utf-8") as fo:
            for i in range(0, len(smis), 4096):
                part = smis[i:i + 4096]; fs = [featurize(s) for s in part]
                ok = [(f, 0) for f in fs if f is not None]
                pcs = iter(predict_classes(nets, ok, dev))
                for s, f in zip(part, fs):
                    pc = next(pcs) if f is not None else None
                    fo.write(json.dumps({"smi": s, "pred": [[round(d, 2), t] for d, t in pc] if pc else None}) + "\n")
                print(min(i + 4096, len(smis)), "/", len(smis), flush=True)


if __name__ == "__main__":
    main()
