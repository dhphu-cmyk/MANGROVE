"""dH predictor using a GNN — reuses the c13_gnn.py architecture (MPNN), encoder initialized from the dC model.

Trained on nmr_db 1H WITHOUT atom assignment: each equivalent H class (H on the same carbon, merged by symmetry class) is expanded into
so_H units; experimental peaks are expanded by integral; Hungarian matching unit <-> unit (rectangular problem: extra OH/NH peaks are ignored),
L1 on matched pairs + 0,3*L1 for unmatched predicted units (to the nearest peak). Only carbon-bound H are predicted.
Commands:
  python h1_gnn.py train --data DATA --init dc_best.pt --out OUT [--ep 40] [--hours_limit 3]
  python h1_gnn.py eval --data DATA --ckpt a.pt[,b.pt] --out e.jsonl
  python h1_gnn.py predict --ckpt a.pt[,b.pt] --smiles ds.txt --out p.jsonl   (per CH class: [dH, n_H, first_atom_index])
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c13_gnn as G  # noqa: E402

MU, SD = 4.0, 2.5


class NetH(G.Net):
    def forward(self, *a):
        return (super().forward(*a) - G.MU) / G.SD * SD + MU


def classes_h(f):
    """CH classes: (atom indices, total H count), merged by symmetry class of the H-bearing carbon."""
    d = {}
    for i in np.where(f["isc"])[0]:
        if f["nh"][i] > 0:
            d.setdefault(int(f["rank"][i]), []).append(int(i))
    return [(v, int(sum(f["nh"][j] for j in v))) for v in d.values()]


def units(pc_vals, cl):
    u, owner = [], []
    for k, ((a, nh), v) in enumerate(zip(cl, pc_vals)):
        u += [v] * nh; owner += [k] * nh
    return np.array(u), owner


def set_loss_h(pred, items, starts, dev):
    pn = pred.detach().cpu().numpy(); grp_atoms, tgt, w = [], [], []
    for (f, obs), st in zip(items, starts):
        cl = classes_h(f)
        if not cl or not obs:
            continue
        pc = [pn[st + np.array(a)].mean() for a, _ in cl]
        pu, owner = units(pc, cl)
        ou = np.array([o[0] for o in obs for _ in range(int(o[1]))])
        if len(pu) == 0 or len(ou) == 0:
            continue
        C = np.abs(pu[:, None] - ou[None, :]); r, c = linear_sum_assignment(C)
        used = set(r.tolist())
        for i, j in zip(r, c):
            grp_atoms.append([st + x for x in cl[owner[i]][0]]); tgt.append(ou[j]); w.append(1.0)
        for i in range(len(pu)):
            if i not in used:
                grp_atoms.append([st + x for x in cl[owner[i]][0]]); tgt.append(ou[np.argmin(np.abs(ou - pu[i]))]); w.append(0.3)
    if not tgt:
        return None
    flat = torch.tensor([a for g in grp_atoms for a in g], device=dev)
    grp = torch.tensor([k for k, g in enumerate(grp_atoms) for _ in g], device=dev)
    s = torch.zeros(len(grp_atoms), device=dev).index_add_(0, grp, pred.index_select(0, flat))
    n = torch.zeros(len(grp_atoms), device=dev).index_add_(0, grp, torch.ones(len(flat), device=dev))
    tg = torch.tensor(tgt, device=dev, dtype=torch.float32); ww = torch.tensor(w, device=dev)
    return ((s / n - tg).abs() * ww).sum() / ww.sum()


def load(path, limit=None):
    out = []
    for l in G.open_text(path):
        r = json.loads(l); f = G.featurize(r["smi"])
        if f is None or not r.get("h"):
            continue
        out.append((f, r["h"], G.solv_id(r.get("solv", "")), r.get("id"), r.get("hsqc", [])))
        if limit and len(out) >= limit:
            break
    return out


@torch.no_grad()
def predict_h(nets, items, dev, bs=256):
    out = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        x, ei, b, mol, solv, nm = G.collate(chunk, dev)
        pred = torch.stack([n(x, ei, b, mol, solv, nm) for n in nets]).mean(0).cpu().numpy()
        st = 0
        for f, _ in chunk:
            out.append([(float(pred[st + np.array(a)].mean()), nh, a[0]) for a, nh in classes_h(f)]); st += len(f["x"])
    return out


def mae_units(pc, obs):
    if not pc or not obs:
        return None
    pu = np.array([d for d, nh, _ in pc for _ in range(nh)]); ou = np.array([o[0] for o in obs for _ in range(int(o[1]))])
    if len(pu) == 0 or len(ou) == 0:
        return None
    C = np.abs(pu[:, None] - ou[None, :]); r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())


def evaluate(nets, rows, dev):
    pcs = predict_h(nets, [(r[0], r[2]) for r in rows], dev)
    v = [mae_units(pc, r[1]) for pc, r in zip(pcs, rows)]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else float("nan"), pcs


def load_nets(ckpts, dev):
    nets = []
    for c in ckpts.split(","):
        sd = torch.load(c, map_location=dev); n = NetH(**sd.get("cfg", {})).to(dev); n.load_state_dict(sd["model"]); n.eval()
        nets.append(n)
    return nets


def train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True); t0 = time.time()
    log = lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True)
    tr = load(f"{a.data}/nmrdb_train.jsonl.gz", a.limit); val = load(f"{a.data}/nmrdb_val.jsonl.gz", a.limit)
    log(f"train {len(tr)} | val {len(val)}")
    cfg = {"h": a.h, "L": a.L}; net = NetH(**cfg).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location=dev)["model"]
        keep = {k: v for k, v in sd.items() if not k.startswith("head.")}
        net.load_state_dict(keep, strict=False); log(f"initialized encoder from {a.init} ({len(keep)} tensor)")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    hist, best, bad = [], 1e9, 0
    for ep in range(a.ep):
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * ep / max(1, a.ep)))
        for g in opt.param_groups:
            g["lr"] = lr
        net.train(); order = np.random.permutation(len(tr)); tot, k = 0.0, 0
        for i in range(0, len(order), a.bs):
            batch = [tr[j] for j in order[i:i + a.bs]]
            x, ei, b, mol, solv, nm = G.collate([(r[0], r[2]) for r in batch], dev)
            pred = net(x, ei, b, mol, solv, nm)
            starts = np.cumsum([0] + [len(r[0]["x"]) for r in batch[:-1]])
            loss = set_loss_h(pred, [(r[0], r[1]) for r in batch], starts, dev)
            if loss is None:
                continue
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
            tot += float(loss.detach()); k += 1
        net.eval(); v, _ = evaluate([net], val, dev)
        hist.append({"epoch": ep, "loss": tot / max(k, 1), "val_mae": v, "hours": (time.time() - t0) / 3600})
        log(f"ep {ep} loss {tot / max(k, 1):.3f} | val MAE {v:.3f} ppm")
        if v < best:
            best, bad = v, 0; torch.save({"model": net.state_dict(), "cfg": cfg, "val_mae": v, "epoch": ep}, f"{a.out}/best.pt"); log("  -> best.pt")
        else:
            bad += 1
        json.dump(hist, open(f"{a.out}/history.json", "w"), indent=1)
        if bad >= a.patience or (time.time() - t0) / 3600 > a.hours_limit:
            break


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["train", "eval", "predict"])
    ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--ckpt"); ap.add_argument("--smiles"); ap.add_argument("--init")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ep", type=int, default=40); ap.add_argument("--hours_limit", type=float, default=3.0)
    ap.add_argument("--limit", type=int); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--h", type=int, default=256); ap.add_argument("--L", type=int, default=6); ap.add_argument("--patience", type=int, default=6)
    a = ap.parse_args()
    if a.mode == "train":
        return train(a)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = load_nets(a.ckpt, dev)
    if a.mode == "eval":
        rows = load(f"{a.data}/test.jsonl.gz", a.limit); m, pcs = evaluate(nets, rows, dev)
        with open(a.out, "w", encoding="utf-8") as fo:
            for r, pc in zip(rows, pcs):
                fo.write(json.dumps({"id": r[3], "mae": mae_units(pc, r[1]), "pred": [[round(d, 3), nh, i] for d, nh, i in pc]}) + "\n")
        print(f"test MAE dH (H units, Hungarian, {len(rows)} compounds): {m:.3f} ppm")
    else:
        smis = [s.strip() for s in open(a.smiles, encoding="utf-8") if s.strip()]
        with open(a.out, "w", encoding="utf-8") as fo:
            for i in range(0, len(smis), 4096):
                part = smis[i:i + 4096]; fs = [G.featurize(s) for s in part]
                pcs = iter(predict_h(nets, [(f, 0) for f in fs if f is not None], dev))
                for s, f in zip(part, fs):
                    pc = next(pcs) if f is not None else None
                    fo.write(json.dumps({"smi": s, "pred": [[round(d, 3), nh, j] for d, nh, j in pc] if pc else None}) + "\n")
                print(min(i + 4096, len(smis)), "/", len(smis), flush=True)


if __name__ == "__main__":
    main()
