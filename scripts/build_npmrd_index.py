"""Build the optional NP-MRD index of MANGROVE from the NP-MRD structure export.

NP-MRD data are distributed under CC BY-NC 4.0 and are not redistributed with MANGROVE; the index built here may not be used
commercially. The index is one fragment in the format of the PubChem index (mangrove/pubchem.py), stored in its own folder
(MANGROVE_NPMRD, default data/npmrd_feat) and screened only when a request enables "npmrd" (run_benchmark.py --variant NPMRD):
  feat_<k>.npy   N x 11 uint8 counts (COLS.txt): nC, ns (distinct C classes), nh (C classes bearing H), n_co (C=O/C=S),
                 n_sp2, n_ac (sp3 C with >= 2 O/N neighbours), n_sp3, n_ch3, n_ch2, n_ch, nHeavy
  smi_<k>.txt.gz NP-MRD identifier <TAB> SMILES, same order
  pred_<k>.npy   δC from the atom-environment lookup table, uint8 (1 ppm, 0-250; 255 = no prediction), ns values per compound
  gnn_<k>.npy    δC from the GNN predictor (mean of the checkpoints), same layout
The fragment number k must be >= 9000 (NPMRD_SHARD_START in mangrove/config.py). Carbon classes are the symmetry classes of
RDKit CanonicalRankAtoms without stereochemistry and isotopes, in the order of their first atom.
Kept compounds: elements C H N O S P F Cl Br I B Si Se only, 8-90 heavy atoms, >= 3 carbons, a single component.

Commands
  build        python scripts/build_npmrd_index.py build --input smiles_*.csv.gz --lookup-table dc_table.json.gz
                   [--out data/npmrd_feat] [--shard 9000] [--jobs 8] [--device auto]
               --input: NP-MRD export files, CSV (optionally gzip) with columns NP_MRD_ID and SMILES, or tab-separated lines
               whose first field is the identifier and last field the SMILES. Duplicate identifiers keep the first SMILES.
               A second fragment (e.g. --shard 9001) can be built from structures added after the export.
  build-table  python scripts/build_npmrd_index.py build-table --input nuz_*.jsonl.gz --out dc_table.json.gz [--exclude ik14.txt]
               builds the lookup table from ¹³C shifts assigned to atoms, in the JSON lines format used to pretrain the δC GNN
               (mangrove/gnn/c13_gnn.py: {"smi": SMILES, "a": [atom indices], "d": [δC]}; the shifts predicted by Nuzillard,
               https://doi.org/10.5281/zenodo.6561449). For each carbon, the table stores the mean δC of its Morgan environments
               of radius 0-3; a prediction uses the largest radius seen at least twice (radius 2-3) or once (radius 0-1), else the
               mean by hybridization. Compounds whose first InChIKey block is in --exclude (e.g. evaluation compounds) and 5% of the
               compounds (CRC32 of the InChIKey block, held out to report the error) are not used.
"""
import argparse
import csv
import glob
import gzip
import json
import time
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mangrove import config as CFG  # noqa: E402

ELEMENTS = set("C H N O S P F Cl Br I B Si Se".split())
COLS = ["nC", "ns", "nh", "n_co", "n_sp2", "n_ac", "n_sp3", "n_ch3", "n_ch2", "n_ch", "nHeavy"]
RADIUS = 3
MIN_COUNT = {3: 2, 2: 2, 1: 1, 0: 1}
CHUNK = 2048
W = {}


# ---------------------------------------------------------------- lookup table
def init_rdkit(table_path=None):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    W.update(Chem=Chem, gen=rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS), rfg=rdFingerprintGenerator)
    if table_path:
        W["table"] = load_table(table_path)


def environments(m):
    """[(atom index, [environment bit for radius 0..3])] for every carbon."""
    ao = W["rfg"].AdditionalOutput(); ao.AllocateAtomToBits()
    W["gen"].GetSparseCountFingerprint(m, additionalOutput=ao)
    atb = ao.GetAtomToBits()
    return [(a.GetIdx(), list(atb[a.GetIdx()])) for a in m.GetAtoms() if a.GetAtomicNum() == 6]


def predict_lookup(m):
    """δC per carbon atom (dict atom index -> δC) from the lookup table."""
    table = W["table"]; out = {}
    for i, bits in environments(m):
        v = None
        for r in range(min(RADIUS, len(bits) - 1), -1, -1):
            x = table["env"][r].get(bits[r])
            if x is not None and x[1] >= MIN_COUNT[r]:
                v = x[0]; break
        if v is None:
            a = m.GetAtomWithIdx(i)
            v = table["hyb"].get((str(a.GetHybridization()), a.GetIsAromatic()), 60.0)
        out[i] = v
    return out


def save_table(table, path):
    obj = {"radius": RADIUS, "env": [[[int(b), float(s[0]), int(s[1])] for b, s in table["env"][r].items()] for r in range(RADIUS + 1)],
           "hyb": [[h, bool(ar), float(v)] for (h, ar), v in table["hyb"].items()]}
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f)


def load_table(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        obj = json.load(f)
    return {"env": [{int(b): (m, n) for b, m, n in rows} for rows in obj["env"]],
            "hyb": {(h, bool(ar)): v for h, ar, v in obj["hyb"]}}


def build_table(args):
    init_rdkit()
    Chem = W["Chem"]
    exclude = set()
    if args.exclude:
        exclude = {x.strip() for x in open(args.exclude, encoding="utf-8") if x.strip()}
    acc = [dict() for _ in range(RADIUS + 1)]; hyb = {}
    held_out = []; n_used = n_excluded = 0; t = time.time()
    files = sorted({p for pattern in args.input for p in glob.glob(pattern)})
    for p in files:
        opener = gzip.open if p.endswith(".gz") else open
        for line in opener(p, "rt", encoding="utf-8"):
            r = json.loads(line)
            m = Chem.MolFromSmiles(r["smi"])
            if m is None:
                continue
            try:
                k = Chem.MolToInchiKey(m)[:14]
            except Exception:
                continue
            if k in exclude:
                n_excluded += 1; continue
            if zlib.crc32(k.encode()) % 20 == 0:
                held_out.append(r); continue
            n_used += 1
            env = dict(environments(m))
            for ai, d in zip(r["a"], r["d"]):
                if ai not in env:
                    continue
                for rr, b in enumerate(env[ai][: RADIUS + 1]):
                    s = acc[rr].get(b)
                    if s is None:
                        acc[rr][b] = [d, 1]
                    else:
                        s[0] += d; s[1] += 1
                a = m.GetAtomWithIdx(ai); key = (str(a.GetHybridization()), a.GetIsAromatic())
                s = hyb.setdefault(key, [0.0, 0]); s[0] += d; s[1] += 1
        print(f"{p}: {n_used:,} compounds used ({time.time() - t:.0f} s)", flush=True)
    table = {"env": [{b: (s[0] / s[1], s[1]) for b, s in acc[rr].items()} for rr in range(RADIUS + 1)],
             "hyb": {k: s[0] / s[1] for k, s in hyb.items()}}
    save_table(table, args.out)
    W["table"] = table
    err = []
    for r in held_out:
        m = Chem.MolFromSmiles(r["smi"]); pr = predict_lookup(m)
        err += [abs(pr[ai] - d) for ai, d in zip(r["a"], r["d"]) if ai in pr]
    print(f"table: {[len(x) for x in table['env']]} environments (radius 0-3); {n_excluded} compounds excluded; written {args.out}")
    if err:
        e = np.array(err)
        print(f"held-out compounds ({len(held_out):,}, {len(e):,} carbons): MAE {e.mean():.2f} ppm, median {np.median(e):.2f}, "
              f"90th percentile {np.percentile(e, 90):.2f}")


# ---------------------------------------------------------------- index
def init_worker(table_path):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    init_rdkit(table_path)
    from mangrove import scoring  # noqa: F401  (puts mangrove/gnn on sys.path)
    import c13_gnn
    W["DG"] = c13_gnn


def counts(m, classes):
    """The 11 counts of COLS from the carbon classes (first atom of each class represents it)."""
    Chem = W["Chem"]
    v = [sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6), len(classes), 0, 0, 0, 0, 0, 0, 0, 0, m.GetNumHeavyAtoms()]
    for cls in classes:
        a = m.GetAtomWithIdx(cls[0])
        h = a.GetTotalNumHs()
        if h:
            v[2] += 1
            if h == 3:
                v[7] += 1
            elif h == 2:
                v[8] += 1
            elif h == 1:
                v[9] += 1
        if any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() in (8, 16) for b in a.GetBonds()):
            v[3] += 1
        elif a.GetIsAromatic() or a.GetHybridization() == Chem.HybridizationType.SP2:
            v[4] += 1
        elif sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() in (7, 8)) >= 2:
            v[5] += 1
        else:
            v[6] += 1
    return [min(x, 255) for x in v]


def carbon_classes(m):
    rank = W["Chem"].CanonicalRankAtoms(m, breakTies=False, includeChirality=False, includeIsotopes=False)
    d = {}
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 6:
            d.setdefault(rank[a.GetIdx()], []).append(a.GetIdx())
    return list(d.values())


def process_chunk(rows):
    """[(id, smiles)] -> [(id, smiles, counts, lookup δC per class or None, GNN features or None, classes)] for kept compounds.
    As in the PubChem index: the counts come from the SMILES parsed without hydrogen removal (explicit [H] atoms kept), the
    predictions from the standard parse; a compound whose number of carbon classes differs between the two gets no prediction."""
    Chem = W["Chem"]; out = []
    for cid, s in rows:
        if not s or "." in s or len(s) > 1500:
            continue
        m = Chem.MolFromSmiles(s, sanitize=False)
        if m is None or not 8 <= m.GetNumHeavyAtoms() <= 90 or any(a.GetSymbol() not in ELEMENTS for a in m.GetAtoms()):
            continue
        try:
            Chem.SanitizeMol(m)
            v = counts(m, carbon_classes(m))
        except Exception:
            continue
        if v[0] < 3:
            continue
        pred = f = classes = None
        m1 = Chem.MolFromSmiles(s)
        if m1 is not None:
            classes = carbon_classes(m1)
            if len(classes) == v[1]:
                try:
                    p = predict_lookup(m1)
                    pred = [int(np.clip(np.rint(p[c[0]]), 0, 250)) for c in classes]
                except Exception:
                    pred = None
                f = W["DG"].featurize(s)
        out.append((cid, s, v, pred, f, classes))
    return out


def read_export(patterns, limit=None):
    """NP-MRD export -> [(identifier, SMILES)], first occurrence of each identifier."""
    rows, seen = [], set()
    for p in sorted({p for pattern in patterns for p in glob.glob(pattern)}):
        opener = gzip.open if p.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8", newline="") as h:
            first = h.readline(); h.seek(0)
            if "smiles" in first.lower():
                delim = "\t" if first.count("\t") > first.count(",") else ","
                reader = csv.DictReader(h, delimiter=delim)
                id_col = next((c for c in reader.fieldnames if c.strip().lower() in ("np_mrd_id", "npmrd_id", "id")), reader.fieldnames[0])
                smi_col = next(c for c in reader.fieldnames if c.strip().lower() == "smiles")
                pairs = (((r.get(id_col) or "").strip(), (r.get(smi_col) or "").strip()) for r in reader)
            else:
                pairs = ((x[0].strip(), x[-1].strip()) for x in (line.rstrip("\n").split("\t") for line in h) if len(x) >= 2)
            for cid, s in pairs:
                if cid and s and cid not in seen:
                    seen.add(cid); rows.append((cid, s))
                    if limit and len(rows) >= limit:
                        return rows
    return rows


def build(args):
    import torch
    if args.shard < CFG.NPMRD_SHARD_START:
        raise SystemExit(f"--shard must be >= {CFG.NPMRD_SHARD_START} (fragments below are read from the PubChem index)")
    out = Path(args.out) if args.out else CFG.NPMRD
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = read_export(args.input, args.limit)
    print(f"NP-MRD export: {len(rows):,} identifiers with SMILES ({time.time() - t0:.0f} s)", flush=True)
    init_worker(None)
    DG = W["DG"]
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    nets = DG.load_nets(args.c13_ckpt or CFG.CKPT_C13, dev)
    F, S, P, G = [], [], [], []
    n_pred_missing = n_gnn_missing = 0
    chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    with Pool(args.jobs, initializer=init_worker, initargs=(args.lookup_table,)) as pool:
        for i, res in enumerate(pool.imap(process_chunk, chunks)):
            gnn = {}
            ok = [(j, r) for j, r in enumerate(res) if r[4] is not None]
            for b0 in range(0, len(ok), args.batch_size):
                batch = ok[b0:b0 + args.batch_size]
                with torch.inference_mode():
                    x, ei, b, mol, solv, nm = DG.collate([(r[4], 0) for _, r in batch], dev)
                    pr = torch.stack([n(x, ei, b, mol, solv, nm) for n in nets]).mean(0).float().cpu().numpy()
                st = 0
                for j, r in batch:
                    gnn[j] = [int(np.clip(np.rint(pr[st + np.array(c)].mean()), 0, 250)) for c in r[5]]
                    st += len(r[4]["x"])
            for j, (cid, s, v, pred, f, classes) in enumerate(res):
                F.append(v); S.append(f"{cid}\t{s}\n")
                if pred is None:
                    n_pred_missing += 1
                P.extend(pred if pred is not None else [255] * v[1])  # v[1] = number of carbon classes
                if j not in gnn:
                    n_gnn_missing += 1
                G.extend(gnn.get(j, [255] * v[1]))
            print(f"{min((i + 1) * CHUNK, len(rows)):,}/{len(rows):,} read, {len(F):,} kept ({time.time() - t0:.0f} s)", flush=True)
    k = args.shard
    np.save(out / f"feat_{k:04d}.npy", np.array(F, dtype=np.uint8).reshape(-1, len(COLS)))
    with gzip.open(out / f"smi_{k:04d}.txt.gz", "wt", encoding="utf-8", compresslevel=3) as f:
        f.writelines(S)
    np.save(out / f"pred_{k:04d}.npy", np.array(P, dtype=np.uint8))
    np.save(out / f"gnn_{k:04d}.npy", np.array(G, dtype=np.uint8))
    (out / "COLS.txt").write_text("\t".join(COLS))
    ns = int(np.array(F, dtype=np.int64).reshape(-1, len(COLS))[:, 1].sum()) if F else 0
    assert len(P) == ns and len(G) == ns, (len(P), len(G), ns)
    print(f"fragment {k}: {len(F):,} compounds, {ns:,} carbon classes; no lookup prediction {n_pred_missing}, "
          f"no GNN prediction {n_gnn_missing}; written to {out} ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build an NP-MRD index fragment")
    b.add_argument("--input", nargs="+", required=True, help="NP-MRD export files (glob patterns allowed)")
    b.add_argument("--lookup-table", required=True, help="lookup table written by build-table (.json.gz)")
    b.add_argument("--out", help="output folder (default: MANGROVE_NPMRD or data/npmrd_feat)")
    b.add_argument("--shard", type=int, default=CFG.NPMRD_SHARD_START, help="fragment number (default %(default)s)")
    b.add_argument("--c13-ckpt", help="δC GNN checkpoints, comma-separated (default: CKPT_C13 of mangrove/config.py)")
    b.add_argument("--jobs", type=int, default=CFG.N_WORKERS, help="worker processes (default %(default)s)")
    b.add_argument("--batch-size", type=int, default=1024, help="GNN batch size (default %(default)s)")
    b.add_argument("--device", default="auto", help="GNN device: auto, cuda or cpu (default: %(default)s)")
    b.add_argument("--limit", type=int, help="only the first N identifiers (testing)")
    t = sub.add_parser("build-table", help="build the δC lookup table")
    t.add_argument("--input", nargs="+", required=True, help="JSON lines files {smi, a, d} (glob patterns allowed)")
    t.add_argument("--out", required=True, help="output table (.json.gz)")
    t.add_argument("--exclude", help="file with first InChIKey blocks to leave out, one per line")
    args = ap.parse_args()
    build(args) if args.command == "build" else build_table(args)


if __name__ == "__main__":
    main()
