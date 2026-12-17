"""Precompute PRISM candidates for the MARINA-Bench compounds, one JSON file per compound, for run_benchmark.py.

The settings are those of mangrove/prism_runner.py (beam 50 + 1,024 samples, temperature 0.9, top-p 0.95, batches of 256,
seed 1), but the model is loaded once for all compounds. A GPU is recommended.
  default       checkpoint with the molecular formula (CKPT_PRISM); used by the *_formula configurations of run_benchmark.py
  --noformula   formula-free checkpoint (CKPT_PRISM_NOFORMULA) with the formula encoder off; used by the other configurations
Output <out>/<npid>.json, the format of prism_runner.py: {"beam": [[smiles, score], ...], "samples": [[smiles, mean_logp,
count], ...], "device": ..., "seconds": {...}}. Files already present are skipped, so the script can be restarted.

  python scripts/precompute_prism.py --bench data.json --out prism_formula [--shard 0/2]
  python scripts/precompute_prism.py --bench data.json --out prism_noformula --noformula
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mangrove import config as CFG  # noqa: E402

sys.path.insert(0, str(CFG.APP / "mangrove" / "prism_finetune"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="MARINA-Bench data.json")
    ap.add_argument("--out", required=True, help="output folder (one JSON file per compound)")
    ap.add_argument("--noformula", action="store_true", help="formula-free checkpoint, formula encoder off")
    ap.add_argument("--ckpt", help="PRISM checkpoint (default: from mangrove/config.py)")
    ap.add_argument("--beam", type=int, default=CFG.PRISM_BEAM, help="beam width (default %(default)s)")
    ap.add_argument("--samples", type=int, default=CFG.PRISM_NS, help="number of sampled sequences (default %(default)s)")
    ap.add_argument("--batch-size", type=int, default=CFG.PRISM_BATCH, help="sampling batch size (default %(default)s)")
    ap.add_argument("--device", default="auto", help="auto, cuda, xpu or cpu (default: %(default)s)")
    ap.add_argument("--shard", default="0/1", help="I/N: compounds I, I+N, I+2N, ... (default: %(default)s, all compounds)")
    ap.add_argument("--ids", help="comma-separated NP-MRD identifiers (default: all)")
    args = ap.parse_args()

    i_shard, n_shard = map(int, args.shard.split("/"))
    compounds = json.load(open(args.bench, encoding="utf-8"))["compounds"]
    if args.ids:
        keep = set(args.ids.split(","))
        compounds = [c for c in compounds if c["npid"] in keep]
    compounds = compounds[i_shard::n_shard]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    import torch
    import eval_prism as E
    import sample_prism as SAMP
    from train_prism import Ctx, pick_device, strip_carbon_type
    t0 = time.time()
    ckpt = args.ckpt or str(CFG.CKPT_PRISM_NOFORMULA if args.noformula else CFG.CKPT_PRISM)
    dev = pick_device(args.device)
    ctx = Ctx(ckpt, dev); ctx.ck = None; ctx.model.eval()
    if args.noformula:
        ctx.model.use_mfe = False
    print(f"PRISM loaded in {time.time() - t0:.0f} s on {dev.type} ({ckpt})", flush=True)
    E.BEAM = E.TOPK = int(args.beam)
    fmean, fstd = ctx.norms["formula_mean"], ctx.norms["formula_std"]

    def sync():
        if dev.type == "xpu":
            torch.xpu.synchronize(); torch.xpu.empty_cache()
        elif dev.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.empty_cache()

    for n, cpd in enumerate(compounds, 1):
        f = out / f"{cpd['npid']}.json"
        if f.exists():
            continue
        t1 = time.time()
        c = "[" + ", ".join(f"({d}, None, None)" for d in sorted(cpd["spectra"]["c13"], reverse=True)) + "]"
        row = {"_id": "q", "canon_smiles": "C", "NMR_processed_13C": strip_carbon_type(c), "NMR_processed_1H": "[('s', [], '0H', -0.5, -0.5)]",
               "NMR_frequency_1H": "", "NMR_frequency_13C": "", "NMR_solvent_1H": "", "NMR_solvent_13C": "", "kind": "npmrd_c_only"}
        T = ctx.tensors([row])
        if not args.noformula:
            counts = {}
            for el, k in re.findall(r"([A-Z][a-z]?)(\d*)", cpd["formula"]):
                counts[el] = counts.get(el, 0) + (int(k) if k else 1)
            T["mol_formula"] = torch.tensor([[(counts.get(el, 0) - fmean[j]) / fstd[j] for j, el in enumerate(ctx.atom_types)]],
                                            dtype=torch.float32)
        bd = ctx.to_dev(T); m = ctx.model
        with torch.no_grad():
            mem, mp = m.encoder(bd["h_ppm"], bd["h_split"], bd["h_integ"], bd["h_j"], bd["h_mask"],
                                bd["c_ppm"], bd["c_split"], bd["c_j"], bd["c_mask"], **m._enc_kwargs(bd))
        mem = mem.float()
        beam = E.beam_topk_batch(ctx, mem, mp)[0]
        sync()
        t2 = time.time()
        torch.manual_seed(1)
        ns, bs = int(args.samples), max(1, int(args.batch_size))
        counts, lps = {}, {}
        for k in range(0, ns, bs):
            for s, lp, cc in SAMP.sample_batch(ctx, mem, mp, min(bs, ns - k), float(CFG.PRISM_T), float(CFG.PRISM_TOP_P))[0]:
                counts[s] = counts.get(s, 0) + cc; lps[s] = lps.get(s, 0.0) + lp * cc
            sync()
        samples = sorted(((s, round(lps[s] / counts[s], 4), counts[s]) for s in counts), key=lambda x: (-x[2], -x[1]))
        tmp = out / f"{cpd['npid']}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"beam": [list(x) for x in beam], "samples": [list(x) for x in samples], "device": dev.type,
                       "seconds": {"beam": round(t2 - t1, 1), "samples": round(time.time() - t2, 1)}}, fh)
        os.replace(tmp, f)  # write-then-rename: run_benchmark.py never reads a partial file
        print(f"{n}/{len(compounds)} {cpd['npid']} {time.time() - t1:.0f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
