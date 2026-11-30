"""Generate PRISM version 4 candidates (no carbon types) for ONE 13C spectrum: beam 50 + ns samples (default 1,024, "deep" mode 4,096;
T 0.9, top-p 0.95), sampled in batches of 256.
Run with a Python interpreter that has torch (GPU recommended):  python prism_runner.py input.json output.json
input.json: {"c13": [...], "formula": "C15H20O4" (or "" = no formula, formula-free checkpoint), "solvent": "CDCl3", "ckpt": "...", "beam": 50, "ns": 128, "device": "auto"}
output.json: {"beam": [[smi, score], ...], "samples": [[smi, mean_logp, count], ...], "device": "cuda", "seconds": {...}}
"""
import json
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent / "prism_finetune"
sys.path.insert(0, str(PKG))


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    a = json.load(open(in_path, encoding="utf-8"))
    t0 = time.time()
    import torch
    import eval_prism as E
    import sample_prism as SAMP
    from train_prism import Ctx, pick_device, strip_carbon_type
    dev = pick_device(a.get("device", "auto"))
    ctx = Ctx(a["ckpt"], dev); ctx.ck = None; ctx.model.eval()
    solvent_key = a.get("solvent") or ""
    c = "[" + ", ".join(f"({d}, None, None)" for d in sorted(a["c13"], reverse=True)) + "]"
    row = {"_id": "q", "canon_smiles": "C", "NMR_processed_13C": strip_carbon_type(c), "NMR_processed_1H": "[('s', [], '0H', -0.5, -0.5)]",
           "NMR_frequency_1H": "", "NMR_frequency_13C": "", "NMR_solvent_1H": solvent_key, "NMR_solvent_13C": solvent_key, "kind": "npmrd_c_only"}
    T = ctx.tensors([row])
    # PRISM version 4 has a formula encoder (use_molecular_formula_encoder): normalized atom-count vector (H included).
    # Version 4 without a formula generates molecules of the wrong size (see README). Empty "mol_formula" (26/11, B22): MFE off
    # (use_mfe = False, as in formula-free sampling); use only with checkpoint B22 (trained with formula dropout).
    import re
    if a.get("formula"):
        mf = {}
        for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", a["formula"]):
            mf[el] = mf.get(el, 0) + (int(n) if n else 1)
        fm, fs = ctx.norms["formula_mean"], ctx.norms["formula_std"]
        T["mol_formula"] = torch.tensor([[(mf.get(el, 0) - fm[j]) / fs[j] for j, el in enumerate(ctx.atom_types)]], dtype=torch.float32)
    else:
        ctx.model.use_mfe = False
    bd = ctx.to_dev(T); m = ctx.model
    with torch.no_grad():
        mem, mp = m.encoder(bd["h_ppm"], bd["h_split"], bd["h_integ"], bd["h_j"], bd["h_mask"],
                            bd["c_ppm"], bd["c_split"], bd["c_j"], bd["c_mask"], **m._enc_kwargs(bd))
    mem = mem.float()
    E.BEAM = E.TOPK = int(a.get("beam", 50))
    t1 = time.time()
    beam = E.beam_topk_batch(ctx, mem, mp)[0]
    if dev.type == "xpu":
        torch.xpu.synchronize(); torch.xpu.empty_cache()
    t2 = time.time()
    torch.manual_seed(1)
    ns, batch_size = int(a.get("ns", 128)), max(1, int(a.get("batch_size", 256)))
    counts, lps = {}, {}
    for k in range(0, ns, batch_size):  # sample in batches (25/11: 1 024 / 4 096 samples at once overflow GPU memory), merge counts + mean lp
        for s, lp, c in SAMP.sample_batch(ctx, mem, mp, min(batch_size, ns - k), float(a.get("temp", 0.9)), float(a.get("top_p", 0.95)))[0]:
            counts[s] = counts.get(s, 0) + c; lps[s] = lps.get(s, 0.0) + lp * c
        if dev.type == "xpu":
            torch.xpu.synchronize(); torch.xpu.empty_cache()
    samples = sorted(((s, round(lps[s] / counts[s], 4), counts[s]) for s in counts), key=lambda x: (-x[2], -x[1]))
    json.dump({"beam": [list(x) for x in beam], "samples": [list(x) for x in samples], "device": dev.type,
               "seconds": {"load": round(t1 - t0, 1), "beam": round(t2 - t1, 1), "samples": round(time.time() - t2, 1)}},
              open(out_path, "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
