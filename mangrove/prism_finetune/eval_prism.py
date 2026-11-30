"""Evaluate a PRISM checkpoint on data/test.jsonl.gz: beam 10, keep top-10 , write jsonl {id, mode, gt, top}.
mode = <tag>_<kind>  (kind: nmrdb_both, nmrdb_c_only, prism_test).

  python eval_prism.py --ckpt /kaggle/working/B/best.pt --tag ft --out /kaggle/working/results_ft.jsonl
  python eval_prism.py --ckpt spec2mol_init.pt --tag orig --out /kaggle/working/results_orig.jsonl   (control, same dummy 1H)
Resumable: skips (id, mode) pairs already in the output file.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from train_prism import Ctx, load_jsonl, pick_device, log  # noqa: E402

BEAM, TOPK, MAXLEN = 10, 10, 400


@torch.no_grad()
def beam_topk_batch(ctx, mem, mp):
    """Batched beam search (B*BEAM sequences/step); length-normalized score, alpha 0,6; HuggingFace-style early stopping.
    Uses index_select instead of x[idx] (the Arc GPU crashes with advanced indexing)."""
    m, tok, dev = ctx.model, ctx.tok, mem.device
    B = mem.size(0); alive = list(range(B)); done = [[] for _ in range(B)]
    memb = mem.repeat_interleave(BEAM, 0); mpb = mp.repeat_interleave(BEAM, 0)
    seqs = torch.full((B * BEAM, 1), tok.bos_id, dtype=torch.long, device=dev)
    sc = torch.zeros(B, BEAM, device=dev); sc[:, 1:] = -1e9
    for step in range(MAXLEN):
        nb = len(alive)
        lp = F.log_softmax(m.decoder.forward_logits(seqs, memb, mpb)[:, -1].float(), -1)
        V = lp.size(-1)
        cand = (sc.view(nb, BEAM, 1) + lp.view(nb, BEAM, V)).view(nb, BEAM * V)
        ts, ti = cand.topk(BEAM, dim=1); bi, toki = ti // V, ti % V
        base = (torch.arange(nb, device=dev) * BEAM).unsqueeze(1)
        seqs = torch.cat([torch.index_select(seqs, 0, (base + bi).view(-1)), toki.view(-1, 1)], 1)
        sc = ts.clone(); tk = toki.tolist(); sl = ts.tolist(); lpn = ((5 + step + 1) / 6) ** 0.6
        keep = []
        for j, mm in enumerate(alive):
            for k in range(BEAM):
                if tk[j][k] == tok.eos_id and sl[j][k] > -1e8:
                    done[mm].append((sl[j][k] / lpn, tok.decode(seqs[j * BEAM + k].tolist()))); sc[j, k] = -1e9
            stop = bool((sc[j] < -1e8).all())
            if not stop and len(done[mm]) >= TOPK:
                kth = sorted((d[0] for d in done[mm]), reverse=True)[TOPK - 1]
                stop = sc[j].max().item() / lpn < kth
            if not stop:
                keep.append(j)
        if not keep:
            break
        if len(keep) < nb:
            idx = torch.tensor([j * BEAM + k for j in keep for k in range(BEAM)], device=dev)
            seqs = torch.index_select(seqs, 0, idx); memb = torch.index_select(memb, 0, idx); mpb = torch.index_select(mpb, 0, idx)
            sc = torch.index_select(sc, 0, torch.tensor(keep, device=dev)); alive = [alive[j] for j in keep]
    outs = []
    for mm in range(B):
        d = sorted(done[mm], key=lambda x: -x[0]); o, seen = [], set()
        for s, smi in d:
            if smi not in seen:
                seen.add(smi); o.append((smi, round(s, 4)))
            if len(o) >= TOPK:
                break
        outs.append(o)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--kinds", default="nmrdb_both,nmrdb_c_only,prism_test")
    ap.add_argument("--strip_carbon_type", action="store_true", help="VERSION 4: drop carbon types from 13C (to measure the no-DEPT mode)")
    a = ap.parse_args()
    dev = pick_device(a.device); ctx = Ctx(a.ckpt, dev); ctx.ck = None; ctx.model.eval()
    kinds = set(a.kinds.split(","))
    rows = [r for r in load_jsonl("test.jsonl.gz") if r["kind"] in kinds]
    if a.strip_carbon_type:
        from train_prism import strip_carbon_type
        rows = [dict(r, NMR_processed_13C=strip_carbon_type(r["NMR_processed_13C"])) for r in rows]
    if a.limit:
        rows = rows[:a.limit]
    outp = Path(a.out); done = set()
    if outp.exists():
        for l in open(outp, encoding="utf-8"):
            try:
                x = json.loads(l); done.add((x["id"], x["mode"]))
            except Exception:
                pass
    rows = [r for r in rows if (r["_id"], f"{a.tag}_{r['kind']}") not in done]
    rows.sort(key=lambda r: len(r["canon_smiles"]))
    log(f"{len(rows)} rows to run, device {dev}")
    t0 = time.time()
    with open(outp, "a", encoding="utf-8") as fo:
        for s in range(0, len(rows), a.bs):
            rr = rows[s:s + a.bs]; bd = ctx.to_dev(ctx.tensors(rr))
            m = ctx.model
            with torch.no_grad():
                mem, mp = m.encoder(bd["h_ppm"], bd["h_split"], bd["h_integ"], bd["h_j"], bd["h_mask"],
                                    bd["c_ppm"], bd["c_split"], bd["c_j"], bd["c_mask"], **m._enc_kwargs(bd))
            res = beam_topk_batch(ctx, mem.float(), mp)
            for r, o in zip(rr, res):
                fo.write(json.dumps({"id": r["_id"], "mode": f"{a.tag}_{r['kind']}", "set": r.get("set"),
                                     "gt": r["canon_smiles"], "top": o}) + "\n")
            fo.flush()
            if dev.type == "xpu":
                torch.xpu.synchronize(); torch.xpu.empty_cache()
            if (s // a.bs) % 10 == 0:
                log(f"{s + len(rr)}/{len(rows)} {round(time.time() - t0)} s")
    log("done")


if __name__ == "__main__":
    main()
