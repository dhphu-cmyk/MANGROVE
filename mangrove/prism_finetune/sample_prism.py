"""Diverse sampling from PRISM (temperature + nucleus top-p) instead of beam search, to generate different scaffolds.

Per spectrum: NS independently sampled sequences (batch of B*NS sequences/step), collect unique valid SMILES (stereo removed at the local scoring step),
sorted by occurrence count, then by mean log-probability. Writes jsonl {id, mode, gt, top: [[smi, lp, count], ...]} like eval_prism.
  python sample_prism.py --ckpt B/best.pt --tag sm4 --out results_sm4.jsonl --ns 100 --temp 1.0 --top_p 0.95 [--ids ids.txt] [--strip_carbon_type]
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from train_prism import Ctx, load_jsonl, pick_device, log  # noqa: E402

MAXLEN = 400


@torch.no_grad()
def sample_batch(ctx, mem, mp, ns, temp, top_p):
    m, tok, dev = ctx.model, ctx.tok, mem.device
    B = mem.size(0)
    memb = mem.repeat_interleave(ns, 0); mpb = mp.repeat_interleave(ns, 0)
    N = B * ns
    seqs = torch.full((N, 1), tok.bos_id, dtype=torch.long, device=dev)
    lp_sum = torch.zeros(N, device=dev); alive = torch.ones(N, dtype=torch.bool, device=dev)
    fin = [None] * N
    idx_alive = torch.arange(N, device=dev)
    for step in range(MAXLEN):
        logits = m.decoder.forward_logits(seqs, memb, mpb)[:, -1].float()
        logp = F.log_softmax(logits, -1)
        probs = F.softmax(logits / temp, -1)
        sp, si = probs.sort(-1, descending=True)
        cum = sp.cumsum(-1); sp = sp.masked_fill(cum - sp > top_p, 0.0)
        pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1)
        nxt = si.gather(1, pick)
        lp_sum_a = lp_sum.index_select(0, idx_alive) + logp.gather(1, nxt).squeeze(1)
        lp_sum = lp_sum.index_copy(0, idx_alive, lp_sum_a)
        seqs = torch.cat([seqs, nxt], 1)
        eos = (nxt.squeeze(1) == tok.eos_id)
        if eos.any():
            for j in torch.nonzero(eos).flatten().tolist():
                g = idx_alive[j].item(); L = seqs.size(1) - 1
                fin[g] = (tok.decode(seqs[j].tolist()), lp_sum[g].item() / max(L, 1))
        keep = torch.nonzero(~eos).flatten()
        if keep.numel() == 0:
            break
        if keep.numel() < seqs.size(0):
            seqs = seqs.index_select(0, keep); memb = memb.index_select(0, keep); mpb = mpb.index_select(0, keep)
            idx_alive = idx_alive.index_select(0, keep)
    outs = []
    for b in range(B):
        cnt, lps = defaultdict(int), defaultdict(list)
        for g in range(b * ns, (b + 1) * ns):
            if fin[g] and fin[g][0]:
                cnt[fin[g][0]] += 1; lps[fin[g][0]].append(fin[g][1])
        o = sorted(((s, round(sum(lps[s]) / len(lps[s]), 4), c) for s, c in cnt.items()), key=lambda x: (-x[2], -x[1]))
        outs.append(o)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--device", default="auto"); ap.add_argument("--limit", type=int)
    ap.add_argument("--kinds", default="nmrdb_both,nmrdb_c_only"); ap.add_argument("--ids")
    ap.add_argument("--ns", type=int, default=100); ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--strip_carbon_type", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = pick_device(a.device); ctx = Ctx(a.ckpt, dev); ctx.ck = None; ctx.model.eval()
    kinds = set(a.kinds.split(","))
    rows = [r for r in load_jsonl("test.jsonl.gz") if r["kind"] in kinds]
    if a.ids:
        ids = set(open(a.ids, encoding="utf-8").read().split()); rows = [r for r in rows if r["_id"] in ids]
    if a.strip_carbon_type:
        from train_prism import strip_carbon_type
        rows = [dict(r, NMR_processed_13C=strip_carbon_type(r["NMR_processed_13C"])) for r in rows]
    rows = rows[:a.limit] if a.limit else rows
    outp = Path(a.out); done = set()
    if outp.exists():
        for l in open(outp, encoding="utf-8"):
            try:
                x = json.loads(l); done.add((x["id"], x["mode"]))
            except Exception:
                pass
    rows = [r for r in rows if (r["_id"], f"{a.tag}_{r['kind']}") not in done]
    rows.sort(key=lambda r: len(r["canon_smiles"]))
    log(f"{len(rows)} rows, ns {a.ns}, T {a.temp}, top_p {a.top_p}, device {dev}")
    t0 = time.time()
    with open(outp, "a", encoding="utf-8") as fo:
        for s in range(0, len(rows), a.bs):
            rr = rows[s:s + a.bs]; bd = ctx.to_dev(ctx.tensors(rr)); m = ctx.model
            with torch.no_grad():
                mem, mp = m.encoder(bd["h_ppm"], bd["h_split"], bd["h_integ"], bd["h_j"], bd["h_mask"],
                                    bd["c_ppm"], bd["c_split"], bd["c_j"], bd["c_mask"], **m._enc_kwargs(bd))
            res = sample_batch(ctx, mem.float(), mp, a.ns, a.temp, a.top_p)
            for r, o in zip(rr, res):
                fo.write(json.dumps({"id": r["_id"], "mode": f"{a.tag}_{r['kind']}", "gt": r["canon_smiles"], "top": o}) + "\n")
            fo.flush()
            if (s // a.bs) % 10 == 0:
                log(f"{s + len(rr)}/{len(rows)} {round(time.time() - t0)} s")
    log("done")


if __name__ == "__main__":
    main()
