"""Fine-tune PRISM spec2mol on natural products (nmr_db + lucy-predicted 13C). Runs on CUDA (Kaggle), XPU, CPU.

Example (Kaggle):
  python train_prism.py --stage pretrain --init spec2mol_init.pt --out /kaggle/working/A --max_hours 6
  python train_prism.py --stage finetune --init /kaggle/working/A/best.pt --out /kaggle/working/B --max_hours 4.5
  (rerun the same command with --resume to continue from last.pt after the session ends)

Stages:
  pretrain : lucy_13c (predicted 13C, dummy 1H) + prism_on_tap (replay of the original data, 1H dropped in 30 %)  -> 1 epoch by default
  finetune : nmrdb_train (both + c_only) + prism_on_tap 20 000 rows                                             -> 30 epochs by default
Both start from the weights given by --init (checkpoint with 'model', 'cfg', 'tokenizer').
best.pt is chosen by top-1 (stereo removed, greedy) on 300 nmrdb_val rows, ties broken by val loss.

VERSION 4 (16/11): 13C carries the CARBON TYPE in the splitting field (C 'oct', CH 'nonet', CH2 'dquint', CH3 'vt'; none = None/'s').
  --p_drop_c: per-row probability of dropping carbon types (the model also works without DEPT); --p_smiles_nn: random target SMILES.
  Val keeps carbon types. Evaluation: eval_prism.py --bo_loai_c to measure the no-DEPT mode.

VERSION 3 (15/11 late night, continuation session): adds --ep_offset (pool sampling/batch shuffling differs from the previous session). Initialize with --init
  <best.pt of version 2> (NOT --resume) -> new optimizer + new cosine lr schedule (restart), --lr set explicitly.

VERSION 2 (15/11 evening):
  pretrain : adds nmrshiftdb_13c (experimental 13C); lucy_13c = all predicted records (~1 million).
  finetune : nmrdb_train (both / c_only / h_only) fixed + EVERY EPOCH resamples --replay PRISM rows, --n_bien_the variant
             rows (predicted dC), --n_nsdb NMRShiftDB rows.
  --val_gen 0 = measure top-1 on the whole val set; --patience N = early stop when val top-1 has not improved for N epochs.
Batch trimming: only trailing 13C and SMILES padding is trimmed (1H is NOT trimmed, because of positional encoding over the joined sequence [1H, 13C]); checked locally: loss identical to 6 digits.
"""
import argparse, gzip, json, math, os, random, sys, time
from pathlib import Path

import torch
import torch.nn as nn

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG / "prism"))
import model as pm          # noqa: E402
import preprocess as pp     # noqa: E402

DUMMY_H = str([("s", [], "0H", -0.5, -0.5)])
C_KEYS = ("c_ppm", "c_ppm_raw", "c_split", "c_j", "c_mask", "c_region")


RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))


def log(*a):
    if RANK == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def pick_device(want):
    if want in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if want in ("auto", "xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def load_jsonl(name, limit=None, seed=0):
    p = PKG / "data" / name
    # large files may be split into parts (<10 MB/part for browser upload): name -> name_partN.jsonl.gz
    files = [p] if p.exists() else sorted((PKG / "data").glob(name.replace(".jsonl.gz", "_part*.jsonl.gz")))
    if not files:
        raise FileNotFoundError(p)
    rows = [json.loads(l) for f in files for l in gzip.open(f, "rt", encoding="utf-8")]
    if limit and len(rows) > limit:
        random.Random(seed).shuffle(rows); rows = rows[:limit]
    return rows


class Ctx:
    """Vocabulary + tokenizer + model from a checkpoint."""
    def __init__(self, ckpt_path, dev):
        pm.load_vocab(str(PKG / "vocab"))
        voc = lambda n: json.load(open(PKG / "vocab/vocab" / n, encoding="utf-8"))
        self.split2id = voc("splitting_patterns.json")["pattern2id"]
        self.solv2id = voc("solvents.json")["solvent2id"]
        self.atom_types = voc("atom_types.json")["atom_types"]
        self.norms = voc("norm_stats.json")
        self.regs_h = voc("h_shift_regions.json")["regions"]; self.regs_c = voc("c_shift_regions.json")["regions"]
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ck["cfg"]; self.tok_raw = ck["tokenizer"]
        tok = pm.SMILESTokenizer(); tok.token2id = {k: int(v) for k, v in ck["tokenizer"].items()}
        tok.id2token = {v: k for k, v in tok.token2id.items()}
        tok.pad_id, tok.bos_id, tok.eos_id, tok.unk_id = 0, 1, 2, 3
        self.tok = tok
        self.model = pm.PRISM(tok, self.cfg); self.model.load_state_dict(ck["model"]); self.model.to(dev)
        self.max_c0 = self.model.encoder.max_c
        self.dev = dev; self.ck = ck

    def tensors(self, rows):
        return pp.build_tensors(rows, self.cfg["data"], self.split2id, self.solv2id, self.atom_types,
                                self.regs_h, self.regs_c, self.norms, self.tok.token2id)

    def to_dev(self, T, trim=True):
        bd = {k: (v.to(self.dev, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in T.items()}
        if trim:
            nc = max(1, int(bd["c_mask"].sum(1).max())); ns = int(bd["smiles_len"].max())
            for k in C_KEYS:
                bd[k] = bd[k][:, :nc]
            bd["smiles_ids"] = bd["smiles_ids"][:, :ns]
            self.model.encoder.max_c = nc
        else:
            self.model.encoder.max_c = self.max_c0
        return bd


def batches(rows, bs, seed):
    """Batches by SMILES length (less padding): shuffle, split into blocks of 50 batches, sort within each block, shuffle the batch order."""
    rng = random.Random(seed); idx = list(range(len(rows))); rng.shuffle(idx)
    out = []
    for a in range(0, len(idx), bs * 50):
        blk = sorted(idx[a:a + bs * 50], key=lambda i: len(rows[i]["canon_smiles"]))
        out += [blk[b:b + bs] for b in range(0, len(blk), bs)]
    rng.shuffle(out)
    return out


import re as _re
CARBON_TYPE_RE = _re.compile(r"'(?:oct|nonet|dquint|vt)'")   # carbon-type codes (b5_loai_carbon.MA)


def strip_carbon_type(s):
    """Strip carbon types from the NMR_processed_13C string -> None (= 's', no information)."""
    return CARBON_TYPE_RE.sub("None", s)


def random_smiles(smi, rng, max_tok):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    try:
        s = Chem.MolToSmiles(m, doRandom=True, canonical=False)
    except Exception:
        return smi
    return s if len(pm.SMILES_REGEX.findall(s)) <= max_tok else smi


def augment(r, p_drop_h, rng, p_drop_c=0.0, p_rand=0.0, max_tok=None):
    if r["kind"] in ("prism", "nmrdb_both") and rng.random() < p_drop_h:
        r = dict(r); r["NMR_processed_1H"] = DUMMY_H
    if p_drop_c and rng.random() < p_drop_c and "'" in r.get("NMR_processed_13C", "")[:400]:
        r = dict(r); r["NMR_processed_13C"] = strip_carbon_type(r["NMR_processed_13C"])
    if p_rand and rng.random() < p_rand:
        r = dict(r); r["canon_smiles"] = random_smiles(r["canon_smiles"], rng, max_tok)
    return r


@torch.no_grad()
def greedy(ctx, bd, max_len):
    """Greedy decoding without boolean indexing (nxt[done]=...) so it also runs on XPU."""
    m = ctx.model; tok = ctx.tok
    mem, mp = m.encoder(bd["h_ppm"], bd["h_split"], bd["h_integ"], bd["h_j"], bd["h_mask"],
                        bd["c_ppm"], bd["c_split"], bd["c_j"], bd["c_mask"], **m._enc_kwargs(bd))
    B = mem.size(0)
    seqs = torch.full((B, 1), tok.bos_id, dtype=torch.long, device=mem.device)
    done = torch.zeros(B, dtype=torch.bool, device=mem.device)
    for _ in range(max_len):
        nxt = m.decoder.forward_logits(seqs, mem, mp)[:, -1].argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, tok.pad_id), nxt)
        seqs = torch.cat([seqs, nxt.unsqueeze(1)], 1)
        done = done | (nxt == tok.eos_id)
        if bool(done.all()):
            break
    return [tok.decode(seqs[i].tolist()) for i in range(B)]


def flat(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mm = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(mm, isomericSmiles=False) if mm is not None else None


def validate(ctx, val_rows, bs, amp_ctx, n_gen=300, max_len=300):
    m = ctx.model; m.eval()
    ce = nn.CrossEntropyLoss(ignore_index=ctx.tok.pad_id)
    tot, n = 0.0, 0
    for a in range(0, len(val_rows), bs * 2):
        bd = ctx.to_dev(ctx.tensors(val_rows[a:a + bs * 2]))
        with torch.no_grad(), amp_ctx():
            o = m(bd); B, L, V = o["logits"].shape
            tot += ce(o["logits"].reshape(B * L, V).float(), o["labels"].reshape(B * L)).item() * B; n += B
    gen_rows = val_rows[:n_gen]; hit = 0
    for a in range(0, len(gen_rows), bs * 2):
        rr = gen_rows[a:a + bs * 2]
        with amp_ctx():
            out = greedy(ctx, ctx.to_dev(ctx.tensors(rr)), max_len)
        hit += sum(1 for r, s in zip(rr, out) if flat(s) is not None and flat(s) == flat(r["canon_smiles"]))
    m.train()
    return tot / max(n, 1), hit / max(len(gen_rows), 1)


def save(path, ctx, extra=None):
    st = {"model": ctx.model.state_dict(), "cfg": ctx.cfg, "tokenizer": ctx.tok_raw}
    if extra:
        st.update(extra)
    tmp = str(path) + ".tmp"; torch.save(st, tmp); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    ap.add_argument("--init", required=True, help="initial checkpoint (model/cfg/tokenizer)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max_hours", type=float, default=11.0)
    ap.add_argument("--save_min", type=float, default=30.0)
    ap.add_argument("--p_drop_h", type=float, default=0.3)
    ap.add_argument("--p_drop_c", type=float, default=0.3, help="VERSION 4: probability of dropping a row's carbon types (learn to work without DEPT)")
    ap.add_argument("--p_smiles_nn", type=float, default=0.0, help="VERSION 4: probability of using a random SMILES as the target")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="limit the number of rows (test run)")
    ap.add_argument("--val_n", type=int, default=2000)
    ap.add_argument("--val_gen", type=int, default=300, help="number of val rows for greedy top-1; 0 = all")
    ap.add_argument("--replay", type=int, default=30000, help="finetune: PRISM replay rows per epoch")
    ap.add_argument("--n_variants", type=int, default=30000, help="finetune: variant rows per epoch (-1 = all)")
    ap.add_argument("--n_nsdb", type=int, default=15000, help="finetune: NMRShiftDB rows per epoch (-1 = all)")
    ap.add_argument("--patience", type=int, default=0, help="early stop after N epochs without val top-1 improvement (0 = off)")
    ap.add_argument("--ep_offset", type=int, default=0,
                    help="VERSION 3 (continuation): epoch offset for pool sampling + batch shuffling, so samples from the previous session are not repeated")
    a = ap.parse_args()
    t_start = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = pick_device(a.device)
    ddp = WORLD > 1
    if ddp:
        # multi-GPU: torchrun --nproc_per_node=N; one GPU per process; rank 0 handles val / saving / logging
        import datetime
        import torch.distributed as dist
        if dev.type == "cuda":
            torch.cuda.set_device(LOCAL); dev = torch.device(f"cuda:{LOCAL}"); backend = "nccl"
        else:
            backend = "gloo"   # for CPU testing only
        dist.init_process_group(backend, timeout=datetime.timedelta(hours=2))

    def sync_flag(v):
        """Flag from rank 0 -> all ranks (so all ranks stop together, avoiding hangs)."""
        if not ddp:
            return bool(v)
        t = torch.tensor([1 if v else 0], device=dev if backend == "nccl" else "cpu")
        dist.broadcast(t, 0)
        return bool(t.item())

    def barrier():
        if ddp:
            dist.barrier()

    log("device", dev, torch.cuda.get_device_name(dev) if dev.type == "cuda" else "", f"| processes {WORLD}")
    seed = 20261115; random.seed(seed); torch.manual_seed(seed + RANK)

    def opt_load(name, limit=None):
        try:
            return load_jsonl(name, limit)
        except FileNotFoundError:
            log("missing", name, "-> skipped"); return []

    if a.stage == "pretrain":
        fixed = (load_jsonl("lucy_13c.jsonl.gz", a.limit) + opt_load("nmrshiftdb_13c.jsonl.gz", a.limit and a.limit // 5)
                 + load_jsonl("prism_replay.jsonl.gz", a.limit and a.limit // 5))
        pools = []
        epochs = a.epochs or 1.0; lr = a.lr or 1e-4
    else:
        fixed = load_jsonl("nmrdb_train.jsonl.gz", a.limit)
        lim = a.limit and a.limit // 5
        pools = [(load_jsonl("prism_replay.jsonl.gz", lim), a.replay), (opt_load("variants_13c.jsonl.gz", lim), a.n_variants),
                 (opt_load("nmrshiftdb_13c.jsonl.gz", lim), a.n_nsdb)]
        epochs = a.epochs or 12.0; lr = a.lr or 3e-5
    if ddp and a.lr is None:
        lr *= math.sqrt(WORLD)   # global batch = bs x number of GPUs -> scale lr by the square root

    def epoch_rows(ep):
        """Fixed rows + per-epoch samples from the pools (resampled each epoch, deterministic given the seed -> resumable)."""
        out = list(fixed)
        for j, (pool, n) in enumerate(pools):
            if not pool or n == 0:
                continue
            if n < 0 or n >= len(pool):
                out += pool
            else:
                out += random.Random(seed * 31 + (ep + a.ep_offset) * 7 + j).sample(pool, n)
        return out

    val = load_jsonl("nmrdb_val.jsonl.gz", a.val_n, seed=2)
    rows = epoch_rows(0)
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    log(f"stage {a.stage}: {len(rows)} rows/epoch {kinds}, {len(val)} val rows, epochs {epochs}, lr {lr:.2e}, "
        f"bs {a.bs} x {WORLD} GPU")

    last = out / "last.pt"
    init = str(last) if (a.resume and last.exists()) else a.init
    ctx = Ctx(init, dev); model = ctx.model; model.train()
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP
        fwd = DDP(model, device_ids=[LOCAL] if dev.type == "cuda" else None, find_unused_parameters=True,
                  broadcast_buffers=False)
    else:
        fwd = model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98), eps=1e-9)
    n_per_ep = len(batches(rows, a.bs, seed)) // WORLD; total = int(n_per_ep * epochs); warm = min(1000, max(50, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    if dev.type == "cuda":
        scaler = torch.amp.GradScaler("cuda")
        amp_ctx = lambda: torch.autocast("cuda", dtype=torch.float16)
    elif dev.type == "xpu":
        scaler = None; amp_ctx = lambda: torch.autocast("xpu", dtype=torch.bfloat16)
    else:
        import contextlib
        scaler = None; amp_ctx = contextlib.nullcontext
    step, ep0, b0, best = 0, 0, 0, {"top1": -1.0, "loss": 9e9}
    hist = []
    if init == str(last):
        st = ctx.ck
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        if scaler is not None and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        step, ep0, b0, best, hist = st["step"], st["epoch"], st["batch"], st["best"], st.get("hist", [])
        log(f"resuming from last.pt: step {step}, epoch {ep0}, batch {b0}")
    ctx.ck = None
    ce = nn.CrossEntropyLoss(ignore_index=ctx.tok.pad_id, label_smoothing=0.1)
    rng = random.Random(seed + 7 + RANK + 1000 * a.ep_offset)
    t_save = time.time(); t_log = time.time(); n_seen = 0; run_loss = 0.0; n_loss = 0
    stop = False
    ep = ep0
    n_gen = a.val_gen if a.val_gen > 0 else len(val)
    SYNC = 20   # every SYNC batches, rank 0 tells the other ranks whether to stop because time is up
    while ep < math.ceil(epochs) and not stop:
        rows = epoch_rows(ep)
        bl_all = batches(rows, a.bs, seed + ep + a.ep_offset)               # same order on every rank (same seed)
        n_b = len(bl_all) // WORLD
        bl = bl_all[RANK::WORLD][:n_b]                          # each rank gets one part, same number of batches
        max_b = n_b if ep + 1 <= epochs else int(n_b * (epochs - ep))
        for bi in range(b0, max_b):
            rr = [augment(rows[i], a.p_drop_h, rng, a.p_drop_c, a.p_smiles_nn, ctx.cfg["data"]["max_smiles_len"] - 2)
                  for i in bl[bi]]
            bd = ctx.to_dev(ctx.tensors(rr))
            with amp_ctx():
                o = fwd(bd); B, L, V = o["logits"].shape
                loss = ce(o["logits"].reshape(B * L, V).float(), o["labels"].reshape(B * L))
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                # 1 GPU: skip the batch. Multi-GPU: must NOT skip (the other ranks are waiting for gradient sync) -> still run backward;
                # GradScaler sees the inf/nan gradient (already all-reduced across GPUs) and skips the update step identically on every rank
                log("non-finite loss at batch", bi, "(rank", RANK, ")")
                if not ddp:
                    continue
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step(); step += 1; n_seen += B; run_loss += loss.item(); n_loss += 1
            if dev.type == "xpu" and step % 50 == 0:
                torch.xpu.empty_cache()
            if time.time() - t_log > 120:
                dt = time.time() - t_log
                log(f"ep {ep} batch {bi + 1}/{max_b} step {step}/{total} | loss {run_loss / n_loss:.4f} | "
                    f"{n_seen * WORLD / dt:.1f} samples/s ({WORLD} GPU) | lr {sched.get_last_lr()[0]:.2e} | {(time.time() - t_start) / 3600:.2f} h")
                t_log = time.time(); n_seen = 0; run_loss = 0.0; n_loss = 0
            # time is up: rank 0 decides and tells every rank at the same batch (bi is identical on every rank)
            out_of_time = False
            if (not ddp) or bi % SYNC == 0 or bi == max_b - 1:
                out_of_time = sync_flag((time.time() - t_start) / 3600 > a.max_hours)
            if RANK == 0 and (time.time() - t_save > a.save_min * 60 or out_of_time):
                save(last, ctx, {"opt": opt.state_dict(), "sched": sched.state_dict(),
                                 "scaler": scaler.state_dict() if scaler is not None else None,
                                 "step": step, "epoch": ep, "batch": bi + 1, "best": best, "hist": hist})
                t_save = time.time(); log("saved last.pt")
            if out_of_time:
                log("time limit reached (--max_hours) -> stopping; rerun with --resume to continue"); stop = True; break
        else:
            b0 = 0
            early_stop = False
            if RANK == 0:
                vl, top1 = validate(ctx, val, a.bs, amp_ctx, n_gen=n_gen)
                hist.append({"epoch": ep, "step": step, "val_loss": vl, "val_top1_flat": top1,
                             "hours": (time.time() - t_start) / 3600})
                log(f"== end of epoch {ep}: val loss {vl:.4f}, val top-1 (stereo removed, greedy, {min(n_gen, len(val))} rows) "
                    f"{top1 * 100:.1f} %")
                if a.patience and ep - best.get("epoch", ep) >= a.patience and top1 <= best["top1"]:
                    log(f"early stop: {a.patience} epochs without top-1 improvement (best epoch {best.get('epoch')})"); early_stop = True
                if top1 > best["top1"] or (top1 == best["top1"] and vl < best["loss"]):
                    best = {"top1": top1, "loss": vl, "epoch": ep}; save(out / "best.pt", ctx, {"best": best, "stage": a.stage})
                    log("  -> new best.pt")
                save(last, ctx, {"opt": opt.state_dict(), "sched": sched.state_dict(),
                                 "scaler": scaler.state_dict() if scaler is not None else None,
                                 "step": step, "epoch": ep + 1, "batch": 0, "best": best, "hist": hist})
                json.dump(hist, open(out / "history.json", "w"), indent=1)
            barrier()                                  # other ranks wait for rank 0 to finish val + saving
            stop = sync_flag(early_stop)
            ep += 1
            continue
        break
    if RANK == 0:
        if not (out / "best.pt").exists():
            save(out / "best.pt", ctx, {"best": best, "stage": a.stage, "notes": "no epoch completed; these are the last weights"})
        json.dump(hist, open(out / "history.json", "w"), indent=1)
    barrier()
    log("done", a.stage, "| best", best)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
