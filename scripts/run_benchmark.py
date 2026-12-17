"""Run MANGROVE on MARINA-Bench and write one JSON line per compound and input configuration.

Input: the MARINA-Bench data file (data.json of the MARINA-Bench release, https://doi.org/10.5281/zenodo.23467494, CC BY-NC 4.0;
not redistributed here). Fields used for each entry of "compounds": npid, smiles, formula, spectra.c13 [δC],
spectra.hsqc [[δH, δC, multiplicity]] and spectra.h1 [δH].

Input configurations (Table 1 of the article; full mode, no solvent because MARINA-Bench does not report solvents, no HMBC):
  13c                ¹³C peak list
  13c_formula        ¹³C + molecular formula
  13c_hsqc           ¹³C + HSQC
  13c_hsqc_formula   ¹³C + HSQC + molecular formula
  13c_1h             ¹³C + ¹H shift list
  13c_1h_formula     ¹³C + ¹H shift list + molecular formula

PRISM: precompute the candidates with precompute_prism.py (GPU) and pass --prism-dir (checkpoint with the formula, used by the
*_formula configurations) and --prism-noformula-dir (formula-free checkpoint, used by the other configurations, as in the
user interface). A configuration whose PRISM file is missing waits up to --prism-wait seconds, so that both scripts can run at
the same time, and is then skipped. Without these folders PRISM runs inside the pipeline (a GPU is needed in practice);
--no-prism disables PRISM.

--variant NPMRD (or NPMRD_supplemented) also screens the NP-MRD index (MANGROVE_NPMRD or data/npmrd_feat; see
build_npmrd_index.py). The variant name is stored in each record and used by make_tables.py.
--gpu-scoring predicts the GNN shifts on the GPU in the main process and reuses the predictions across the configurations of
one compound. The scores are the same as with the default scoring in worker processes; only the run time changes.

Output (one JSON line per compound and configuration): npid, config, variant, ik14 (first InChIKey block of the reference
structure), rank (rank of the reference structure after reranking, null when it is not among the 50 reranked candidates),
match_rank (rank by shift score), sources (sources of the reference structure), model (ranking model), source_counts, timings,
top_scores (ranking scores of the first two candidates, used for Fig. 6b), top5 [[ik14, smiles, sources]], error, seconds.
Rerunning with the same output file skips the (npid, config, variant) triples already written.

  python scripts/run_benchmark.py --bench data.json --out results/marina.jsonl
      --prism-dir prism_formula --prism-noformula-dir prism_noformula [--shard 0/2] [--gpu-scoring]
  python scripts/run_benchmark.py --bench data.json --out results/marina_npmrd.jsonl --variant NPMRD ...
(each command on one line)
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from mangrove import config as CFG  # noqa: E402
from mangrove import scoring as SC  # noqa: E402
from mangrove.pipeline import StructureProposer, flat  # noqa: E402

CONFIGS = ["13c", "13c_formula", "13c_hsqc", "13c_hsqc_formula", "13c_1h", "13c_1h_formula"]
VARIANTS = ["default", "NPMRD", "NPMRD_supplemented"]


def featurize_chunk(smis):
    """Worker process: GNN input features (c13_gnn is importable once mangrove.scoring has been imported)."""
    import c13_gnn as DG
    return [(s, DG.featurize(s)) for s in smis]


class GpuScorer:
    """Replaces the worker-process step SC.score_batch: GNN δC/δH on the GPU, featurization in the worker processes,
    shift scores with SC.score as in score_batch. Predictions depend only on the SMILES, so they are cached per compound."""

    def __init__(self, pool, device="auto"):
        import torch
        import c13_gnn as DG
        import h1_gnn as DH
        self.pool, self.DG, self.DH = pool, DG, DH
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = torch.device(device)
        self.nc = DG.load_nets(CFG.CKPT_C13, self.dev)
        self.nh = DH.load_nets(CFG.CKPT_H1, self.dev)
        SC.W.update(DG=DG, DH=DH)  # features_2d (main process) uses W["DG"]
        self.cache = {}
        self.n_new = self.n_reused = 0
        print("GNN scoring on", self.dev, flush=True)

    def clear(self):
        self.cache.clear()

    def _predict(self, smis):
        import torch
        new = [s for s in dict.fromkeys(smis) if s not in self.cache]
        self.n_new += len(new); self.n_reused += len(smis) - len(new)
        if not new:
            return
        feats = []
        chunks = [new[i:i + 200] for i in range(0, len(new), 200)]
        for out in self.pool.imap_unordered(featurize_chunk, chunks):
            for s, f in out:
                if f is None:
                    self.cache[s] = None
                else:
                    feats.append((s, f))
        feats.sort(key=lambda t: len(t[1]["x"]))  # batch molecules of similar size
        i = 0
        with torch.no_grad():
            while i < len(feats):
                na = len(feats[i][1]["x"])
                bs = 512 if na <= 60 else (128 if na <= 120 else 32)
                batch = feats[i:i + bs]
                items = [(f, 0) for _, f in batch]
                pcs = self.DG.predict_classes(self.nc, items, self.dev, bs=len(items))
                phs = self.DH.predict_h(self.nh, items, self.dev, bs=len(items))
                for (s, f), pc, ph in zip(batch, pcs, phs):
                    self.cache[s] = (self.DG.classes(f), pc, ph)
                i += len(batch)

    def score(self, jobs):
        """Same output as pool.imap_unordered(SC.score_batch, jobs)."""
        jobs = list(jobs)
        self._predict([s for smis, _, _ in jobs for s in smis])
        results = []
        for smis, q, hs in jobs:
            q = np.asarray(q, float); hs = np.asarray(hs, float).reshape(-1, 2)
            out = []
            for s in smis:
                v = self.cache.get(s)
                if v is None:
                    continue
                cls, pc, ph = v
                if not pc:
                    continue
                ph = ph if len(hs) else None  # as in score_batch: no HSQC, no δH prediction
                sc, assignment = SC.score(cls, q, hs, pc, ph or [])
                out.append((s, sc, [[round(p[0], 2), p[1]] for p in pc], [[round(d, 3), nh, int(at)] for d, nh, at in (ph or [])],
                            assignment))
            results.append(out)
        return results


class PoolProxy:
    """Pool seen by StructureProposer: GNN scoring goes to GpuScorer, everything else to the worker pool."""

    def __init__(self, pool, scorer):
        self.pool, self.scorer = pool, scorer

    def imap_unordered(self, fn, jobs, *args, **kwargs):
        if fn is SC.score_batch:
            return iter(self.scorer.score(jobs))
        return self.pool.imap_unordered(fn, jobs, *args, **kwargs)


def load_prism(folder, npid, wait):
    """Precomputed PRISM candidates of one compound, or None after waiting `wait` seconds."""
    fp = Path(folder) / f"{npid}.json"
    t0 = time.time()
    while not fp.exists() and time.time() - t0 < wait:
        time.sleep(10)
    return json.load(open(fp, encoding="utf-8")) if fp.exists() else None


def build_request(c, config, args):
    sp = c["spectra"]
    with_formula = config.endswith("_formula")
    request = {"c13": sp["c13"],
               "hsqc": [[x[1], x[0]] for x in sp["hsqc"]] if "_hsqc" in config else [],  # MARINA-Bench gives [δH, δC, mult]
               "hmbc": [],
               "h1": list(sp.get("h1") or []) if "_1h" in config else [],
               "formula": c["formula"] if with_formula else None,
               "mode": "fast" if args.fast else "full", "solvent": ""}
    if args.variant != "default":
        request["npmrd"] = True
    if args.no_prism:
        request["prism"] = False
        return request
    folder = args.prism_dir if with_formula else args.prism_noformula_dir
    if folder:
        pre = load_prism(folder, c["npid"], args.prism_wait)
        if pre is None:
            return None
        request["prism_precomputed"] = pre
        if not with_formula:  # formula-free PRISM candidates and ranking models, as in the user interface
            request["force_prism"] = True
            request["use_noformula_model"] = True
    return request


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="MARINA-Bench data.json")
    ap.add_argument("--out", required=True, help="output JSON lines file (appended)")
    ap.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated input configurations (default: %(default)s)")
    ap.add_argument("--variant", choices=VARIANTS, default="default", help="NPMRD variants also screen the NP-MRD index (default: %(default)s)")
    ap.add_argument("--prism-dir", help="precomputed PRISM candidates, checkpoint with the formula")
    ap.add_argument("--prism-noformula-dir", help="precomputed PRISM candidates, formula-free checkpoint")
    ap.add_argument("--prism-wait", type=float, default=0, help="seconds to wait for a missing PRISM file")
    ap.add_argument("--no-prism", action="store_true", help="do not use PRISM candidates")
    ap.add_argument("--shard", default="0/1", help="I/N: run compounds I, I+N, I+2N, ... (default: %(default)s, all compounds)")
    ap.add_argument("--ids", help="comma-separated NP-MRD identifiers to run (default: all)")
    ap.add_argument("--fast", action="store_true", help="fast mode (fewer PubChem candidates; not used in the article)")
    ap.add_argument("--gpu-scoring", action="store_true", help="GNN scoring on the GPU in the main process")
    ap.add_argument("--device", default="auto", help="device for --gpu-scoring: auto, cuda or cpu (default: %(default)s)")
    args = ap.parse_args()

    configs = [x for x in args.configs.split(",") if x]
    bad = [x for x in configs if x not in CONFIGS]
    if bad:
        ap.error(f"unknown configuration(s): {', '.join(bad)}")
    i_shard, n_shard = map(int, args.shard.split("/"))
    compounds = json.load(open(args.bench, encoding="utf-8"))["compounds"]
    if args.ids:
        keep = set(args.ids.split(","))
        compounds = [c for c in compounds if c["npid"] in keep]
    compounds = compounds[i_shard::n_shard]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out, encoding="utf-8"):
            try:
                r = json.loads(line); done.add((r["npid"], r["config"], r.get("variant", "default")))
            except (json.JSONDecodeError, KeyError):
                pass

    t = time.time()
    with Pool(CFG.N_WORKERS, initializer=SC.init_worker) as pool:
        scorer = GpuScorer(pool, args.device) if args.gpu_scoring else None
        proposer = StructureProposer(PoolProxy(pool, scorer) if scorer else pool)
        proposer.load_library()
        print(f"startup {time.time() - t:.0f} s; {len(compounds)} compounds in shard {args.shard}; {len(done)} runs already written",
              flush=True)
        for n, c in enumerate(compounds, 1):
            if scorer:
                scorer.clear()
            _, gt = flat(c["smiles"])
            for config in configs:
                if (c["npid"], config, args.variant) in done:
                    continue
                request = build_request(c, config, args)
                if request is None:
                    print(f"  skipped {config} {c['npid']}: no PRISM file", flush=True)
                    continue
                t1 = time.time()
                try:
                    result = proposer.run(request, lambda pt, s: None)
                    error = None
                except Exception as e:  # keep going; the error is stored in the record
                    result, error = {"candidates": []}, repr(e)[:300]
                cands = result.get("candidates", [])
                u = next((x for x in cands if x["ik14"] == gt), None)
                rec = {"npid": c["npid"], "config": config, "variant": args.variant, "ik14": gt,
                       "rank": u["rank"] if u else None, "match_rank": u["match_rank"] if u else None,
                       "sources": u["sources"] if u else None, "model": result.get("model"),
                       "source_counts": result.get("source_counts"), "timings": result.get("timings"),
                       "top_scores": [x["xgb_score"] for x in cands[:2]],
                       "top5": [[x["ik14"], x["smi"], x["sources"]] for x in cands[:5]],
                       "error": error, "seconds": round(time.time() - t1, 1)}
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                extra = f"; GNN new {scorer.n_new}, reused {scorer.n_reused}" if scorer else ""
                print(f"{n}/{len(compounds)} {c['npid']} {config}: rank {rec['rank']} ({rec['seconds']} s{extra})"
                      + (f" ERROR {error}" if error else ""), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
