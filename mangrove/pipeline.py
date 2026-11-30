"""Orchestrates structure proposal for ONE spectrum (final hop20k + 2D version, see README).

Candidate sources: lucy library (spectrum lookup), offline PubChem (2 screening routes), PRISM version 4 when a molecular formula
is given (PRISM has a formula encoder, found 24/11/2026); since 26/11, PRISM B22 with MFE off when there is NO formula but there is HSQC
(ranking model prism_khongct_2d). dC/dH GNN scoring -> top 50 -> features -> XGB.
"""
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config as CFG
from . import scoring as SC
from . import proton_features as PF  # B25 (27/11): plain dH list used as ranking features
from . import pubchem as PB
from .library import LucyLibrary, hung

FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


class InputError(ValueError):
    pass


def parse_formula(s):
    if not s:
        return None
    s = s.replace(" ", "")
    if not re.fullmatch(r"([A-Z][a-z]?\d*)+", s):
        raise InputError(f"Invalid molecular formula: {s}")
    d = defaultdict(int)
    for el, n in FORMULA_RE.findall(s):
        d[el] += int(n) if n else 1
    if "C" not in d:
        raise InputError("The formula must contain C")
    norm_formula = "".join(f"{el}{d[el] if d[el] > 1 else ''}" for el in (["C", "H"] + sorted(k for k in d if k not in ("C", "H"))) if d.get(el))
    return {"formula": norm_formula, "C": d["C"], "heavy": sum(v for k, v in d.items() if k != "H"), "counts": dict(d)}


def flat(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None, None
    Chem.RemoveStereochemistry(m)
    for a in m.GetAtoms():
        a.SetIsotope(0)
    try:
        return Chem.MolToSmiles(m), Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None, None


def formula_of(smi):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    m = Chem.MolFromSmiles(smi)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None


class StructureProposer:
    def __init__(self, pool, report=print):
        import xgboost as xgb
        self.pool = pool
        self.lucy_lib = None
        self.lib_error = None
        self.meta = json.load(open(CFG.MODELS_DIR / "meta.json", encoding="utf-8"))
        self.xgb = {}
        for label in ("prism_2d", "prism_13c", "noprism_2d", "noprism_13c"):
            b = xgb.Booster(); b.load_model(str(CFG.MODELS_DIR / f"xgb_{label}.json")); self.xgb[label] = b
        # B22 (26/11): no formula + HSQC -> PRISM B22 with MFE off + separate ranking model (trained on Kaggle b22b, not produced by hoc_xgb.py)
        # B22c (26/11 evening): 13C only, no formula -> prism_khongct_13c (Kaggle b22c-phan-tich), enabled by the user
        # B25 (27/11): *_1h = ranking model with extra 1H features (proton_features.H1_NAMES_FULL), used only when h1 is given and there is no HSQC
        for label in ("prism_noformula_2d", "prism_noformula_13c", "prism_noformula_13c_1h", "prism_13c_1h", "noprism_13c_1h"):
            f_k = CFG.MODELS_DIR / f"xgb_{label}.json"; f_m = CFG.MODELS_DIR / f"meta_{label}.json"
            if f_k.exists() and f_m.exists():
                b = xgb.Booster(); b.load_model(str(f_k)); self.xgb[label] = b
                self.meta["evaluation"][label] = json.load(open(f_m, encoding="utf-8"))["evaluation"]
        self.shards = PB.list_shards()
        self.npmrd_shards = [k for k in PB.list_shards(CFG.NPMRD) if k >= CFG.NPMRD_SHARD_START]  # 27/11, CC BY-NC, only when yc["npmrd"]
        self.lock = threading.Lock()  # run only one job at a time (CPU and memory)
        report(f"PubChem: {len(self.shards)} fragments; NP-MRD: {len(self.npmrd_shards)} fragments; XGB models: {', '.join(self.xgb)}")

    def load_library(self, report=print):
        try:
            self.lucy_lib = LucyLibrary(report)
        except Exception as e:  # lucy_lib.npz missing -> still runs with PubChem
            self.lib_error = repr(e); report(f"Could not load the lucy library: {e!r}")

    # ------------------------------------------------------------------
    def run(self, request, report):
        with self.lock:
            return self._run(request, report)

    def _run(self, request, report):
        t0 = time.time(); timings = {}
        q = np.array(sorted(float(x) for x in request["c13"]), float)
        if len(q) < 3:
            raise InputError("At least 3 ¹³C signals are required")
        hsqc = [[float(a), float(b)] for a, b in request.get("hsqc") or []]
        hmbc = [[float(a), float(b)] for a, b in request.get("hmbc") or []]
        mf = parse_formula(request.get("formula"))
        fast = request.get("mode") == "fast"
        top = CFG.TOP_SCREEN_FAST if fast else CFG.TOP_SCREEN
        use_prism = bool(mf) and request.get("prism", True) and CFG.PY_PRISM.exists() and CFG.CKPT_PRISM.exists()
        model_name = ("prism" if use_prism else "noprism") + ("_2d" if hsqc else "_13c")
        # B22: no formula -> PRISM B22 with MFE off (internal report B22, sections 5, 5b): with HSQC -> prism_khongct_2d (B22b),
        # 13C only -> prism_khongct_13c (B22c, enabled 26/11 evening)
        noformula_model = "prism_noformula_2d" if hsqc else "prism_noformula_13c"
        prism_no_formula = (mf is None and request.get("prism", True) and noformula_model in self.xgb
                          and CFG.PY_PRISM.exists() and CFG.CKPT_PRISM_NOFORMULA.exists())
        if prism_no_formula:
            use_prism = True; model_name = noformula_model
        notes = []

        # 1. PRISM (GPU, separate process, runs in parallel with PubChem screening)
        pr = None
        precomputed = request.get("prism_precomputed")  # evaluation: precomputed PRISM results {"beam": [...], "samples": [...]}, no GPU run
        if precomputed is not None:
            # ep_prism (B22, evaluation only): keep PRISM features even without a formula (PRISM was trained with formula dropout)
            use_prism = bool(mf) or bool(request.get("force_prism")); model_name = ("prism" if use_prism else "noprism") + ("_2d" if hsqc else "_13c")
            # mh_khongct (MARINA-Bench 26/11): evaluation uses the no-formula ranking models, as the UI does (prism_khongct_2d/_13c)
            if mf is None and request.get("force_prism") and request.get("use_noformula_model") and noformula_model in self.xgb:
                model_name = noformula_model
        elif use_prism:
            td = Path(tempfile.mkdtemp(prefix="mangrove_prism_"))
            json.dump({"c13": q.tolist(), "formula": mf["formula"] if mf else "", "solvent": request.get("solvent") or "",
                       "ckpt": str(CFG.CKPT_PRISM_NOFORMULA if prism_no_formula else CFG.CKPT_PRISM),
                       "beam": CFG.PRISM_BEAM, "ns": CFG.PRISM_NS_DEEP if request.get("prism_deep") else CFG.PRISM_NS,
                       "batch_size": CFG.PRISM_BATCH, "temp": CFG.PRISM_T, "top_p": CFG.PRISM_TOP_P},
                      open(td / "input.json", "w", encoding="utf-8"))
            pr = (td, subprocess.Popen([str(CFG.PY_PRISM), str(CFG.APP / "mangrove/prism_runner.py"), str(td / "input.json"), str(td / "output.json")],
                                       stdout=subprocess.DEVNULL, stderr=open(td / "stderr.txt", "w"),
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
            report(2, "PRISM is generating candidates on the GPU…")
            if prism_no_formula:
                notes.append("No molecular formula: PRISM runs version B22 (trained to work without a formula). In cross-validation, "
                               "this version mainly adds the correct answer to the top 10–50 and rarely lifts it to rank 1.")
        elif mf is None:
            notes.append("No molecular formula and no HSQC: PRISM is not run (the ¹³C-only, no-formula mode has not been validated with PRISM B22)."
                           if not hsqc else "No molecular formula: PRISM is not run.")

        # 2. lucy library
        lib = []
        if self.lucy_lib is not None:
            report(4, "Searching the lucy library by spectrum…")
            lib = self.lucy_lib.lookup(q, mf["formula"] if mf else None)
        else:
            notes.append("The lucy library is not loaded" + (f" ({self.lib_error})" if self.lib_error else " (still loading)") + ": source skipped.")
        timings["library"] = round(time.time() - t0, 1)

        # 3. PubChem screening (cache the result of the latest query: evaluation reruns the same spectrum with a different PRISM set)
        use_npmrd = bool(request.get("npmrd")) and bool(self.npmrd_shards)
        if request.get("npmrd") and not self.npmrd_shards:
            notes.append("NP-MRD index not available (data/npmrd_feat): source skipped.")
        memo_key = (tuple(q.tolist()), json.dumps(hsqc), mf["formula"] if mf else None, top, use_npmrd)
        memo = getattr(self, "_memo", None)
        if memo and memo[0] == memo_key:
            by_route, n_pub = memo[1], memo[2]
            timings["screen"] = timings["smiles"] = 0.0
        else:
            by_route, n_pub = self._screen_pubchem(q, hsqc, mf, top, report, timings, t0, use_npmrd)
            self._memo = (memo_key, by_route, n_pub)
        return self._second_stage(request, q, hsqc, hmbc, mf, use_prism, model_name, notes, pr, precomputed, lib, by_route, n_pub, report, timings, t0)

    def _screen_pubchem(self, q, hsqc, mf, top, report, timings, t0, use_npmrd=False):
        o = PB.obs_counts(q.tolist(), hsqc)
        best = {"pred": (np.zeros(0, np.int64), np.zeros(0, np.float32)), "gnn": (np.zeros(0, np.int64), np.zeros(0, np.float32))}
        n_passed = 0
        jobs = [(k, q.tolist(), o, top, mf) for k in self.shards + (self.npmrd_shards if use_npmrd else [])]
        for i, (k, out) in enumerate(self.pool.imap_unordered(PB.screen_shard, jobs)):
            for route, (idx, s) in out.items():
                gi = (np.int64(k) << 32) | idx.astype(np.int64)
                bi, bs = best[route]
                gi = np.concatenate([bi, gi]); s = np.concatenate([bs, s])
                if len(s) > top:
                    j = np.argpartition(-s, top)[:top]; gi, s = gi[j], s[j]
                best[route] = (gi, s)
            if i % 10 == 0:
                report(6 + 34 * (i + 1) / len(jobs), f"PubChem screening: {i + 1}/{len(jobs)} fragments")
        timings["screen"] = round(time.time() - t0, 1)

        # 4. Fetch SMILES of PubChem candidates
        need = defaultdict(set)
        for route in best:
            for g in best[route][0]:
                need[int(g) >> 32].add(int(g) & 0xFFFFFFFF)
        M = {}
        report(41, f"Reading SMILES of {sum(len(v) for v in need.values()):,} PubChem candidates…")
        for k, res in self.pool.imap_unordered(PB.fetch_smiles, [(k, sorted(v)) for k, v in need.items()]):
            for i, x in res.items():
                M[(k << 32) | i] = x
        by_route = {}
        for route in best:
            g, s = best[route]; od = np.argsort(-s); seen = set(); lst = []
            for j in od:
                x = M.get(int(g[j]))
                if x is None or x[2] in seen:
                    continue
                if mf and x[3] != mf["formula"]:
                    continue
                seen.add(x[2]); lst.append((x[2], x[1], x[0], float(s[j])))
            by_route[route] = lst
        n_pub = len({e[0] for d in by_route.values() for e in d})
        timings["smiles"] = round(time.time() - t0, 1)
        return by_route, n_pub

    def _ablation_data(self, entries, b11, by_route, gnn_screen, gnn_results, q, hsqc, hmbc, lib):
        """MARINA-Bench ablation (28/11/2026, evaluation only; enabled by request["return_ablation"]). Each source group (library, PRISM beam,
        PRISM sampling, PubChem lookup table, PubChem GNN screening) keeps its own top RERANK_TOP by score; the top RERANK_TOP of any union of sources
        lies within the union of the individual top-RERANK_TOP sets, so features + ranks for every source combination can be recomputed EXACTLY offline
        from the returned records. Also records the raw inputs of set-dependent features (GNN Hungarian matching for PRISM candidates, raw 2D)."""
        route_keys = {d: {e[0] for e in lst} for d, lst in by_route.items()}

        def groups_of(k):
            es = b11.get(k, {}).get("src", [])
            return {"lib": "library" in es, "v4": any("v4kdbr" in z for z in es), "sm": any("sm4kd" in z for z in es),
                    "pred": k in route_keys.get("pred", ()), "gnn": k in route_keys.get("gnn", ())}
        selected, counts = set(), {}
        for s, k, src, smi in entries:
            for a, flag in groups_of(k).items():
                if flag and counts.get(a, 0) < CFG.RERANK_TOP:
                    counts[a] = counts.get(a, 0) + 1; selected.add(k)
        out_rows = []
        for s, k, src, smi in entries:
            if k not in selected:
                continue
            e = b11.get(k, {}); _, pc, ph, _ = gnn_results[smi]
            h_gnn = float(hung(q, np.array([p[0] for p in pc], float))) if k in b11 else None
            r = {"k": k, "s": round(float(s), 6), **{a: int(b) for a, b in groups_of(k).items()},
                 "h_lib": None if e.get("hung") is None else round(float(e["hung"]), 6),
                 "h_gnn": None if h_gnn is None else round(h_gnn, 6),
                 "lp_v4": e.get("lp_v4kdbr_c"), "lp_sm": e.get("lp_sm4kd_c"), "ss": list(gnn_screen.get(k, (10 ** 4, 0.0)))}
            if hsqc:
                v = SC.features_2d(smi, q.tolist(), hsqc, hmbc, pc, ph)
                r["f2"] = None if v is None else [round(float(x), 6) for x in v]
            out_rows.append(r)
        libh = [float(x[2]) for x in lib if x[2] is not None]
        return {"candidates": out_rows, "group_sizes": {a: sum(1 for s, k, _, _ in entries if groups_of(k)[a]) for a in ("lib", "v4", "sm", "pred", "gnn")},
                "g_lib": max(libh) if libh else 0.0, "n_peaks": len(q), "default_2d": self.meta.get("default_2d") if hsqc else None}

    def _second_stage(self, request, q, hsqc, hmbc, mf, use_prism, model_name, notes, pr, precomputed, lib, by_route, n_pub, report, timings, t0):
        # 5. PRISM results
        prism_cands = {}
        if pr is not None or precomputed is not None:
            try:
                if precomputed is not None:
                    d = precomputed
                else:
                    report(50, "Waiting for PRISM…")
                    td, p = pr
                    p.wait(timeout=1800)
                    d = json.load(open(td / "output.json", encoding="utf-8"))
                for source, rows in (("v4kdbr", d["beam"]), ("sm4kd", d["samples"])):
                    seen = set()
                    for x in rows:
                        smi, k = flat(x[0])
                        if not k or k in seen:
                            continue
                        if mf and formula_of(smi) != mf["formula"]:
                            continue
                        seen.add(k)
                        e = prism_cands.setdefault(k, {"smi": smi, "src": []})
                        e["src"].append(f"prism_{source}_c"); e[f"lp_{source}_c"] = float(x[1])
                timings["prism"] = d.get("seconds"); timings["prism_device"] = d.get("device")
            except Exception as e:
                detail = (pr[0] / "stderr.txt").read_text(errors="replace")[-300:] if pr is not None else ""
                notes.append(f"PRISM error: {e!r}; {detail}")
                use_prism = False; model_name = "noprism_2d" if hsqc else "noprism_13c"

        # 6. B11 set (library + PRISM) and PubChem set
        b11 = {}
        for k, smi, hs in lib:
            b11[k] = {"smi": smi, "src": ["library"], "hung": hs}
        for k, e in prism_cands.items():
            x = b11.setdefault(k, {"smi": e["smi"], "src": [], "hung": None})
            x["src"] += e["src"]
            for kk, v in e.items():
                if kk.startswith("lp_"):
                    x[kk] = v
        pub = {}
        for route, lst in by_route.items():
            for i, (k, smi, cid, s) in enumerate(lst):
                e = pub.setdefault(k, {"smi": smi, "cid": None, "npmrd": None})
                if str(cid).startswith("NP"):  # NP-MRD code (fragment 9000)
                    e["npmrd"] = e["npmrd"] or cid
                else:
                    e["cid"] = e["cid"] or cid
        gnn_screen = {e[0]: (i + 1, e[3]) for i, e in enumerate(by_route["gnn"])}
        smi_of = {k: v["smi"] for k, v in pub.items()}
        smi_of.update({k: v["smi"] for k, v in b11.items()})

        # 7. GNN scoring
        hs_for_scoring = hsqc if hsqc else []
        smis = sorted(set(smi_of.values()))
        chunks = [smis[i:i + 200] for i in range(0, len(smis), 200)]
        gnn_results = {}
        report(52, f"Scoring {len(smis):,} candidates with GNN δC{'/δH' if hsqc else ''}…")
        for i, out in enumerate(self.pool.imap_unordered(SC.score_batch, [(x, q.tolist(), hs_for_scoring) for x in chunks])):
            for smi, s, pc, ph, assignment in out:
                gnn_results[smi] = (s, pc, ph, assignment)
            if i % 5 == 0:
                report(52 + 40 * (i + 1) / len(chunks), f"GNN scoring: {min((i + 1) * 200, len(smis)):,}/{len(smis):,}")
        timings["scoring"] = round(time.time() - t0, 1)

        # 8. Union, top 50
        entries = []
        for k, smi in smi_of.items():
            if smi not in gnn_results:
                continue
            # model 'khong' was trained with 'b11' = library candidates only (PRISM candidates dropped during training); PRISM with MFE off (b19) keeps that convention
            in_b11 = k in b11 and (use_prism or "library" in b11[k]["src"])
            src = (["b11"] if in_b11 else []) + (["pub"] if k in pub else [])
            entries.append((gnn_results[smi][0], k, src, smi))
        entries.sort(key=lambda t: t[0])
        abl = self._ablation_data(entries, b11, by_route, gnn_screen, gnn_results, q, hsqc, hmbc, lib) if request.get("return_ablation") else None
        entries = entries[:CFG.RERANK_TOP]
        if not entries:
            return {"candidates": [], "notes": notes + ["No candidates found."], "timings": timings}

        # 9. Features (column order as in hoc_xgb.py)
        libh = [v["hung"] for v in b11.values() if "library" in v["src"] and v["hung"] is not None]
        g = max(libh) if libh else 0.0
        smin = entries[0][0]
        f2 = {}
        if hsqc:
            for s, k, src, smi in entries:
                _, pc, ph, _ = gnn_results[smi]
                v = SC.features_2d(smi, q.tolist(), hsqc, hmbc, pc, ph)
                if v is not None:
                    f2[k] = v
            bt = {n: fn((v[SC.N2D.index(n)] for v in f2.values()), default=0.0) for n, fn in SC.REL.items()}
            f2 = {k: v + [v[SC.N2D.index(n)] - bt[n] for n in SC.REL] + [0.0] for k, v in f2.items()}
        rows = []
        for i, (s, k, src, smi) in enumerate(entries):
            e = b11.get(k, {}); es = e.get("src", [])
            h = e.get("hung")
            if h is None and k in b11 and use_prism:  # PRISM candidates: Hungarian score computed with dC GNN (as in b11_dac_trung.job)
                h = hung(q, np.array([p[0] for p in gnn_results[smi][1]], float))
            h = -1.0 if h is None else h
            ss = gnn_screen.get(k, (10 ** 4, 0.0))
            v = [s, s - smin, i + 1, "b11" in src, "pub" in src, "library" in es]
            if use_prism:
                v += [any("v4kdbr" in z for z in es), any("sm4kd" in z for z in es)]
            v += [h, g, g - h if h >= 0 else 1.0]
            if use_prism:
                v += [e.get("lp_v4kdbr_c", -99), e.get("lp_sm4kd_c", -99)]
            v += [ss[1], ss[0], len(q), len(src)]
            if hsqc:
                v += f2.get(k, self.meta["default_2d"])
            rows.append(v)
        # B25: 1H (plain dH list). Only without HSQC (with HSQC, dH already enters via the dC-dH pairs).
        h1 = [float(x) for x in (request.get("h1") or [])]
        f1h = None
        if len(h1) >= 3 and not hsqc:
            smi50 = [smi for _, _, _, smi in entries]
            ph_of = {}
            for out in self.pool.imap_unordered(PF.predict_h_batch, [smi50]):
                ph_of.update({s: ph for s, ph in out})
            f1h = PF.h1_features_top(h1, {k: ph_of.get(smi) for _, k, _, smi in entries})
            if model_name + "_1h" in self.xgb:
                model_name = model_name + "_1h"
                rows = [v + f1h[k] for v, (_, k, _, _) in zip(rows, entries)]
            else:
                notes.append(f"A ¹H list was given but there is no ranking model {model_name}_1h yet: ¹H is not used in ranking.")
        elif h1 and hsqc:
            notes.append("HSQC given: δH already enters ranking via δC–δH pairs; the separate ¹H list is not used.")
        import xgboost as xgb
        Xf = np.array(rows, np.float32)
        xgb_scores = self.xgb[model_name].predict(xgb.DMatrix(Xf))
        ordering = np.argsort(-xgb_scores, kind="stable")

        # 10. Results
        cand_rows = []
        for new_rank, j in enumerate(ordering):
            s, k, src, smi = entries[j]
            _, pc, ph, assignment = gnn_results[smi]
            es = b11.get(k, {}).get("src", [])
            sources = []
            if "library" in es:
                sources.append("lucy library")
            if any(z.startswith("prism") for z in es):
                sources.append("PRISM")
            if k in pub and pub[k]["cid"]:
                sources.append("PubChem")
            if k in pub and pub[k]["npmrd"]:
                sources.append("NP-MRD")
            matches = [[float(q[a]), float(pc[b][0]), int(pc[b][1]), int(b)] for a, b in sorted(assignment.items())]
            deviations = [abs(a - b) for a, b, _, _ in matches]
            cand_rows.append({"rank": new_rank + 1, "match_rank": int(j) + 1, "smi": smi, "ik14": k, "cid": pub.get(k, {}).get("cid"), "npmrd": pub.get(k, {}).get("npmrd"),
                       "sources": sources, "match_score": round(float(s), 3), "xgb_score": round(float(xgb_scores[j]), 3),
                       "formula": formula_of(smi), "mae": round(float(np.mean(deviations)), 2) if deviations else None,
                       "n_carbon_classes": len(pc), "n_peaks": len(q), "matches": matches, "pc": pc, "ph": ph,
                       "hung_lib": round(float(b11[k]["hung"]), 3) if k in b11 and b11[k].get("hung") is not None else None,
                       "screen_rank": gnn_screen.get(k, (None,))[0]})
        evaluation = self.meta["evaluation"][model_name]
        timings["total"] = round(time.time() - t0, 1)
        if request.get("return_features"):  # B21: XGB features of each candidate (in ds order), for retraining the ranking model
            feature_dump = {"ik": [k for _, k, _, _ in entries], "X": Xf.round(5).tolist(), "model_name": model_name,
                     "smi": [smi for _, _, _, smi in entries],                          # B25
                     "H1": [[None if (isinstance(x, float) and np.isnan(x)) else round(float(x), 5) for x in f1h[k]]
                            for _, k, _, _ in entries] if f1h else None}
        else:
            feature_dump = None
        return {"features": feature_dump, "ablation": abl, "candidates": cand_rows, "model": model_name, "use_prism": use_prism, "formula": mf["formula"] if mf else None,
                "source_counts": {"library": len(lib), "prism": len(prism_cands), "pubchem": n_pub, "scored": len(gnn_results)},
                "reliability": {"heldout_in_lib": evaluation.get("heldout_in_lib"), "heldout_out_lib": evaluation.get("heldout_out_lib"), "dev_in_lib": evaluation.get("dev_cv_in_lib"),
                               "dev_out_lib": evaluation.get("dev_cv_out_lib")},  # prism_khongct_2d (B22) only has dev_cv_ngoai
                "notes": notes, "timings": timings}
