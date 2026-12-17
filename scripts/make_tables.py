"""Tables of the article from the per-compound ranks on MARINA-Bench (205 compounds):
  Table 1    top-1 / top-10 accuracy (R@1 / R@10) by input, with exact McNemar tests of top-1 accuracy against MARINA
             (formula-free MARINA without the formula, MARINA+F with the formula)
  NP-MRD     the same with the NP-MRD index and with the supplemented NP-MRD index (sensitivity analysis)
  Table 3    top-1 accuracy stratified by the presence of the correct structure in the candidate sources
  ChefNMR2   comparison with ChefNMR2 (¹³C + formula)
  Table S15  95% bootstrap confidence intervals (resampling of compounds, percentile method)

Inputs (either or both):
  --ranks FILE    per-compound ranks in the format of Table S3 of the ESI (TableS3_per_compound_ranks.csv, also in the Zenodo data
                  record): NPMRD_id, source_group, MANGROVE_<input>_<variant>, ChefNMR2_C13_formula and MARINA_* columns
  --results FILE  JSON lines written by run_benchmark.py; give --bench (MARINA-Bench data.json) for the MARINA ranks and
                  --groups (a CSV with NPMRD_id and source_group, e.g. Table S3) for the stratification. Results replace the
                  matching columns of --ranks.
An empty rank means that the correct structure was not retrieved (MANGROVE: not among the 50 reranked candidates; ChefNMR2: not
in its top 10) and counts as a miss. Compounds without a result for a column are left out of the statistics of that column (the
number of compounds is then shown).

  python scripts/make_tables.py --ranks TableS3_per_compound_ranks.csv --out tables.md
  python scripts/make_tables.py --results results/marina.jsonl results/marina_npmrd.jsonl --bench data.json
      --groups TableS3_per_compound_ranks.csv --out tables.md --write-ranks per_compound_ranks.csv   (one line)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

# config of run_benchmark.py, column stem of Table S3, label, MARINA column, (input, model) keys of MARINA-Bench data.json
CONFIGS = [("13c", "C13", "¹³C", "MARINA_C13", ("c13", "marina")),
           ("13c_formula", "C13_formula", "¹³C + formula", "MARINA_F_C13", ("c13", "marina_f")),
           ("13c_hsqc", "C13_HSQC", "¹³C + HSQC", "MARINA_HSQC_C13", ("hsqc_c13", "marina")),
           ("13c_hsqc_formula", "C13_HSQC_formula", "¹³C + HSQC + formula", "MARINA_F_HSQC_C13", ("hsqc_c13", "marina_f")),
           ("13c_1h", "C13_H1", "¹³C + ¹H", "MARINA_1D", ("1d", "marina")),
           ("13c_1h_formula", "C13_H1_formula", "¹³C + ¹H + formula", "MARINA_F_1D", ("1d", "marina_f"))]
VARIANTS = ["default", "NPMRD", "NPMRD_supplemented"]
CHEFNMR2 = "ChefNMR2_C13_formula"
STEM = {c[0]: c[1] for c in CONFIGS}


def mangrove_col(config_or_stem, variant="default"):
    return f"MANGROVE_{STEM.get(config_or_stem, config_or_stem)}_{variant}"


def table_s3_columns():
    cols = [mangrove_col(c[1], v) for c in CONFIGS for v in VARIANTS[:2]]
    cols += [mangrove_col(c[1], VARIANTS[2]) for c in CONFIGS[:4]]
    return ["NPMRD_id", "source_group"] + cols + [CHEFNMR2] + [c[3] for c in CONFIGS]


class RankTable:
    """ids: compound order; groups: npid -> source group; cols: column -> {npid: rank or None} (missing npid = not evaluated)."""

    def __init__(self):
        self.ids, self.groups, self.cols = [], {}, {}

    def add_id(self, npid):
        if npid not in self.groups:
            self.ids.append(npid); self.groups[npid] = ""

    def has(self, col):
        return bool(self.cols.get(col))

    def ranks(self, col):
        return self.cols.get(col, {})


def _rank(v):
    v = (v or "").strip()
    return int(float(v)) if v and v.lower() not in ("none", "null", "nan") else None


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        sample = f.read(4096); f.seek(0)
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
        return list(csv.DictReader(f, delimiter=delim))


def load_table(ranks=None, results=None, bench=None, groups=None):
    """Merge the inputs into one RankTable; also returns the MARINA-Bench compounds (dict npid -> entry) when --bench is given."""
    T = RankTable(); compounds = {}
    if bench:
        for c in json.load(open(bench, encoding="utf-8"))["compounds"]:
            T.add_id(c["npid"]); compounds[c["npid"]] = c
            for _, _, _, col, (inp, model) in CONFIGS:
                try:
                    T.cols.setdefault(col, {})[c["npid"]] = c["results"][inp][model]["rank"]
                except (KeyError, TypeError):
                    pass
    if ranks:
        for r in read_csv(ranks):
            npid = r["NPMRD_id"]; T.add_id(npid)
            if r.get("source_group"):
                T.groups[npid] = r["source_group"]
            for k, v in r.items():
                if k not in ("NPMRD_id", "source_group") and k is not None:
                    T.cols.setdefault(k, {})[npid] = _rank(v)
    from_results = {}
    for path in results or []:
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("config") not in STEM:
                continue
            T.add_id(r["npid"])
            col = mangrove_col(r["config"], r.get("variant", "default"))
            from_results.setdefault(col, {})[r["npid"]] = r.get("rank")  # a later record (rerun) replaces an earlier one
    T.cols.update(from_results)
    if groups:
        for r in read_csv(groups):
            if r.get("NPMRD_id") in T.groups and r.get("source_group"):
                T.groups[r["NPMRD_id"]] = r["source_group"]
    T.cols = {k: v for k, v in T.cols.items() if v}
    return T, compounds


def hit(rank, k):
    return rank is not None and rank <= k


def acc(T, col, k, ids=None):
    """(R@k in %, number of evaluated compounds)."""
    r = T.ranks(col)
    ids = [c for c in (ids if ids is not None else T.ids) if c in r]
    return (100.0 * np.mean([hit(r[c], k) for c in ids]) if ids else float("nan")), len(ids)


def mcnemar(T, col_a, col_b, ids=None):
    """Exact McNemar test of top-1 accuracy: (b, c, p) with b = a right and b wrong, c = the reverse."""
    a, b = T.ranks(col_a), T.ranks(col_b)
    ids = [c for c in (ids if ids is not None else T.ids) if c in a and c in b]
    x = sum(1 for c in ids if a[c] == 1 and b[c] != 1); y = sum(1 for c in ids if b[c] == 1 and a[c] != 1)
    return x, y, (binomtest(x, x + y, 0.5).pvalue if x + y else 1.0)


def fmt_acc(T, col, ids=None):
    if not T.has(col):
        return "–"
    r1, n = acc(T, col, 1, ids); r10, _ = acc(T, col, 10, ids)
    full = len(ids if ids is not None else T.ids)
    return f"{r1:.1f} / {r10:.1f}" + (f" (n = {n})" if n < full else "")


def fmt_mcn(T, a, b, ids=None):
    if not (T.has(a) and T.has(b)):
        return "–"
    x, y, p = mcnemar(T, a, b, ids)
    return f"{x}/{y}, {p:.2g}"


class Bootstrap:
    """Percentile bootstrap over compounds; the resampling matrix depends only on (n, draws, seed), as in the article."""

    def __init__(self, draws=10000, seed=1):
        self.draws, self.seed, self.cache = draws, seed, {}

    def idx(self, n):
        if n not in self.cache:
            self.cache[n] = np.random.default_rng(self.seed).integers(0, n, size=(self.draws, n))
        return self.cache[n]

    def ci(self, v):
        m = v[self.idx(len(v))].mean(1) * 100
        return 100 * v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

    def diff(self, va, vb):
        d = (va - vb)[self.idx(len(va))].mean(1) * 100
        return 100 * (va - vb).mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def vec(T, col, k, ids):
    r = T.ranks(col)
    return np.array([1.0 if hit(r.get(c), k) else 0.0 for c in ids])


def common(T, cols, ids=None):
    return [c for c in (ids if ids is not None else T.ids) if all(c in T.ranks(col) for col in cols)]


def fci(t):
    return f"{t[0]:.1f} ({t[1]:.1f}–{t[2]:.1f})"


def fdiff(t):
    return f"{t[0]:+.1f} ({t[1]:+.1f} to {t[2]:+.1f})".replace("-", "−")


def make_tables(T, draws=10000, seed=1):
    L = []
    p = L.append
    groups = {g: [c for c in T.ids if T.groups.get(c) == g] for g in ("present", "absent", "PubChem_only")}
    configs = [c for c in CONFIGS if T.has(mangrove_col(c[0]))]
    p(f"# MANGROVE on MARINA-Bench ({len(T.ids)} compounds)")
    p("")
    if any(groups.values()):
        p("Source groups: " + ", ".join(f"{g} {len(v)}" for g, v in groups.items()) + ".")
        p("")
    p("## Table 1. Top-1 / top-10 accuracy (%)")
    p("")
    p("| Input | MANGROVE | MANGROVE + NP-MRD index | MARINA / MARINA+F | McNemar top-1, MANGROVE vs MARINA (b/c, p) "
      "| McNemar top-1, + NP-MRD vs MARINA (b/c, p) |")
    p("|---|---|---|---|---|---|")
    for cfg, stem, label, mcol, _ in configs:
        a, b = mangrove_col(stem), mangrove_col(stem, "NPMRD")
        p(f"| {label} | {fmt_acc(T, a)} | {fmt_acc(T, b)} | {fmt_acc(T, mcol)} | {fmt_mcn(T, a, mcol)} | {fmt_mcn(T, b, mcol)} |")
    sup = [c for c in CONFIGS if T.has(mangrove_col(c[1], "NPMRD_supplemented"))]
    if sup:
        p("")
        p("## Supplemented NP-MRD index (sensitivity analysis): top-1 / top-10 accuracy (%)")
        p("")
        p("| Input | MANGROVE + supplemented NP-MRD index | McNemar top-1 vs MARINA (b/c, p) |")
        p("|---|---|---|")
        for cfg, stem, label, mcol, _ in sup:
            a = mangrove_col(stem, "NPMRD_supplemented")
            p(f"| {label} | {fmt_acc(T, a)} | {fmt_mcn(T, a, mcol)} |")
    if groups["present"] or groups["absent"]:
        p("")
        p("## Table 3. Top-1 accuracy (%) by presence of the correct structure in the candidate sources, MANGROVE / MARINA")
        p("")
        p(f"| Input | Present (n = {len(groups['present'])}) | Absent (n = {len(groups['absent'])}) |")
        p("|---|---|---|")
        for cfg, stem, label, mcol, _ in configs[:4]:
            a = mangrove_col(stem)
            p(f"| {label} | {acc(T, a, 1, groups['present'])[0]:.1f} / {acc(T, mcol, 1, groups['present'])[0]:.1f} | "
              f"{acc(T, a, 1, groups['absent'])[0]:.1f} / {acc(T, mcol, 1, groups['absent'])[0]:.1f} |")
        g3 = groups["PubChem_only"]; a = T.ranks(mangrove_col("13c_formula"))
        if g3 and a:
            p("")
            p(f"Compounds present only in the full PubChem database: {len(g3)}; MANGROVE (¹³C + formula) ranked the correct "
              f"structure first for {sum(1 for c in g3 if a.get(c) == 1)}.")
    if T.has(CHEFNMR2) and T.has(mangrove_col("13c_formula")):
        p("")
        p("## Comparison with ChefNMR2 (¹³C + formula)")
        p("")
        for variant, name in (("default", "MANGROVE"), ("NPMRD", "MANGROVE + NP-MRD index")):
            col = mangrove_col("13c_formula", variant)
            if not T.has(col):
                continue
            x, y, pv = mcnemar(T, col, CHEFNMR2)
            line = (f"- {name}: top-1 {acc(T, col, 1)[0]:.1f} vs ChefNMR2 {acc(T, CHEFNMR2, 1)[0]:.1f}; "
                    f"McNemar {x}/{y}, p {pv:.2g}")
            if groups["absent"]:
                line += f"; absent group: {acc(T, col, 1, groups['absent'])[0]:.1f} vs {acc(T, CHEFNMR2, 1, groups['absent'])[0]:.1f}"
            p(line)
        a, c2 = T.ranks(mangrove_col("13c_formula")), T.ranks(CHEFNMR2)
        ids = [c for c in T.ids if c in a and c in c2]
        p(f"- Ranked first by at least one of MANGROVE and ChefNMR2: {sum(1 for c in ids if a[c] == 1 or c2[c] == 1)}/{len(ids)}.")

    if draws > 0 and configs:
        B = Bootstrap(draws, seed)
        p("")
        p(f"## Table S15. Accuracy (%) with 95% bootstrap confidence intervals ({draws:,} resamples of the compounds, seed {seed})")
        p("")
        p("| Input | MANGROVE R@1 | MANGROVE R@10 | + NP-MRD index R@1 | MARINA / MARINA+F R@1 | Difference, MANGROVE − MARINA (points) |")
        p("|---|---|---|---|---|---|")
        for cfg, stem, label, mcol, _ in configs:
            a, b = mangrove_col(stem), mangrove_col(stem, "NPMRD")
            ids = common(T, [a] + ([mcol] if T.has(mcol) else []))
            va = vec(T, a, 1, ids)
            cells = [fci(B.ci(va)), fci(B.ci(vec(T, a, 10, ids)))]
            cells.append(fci(B.ci(vec(T, b, 1, common(T, [b])))) if T.has(b) else "–")
            if T.has(mcol):
                vm = vec(T, mcol, 1, ids)
                cells += [fci(B.ci(vm)), fdiff(B.diff(va, vm))]
            else:
                cells += ["–", "–"]
            p(f"| {label} | " + " | ".join(cells) + " |")
        a = mangrove_col("13c_formula")
        if T.has(CHEFNMR2) and T.has(a):
            ids = common(T, [a, CHEFNMR2])
            vc, va = vec(T, CHEFNMR2, 1, ids), vec(T, a, 1, ids)
            p("")
            p(f"ChefNMR2, ¹³C + formula: R@1 {fci(B.ci(vc))}, R@10 {fci(B.ci(vec(T, CHEFNMR2, 10, ids)))}; "
              f"MANGROVE − ChefNMR2: {fdiff(B.diff(va, vc))} points.")
        if groups["present"] and groups["absent"]:
            p("")
            p("Top-1 accuracy (%) by source group with 95% bootstrap confidence intervals:")
            p("")
            p("| Input | MANGROVE, present | MARINA, present | MANGROVE, absent | MARINA, absent |")
            p("|---|---|---|---|---|")
            for cfg, stem, label, mcol, _ in configs[:4]:
                a = mangrove_col(stem)
                cells = []
                for g in ("present", "absent"):
                    for col in (a, mcol):
                        ids = common(T, [col], groups[g])
                        cells.append(fci(B.ci(vec(T, col, 1, ids))) if ids else "–")
                p(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    return "\n".join(L) + "\n"


def write_ranks(T, path):
    cols = table_s3_columns()
    cols += [c for c in T.cols if c not in cols]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for c in T.ids:
            row = [c, T.groups.get(c, "")]
            for col in cols[2:]:
                v = T.ranks(col).get(c)
                row.append("" if v is None else v)
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranks", help="per-compound rank table (format of Table S3)")
    ap.add_argument("--results", nargs="+", help="JSON lines files of run_benchmark.py")
    ap.add_argument("--bench", help="MARINA-Bench data.json (MARINA ranks)")
    ap.add_argument("--groups", help="CSV with NPMRD_id and source_group columns")
    ap.add_argument("--bootstrap", type=int, default=10000, help="bootstrap resamples (0: no confidence intervals; default: %(default)s)")
    ap.add_argument("--seed", type=int, default=1, help="seed of the bootstrap resampling, as in the article (default: %(default)s)")
    ap.add_argument("--out", help="write the tables (Markdown) to this file")
    ap.add_argument("--write-ranks", help="write the merged per-compound ranks (Table S3 format) to this CSV file")
    args = ap.parse_args()
    if not (args.ranks or args.results):
        ap.error("give --ranks and/or --results")
    T, _ = load_table(args.ranks, args.results, args.bench, args.groups)
    text = make_tables(T, args.bootstrap, args.seed)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    if args.write_ranks:
        write_ranks(T, args.write_ranks)


if __name__ == "__main__":
    main()
