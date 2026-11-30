"""Figures of the article (PNG, 600 dpi) and the plotted values (figure_data.md in the output folder).

  Fig. 1   overview of MANGROVE (schematic; no input)
  Fig. 2   nmr_db training data and PRISM fine-tuning. Panels (a)-(c) need --nmrdb-summary, a JSON file with counts computed from
           nmr_db, which is not redistributed:
             {"groups": {"Flavonoids": n, ...},                              structures of the training set by structural group
              "coconut": {"In COCONUT": [n_articles, n_compilations_only],   distinct constitutions by presence in COCONUT and
                          "Absent from COCONUT": [n_articles, n_compilations_only]},   by type of source
              "decades": {"1960": n, ..., "n.d.": n},                        source publications by decade (n.d.: no year)
              "prism": [[label, top1_original, top1_fine_tuned], ...]}       optional; default: Tables 5 and S13 of the article
  Fig. 3   top-1 accuracy stratified by the presence of the correct structure in the candidate sources (per-compound ranks)
  Fig. 4   top-1 accuracy by number of heavy atoms, ¹³C + formula (per-compound ranks and --bench for the structures)
  Fig. 5   top-1 accuracy as candidate sources are added cumulatively (values of Table 4 of the article)
  Fig. 6   (a) top-1 accuracy by maximum Tanimoto similarity (Morgan, radius 2, 2,048 bits) to the nmr_db training set; needs
           --training-smiles (one SMILES per line; nmr_db is not redistributed) and --bench. (b) accuracy against ranking
           confidence (score difference between the first two candidates); needs --results from run_benchmark.py.
  Fig. 7   not produced here: the structures were drawn with ChemDraw from the benchmark SMILES (files not in the repository);
           the ranks shown in the figure are in Table S3 (NP0332810, NP0332842, NP0333442, NP0333163).
  Fig. S1  composition of the four structure sets; needs --sets, a CSV built from nmr_db (not redistributed) with the columns
           ik14, group, heavy_atoms, training, development, confirmation, benchmark (1 = member of the set).
The per-compound ranks are read as in make_tables.py (--ranks Table S3 and/or --results with --bench and --groups).
A figure whose inputs are missing is skipped with a message.

  python scripts/make_figures.py --ranks TableS3_per_compound_ranks.csv --bench data.json --out figures
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import StrMethodFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tables as MT  # noqa: E402

# GraphPad Prism palette
BLUE, RED, GREEN, PURPLE, ORANGE, BLACK, GREY = "#0534FF", "#FF2701", "#01C701", "#BD38E9", "#FF9301", "#010101", "#595959"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
                     "axes.linewidth": 0.8, "axes.edgecolor": BLACK, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                     "savefig.dpi": 600,
                     # mathtext in the text font; true superscripts and subscripts ($^{13}$C, δ$_{C}$); minus sign U+2212
                     "mathtext.default": "regular", "axes.unicode_minus": True})
INPUTS = [("13c", "$^{13}$C"), ("13c_formula", "$^{13}$C + formula"), ("13c_hsqc", "$^{13}$C + HSQC"),
          ("13c_hsqc_formula", "$^{13}$C + HSQC\n+ formula")]
MARINA = {c[0]: c[3] for c in MT.CONFIGS}
# Table 4 of the article: top-1 accuracy (%) as sources are added cumulatively, for the four inputs of INPUTS (sources without NP-MRD)
ABLATION = {"Library only": [7.3, 11.7, 7.8, 12.2], "+ PubChem lookup-table screening": [16.6, 34.1, 28.3, 42.0],
            "+ PubChem GNN screening": [29.8, 40.0, 36.6, 42.4], "+ PRISM (full system)": [33.7, 52.7, 38.5, 54.6]}
# Fig. 2d, Tables 5 and S13 of the article: top-1 accuracy (%) of PRISM with the original and the fine-tuned weights (¹³C + formula)
PRISM_TOP1 = [["nmr_db\nheld-out\n(1,023)", 1.9, 30.5], ["Published\n2025–2026\n(133)", 0.0, 24.1],
              ["MARINA-\nBench$^{a}$\n(205)", 0.5, 22.9], ["PRISM\ntest set\n(300)", 75.0, 60.7]]
GROUPS = ["Flavonoids", "Xanthones", "Stilbenes", "Lignans and neolignans", "Coumarins", "Other phenylpropanoids and phenolics",
          "Monoterpenoids", "Sesquiterpenoids", "Diterpenoids", "Sesterterpenoids", "Triterpenoids", "Steroids", "Meroterpenoids",
          "Alkaloids", "Peptides", "Polyketides", "Fatty acids and lipids", "Carbohydrates", "Not classified"]
THOUSANDS = StrMethodFormatter("{x:,.0f}")
SMALL = {"font.size": 7, "axes.edgecolor": "black"}  # style of the two-panel figures (Fig. 2, Fig. 6)


def clean_axes(ax, ymax=None):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if ymax is not None:
        ax.spines["left"].set_bounds(0, ymax)
    ax.grid(False)


def stars(pv):
    return "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""


def short(group):
    return group.replace("Other phenylpropanoids and phenolics", "Other phenylpropanoids/phenolics")


def top1(T, col, ids):
    return MT.acc(T, col, 1, ids)[0]


def fig1(out):
    fig, ax = plt.subplots(figsize=(7.2, 4.6)); ax.set_xlim(0, 104); ax.set_ylim(4, 66); ax.axis("off")

    def box(x, y, w, h, title, body, color, size=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=color, lw=1.4))
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=size + 0.6, fontweight="bold", color=BLACK)
        ax.text(x + w / 2, y + h - 5.4, body, ha="center", va="top", fontsize=size, color=BLACK, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=BLACK))

    box(1, 26, 14, 18, "Query", "$^{13}$C peak list\n± HSQC\n± $^{1}$H shifts\n± formula", BLACK)
    sources = [(50, 13, "lucy library", "495,894 structures\npredicted δ$_{C}$, histogram cosine\nHungarian match, top 50", BLUE),
               (35, 13, "PubChem index", "111.8 million compounds\ncount filter, two δ$_{C}$ screens\n20,000 per screen", GREEN),
               (21, 11, "PRISM (fine-tuned)", "50 beam + 1,024 samples\nformula filter", RED),
               (9, 9, "NP-MRD index (optional)", "284,456 structures", GREY)]
    for y, h, t, s, c in sources:
        box(21, y, 27, h, t, s, c, size=6.4)
        arrow(15.6, 35, 20.6, y + h / 2)
    box(55, 24, 22, 22, "Scoring", "merge by InChIKey-14\nGNN δ$_{C}$\n(+ δ$_{H}$ with HSQC)\nHungarian score s\ntop 50 by s", PURPLE, size=6.8)
    box(83, 24, 20, 22, "Learned ranking", "XGBoost\nrank:ndcg\n17 features\n+ 14 HSQC/HMBC\n+ 13 $^{1}$H", ORANGE, size=6.8)
    for y, h, *_ in sources:
        arrow(48.6, y + h / 2, 54.6, 35)
    arrow(77.6, 35, 82.6, 35)
    ax.text(93, 17.0, "ranked structures", ha="center", fontsize=7.2, color=BLACK)
    arrow(93, 23.5, 93, 19.5)
    fig.savefig(out / "fig1_overview.png", bbox_inches="tight"); plt.close(fig)


def fig2(out, summary_path, L):
    S = json.load(open(summary_path, encoding="utf-8"))
    groups = sorted(S["groups"].items(), key=lambda x: (x[1], x[0]))  # by count, ties by name
    coconut = [(k, int(v[0]), int(v[1])) for k, v in S["coconut"].items()]
    # decades "1960", "1970", ... in order, then other keys (e.g. "n.d." for sources without a year) in grey
    decades = ([(f"{k}s", int(v)) for k, v in sorted(S["decades"].items(), key=lambda x: x[0]) if k.isdigit()]
               + [(k, int(v)) for k, v in S["decades"].items() if not k.isdigit()])
    prism = S.get("prism") or PRISM_TOP1
    L += ["## Fig. 2", "", "(a) training structures by group: " + "; ".join(f"{a} {b}" for a, b in groups[::-1]),
          "(b) constitutions (research articles / reference compilations only): " + "; ".join(f"{a} {b} / {c}" for a, b, c in coconut),
          "(c) sources by decade: " + "; ".join(f"{a} {b}" for a, b in decades) + f"; total {sum(b for _, b in decades)}",
          "(d) PRISM top-1 (original / fine-tuned): " + "; ".join(f"{a.replace(chr(10), ' ')} {b} / {c}" for a, b, c in prism), ""]
    with plt.rc_context(SMALL):
        fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), gridspec_kw={"width_ratios": [1.15, 1], "hspace": 0.45, "wspace": 0.55})
        ax = axs[0, 0]
        ax.barh(range(len(groups)), [b for _, b in groups], color=BLUE, height=0.7)
        for i, (_, b) in enumerate(groups):
            ax.text(b + 60, i, f"{b:,}", va="center", fontsize=5.8)
        ax.set_yticks(range(len(groups))); ax.set_yticklabels([short(a) for a, _ in groups], fontsize=5.8)
        ax.set_xlabel("Training structures"); ax.set_xlim(0, max(b for _, b in groups) * 1.18); clean_axes(ax)
        ax.xaxis.set_major_formatter(THOUSANDS)
        ax.set_title("(a) nmr_db training set by structural group", fontsize=7.5, fontweight="bold", loc="left")

        ax = axs[0, 1]
        for i, (_, b, c) in enumerate(coconut):
            ax.bar(i, b, color=BLUE, width=0.6, label="Research articles" if i == 0 else None)
            ax.bar(i, c, bottom=b, color=GREY, width=0.6, label="Reference compilations only" if i == 0 else None)
            ax.text(i, b / 2, f"{b:,}", ha="center", va="center", fontsize=5.8, color="white")
            ax.text(i, b + c / 2, f"{c:,}", ha="center", va="center", fontsize=5.8, color="white")
            ax.text(i, b + c + 300, f"{b + c:,}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(range(len(coconut))); ax.set_xticklabels([a for a, _, _ in coconut], fontsize=6)
        ax.set_ylabel("Distinct constitutions"); ax.set_ylim(0, max(b + c for _, b, c in coconut) * 1.2); clean_axes(ax)
        ax.yaxis.set_major_formatter(THOUSANDS)
        ax.legend(frameon=False, fontsize=6, loc="upper right")
        ax.set_title("(b) nmr_db constitutions and COCONUT", fontsize=7.5, fontweight="bold", loc="left")

        ax = axs[1, 0]
        ax.bar(range(len(decades)), [b for _, b in decades], color=[BLACK if a[:4].isdigit() else GREY for a, _ in decades], width=0.65)
        for i, (_, b) in enumerate(decades):
            ax.text(i, b + 12, f"{b:,}", ha="center", va="bottom", fontsize=5.8)
        ax.set_xticks(range(len(decades))); ax.set_xticklabels([a for a, _ in decades], fontsize=6)
        ax.set_ylabel("Source publications"); ax.set_ylim(0, max(b for _, b in decades) * 1.15); clean_axes(ax)
        ax.yaxis.set_major_formatter(THOUSANDS)
        ax.set_title("(c) Sources of nmr_db by decade", fontsize=7.5, fontweight="bold", loc="left")

        ax = axs[1, 1]; w = 0.36
        for i, (_, g, f) in enumerate(prism):
            ax.bar(i - w / 2, g, w, color=GREY, label="Original weights" if i == 0 else None)
            ax.bar(i + w / 2, f, w, color=BLUE, label="Fine-tuned" if i == 0 else None)
            ax.text(i - w / 2, g + 1.5, f"{g:.1f}", ha="center", va="bottom", fontsize=5.8)
            ax.text(i + w / 2, f + 1.5, f"{f:.1f}", ha="center", va="bottom", fontsize=5.8)
        ax.set_xticks(range(len(prism))); ax.set_xticklabels([a for a, _, _ in prism], fontsize=5.6)
        ax.set_ylabel("Top-1 accuracy (%)"); ax.set_ylim(0, 90); clean_axes(ax)
        ax.legend(frameon=False, fontsize=6, loc="upper left")
        ax.set_title("(d) PRISM with original and fine-tuned weights", fontsize=7.5, fontweight="bold", loc="left")
        fig.savefig(out / "fig2_training_data_prism.png", bbox_inches="tight", facecolor="white"); plt.close(fig)


def fig3(out, T, L):
    G = {g: [c for c in T.ids if T.groups.get(c) == g] for g in ("present", "absent")}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    L += ["## Fig. 3: top-1 accuracy (%) by source group; McNemar test against MARINA (MARINA+F with the formula)", ""]
    for ax, (g, title) in zip(axs, (("present", f"Present in a source (n = {len(G['present'])})"),
                                    ("absent", f"Absent from all sources (n = {len(G['absent'])})"))):
        ids = G[g]; xs = np.arange(len(INPUTS)); w = 0.26
        for j, (label, color, variant) in enumerate((("MARINA / MARINA+F", BLACK, None), ("MANGROVE", BLUE, "default"),
                                                     ("MANGROVE + NP-MRD index", GREEN, "NPMRD"))):
            vals, marks = [], []
            for cfg, _ in INPUTS:
                col = MARINA[cfg] if variant is None else MT.mangrove_col(cfg, variant)
                v = top1(T, col, ids) if T.has(col) else 0.0
                vals.append(v)
                if variant is not None and T.has(col) and T.has(MARINA[cfg]):
                    x, y, pv = MT.mcnemar(T, col, MARINA[cfg], ids); marks.append(stars(pv))
                    L.append(f"- {title}, {cfg}, {label}: {v:.1f} (MARINA {top1(T, MARINA[cfg], ids):.1f}; {x}/{y}, p {pv:.2g})")
                else:
                    marks.append("")
            bars = ax.bar(xs + (j - 1) * w, vals, w, color=color, label=label)
            for b_, v, s in zip(bars, vals, marks):
                ax.text(b_.get_x() + w / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
                if s:
                    ax.text(b_.get_x() + w / 2, v + 7.5, s, ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(xs); ax.set_xticklabels([c[1] for c in INPUTS], fontsize=7)
        ax.set_title(title, fontsize=8.5, fontweight="bold"); clean_axes(ax, 100); ax.set_ylim(0, 112)
    axs[0].set_ylabel("Top-1 accuracy (%)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, -0.01, "*, **, ***: p < 0.05, 0.01, 0.001 for the difference from MARINA (MARINA+F with formula), exact McNemar test, "
             "no correction for multiple comparisons.", ha="center", fontsize=6.5)
    fig.savefig(out / "fig3_stratified_accuracy.png", bbox_inches="tight"); plt.close(fig)
    L.append("")


def heavy_atoms(compounds):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = {}
    for k, c in compounds.items():
        m = Chem.MolFromSmiles(c["smiles"])
        if m is not None:
            out[k] = m.GetNumHeavyAtoms()
    return out


def fig4(out, T, compounds, L):
    na = heavy_atoms(compounds)
    bins = [(0, 20, "≤ 19"), (20, 26, "20–25"), (26, 31, "26–30"), (31, 36, "31–35"), (36, 46, "36–45"), (46, 999, "≥ 46")]
    series = [("MANGROVE + NP-MRD index", GREEN, MT.mangrove_col("13c_formula", "NPMRD")),
              ("MANGROVE", BLUE, MT.mangrove_col("13c_formula")), ("MARINA+F", BLACK, MARINA["13c_formula"]),
              ("ChefNMR2", RED, MT.CHEFNMR2)]
    series = [s for s in series if T.has(s[2])]
    fig, ax = plt.subplots(figsize=(4.6, 2.9)); xs = np.arange(len(bins))
    L += ["## Fig. 4 / Table S7: top-1 accuracy (%) by number of heavy atoms, ¹³C + formula", "",
          "| Heavy atoms | n | " + " | ".join(s[0] for s in series) + " |", "|---" * (len(series) + 2) + "|"]
    tab = {s[0]: [] for s in series}; ns = []
    for lo, hi, lab in bins:
        ids = [c for c in T.ids if c in na and lo <= na[c] < hi]; ns.append(len(ids))
        for s in series:
            tab[s[0]].append(top1(T, s[2], ids))
        L.append(f"| {lab} | {len(ids)} | " + " | ".join(f"{tab[s[0]][-1]:.1f}" for s in series) + " |")
    for name, color, _ in series:
        ax.plot(xs, tab[name], "-o", color=color, lw=1.4, ms=4)
        ax.text(xs[-1] + 0.12, tab[name][-1], name, color=color, fontsize=6.8, va="center")
    ax.set_xticks(xs); ax.set_xticklabels([f"{b[2]}\n(n = {n})" for b, n in zip(bins, ns)], fontsize=6.8)
    ax.set_xlabel("Heavy atoms"); ax.set_ylabel("Top-1 accuracy (%)"); clean_axes(ax, 100); ax.set_ylim(0, 105)
    ax.set_xlim(-0.3, len(bins) + 1.6)
    fig.tight_layout(); fig.savefig(out / "fig4_heavy_atoms.png", bbox_inches="tight"); plt.close(fig)
    L.append("")


def fig5(out, L):
    fig, ax = plt.subplots(figsize=(7.0, 2.8)); xs = np.arange(len(INPUTS)); w = 0.2
    L += ["## Fig. 5 (Table 4): top-1 accuracy (%) with sources added cumulatively", ""]
    for j, ((label, vals), color) in enumerate(zip(ABLATION.items(), (GREY, ORANGE, GREEN, BLUE))):
        bars = ax.bar(xs + (j - 1.5) * w, vals, w, color=color, label=label)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + w / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
        L.append(f"- {label}: " + ", ".join(f"{v:.1f}" for v in vals))
    ax.set_xticks(xs); ax.set_xticklabels([c[1].replace("\n", " ") for c in INPUTS], fontsize=7.5)
    ax.set_ylabel("Top-1 accuracy (%)"); clean_axes(ax, 60); ax.set_ylim(0, 66)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "fig5_source_ablation.png", bbox_inches="tight"); plt.close(fig)
    L.append("")


def confidence_curve(records, config, n_total):
    """Compounds ordered by the score difference between the first two candidates (largest first): (coverage %, accuracy %)."""
    rows = []
    for r in records:
        if r.get("config") != config or r.get("variant", "default") != "default" or not r.get("top_scores"):
            continue
        s = r["top_scores"]
        rows.append((float(s[0] - s[1]) if len(s) > 1 else 10.0, r.get("rank") == 1))
    rows.sort(key=lambda x: -x[0])
    acc = np.cumsum([x[1] for x in rows]) / np.arange(1, len(rows) + 1) * 100
    return np.arange(1, len(rows) + 1) / n_total * 100, acc, rows


def fig6(out, T, compounds, training_smiles, records, L):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fp(s):
        m = Chem.MolFromSmiles(s) if s else None
        return gen.GetFingerprint(m) if m is not None else None

    train = [fp(line.split()[0]) for line in open(training_smiles, encoding="utf-8") if line.strip()]
    train = [x for x in train if x is not None]
    sim = {}
    for k, c in compounds.items():
        f = fp(c["smiles"])
        if f is not None:
            sim[k] = max(DataStructs.BulkTanimotoSimilarity(f, train))
    bins = [(0, 0.4, "< 0.4"), (0.4, 0.6, "0.4–0.6"), (0.6, 1.01, "≥ 0.6")]
    cols = [("MARINA+F", BLACK, MARINA["13c_formula"]), ("MANGROVE", BLUE, MT.mangrove_col("13c_formula")),
            ("MANGROVE + NP-MRD", GREEN, MT.mangrove_col("13c_formula", "NPMRD"))]
    cols = [c for c in cols if T.has(c[2])]
    A = []
    L += [f"## Fig. 6a: maximum Tanimoto similarity to {len(train):,} training structures; median {np.median(list(sim.values())):.2f}", "",
          "| Bin | n | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for lo, hi, name in bins:
        ids = [k for k in T.ids if k in sim and lo <= sim[k] < hi]
        vals = [top1(T, c[2], ids) for c in cols]
        A.append((name, len(ids), vals)); L.append(f"| {name} | {len(ids)} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
    curves = {}
    for cfg in ("13c_formula", "13c_hsqc_formula"):
        cov, acc, rows = confidence_curve(records, cfg, len(T.ids))
        if not len(rows):
            continue
        curves[cfg] = (cov, acc)
        L += ["", f"## Fig. 6b, {cfg}: {len(rows)} compounds with candidates; top-1 over {len(T.ids)} = "
              f"{100 * sum(x[1] for x in rows) / len(T.ids):.1f}"]
        for pc in (10, 25, 50, 75):
            k = int(round(pc / 100 * len(T.ids)))
            if 0 < k <= len(rows):
                L.append(f"- {pc}% most confident ({k} compounds): accuracy {acc[k - 1]:.1f}%, score-difference threshold {rows[k - 1][0]:.3f}")
    with plt.rc_context(SMALL):
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.35})
        ax = axs[0]; w = 0.27
        for i, (name, n, vals) in enumerate(A):
            for j, ((label, color, _), v) in enumerate(zip(cols, vals)):
                ax.bar(i + (j - 1) * w, v, w, color=color, label=label if i == 0 else None)
                ax.text(i + (j - 1) * w, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=5.6)
        ax.set_xticks(range(len(A))); ax.set_xticklabels([f"{t}\n(n = {n})" for t, n, _ in A], fontsize=6)
        ax.set_xlabel("Maximum Tanimoto similarity to the nmr_db training set"); ax.set_ylabel("Top-1 accuracy (%)")
        ax.set_ylim(0, 108); clean_axes(ax)
        ax.legend(frameon=False, fontsize=6, loc="upper left", ncol=1)
        ax.set_title("(a) Accuracy by similarity to the training data", fontsize=7.5, fontweight="bold", loc="left")
        ax = axs[1]
        for cfg, color, label in (("13c_formula", BLUE, "$^{13}$C + formula"), ("13c_hsqc_formula", RED, "$^{13}$C + HSQC + formula")):
            if cfg in curves:
                cov, acc = curves[cfg]
                ax.plot(cov[9:], acc[9:], "-", color=color, lw=1.5, label=label)  # curves start at 10 compounds
        ax.set_xlabel("Compounds answered, ordered by ranking confidence (%)"); ax.set_ylabel("Top-1 accuracy among answered (%)")
        ax.set_xlim(0, 100); ax.set_ylim(0, 105); clean_axes(ax)
        ax.legend(frameon=False, fontsize=6, loc="lower left")
        ax.set_title("(b) Accuracy as a function of ranking confidence", fontsize=7.5, fontweight="bold", loc="left")
        fig.savefig(out / "fig6_similarity_confidence.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    L.append("")


def fig_s1(out, sets_path, L):
    rows = list(csv.DictReader(open(sets_path, encoding="utf-8")))
    sets = [("training", "nmr_db\ntraining"), ("development", "Development"), ("confirmation", "Confirmation"),
            ("benchmark", "MARINA-\nBench")]
    M = np.zeros((len(GROUPS), len(sets)))
    for j, (k, _) in enumerate(sets):
        members = [r for r in rows if r[k] == "1"]
        ct = Counter(r["group"] if r["group"] in GROUPS else "Not classified" for r in members)
        for i, g in enumerate(GROUPS):
            M[i, j] = 100 * ct.get(g, 0) / max(len(members), 1)
    names = [t[1].replace("-\n", "-").replace("\n", " ") for t in sets]
    L += ["## Fig. S1a: structural group (% of unique structures)", "", "| Group | " + " | ".join(names) + " |", "|---" * 5 + "|"]
    L += [f"| {g} | " + " | ".join(f"{M[i, j]:.1f}" for j in range(len(sets))) + " |" for i, g in enumerate(GROUPS)]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    axs[0].imshow(M, cmap=LinearSegmentedColormap.from_list("white_blue", ["#FFFFFF", BLUE]), vmin=0, vmax=22, aspect="auto")
    for i in range(len(GROUPS)):
        for j in range(len(sets)):
            axs[0].text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.3, color="white" if M[i, j] > 13 else BLACK)
    axs[0].set_xticks(range(len(sets))); axs[0].set_xticklabels([t[1] for t in sets], fontsize=6.8)
    axs[0].set_yticks(range(len(GROUPS))); axs[0].set_yticklabels([short(g) for g in GROUPS], fontsize=6.5)
    axs[0].set_title("(a) Structural group (% of structures)", fontsize=8, fontweight="bold")
    for s in axs[0].spines.values():
        s.set_visible(False)
    for (k, name), color in zip(sets, (BLACK, BLUE, GREEN, RED)):
        na = np.sort([int(r["heavy_atoms"]) for r in rows if r[k] == "1"])
        axs[1].plot(na, np.arange(1, len(na) + 1) / len(na), "-", color=color, lw=1.4, label=name.replace("-\n", "-").replace("\n", " "))
    axs[1].set_xlim(0, 100); axs[1].set_xlabel("Heavy atoms"); axs[1].set_ylabel("Cumulative fraction")
    clean_axes(axs[1], 1.0); axs[1].set_ylim(0, 1.05); axs[1].legend(frameon=False, fontsize=6.8, loc="lower right")
    axs[1].set_title("(b) Molecular size", fontsize=8, fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "figS1_structure_sets.png", bbox_inches="tight"); plt.close(fig)
    L.append("")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranks", help="per-compound rank table (format of Table S3)")
    ap.add_argument("--results", nargs="+", help="JSON lines files of run_benchmark.py")
    ap.add_argument("--bench", help="MARINA-Bench data.json")
    ap.add_argument("--groups", help="CSV with NPMRD_id and source_group columns")
    ap.add_argument("--nmrdb-summary", help="JSON with nmr_db counts for Fig. 2a-c")
    ap.add_argument("--training-smiles", help="SMILES of the nmr_db training set, one per line (Fig. 6a)")
    ap.add_argument("--sets", help="CSV describing the four structure sets (Fig. S1)")
    ap.add_argument("--figures", default="1,2,3,4,5,6,S1", help="figures to draw (default: all)")
    ap.add_argument("--out", default="figures", help="output folder (default: %(default)s)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    want = {x.strip().upper() for x in args.figures.split(",")}
    T, compounds = (MT.load_table(args.ranks, args.results, args.bench, args.groups) if (args.ranks or args.results)
                    else (None, {}))
    records = []
    for path in args.results or []:
        records += [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    L = ["# Values plotted in the figures", ""]
    made, skipped = [], []

    def run(name, needs, fn):
        if name not in want:
            return
        missing = [n for n, ok in needs if not ok]
        if missing:
            skipped.append(f"Fig. {name}: needs {', '.join(missing)}"); return
        fn(); made.append(f"Fig. {name}")

    run("1", [], lambda: fig1(out))
    run("2", [("--nmrdb-summary", args.nmrdb_summary)], lambda: fig2(out, args.nmrdb_summary, L))
    run("3", [("per-compound ranks", T), ("source groups", T and any(T.groups.values()))], lambda: fig3(out, T, L))
    run("4", [("per-compound ranks", T), ("--bench", compounds)], lambda: fig4(out, T, compounds, L))
    run("5", [], lambda: fig5(out, L))
    run("6", [("per-compound ranks", T), ("--bench", compounds), ("--training-smiles", args.training_smiles),
              ("--results with top_scores", any(r.get("top_scores") for r in records))],
        lambda: fig6(out, T, compounds, args.training_smiles, records, L))
    if "7" in want:
        skipped.append("Fig. 7: structures drawn with ChemDraw (not in the repository); ranks in Table S3")
    run("S1", [("--sets", args.sets)], lambda: fig_s1(out, args.sets, L))
    (out / "figure_data.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("written:", ", ".join(made) or "none", f"-> {out}")
    for s in skipped:
        print("skipped", s)


if __name__ == "__main__":
    main()
