"""Run MANGROVE on one compound with a known structure and print the rank of the reference structure.

  python scripts/run_compound.py compound.json [--formula] [--no-2d] [--fast] [--solvent CD3OD]

compound.json: {"id": ..., "smiles": ..., "smiles_2d": ..., "ik14": first InChIKey block of the reference structure,
"c13": [δC, ...], "hsqc": [[δC, δH], ...], "hmbc": [[δC, δH], ...]} (see README.md, Quick start).
The options of the run are printed at the start. The number of worker processes is read from the environment variable
MANGROVE_JOBS (default 8).
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mangrove import config as CFG  # noqa: E402
from mangrove import scoring as SC  # noqa: E402
from mangrove.pipeline import StructureProposer  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python scripts/run_compound.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("compound", metavar="compound.json", help="JSON file describing the compound (format above)")
    ap.add_argument("--formula", action="store_true",
                    help="give MANGROVE the molecular formula, computed from \"smiles\" (default: no formula)")
    ap.add_argument("--no-2d", "--no_2d", dest="no_2d", action="store_true",
                    help="use 13C shifts only, without HSQC and HMBC (default: 13C + HSQC + HMBC); --no_2d is the same option")
    ap.add_argument("--fast", action="store_true",
                    help=f"keep {CFG.TOP_SCREEN_FAST} instead of {CFG.TOP_SCREEN} PubChem candidates per screening route "
                         "(default: full mode)")
    ap.add_argument("--solvent", default="CD3OD",
                    help="solvent label passed to the PRISM generator; use \"\" for none, as in the MARINA-Bench evaluation "
                         "(default: CD3OD)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    r = json.load(open(a.compound, encoding="utf-8"))
    missing = [k for k in ("id", "smiles", "smiles_2d", "ik14", "c13") + (() if a.no_2d else ("hsqc", "hmbc")) if k not in r]
    if missing:
        sys.exit(f"{a.compound}: missing key(s) {', '.join(missing)}")
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mf = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(r["smiles"])) if a.formula else None
    request = {"c13": r["c13"], "hsqc": [] if a.no_2d else [x[:2] for x in r["hsqc"]],
               "hmbc": [] if a.no_2d else [x[:2] for x in r["hmbc"]],
               "formula": mf, "mode": "fast" if a.fast else "full", "solvent": a.solvent}
    print(f"MANGROVE options: compound={Path(a.compound).name}, formula={mf or 'none'}, "
          f"inputs={'13C' if a.no_2d else '13C + HSQC + HMBC'}, mode={request['mode']}, solvent={a.solvent or 'none'}, "
          f"workers={CFG.N_WORKERS}", flush=True)
    t = time.time()
    with Pool(CFG.N_WORKERS, initializer=SC.init_worker) as pool:
        proposer = StructureProposer(pool)
        proposer.load_library()
        print(f"startup {time.time() - t:.0f} s", flush=True)
        result = proposer.run(request, lambda pt, s: print(f"  {pt:5.1f} % {s}", flush=True))
    gt = r["ik14"]
    gt_rank = next((u["rank"] for u in result["candidates"] if u["ik14"] == gt), None)
    print("model", result.get("model"), "| source counts", result.get("source_counts"), "| timings", result.get("timings"))
    print("notes", result.get("notes"))
    print(f"ANSWER {r['id']} {r['smiles_2d']} -> rank {gt_rank}")
    for u in result["candidates"][:5]:
        print(f"  {u['rank']:2d} ({u['match_rank']:2d}) xgb {u['xgb_score']:6.2f} match {u['match_score']:5.2f} mae {u['mae']} {u['sources']} {u['formula']} {u['smi']}")


if __name__ == "__main__":
    main()
