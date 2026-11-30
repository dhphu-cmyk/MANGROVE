"""Run MANGROVE on one compound with a known structure and print the rank of the reference structure.
  python scripts/run_compound.py <compound.json> [--fast] [--formula] [--no_2d]
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mangrove import config as CFG  # noqa: E402
from mangrove import scoring as SC
from mangrove.pipeline import StructureProposer, parse_formula


def main():
    p = sys.argv[1]
    r = json.load(open(p, encoding="utf-8"))
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mf = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(r["smiles"])) if "--formula" in sys.argv else None
    request = {"c13": r["c13"], "hsqc": [] if "--no_2d" in sys.argv else [x[:2] for x in r["hsqc"]],
          "hmbc": [] if "--no_2d" in sys.argv else [x[:2] for x in r["hmbc"]],
          "formula": mf, "mode": "fast" if "--fast" in sys.argv else "full", "solvent": "CD3OD"}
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
