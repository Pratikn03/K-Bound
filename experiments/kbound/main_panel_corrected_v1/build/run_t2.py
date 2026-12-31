"""Run experiments/kbound/revision_r3_transfer_map/t2_seed_sensitivity.py of a tree with its two reference constants read from that tree.
The script file is not changed. It holds two dictionaries of published numbers:
  C1_REAL    the action counts of the "real" arm of c1; the script stops if its baseline differs. Taken here from revision_r2_controls/results/c1_label_shuffle.json.
  PUBLISHED  the primary-panel counts and regret, copied into the result file only. Taken here from canonical_panel_results.json (regret to four decimals, as typed there).
On the published tree the two dictionaries come out equal to the typed ones (printed). From this folder, after c1:  ./run2.sh TREE 190 ../run_t2.py"""
import json, sys
from pathlib import Path
T = Path.cwd(); K = T / "experiments/kbound"; sys.path.insert(0, str(K / "revision_r3_transfer_map"))
import t2_seed_sensitivity as M
if __name__ == "__main__":
    c1 = json.loads((K / "revision_r2_controls/results/c1_label_shuffle.json").read_text())
    can = json.loads((K / "results/reconciled_panels_v1/canonical_panel_results.json").read_text())["panels"]["cifar10c"]["panel"]["candidates"]
    arm = lambda c: c1["candidates"][c]["real"]
    C1 = {c: tuple(int(arm(c)[k]) for k in ("adapt", "freeze", "abstain")) for c in M.C1_REAL}
    PB = {c: dict(adapt=can[c]["adapt_count"], freeze=can[c]["freeze_count"], abstain=can[c]["abstain_count"], regret=round(can[c]["regret"]["kga"], 4)) for c in M.PUBLISHED}
    print("C1_REAL equal to typed:", C1 == M.C1_REAL, C1); print("PUBLISHED equal to typed:", PB == M.PUBLISHED, PB)
    M.C1_REAL, M.PUBLISHED = C1, PB; M.main()
