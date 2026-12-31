#!/usr/bin/env python3
"""OLD_VS_NEW: printed value, value in the stored result files, rerun of the same scripts on the June records, new value.
    python3.11 compare.py            writes OLD_VS_NEW.json and OLD_VS_NEW.md (needs run_all.sh finished; judgements from holds.json)"""
import glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
A = Path(__file__).resolve().parent
sys.path.insert(0, str(A))
import entries
ROOT = A.parents[4]
KB = ROOT / "experiments/kbound"
PW = ROOT / "KBound_Revision_R1_Final/_work_backup/paper_work"
J = lambda p: json.loads(Path(p).read_text())


def dup(oh, canon):
    tot = same = 0
    for f in sorted(oh.glob("*.json")):
        g = defaultdict(int)
        R = J(f)["records"]
        for r in R:
            g[(tuple(r["Z"]), r["B"])] += 1
        tot += len(R)
        same += sum(v for v in g.values() if v > 1)
    m = J(oh / "test_seed234.json")
    i = m["metadata"]["evidence_names"].index("update_norm")
    B = np.array([r["B"] for r in m["records"]])
    a = np.array([r["Z"][i] == 0 for r in m["records"]])
    q = canon["primary"]["records"]
    b, d = np.array([r["B"] for r in q]), np.array([r["decision"] == "ADAPT" for r in q])
    x = (b * d - b)[np.random.default_rng(0).integers(0, len(b), (20000, len(b)))].mean(1)
    return dict(records=tot, identical=same, zero_norm_rule_54=float((np.maximum(B, 0) - B * a).mean()), cells35_boot=[float(v) for v in np.quantile(x, [0.025, 0.975])])


def context(k, e10, canon):
    r = k / "revision_r5_paper_support/results"
    c = dict(e10=J(e10), s4=J(r / "s4_natural_seed_sweep.json"), s6=J(r / "s6_officehome_rules.json"), s14=J(r / "s14_officehome_cost_weighted_gate.json"),
             f=J(r / "s10_part_f.json") if (r / "s10_part_f.json").exists() else dict(contrasts=[x for x in J(r / "s10_few_cluster_intervals.json")["contrasts"] if x["part"] == "f"]))
    d = J(canon)
    c["canon"] = d["officehome"] if "officehome" in d else d["panels"]["officehome"]
    c["dup"] = dup(k / "results/reconciled_panels_v1/source/officehome", c["canon"])
    return c


def contexts():
    T = lambda t: A / f"trees/{t}/experiments/kbound"
    P = "results/reconciled_panels_v1/canonical_panel_results.json"
    out = dict(stored=context(KB, KB / "revision_r1/results/e10_natural_heldout.json", KB / P),
               june_rerun=context(T("old"), T("old") / "revision_r1/results/e10_refit_here.json", A / "canonical_old_refit_here.json"))
    for t in ("new", "new504"):
        if (T(t) / "revision_r5_paper_support/results/s10_part_f.json").exists():
            out[t] = context(T(t), T(t) / "revision_r1/results/e10_natural_heldout.json", T(t) / P)
    return out


if __name__ == "__main__":
    ctx = contexts()
    holds = J(A / "holds.json") if (A / "holds.json").exists() else {}
    rows = []
    for i, f, quote, printed, fn in entries.E:
        n = (PW / f.replace("mainsrc/", "baseline_mainsrc/").replace("supp/", "baseline_supp/")).read_text().count(quote)
        v = {k: fn(c) for k, c in ctx.items()}
        rows.append(dict(id=i, file=f, quotation=quote, quotation_found=n, printed=printed, stored_result_file=v["stored"],
                         printed_equals_stored=printed == v["stored"] if not printed.startswith("(") else None, june_rerun_here=v["june_rerun"], **{k: v[k] for k in ("new", "new504") if k in v}, sentence_holds=holds.get(i)))
    json.dump(rows, open(A / "_rows.json", "w"), indent=1)
    for r in rows:
        print(f"{r['id']:28} found {r['quotation_found']} eq {r['printed_equals_stored']}\n   printed {r['printed']}\n   stored  {r['stored_result_file']}\n   june    {r['june_rerun_here']}\n   NEW     {r.get('new')}\n   new504  {r.get('new504')}")
