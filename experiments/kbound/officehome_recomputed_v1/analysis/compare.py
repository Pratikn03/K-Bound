#!/usr/bin/env python3
"""OLD_VS_NEW (every row with the library version the paper prints it with, see LIB below): printed value, value in the stored result files, rerun of the same scripts on the June records, new value.
    python3.11 compare.py [--sources FOLDER]   writes _rows.json (needs run_all.sh, refit_sk18.py and run_s6_sk18.sh finished; judgements from holds.json)
FOLDER is optional: the LaTeX sources of the submitted paper (folders baseline_mainsrc and baseline_supp), which are not in the repository.
With it, the script also counts how often each quoted passage occurs in them; without it, that count is null."""
import argparse, glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
A = Path(__file__).resolve().parent
sys.path.insert(0, str(A))
import entries
ROOT = A.parents[3]
KB = ROOT / "experiments/kbound"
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


def context(k, e10, canon, s6=None):
    r = k / "revision_r5_paper_support/results"
    c = dict(e10=J(e10), s4=J(r / "s4_natural_seed_sweep.json"), s6=J(s6 or r / "s6_officehome_rules.json"), s14=J(r / "s14_officehome_cost_weighted_gate.json"),
             f=J(r / "s10_part_f.json") if (r / "s10_part_f.json").exists() else dict(contrasts=[x for x in J(r / "s10_few_cluster_intervals.json")["contrasts"] if x["part"] == "f"]))
    d = J(canon)
    c["canon"] = d["officehome"] if "officehome" in d else d["panels"]["officehome"]
    c["dup"] = dup(k / "results/reconciled_panels_v1/source/officehome", c["canon"])
    return c


class Trace(dict):
    """A dict that notes which parts of the result files a row reads."""
    log = None

    def __init__(self, d, path=()):
        super().__init__(d)
        self.path = path

    def __getitem__(self, k):
        v, p = super().__getitem__(k), (*self.path, k)
        Trace.log.add(p)
        return Trace(v, p) if isinstance(v, dict) else v


def library(fn, c):
    """LIB: scikit-learn 1.8.0 for the tabulated run (e10), the two single-candidate rows (canonical file) and what s6 derives from
    them (stored_e10_run; the two panels with all domains); 1.9.0 for all other fits, as in the submitted paper."""
    Trace.log = set()
    fn(Trace(c))
    out = set()
    for p in Trace.log:
        if p[0] in ("e10", "canon") or p == ("dup", "cells35_boot") or p[:1] + p[3:4] == ("s6", "stored_e10_run"):
            out.add("1.8.0")
        elif p[:2] == ("s6", "locked_single_candidate_panels") and len(p) == 3:
            out.add("1.9.0" if p[2].endswith("heldout_domain") else "1.8.0")
        elif p[0] in ("s4", "s14", "f") or p[0] == "s6" and len(p) == 4 and p[1] == "designs":
            out.add("1.9.0")
    return " and ".join(sorted(out)) or "no fit"


def contexts():
    """stored: files behind the submitted paper; june_rerun, new, new504: 1.8.0 rows from trees18, 1.9.0 rows from trees;
    *_19: the same with scikit-learn 1.9.0 for every row (to show the size of the library change)."""
    T = lambda t, r="trees": A / f"{r}/{t}/experiments/kbound"
    P, E, S = "results/reconciled_panels_v1/canonical_panel_results.json", "revision_r1/results/e10_natural_heldout.json", "revision_r5_paper_support/results/s6_officehome_rules.json"
    out = dict(stored=context(KB, KB / E, KB / P))
    for t, n in (("old", "june_rerun"), ("new", "new"), ("new504", "new504")):
        k = T(t, "trees18")
        out[n] = context(T(t), k / E, k / P, k / S)
        for d in out[n]["s6"]["designs"]:   # everything but the parts read from the 1.8.0 files must equal the first run of s6
            a, b = J(T(t) / S)["designs"][d], out[n]["s6"]["designs"][d]
            assert {x: v for x, v in a.items() if x != "stored_e10_run"} == {x: v for x, v in b.items() if x != "stored_e10_run"}, (t, d)
    out["june_19"] = context(T("old"), T("old") / "revision_r1/results/e10_refit_here.json", A / "canonical_old_refit_here.json")
    out["new_19"] = context(T("new"), T("new") / E, T("new") / P)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, help="LaTeX sources of the submitted paper (not in the repository)")
    PW = ap.parse_args().sources
    ctx = contexts()
    holds = J(A / "holds.json") if (A / "holds.json").exists() else {}
    rows = []
    for i, f, quote, printed, fn in entries.E:
        n = None if PW is None else (PW / f.replace("mainsrc/", "baseline_mainsrc/").replace("supp/", "baseline_supp/")).read_text().count(quote)
        v = {k: fn(c) for k, c in ctx.items()}
        rows.append(dict(id=i, file=f, quotation=quote, quotation_found=n, printed=printed, stored_result_file=v["stored"],
                         printed_equals_stored=printed == v["stored"] if not printed.startswith("(") else None, june_rerun_here=v["june_rerun"], new=v["new"], new504=v["new504"],
                         scikit_learn=library(fn, ctx["new"]), june_rerun_all_1_9_0=v["june_19"], new_all_1_9_0=v["new_19"], sentence_holds=holds.get(i)))
    json.dump(rows, open(A / "_rows.json", "w"), indent=1)
    for r in rows:
        print(f"{r['id']:28} [{r['scikit_learn']}] found {r['quotation_found']} eq {r['printed_equals_stored']}\n   printed {r['printed']}\n   stored  {r['stored_result_file']}\n   june    {r['june_rerun_here']}\n   NEW     {r.get('new')}\n   new504  {r.get('new504')}\n   new19   {r['new_all_1_9_0']}")
