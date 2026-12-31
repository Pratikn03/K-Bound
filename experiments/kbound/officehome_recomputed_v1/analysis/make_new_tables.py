#!/usr/bin/env python3
"""Tables S44, S45 (Office-Home row) and S60 from the new result files, with the row functions of the paper's generators.
Check: the same code on the stored files must give the printed tables byte for byte."""
import json, re, sys, types
from pathlib import Path
sys.dont_write_bytecode = True
A = Path(__file__).resolve().parent
ROOT = A.parents[4]; KB = ROOT / "experiments/kbound"
PW = ROOT / "KBound_Revision_R1_Final/_work_backup/paper_work"
g1 = (KB / "revision_r1/make_tables.py").read_text()
blk = g1[g1.index("# 10. natural shift, held-out"):g1.index("# 11. frontier")]
wr = g1[g1.index("def write("):g1.index("# 1. coverage factorial")]
g5 = (KB / "revision_r5_paper_support/make_tables.py").read_text()
def make(e10, s6, out):
    out.mkdir(parents=True, exist_ok=True)
    ns = dict(json=json, OUT=out, NAME=dict(tent="Tent", eata="EATA", sar="SAR"), load=lambda n: json.loads(e10.read_text()))
    exec(wr + blk, ns)
    m = types.ModuleType("mt5"); m.__file__ = str(KB / "revision_r5_paper_support/make_tables.py")
    exec(compile(g5.split('if __name__ == "__main__"')[0], m.__file__, "exec"), m.__dict__)
    m.OUT = out; m.load = lambda rel: json.loads(s6.read_text()); m.tab_n13()
    s = (out / "tab_e10b.tex").read_text().split("\n")   # Office-Home row only
    i = [k for k, x in enumerate(s) if x.startswith("Office-Home")][0]
    (out / "tab_e10b_officehome_only.tex").write_text("\n".join(s[:i + 1] + s[-3:]))
T = A / "trees18/new/experiments/kbound"   # S44, S45: scikit-learn 1.8.0; S60 (s6): 1.9.0, as printed
make(KB / "revision_r1/results/e10_natural_heldout.json", KB / "revision_r5_paper_support/results/s6_officehome_rules.json", A / "tables/check_june")
make(T / "revision_r1/results/e10_natural_heldout.json", T / "revision_r5_paper_support/results/s6_officehome_rules.json", A / "tables/new")
for f in ("tab_e10a.tex", "tab_e10b.tex", "tab_n13.tex"):
    print(f, "stored results reproduce the printed table:", (A / "tables/check_june" / f).read_bytes() == (PW / "baseline_supp" / f).read_bytes())
P = PW / "packets/officehome"
for a, b in (("tab_e10a.tex",) * 2, ("tab_e10b_officehome_only.tex", "tab_e10b.tex"), ("tab_n13.tex",) * 2):
    (P / b).write_bytes((A / "tables/new" / a).read_bytes())
(A / "tables/new/tab_e10b.tex").unlink()   # its Camelyon17 rows are another run than the printed ones; not for use
