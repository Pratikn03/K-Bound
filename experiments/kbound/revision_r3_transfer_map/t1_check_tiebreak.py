#!/usr/bin/env python3
"""Diagnostic for the T1 reproduction check, written AFTER check (b) exceeded its tolerance.

e8's stored result (Linux) and a run here (macOS) differ on two SAR levels. GBRT config
B has no subsampling, so its random_state only decides between equally good splits.
Re-running those held-out levels with 100 other random_state values shows how far
split ties alone move the numbers. Diagnostic only; no reported T1 result uses it.
"""
import numpy as np
from r3_common import GBRT, R1, fit_eval, load, stored, write

from kga.calibration_value import grouped_roles

ref = stored(R1, "e8_heldout_family_reliability.json")["candidates"]["sar"]["by_family"]
rows, out = load("sar"), {}
for e in sorted(ref):
    sc = [r for r in rows if r["environment"] == e]
    B = np.array([r["B"] for r in sc])
    roles = grouped_roles([r for r in rows if r["environment"] != e], salt=f"environment:{e}:all:all")
    t = []
    for rs in [GBRT["B"]["random_state"], *range(100)]:
        GBRT["T"] = dict(GBRT["B"], random_state=rs)
        p, eps, *_ = fit_eval(roles["fit"], roles["cal"], sc, "T", "y")
        t.append((float((np.abs(p - B) <= eps).mean()), int((p - eps > 0).sum()), eps))
    out[e] = {k: dict(stored=s, here=t[0][i], tie_break_min=min(x[i] for x in t[1:]), tie_break_max=max(x[i] for x in t[1:]))
              for i, (k, s) in enumerate([("inclusion", ref[e]["inclusion"]["value"]), ("adapt", ref[e]["adapt"]), ("radius", ref[e]["mean_radius"])])}
    print(e, out[e])
write("t1_check_tiebreak.json", dict(analysis="T1 reproduction diagnostic", candidate="sar", levels=out))
