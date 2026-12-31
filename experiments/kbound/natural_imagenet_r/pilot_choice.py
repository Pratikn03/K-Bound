#!/usr/bin/env python3
"""Choice of the learning rate of the aggressive level (protocol 5.3), and nothing else.

For each variant (S1, S2) and candidate: the share of its 18 pilot cells with B > 0 (9 mild cells, shared by the two
variants, and 9 aggressive cells) and the absolute distance of that share from 0.5. The three distances are averaged.
The variant with the smaller average is used; if the averages are equal, S1. Shares are exact fractions, so "equal"
means equal. The script stops unless the 81 pilot cells are present once each. It prints the shares, the averages,
the choice and the hash of the pilot file, and no other property of any cell. The printed JSON object is meant to be
copied into LOCK part 1 under the key "pilot".

    python -I pilot_choice.py --records records/pilot_v1.jsonl
"""
import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

METHODS = ["tent", "eata", "sar"]
VARIANTS = {"S1": 2.5e-3, "S2": 4e-3}
POOL = 400
BATCH = {("art", "iid"): 16, ("art", "imbalanced"): 8, ("art", "single_class"): 8,
         ("cartoon", "iid"): 8, ("cartoon", "imbalanced"): 16, ("cartoon", "single_class"): 8,
         ("deviantart", "iid"): 8, ("deviantart", "imbalanced"): 8, ("deviantart", "single_class"): 16}


def expected():
    """(condition, variant, method) -> (steps, learning rate)"""
    out = {}
    for (t, c), b in BATCH.items():
        for m in METHODS:
            out[f"{t}|b{b}|{c}|mild|r0", "shared", m] = (10, 1e-3)
            for v, lr in VARIANTS.items():
                out[f"{t}|b{b}|{c}|aggressive|r0", v, m] = (50, lr)
    return out


def choose(records):
    want, helpful = expected(), {}
    for r in records:
        key = (r["condition"], r["variant"], r["method"])
        if key not in want:
            sys.exit(f"stopped: {key} is not a cell of the pilot plan")
        if key in helpful:
            sys.exit(f"stopped: {key} is present twice")
        if (r["steps"], r["lr"]) != want[key]:
            sys.exit(f"stopped: {key} has other steps or another learning rate than the protocol")
        if not math.isfinite(r["B"]) or abs(r["B"] - (r["n10"] - r["n01"]) / POOL) > 1e-6:
            sys.exit(f"stopped: B differs from (n10 - n01)/{POOL} for {key}")
        helpful[key] = r["n10"] > r["n01"]           # B > 0, free of rounding
    if len(helpful) != len(want):
        sys.exit(f"stopped: the pilot is incomplete, {len(helpful)} of {len(want)} cells")
    shares, average = {}, {}
    for v in VARIANTS:
        shares[v] = {}
        for m in METHODS:
            cells = [h for (_, variant, method), h in helpful.items() if method == m and variant in ("shared", v)]
            assert len(cells) == 18
            shares[v][m] = Fraction(sum(cells), len(cells))
        average[v] = sum(abs(s - Fraction(1, 2)) for s in shares[v].values()) / len(METHODS)
    chosen = "S2" if average["S2"] < average["S1"] else "S1"
    return dict(
        criterion="protocol 5.3: smallest average distance of the share of cells with B > 0 from 0.5; S1 if equal",
        cells=len(helpful), cells_per_variant_and_candidate=18,
        share_of_cells_with_B_above_0={v: {m: f"{s * 18}/18" for m, s in q.items()} for v, q in shares.items()},
        average_distance_from_one_half={v: float(x) for v, x in average.items()},
        averages_equal=average["S1"] == average["S2"], variant=chosen, aggressive_learning_rate=VARIANTS[chosen])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    raw = Path(ap.parse_args().records).read_bytes()
    out = choose([json.loads(line) for line in raw.decode().splitlines() if line.strip()])
    out["pilot_records_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
