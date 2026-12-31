#!/usr/bin/env python3
"""Runs DESIGN.md: loads the panels, refits their gates with the repository's own functions, checks parity with the
stored results, then computes the two controls. The scripts and records of the panels are only read.

    nice -n 10 python3.11 run_controls.py --parity-only     parity alone, prints it, writes nothing
    nice -n 10 python3.11 run_controls.py                   everything; writes results.json, RESULTS.md, tables/

Loading by import, with nothing edited:
  analyze_replication.py  Source, read_block, panel, job_primary, measure (its real mode and its checks of the lock are not run)
  s7_unseen_type_designs  load (P2_DIR set to the recomputed panel in memory), held_out (D2), controlled_grid_crossfit (D1), kga_score
  natural_imagenet_r/analyze.py  read_records, check_records, check_counts, arrays, held_out_gates (D2), measures
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import sys
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

HERE = Path(__file__).resolve().parent
KB = HERE.parent
REPO = KB.parents[1]
sys.path.insert(0, str(HERE))
import controls as C  # noqa: E402


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


AR = _module("analyze_replication", KB / "replication_cifar10c_sources/analysis/analyze_replication.py")
IR = _module("imagenet_r_analyze", KB / "natural_imagenet_r/analyze.py")
s7 = AR.s7

ZIP = KB / "replication_cifar10c_sources/colab_results/kbound_replication_results.zip"
GRID15 = KB / "rerun_cifar10c_15types/colab_results/new_panel"
RECORDS_R = KB / "natural_imagenet_r/records/confirmatory.jsonl"
STORED = dict(replication=KB / "replication_cifar10c_sources/results/analysis.json",
              grid15=KB / "rerun_cifar10c_15types/colab_results/analysis/s7_unseen_type_designs.json",
              imagenet_r=KB / "natural_imagenet_r/results/analysis.json")
s7.P2_DIR = GRID15
ADAPTERS, WORKERS, TOL = ("tent", "eata", "sar"), 3, 1e-9
NAME = {"tent": "Tent", "eata": "EATA", "sar": "SAR"}
PANELS = {"M0": "CIFAR-10-C, 6 types, Model 0 (original)", "M101": "CIFAR-10-C, 6 types, Model 101", "M102": "CIFAR-10-C, 6 types, Model 102",
          "grid15": "CIFAR-10-C, 15 types", "imagenet_r": "ImageNet-R", "grid15_D1": "CIFAR-10-C, 15 types, random cells held out (D1)"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- panels: each gives k (images), p, r, pool size, and the parity rows
def job_replication(d):
    return AR.job_primary(d, 0)[:2]


def job_grid(cand, s, t):
    before = s7.N_DIV
    s7.N_DIV = 0
    try:
        _, te, out = s7.held_out(("P2", cand, s, t))
    finally:
        s7.N_DIV = before
    return te, out["D2"][0], out["D2"][1]


def work(job):
    return globals()[job[0]](*job[1:])


def replication(pool):
    src = AR.Source(ZIP)
    src.unlock()
    stored, out = json.loads(STORED["replication"].read_text())["panels"], {}
    for c in ("M0", "M101", "M102"):
        rec = [r for s in AR.SEEDS for r in AR.read_block(src, c, s, False)]
        for a in ADAPTERS:
            d = AR.panel(rec, a, AR.SEEDS)
            assert d["finite"].all() and len(d["B"]) == 2160
            jobs = [("job_replication", {k: d[k][d["seed"] == s] for k in ("Z", "B", "ids")}) for s in AR.SEEDS]
            p, r = np.empty(len(d["B"])), np.empty(len(d["B"]))
            for s, (pp, rr) in zip(AR.SEEDS, pool.map(work, jobs), strict=True):
                p[d["seed"] == s], r[d["seed"] == s] = pp, rr
            m, q = AR.measure(d, p, r, a), stored[c][a]["primary"]
            keys = ("cells", "adapt", "freeze", "abstain", "false_adapt", "included", "point_rule_adapt", "point_rule_false_adapt")
            row = {k: (m[k], q[k]) for k in keys} | {f"regret_pp_{k}": (m["regret_pp"][k], q["regret_pp"][k]) for k in ("kga", "point_rule")}
            out[c, a] = dict(k=AR.benefit_images(d), p=p, r=r, images=2000, parity=row)
    return out


def grid15(pool):
    stored, out = json.loads(STORED["grid15"].read_text())["panels"], {}
    for a in ADAPTERS:
        d = s7.load("P2", a)
        n = len(d["B"])
        assert n == 1350 and d["ids"].size == n
        gates = {"grid15": (np.full(n, np.nan), np.full(n, np.nan)), "grid15_D1": (np.full(n, np.nan), np.full(n, np.nan))}
        jobs = [("job_grid", a, s, t) for s in range(5) for t in sorted(set(d["type"].tolist()))]
        for te, p, r in pool.map(work, jobs, chunksize=4):
            gates["grid15"][0][te], gates["grid15"][1][te] = p, r
        for s in range(5):
            i = d["seed"] == s
            q = s7.controlled_grid_crossfit(d["Z"][i], d["B"][i], sample_ids=d["ids"][i].tolist(), alpha=s7.ALPHA)
            assert q.protocol["status"] == "ok"
            gates["grid15_D1"][0][i], gates["grid15_D1"][1][i] = q.prediction, q.radius
        k = AR.images(d["aa"]) - AR.images(d["a0"])
        assert ((k > 0) == (d["B"] > 0)).all() and ((k < 0) == (d["B"] < 0)).all()
        for name, D in (("grid15", "D2"), ("grid15_D1", "D1")):
            p, r = gates[name]
            m, q = s7.kga_score(d, p, r), stored[f"P2/{a}"]["designs"][D]
            row = {x: (m[x], q[x]) for x in ("adapt", "freeze", "abstain", "false_adapt", "inclusion_pct")} | {"regret_pp_kga": (m["regret_pp"], q["regret_pp"])}
            row |= {f"point_rule_{x}": (m["point_rule"][x], q["point_rule"][x]) for x in ("adapt", "false_adapt")}
            row["regret_pp_point_rule"] = (m["point_rule"]["regret_pp"], q["point_rule"]["regret_pp"])
            row["cells"] = (n, stored[f"P2/{a}"]["n_cells"])
            out[name, a] = dict(k=k, p=p, r=r, images=2000, parity=row)
    return out


def imagenet_r():
    R = json.loads(STORED["imagenet_r"].read_text())
    assert sha(RECORDS_R) == R["records_sha256"], "not the records of the stored analysis"
    wanted, rec, out = IR.plan(IR.REPLICATES), IR.read_records(RECORDS_R, False), {}
    assert not IR.check_records(rec, wanted, R["variant"])
    order = {c: i for i, c in enumerate(wanted)}
    rec.sort(key=lambda r: (IR.METHODS.index(r["method"]), order[r["condition"]]))
    IR.check_counts(rec)
    for a in ADAPTERS:
        d = IR.arrays([r for r in rec if r["method"] == a])
        assert d["finite"].all()
        p, r = IR.held_out_gates(d, a)[0]["D2"]
        m, pt, q = IR.measures(d, p - r > 0, (p, r)), IR.measures(d, p > 0), R["candidates"][a]["rules"]
        row = {x: (m[x], q["KGA_D2"][x]) for x in ("cells", "adapt", "freeze", "abstain", "false_adapt", "included", "mean_radius_pp")}
        row |= {"regret_pp_kga": (m["regret_pp"], q["KGA_D2"]["regret_pp"]), "regret_pp_point_rule": (pt["regret_pp"], q["point_D2"]["regret_pp"])}
        row |= {f"point_rule_{x}": (pt[x], q["point_D2"][x]) for x in ("adapt", "false_adapt")}
        out["imagenet_r", a] = dict(k=d["n10"] - d["n01"], p=p, r=r, images=IR.POOL, parity=row)
    return out


def same(v):
    here, stored = v
    return here == stored if isinstance(stored, int) else abs(here - stored) <= TOL


# ---------------------------------------------------------------- output
def f(x, d=3):
    return f"{x:.{d}f}"


def rng(x, d=3):
    return f"{x[0]:.{d}f} to {x[1]:.{d}f}"


def share(q):
    return "0" if q["draws_at_least_as_good"] == 0 else "1" if q["share_at_least_as_good"] == 1 else f(q["share_at_least_as_good"], 4)


def markdown(R):
    L = ["# Added controls: results", "", "Design: `DESIGN.md` (28 December 2026). Exploratory, added in revision. Every row of the design is shown. pp: percentage points.",
         "Written by `run_controls.py`; do not edit by hand.", "", "## Parity with the stored gate results", "",
         "| Panel | Adapter | Reproduced | Entries that differ (here, stored) |", "|---|---|---|---|"]
    for q in R["parity"]:
        bad = "; ".join(f"{k} {v[0]}, {v[1]}" for k, v in q["entries"].items() if not same(v)) or "none"
        L.append(f"| {PANELS[q['panel']]} | {NAME[q['adapter']]} | {'yes' if q['ok'] else 'NO'} | {bad} |")
    L += ["", "Left out: " + (", ".join(PANELS[p] for p in R["left_out"]) or "nothing") + ".", "", "## Control A: random gate at the same adaptation rate", "",
          "Random: mean and 2.5 to 97.5 percentile range of 10,000 draws. Share: draws at least as good as the gate, that is, with a value not above the gate's.", ""]
    for key, title, d in (("regret_pp", "Regret (pp per cell)", 3), ("harm_pp_cells", "Total harm (pp summed over cells)", 2), ("wrong", "Wrong adaptations", 1)):
        L += [f"### {title}", "", "| Panel | Adapter | n_A / n | Gate | Random, mean | Random, range | Share | Best of the same size |", "|---|---|---|---|---|---|---|---|"]
        for q in R["control_A"]:
            z = q["random"][key]
            g, b = (f"{q[w][key]}" if key == "wrong" else f(q[w][key], d) for w in ("gate", "best_same_size"))
            L.append(f"| {PANELS[q['panel']]} | {NAME[q['adapter']]} | {q['adapt']} / {q['cells']} | {g} | {f(z['mean'], d)} | {rng(z['range95'], d)} | {share(z)} | {b} |")
        L.append("")
    L += ["## Control B: tolerance sweep", "", "Adapt if the lower end is above -t; t = 0 is the gate. The last column counts adapted cells with B <= -t.", "",
          "| Panel | Adapter | Rule | ADAPT | Wrong | Wrong share of ADAPT (%) | Total harm (pp) | Missed benefit (pp) | Regret (pp) | Adapted with B <= -t |", "|---|---|---|---|---|---|---|---|---|---|"]
    for q in R["control_B"]:
        for z in q["rows"]:
            s, m = z["wrong_share_of_adapt_pct"], z["adapted_with_B_at_most_minus_t"]
            L.append(f"| {PANELS[q['panel']]} | {NAME[q['adapter']]} | {z['rule']} | {z['adapt']} | {z['wrong']} | {'-' if s is None else f(s, 2)} | {f(z['harm_pp_cells'], 2)} | "
                     f"{f(z['missed_pp_cells'], 2)} | {f(z['regret_pp'])} | {'-' if m is None else m} |")
    return "\n".join(L) + "\n"


SHORT = {"M0": "6 types, Model 0", "M101": "6 types, Model 101", "M102": "6 types, Model 102", "grid15": "15 types", "imagenet_r": "ImageNet-R"}


def tex_a(R):
    L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule", r" & & & \multicolumn{4}{c}{Regret (pp)} & \multicolumn{2}{c}{False \ADAPT{}} \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}", r"Panel & Adapter & $n_A/n$ & KGA & Random, mean [range] & Share & Best & KGA & Random, mean [range] \\"]
    last = None
    for q in (q for q in R["control_A"] if q["panel"] in SHORT):
        if q["panel"] != last:
            L.append(r"\midrule")
        x, w = q["random"]["regret_pp"], q["random"]["wrong"]
        L.append(f"{SHORT[q['panel']] if q['panel'] != last else ''} & {NAME[q['adapter']]} & {q['adapt']}/{q['cells']} & {f(q['gate']['regret_pp'])} & "
                 f"{f(x['mean'], 2)} [{f(x['range95'][0], 2)}, {f(x['range95'][1], 2)}] & {share(x)} & {f(q['best_same_size']['regret_pp'])} & "
                 f"{q['gate']['wrong']} & {f(w['mean'], 0)} [{f(w['range95'][0], 0)}, {f(w['range95'][1], 0)}] \\\\")
        last = q["panel"]
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def tex_b(R):
    L = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule", r" & & \multicolumn{7}{c}{Tolerance $t$ (pp)} & Point \\", r"\cmidrule(lr){3-9}",
         "Panel & Adapter & " + " & ".join("0 (KGA)" if t == 0 else f"{t:g}" for t in C.TOLERANCES_PP) + r" & rule \\"]
    for title, cell in (("Regret (pp)", lambda z: f(z["regret_pp"])), (r"False \ADAPT{} / all \ADAPT{} decisions", lambda z: f"{z['wrong']}/{z['adapt']}")):
        L += [r"\midrule", rf"\multicolumn{{10}}{{l}}{{\emph{{{title}}}}} \\"]
        last = None
        for q in (q for q in R["control_B"] if q["panel"] in SHORT):
            L.append(f"{SHORT[q['panel']] if q['panel'] != last else ''} & {NAME[q['adapter']]} & " + " & ".join(cell(z) for z in q["rows"]) + r" \\")
            last = q["panel"]
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def main():
    with get_context("spawn").Pool(WORKERS) as pool:
        data = replication(pool) | grid15(pool) | imagenet_r()
    parity = [dict(panel=c, adapter=a, ok=all(map(same, q["parity"].values())), entries=q["parity"]) for (c, a), q in data.items()]
    for q in parity:
        print(q["panel"], q["adapter"], "ok" if q["ok"] else "DIFFERS", {k: v for k, v in q["entries"].items() if not same(v)}, flush=True)
    left = [c for c in PANELS if not all(q["ok"] for q in parity if q["panel"] == c)]
    if "--parity-only" in sys.argv:
        return
    A, B = [], []
    for c in PANELS:
        for a in ADAPTERS if c not in left else ():
            q = data[c, a]
            gate = C.tolerance_rule(q["p"], q["r"], 0)
            assert (gate == (q["p"] - q["r"] > 0)).all()
            A.append(dict(panel=c, adapter=a, cells_not_beneficial=int((q["k"] <= 0).sum())) | C.random_gate(q["k"], gate, q["images"]))
            B.append(dict(panel=c, adapter=a, rows=C.tolerance_sweep(q["k"], q["p"], q["r"], q["images"])))
            assert B[-1]["rows"][0]["regret_pp"] == A[-1]["gate"]["regret_pp"] and abs(A[-1]["gate"]["regret_pp"] - q["parity"]["regret_pp_kga"][1]) < 1e-6
    code = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None) and Path(m.__file__).suffix == ".py"} | {Path(__file__).resolve()}
    inputs = [ZIP, RECORDS_R, HERE / "DESIGN.md", *STORED.values(), *sorted(GRID15.rglob("per_condition_*.json"))]
    R = dict(status="exploratory, added in revision; see DESIGN.md", versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__),
             panels=PANELS, left_out=left, parity=parity, control_A=A, control_B=B,
             code_sha256={p.relative_to(REPO).as_posix(): sha(p) for p in sorted(code) if p.is_relative_to(REPO)}, inputs_sha256={p.relative_to(REPO).as_posix(): sha(p) for p in inputs})
    for q in A:
        for w in ("gate", "best_same_size"):
            q[w].pop("_images")
    for q in B:
        for z in q["rows"]:
            z.pop("_images")
    text = json.dumps(R, indent=1, allow_nan=False) + "\n"
    assert str(Path.home()) not in text and str(REPO) not in text
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "results.json").write_text(text)
    (HERE / "RESULTS.md").write_text(markdown(R))
    (HERE / "tables/tab_random_gate.tex").write_text(tex_a(R))
    (HERE / "tables/tab_tolerance.tex").write_text(tex_b(R))


if __name__ == "__main__":
    main()
