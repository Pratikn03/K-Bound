#!/usr/bin/env python3
"""Analysis of the CIFAR-100-C run (PLAN.md: Part A, Part B, and Part C if the authors have confirmed it).

    python3.11 analysis/analyze_cifar100c.py --results kbound_cifar100c_results.zip --predictions kbound_cifar100c_predictions_resnet18_s201.zip [...vgg16bn_s202.zip] --out FOLDER
    python3.11 analysis/analyze_cifar100c.py --print-freeze       the lines with the SHA-256 of the analysis files for section G of PLAN.md
    python3.11 analysis/analyze_cifar100c.py --print-entry --results kbound_cifar100c_results.zip       which jobs are complete, and the line on this reading for section G

Order of the work: every zip is compared with its manifest, the checks of PLAN.md (section D) are made, completeness is counted, and only then
anything is analysed. A run part is analysed only if all its jobs are complete; every other part is reported as not run. The program stops
with a message if something is wrong. One set of zips holds the jobs of all Colab sessions (section G, amendment of 28 December 2026).

Before the real results are opened, section G of PLAN.md needs (1) the lines of --print-freeze and (2) one line on this reading, in the form
    READING 1 | 2026-12-29 | finished: R0, R1, R1p, R5 | still to be run: none | not run: R2, ... | stream seeds: resnet18_s201 = 0 1 2 3 4
--print-entry writes this line; it opens no score.
The second source model is read only after R7, or after an entry that names R7 as not run.

--invented takes the invented records of c100_invented.py only, and marks every output. --fast (with --invented only) makes small fits.
The parts are in c100_base.py, c100_data.py (checks), c100_gate.py (Part A), c100_methods.py (Part B), c100_cag.py (Part C), c100_report.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c100_base as B  # noqa: E402
import c100_cag as C  # noqa: E402
import c100_data as D  # noqa: E402
import c100_gate as G  # noqa: E402
import c100_methods as M  # noqa: E402
import c100_report as W  # noqa: E402

AR = B.AR
FAST = dict(trees=25, trees_b=20, forest=5, boot=400, divisions=5, cag_divisions=1, cag_images=100, hgb=15, hgb_blend=8)


def say(t0, *a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


def analyse_model(data, m, pool, t0, folder, gate_only=False):
    """Everything about one source model. Returns the results, and the panels and decisions that the joint part needs."""
    P = {c: B.panel(data.cells[m], c, data.seeds[m]) for c in B.CANDS}
    say(t0, f"{m}: the gate and its designs")
    gate, raw = G.analyse_gate(P, pool)
    for q in gate.values():
        q["simple_gates"] = q["designs"].pop("gates")
    out = dict(gate=gate, verdicts=G.model_verdicts({c: dict({x: q["designs"][x] for x in ("D1", "U1", "D3")}, gates=q["simple_gates"]) for c, q in gate.items()}, data.seeds[m]))
    if gate_only:
        return out, P, raw
    say(t0, f"{m}: published methods")
    out["methods"] = M.analyse_methods(data, m, P, raw, pool)
    if data.poem_seeds[m]:
        out["poem_grid"] = M.poem_grid(data.poem[m], data.poem_seeds[m], P, raw, pool)
    R = data.results
    if "R3" in data.extras:
        out["clean_streams"] = M.clean_stream_table(data, m)
    if m == D.RESNET and "R5" in data.extras:
        say(t0, f"{m}: long streams")
        out["long_streams"] = M.long_streams(data, m, pool)
    if m == D.RESNET and "R6" in data.extras:
        rows = [r for s in data.seeds[m] for b in B.BLOCK_NAMES for r in R.lines(f"extras/poem_replay/{m}/seed{s}/{b}.jsonl")]
        out["replay"] = M.replay(rows, data.seeds[m], P, raw)
    if data.part_c:
        say(t0, f"{m}: the deploy-or-keep rule (Part C)")
        out["cag"] = C.analyse_cag(data, m, P, raw, {c: M.score_folds(P[c], raw[c])[1] for c in B.CANDS}, pool, folder)
    return out, P, raw


def analyse(data, pool, folder, fast=False, t0=None, gate_only=False):
    t0 = t0 or time.time()
    R, panels, raws = dict(models=data.models, info=data.info, fast=fast, gate_only=gate_only, model_results={}), {}, {}
    for m in data.models:
        R["model_results"][m], panels[m], raws[m] = analyse_model(data, m, pool, t0, folder, gate_only)
    if len(data.models) == 2:                            # [A3] joint analyses, once, at the reading of the second model
        seeds = [s for s in B.SEEDS if all(s in data.seeds[m] for m in data.models)]
        V = [R["model_results"][m]["verdicts"] for m in data.models]
        say(t0, "both source models together")
        R["joint"] = dict(stream_seeds=seeds, verdicts=G.joint_verdicts(*V) if all(V) else {}, h66=M.h66_rows(data, panels, raws, seeds, pool) if seeds and not gate_only else {},
                          transfer=G.transfer(panels, seeds, pool) if len(seeds) >= 2 else dict(stream_seeds=seeds, rows={c: [] for c in B.CANDS}, wording={c: "not computed: fewer than two stream seeds are complete for both models" for c in B.CANDS}))
    R.update(versions=AR.versions(), settings=dict(B.CFG, bootstrap_seeds=B.BOOT_SEED, unit="corruption type"), code_sha256=AR.repository_files(), units="regret and differences in percentage points, summed in whole images of 2,000; differences: other rule minus gate")
    return R


def write(out, R):
    tables = W.all_tables(R)
    texts = {"analysis.json": json.dumps(AR.clean(R), indent=1, allow_nan=False) + "\n", "RESULTS.md": W.results_markdown(R, tables), "RESULTS_ALL_TABLES.md": W.other_tables_markdown(R, tables), "paper_sentences.tex": W.paper_sentences(R, tables)}
    texts.update({f"tables/tab_{t.name}.tex": t.latex(W.table_marks(R)) for t in tables})
    for name, t in texts.items():
        AR.refuse_local_path(t, name)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for name, t in texts.items():
        with open(out / name, "x") as f:
            f.write(t)
    return sorted(texts)


def print_freeze():
    print("SHA-256 of the analysis files, " + time.strftime("%Y-%m-%d") + ":\n")
    print("\n".join(f"    {h}  {f}" for f, h in AR.repository_files().items()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results")
    p.add_argument("--predictions", nargs="+", default=[])
    p.add_argument("--out")
    p.add_argument("--workers", type=int, default=2, help="worker processes; 0 to 12")
    p.add_argument("--cache", help="folder that keeps finished pieces of the work, so that an interrupted analysis goes on")
    p.add_argument("--invented", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--gate-only", action="store_true", help="Part A only (the gate, the simpler rules, the eleven results): a first reading in minutes")
    p.add_argument("--print-freeze", action="store_true")
    p.add_argument("--print-entry", action="store_true")
    p.add_argument("--later", nargs="*", default=[], choices=D.PARTS, help="with --print-entry: parts that will still be run")
    a = p.parse_args(argv)
    if not __debug__:
        sys.exit("refused: python -O removes the checks of this program")
    AR.check_versions()
    if a.print_freeze:
        return print_freeze()
    if a.print_entry:
        if not a.results:
            p.error("--print-entry needs --results")
        line, table, notes = D.proposed_entry(a.results, a.later)
        return print("\n".join(["Complete jobs, counted from the lists of finished units:", *table, "", *(f"Note: {x}" for x in notes), "", "Add this line to the very end of PLAN.md:", "", line]))
    if not a.results or not a.out or not a.predictions:
        p.error("--results, --predictions and --out are needed")
    if a.fast and not a.invented:
        sys.exit("refused: --fast is for rehearsals on invented data only")
    if not 0 <= a.workers <= 12:
        p.error("--workers must be between 0 and 12")
    out, t0 = Path(a.out), time.time()
    if (out / "analysis.json").exists():
        sys.exit("refused: an analysis exists already in this folder; nothing is overwritten")
    before = dict(B.CFG)
    if a.fast:
        B.configure(FAST)
    try:
        with B.Pool(a.workers, a.cache) as pool, tempfile.TemporaryDirectory() as tmp:
            data = D.load(a.results, a.predictions, pool, a.invented)
            say(t0, "all checks passed; analysing " + "; ".join(f"{m}, stream seeds {s}" for m, s in data.seeds.items()) + ("" if data.part_c else ". Part C is not confirmed and is not computed"))
            R = analyse(data, pool, Path(a.cache or tmp) / "tables", a.fast, t0, a.gate_only)
        if not a.invented:
            D.check_frozen_code(D.PLAN.read_text())          # nothing changed or was loaded meanwhile
        say(t0, "written: " + ", ".join(write(out, R)))
    finally:
        B.configure(before)


if __name__ == "__main__":
    main()
