#!/usr/bin/env python3
"""S10 - paired regret contrasts with few clusters: percentile bootstrap beside a Student t interval.

STATUS. Retrospective and descriptive. Added in revision because a referee panel asked for it, after all results it
re-examines were known. The panel had already pointed out that a percentile bootstrap over six clusters is too narrow
(about 86% coverage in its simulation) and that several contrasts described as "excluding zero" include zero under a
t interval; this script is therefore not a blind test. No new rule, panel or cluster definition is introduced.
Everything is conditional on the source checkpoint(s) of each benchmark.

DESIGN. For every contrast listed below, from cluster-level mean gaps (percentage points):
  k                  number of clusters
  gap                cell-weighted mean gap over all cells, as in the source
  gap_equal_weight   unweighted mean of the k cluster gaps. If clusters have equal numbers of cells the two coincide
                     (asserted). They differ only for Office-Home (18 cells: one has fewer records; 3 domains).
  bootstrap95        the stored 95% percentile-bootstrap interval of the source, which resamples whole clusters. Where
                     the source stored none for a unit it is computed here (marked "computed_here", see (e), (f)).
  t95                mean +/- t(k-1, 0.975) * sd / sqrt(k), sd with ddof 1, over the k cluster gaps, EQUAL weights.
                     With unequal cluster sizes it is centred on gap_equal_weight, not on gap.
  verdict            both_exclude_zero / bootstrap_only / neither. An interval excludes zero if both ends are on the
                     same side of zero by more than 1e-9 pp. "t_only" would be reported if it occurred.
A t interval over cluster means assumes roughly normal, independent cluster means. With 3 to 18 clusters that cannot be
checked, corruption types share images, the checkpoint and (for KGA) fitted models, so the t interval is itself only a
reference, not a corrected answer. No interval is adjusted for multiplicity.

SIGN. Comparator minus KGA: positive favours KGA (lower regret or loss). In the contrasts "X minus point rule" the
point rule takes KGA's place: positive favours the point rule. Every record states its definition.

CONTRASTS
 (a) CIFAR-10-C, stored KGA actions, six corruption types: always-adapt and always-freeze. The gaps are the same in
     current_policy_cluster_inference.json and in rule_comparison.json. The two files used other bootstrap seeds for five
     of the six contrasts, so interval ends differ by up to 0.08 pp; the first file's interval is used (it is the one
     printed in the main text and Table S20) and the other one is kept beside it.
 (b) revision_r4_rule_comparison: every rule on the six grid panels (6 types; 3 on ImageNet-C), and the two gates
     calibrated on KGA's own cells.
 (c) s5 (copies not kept together) and s9 (copies kept together): fold-averaged gaps to both fixed policies over six
     types or nine noise-by-severity blocks.
 (d) s7: design D3 on both grids (6 and 15 types), every comparator minus KGA and minus the point rule; D1 and D2
     against the fixed policies.
 (e) s8 parts A, B, C1 and E. The file holds pooled gaps only, so its own functions are called again and the function
     that computes an interval is wrapped to keep the cluster gaps. Part A: 15 checkpoint-by-seed clusters as stored,
     and 12 conditions (not stored before; bootstrap computed here with s8's own function). Part C: the pooled-seed
     study behind Table 11, point rule minus KGA at weights 1, 5 and 20.
 (f) s6: Office-Home, KGA (regressor seed 0) against three fixed policies over 18 cells, 14 candidates and 3 domains.
     Predictions are refitted with s6's functions. For the 3 domains the bootstrap is computed here with s6's class;
     with three units both intervals say very little.
CHECKS. In (a) to (d) the cluster gaps are stored and their mean must equal the stored pooled gap; in (e) and (f) the
recomputed pooled gap must equal the stored one, and so must the bootstrap ends. Tolerance 1e-9 pp everywhere.

SOFTWARE VERSIONS. Parts A to C of s8 refit a regressor, and the paper prints them from a refit with scikit-learn 1.8.0
that is saved in the s8 file. This script checks itself against whichever of the two stored runs matches the installed
version. --refit-only OUT computes only parts A to C and writes them to OUT (run in an installed environment with
scikit-learn 1.8.0); --attach-refit OUT copies that file into the results. The two sets are never mixed.

ZERO COUNTS. If k clusters are treated as independent draws and none contains a false adaptation, the exact one-sided
95% upper limit for the share of clusters with at least one is 1 - 0.05^(1/k). Given for k = 6 and 15, with the number
of corruption types in which the stored KGA actions made at least one false adaptation.

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python3.11 experiments/kbound/revision_r5_paper_support/s10_few_cluster_intervals.py
Writes results/s10_few_cluster_intervals.json only.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
KB = HERE.parent
sys.path.insert(0, str(HERE))
import s6_officehome_rules as s6  # noqa: E402  (guarded main; importing writes nothing)
import s8_other_panels_and_corrections as s8  # noqa: E402  (the same)

RES = HERE / "results"
OUT = RES / "s10_few_cluster_intervals.json"
TOL = 1e-9
CANDS = ("tent", "eata", "sar")
REGRET = "comparator regret minus KGA regret; positive favours KGA"
POINT = "comparator regret minus point-rule regret; positive favours the point rule"


def load(name):
    return json.loads((RES / name).read_text())


def side(ci):
    return "above" if ci[0] > TOL else "below" if ci[1] < -TOL else None


def record(part, panel, contrast, unit, by, gap, ci, source, sizes=None, definition=REGRET, computed_here=False):
    """by: cluster -> mean gap (pp); sizes: cluster -> cells, None if the source states or checks that they are equal."""
    g = np.array(list(by.values()), float)
    k = len(g)
    n = np.ones(k) if sizes is None else np.array([sizes[c] for c in by], float)
    equal = bool((n == n[0]).all())
    mean = float(g.mean())
    assert abs(float((g * n).sum() / n.sum()) - gap) < TOL, (panel, contrast, unit, "pooled gap differs from the stored one")
    if equal:
        assert abs(mean - gap) < TOL
    half = float(stats.t.ppf(0.975, k - 1) * g.std(ddof=1) / np.sqrt(k))
    t = [mean - half, mean + half]
    b, s = side(ci), side(t)
    assert not (b and s and b != s)
    verdict = "both_exclude_zero" if b and s else "bootstrap_only" if b else "t_only" if s else "neither"
    return dict(part=part, panel=panel, contrast=contrast, unit=unit, k=k, definition=definition, gap=float(gap), gap_equal_weight=mean,
                equal_cluster_sizes=equal, bootstrap95=[float(v) for v in ci], bootstrap_source="computed_here" if computed_here else "stored",
                t95=t, bootstrap_excludes_zero=bool(b), t_excludes_zero=bool(s), verdict=verdict,
                favours=None if verdict == "neither" else ("reference" if (b or s) == "above" else "comparator"),
                identical_on_every_cluster=bool(np.abs(g).max() < TOL), clusters_positive=int((g > TOL).sum()),
                clusters_negative=int((g < -TOL).sum()), cluster_gaps={c: float(v) for c, v in by.items()}, source=source)


def pp(x):
    return {k: 100 * v for k, v in x.items()} if isinstance(x, dict) else [100 * v for v in x]


# ---------------------------------------------------------------- (a), (b)
def parts_ab():
    r4 = json.loads((KB / "revision_r4_rule_comparison/rule_comparison.json").read_text())["panels"]
    inf = json.loads((KB / "results/reconciled_panels_v1/current_policy_cluster_inference.json").read_text())["candidates"]
    out, src = [], "revision_r4_rule_comparison/rule_comparison.json"
    for name, p in r4.items():
        rules = {**p["paired"], **{f"{k}, KGA's folds": v["paired"] for k, v in p["sensitivity_kga_folds"].items()}}
        for rule, x in rules.items():
            args = (name, f"{rule} minus KGA", "corruption type", pp(x["per_type"]), 100 * x["rule_minus_kga"], pp(x["ci_type"]))
            if name.startswith("cifar10c") and rule in ("Always Adapt", "Always Freeze"):
                q = inf[name.split("/")[1]]["comparisons"][rule.lower().replace(" ", "_")]
                assert q["family_effects"].keys() == x["per_type"].keys()
                assert all(abs(q["family_effects"][t] - v) < 1e-11 for t, v in x["per_type"].items())
                assert abs(q["point"] - x["rule_minus_kga"]) < 1e-11
                # same gaps and replicates, other bootstrap seed: the ends may differ by Monte Carlo error only
                assert np.abs(np.subtract(pp(q["ci"]), pp(x["ci_type"]))).max() < 0.1 and side(pp(q["ci"])) == side(pp(x["ci_type"]))
                r = record("a", *args[:-1], pp(q["ci"]), "results/reconciled_panels_v1/current_policy_cluster_inference.json; " + src)
                out.append(dict(r, bootstrap95_in_rule_comparison=pp(x["ci_type"])))
            else:
                out.append(record("b", *args, src))
    return out


# ---------------------------------------------------------------- (c)
def part_c():
    out = []
    for file, copies in (("s5_fold_assignment_sensitivity.json", "copies not kept together"), ("s9_duplicate_cells.json", "copies kept together")):
        for name, p in load(file)["panels"].items():
            for pol, g in p["fold_averaged_gaps"].items():
                g = g["coarse"]
                out.append(record("c", f"{name}, fold-averaged, {copies}", f"{pol} minus KGA", "corruption type" if name.startswith("cifar") else "noise type x severity",
                                  pp(g["unit_gaps"]), 100 * g["gap"], pp(g["ci95"]), f"results/{file}"))
                old = p.get("block_interval_check")
                if old:  # s9 had already computed this t interval for the ImageNet-C blocks
                    assert np.abs(np.subtract(pp(old[pol]["copies_together"]["student_t95"]), out[-1]["t95"])).max() < TOL
    return out


# ---------------------------------------------------------------- (d)
def part_d():
    out, src = [], "results/s7_unseen_type_designs.json"
    for name, p in load("s7_unseen_type_designs.json")["panels"].items():
        for ref, key, definition in (("KGA", "gap_comparator_minus_kga", REGRET), ("point rule", "gap_comparator_minus_point_rule", POINT)):
            for D in ("D3", "D1", "D2"):
                for rule, g in p[key][D].items():
                    if D == "D3" or (ref == "KGA" and rule in ("always_adapt", "always_freeze")):
                        out.append(record("d", f"{name}, {D}", f"{rule} minus {ref}", "corruption type", g["by_type"], g["gap_pp"],
                                          g["types"]["ci95"], src, definition=definition))
    return out


# ---------------------------------------------------------------- (e)
def keep_clusters():
    """Wrap s8's interval function so that each stored gap also carries its cluster gaps, sizes and per-cell differences."""
    plain = s8.boot

    def boot(d, labels):
        o, u = plain(d, labels), np.asarray(labels).astype(str)
        names = sorted(set(u.tolist()))
        return dict(o, by={c: float(d[u == c].mean()) for c in names}, sizes={c: int((u == c).sum()) for c in names}, d=d, labels=u)
    s8.boot = boot
    return plain


def rxrx1_rows():
    """Scored RxRx1 rows in the order in which s8.part_a concatenates them: (candidate, checkpoint) sorted, then file order."""
    data = {}
    for ms in range(3):
        for r in s8.read(s8.CANON / f"source/rxrx1/modelseed{ms}.json")["records"]:
            data.setdefault((r["candidate"], ms), []).append(r)
    return [(c, f"{ms}-{r['seed']}", "|".join(r[f] for f in ("comp", "regime", "aggr"))) for (c, ms), rows in sorted(data.items()) for r in rows if r["seed"] >= 5]


def check(new, old, what):
    assert abs(new["gap"] - old["gap"]) < TOL and np.abs(np.subtract(new["ci"], old["ci"])).max() < TOL, (what, new["gap"], old["gap"], new["ci"], old["ci"])


def part_e(refit_only):
    stored = load("s8_other_panels_and_corrections.json")
    runs = [stored, stored["parts_ABC_in_other_environment"]]
    match = [r for r in runs if r and r["runtime"]["scikit_learn"] == sklearn.__version__]
    assert match, "no stored s8 run with the installed scikit-learn version"
    ref, version = match[0], f"scikit-learn {sklearn.__version__}"
    plain, out, src = keep_clusters(), [], "results/s8_other_panels_and_corrections.json"
    auth = s8.read(s8.CANON / "canonical_panel_results.json")
    with ProcessPoolExecutor(s8.WORKERS) as pool:
        A, B, C = s8.part_a(auth, pool), s8.part_b(auth, pool), s8.part_c(auth, pool)
    rows = rxrx1_rows()
    assert len({r[2] for r in rows}) == 12
    sets = [("six candidates pooled", A["pooled"], ref["A_rxrx1"]["pooled"], lambda c: True),
            ("without online SAR", A["without_online_sar"], ref["A_rxrx1"]["without_online_sar"], lambda c: c != "sar_online")]
    sets += [(c, o, ref["A_rxrx1"]["per_candidate"][c], lambda x, c=c: x == c) for c, o in A["per_candidate"].items()]
    for label, o, old, keep in sets:
        sel = [r for r in rows if keep(r[0])]
        for rule, g in o["gaps"].items():
            g = g["checkpoint_x_stream_seed"]
            check(g, old["gaps"][rule]["checkpoint_x_stream_seed"], ("A", label, rule))
            assert g["labels"].tolist() == [r[1] for r in sel]
            name = (f"RxRx1, {label}, {version}", f"{rule} minus KGA")
            out.append(record("e", *name, "checkpoint x stream seed", g["by"], g["gap"], g["ci"], src, g["sizes"]))
            h = s8.boot(g["d"], [r[2] for r in sel])
            out.append(record("e", *name, "condition", h["by"], h["gap"], h["ci"], src, h["sizes"], computed_here=True))
    for design in ("B1_protocol_K", "B2_crossfit_five_seeds", "B3_archived_decisions"):
        for c, o in B[design].items():
            for rule, g in o["gaps"].items():
                g = g["base_condition"]
                check(g, ref["B_cifar101"][design][c]["gaps"][rule]["base_condition"], ("B", design, c, rule))
                out.append(record("e", f"CIFAR-10.1/{c}, {design}, {version}", f"{rule} minus KGA", "base condition", g["by"], g["gap"], g["ci"], src, g["sizes"]))
    for c in CANDS:
        name = f"cifar10c/{c}"
        for arm, by_w in C["C1_pooled_seed_study"][name]["gaps"].items():
            for w, g in by_w.items():
                g = g["point_rule"]
                check(g, ref["C_harm_weights"]["C1_pooled_seed_study"][name]["gaps"][arm][w]["point_rule"], ("C", name, arm, w))
                out.append(record("e", f"{name}, pooled-seed study, type held out, {version}", f"point_rule minus {arm}, harm weight {w}", "corruption type", g["by"], g["gap"],
                                  g["ci"], src, g["sizes"], definition="point-rule loss minus KGA loss at the stated harm weight; positive favours KGA"))
    if not refit_only:
        E = s8.part_e(auth)
        for v in ("E1_saved_decisions", "E2_functions_on_current_records", "E3_as_described_in_words"):
            for c, o in E[v].items():
                for rule in ("POEM_named_rule", "AETTA_named_rule"):
                    g = o["gaps"][rule]["corruption_type"]
                    check(g, stored["E_scalar_rules"][v][c]["gaps"][rule]["corruption_type"], ("E", v, c, rule))
                    out.append(record("e", f"cifar10c/{c}, {v}", f"{rule} minus KGA", "corruption type", g["by"], g["gap"], g["ci"], src, g["sizes"]))
    s8.boot = plain
    return out


# ---------------------------------------------------------------- (f)
def part_f():
    out, src, stored = [], "results/s6_officehome_rules.json", load("s6_officehome_rules.json")["designs"]
    for design in s6.DESIGNS:
        recs, B, stat, _ = s6.static_rules(s6.blocks(design))
        kga = []
        for dev, t in s6.blocks(design):  # as s6.predict, regressor seed 0
            m = s6.fit([r for r in dev if r["seed"] == 0], 0)
            X, Y = s6.XY([r for r in dev if r["seed"] == 1])
            kga += list(m.predict(s6.XY(t)[0]) - s6.radius(np.abs(m.predict(X) - Y)) > 0)
        kga = np.array(kga, bool)
        units = {"cells18": ("domain", "comp", "regime"), "cand": ("candidate",), "domain": ("domain",)}
        for c in ("freeze", "adapt", "fixed"):
            d, old = B * kga - B * stat[c], stored[design]["subsets"]["all"]["gaps"][f"kga vs {c}"]
            assert abs(100 * d.mean() - old["gap_pp"]) < TOL
            for u, keys in units.items():
                b = s6.Boot([tuple(r[k] for k in keys) for r in recs])
                ci, total = b(d), np.bincount(b.inv, weights=d, minlength=len(b.lab))
                by = {str(l): float(100 * s / n) for l, s, n in zip(b.lab, total, b.size, strict=True)}
                if u == "domain":
                    assert all(abs(by[k] - v) < TOL for k, v in old["by_domain_pp"].items())
                else:
                    assert np.abs(np.subtract(ci, old[f"ci95_{u}"])).max() < TOL
                out.append(record("f", f"officehome/{design}", {"freeze": "always_freeze", "adapt": "always_adapt", "fixed": "fixed policy per candidate"}[c] + " minus KGA",
                                  {"cells18": "domain x composition x regime", "cand": "candidate", "domain": "domain"}[u], by, old["gap_pp"], ci, src,
                                  {str(l): int(n) for l, n in zip(b.lab, b.size, strict=True)}, computed_here=u == "domain"))
    return out


# ---------------------------------------------------------------- zero counts
def zero_counts():
    auth = s8.read(s8.CANON / "canonical_panel_results.json")
    types = {}
    for c in CANDS:
        d = s8.canonical("cifar10c", c, auth)
        bad = (d["act"] == "ADAPT") & (d["B"] <= 0)
        by = {t: int(bad[d["type"] == t].sum()) for t in np.unique(d["type"]).tolist()}
        types[c] = dict(false_adaptations=int(bad.sum()), types=len(by), types_with_at_least_one=sum(v > 0 for v in by.values()), by_type=by)
    panels = load("s7_unseen_type_designs.json")["panels"]
    return dict(formula="1 - 0.05**(1/k), exact one-sided 95% upper limit for zero of k independent clusters",
                upper_limit={str(k): 1 - 0.05 ** (1 / k) for k in (6, 15)}, stored_assignment_cifar10c=types,
                false_adaptations_under_D3={n: dict(types=p["n_types"], false_adaptations=p["designs"]["D3"]["false_adapt"]) for n, p in panels.items()})


def environment():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__,
                system=platform.system(), machine=platform.machine())


def show(rows):
    for r in rows:
        star = {"both_exclude_zero": "**", "bootstrap_only": "* ", "neither": "  "}.get(r["verdict"], "t ")
        print(f"({r['part']}) {star} {r['panel'][:74]:74s} {r['contrast'][:48]:48s} k={r['k']:2d} {r['gap']:+8.3f} "
              f"boot [{r['bootstrap95'][0]:+.3f}, {r['bootstrap95'][1]:+.3f}]  t [{r['t95'][0]:+.3f}, {r['t95'][1]:+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-only", metavar="OUT")
    ap.add_argument("--attach-refit", metavar="FILE")
    a = ap.parse_args()
    t0 = time.time()
    if a.refit_only:
        rows = part_e(True)
        show(rows)
        Path(a.refit_only).write_text(json.dumps(dict(environment=environment(), contrasts=rows)) + "\n")
        return
    rows = parts_ab() + part_c() + part_d() + part_e(False) + part_f()
    other = json.loads(Path(a.attach_refit).read_text()) if a.attach_refit else None
    ids = [(r["panel"], r["contrast"], r["unit"]) for r in rows + (other["contrasts"] if other else [])]
    assert len(ids) == len(set(ids))
    count = {p: {v: sum(r["part"] == p and r["verdict"] == v for r in rows) for v in ("both_exclude_zero", "bootstrap_only", "neither", "t_only")} for p in "abcdef"}
    zero = zero_counts()
    show(rows)
    if other:
        print("\n----- s8 parts A to C, refit with scikit-learn", other["environment"]["scikit_learn"])
        show(other["contrasts"])
    print("\n", json.dumps(count), "\n", json.dumps(zero, indent=1))
    OUT.write_text(json.dumps(dict(
        analysis="s10_few_cluster_intervals",
        status="retrospective; added in revision because a referee panel asked for it, after the results were known",
        units="percentage points", environment=environment(),
        t_interval="mean of the k cluster gaps (equal weights) +/- t(k-1, 0.975) sd / sqrt(k); a reference that assumes roughly normal, independent cluster means",
        exclusion_tolerance_pp=TOL, bootstrap="percentile, whole clusters; replicates and seeds as in each source (s8: 20,000, seed 20260827; s6: 10,000, seed 20261227)",
        verdict_counts_by_part=count, zero_count=zero, not_available=[], contrasts=rows, s8_parts_ABC_in_other_environment=other), indent=1) + "\n")
    print(f"run time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
