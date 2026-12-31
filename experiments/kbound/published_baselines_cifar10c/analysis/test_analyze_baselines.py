"""Tests of analyze_baselines.py. No result of the published-baselines run is used.

    nice -n 10 python3.11 -m pytest -q -p no:cacheprovider analysis/test_analyze_baselines.py

The end-to-end records are INVENTED: accuracies, features and draw hashes are the NVIDIA records of the original checkpoint
from the replication run, and the scores are made up. They exist in a temporary folder only.
"""
import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_baselines as M  # noqa: E402

AR = M.AR
STORED = M.KB / "replication_cifar10c_sources/results/analysis.json"


# ---------------------------------------------------------------- the rules on small cases
def test_names():
    assert M.PRIMARY == ["ac", "doc", "atc_mc_ts", "atc_ne_ts", "cot_ts", "nuc_t04", "aetta"]
    assert set(M.PRIMARY) | set(M.SECONDARY) == set(M.PUB.KEYS) and len(M.PUB.KEYS) == 14


def test_native():
    assert M.native(np.array([0.1, 0.0, -0.1, np.nan, 1e-12])).tolist() == [True, False, False, False, True]


def test_difference_not_finite():
    ids = np.array(["a", "b", "c", "d"])
    pairs = [(0.5, 0.7), (float("nan"), 0.7), (float("inf"), float("inf")), (0.5, float("inf"))]
    D = M.difference(dict(ids=ids), {i: {"scores": {"f0": {"ac": x}, "fa": {"ac": y}}} for i, (x, y) in zip(ids, pairs)}, "ac")
    assert D[0] == pytest.approx(0.2) and np.isnan(D[1:]).all() and M.native(D).tolist() == [True, False, False, False]


def test_threshold():
    D = np.arange(1, 21) / 100                          # 0.01 ... 0.20
    B = np.where(D > 0.095, 0.1, -0.1)                  # the 11 cells from 0.10 help, the 9 below harm
    # one harmful cell among 12 is 8.3%, two among 13 are 15.4%
    assert M.threshold(D, B) == 0.09
    assert M.threshold(D, -np.ones(20)) == np.inf       # nothing acceptable: never adapt
    assert M.threshold(D, np.ones(20)) == 0.01
    assert M.threshold(D, np.zeros(20)) == 0.01         # the search counts B < 0 only, as in the paper
    assert M.threshold(np.append(D, np.nan), np.append(B, -1.0)) == 0.09
    assert M.threshold(np.full(3, np.nan), np.ones(3)) == np.inf
    # exactly 10% is allowed; and a larger set is taken although a smaller one fails
    assert M.threshold(np.arange(10.0), np.array([-1.0] + [1.0] * 9)) == 0.0
    assert M.threshold(np.arange(10.0), np.array([1.0] * 9 + [-1.0])) == 0.0


def test_calibrated():
    D = np.array([0.1, 0.2, 0.3, 0.1, 0.2, np.nan])
    B = np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    one = np.array([True] * 3 + [False] * 3)
    adapt, tau = M.calibrated(D, B, [(one, ~one), (~one, one)])
    assert tau == [0.1, 0.2]                            # equality with the threshold is ADAPT; NaN is FREEZE
    assert adapt.tolist() == [True, True, True, False, True, False]
    adapt, tau = M.calibrated(D, -np.ones(6), [(one, ~one), (~one, one)])
    assert tau == [np.inf, np.inf] and not adapt.any()


def small_panel(k, types=("a", "b")):
    n = len(k)
    a0 = np.full(n, 0.5)
    return dict(a0=a0, aa=a0 + np.asarray(k) / 2000, type=np.repeat(types, n // len(types)))


def test_judge():
    d = small_panel([20, -10, 0, 40])                   # images of 2,000
    zero = np.zeros(4, int)
    x = M.judge(d, np.array([True, True, True, False]), zero, 1)
    assert (x["adapt"], x["freeze"], x["wrong_adapt"], x["regret_images"]) == (3, 1, 2, 50)
    assert x["regret_pp"] == pytest.approx(100 * 50 / 2000 / 4)
    assert x["minus_kga"]["pp"] == pytest.approx(x["regret_pp"])
    assert M.judge(d, np.ones(4, bool), zero, 1)["regret_images"] == 10
    assert M.judge(d, np.zeros(4, bool), zero, 1)["regret_images"] == 60


def test_resolved_needs_both_intervals():
    iv = dict(mean_of_type_means_pp=1.0, bootstrap95_pp=[0.1, 2.0], t95_pp=[-0.1, 2.1], bootstrap_seed=1, resolved=True, t_interval_agrees=False, by_type_pp={})
    assert M.interval(iv)["verdict"] == "not resolved"
    assert M.interval(dict(iv, t_interval_agrees=True))["verdict"] == "KGA has lower regret"
    assert M.interval(dict(iv, t_interval_agrees=True, bootstrap95_pp=[-2, -1]))["verdict"] == "KGA has higher regret"


# ---------------------------------------------------------------- records of the right layout, with invented scores
@pytest.fixture(scope="session")
def nvidia():
    src = AR.Source(M.REPLICATION)
    return [r for s in M.SEEDS for r in AR.read_block(src, "M0", s, False)]


def build(folder, records, seed_filter=lambda s: True, extra=None):
    """A results zip as package_results.py makes it: records, manifests, MANIFEST.json."""
    _, fixed = M.bundle_reference()
    # the launcher leaves the cells of its self-test in the results folder, and package_results.py packs them too
    files = {AR.MARKER: b"invented scores\n", "self_test/whole/records/original/seed1/cells.jsonl": b"{}\n", **(extra or {})}
    for s in filter(seed_filter, M.SEEDS):
        files[AR.block_path("M0", s)] = "".join(json.dumps(r) + "\n" for r in records if r["stream_seed"] == s).encode()
        files[AR.block_path("M0", s, "manifest.json")] = json.dumps(dict(fixed=fixed, sessions=[])).encode()
    n = sum(f.count(b"\n") for k, f in files.items() if k.startswith("records/original/") and k.endswith("cells.jsonl"))
    manifest = dict(status="COMPLETE" if n == 6480 else "INCOMPLETE", records=n, files=[dict(file=k, bytes=len(v), sha256=hashlib.sha256(v).hexdigest()) for k, v in files.items()])
    path = folder / "results.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)
        z.writestr("MANIFEST.json", json.dumps(manifest))
    return path


@pytest.fixture(scope="session")
def invented(nvidia):
    """ac: the true accuracies (a perfect estimator). ac_ts: their negative (always wrong). doc: always favours the adapted model. cot_ts: always the frozen one.
    aetta: perfect, but not finite in three cells of each adapter. The others: accuracy plus noise."""
    rng, out = np.random.default_rng(1), []
    for r in nvidia:
        r = dict(copy.deepcopy(r), invented=True)
        a, b = r["a0"], r["a_adapted"]
        f0, fa = ({k: v + float(e) for k, e in zip(M.PUB.KEYS, rng.normal(0, .02, 14))} for v in (a, b))
        f0.update(ac=a, ac_ts=-a, doc=0.1, cot_ts=0.2, aetta=a)
        fa.update(ac=b, ac_ts=-b, doc=0.2, cot_ts=0.1, aetta=float("nan") if r["stream_seed"] == 0 and r["condition"] in M.CONDITIONS[:3] else b)
        r["scores"] = dict(f0=f0, fa=fa, src_f0={}, src_fa={})
        out.append(r)
    return out


@pytest.fixture(scope="session")
def done(invented, tmp_path_factory):
    t = tmp_path_factory.mktemp("run")
    path = build(t, invented)
    M.main(["--results", str(path), "--out", str(t / "out"), "--invented"])
    return path, t / "out", json.loads((t / "out/analysis.json").read_text())


def test_gate_reproduces_the_stored_numbers(done):
    """The accuracies and features of the invented zip are the NVIDIA records of the original checkpoint, so the refitted gate
    must give the numbers of the replication analysis (panels, M0, primary) exactly."""
    stored = json.loads(STORED.read_text())["panels"]["M0"]
    for a in M.ADAPTERS:
        got, want = done[2]["adapters"][a], stored[a]["primary"]
        g = got["baselines"]
        assert (g["kga"]["adapt"], g["kga"]["freeze"], g["kga"]["abstain"], g["kga"]["wrong_adapt"]) == (want["adapt"], want["freeze"], want["abstain"], want["false_adapt"])
        assert (g["point_rule"]["adapt"], g["point_rule"]["wrong_adapt"]) == (want["point_rule_adapt"], want["point_rule_false_adapt"])
        assert got["kga_inclusion_pct"] == want["inclusion_pct"]
        for c in M.BASE:
            assert g[c]["regret_images"] == want["regret_images"][c]
        for c in ("always_adapt", "always_freeze"):
            assert got["intervals_with_the_seeds_of_the_main_panel"][c]["bootstrap95_pp"] == want["intervals"][c]["bootstrap95_pp"]
            assert g[c]["minus_kga"]["t95_pp"] == want["intervals"][c]["t95_pp"]


def test_end_to_end_known_answers(done, invented):
    R = done[2]
    assert R["status"] == "COMPLETE" and R["invented"] and R["cells_found"] == 6480
    for a in M.ADAPTERS:
        e, b = R["adapters"][a]["estimators"], R["adapters"][a]["baselines"]
        assert e["ac"]["native"]["regret_images"] == 0 and e["ac"]["native"]["wrong_adapt"] == 0
        assert e["ac"]["native"]["minus_kga"]["pp"] == pytest.approx(-b["kga"]["regret_pp"])
        k = np.array([round(2000 * r["a_adapted"]) - round(2000 * r["a0"]) for r in invented if r["method"] == a])
        assert e["ac_ts"]["native"]["regret_images"] == np.abs(k).sum() == b["always_adapt"]["regret_images"] + b["always_freeze"]["regret_images"]
        assert e["ac_ts"]["native"]["adapt"] - (k < 0).sum() <= (k == 0).sum() and e["ac_ts"]["native"]["wrong_adapt"] == e["ac_ts"]["native"]["adapt"]
        for x, y in (("doc", "always_adapt"), ("cot_ts", "always_freeze")):
            assert e[x]["native"] == b[y]
        lost = [r for r in invented if r["method"] == a and r["stream_seed"] == 0 and r["condition"] in M.CONDITIONS[:3]]
        assert e["aetta"]["cells_not_finite"] == 3
        assert e["aetta"]["native"]["regret_images"] == sum(max(round(2000 * r["a_adapted"]) - round(2000 * r["a0"]), 0) for r in lost)
        for k in M.PUB.KEYS:
            assert len(e[k]["calibrated_type_left_out"]["thresholds"]) == 6 and len(e[k]["calibrated_kga_folds"]["thresholds"]) == 25
    for q in R["agreement"]["replication_run"]["by_adapter_and_seed"].values():
        assert all(x["share_identical_B"] == 1 and x["cells"] == 432 for x in q.values())
    assert R["agreement"]["original_records"]["reference_cells"] == 5616


def test_calibrated_recomputed_independently(done, invented):
    """Plain loops for one estimator and both fold schemes; the folds of scheme (b) are built by kga_folds of rule_comparison.py."""
    a, key = "eata", "nuc_t04"
    rec = [r for r in invented if r["method"] == a]
    D = np.array([r["scores"]["fa"][key] - r["scores"]["f0"][key] for r in rec])
    B, typ = np.array([r["B"] for r in rec]), np.array([r["condition"].split("|")[0] for r in rec])
    seed = np.array([r["stream_seed"] for r in rec])
    ids = np.array([f"{a}|seed={r['stream_seed']}|condition={r['condition']}" for r in rec])
    def tau(dv):
        best = np.inf
        for t in sorted(set(D[dv].tolist()), reverse=True):
            acc = [b for x, b in zip(D[dv], B[dv]) if x >= t]
            if sum(b < 0 for b in acc) <= 0.10 * len(acc):
                best = t
        return best
    p, r = np.zeros(len(rec)), np.zeros(len(rec))
    for s in M.SEEDS:
        m = seed == s
        q = AR.controlled_grid_crossfit(np.array([x["Z"] for x in rec])[m], B[m], sample_ids=ids[m].tolist())
        p[m], r[m] = q.prediction, q.radius
    b = M.R4.kga_folds(dict(seed=seed, ids=ids, B=B, r=r))
    k = np.array([round(2000 * x["a_adapted"]) - round(2000 * x["a0"]) for x in rec])
    for name, folds in (("calibrated_type_left_out", [(typ == t, typ != t) for t in np.unique(typ)]), ("calibrated_kga_folds", b)):
        adapt = np.zeros(len(rec), bool)
        for te, dv in folds:
            adapt[te] = D[te] >= tau(dv)
        got = done[2]["adapters"][a]["estimators"][key][name]
        assert (got["adapt"], got["wrong_adapt"]) == (adapt.sum(), (adapt & (k <= 0)).sum())
        assert got["regret_images"] == np.where(adapt, np.maximum(-k, 0), np.maximum(k, 0)).sum()


def test_outputs(done, tmp_path):
    out = done[1]
    assert sorted(p.name for p in (out / "tables").iterdir()) == ["tab_other_forms_gaps.tex", "tab_other_forms_regret.tex", "tab_primary_gaps.tex", "tab_primary_regret.tex"]
    for p in out.rglob("*"):
        if p.is_file():
            t = p.read_text()
            assert not AR.LOCAL_PATH.search(t)
            assert "invented" in t.lower()
            assert p.suffix == ".json" or "nan" not in re.sub(r"[a-z]nan|nan[a-z]", "", t.lower())
    with pytest.raises(SystemExit, match="exists already"):
        M.main(["--results", str(done[0]), "--out", str(out), "--invented"])
    if shutil.which("pdflatex") is None:
        pytest.skip("no pdflatex")
    tabs = "\n".join(rf"\begin{{table}}\scriptsize\setlength{{\tabcolsep}}{{3pt}}\setbox0=\hbox{{\input{{{p.name}}}}}\typeout{{WIDTH {p.name} \the\wd0\space of \the\textwidth}}\box0\end{{table}}\clearpage" for p in sorted((out / "tables").iterdir()))
    for p in (out / "tables").iterdir():
        shutil.copy(p, tmp_path)
    shutil.copy(out / "paper_sentences.tex", tmp_path)
    (tmp_path / "t.tex").write_text(r"\documentclass[11pt]{article}\usepackage[margin=1in]{geometry}\usepackage{booktabs,xcolor}\newcommand{\rev}[1]{{\color{blue}#1}}\begin{document}" + tabs + r"\input{paper_sentences.tex}\end{document}")
    q = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp_path, capture_output=True, text=True)
    assert q.returncode == 0, q.stdout[-1500:]
    widths = re.findall(r"WIDTH (\S+?) ([\d.]+)pt ?of ([\d.]+)pt", q.stdout.replace("\n", ""))
    assert len(widths) == 4
    for name, w, full in widths:
        assert float(w) <= float(full), (name, w, full)


# ---------------------------------------------------------------- refusals
def refused(records, tmp_path, words, *flags, **kw):
    with pytest.raises(SystemExit, match=words):
        M.main(["--results", str(build(tmp_path, records, **kw)), "--out", str(tmp_path / "o"), "--invented", *flags])
    assert not (tmp_path / "o").exists()


def test_refuses_missing_twice_absent(invented, tmp_path):
    refused(invented[1:], tmp_path, r"INCOMPLETE \(6479 of 6480")
    refused(invented + invented[:1], tmp_path, "present twice")
    r = copy.deepcopy(invented[0])
    del r["scores"]["fa"]["cot"]
    refused([r] + invented[1:], tmp_path, r"score absent: fa\.cot")
    refused([dict(invented[0], draw_sha="0")] + invented[1:], tmp_path, "wrong stream")
    refused(invented, tmp_path, "not planned", extra={"records/original/seed9/cells.jsonl": b"{}\n"})
    refused([dict(invented[0], device="cpu")] + invented[1:], tmp_path, "NVIDIA")
    lost = [dict(r, scores=dict(r["scores"], fa=dict(r["scores"]["fa"], nuc=float("nan")))) if r["stream_seed"] == 2 else r for r in invented]
    refused(lost, tmp_path, r"stream seed 2: finite in no record: fa\.nuc")


def test_refuses_damage_and_unmarked(done, tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(done[0]) as a, zipfile.ZipFile(bad, "w") as b:
        for n in a.namelist():
            b.writestr(n, a.read(n).replace(b"cifar10c", b"cifar10d", 1) if n.endswith("seed3/cells.jsonl") else a.read(n))
    with pytest.raises(SystemExit, match="damaged"):
        M.main(["--results", str(bad), "--out", str(tmp_path / "o"), "--invented"])
    with pytest.raises(SystemExit, match="marked as invented"):
        M.main(["--results", str(done[0]), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="field absent"):       # the made-up records of the bundle tests lack fields
        M.main(["--results", str(M.STUDY / "test_out/made_up/drive/kbound_published_baselines_results.zip"), "--out", str(tmp_path / "o")])


def test_real_runner_records_pass_the_field_checks():
    """Two cells made by the runner of the bundle (CPU, 10 dropout passes): only the device and the missing cells are objected to."""
    f = M.STUDY / "test_out/unpacked_run"
    draws, fixed = M.bundle_reference()
    rec = AR.read_block(AR.Source(f), "M0", 1, False)
    man = json.loads((f / "records/original/seed1/manifest.json").read_text())
    missing, bad, never = M.check_job(rec, man, 1, draws, fixed)
    assert missing == 1294 and never == [] and len(bad) == 2 and all("NVIDIA" in b for b in bad)


def test_allow_incomplete(invented, tmp_path):
    path = build(tmp_path, invented[:-1])
    M.main(["--results", str(path), "--out", str(tmp_path / "o"), "--invented", "--allow-incomplete"])
    R = json.loads((tmp_path / "o/analysis.json").read_text())
    assert R["status"] == "INCOMPLETE" and R["stream_seeds"] == [0, 1, 2, 3] and R["adapters"]["tent"]["cells"] == 1728
    assert "INCOMPLETE" in (tmp_path / "o/RESULTS.md").read_text() and "INCOMPLETE" in (tmp_path / "o/tables/tab_primary_regret.tex").read_text()


def test_cells_with_a_feature_not_finite(invented):
    """Such a cell is ABSTAIN for KGA, calibrates nothing in scheme (b), and is still scored once by the estimators."""
    rec = copy.deepcopy([r for r in invented if r["stream_seed"] == 0])
    rec[0]["Z"][3] = float("nan")
    with AR.Pool(0) as pool:
        x = M.analyse_adapter(rec, rec[0]["method"], [0], pool)
    assert x["cells_feature_not_finite"] == 1 and x["cells"] == 432 and x["estimators"]["ac"]["calibrated_kga_folds"]["adapt"] + x["estimators"]["ac"]["calibrated_kga_folds"]["freeze"] == 432
