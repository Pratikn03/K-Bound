"""The whole program on INVENTED records (c100_invented.py), and everything it must refuse. No result of the run is used.

    nice -n 10 python3.11 -m pytest -q -p no:cacheprovider analysis/test_analyze_cifar100c.py
"""
import hashlib
import io
import json
import re
import shutil
import subprocess
import zipfile

import analyze_cifar100c as A
import c100_base as B
import c100_data as D
import c100_invented as I
import numpy as np
import pytest

M1, M2 = B.MODELS
ODD = [(M1, 0, B.CONDITIONS[3], "tent"), (M1, 1, B.CONDITIONS[500], "tent"), (M1, 1, B.CONDITIONS[41], "frozen")]


def run(results, predictions, out, *flags):
    A.main(["--results", str(results), "--predictions", *map(str, predictions), "--out", str(out), "--invented", *flags])


@pytest.fixture(scope="session")
def done(tmp_path_factory):
    """Two stream seeds of both models with all extra parts: an incomplete grid, analysed with small fits."""
    t = tmp_path_factory.mktemp("whole")
    r, p = I.make(t / "zips", seeds=(0, 1), seeds_two=(0, 1), not_finite=ODD)
    run(r, p, t / "out", "--fast", "--workers", "2")
    return r, p, t / "out", json.loads((t / "out/analysis.json").read_text())


@pytest.fixture(scope="session")
def small(tmp_path_factory):
    """One stream seed of the first model, no extra parts."""
    return I.make(tmp_path_factory.mktemp("small"), seeds=(0,), parts=())


def cells(zip_file, model, method):
    with zipfile.ZipFile(zip_file) as z:
        return [r for s in (0, 1) for r in map(json.loads, z.read(f"records/{model}/seed{s}/cells.jsonl").splitlines()) if r["method"] == method]


# ---------------------------------------------------------------- known answers
def test_scores_with_known_answers(done):
    """'ac' is the true accuracy, 'doc' always favours the adapted model, 'cot_ts' never does, 'ac_ts' is always wrong."""
    for m in B.MODELS:
        X = done[3]["model_results"][m]
        for c in B.CANDS:
            k = np.array([r["ka"] - r["k0"] for r in cells(done[0], m, c)])
            main, second, G = X["methods"]["main"][c], X["methods"]["second"][c], X["gate"][c]["designs"]["D1"]["rules"]
            assert (main["Average confidence"]["native"]["false_adapt"], main["Average confidence"]["native"]["regret_images"]) == (0, 0)
            assert second["Average confidence, fitted temperature"]["native"]["regret_images"] == np.abs(k).sum() == G["always_adapt"]["regret_images"] + G["always_freeze"]["regret_images"]
            for name, rule in (("Difference of confidences", "always_adapt"), ("COT, fitted temperature", "always_freeze")):
                assert all(main[name]["native"][f] == G[rule][f] for f in ("adapt", "false_adapt", "regret_images", "harm_pp"))
            assert G["always_adapt"]["false_adapt"] == (k <= 0).sum() and G["always_freeze"]["regret_images"] == np.maximum(k, 0).sum()
            assert set(main) >= {A.M.ALINE_MAIN, A.M.MONITOR, "AETTA", "MORPHEUS-style, entropy", "MORPHEUS-style, geometry (appendix)", "MORPHEUS-style, geometry (text)"} and len(main) == 12


def test_cells_that_are_not_finite(done):
    q = done[3]["model_results"][M1]
    d = q["gate"]["tent"]["designs"]
    assert all(d[x]["cells"] == 1920 and d[x]["cells_without_prediction"] == 2 for x in A.G.DESIGNS) and q["gate"]["sar"]["designs"]["D1"]["cells_without_prediction"] == 0
    # the AETTA score is lost in three cells for Tent (two of its own, one of the frozen model) and in one for the others
    assert [q["methods"]["main"][c]["AETTA"]["native"]["cells_not_finite"] for c in B.CANDS] == [3, 1, 1]
    assert len(done[3]["info"]["observations"][M1]["tent"]["feature_not_finite"]) == 2 and done[3]["info"]["observations"][M1]["sar"]["of_these_no_reliable_image_in_any_step"] == 30


def test_ranking_cuts_and_counts(done):
    for m in B.MODELS:
        X = done[3]["model_results"][m]
        for c in B.CANDS:
            for tag, x in (("a", "D3"), ("b", "D1"), ("group folds", "D1-group")):
                assert all(r[f"ranking cut ({tag})"]["adapt"] == X["gate"][c]["designs"][x]["adapt"] for r in X["methods"]["main"][c].values())
        n = sum(sum(v.values()) for v in X["methods"]["counts"]["main"].values())
        assert n == sum(len(r["against"]) for by in X["methods"]["main"].values() for rows in by.values() for r in rows.values())


def test_an_incomplete_run_is_named(done):
    R = done[3]
    assert R["info"]["part_states"] == {**dict.fromkeys(("R0", "R5", "R5p", "R5x", "R3", "R6"), "COMPLETE"), **dict.fromkeys(("R1", "R1p", "R1a", "R2", "R2p", "R2a"), "INCOMPLETE"), **dict.fromkeys(("R7", "R7p", "R7a"), "NOT_RUN")}
    v = R["model_results"][M1]["verdicts"]
    assert all(q["provisional"] and q["verdict"] != "replicated" for by in v.values() for q in by.values()) and "cag" not in R["model_results"][M1]
    text = (done[2] / "RESULTS.md").read_text()
    assert "NOT RUN, or not complete and so not analysed: R1, R1p, R2, R1a, R7, R2p, R7p, R2a, R7a" in text and "R7 (grid, VGG-16, stream seeds 3 and 4): not run" in text and "it was not computed" in text
    assert "R1 (grid, ResNet-18, stream seeds 0 to 4): not complete, 2 of 5 jobs; its complete stream seeds are read, and every verdict is provisional" in text and "PROVISIONAL: ResNet-18 has 2 of 5 stream seeds" in text
    words = (done[2] / "paper_sentences.tex").read_text()
    assert "Planned, but not run or not complete at this reading: R7 (grid, VGG-16, stream seeds 3 and 4)" in words and "no fair test of POEM; it must be read with the other five rates" in words
    assert R["joint"]["stream_seeds"] == [0, 1] and len(R["joint"]["transfer"]["rows"]["tent"]) == 6 and set(R["joint"]["h66"]) == set(B.MODELS)
    L = R["model_results"][M1]["long_streams"]
    assert len(L["rates_poem"]["severity 5"]) == 12 and len(L["rates_other"]["severity 5"]) == 18 and L["main"]["severity 5"]["POEM, rate 0.001"]["online"]["conditions"] == 75 and len(L["aline"]) == 48 and "long_streams" not in R["model_results"][M2]


def test_outputs(done, tmp_path):
    out, files = done[2], [p for p in done[2].rglob("*") if p.is_file()]
    for p in files:
        t = p.read_text()
        assert not B.AR.LOCAL_PATH.search(t) and "invented" in t.lower(), p
        assert p.suffix == ".json" or not re.search(r"\b(nan|None|inf)\b", t), p
    with pytest.raises(SystemExit, match="exists already"):
        run(done[0], done[1], out)
    if shutil.which("pdflatex") is None:
        pytest.skip("no pdflatex")
    names = sorted(p.name for p in (out / "tables").iterdir())
    for n in names:
        shutil.copy(out / "tables" / n, tmp_path)
    shutil.copy(out / "paper_sentences.tex", tmp_path)
    body = "\n".join(rf"\setbox0=\hbox{{\input{{{n}}}}}\typeout{{OK {n}}}" for n in names)
    (tmp_path / "t.tex").write_text(r"\documentclass{article}\usepackage{booktabs,xcolor}\newcommand{\rev}[1]{{\color{blue}#1}}\begin{document}" + body + r"\input{paper_sentences.tex}\end{document}")
    q = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp_path, capture_output=True, text=True)
    assert q.returncode == 0, q.stdout[-1500:]


def test_the_same_input_gives_the_same_output(small, tmp_path):
    """Worker processes and the cache change nothing."""
    run(*small, tmp_path / "a", "--fast", "--workers", "2", "--cache", str(tmp_path / "cache"))
    run(*small, tmp_path / "b", "--fast", "--workers", "0", "--cache", str(tmp_path / "cache"))
    a, b = ((tmp_path / x / "analysis.json").read_text() for x in "ab")
    assert a == b and "No verdict is given for ResNet-18" in (tmp_path / "a/paper_sentences.tex").read_text()


# ---------------------------------------------------------------- Part C and its switch
def test_part_c_follows_the_line_of_the_plan(tmp_path):
    r, p = I.make(tmp_path / "zips", seeds=(0,), parts=(), part_c=True)
    run(r, p, tmp_path / "out", "--fast", "--workers", "2")
    C = json.loads((tmp_path / "out/analysis.json").read_text())["model_results"][M1]["cag"]
    k = np.array([[q["ka"] - q["k0"] for q in map(json.loads, zipfile.ZipFile(r).read(f"records/{M1}/seed0/cells.jsonl").splitlines()) if q["method"] == c] for c in B.CANDS])
    for x, g in (("C1", ["D1"]), ("C2", ["D3", "D2"]), ("C3", ["D-split", "D-split-type"])):
        for c in B.CANDS:
            row = C[x][c]["CAG-style, whole update"]
            assert list(row["against"]) == g and row["cells"] == 960 and row["false_adapt"] <= row["adapt"]
    rows = C["C4"]["rows"]
    assert rows["always Tent"]["harmed_pct"] == pytest.approx(100 * (k[0] <= 0).mean()) and rows["best of the three with labels"]["gain_pp"]["mean"] == pytest.approx(np.maximum(k.max(0), 0).mean() / 20)
    assert sum(C["C4"]["rules_chosen_by_self_tuning"].values()) == 30 and "tab_cag_C1_m1.tex" in {q.name for q in (tmp_path / "out/tables").iterdir()}


def test_reading_the_line_on_part_c():
    plan = D.PLAN.read_text()
    line = next(x for x in plan.splitlines() if x.startswith("> Part C:"))
    put = lambda x: plan.replace(line, x)  # noqa: E731
    assert D.part_c_confirmed(put("> Part C: **confirmed by the authors on 29 December 2026**")) and D.part_c_confirmed(put("> Part C: confirmed by the authors on 2026-12-29 (reported by the coordinator)"))
    for x in ("> Part C: confirmed by the authors on <date> / not confirmed — **NOT YET FILLED IN**", "> Part C: not confirmed", "> Part C: confirmed", "> Part C: confirmed by the authors on 29 December 2026 / not confirmed", "> Part C:"):
        assert not D.part_c_confirmed(put(x))
    with pytest.raises(SystemExit, match="exactly one line"):
        D.part_c_confirmed(plan + "\n> Part C: confirmed by the authors on 29 December 2026\n")


# ---------------------------------------------------------------- reading in stages, frozen code
def entry(*lines):
    return "x\n# G. Entries after this plan\n" + "\n".join(lines) + "\n"


FIRST = "READING 1 | 2027-01-05 | finished: R0, R1, R1p, R5, R3 | still to be run: R2, R5p, R5x, R1a, R6, R2p, R2a, R7p, R7a, R7 | not run: none | stream seeds: resnet18_s201 = 0 1 2 3 4"


def test_entries_on_reading():
    q, = D.readings(entry("text", f"`{FIRST}`"))
    assert q["finished"] == ["R0", "R1", "R1p", "R5", "R3"] and q["stream_seeds"] == {M1: [0, 1, 2, 3, 4]} and q["not_run"] == [] and D.readings(entry()) == []
    second = "READING 2 | 2027-01-09 | finished: R0, R1, R1p, R5, R3, R2 | still to be run: none | not run: R5p, R5x, R1a, R2p, R2a, R7p, R7a, R6, R7 | stream seeds: resnet18_s201 = 0 1 2 3 4; vgg16bn_s202 = 0 1 2"
    assert D.readings(entry(FIRST, second))[1]["stream_seeds"][M2] == [0, 1, 2]
    for bad, words in ((FIRST.replace(", R7 |", " |"), "each of the parts"), (FIRST.replace("2027-01-05", "soon"), "the form"), (FIRST.replace("= 0 1", ": 0 1"), "stream seeds")):
        with pytest.raises(SystemExit, match=words):
            D.readings(entry(bad))
    with pytest.raises(SystemExit, match="gave up"):                    # what was given up is not run later
        D.readings(entry(second, second.replace("READING 2", "READING 3").replace("R3, R2 |", "R3, R2, R7 |").replace("R6, R7", "R6")))


def test_frozen_code():
    lines = [f"    {h}  {f}" for f, h in B.AR.repository_files().items()]
    D.check_frozen_code(entry(*lines))
    names = " ".join(lines)
    assert all(x in names for x in ("analyze_cifar100c.py", "c100_gate.py", "kga/crossfit.py", "rule_comparison.py", "s7_unseen_type_designs.py", "e1_coverage_factorial.py", "analyze_replication.py", "pub_scores.py"))
    with pytest.raises(SystemExit, match="does not hold the current SHA-256 of 1 file"):
        D.check_frozen_code(entry(*lines[1:]))


# ---------------------------------------------------------------- refusals
def rebuild(source, target, change, manifest=True):
    """A copy of a zip with changed files; the hashes of the manifest are made anew, so that only the later checks can object."""
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(target, "w") as b:
        man, files = json.loads(a.read("MANIFEST.json")), {n: a.read(n) for n in a.namelist() if n != "MANIFEST.json"}
        change(files, man)
        if manifest:
            man["files"] = {n: dict(size=len(v), sha256=hashlib.sha256(v).hexdigest()) for n, v in files.items()}
        for n, v in {**files, "MANIFEST.json": json.dumps(man).encode()}.items():
            b.writestr(n, v)
    return target


def edit_cells(f):
    """Change the records of one job and make the list of blocks fit again."""
    folder = f"records/{M1}/seed0"

    def change(files, man):
        rows = [json.loads(x) for x in files[f"{folder}/cells.jsonl"].splitlines()]
        lines = [json.loads(x) for x in files[f"{folder}/blocks.jsonl"].splitlines()]
        rows = f(rows)
        out = b""
        for x in lines:
            t, s = x["block"].rsplit("_s", 1)
            data = I.jsonl([r for r in rows if r["condition"].startswith(f"{t}|s{s}|")])
            x["files"][f"{folder}/blocks/{x['block']}/cells.jsonl"] = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
            out += data
        files[f"{folder}/cells.jsonl"], files[f"{folder}/blocks.jsonl"] = out, I.jsonl(lines)
    return change


def refused(small, tmp_path, words, change=None, change_predictions=None, manifest=True, invented=True):
    r, p = small
    if change:
        r = rebuild(r, tmp_path / "r.zip", change, manifest)
    if change_predictions:
        old = hashlib.sha256(p[0].read_bytes()).hexdigest()
        p = [rebuild(p[0], tmp_path / "p.zip", change_predictions, manifest)]
        r = rebuild(r, tmp_path / "r2.zip", lambda f, m: m.update(prediction_zips={k: hashlib.sha256(p[0].read_bytes()).hexdigest() if v == old else v for k, v in m["prediction_zips"].items()}))
    with B.Pool(0) as pool, pytest.raises(SystemExit, match=words):
        D.load(r, p, pool, invented=invented)


def first(**kw):
    return edit_cells(lambda rows: [dict(rows[0], **kw), *rows[1:]])


def test_accepts_the_untouched_zips(small):
    with B.Pool(0) as pool:
        d = D.load(*small, pool, invented=True)
    assert d.seeds == {M1: [0]} and len(d.cells[M1]) == 2880 and len(d.estimates[M1]) == 3840 and len(d.morpheus[M1]) == 1920 and not d.part_c
    assert d.extras == [] and d.poem[M1] == [] and d.aetta_seeds[M1] == [] and all(r["aetta"] != r["aetta"] for r in d.estimates[M1])


def test_parts_that_were_not_run_leave_no_result(small, tmp_path):
    """Neither POEM nor AETTA nor another part appears as a result if its jobs are not there."""
    run(*small, tmp_path / "out", "--fast", "--workers", "2")
    X = json.loads((tmp_path / "out/analysis.json").read_text())["model_results"][M1]
    assert not {"poem_grid", "long_streams", "replay", "clean_streams", "cag"} & set(X) and "aetta_part" not in X["methods"]
    assert all("AETTA" not in X["methods"][t][c] for t in ("main", "second") for c in B.CANDS)
    text, words = ((tmp_path / "out" / x).read_text() for x in ("RESULTS.md", "paper_sentences.tex"))
    assert "| AETTA |" not in text and "always POEM" not in text and "POEM (our implementation)" not in text and "R1a (AETTA, ResNet-18): not run" in text and "AETTA was not run on this benchmark" in words and "On the grid POEM" not in words
    run(*small, tmp_path / "gate", "--fast", "--gate-only", "--workers", "2")
    q = json.loads((tmp_path / "gate/analysis.json").read_text())["model_results"][M1]
    assert q["gate"] == X["gate"] and "methods" not in q and "PART A ONLY" in (tmp_path / "gate/RESULTS.md").read_text()


def test_poem_is_never_reported_at_one_rate_alone(tmp_path):
    """Corrections, D1: all six rates of POEM in one table as soon as R5 and R5p are there; without R5p two fixed sentences and no verdict."""
    parts = ("R5", "R5p")
    r, p = I.make(tmp_path / "zips", seeds=(0,), parts=parts)
    run(r, p, tmp_path / "out", "--fast", "--workers", "2")
    L = json.loads((tmp_path / "out/analysis.json").read_text())["model_results"][M1]["long_streams"]
    assert len(L["rates_poem"]["severity 5"]) == 12 and len(L["aline"]) == 12 and not {"rates_other", "batches of 4"} & set(L)
    text, words = "".join((tmp_path / "out" / x).read_text() for x in ("RESULTS.md", "RESULTS_ALL_TABLES.md")), (tmp_path / "out/paper_sentences.tex").read_text()
    assert "POEM at all six learning rates" in text and "read it with the other five rates" in text and "R5x (long streams, Tent, EATA and SAR at the other five rates" in text and "No verdict on POEM" not in text + words
    main = (tmp_path / "out/RESULTS.md").read_text()             # both files that people read first, each for itself
    assert "Long streams, POEM at all six learning rates" in main and all(f"| POEM, rate {x} |" in main for x in ("1e-05", "5e-05", "0.0001", "0.0005", "0.001", "0.005"))
    for s in ("severity 5", "severity 1"):
        line, = [x for x in words.splitlines() if f"On long streams of {s}, at all six learning rates" in x]
        assert line.count("POEM, rate") == 6 and line.count("POEM, basic loss, rate") == 6
    alone = A.W.on_poem({"main": {}})
    assert "POEM was not tuned; its paper tunes the rate. The paper itself shows poor results at this rate on this benchmark. No verdict on POEM is drawn" in alone and "No verdict" not in A.W.on_poem(L)
    tables = A.W.long_tables({k: v for k, v in L.items() if k in ("main", "morpheus")}, "x")
    assert len(tables) == 3 and all("POEM was not tuned" in t.note for t in tables[:2])


def test_poem_and_aetta_for_some_stream_seeds_only(tmp_path):
    """Two stream seeds of the grid, POEM and AETTA for the second one only: the comparison uses that stream seed on both sides."""
    drop = [(p, M1, 0, b) for p in ("R1p", "R1a") for b in B.BLOCK_NAMES[3:4]]
    r, p = I.make(tmp_path / "zips", seeds=(0, 1), parts=("R1p", "R1a"), drop_units=drop)
    run(r, p, tmp_path / "out", "--fast", "--workers", "2")
    R = json.loads((tmp_path / "out/analysis.json").read_text())
    X = R["model_results"][M1]
    assert R["info"]["jobs_of_parts"]["R1p"] == [1, 5] and X["poem_grid"]["stream_seeds"] == [1] and X["poem_grid"]["conditions"] == 960 and X["methods"]["aetta_part"]["stream_seeds"] == [1]
    for c in B.CANDS:
        k = np.array([q["ka"] - q["k0"] for q in cells(r, M1, c) if q["stream_seed"] == 1])
        row = X["methods"]["aetta_part"]["rows"][c]["AETTA"]["native"]
        assert X["poem_grid"]["all conditions"][f"always {B.NAME[c]}"]["harmed"] == (k <= 0).sum() and row["cells"] == 960 and "AETTA" not in X["methods"]["main"][c]
        d = X["gate"][c]["designs"]["D1"]
        assert d["cells"] == 1920
    assert "AETTA on stream seeds 1" in (tmp_path / "out/RESULTS.md").read_text()


def test_the_entry_is_written_without_a_score(small, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(D, "PLAN", tmp_path / "PLAN.md")
    D.PLAN.write_text(entry())
    zips = {}

    class Fake:                                                  # only the lists of finished units may be opened
        names = {"models/source_split.npz", *(f"models/{m}_training.json" for m in B.MODELS)}

        def __init__(self, path):
            self.have = zips[path]

        def lines(self, name):
            if name == "extras/extras_done.jsonl":
                return [dict(part=p, model=m, stream_seed=s, unit=u) for p in self.have if p not in D.GRID_JOBS and not isinstance(p, tuple) for m, s, u in D.planned_units(p)]
            m, s = re.fullmatch(r"records/(\S+)/seed(\d)/blocks.jsonl", name).groups()
            ok = any((m, int(s)) in D.GRID_JOBS[p] for p in self.have if p in D.GRID_JOBS) or (m, int(s)) in self.have
            return [dict(block=b) for b in B.BLOCK_NAMES] if ok else []
    monkeypatch.setattr(D, "Store", Fake)

    def line(have, *later):
        zips["x"] = have
        text, _, notes = D.proposed_entry("x", later)
        q, = D.readings(entry(text))
        assert sorted(q["finished"] + q["to_be_run"] + q["not_run"]) == sorted(D.PARTS)
        return q, " ".join(notes)
    q, notes = line(["R1", "R1p", "R5", "R2"])
    assert q["finished"] == ["R0", "R1", "R1p", "R5", "R2"] and q["to_be_run"] == [] and "R7" in q["not_run"] and q["stream_seeds"] == {M1: [0, 1, 2, 3, 4], M2: [0, 1, 2]} and "given up" in notes
    q, notes = line(["R1", "R1p", "R2"], "R7", "R5x")                  # the second model waits for R7
    assert q["finished"] == ["R0", "R1", "R1p"] and set(q["to_be_run"]) == {"R2", "R5x", "R7", "R2p", "R2a"} and q["stream_seeds"] == {M1: [0, 1, 2, 3, 4]} and "must not be read yet" in notes
    q, notes = line([(M1, 0), (M1, 1), (M1, 3)])
    assert q["finished"] == ["R0", "R1"] and q["stream_seeds"] == {M1: [0, 1, 3]} and "provisional" in notes
    zips["x"] = ["R1"]
    A.main(["--print-entry", "--results", "x"])
    assert "READING 1 | " in capsys.readouterr().out


def test_refuses_damaged_or_foreign_zips(small, tmp_path):
    refused(small, tmp_path, "damaged", lambda f, m: f.update({"METHODS.md": f["METHODS.md"] + b"x"}), manifest=False)
    refused(small, tmp_path, "exactly the files", lambda f, m: f.pop("METHODS.md"), manifest=False)
    refused(small, tmp_path, "marked as invented data", invented=False)
    refused(small, tmp_path, "not marked as invented", lambda f, m: f.pop("INVENTED.txt"))
    refused(small, tmp_path, "test settings", lambda f, m: m["settings"].update(test={"tiny_net": True}))
    refused(small, tmp_path, "is not the zip named", lambda f, m: m["prediction_zips"].update({k: "0" * 64 for k in m["prediction_zips"]}))
    with B.Pool(0) as pool, pytest.raises(SystemExit, match="predictions zip of resnet18_s201 is needed"):
        D.load(small[0], [], pool, invented=True)


def test_refuses_wrong_records(small, tmp_path):
    refused(small, tmp_path, "1 missing, 0 present twice", edit_cells(lambda rows: rows[1:]))
    refused(small, tmp_path, "1 present twice", edit_cells(lambda rows: [rows[0], *rows]))
    refused(small, tmp_path, "not computed on an NVIDIA GPU", first(device="cpu"))
    refused(small, tmp_path, "wrong stream", first(draw_sha="0" * 16))
    refused(small, tmp_path, "not marked as invented", first(invented=False))
    refused(small, tmp_path, "B is not their difference", first(B=0.5))
    refused(small, tmp_path, "field absent: poem", edit_cells(lambda rows: [{k: v for k, v in rows[0].items() if k != "poem"}, *rows[1:]]))

    def one_more(rows):                                              # a wrong count that is consistent in itself is found in the stored classes
        r = rows[0]
        return [dict(r, ka=r["ka"] + 1, a_adapted=(r["ka"] + 1) / 2000, B=(r["ka"] + 1) / 2000 - r["a0"]), *rows[1:]]
    refused(small, tmp_path, "counted from the stored classes differ", edit_cells(one_more))


def test_refuses_failed_checks(small, tmp_path):
    js = lambda name, **kw: lambda f, m: f.update({name: json.dumps({**json.loads(f[name]), **kw}).encode()})  # noqa: E731
    refused(small, tmp_path, "below 50%", js(f"models/{M1}_training.json", held_out_accuracy=0.49))
    refused(small, tmp_path, "finite losses", js(f"models/{M1}_training.json", epochs=[]))
    refused(small, tmp_path, "self-test passed", js("sessions/C/reports/self_test.json", passed=False))
    refused(small, tmp_path, "no passed gradient check", js(f"sessions/A/reports/gradient_guard_{M1}_1nventeA.json", passed=False))
    refused(small, tmp_path, "check 7", js("sessions/B/reports/timing.json", **{M1: {"check_7": {"largest_difference_16bit": 0.01, "rebuilt_models_equal": True}}}))
    refused(small, tmp_path, "does not repeat the stored cells", lambda f, m: f.update({"sessions/A/reports/session_check_ab.json": json.dumps({M1: {"verdict": "stop"}}).encode()}))
    refused(small, tmp_path, "SHA-256 of PLAN.md", lambda f, m: f.update({"PLAN.md": f["PLAN.md"] + b"\n"}))


def test_the_format_check_for_small_real_runs(small, tmp_path):
    """check_run_format.py on zips with test settings: two blocks, three conditions, one stream seed, not marked as invented, on a processor."""
    import check_run_format as F
    settings, blocks, keep = dict(benchmark="cifar100c", test=dict(blocks=["gaussian_noise_s1", "fog_s5"], conditions=[0, 8, 20], seeds=[0])), ["gaussian_noise_s1", "fog_s5"], [0, 8, 20]
    names = [f"{b.rsplit('_s', 1)[0]}|s{b[-1]}|{B.SETTINGS[i]}" for b in blocks for i in keep]
    folder, new = f"records/{M1}/seed0", {}

    def cut_arrays(files, man):
        man["settings"] = settings
        for n in [n for n in files if n.startswith("outputs/")]:
            if n.rsplit("/", 1)[1][:-4] not in blocks:
                files.pop(n)
                continue
            z = np.load(io.BytesIO(files[n]))
            files[n] = I.npz(**{k: z[k] if k == "method" else z[k][keep] for k in z.files})
            new[n] = dict(size=len(files[n]), sha256=hashlib.sha256(files[n]).hexdigest())

    def cut_records(files, man):
        man["settings"], man["status"]["R1"] = settings, "COMPLETE"
        lines, out = [x for x in map(json.loads, files[f"{folder}/blocks.jsonl"].splitlines()) if x["block"] in blocks], {}
        for x in lines:
            x["files"].update({n: v for n, v in new.items() if x["block"] in n})
        for name in D.RECORDS:
            for x in lines:
                t, s = x["block"].rsplit("_s", 1)
                rows = [{**r, "device": "cpu"} for r in map(json.loads, files[f"{folder}/{name}"].splitlines()) if r["condition"] in names and r["condition"].startswith(f"{t}|s{s}|")]
                data = I.jsonl(rows)
                x["files"][f"{folder}/blocks/{x['block']}/{name}"] = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
                out[name] = out.get(name, b"") + data
            files[f"{folder}/{name}"] = out[name]
        files[f"{folder}/blocks.jsonl"] = I.jsonl(lines)
    p = rebuild(small[1][0], tmp_path / "p.zip", cut_arrays)
    r = rebuild(small[0], tmp_path / "r.zip", cut_records)
    faults, expected, seen = F.check(r, [p])
    assert faults == [] and expected > 0 and seen == {"grid blocks": 2} and D.BLOCK_NAMES == B.BLOCK_NAMES and len(D.GRID_JOBS["R1"]) == 5

    def spoil(files, man):
        rows = [json.loads(x) for x in files[f"{folder}/estimates.jsonl"].splitlines()]
        files[f"{folder}/estimates.jsonl"] = I.jsonl([{k: v for k, v in x.items() if k != "cot"} for x in rows])
    assert any("is not the file named" in x for x in F.check(rebuild(r, tmp_path / "r2.zip", spoil), [p])[0])


def edit_block(**kw):
    """Change arrays of the first block of the predictions; the records are left alone."""
    name = f"outputs/{M1}/seed0/{B.BLOCK_NAMES[0]}.npz"

    def change(files, man):
        z = dict(np.load(io.BytesIO(files[name])))
        for k, f in kw.items():
            z[k] = f(z[k].copy())
        files[name] = I.npz(**z)
    return change


def test_refuses_changed_predictions(small, tmp_path):
    refused(small, tmp_path, "not those named in blocks.jsonl", change_predictions=edit_block(fa_pred=lambda a: (a + 1) % 100))


def test_the_check_of_a_block(small):
    """job_check_block on arrays that were changed on the way: classes, pool, stream."""
    with zipfile.ZipFile(small[0]) as z:
        rows = {(r["condition"], r["method"]): (r["k0"], r["ka"], r["draw_sha"]) for r in map(json.loads, z.read(f"records/{M1}/seed0/cells.jsonl").splitlines())}
        y = np.load(io.BytesIO(z.read("reference/test_labels.npz")))["y"].astype(int)
    block, path = B.BLOCK_NAMES[0], str(small[1][0])
    assert D.job_check_block(path, M1, 0, block, rows, y)[0] == []

    class Changed(D.Store):
        what = {}

        def npz(self, name):
            z = super().npz(name)
            return {k: self.what[k](v.copy()) if k in self.what and name.startswith("outputs") else v for k, v in z.items()}
    old = D.open_store

    def bad(**what):
        Changed.what = what
        D.open_store = Changed
        try:
            return " ".join(D.job_check_block(path, M1, 0, block, rows, y)[0])
        finally:
            D.open_store = old
    assert "differ from the record" in bad(fa_pred=lambda a: (a + 1) % 100)
    assert "share an image" in bad(stream=lambda a: np.where(a == 65535, a, 5)) or "another draw" in bad(stream=lambda a: np.where(a == 65535, a, 5))
    assert "another draw" in bad(pool=lambda a: a[:, ::-1])
    assert "agree with those of the whole block" in bad(f0_pred=lambda a: (a + 1) % 100)


def test_an_unfinished_job_is_not_analysed(small, tmp_path):
    def drop(files, man):
        folder = f"records/{M1}/seed0"
        files[f"{folder}/blocks.jsonl"] = b"".join(files[f"{folder}/blocks.jsonl"].splitlines(True)[:-1])
    refused(small, tmp_path, "INCOMPLETE: no complete stream seed", drop)


def test_command_line(tmp_path, capsys):
    A.main(["--print-freeze"])
    assert "analyze_cifar100c.py" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="rehearsals"):
        A.main(["--results", "x", "--predictions", "y", "--out", str(tmp_path), "--fast"])


def test_draw_hash_is_that_of_the_earlier_runner():
    r = np.random.default_rng(0)
    s, p = r.integers(0, 10000, 64), r.integers(0, 10000, 2000)
    h = hashlib.sha256()
    for x in (s[:16], s[16:32], s[32:48], s[48:], p):
        h.update(np.int32(len(x)).tobytes() + x.astype("<i4").tobytes())
    assert D.draw_sha(s, p, 16) == h.hexdigest()[:16]


# ---------------------------------------------------------------- the path of the real analysis, on the same zips with the marks taken out
def test_the_path_without_the_marks(small, tmp_path, monkeypatch):
    """Nothing is analysed here: only the checks that a rehearsal leaves out (frozen code, entries in section G, copies of the plan)."""
    keep = {}

    def unmark(files, man):
        files.pop("INVENTED.txt")
        man.get("prediction_zips", {}).update({k: keep.get(k, v) for k, v in man.get("prediction_zips", {}).items()})
        for n in files:
            if n.endswith("cells.jsonl"):
                edit_cells(lambda rows: [{**{k: v for k, v in r.items() if k != "invented"}, "device_name": "NVIDIA made for a test"} for r in rows])(files, man)
                break
    p = rebuild(small[1][0], tmp_path / small[1][0].name, lambda f, m: f.pop("INVENTED.txt"))
    keep[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    r = rebuild(small[0], tmp_path / "r.zip", unmark)
    line = "READING 1 | 2027-01-05 | finished: R0, R1 | still to be run: R2, R5, R3, R5x, R6, R7 | not run: R1p, R1a, R2p, R2a, R7p, R7a, R5p | stream seeds: resnet18_s201 = 0"
    code = "\n".join(f"    {h}  {f}" for f, h in B.AR.repository_files().items())
    plan, text = tmp_path / "PLAN.md", D.PLAN.read_text()
    monkeypatch.setattr(D, "PLAN", plan)
    monkeypatch.setattr(D, "CODE_ZIP", tmp_path / "code.zip")

    def load(words=None, added="", start=text):
        plan.write_text(start + added)
        with B.Pool(0) as pool:
            if words is None:
                return D.load(r, [p], pool)
            with pytest.raises(SystemExit, match=words):
                D.load(r, [p], pool)
    load("does not begin with the copy", start=text.replace("# Plan", "# Another plan", 1))
    with monkeypatch.context() as c:                                     # the plan may hold the lines of the real files already
        c.setattr(D.AR, "repository_files", lambda: {"another_file.py": "0" * 64})
        load("does not hold the current SHA-256", added=f"\n{line}\n")
    load("no entry on this reading", added=f"\n{code}\n")
    load("R5 finished, but it is NOT_RUN", added=f"\n{code}\n{line.replace('R0, R1 |', 'R0, R1, R5 |').replace('R2, R5, R3', 'R2, R3')}\n")
    load(r"stream seed\(s\) \[1\] are not complete", added=f"\n{code}\n{line} 1\n")
    published = D.FILE_SUMS
    sums = tmp_path / "sums.json"
    sums.write_text(json.dumps({"files": {f"{t}.npy": {"sha256": "0" * 64} for t in (*B.TYPES, "labels")}}))
    monkeypatch.setattr(D, "FILE_SUMS", sums)
    load("cifar100c_code.zip is missing|code.zip is missing", added=f"\n{code}\n{line}\n")
    files = dict(runner="run_cells.py", core="run_core.py", model_code="source_models.py", poem="poem_adapter.py", morpheus="morpheus_features.py", side_work="side_work.py")
    with zipfile.ZipFile(tmp_path / "code.zip", "w") as z:                # the invented hashes are those of the names themselves
        for k, f in files.items():
            z.writestr(f, k)
        z.writestr("PLAN.md", zipfile.ZipFile(r).read("PLAN.md"))
    monkeypatch.setattr(D, "FILE_SUMS", published)                       # the invented hashes are not those of the published files
    load("16 problem", added=f"\n{code}\n{line}\n")
    monkeypatch.setattr(D, "FILE_SUMS", tmp_path / "gone.json")
    load("check 1 cannot be made", added=f"\n{code}\n{line}\n")
    monkeypatch.setattr(D, "FILE_SUMS", sums)
    d = load(added=f"\n{code}\n{line}\n")
    assert not d.invented and d.seeds == {M1: [0]} and d.info["reading"]["date"] == "2027-01-05"
    with zipfile.ZipFile(tmp_path / "code.zip", "w") as z:
        for k, f in files.items():
            z.writestr(f, k + ("x" if k == "poem" else ""))
        z.writestr("PLAN.md", zipfile.ZipFile(r).read("PLAN.md"))
    load("SHA-256 of poem is not the planned one", added=f"\n{code}\n{line}\n")


def test_the_second_model_waits_for_its_last_part(tmp_path, monkeypatch):
    r, p = I.make(tmp_path, seeds=(0,), seeds_two=(0,), parts=())
    e = dict(number=1, date="2027-01-05", finished=["R0", "R1", "R2"], to_be_run=["R7"], not_run=[p for p in D.PARTS if p not in ("R0", "R1", "R2", "R7")], stream_seeds={M1: [0], M2: [0]})
    monkeypatch.setattr(D, "readings", lambda plan: [e])
    monkeypatch.setattr(D, "check_frozen_code", lambda plan: None)
    monkeypatch.setattr(D.Store, "invented", property(lambda s: False))
    (tmp_path / "sums.json").write_text(json.dumps({"files": {}}))       # the invented hashes of the images are not the published ones
    monkeypatch.setattr(D, "FILE_SUMS", tmp_path / "sums.json")
    with B.Pool(0) as pool:
        with pytest.raises(SystemExit, match="section G calls R2 finished, but it is INCOMPLETE"):          # one of three stream seeds; only R1 may be read in part
            D.load(r, p, pool)
        monkeypatch.setitem(D.GRID_JOBS, "R2", [(M2, 0)])
        with pytest.raises(SystemExit, match="read only after R7"):
            D.load(r, p, pool)
        e.update(to_be_run=[], not_run=[*e["not_run"], "R7"])
        with pytest.raises(SystemExit, match="marked as invented"):         # now the entry is accepted, and the records are looked at
            D.load(r, p, pool)


# ---------------------------------------------------------------- the review of 28 December 2026
def rows_of(kind):
    """A plausible row of each kind of extra unit, not marked as invented."""
    base = dict(benchmark="cifar100c", model=M1, stream_seed=0, device="cuda", device_name="NVIDIA made for a test", session="s1", condition="fog|s5|large_iid|iid|mild|r0")
    return dict(base, method=kind, poem=dict(loss="basic" if kind == "poem_basic" else "full", loss_not_finite=False) if kind.startswith("poem") else None)


def test_origin_of_the_extra_units():
    look = lambda r, part="R1p": D.origin([r], part, M1, 0, ["s1"], False)  # noqa: E731
    for kind, part in (("poem", "R1p"), ("poem_basic", "R1p"), ("poem", "R5"), ("sar", "R5x"), ("poem_replay", "R6"), ("tent", "R3")):
        good = rows_of(kind)
        assert look(good, part) == ([], [])
        for change, words in ((dict(benchmark="cifar10c"), "wrong benchmark"), (dict(model=M2), "wrong benchmark, model"), (dict(stream_seed=1), "stream seed"), (dict(device="cpu"), "NVIDIA"), (dict(device_name="a processor"), "NVIDIA"),
                              (dict(session="s2"), "no passed gradient check"), (dict(session=None), "no passed gradient check"), (dict(invented=True), "marked as invented"), (dict(poem=None if kind.startswith("poem") else {}), "field poem")):
            bad, _ = look({**good, **change}, part)
            assert len(bad) == 1 and words in bad[0], (kind, change, bad)
    assert "other loss" in look(dict(rows_of("poem"), poem=dict(loss="basic", loss_not_finite=False)))[0][0] and "other loss" in look(dict(rows_of("poem_basic"), poem=dict(loss="full", loss_not_finite=False)))[0][0]
    bad, notes = look(dict(rows_of("poem"), poem=dict(loss="full", loss_not_finite=True)))
    assert bad == [] and "not finite" in notes[0]
    aetta = dict(condition="x", method="tent", aetta=0.5, aetta_random_seed=1, session="s1")
    assert look(aetta, "R1a") == ([], []) and look(dict(aetta, session="s2"), "R1a")[0]


@pytest.fixture(scope="module")
def with_poem(tmp_path_factory):
    return I.make(tmp_path_factory.mktemp("poem"), seeds=(0,), parts=("R1p", "R1a"))


def test_extra_units_of_another_origin_are_refused(with_poem, tmp_path):
    name = f"extras/poem_grid/{M1}/seed0/fog_s5.jsonl"

    def change(**kw):
        def f(files, man):
            rows = [json.loads(x) for x in files[name].splitlines()]
            files[name] = I.jsonl([dict(rows[0], **kw), *rows[1:]])
            lines = [json.loads(x) for x in files["extras/extras_done.jsonl"].splitlines()]
            for x in lines:
                if name in x["files"]:
                    x["files"][name] = dict(size=len(files[name]), sha256=hashlib.sha256(files[name]).hexdigest())
            files["extras/extras_done.jsonl"] = I.jsonl(lines)
        return f
    for i, (kw, words) in enumerate(((dict(device="cpu"), "not computed on an NVIDIA GPU"), (dict(session="unknown"), "no passed gradient check"), (dict(benchmark="cifar10c"), "wrong benchmark"))):
        folder = tmp_path / str(i)                                       # an opened zip is kept by its path
        folder.mkdir()
        refused(with_poem, folder, "1 problem[^$]*" + words, change(**kw))

    def other_code(files, man):
        lines = [json.loads(x) for x in files["extras/extras_done.jsonl"].splitlines()]
        lines[0]["code"]["poem_adapter.py"] = "0" * 64
        files["extras/extras_done.jsonl"] = I.jsonl(lines)
    refused(with_poem, tmp_path, "not made by the same code files", other_code)
    with B.Pool(0) as pool:
        d = D.load(*with_poem, pool, invented=True)
    assert d.poem_seeds[M1] == d.aetta_seeds[M1] == [0]


def test_a_failed_session_without_jobs_does_not_block_the_others(small, tmp_path):
    """Sessions A made the only job. D failed its self-test, C its check of the stored logits and check 4b: named, no refusal."""
    def change(files, man):
        man["jobs"] = [dict(job="R1", session="A", status="COMPLETE"), dict(job="R2", session="D", status="INCOMPLETE"), dict(job="R7", session=None, status="NOT_RUN")]
        files["sessions/D/reports/self_test.json"] = b'{"passed": false}'
        files["sessions/C/reports/timing.json"] = json.dumps({M1: {"check_7": {"largest_difference_16bit": 0.01, "rebuilt_models_equal": True}}}).encode()
        files["sessions/C/reports/session_check_ab.json"] = json.dumps({M1: {"verdict": "stop"}}).encode()
    r = rebuild(small[0], tmp_path / "ok.zip", change)
    with B.Pool(0) as pool:
        d = D.load(r, small[1], pool, invented=True)
    text = " ".join(d.info["warnings"])
    assert "session D did not pass its self-test" in text and "check 4b" in text
    refused((r, small[1]), tmp_path, "self-test passed in each of the sessions A", lambda f, m: f.update({"sessions/A/reports/self_test.json": b'{"passed": false}'}))
    refused((r, small[1]), tmp_path, "self-test passed in each of the sessions A", lambda f, m: f.pop("sessions/A/reports/self_test.json"))


def test_the_cache_knows_the_content_of_the_zips(tmp_path):
    """A zip that was replaced under the same name is read again."""
    f = tmp_path / "x.zip"
    for text, n in ((b"one", 3), (b"seven", 5), (b"one", 3)):
        f.write_bytes(text)
        with B.Pool(0, tmp_path / "cache") as pool:
            pool.inputs = [B.sha_file(f)]
            assert pool.map([("test_analyze_cifar100c", "size_of", str(f))]) == [n]
    assert len(list((tmp_path / "cache").iterdir())) == 2
    with B.Pool(0, tmp_path / "cache") as pool:
        assert any("kga/crossfit.py" in name for name, _ in pool.code)


def size_of(path):
    return len(open(path, "rb").read())


def test_rows_with_another_harm_weight(done):
    """The column on the regret holds the regret; the loss with the tuned weight stands in a column of its own."""
    text = (done[2] / "RESULTS.md").read_text()
    q = done[3]["model_results"][M1]["gate"]["tent"]["simpler_rules"]["D1"]["opponents"]
    name, r = next((n, r) for n, r in q.items() if "regret_minus_gate" in r and r["loss_pp"] != r["regret_pp"])
    row = next(x for x in text.splitlines() if x.startswith(f"|  | {name} |")).split("|")
    assert row[8].strip() == A.W.ci(r["regret_minus_gate"], 3) and row[12].strip().startswith(f"{r['loss_pp']:.3f} / {r['loss_of_the_gate_pp']:.3f}, ") and row[12].strip().endswith(A.W.ci(r["minus_gate"]["loss_difference_pp"], 3))


def test_conditions_with_batch_200_and_no_step(done):
    P = done[3]["model_results"][M1]["poem_grid"]
    assert P["without_a_step_with_batch_200"] == 0 and "batch 200 no image passed" not in (done[2] / "RESULTS_ALL_TABLES.md").read_text()
    assert A.W.no_step_200({"without_a_step_with_batch_200": 3}, "of them, with") == " In 3 of them, with batch 200 no image passed the filter, or the loss was not finite."
