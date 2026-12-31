"""Test of the analysis with the OLD records, written as if they came from Colab. No new outcome is needed.

  python3.11 test_on_old_records.py --work EMPTY_FOLDER [--full --workers 2]

Checks the converter (values, order, decoys, bad input) and the comparison (no difference; planted differences).
--full also runs s7, s10 and s12 through run_analysis.py and compares the result files with the stored ones.
"""
import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
import compare_old_new as C  # noqa: E402
import convert_records as V  # noqa: E402
import package_results as P  # noqa: E402  (of the bundle)

K = V.K


def fake_results(folder):
    """The old records in the layout of the Colab results, adapters interleaved, with decoys under short_test/ and self_test/."""
    with zipfile.ZipFile(V.BUNDLE) as z:
        draws, sums = (json.loads(z.read(n)) for n in (K.DRAWS, K.CHECKSUMS))
    fixed = dict(checkpoint_sha256=sums["bundle"][K.CHECKPOINTS["original"]], generator_sha256=sums["bundle"][K.GENERATOR],
                 steps=K.STEPS, learning_rate=K.ADAPT_LR, batch_images=K.BATCH_IMAGES)
    for s in K.SEEDS:
        by = {}
        for m in K.METHODS:
            for r in json.loads((C.OLD / f"seed{s}/per_condition_cifar10c_{m}_seed{s}.json").read_text())["records"]:
                by[r["condition"], m] = r
        lines = []
        for c, m in K.select_cells():
            r = by[c, m]
            lines.append(json.dumps(dict(benchmark="cifar10c", checkpoint="original", stream_seed=s, seed=s, method=m, condition=c, B=r["B"], a0=r["a0"],
                                         a_adapted=r["a_adapted"], Z=r["Z"], Z_names=r["Z_names"], draw_sha=draws["draws"][str(s)][c], attempts=1,
                                         seconds=1.0, finished_at=1.0, device_name="old records", torch="2.5.1")) + "\n")
        path = Path(K.records_path(str(folder), "original", s))
        path.parent.mkdir(parents=True)
        path.write_text("".join(lines))
        K.write_json(str(path.parent / "manifest.json"), dict(fixed=fixed, sessions=[]))
        for decoy in ("short_test", "self_test/whole"):
            q = Path(K.records_path(str(folder / decoy), "original", s))
            q.parent.mkdir(parents=True)
            q.write_text("".join(json.dumps(dict(json.loads(x), B=9.0)) + "\n" for x in lines[:24]))


def must_stop(results, out, words):
    try:
        V.convert(results, out)
    except SystemExit as e:
        assert words in str(e) and not Path(out).exists(), e
        print("  stops as it should:", e)
        return
    raise AssertionError(f"accepted: {words}")


def differences(a, b, path=""):
    """Leaves that differ. Numbers count as equal within 1e-9."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted(set(a) | set(b)) for x in (differences(a[k], b[k], f"{path}/{k}") if k in a and k in b else [f"{path}/{k}"])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (p, q) in enumerate(zip(a, b)) for x in differences(p, q, f"{path}/{i}")]
    number = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b))
    return [] if a == b or (number and abs(a - b) < 1e-9) else [path]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True)
    p.add_argument("--full", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    w = Path(a.work).resolve()
    w.mkdir(parents=True, exist_ok=True)
    assert not any(w.iterdir()), "the folder is not empty"
    fake_results(w / "results")

    zip_path, panel = w / "results.zip", w / "panel"
    assert P.package(str(w / "results"), str(zip_path), K.full_plan())["status"] == "COMPLETE"
    print("1. converter, from a zip with decoys")
    assert V.convert(zip_path, panel)["records"] == 4050
    for s in K.SEEDS:
        for m in K.METHODS:
            f = f"seed{s}/per_condition_cifar10c_{m}_seed{s}.json"
            old, new = (json.loads((q / f).read_text())["records"] for q in (C.OLD, panel))
            for k in ("seed", "benchmark", "method", "condition", "B", "a0", "a_adapted", "Z", "Z_names"):
                assert [r[k] for r in old] == [r[k] for r in new], (f, k)
    print("  4,050 records equal to the old ones in value and order")

    print("2. converter, bad input")
    cells = Path(K.records_path(str(w / "results"), "original", 3))
    good = cells.read_text().splitlines(True)

    def bad(change, words):
        lines = list(good)
        change(lines)
        cells.write_text("".join(lines))
        must_stop(w / "results", w / "never", words)
        cells.write_text("".join(good))

    def field(**kw):
        return lambda x: x.__setitem__(5, json.dumps(dict(json.loads(x[5]), **kw)) + "\n")
    bad(lambda x: x.pop(), "1 of 810 missing")
    bad(lambda x: x.append(x[0]), "811 records")
    bad(lambda x: x.__setitem__(7, x[6]), "1 of 810 missing")
    bad(lambda x: x.__setitem__(-1, x[-1][:40]), "cut off")
    bad(field(draw_sha="0" * 16), "another stream")
    bad(field(stream_seed=2), "another job")
    bad(field(Z=[float("nan")] * 11), "not finite")
    bad(field(B=0.5), "difference of the two accuracies")

    print("3. comparison")
    for m, r in C.compare(C.OLD, panel).items():
        assert r["frozen_accuracy_equal"] == r["pre_features_equal"] == 1350 and r["benefit_pp"]["largest_absolute_difference"] == 0
        assert not any(r["sign_changes"].values()) and r["cells_outside_limits"] == 0
    f = panel / "seed2/per_condition_cifar10c_sar_seed2.json"
    text, d = f.read_text(), json.loads(f.read_text())
    r = next(r for r in d["records"] if r["B"] < -0.02)
    r["a0"], r["Z"][1] = r["a0"] + 0.0015, r["Z"][1] + 0.002      # three images
    r["B"] = -r["B"]
    f.write_text(json.dumps(d))
    x = C.compare(C.OLD, panel)
    f.write_text(text)
    assert x["sar"]["frozen_accuracy_largest_difference_images"] == 3 and x["sar"]["cells_outside_limits"] == 1
    assert x["sar"]["sign_changes"] == dict(positive_to_not_positive=0, not_positive_to_positive=1) and x["sar"]["frozen_accuracy_equal"] == 1349
    assert abs(x["sar"]["benefit_pp"]["largest_absolute_difference"] - 200 * r["B"]) < 1e-9 and x["tent"]["cells_outside_limits"] == 0
    print("  no difference with the same records; planted differences found")

    if a.full:
        print("4. s7, s10 and s12 through run_analysis.py", flush=True)
        with open(w / "analysis.log", "w") as log:
            subprocess.run([sys.executable, "-B", str(V.HERE / "run_analysis.py"), "--panel", str(panel), "--tree", str(w / "tree"), "--out", str(w / "out"),
                            "--workers", str(a.workers)], check=True, stdout=log, stderr=subprocess.STDOUT)
        for n in ("s7_unseen_type_designs", "s10_few_cluster_intervals", "s12_interval_value_by_type"):
            old, new = (json.loads((q / f"{n}.json").read_text()) for q in (C.OLD.parents[1].parent / "revision_r5_paper_support/results", w / "out"))
            print(f"  {n}: entries that differ from the stored file:", differences(old, new) or "none")
    print("DONE")


if __name__ == "__main__":
    main()
