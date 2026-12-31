"""Bookkeeping around docs/research/kbound/scripts/run_calibration_value.py (no fit, no score here).
  python calibration_inputs.py protocol TREE : write TREE/docs/research/kbound/next_phase/calibration_value_protocol.json again with source_root "." and the hashes of TREE's inputs.
                                              The stored file names the real repository as source_root, so an unchanged copy would read the published records.
  python calibration_inputs.py final TREE    : join results_summary.json of the two runs into FINAL_RESULTS_SUMMARY.json (CIFAR and checkpoint rows from report_03, ImageNet rows
                                              from attempt_04), as the stored summary says; copy inputs to original_inputs/
  python calibration_inputs.py sources TREE  : copy summary and group report to next_phase/table_sources and refresh its manifest"""
import hashlib, json, shutil, sys
from pathlib import Path
T = Path(sys.argv[2]); N = T / "docs/research/kbound/next_phase"; O = "output/next_phase/calibration_value_v1"; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
P = N / "calibration_value_protocol.json"; S = N / "table_sources/calibration_value_summary.json"
if sys.argv[1] == "protocol":
    p = json.loads(P.read_text()); p["source_root"] = "."; ch = 0
    for i in p["inputs"]:
        h = sha(T / i["path"]); ch += h != i["sha256"]; i["sha256"] = h
    P.write_text(json.dumps(p, indent=2, sort_keys=True) + "\n"); print("input hashes changed:", ch)
elif sys.argv[1] == "final":
    old = json.loads(S.read_text()); d = {k: json.loads((T / v / "results_summary.json").read_text())["rows"] for k, v in old["authorities"].items()}
    rows = [r for r in d["cifar10c_and_mixed_checkpoints"] if not r["dataset"].startswith("imagenetc")] + [r for r in d["imagenetc"] if r["dataset"].startswith("imagenetc")]
    rows.sort(key=lambda r: [(x["dataset"], x["kind"], x["arm"]) for x in old["rows"]].index((r["dataset"], r["kind"], r["arm"])))
    assert len(rows) == len(old["rows"]) == 160; new = dict(old, rows=rows, source_summary_sha256={f"{v}/results_summary.json": sha(T / v / "results_summary.json") for v in old["authorities"].values()})
    (T / O / "FINAL_RESULTS_SUMMARY.json").write_text(json.dumps(new, indent=2, sort_keys=True) + "\n")
    print("rows equal to stored summary:", sum(a == b for a, b in zip(rows, old["rows"])), "of", len(rows))
    for i in json.loads(P.read_text())["inputs"]:
        q = T / O / "original_inputs" / i["path"]; q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(T / i["path"], q)
else:
    m = json.loads((N / "table_sources/manifest.json").read_text())
    for n, src in (("calibration_value_summary.json", "FINAL_RESULTS_SUMMARY.json"), ("calibration_group_risk.json", "group_risk_report_05/heldout_semantic_group_risk.json")):
        a, b = json.loads((N / "table_sources" / n).read_text()), json.loads((T / O / src).read_text()); print(n, "rows equal to stored:", sum(x == y for x, y in zip(a["rows"], b["rows"])), "of", len(a["rows"]))
        shutil.copyfile(T / O / src, N / "table_sources" / n); m[n].update(bytes=(N / "table_sources" / n).stat().st_size, sha256=sha(N / "table_sources" / n))
    (N / "table_sources/manifest.json").write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
