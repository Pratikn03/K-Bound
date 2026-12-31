"""Pack all results into one zip with a manifest. Can be run at any time.

  python package_results.py --out RESULTS --zip FOLDER/kbound_15types_results.zip
"""
import argparse
import json
import os
import shutil
import sys
import time
import zipfile

sys.dont_write_bytecode = True
import kb_common as K  # noqa: E402


def package(out, zip_path, plan=None):
    K.check_drive(zip_path)
    rep = K.completeness(out, plan)
    K.write_json(os.path.join(out, "reports", "completeness.json"), rep)
    os.makedirs(os.path.join(out, "locks"), exist_ok=True)
    tmp = os.path.join(out, "locks", "results.zip")           # made on the local disk, then copied
    if os.path.exists(tmp):
        os.remove(tmp)
    files = []
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in K._files(out):
            with open(os.path.join(out, rel), "rb") as f:      # read once: the file may still be growing
                data = f.read()
            if rel.endswith("cells.jsonl"):
                data = data[:data.rfind(b"\n") + 1]
            z.writestr(zipfile.ZipInfo(rel, time.localtime()[:6]), data, zipfile.ZIP_DEFLATED)
            files.append({"file": rel, "bytes": len(data), "sha256": K.hashlib.sha256(data).hexdigest()})
        environments = {}
        for ckpt, seed in (plan or K.load_plan(out))["jobs"]:
            for r in K.read_records(K.records_path(out, ckpt, seed)):
                e = f"{r['device_name']}, torch {r['torch']}"
                environments[e] = environments.get(e, 0) + 1
        manifest = {"made_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "status": rep["status"],
                    "records": rep["records"], "expected": rep["expected"],
                    "records_that_run_all_cannot_repair": sum(len(j[k]) for j in rep["jobs"] for k in (
                        "present_twice", "not_planned", "benefit_not_finite", "wrong_job_or_draw")),
                    "jobs": [{k: j[k] for k in ("job", "records", "expected", "status")} for j in rep["jobs"]],
                    "records_by_hardware_and_software": environments, "files": files}
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(zip_path)), exist_ok=True)
    shutil.copyfile(tmp, zip_path + ".part")
    os.replace(zip_path + ".part", zip_path)
    os.remove(tmp)
    verify(zip_path)
    return manifest


def verify(zip_path):
    """Read the finished zip back and compare every file with the manifest."""
    with zipfile.ZipFile(zip_path) as z:
        manifest = json.loads(z.read("MANIFEST.json"))
        names = set(z.namelist()) - {"MANIFEST.json"}
        if names != {f["file"] for f in manifest["files"]}:
            raise SystemExit("ERROR: the zip does not contain the files named in its manifest.")
        for f in manifest["files"]:
            if K.hashlib.sha256(z.read(f["file"])).hexdigest() != f["sha256"]:
                raise SystemExit(f"ERROR: {f['file']} is damaged inside the zip.")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--zip", required=True)
    a = p.parse_args()
    m = package(a.out, a.zip)
    print(f"Packed {len(m['files'])} files, {m['records']} of {m['expected']} records: {m['status']}")
    print(f"The zip is {os.path.getsize(a.zip) / 1e6:.1f} MB: {a.zip}")
