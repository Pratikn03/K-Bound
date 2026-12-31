"""Verify the unpacked bundle and the data files against the stored SHA-256 values.

  python check_data.py --data-root DATA --report FILE.json
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True
import kb_common as K  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data-root", required=True)
p.add_argument("--report", required=True)
a = p.parse_args()
sums = K.read_json(K.bundle_path(K.CHECKSUMS))
rows, bad = [], []
for kind, root in (("bundle", K.BUNDLE), ("data", a.data_root)):
    for rel, want in sums[kind].items():
        path = os.path.join(root, rel)
        got = K.sha256(path) if os.path.exists(path) else "missing"
        rows.append({"kind": kind, "file": rel, "expected": want, "found": got, "ok": got == want})
        if got != want:
            bad.append(f"{rel}: {'missing' if got == 'missing' else 'different content'}")
        elif kind == "data":
            print(f"ok  {rel}")
K.write_json(a.report, {"passed": not bad, "files": rows})
if bad:
    sys.exit("ERROR: these files are not the expected ones:\n  " + "\n  ".join(bad)
             + "\nTo repeat the download: delete the folder \"data\" inside your Drive folder, choose Runtime, "
             "Disconnect and delete runtime, then Run all.")
print(f"All {len(rows)} files are right: the image files are exactly those of the original study, the bundle is undamaged.")
