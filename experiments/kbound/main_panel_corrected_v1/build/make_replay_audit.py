"""Hash inventory that docs/research/kbound/scripts/replay_cifar_current_arithmetic.py needs (--audit). python make_replay_audit.py TREE OUT
The archived audit file lists the hashes of the July records, so it cannot authenticate the corrected ones. This lists the files of TREE as they are now.
It records hashes only; it is not a repetition of the archived paired-array audit."""
import hashlib, json, sys
from pathlib import Path
T = Path(sys.argv[1]); P = "experiments/kbound/results/reconciled_panels_v1/"
names = [P + "canonical_panel_results.json", P + "source_manifest.json"] + [P + f"source/cifar10c/per_condition_cifar10c_tent_seed{s}.json" for s in range(5)]
rows = [dict(relative_path=n, root_role="active_checkout", status="READ", bytes=(T / n).stat().st_size, sha256=hashlib.sha256((T / n).read_bytes()).hexdigest()) for n in names]
out = Path(sys.argv[2]); out.write_text(json.dumps(dict(schema="hash-inventory-for-replay", scope="hashes of the corrected tree; not the archived paired-array audit", source_inventory=rows), indent=1) + "\n"); print(hashlib.sha256(out.read_bytes()).hexdigest())
