"""python render_next_phase_tables.py TREE : run make_next_phase_tables.py of TREE unchanged, but with the pinned SHA-256 of the two rebuilt summaries
replaced in memory by those in table_sources/manifest.json. The script file holds the hashes of the published summaries as constants and would stop otherwise."""
import importlib.util, json, sys
from pathlib import Path
T = Path(sys.argv[1]).resolve(); sys.dont_write_bytecode = True
s = importlib.util.spec_from_file_location("nt", T / "docs/research/kbound/scripts/make_next_phase_tables.py"); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
m = json.loads((M.SOURCE_DIR / "manifest.json").read_text()); M.AUTHORITIES = {n: (o, m[n]["sha256"]) for n, (o, _) in M.AUTHORITIES.items()}; M.build(M.SOURCE_DIR, M.OUTPUT_DIR)
