"""Shared imports for the R3 analyses. Model, split and loading code is imported from
revision_r1/e1 and revision_r2_controls/c3; nothing here refits or alters it.

NOTE: revision_r1/e11 executes on import and overwrites its own result file, so it must
not be imported; t3 therefore restates its three small functions and verifies them
against the stored e11 result.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
R1, R2 = HERE.parent / "revision_r1", HERE.parent / "revision_r2_controls"
sys.path[:0] = [str(R1), str(R2)]
from c3_heldout_severity import load_imagenet  # noqa: E402,F401
from e1_coverage_factorial import GBRT, fit_eval, load, primary_folds  # noqa: E402,F401

CANDIDATES = ("tent", "eata", "sar")


def stored(folder, name):
    return json.loads((folder / "results" / name).read_text())


def clean(x):
    """JSON-safe copy: numpy scalars to python, non-finite numbers to strings/null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None if math.isnan(x) else "inf"
    return x


def write(name, payload):
    import scipy
    import sklearn
    OUT.mkdir(exist_ok=True)
    payload = dict(status="RETROSPECTIVE_DESCRIPTIVE", python=sys.version.split()[0],
                   versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__), **payload)
    (OUT / name).write_text(json.dumps(clean(payload), indent=1, allow_nan=False) + "\n")
