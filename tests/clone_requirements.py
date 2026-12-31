"""Skip conditions for things that a plain clone or a small environment lacks.

Each condition tests only whether a precondition is present. When it is
present, the marked test runs unchanged.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUBMODULE_HINT = "run `git submodule update --init`"


def _needs_submodule(name: str, filename: str):
    return pytest.mark.skipif(
        not (ROOT / "external" / name / filename).is_file(),
        reason=f"Git submodule external/{name} is not checked out; {SUBMODULE_HINT}",
    )


needs_tent_submodule = _needs_submodule("tent_official", "tent.py")
needs_sar_submodule = _needs_submodule("sar_official", "sar.py")
needs_poem_submodule = _needs_submodule("poem", "main.py")

needs_torchvision = pytest.mark.skipif(
    importlib.util.find_spec("torchvision") is None,
    reason="torchvision is not installed (see requirements-research.txt)",
)


def _scikit_learn_version() -> str:
    try:
        return importlib.metadata.version("scikit-learn")
    except importlib.metadata.PackageNotFoundError:
        return "none"


# The saved panel was computed with scikit-learn 1.8.0. The boosted-tree fits of
# other versions differ slightly, so an exact replay is defined for 1.8 only.
needs_scikit_learn_1_8 = pytest.mark.skipif(
    not _scikit_learn_version().startswith("1.8."),
    reason=f"exact replay needs scikit-learn 1.8.0; installed: {_scikit_learn_version()}",
)


def require_commit(commit: str) -> None:
    """Skip when a historical commit is missing, as in a shallow clone."""
    found = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if found.returncode != 0:
        pytest.skip(f"commit {commit[:12]} is not in this clone; the test needs the full Git history")
