"""The pinned POEM source must at least expose its documented CLI."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.clone_requirements import needs_poem_submodule, needs_sar_submodule


@needs_poem_submodule
@needs_sar_submodule
def test_pinned_poem_help_is_runnable() -> None:
    repo = Path(__file__).resolve().parents[1]
    source = repo / "external" / "poem"
    python = os.environ.get("POEM_PYTHON")
    if not python:
        pytest.skip("POEM_PYTHON does not name an interpreter with the dependencies of POEM")
    # POEM imports models.Res but does not track that package. The runbook takes it
    # from the pinned SAR source (poem_dependency_bootstrap.py); so does this test.
    result = subprocess.run(
        [python, str(source / "main.py"), "--help"],
        cwd=source,
        env={**os.environ, "PYTHONPATH": str(repo / "external" / "sar_official")},
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "--method" in result.stdout
