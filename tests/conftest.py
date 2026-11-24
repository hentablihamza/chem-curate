"""Shared fixtures for the chem-curate test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CSV = REPO_ROOT / "examples" / "sample_chembl_like.csv"


@pytest.fixture
def example_csv() -> Path:
    return EXAMPLE_CSV
