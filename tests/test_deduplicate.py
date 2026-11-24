"""Tests for structure-based replicate aggregation and discordance."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from chem_curate.bioactivity import pactivity_from_nm
from chem_curate.deduplicate import DeduplicateConfig, aggregate_replicates
from chem_curate.standardize import standardize_smiles


def _row(smiles: str, value_nm: float, compound_id: str = "X") -> dict:
    std = standardize_smiles(smiles)
    assert std.success
    return {
        "compound_id": compound_id,
        "canonical_smiles": std.canonical_smiles,
        "inchikey": std.inchikey,
        "smiles_input": smiles,
        "pActivity": pactivity_from_nm(value_nm),
        "standard_value_nM": value_nm,
    }


def test_consistent_replicates_use_median_and_small_range():
    # 12 nM and 15 nM: log range is small
    smiles = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"  # caffeine
    df = pd.DataFrame(
        [
            _row(smiles, 50000, "CAF"),
            _row(smiles, 45000, "CAF"),
        ]
    )
    curated, audit = aggregate_replicates(df)
    assert len(curated) == 1
    assert curated.iloc[0]["n_replicates"] == 2
    assert curated.iloc[0]["discordant"] == False
    expected = pd.Series(
        [pactivity_from_nm(50000), pactivity_from_nm(45000)]
    ).median()
    assert curated.iloc[0]["pActivity"] == pytest.approx(expected)
    assert curated.iloc[0]["pActivity_range"] < 0.1
    assert audit.empty


def test_discordant_replicates_flagged_by_default():
    smiles = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
    # 12, 15, 2000 nM — range > 1 log unit
    df = pd.DataFrame(
        [
            _row(smiles, 12, "IMA"),
            _row(smiles, 15, "IMA"),
            _row(smiles, 2000, "IMA"),
        ]
    )
    curated, audit = aggregate_replicates(df)
    assert len(curated) == 1
    assert curated.iloc[0]["discordant"] == True
    assert curated.iloc[0]["n_replicates"] == 3
    spread = pactivity_from_nm(12) - pactivity_from_nm(2000)
    assert curated.iloc[0]["pActivity_range"] == pytest.approx(spread)
    assert curated.iloc[0]["pActivity_range"] > 1.0
    # Median of the three pActivity values.
    expected = pd.Series(
        [pactivity_from_nm(12), pactivity_from_nm(15), pactivity_from_nm(2000)]
    ).median()
    assert curated.iloc[0]["pActivity"] == pytest.approx(expected)
    assert len(audit) == 1
    assert audit.iloc[0]["reason"] == "discordant_replicates"
    assert audit.iloc[0]["status"] == "flagged"


def test_discordant_policy_drop_removes_group():
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    df = pd.DataFrame([_row(smiles, 1), _row(smiles, 10000)])  # 1 nM vs 10 uM
    curated, audit = aggregate_replicates(
        df, config=DeduplicateConfig(discordant_policy="drop")
    )
    assert curated.empty
    assert len(audit) == 1
    assert audit.iloc[0]["status"] == "dropped"
    assert audit.iloc[0]["reason"] == "discordant_replicates"


def test_mean_aggregation():
    smiles = "CCO"
    df = pd.DataFrame([_row(smiles, 10), _row(smiles, 100)])
    curated, _ = aggregate_replicates(
        df, config=DeduplicateConfig(aggregation="mean", discordance_threshold=10)
    )
    expected = (pactivity_from_nm(10) + pactivity_from_nm(100)) / 2
    assert curated.iloc[0]["pActivity"] == pytest.approx(expected)


def test_salt_and_parent_collapse_to_one_row():
    df = pd.DataFrame(
        [
            _row("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]", 50_000, "ASP"),
            _row("CC(=O)Oc1ccccc1C(=O)O", 45_000, "ASP"),
        ]
    )
    curated, _ = aggregate_replicates(df)
    assert len(curated) == 1
    assert curated.iloc[0]["n_replicates"] == 2
    assert curated.iloc[0]["canonical_smiles"] == "CC(=O)Oc1ccccc1C(=O)O"


def test_group_by_canonical_smiles():
    smiles = "CCO"
    df = pd.DataFrame([_row(smiles, 10), _row(smiles, 20)])
    curated, _ = aggregate_replicates(
        df, config=DeduplicateConfig(group_key="canonical_smiles")
    )
    assert len(curated) == 1
    assert curated.iloc[0]["n_replicates"] == 2


def test_single_measurement_has_zero_range():
    df = pd.DataFrame([_row("CCO", 10)])
    curated, audit = aggregate_replicates(df)
    assert curated.iloc[0]["n_replicates"] == 1
    assert curated.iloc[0]["pActivity_range"] == 0.0
    assert curated.iloc[0]["discordant"] == False
    assert audit.empty
    assert math.isfinite(curated.iloc[0]["pActivity"])
