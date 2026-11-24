"""Tests for bioactivity unit harmonization and qualifier handling."""

from __future__ import annotations

import math

import pytest

from chem_curate.bioactivity import (
    BioactivityConfig,
    harmonize_bioactivity,
    nm_from_pactivity,
    pactivity_from_nm,
)


def test_concentration_units_convert_to_nm_and_pactivity():
    # 1 M = 1e9 nM; pActivity = 9 - log10(value_nM).
    cases = {
        "M": (1e-9, 1.0, 9.0),         # 1e-9 M = 1 nM, p=9
        "mM": (1.0, 1e6, 3.0),         # 1 mM = 1e6 nM, p=3
        "uM": (1.0, 1e3, 6.0),         # 1 uM = 1e3 nM, p=6
        "µM": (1.0, 1e3, 6.0),
        "μM": (1.0, 1e3, 6.0),
        "nM": (1.0, 1.0, 9.0),
        "pM": (1.0, 1e-3, 12.0),       # 1 pM = 0.001 nM, p=12
    }
    for units, (value, expected_nm, expected_p) in cases.items():
        result = harmonize_bioactivity(value, units=units, relation="=")
        assert result.success, f"{units}: {result.reason_detail}"
        assert result.value_nm == pytest.approx(expected_nm)
        assert result.pactivity == pytest.approx(expected_p)


def test_micromolar_spellings():
    for units in ("uM", "µM", "μM", "uM ", "micromolar", "umol/l"):
        result = harmonize_bioactivity(2.0, units=units)
        assert result.success, units
        assert result.value_nm == pytest.approx(2000.0)
        assert result.pactivity == pytest.approx(9 - math.log10(2000))


def test_already_logged_pic50():
    result = harmonize_bioactivity(7.5, units="pIC50", activity_type="pIC50")
    assert result.success
    assert result.is_logged_input
    assert result.pactivity == pytest.approx(7.5)
    assert result.value_nm == pytest.approx(nm_from_pactivity(7.5))
    # 7.5 = 10^(9-7.5) nM = 31.622... nM
    assert result.value_nm == pytest.approx(10 ** (9 - 7.5))


def test_logged_value_detected_from_activity_type_alone():
    result = harmonize_bioactivity(6.2, units=None, activity_type="pKi")
    assert result.success
    assert result.is_logged_input
    assert result.pactivity == pytest.approx(6.2)


def test_pactivity_roundtrip():
    for nm in (0.55, 1.0, 12.0, 1000.0, 50000.0):
        p = pactivity_from_nm(nm)
        assert nm_from_pactivity(p) == pytest.approx(nm)


def test_missing_and_non_positive_values():
    missing = harmonize_bioactivity(None, units="nM")
    assert missing.success == False
    assert missing.reason == "missing_value"

    blank = harmonize_bioactivity("", units="nM")
    assert blank.reason == "missing_value"

    zero = harmonize_bioactivity(0, units="nM")
    assert zero.success == False
    assert zero.reason == "non_positive_value"

    negative = harmonize_bioactivity(-5, units="uM")
    assert negative.reason == "non_positive_value"


def test_invalid_units():
    result = harmonize_bioactivity(10, units="mg/kg")
    assert result.success == False
    assert result.reason == "invalid_units"


def test_default_policy_drops_censored_qualifiers():
    for rel in ("<", "<=", ">", ">=", "~"):
        result = harmonize_bioactivity(100, units="nM", relation=rel)
        assert result.success == False
        if rel == "~":
            assert result.reason == "censored_qualifier"
        else:
            assert result.reason == "censored_qualifier"
        assert result.is_censored or rel == "~"


def test_drop_censored_keeps_approximate():
    approx = harmonize_bioactivity(
        100, units="nM", relation="~", config=BioactivityConfig(qualifier_policy="drop_censored")
    )
    assert approx.success
    assert approx.relation == "~"

    censored = harmonize_bioactivity(
        100, units="nM", relation=">", config=BioactivityConfig(qualifier_policy="drop_censored")
    )
    assert censored.success == False
    assert censored.reason == "censored_qualifier"


def test_keep_all_retains_censored_values():
    result = harmonize_bioactivity(
        10000, units="nM", relation=">", config=BioactivityConfig(qualifier_policy="keep_all")
    )
    assert result.success
    assert result.is_censored
    assert result.pactivity == pytest.approx(5.0)  # 10000 nM


def test_missing_relation_treated_as_exact():
    result = harmonize_bioactivity(1.0, units="nM", relation=None)
    assert result.success
    assert result.relation == "="


def test_invalid_qualifier():
    result = harmonize_bioactivity(1.0, units="nM", relation=">>>")
    assert result.success == False
    assert result.reason == "invalid_qualifier"


def test_logged_value_out_of_range():
    result = harmonize_bioactivity(25, units="pIC50")
    assert result.success == False
    assert result.reason == "invalid_log_value"
