"""Tests for PAINS / Brenk alerts and drug-likeness descriptors."""

from __future__ import annotations

import pytest

from rdkit import Chem

from chem_curate.alerts import annotate_molecule, annotate_smiles, compute_descriptors
from chem_curate.standardize import standardize_smiles


def test_catechol_is_flagged_as_pains():
    mol = Chem.MolFromSmiles("Oc1ccccc1O")
    result = annotate_molecule(mol)
    assert result["pains_flag"] == True
    assert "catechol" in result["pains_alerts"].lower()


def test_rhodanine_is_flagged_as_pains():
    mol = Chem.MolFromSmiles("O=C1CSC(=S)N1c1ccccc1")
    result = annotate_molecule(mol)
    assert result["pains_flag"] == True
    assert "rhod" in result["pains_alerts"].lower()


def test_brenk_descriptions_are_populated_for_known_alerts():
    # Catechol also has a Brenk rule named "catechol".
    result = annotate_smiles("Oc1ccccc1O")
    assert result["brenk_flag"] == True
    assert "catechol" in result["brenk_alerts"].lower()


def test_clean_drug_has_no_pains():
    # Aspirin should not trip PAINS A/B/C.
    result = annotate_smiles("CC(=O)Oc1ccccc1C(=O)O")
    assert result["pains_flag"] == False
    assert result["pains_alerts"] == ""
    assert result["mw"] > 100
    assert result["lipinski_violations"] == 0


def test_descriptors_match_expected_ranges():
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    desc = compute_descriptors(mol)
    assert 179 < desc["mw"] < 182
    assert 0.5 < desc["clogp"] < 2.0
    assert desc["hbd"] == 1
    assert desc["hba"] == 3
    assert desc["tpsa"] > 50
    assert desc["rotbonds"] == 2
    assert 0.0 < desc["qed"] <= 1.0
    assert desc["lipinski_violations"] == 0


def test_lipinski_violations_count():
    # A very large, lipophilic, H-bond-rich peptide-like SMILES is unnecessary;
    # construct a molecule that clearly exceeds MW 500.
    long_alkane = "C" * 40  # C40H82, MW ~ 562, logP very high, HBD=0, HBA=0
    mol = Chem.MolFromSmiles(long_alkane)
    desc = compute_descriptors(mol)
    assert desc["mw"] > 500
    assert desc["clogp"] > 5
    assert desc["lipinski_violations"] >= 2


def test_annotate_none_is_safe():
    result = annotate_molecule(None)
    assert result["pains_flag"] == False
    assert result["mw"] is None


def test_alerts_work_on_standardized_salt_parent():
    from rdkit.Chem import Descriptors

    std = standardize_smiles("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    result = annotate_molecule(std.mol)
    expected = float(Descriptors.MolWt(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")))
    assert result["mw"] == pytest.approx(expected, rel=1e-6)
