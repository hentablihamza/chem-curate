"""Tests for structure standardization."""

from __future__ import annotations

from rdkit import Chem

from chem_curate.standardize import StandardizeConfig, standardize_smiles


def test_invalid_smiles_is_flagged():
    result = standardize_smiles("C1CCCCC")  # unclosed ring
    assert result.success == False
    assert result.reason == "invalid_smiles"
    assert result.canonical_smiles is None


def test_empty_and_missing_smiles():
    for value in ("", "   ", None, "nan"):
        result = standardize_smiles(value)
        assert result.success == False
        assert result.reason == "empty_smiles"


def test_salt_is_stripped_and_charge_neutralized():
    # Aspirin sodium -> parent aspirin
    result = standardize_smiles("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    assert result.success
    assert result.canonical_smiles == "CC(=O)Oc1ccccc1C(=O)O"
    assert result.inchikey == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"

    # Fluoxetine hydrochloride -> parent fluoxetine
    result = standardize_smiles("CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1.Cl")
    assert result.success
    parent = Chem.MolFromSmiles(result.canonical_smiles)
    assert parent is not None
    assert not any(atom.GetSymbol() == "Cl" and atom.GetFormalCharge() == 0 and atom.GetDegree() == 0 for atom in parent.GetAtoms())
    # The HCl counter-ion is gone; the parent still has the CF3 chlorines? No, F not Cl in fluoxetine parent... CF3 has F. No organic Cl.
    assert all(atom.GetSymbol() != "Cl" for atom in parent.GetAtoms())


def test_hcl_and_parent_share_inchikey():
    salt = standardize_smiles("CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1.Cl")
    parent = standardize_smiles("CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1")
    assert salt.success and parent.success
    assert salt.inchikey == parent.inchikey
    assert salt.canonical_smiles == parent.canonical_smiles


def test_mixture_of_two_organics_is_dropped():
    result = standardize_smiles("CCO.CC(=O)O")
    assert result.success == False
    assert result.reason == "mixture"
    assert result.n_organic_fragments == 2


def test_salt_is_not_treated_as_mixture():
    result = standardize_smiles("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    assert result.success
    assert result.n_organic_fragments == 1


def test_keep_mixtures_when_configured():
    result = standardize_smiles(
        "CCO.CC(=O)O",
        config=StandardizeConfig(drop_mixtures=False),
    )
    assert result.success
    # Largest-fragment chooser keeps one of the two organics.
    assert result.canonical_smiles in {"CCO", "CC(=O)O"}


def test_inorganic_is_dropped():
    result = standardize_smiles("[Na+].[Cl-]")
    assert result.success == False
    assert result.reason == "inorganic"


def test_organometallic_is_dropped():
    # Ferrocene
    result = standardize_smiles("[Fe](c1ccccc1)c1ccccc1")
    # Some ferrocene SMILES may not parse; fall back to a simple organometallic.
    if not result.success and result.reason == "invalid_smiles":
        result = standardize_smiles("c1ccccc1[Fe]")
    assert result.reason == "organometallic"
    assert result.success == False


def test_keep_organometallic_when_configured():
    result = standardize_smiles(
        "c1ccccc1[Fe]",
        config=StandardizeConfig(drop_organometallic=False),
    )
    assert result.success
    assert result.canonical_smiles is not None


def test_mw_bounds():
    too_small = standardize_smiles("C", config=StandardizeConfig(mw_min=50))
    assert too_small.success == False
    assert too_small.reason == "mw_below_min"

    too_large = standardize_smiles(
        "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",  # C40
        config=StandardizeConfig(mw_max=100),
    )
    assert too_large.success == False
    assert too_large.reason == "mw_above_max"

    ok = standardize_smiles("CCO", config=StandardizeConfig(mw_min=10, mw_max=200))
    assert ok.success


def test_tautomer_canonicalization_unifies_forms():
    hydroxy = "Oc1ccccn1"
    pyridone = "O=C1NC=CC=C1"
    without = StandardizeConfig(canonicalize_tautomers=False)
    with_t = StandardizeConfig(canonicalize_tautomers=True)

    a = standardize_smiles(hydroxy, config=with_t)
    b = standardize_smiles(pyridone, config=with_t)
    assert a.success and b.success
    assert a.canonical_smiles == b.canonical_smiles
    assert a.inchikey == b.inchikey

    # Without tautomer canonicalization the two input forms typically differ.
    c = standardize_smiles(hydroxy, config=without)
    d = standardize_smiles(pyridone, config=without)
    assert c.success and d.success
    assert c.canonical_smiles != d.canonical_smiles


def test_isomeric_and_nonisomeric_smiles():
    result = standardize_smiles("C[C@H](N)C(=O)O")  # L-alanine
    assert result.success
    assert "@" in result.canonical_smiles
    assert "@" not in result.canonical_smiles_noniso
    assert result.inchikey.endswith("N") or len(result.inchikey) == 27


def test_metal_disconnector_runs():
    # Should not raise, even if the molecule has no metals.
    result = standardize_smiles(
        "CC(=O)O",
        config=StandardizeConfig(disconnect_metals=True),
    )
    assert result.success
    assert result.canonical_smiles == "CC(=O)O"
