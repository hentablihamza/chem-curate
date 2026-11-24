"""Medicinal-chemistry alerts and drug-likeness descriptors.

PAINS (A/B/C) and Brenk structural alerts are assigned with RDKit
``FilterCatalog``, including the matched alert descriptions. Core
descriptors (MW, cLogP, HBD, HBA, TPSA, rotatable bonds, QED, Lipinski
Ro5 violations) are computed on the standardized parent structure.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, Lipinski, QED

# Lipinski Rule-of-Five thresholds.
LIPINSKI_MW_MAX = 500.0
LIPINSKI_LOGP_MAX = 5.0
LIPINSKI_HBD_MAX = 5
LIPINSKI_HBA_MAX = 10


@lru_cache(maxsize=1)
def _pains_brenk_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(params)


def _is_pains_description(description: str) -> bool:
    text = description.lower()
    # RDKit PAINS family names look like "catechol_A(92)" or "rhod_sat_A(33)".
    # Brenk alerts are human-readable rule names such as "catechol" or
    # "Thiocarbonyl_group".
    pains_markers = ("_a(", "_b(", "_c(", "pains")
    return any(marker in text for marker in pains_markers)


def match_alerts(mol: Chem.Mol) -> dict[str, Any]:
    """Return PAINS / Brenk flags and the matched alert descriptions."""
    catalog = _pains_brenk_catalog()
    pains: list[str] = []
    brenk: list[str] = []
    for match in catalog.GetMatches(mol):
        description = match.GetDescription() or ""
        if not description:
            continue
        if _is_pains_description(description):
            if description not in pains:
                pains.append(description)
        else:
            if description not in brenk:
                brenk.append(description)
    return {
        "pains_flag": bool(pains),
        "pains_alerts": "; ".join(pains) if pains else "",
        "brenk_flag": bool(brenk),
        "brenk_alerts": "; ".join(brenk) if brenk else "",
    }


def compute_descriptors(mol: Chem.Mol) -> dict[str, Any]:
    """Compute core drug-likeness descriptors and Lipinski Ro5 violations."""
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    tpsa = float(Descriptors.TPSA(mol))
    rotbonds = int(Lipinski.NumRotatableBonds(mol))
    qed = float(QED.qed(mol))
    violations = int(
        (mw > LIPINSKI_MW_MAX)
        + (clogp > LIPINSKI_LOGP_MAX)
        + (hbd > LIPINSKI_HBD_MAX)
        + (hba > LIPINSKI_HBA_MAX)
    )
    return {
        "mw": mw,
        "clogp": clogp,
        "hbd": hbd,
        "hba": hba,
        "tpsa": tpsa,
        "rotbonds": rotbonds,
        "qed": qed,
        "lipinski_violations": violations,
    }


def annotate_molecule(mol: Chem.Mol | None) -> dict[str, Any]:
    """Compute alerts and descriptors for one molecule.

    Missing molecules yield empty alerts and null descriptors so the
    function is safe to map over a column that may contain failed parses.
    """
    empty = {
        "pains_flag": False,
        "pains_alerts": "",
        "brenk_flag": False,
        "brenk_alerts": "",
        "mw": None,
        "clogp": None,
        "hbd": None,
        "hba": None,
        "tpsa": None,
        "rotbonds": None,
        "qed": None,
        "lipinski_violations": None,
    }
    if mol is None:
        return empty
    result = empty.copy()
    result.update(match_alerts(mol))
    result.update(compute_descriptors(mol))
    return result


def mol_from_smiles(smiles: str | None) -> Chem.Mol | None:
    """Parse a (standardized) SMILES, returning None on failure."""
    if not smiles or not isinstance(smiles, str):
        return None
    return Chem.MolFromSmiles(smiles)


def annotate_smiles(smiles: str | None) -> dict[str, Any]:
    """Compute alerts and descriptors from a standardized SMILES string."""
    return annotate_molecule(mol_from_smiles(smiles))
