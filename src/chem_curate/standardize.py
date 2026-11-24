"""RDKit-based chemical structure standardization.

The default pipeline follows common ChEMBL / QSAR-curation practice:

1. Parse SMILES and flag invalid or empty structures with a reason code.
2. Optionally disconnect metals.
3. Detect multi-organic-component mixtures (salts with a single organic
   parent plus a counter-ion are *not* mixtures).
4. Keep the largest fragment and neutralize charges.
5. Optionally canonicalize tautomers.
6. Optionally drop inorganic or organometallic compounds and apply MW bounds.
7. Emit canonical isomeric / non-isomeric SMILES and a standard InChIKey.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

# Atoms treated as non-metals when classifying organometallic compounds.
NON_METAL_ATOMIC_NUMS = frozenset(
    {
        1,
        2,  # H, He
        5,
        6,
        7,
        8,
        9,
        10,  # B–Ne
        14,
        15,
        16,
        17,
        18,  # Si–Ar
        33,
        34,
        35,
        36,  # As–Kr
        52,
        53,
        54,  # Te–Xe
        85,
        86,  # At, Rn
    }
)

REASON_EMPTY_SMILES = "empty_smiles"
REASON_INVALID_SMILES = "invalid_smiles"
REASON_MIXTURE = "mixture"
REASON_INORGANIC = "inorganic"
REASON_ORGANOMETALLIC = "organometallic"
REASON_MW_BELOW_MIN = "mw_below_min"
REASON_MW_ABOVE_MAX = "mw_above_max"
REASON_STANDARDIZATION_FAILED = "standardization_failed"


@dataclass
class StandardizeConfig:
    """Options for the structure standardization pipeline."""

    disconnect_metals: bool = False
    canonicalize_tautomers: bool = False
    drop_mixtures: bool = True
    drop_inorganic: bool = True
    drop_organometallic: bool = True
    mw_min: float | None = None
    mw_max: float | None = None


@dataclass
class StandardizeResult:
    """Outcome of standardizing a single SMILES string."""

    smiles_input: str | None
    success: bool
    reason: str | None = None
    reason_detail: str | None = None
    canonical_smiles: str | None = None
    canonical_smiles_noniso: str | None = None
    inchikey: str | None = None
    n_fragments_input: int | None = None
    n_organic_fragments: int | None = None
    mw: float | None = None
    mol: Any = None

    def to_dict(self, include_mol: bool = False) -> dict[str, Any]:
        data = {
            "smiles_input": self.smiles_input,
            "std_success": self.success,
            "std_reason": self.reason,
            "std_reason_detail": self.reason_detail,
            "canonical_smiles": self.canonical_smiles,
            "canonical_smiles_noniso": self.canonical_smiles_noniso,
            "inchikey": self.inchikey,
            "n_fragments_input": self.n_fragments_input,
            "n_organic_fragments": self.n_organic_fragments,
            "mw_std": self.mw,
        }
        if include_mol:
            data["mol"] = self.mol
        return data


def is_organic(mol: Chem.Mol) -> bool:
    """Return True if the molecule contains at least one carbon atom."""
    return any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms())


def has_metal(mol: Chem.Mol) -> bool:
    """Return True if the molecule contains a metal (or metalloid-metal) atom."""
    return any(atom.GetAtomicNum() not in NON_METAL_ATOMIC_NUMS for atom in mol.GetAtoms())


def parse_smiles(smiles: str | None) -> tuple[Chem.Mol | None, str | None, str | None]:
    """Parse a SMILES string.

    Returns ``(mol, reason, detail)``. ``mol`` is set only on success.
    """
    if smiles is None:
        return None, REASON_EMPTY_SMILES, "SMILES is missing"
    if isinstance(smiles, float):  # NaN from pandas
        return None, REASON_EMPTY_SMILES, "SMILES is missing"
    text = str(smiles).strip()
    if not text or text.lower() in {"nan", "none", "null", "na"}:
        return None, REASON_EMPTY_SMILES, "SMILES is empty"

    logger = RDLogger.logger()
    logger.setLevel(RDLogger.CRITICAL)
    try:
        mol = Chem.MolFromSmiles(text, sanitize=False)
        if mol is None:
            return None, REASON_INVALID_SMILES, f"RDKit could not parse SMILES: {text}"
        try:
            Chem.SanitizeMol(mol)
        except Exception as exc:  # noqa: BLE001 - RDKit raises various sanitization errors
            return None, REASON_INVALID_SMILES, f"SMILES failed sanitization: {exc}"
    finally:
        logger.setLevel(RDLogger.INFO)

    mol.SetProp("_Name", text)
    return mol, None, None


def _fragment_mols(mol: Chem.Mol) -> list[Chem.Mol]:
    return list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True))


def _organic_fragments(mol: Chem.Mol) -> list[Chem.Mol]:
    return [frag for frag in _fragment_mols(mol) if is_organic(frag)]


def _standardize_mol(
    mol: Chem.Mol,
    config: StandardizeConfig,
) -> Chem.Mol:
    work = Chem.Mol(mol)
    if config.disconnect_metals:
        disconnector = rdMolStandardize.MetalDisconnector()
        work = disconnector.Disconnect(work)

    chooser = rdMolStandardize.LargestFragmentChooser()
    work = chooser.choose(work)

    uncharger = rdMolStandardize.Uncharger()
    work = uncharger.uncharge(work)

    try:
        Chem.SanitizeMol(work)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"sanitization after neutralization failed: {exc}") from exc

    if config.canonicalize_tautomers:
        enumerator = rdMolStandardize.TautomerEnumerator()
        canonical = enumerator.Canonicalize(work)
        if canonical is not None:
            work = canonical
            try:
                Chem.SanitizeMol(work)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"sanitization after tautomer canonicalization failed: {exc}") from exc

    return work


def standardize_mol(
    mol: Chem.Mol,
    config: StandardizeConfig | None = None,
    smiles_input: str | None = None,
) -> StandardizeResult:
    """Standardize an RDKit molecule according to ``config``."""
    config = config or StandardizeConfig()
    if smiles_input is None:
        try:
            smiles_input = Chem.MolToSmiles(mol, isomericSmiles=True)
        except Exception:  # noqa: BLE001
            smiles_input = None

    try:
        _log_block = rdBase.BlockLogs()
        work = Chem.Mol(mol)
        if config.disconnect_metals:
            disconnector = rdMolStandardize.MetalDisconnector()
            work = disconnector.Disconnect(work)

        fragments = _fragment_mols(work)
        organic = [frag for frag in fragments if is_organic(frag)]
        n_fragments = len(fragments)
        n_organic = len(organic)

        if config.drop_mixtures and n_organic > 1:
            return StandardizeResult(
                smiles_input=smiles_input,
                success=False,
                reason=REASON_MIXTURE,
                reason_detail=(
                    f"Input contains {n_organic} organic fragments; "
                    "mixtures are dropped by default"
                ),
                n_fragments_input=n_fragments,
                n_organic_fragments=n_organic,
            )

        parent = _standardize_mol(mol, config)

        if config.drop_inorganic and not is_organic(parent):
            return StandardizeResult(
                smiles_input=smiles_input,
                success=False,
                reason=REASON_INORGANIC,
                reason_detail="Standardized structure contains no carbon atoms",
                n_fragments_input=n_fragments,
                n_organic_fragments=n_organic,
                mol=parent,
            )

        if config.drop_organometallic and has_metal(parent):
            return StandardizeResult(
                smiles_input=smiles_input,
                success=False,
                reason=REASON_ORGANOMETALLIC,
                reason_detail="Standardized structure contains a metal atom",
                n_fragments_input=n_fragments,
                n_organic_fragments=n_organic,
                mw=float(Descriptors.MolWt(parent)),
                mol=parent,
            )

        mw = float(Descriptors.MolWt(parent))
        if config.mw_min is not None and mw < config.mw_min:
            return StandardizeResult(
                smiles_input=smiles_input,
                success=False,
                reason=REASON_MW_BELOW_MIN,
                reason_detail=f"MW {mw:.2f} is below minimum {config.mw_min}",
                n_fragments_input=n_fragments,
                n_organic_fragments=n_organic,
                mw=mw,
                mol=parent,
            )
        if config.mw_max is not None and mw > config.mw_max:
            return StandardizeResult(
                smiles_input=smiles_input,
                success=False,
                reason=REASON_MW_ABOVE_MAX,
                reason_detail=f"MW {mw:.2f} is above maximum {config.mw_max}",
                n_fragments_input=n_fragments,
                n_organic_fragments=n_organic,
                mw=mw,
                mol=parent,
            )

        canonical = Chem.MolToSmiles(parent, isomericSmiles=True, canonical=True)
        canonical_noniso = Chem.MolToSmiles(parent, isomericSmiles=False, canonical=True)
        try:
            inchikey = Chem.MolToInchiKey(parent) or None
        except Exception as exc:  # noqa: BLE001
            return StandardizeResult(
                smiles_input=smiles_input,
                success=False,
                reason=REASON_STANDARDIZATION_FAILED,
                reason_detail=f"InChIKey generation failed: {exc}",
                n_fragments_input=n_fragments,
                n_organic_fragments=n_organic,
                mw=mw,
                mol=parent,
            )
        if not inchikey:
            return StandardizeResult(
                smiles_input=smiles_input,
                success=False,
                reason=REASON_STANDARDIZATION_FAILED,
                reason_detail="InChIKey generation returned an empty value",
                n_fragments_input=n_fragments,
                n_organic_fragments=n_organic,
                mw=mw,
                mol=parent,
            )

        return StandardizeResult(
            smiles_input=smiles_input,
            success=True,
            canonical_smiles=canonical,
            canonical_smiles_noniso=canonical_noniso,
            inchikey=inchikey,
            n_fragments_input=n_fragments,
            n_organic_fragments=n_organic,
            mw=mw,
            mol=parent,
        )
    except Exception as exc:  # noqa: BLE001
        return StandardizeResult(
            smiles_input=smiles_input,
            success=False,
            reason=REASON_STANDARDIZATION_FAILED,
            reason_detail=str(exc),
        )


def standardize_smiles(
    smiles: str | None,
    config: StandardizeConfig | None = None,
) -> StandardizeResult:
    """Parse and standardize a single SMILES string."""
    config = config or StandardizeConfig()
    mol, reason, detail = parse_smiles(smiles)
    if mol is None:
        raw = None if smiles is None else str(smiles)
        return StandardizeResult(
            smiles_input=raw,
            success=False,
            reason=reason,
            reason_detail=detail,
        )
    return standardize_mol(mol, config=config, smiles_input=str(smiles).strip())
