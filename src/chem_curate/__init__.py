"""chem-curate: reproducible bioactivity and structure curation for QSAR / ML."""

from rdkit import rdBase

# MolStandardize is chatty at the info level; keep the default UX quiet.
rdBase.DisableLog("rdApp.info")
rdBase.DisableLog("rdApp.warning")

from chem_curate.alerts import annotate_molecule, annotate_smiles, compute_descriptors, match_alerts
from chem_curate.bioactivity import (
    BioactivityConfig,
    BioactivityResult,
    harmonize_bioactivity,
    nm_from_pactivity,
    pactivity_from_nm,
)
from chem_curate.deduplicate import DeduplicateConfig, aggregate_replicates
from chem_curate.pipeline import CurationConfig, CurationResult, curate_dataset, read_input_csv
from chem_curate.report import CurationReport
from chem_curate.standardize import (
    StandardizeConfig,
    StandardizeResult,
    standardize_mol,
    standardize_smiles,
)

__version__ = "0.1.0"
__all__ = [
    "BioactivityConfig",
    "BioactivityResult",
    "CurationConfig",
    "CurationReport",
    "CurationResult",
    "DeduplicateConfig",
    "StandardizeConfig",
    "StandardizeResult",
    "aggregate_replicates",
    "annotate_molecule",
    "annotate_smiles",
    "compute_descriptors",
    "curate_dataset",
    "read_input_csv",
    "harmonize_bioactivity",
    "match_alerts",
    "nm_from_pactivity",
    "pactivity_from_nm",
    "standardize_mol",
    "standardize_smiles",
    "__version__",
]
