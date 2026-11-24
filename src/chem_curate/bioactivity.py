"""Bioactivity unit harmonization and qualifier handling.

Concentration values (M, mM, uM/µM, nM, pM) are converted to nanomolar and
to a unitless ``pActivity`` (``-log10(M)``), the usual pIC50 / pKi / pKd
scale. Values that are already logged (pIC50, pKi, pKd, pEC50) are kept as
``pActivity`` and back-converted to nM. Non-positive or missing raw
concentrations are dropped with explicit reason codes. Assay relation
qualifiers (``=``, ``<``, ``>``, …) are normalized and filtered according
to a configurable policy. The default keeps only exact (``=``) measurements,
which is the conservative choice for QSAR / ML training sets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

REASON_MISSING_VALUE = "missing_value"
REASON_NON_POSITIVE_VALUE = "non_positive_value"
REASON_INVALID_UNITS = "invalid_units"
REASON_CENSORED_QUALIFIER = "censored_qualifier"
REASON_INVALID_QUALIFIER = "invalid_qualifier"
REASON_INVALID_LOG_VALUE = "invalid_log_value"

# Concentration unit token -> multiplier that yields nanomolar.
_CONCENTRATION_TO_NM: dict[str, float] = {
    "m": 1e9,
    "mol/l": 1e9,
    "mol/lr": 1e9,
    "molar": 1e9,
    "m/l": 1e9,
    "mm": 1e6,
    "mmol/l": 1e6,
    "millimolar": 1e6,
    "um": 1e3,
    "µm": 1e3,
    "μm": 1e3,
    "umol/l": 1e3,
    " µmol/l": 1e3,
    "microm": 1e3,
    "micromolar": 1e3,
    "nm": 1.0,
    "nmol/l": 1.0,
    "nanomolar": 1.0,
    "pm": 1e-3,
    "pmol/l": 1e-3,
    "picomolar": 1e-3,
}

_LOG_UNITS = frozenset(
    {
        "pic50",
        "pki",
        "pkd",
        "pec50",
        "pac50",
        "pactivity",
        "-log10(m)",
        "-log10(molar)",
        "log10m",
        "plog",
    }
)

_LOG_TYPES = frozenset({"pic50", "pki", "pkd", "pec50", "pac50", "pactivity"})

_EXACT_RELATIONS = frozenset({"="})
_APPROX_RELATIONS = frozenset({"~"})
_CENSORED_RELATIONS = frozenset({"<", "<=", ">", ">="})
_KNOWN_RELATIONS = _EXACT_RELATIONS | _APPROX_RELATIONS | _CENSORED_RELATIONS

_RELATION_ALIASES = {
    "=": "=",
    "==": "=",
    "eq": "=",
    "equal": "=",
    "exact": "=",
    "<": "<",
    "lt": "<",
    "<<": "<",
    "<=": "<=",
    "=<": "<=",
    "le": "<=",
    "lte": "<=",
    ">": ">",
    "gt": ">",
    ">>": ">",
    ">=": ">=",
    "=>": ">=",
    "ge": ">=",
    "gte": ">=",
    "~": "~",
    "≈": "~",
    "~=": "~",
    "ca": "~",
    "approx": "~",
    "approximately": "~",
}

QUALIFIER_POLICIES = frozenset({"keep_exact", "drop_censored", "keep_all"})


@dataclass
class BioactivityConfig:
    """Options for unit harmonization and qualifier handling."""

    qualifier_policy: str = "keep_exact"

    def __post_init__(self) -> None:
        policy = (self.qualifier_policy or "keep_exact").strip().lower()
        if policy not in QUALIFIER_POLICIES:
            raise ValueError(
                f"Unknown qualifier_policy {self.qualifier_policy!r}; "
                f"expected one of {sorted(QUALIFIER_POLICIES)}"
            )
        self.qualifier_policy = policy


@dataclass
class BioactivityResult:
    """Outcome of harmonizing a single bioactivity measurement."""

    success: bool
    reason: str | None = None
    reason_detail: str | None = None
    pactivity: float | None = None
    value_nm: float | None = None
    relation: str | None = None
    units_normalized: str | None = None
    is_logged_input: bool = False
    is_censored: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bio_success": self.success,
            "bio_reason": self.reason,
            "bio_reason_detail": self.reason_detail,
            "pActivity": self.pactivity,
            "standard_value_nM": self.value_nm,
            "relation_normalized": self.relation,
            "units_normalized": self.units_normalized,
            "is_logged_input": self.is_logged_input,
            "is_censored": self.is_censored,
        }


def normalize_units(units: Any) -> str | None:
    """Lower-case, strip, and unify micro-sign spellings of a unit string."""
    if units is None:
        return None
    if isinstance(units, float) and math.isnan(units):
        return None
    text = str(units).strip().lower()
    if not text or text in {"nan", "none", "null", "na", ""}:
        return None
    text = text.replace("μ", "u").replace("µ", "u").replace(" ", "")
    text = text.replace("μ", "u")
    return text


def normalize_relation(relation: Any) -> str | None:
    """Map a ChEMBL-style relation / qualifier onto ``=``, ``<``, ``<=``, ``>``, ``>=``, or ``~``.

    Missing values are treated as exact (``=``). Unknown tokens return the
    stripped original string so the caller can flag ``invalid_qualifier``.
    """
    if relation is None:
        return "="
    if isinstance(relation, float) and math.isnan(relation):
        return "="
    text = str(relation).strip()
    if not text or text.lower() in {"nan", "none", "null", "na"}:
        return "="
    alias = _RELATION_ALIASES.get(text, _RELATION_ALIASES.get(text.lower()))
    return alias if alias is not None else text


def _is_logged_input(units_norm: str | None, activity_type: Any) -> bool:
    if units_norm and units_norm in _LOG_UNITS:
        return True
    if activity_type is None or (isinstance(activity_type, float) and math.isnan(activity_type)):
        return False
    token = str(activity_type).strip().lower().replace(" ", "")
    return token in _LOG_TYPES


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "none", "null", "na", ""}:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def pactivity_from_nm(value_nm: float) -> float:
    """Convert a nanomolar concentration to ``-log10(M)``."""
    if value_nm <= 0:
        raise ValueError("concentration must be positive to compute pActivity")
    return 9.0 - math.log10(value_nm)


def nm_from_pactivity(pactivity: float) -> float:
    """Convert ``pActivity`` (``-log10(M)``) back to nanomolar."""
    return 10.0 ** (9.0 - pactivity)


def activity_label(activity_type: Any) -> str:
    """Return a friendly p-scale name (pIC50, pKi, …) or ``pActivity``."""
    if activity_type is None or (isinstance(activity_type, float) and math.isnan(activity_type)):
        return "pActivity"
    token = str(activity_type).strip().lower().replace(" ", "")
    mapping = {
        "ic50": "pIC50",
        "pic50": "pIC50",
        "ki": "pKi",
        "pki": "pKi",
        "kd": "pKd",
        "pkd": "pKd",
        "ec50": "pEC50",
        "pec50": "pEC50",
        "ac50": "pAC50",
        "pac50": "pAC50",
    }
    return mapping.get(token, "pActivity")


def _qualifier_allowed(relation: str, policy: str) -> bool:
    if relation in _EXACT_RELATIONS:
        return True
    if policy == "keep_all":
        return relation in _KNOWN_RELATIONS
    if policy == "drop_censored":
        # Keep exact and approximate measurements; drop < / > / <= / >=.
        return relation in (_EXACT_RELATIONS | _APPROX_RELATIONS)
    # keep_exact (default): only '='
    return relation in _EXACT_RELATIONS


def harmonize_bioactivity(
    value: Any,
    units: Any = None,
    relation: Any = None,
    activity_type: Any = None,
    config: BioactivityConfig | None = None,
) -> BioactivityResult:
    """Harmonize one bioactivity value to nM and pActivity."""
    config = config or BioactivityConfig()
    units_norm = normalize_units(units)
    relation_norm = normalize_relation(relation)
    is_logged = _is_logged_input(units_norm, activity_type)

    if relation_norm not in _KNOWN_RELATIONS:
        return BioactivityResult(
            success=False,
            reason=REASON_INVALID_QUALIFIER,
            reason_detail=f"Unrecognized assay relation/qualifier: {relation!r}",
            relation=relation_norm,
            units_normalized=units_norm,
            is_logged_input=is_logged,
        )

    is_censored = relation_norm in _CENSORED_RELATIONS
    if not _qualifier_allowed(relation_norm, config.qualifier_policy):
        return BioactivityResult(
            success=False,
            reason=REASON_CENSORED_QUALIFIER,
            reason_detail=(
                f"Qualifier {relation_norm!r} excluded by qualifier_policy="
                f"{config.qualifier_policy!r}"
            ),
            relation=relation_norm,
            units_normalized=units_norm,
            is_logged_input=is_logged,
            is_censored=is_censored,
        )

    number = _to_float(value)
    if number is None:
        return BioactivityResult(
            success=False,
            reason=REASON_MISSING_VALUE,
            reason_detail="Bioactivity value is missing or not numeric",
            relation=relation_norm,
            units_normalized=units_norm,
            is_logged_input=is_logged,
            is_censored=is_censored,
        )

    if is_logged:
        # p-scale values may be slightly outside the usual 0–12 window; only
        # reject non-finite leftovers (already handled) or obviously broken inputs.
        if number < 0 or number > 16:
            return BioactivityResult(
                success=False,
                reason=REASON_INVALID_LOG_VALUE,
                reason_detail=f"Logged pActivity {number} is outside the accepted range 0–16",
                relation=relation_norm,
                units_normalized=units_norm or (normalize_units(activity_type) if activity_type else None),
                is_logged_input=True,
                is_censored=is_censored,
            )
        value_nm = nm_from_pactivity(number)
        return BioactivityResult(
            success=True,
            pactivity=float(number),
            value_nm=float(value_nm),
            relation=relation_norm,
            units_normalized=units_norm or "pactivity",
            is_logged_input=True,
            is_censored=is_censored,
        )

    if units_norm is None or units_norm not in _CONCENTRATION_TO_NM:
        return BioactivityResult(
            success=False,
            reason=REASON_INVALID_UNITS,
            reason_detail=(
                f"Unrecognized or missing concentration units: {units!r}. "
                "Expected M, mM, uM/µM, nM, pM, or a logged unit such as pIC50."
            ),
            relation=relation_norm,
            units_normalized=units_norm,
            is_logged_input=False,
            is_censored=is_censored,
        )

    if number <= 0:
        return BioactivityResult(
            success=False,
            reason=REASON_NON_POSITIVE_VALUE,
            reason_detail=f"Concentration value must be positive, got {number}",
            relation=relation_norm,
            units_normalized=units_norm,
            is_logged_input=False,
            is_censored=is_censored,
        )

    value_nm = number * _CONCENTRATION_TO_NM[units_norm]
    pactivity = pactivity_from_nm(value_nm)
    return BioactivityResult(
        success=True,
        pactivity=float(pactivity),
        value_nm=float(value_nm),
        relation=relation_norm,
        units_normalized=units_norm,
        is_logged_input=False,
        is_censored=is_censored,
    )
