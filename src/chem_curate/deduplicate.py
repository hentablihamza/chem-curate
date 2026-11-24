"""Structure-based duplicate aggregation and discordance flagging.

Replicate measurements of the same standardized structure (InChIKey or
canonical SMILES) are aggregated with a median (default) or mean. The
spread is reported as ``pActivity_range = max - min`` in log units. Groups
whose range exceeds a threshold (default 1.0 log unit, a classic ChEMBL /
Fourches-style curation rule) are flagged or dropped, depending on policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

REASON_DISCORDANT_REPLICATES = "discordant_replicates"

GROUP_KEYS = frozenset({"inchikey", "canonical_smiles"})
AGGREGATIONS = frozenset({"median", "mean"})
DISCORDANT_POLICIES = frozenset({"flag", "drop"})


@dataclass
class DeduplicateConfig:
    """Options for replicate aggregation."""

    group_key: Literal["inchikey", "canonical_smiles"] = "inchikey"
    aggregation: Literal["median", "mean"] = "median"
    discordance_threshold: float = 1.0
    discordant_policy: Literal["flag", "drop"] = "flag"

    def __post_init__(self) -> None:
        if self.group_key not in GROUP_KEYS:
            raise ValueError(
                f"Unknown group_key {self.group_key!r}; expected one of {sorted(GROUP_KEYS)}"
            )
        if self.aggregation not in AGGREGATIONS:
            raise ValueError(
                f"Unknown aggregation {self.aggregation!r}; expected one of {sorted(AGGREGATIONS)}"
            )
        if self.discordant_policy not in DISCORDANT_POLICIES:
            raise ValueError(
                f"Unknown discordant_policy {self.discordant_policy!r}; "
                f"expected one of {sorted(DISCORDANT_POLICIES)}"
            )
        if self.discordance_threshold < 0:
            raise ValueError("discordance_threshold must be non-negative")

    @property
    def group_column(self) -> str:
        return "inchikey" if self.group_key == "inchikey" else "canonical_smiles"


def _aggregate_value(values: pd.Series, how: str) -> float:
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if array.size == 0:
        return float("nan")
    if how == "mean":
        return float(np.mean(array))
    return float(np.median(array))


def _first_non_null(series: pd.Series) -> Any:
    for value in series:
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def _join_unique(series: pd.Series, sep: str = "; ") -> str | None:
    seen: list[str] = []
    for value in series:
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        text = str(value).strip()
        if text and text not in seen:
            seen.append(text)
    if not seen:
        return None
    return sep.join(seen)


def aggregate_replicates(
    df: pd.DataFrame,
    config: DeduplicateConfig | None = None,
    pactivity_col: str = "pActivity",
    preserve_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate replicate rows that share the same standardized structure.

    Parameters
    ----------
    df:
        Rows that have already been structure-standardized and unit-harmonized.
        Must contain the grouping column and ``pactivity_col``.
    config:
        Aggregation options.
    pactivity_col:
        Name of the log-unit activity column.
    preserve_columns:
        Extra columns whose first non-null (or unique joined) value is kept.

    Returns
    -------
    curated:
        One row per unique structure, with aggregated ``pActivity``,
        ``standard_value_nM``, ``n_replicates``, ``pActivity_range``, and
        ``discordant``. Discordant groups are omitted when
        ``discordant_policy='drop'``.
    discordant_audit:
        One audit row per dropped (or flagged) discordant group, with
        reason ``discordant_replicates``.
    """
    from chem_curate.bioactivity import nm_from_pactivity

    config = config or DeduplicateConfig()
    if df.empty:
        empty = df.copy()
        for col in ("n_replicates", "pActivity_range", "discordant", "pActivity_std"):
            if col not in empty.columns:
                empty[col] = pd.Series(dtype="object")
        return empty, empty.iloc[0:0].copy()

    key = config.group_column
    if key not in df.columns:
        raise KeyError(f"Grouping column {key!r} is missing from the data frame")
    if pactivity_col not in df.columns:
        raise KeyError(f"Activity column {pactivity_col!r} is missing from the data frame")

    working = df.copy()
    if "_source_row" not in working.columns:
        working["_source_row"] = range(len(working))

    curated_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    default_preserve = [
        col
        for col in (
            "compound_id",
            "compound_name",
            "canonical_smiles",
            "canonical_smiles_noniso",
            "inchikey",
            "smiles_input",
            "standard_type",
            "relation_normalized",
            "activity_label",
        )
        if col in working.columns
    ]
    extra = [col for col in (preserve_columns or []) if col in working.columns]
    keep_cols = list(dict.fromkeys(default_preserve + extra + [key]))

    for group_value, group in working.groupby(key, sort=False, dropna=False):
        values = pd.to_numeric(group[pactivity_col], errors="coerce").dropna()
        n_replicates = int(len(group))
        if values.empty:
            pactivity = float("nan")
            spread = float("nan")
            std = float("nan")
        else:
            pactivity = _aggregate_value(values, config.aggregation)
            spread = float(values.max() - values.min()) if len(values) else 0.0
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0

        discordant = bool(
            pd.notna(spread) and n_replicates > 1 and spread > config.discordance_threshold
        )

        record: dict[str, Any] = {}
        for col in keep_cols:
            if col not in group.columns:
                continue
            if col in {"canonical_smiles", "canonical_smiles_noniso", "inchikey"}:
                record[col] = _first_non_null(group[col])
            elif col in {"compound_id", "compound_name", "standard_type", "smiles_input"}:
                record[col] = _join_unique(group[col])
            else:
                record[col] = _first_non_null(group[col])

        record[key] = group_value
        record[pactivity_col] = pactivity
        record["standard_value_nM"] = (
            float(nm_from_pactivity(pactivity)) if pd.notna(pactivity) else float("nan")
        )
        record["n_replicates"] = n_replicates
        record["pActivity_range"] = 0.0 if n_replicates == 1 and pd.isna(spread) else spread
        if n_replicates == 1 and pd.isna(record["pActivity_range"]):
            record["pActivity_range"] = 0.0
        record["pActivity_std"] = std if pd.notna(std) else 0.0
        record["discordant"] = discordant
        record["source_rows"] = _join_unique(group["_source_row"].astype(str), sep=",")
        record["_source_row"] = int(group["_source_row"].iloc[0])

        # Carry through any other input columns (first non-null), without
        # overwriting fields we already set.
        for col in group.columns:
            if col in record or col.startswith("_"):
                continue
            if col in {
                pactivity_col,
                "standard_value_nM",
                "n_replicates",
                "pActivity_range",
                "pActivity_std",
                "discordant",
                "source_rows",
            }:
                continue
            record[col] = _first_non_null(group[col])

        if discordant:
            audit_rows.append(
                {
                    "_source_row": int(group["_source_row"].iloc[0]),
                    "stage": "deduplicate",
                    "status": "dropped" if config.discordant_policy == "drop" else "flagged",
                    "reason": REASON_DISCORDANT_REPLICATES,
                    "reason_detail": (
                        f"{n_replicates} replicates of {key}={group_value} have a "
                        f"pActivity range of {spread:.3f} (threshold "
                        f"{config.discordance_threshold})"
                    ),
                    "compound_id": record.get("compound_id"),
                    "compound_name": record.get("compound_name"),
                    "smiles_input": record.get("smiles_input"),
                    "canonical_smiles": record.get("canonical_smiles"),
                    "inchikey": record.get("inchikey"),
                    "pActivity": pactivity,
                    "pActivity_range": spread,
                    "n_replicates": n_replicates,
                }
            )
            if config.discordant_policy == "drop":
                continue

        curated_rows.append(record)

    curated = pd.DataFrame(curated_rows)
    audit = pd.DataFrame(audit_rows)
    return curated, audit
