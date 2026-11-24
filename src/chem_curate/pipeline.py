"""End-to-end bioactivity dataset curation pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from chem_curate.alerts import annotate_molecule, annotate_smiles
from chem_curate.bioactivity import (
    BioactivityConfig,
    activity_label,
    harmonize_bioactivity,
)
from chem_curate.deduplicate import DeduplicateConfig, aggregate_replicates
from chem_curate.report import CurationReport
from chem_curate.standardize import StandardizeConfig, standardize_smiles

def read_input_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV, ignoring only full-line ``#`` comments.

    Using pandas' ``comment='#'`` would also truncate fields that contain
    a hash (for example a SMILES triple bond, ``C#C``), so we strip
    comment lines ourselves and then parse the remainder normally.
    """
    destination = Path(path)
    kept: list[str] = []
    with destination.open(encoding="utf-8") as handle:
        for line in handle:
            if line.lstrip().startswith("#"):
                continue
            kept.append(line)
    if not kept:
        raise ValueError(f"No data rows found in {destination}")
    return pd.read_csv(StringIO("".join(kept)))


AUDIT_COLUMNS = [
    "_source_row",
    "stage",
    "status",
    "reason",
    "reason_detail",
    "compound_id",
    "compound_name",
    "smiles_input",
    "canonical_smiles",
    "inchikey",
    "pActivity",
    "pActivity_range",
    "n_replicates",
]


@dataclass
class CurationConfig:
    """Configuration for :func:`curate_dataset`."""

    smiles_col: str = "smiles"
    value_col: str = "standard_value"
    units_col: str = "standard_units"
    relation_col: str = "standard_relation"
    compound_id_col: str | None = "compound_id"
    compound_name_col: str | None = "compound_name"
    activity_type_col: str | None = "standard_type"

    disconnect_metals: bool = False
    canonicalize_tautomers: bool = False
    drop_mixtures: bool = True
    drop_inorganic: bool = True
    drop_organometallic: bool = True
    mw_min: float | None = None
    mw_max: float | None = None

    qualifier_policy: str = "keep_exact"

    group_key: str = "inchikey"
    aggregation: str = "median"
    discordance_threshold: float = 1.0
    discordant_policy: str = "flag"

    add_alerts: bool = True
    source: str | None = None

    def standardize_config(self) -> StandardizeConfig:
        return StandardizeConfig(
            disconnect_metals=self.disconnect_metals,
            canonicalize_tautomers=self.canonicalize_tautomers,
            drop_mixtures=self.drop_mixtures,
            drop_inorganic=self.drop_inorganic,
            drop_organometallic=self.drop_organometallic,
            mw_min=self.mw_min,
            mw_max=self.mw_max,
        )

    def bioactivity_config(self) -> BioactivityConfig:
        return BioactivityConfig(qualifier_policy=self.qualifier_policy)

    def deduplicate_config(self) -> DeduplicateConfig:
        return DeduplicateConfig(
            group_key=self.group_key,  # type: ignore[arg-type]
            aggregation=self.aggregation,  # type: ignore[arg-type]
            discordance_threshold=self.discordance_threshold,
            discordant_policy=self.discordant_policy,  # type: ignore[arg-type]
        )


@dataclass
class CurationResult:
    """Curated table, audit trail, and structured report."""

    curated: pd.DataFrame
    dropped: pd.DataFrame
    report: CurationReport
    config: CurationConfig = field(default_factory=CurationConfig)

    def write(
        self,
        output: str | Path | None = None,
        dropped: str | Path | None = None,
        report: str | Path | None = None,
        report_json: str | Path | None = None,
    ) -> dict[str, Path]:
        """Write curated / audit CSVs and the report to disk."""
        written: dict[str, Path] = {}
        if output is not None:
            path = Path(output)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.curated.to_csv(path, index=False)
            written["output"] = path
        if dropped is not None:
            path = Path(dropped)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.dropped.to_csv(path, index=False)
            written["dropped"] = path
        if report is not None:
            written["report"] = self.report.write(report)
        if report_json is not None:
            written["report_json"] = self.report.write(report_json)
        return written


def _optional_col(df: pd.DataFrame, name: str | None) -> pd.Series:
    if name and name in df.columns:
        return df[name]
    return pd.Series([None] * len(df), index=df.index)


def _audit_record(
    source_row: int,
    stage: str,
    status: str,
    reason: str,
    reason_detail: str | None,
    compound_id: Any = None,
    compound_name: Any = None,
    smiles_input: Any = None,
    canonical_smiles: Any = None,
    inchikey: Any = None,
    pactivity: Any = None,
    pactivity_range: Any = None,
    n_replicates: Any = None,
) -> dict[str, Any]:
    return {
        "_source_row": source_row,
        "stage": stage,
        "status": status,
        "reason": reason,
        "reason_detail": reason_detail,
        "compound_id": compound_id,
        "compound_name": compound_name,
        "smiles_input": smiles_input,
        "canonical_smiles": canonical_smiles,
        "inchikey": inchikey,
        "pActivity": pactivity,
        "pActivity_range": pactivity_range,
        "n_replicates": n_replicates,
    }


def curate_dataset(
    data: pd.DataFrame | str | Path,
    config: CurationConfig | None = None,
    **overrides: Any,
) -> CurationResult:
    """Curate a bioactivity table into an ML / QSAR-ready dataset.

    Parameters
    ----------
    data:
        A pandas DataFrame or a path to a CSV file. Lines starting with
        ``#`` are treated as comments.
    config:
        Pipeline configuration. Keyword arguments override fields on a
        copy of ``config`` (or of the defaults).
    """
    config = CurationConfig() if config is None else config
    if overrides:
        values = asdict(config)
        values.update(overrides)
        config = CurationConfig(**values)

    source_label = config.source
    if isinstance(data, (str, Path)):
        path = Path(data)
        source_label = source_label or str(path)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        frame = read_input_csv(path)
    else:
        frame = data.copy()
        source_label = source_label or "DataFrame"

    if config.smiles_col not in frame.columns:
        raise KeyError(
            f"SMILES column {config.smiles_col!r} is not in the input. "
            f"Available columns: {list(frame.columns)}"
        )

    working = frame.copy()
    working["_source_row"] = range(len(working))
    n_input = len(working)

    id_series = _optional_col(working, config.compound_id_col)
    name_series = _optional_col(working, config.compound_name_col)
    type_series = _optional_col(working, config.activity_type_col)
    value_series = _optional_col(working, config.value_col if config.value_col in working.columns else None)
    units_series = _optional_col(working, config.units_col if config.units_col in working.columns else None)
    relation_series = _optional_col(
        working, config.relation_col if config.relation_col in working.columns else None
    )

    # If the configured activity columns were missing, _optional_col already
    # returned a null series. Re-bind properly when the column exists.
    if config.value_col in working.columns:
        value_series = working[config.value_col]
    if config.units_col in working.columns:
        units_series = working[config.units_col]
    if config.relation_col in working.columns:
        relation_series = working[config.relation_col]

    std_config = config.standardize_config()
    bio_config = config.bioactivity_config()

    audit_rows: list[dict[str, Any]] = []
    kept_rows: list[dict[str, Any]] = []

    n_valid_smiles = 0
    n_standardized = 0
    n_empty_smiles = 0
    n_invalid_smiles = 0
    n_dropped_mixtures = 0
    n_dropped_inorganic = 0
    n_dropped_organometallic = 0
    n_dropped_mw = 0
    n_dropped_bioactivity = 0
    n_censored = 0
    reason_counts: dict[str, int] = {}

    def bump(reason: str | None) -> None:
        if not reason:
            return
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    for idx, row in working.iterrows():
        source_row = int(row["_source_row"])
        smiles_raw = row[config.smiles_col]
        compound_id = id_series.loc[idx] if len(id_series) else None
        compound_name = name_series.loc[idx] if len(name_series) else None

        std = standardize_smiles(smiles_raw, config=std_config)
        parsed_ok = std.reason not in {"empty_smiles", "invalid_smiles"}
        if std.reason == "empty_smiles":
            n_empty_smiles += 1
        elif std.reason == "invalid_smiles":
            n_invalid_smiles += 1
        elif std.reason is None or parsed_ok:
            # Parsed successfully even if later filters failed.
            n_valid_smiles += 1

        if not std.success:
            if std.reason == "mixture":
                n_dropped_mixtures += 1
            elif std.reason == "inorganic":
                n_dropped_inorganic += 1
            elif std.reason == "organometallic":
                n_dropped_organometallic += 1
            elif std.reason in {"mw_below_min", "mw_above_max"}:
                n_dropped_mw += 1
            bump(std.reason)
            audit_rows.append(
                _audit_record(
                    source_row=source_row,
                    stage="standardize",
                    status="dropped",
                    reason=std.reason or "standardization_failed",
                    reason_detail=std.reason_detail,
                    compound_id=compound_id,
                    compound_name=compound_name,
                    smiles_input=std.smiles_input,
                    canonical_smiles=std.canonical_smiles,
                    inchikey=std.inchikey,
                )
            )
            continue

        # Valid + passed all structure filters.
        n_standardized += 1

        bio = harmonize_bioactivity(
            value=value_series.loc[idx] if len(value_series) else None,
            units=units_series.loc[idx] if len(units_series) else None,
            relation=relation_series.loc[idx] if len(relation_series) else None,
            activity_type=type_series.loc[idx] if len(type_series) else None,
            config=bio_config,
        )
        if not bio.success:
            n_dropped_bioactivity += 1
            if bio.reason == "censored_qualifier":
                n_censored += 1
            bump(bio.reason)
            audit_rows.append(
                _audit_record(
                    source_row=source_row,
                    stage="bioactivity",
                    status="dropped",
                    reason=bio.reason or "invalid_units",
                    reason_detail=bio.reason_detail,
                    compound_id=compound_id,
                    compound_name=compound_name,
                    smiles_input=std.smiles_input,
                    canonical_smiles=std.canonical_smiles,
                    inchikey=std.inchikey,
                )
            )
            continue

        record = {col: row[col] for col in working.columns if col != "_source_row"}
        record["_source_row"] = source_row
        record["smiles_input"] = std.smiles_input
        record["canonical_smiles"] = std.canonical_smiles
        record["canonical_smiles_noniso"] = std.canonical_smiles_noniso
        record["inchikey"] = std.inchikey
        record["n_fragments_input"] = std.n_fragments_input
        record["n_organic_fragments"] = std.n_organic_fragments
        record["pActivity"] = bio.pactivity
        record["standard_value_nM"] = bio.value_nm
        record["relation_normalized"] = bio.relation
        record["units_normalized"] = bio.units_normalized
        record["is_logged_input"] = bio.is_logged_input
        record["is_censored"] = bio.is_censored
        record["activity_label"] = activity_label(
            type_series.loc[idx] if len(type_series) else None
        )
        record["_mol"] = std.mol
        if config.compound_id_col and config.compound_id_col in working.columns:
            record["compound_id"] = compound_id
        if config.compound_name_col and config.compound_name_col in working.columns:
            record["compound_name"] = compound_name
        kept_rows.append(record)

    n_unit_harmonized = len(kept_rows)
    kept = pd.DataFrame(kept_rows)

    # Deduplicate unique structures.
    if kept.empty:
        curated = pd.DataFrame()
        discordant_audit = pd.DataFrame(columns=AUDIT_COLUMNS)
        n_deduplicated = 0
        n_discordant = 0
        n_discordant_dropped = 0
    else:
        # n_deduplicated is the number of unique structures *before* dropping
        # discordant groups, so run a flag-only pass to count groups first
        # when the policy is 'drop'.
        count_config = config.deduplicate_config()
        flagged_curated, flagged_audit = aggregate_replicates(
            kept,
            config=DeduplicateConfig(
                group_key=count_config.group_key,
                aggregation=count_config.aggregation,
                discordance_threshold=count_config.discordance_threshold,
                discordant_policy="flag",
            ),
        )
        n_deduplicated = len(flagged_curated)
        n_discordant = int(flagged_curated["discordant"].fillna(False).sum()) if n_deduplicated else 0

        if count_config.discordant_policy == "drop":
            curated, discordant_audit = aggregate_replicates(kept, config=count_config)
            n_discordant_dropped = n_discordant
        else:
            curated = flagged_curated
            discordant_audit = flagged_audit
            n_discordant_dropped = 0

        if n_discordant:
            reason_counts["discordant_replicates"] = (
                reason_counts.get("discordant_replicates", 0) + n_discordant
            )
        if not discordant_audit.empty:
            audit_rows.extend(discordant_audit.to_dict(orient="records"))

    # Alerts and descriptors on the final curated set.
    n_pains = 0
    n_brenk = 0
    if config.add_alerts and not curated.empty:
        annotations: list[dict[str, Any]] = []
        if "_mol" in curated.columns:
            for mol, smiles in zip(curated["_mol"], curated["canonical_smiles"]):
                if mol is not None:
                    annotations.append(annotate_molecule(mol))
                else:
                    annotations.append(annotate_smiles(smiles))
        else:
            annotations = [annotate_smiles(s) for s in curated["canonical_smiles"]]
        annot_df = pd.DataFrame(annotations, index=curated.index)
        for col in annot_df.columns:
            curated[col] = annot_df[col]
        n_pains = int(curated["pains_flag"].fillna(False).sum())
        n_brenk = int(curated["brenk_flag"].fillna(False).sum())

        # Flag-but-keep PAINS / Brenk hits in the audit trail.
        for _, flagged in curated[curated["pains_flag"].fillna(False) | curated["brenk_flag"].fillna(False)].iterrows():
            reasons = []
            details = []
            if flagged.get("pains_flag"):
                reasons.append("pains_alert")
                details.append(f"PAINS: {flagged.get('pains_alerts')}")
                bump("pains_alert")
            if flagged.get("brenk_flag"):
                reasons.append("brenk_alert")
                details.append(f"Brenk: {flagged.get('brenk_alerts')}")
                bump("brenk_alert")
            audit_rows.append(
                _audit_record(
                    source_row=int(flagged.get("_source_row", -1)),
                    stage="alerts",
                    status="flagged",
                    reason="+".join(reasons),
                    reason_detail="; ".join(details),
                    compound_id=flagged.get("compound_id"),
                    compound_name=flagged.get("compound_name"),
                    smiles_input=flagged.get("smiles_input"),
                    canonical_smiles=flagged.get("canonical_smiles"),
                    inchikey=flagged.get("inchikey"),
                    pactivity=flagged.get("pActivity"),
                    pactivity_range=flagged.get("pActivity_range"),
                    n_replicates=flagged.get("n_replicates"),
                )
            )

    if "_mol" in curated.columns:
        curated = curated.drop(columns=["_mol"])

    n_final = len(curated)

    # Stable column order for the curated table.
    preferred = [
        "compound_id",
        "compound_name",
        "canonical_smiles",
        "canonical_smiles_noniso",
        "inchikey",
        "standard_type",
        "activity_label",
        "pActivity",
        "standard_value_nM",
        "relation_normalized",
        "n_replicates",
        "pActivity_range",
        "pActivity_std",
        "discordant",
        "pains_flag",
        "pains_alerts",
        "brenk_flag",
        "brenk_alerts",
        "mw",
        "clogp",
        "hbd",
        "hba",
        "tpsa",
        "rotbonds",
        "qed",
        "lipinski_violations",
        "smiles_input",
        "source_rows",
    ]
    if not curated.empty:
        front = [col for col in preferred if col in curated.columns]
        rest = [col for col in curated.columns if col not in front and not col.startswith("_")]
        curated = curated[front + rest].reset_index(drop=True)
        for bool_col in ("discordant", "pains_flag", "brenk_flag", "is_logged_input", "is_censored"):
            if bool_col in curated.columns:
                curated[bool_col] = curated[bool_col].fillna(False).astype(bool)


    dropped = pd.DataFrame(audit_rows)
    if dropped.empty:
        dropped = pd.DataFrame(columns=AUDIT_COLUMNS)
    else:
        front = [col for col in AUDIT_COLUMNS if col in dropped.columns]
        rest = [col for col in dropped.columns if col not in front]
        dropped = dropped[front + rest].sort_values(
            by=["stage", "_source_row"], kind="mergesort"
        ).reset_index(drop=True)

    notes = [
        "pActivity is -log10(M). standard_value_nM is the equivalent nanomolar concentration.",
        "Replicates are grouped by standardized InChIKey (or canonical SMILES) and aggregated "
        f"with the {config.aggregation}.",
        f"Discordant groups have pActivity_range > {config.discordance_threshold} log units "
        f"(policy: {config.discordant_policy}).",
        f"Qualifier policy is {config.qualifier_policy!r}: only exact '=' measurements "
        "are kept by default.",
    ]
    if source_label and "sample_chembl_like" in str(source_label):
        notes.insert(
            0,
            "Input is the bundled synthetic demo dataset; values are illustrative and are not real assay results.",
        )

    report = CurationReport(
        n_input=n_input,
        n_valid_smiles=n_valid_smiles,
        n_standardized=n_standardized,
        n_unit_harmonized=n_unit_harmonized,
        n_deduplicated=n_deduplicated,
        n_final=n_final,
        n_invalid_smiles=n_invalid_smiles,
        n_empty_smiles=n_empty_smiles,
        n_dropped_mixtures=n_dropped_mixtures,
        n_dropped_inorganic=n_dropped_inorganic,
        n_dropped_organometallic=n_dropped_organometallic,
        n_dropped_mw=n_dropped_mw,
        n_dropped_bioactivity=n_dropped_bioactivity,
        n_censored=n_censored,
        n_discordant=n_discordant,
        n_discordant_dropped=n_discordant_dropped,
        n_pains=n_pains,
        n_brenk=n_brenk,
        counts_by_reason=reason_counts,
        config=asdict(config),
        source=source_label,
        notes=notes,
    )
    return CurationResult(curated=curated, dropped=dropped, report=report, config=config)
