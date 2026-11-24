"""Command-line interface for chem-curate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chem_curate import __version__
from chem_curate.pipeline import CurationConfig, curate_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chem-curate",
        description=(
            "Curate bioactivity datasets (ChEMBL / PubChem / CSV exports) "
            "into reproducible, ML/QSAR-ready tables. Standardizes structures, "
            "harmonizes activity units, aggregates replicates, and annotates "
            "PAINS/Brenk alerts plus drug-likeness descriptors."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example: chem-curate examples/sample_chembl_like.csv "
            "-o curated.csv --report report.md --dropped dropped.csv"
        ),
    )
    parser.add_argument(
        "input",
        help="Input CSV (comment lines starting with # are ignored)",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Path to write the curated, ML-ready CSV",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Path to write the curation report (.md or .json, by suffix)",
    )
    parser.add_argument(
        "--report-json",
        default=None,
        help="Optional extra path for a JSON copy of the report",
    )
    parser.add_argument(
        "--dropped",
        default=None,
        help="Path to write the dropped/flagged audit CSV",
    )
    parser.add_argument("--smiles-col", default="smiles", help="SMILES column name")
    parser.add_argument(
        "--value-col",
        default="standard_value",
        help="Bioactivity value column name",
    )
    parser.add_argument(
        "--units-col",
        default="standard_units",
        help="Bioactivity units column name",
    )
    parser.add_argument(
        "--relation-col",
        default="standard_relation",
        help="Assay relation/qualifier column name",
    )
    parser.add_argument(
        "--id-col",
        default="compound_id",
        help="Optional compound identifier column",
    )
    parser.add_argument(
        "--name-col",
        default="compound_name",
        help="Optional compound name column",
    )
    parser.add_argument(
        "--type-col",
        default="standard_type",
        help="Optional activity type column (IC50, Ki, pIC50, …)",
    )
    parser.add_argument(
        "--canonicalize-tautomers",
        action="store_true",
        help="Canonicalize tautomers with RDKit TautomerEnumerator",
    )
    parser.add_argument(
        "--disconnect-metals",
        action="store_true",
        help="Run RDKit MetalDisconnector before fragment choosing",
    )
    parser.add_argument(
        "--keep-mixtures",
        action="store_true",
        help="Keep multi-organic-component mixtures (default: drop them)",
    )
    parser.add_argument(
        "--keep-inorganic",
        action="store_true",
        help="Keep compounds with no carbon atoms",
    )
    parser.add_argument(
        "--keep-organometallic",
        action="store_true",
        help="Keep organometallic compounds",
    )
    parser.add_argument("--mw-min", type=float, default=None, help="Drop molecules below this MW")
    parser.add_argument("--mw-max", type=float, default=None, help="Drop molecules above this MW")
    parser.add_argument(
        "--qualifier-policy",
        choices=["keep_exact", "drop_censored", "keep_all"],
        default="keep_exact",
        help=(
            "How to treat assay qualifiers. keep_exact keeps only '='; "
            "drop_censored also keeps '~'; keep_all retains < / > values."
        ),
    )
    parser.add_argument(
        "--aggregation",
        choices=["median", "mean"],
        default="median",
        help="How to aggregate replicate pActivity values",
    )
    parser.add_argument(
        "--group-by",
        choices=["inchikey", "canonical_smiles"],
        default="inchikey",
        help="Structure key used to group replicates",
    )
    parser.add_argument(
        "--discordance-threshold",
        type=float,
        default=1.0,
        help="Flag/drop groups whose pActivity range exceeds this log-unit threshold",
    )
    parser.add_argument(
        "--discordant-policy",
        choices=["flag", "drop"],
        default="flag",
        help="flag keeps discordant structures and marks them; drop removes them",
    )
    parser.add_argument(
        "--no-alerts",
        action="store_true",
        help="Skip PAINS/Brenk annotation and descriptor calculation",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"chem-curate {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        parser.error(f"input file not found: {input_path}")

    id_col = args.id_col if args.id_col else None
    name_col = args.name_col if args.name_col else None
    type_col = args.type_col if args.type_col else None

    config = CurationConfig(
        smiles_col=args.smiles_col,
        value_col=args.value_col,
        units_col=args.units_col,
        relation_col=args.relation_col,
        compound_id_col=id_col,
        compound_name_col=name_col,
        activity_type_col=type_col,
        disconnect_metals=args.disconnect_metals,
        canonicalize_tautomers=args.canonicalize_tautomers,
        drop_mixtures=not args.keep_mixtures,
        drop_inorganic=not args.keep_inorganic,
        drop_organometallic=not args.keep_organometallic,
        mw_min=args.mw_min,
        mw_max=args.mw_max,
        qualifier_policy=args.qualifier_policy,
        group_key=args.group_by,
        aggregation=args.aggregation,
        discordance_threshold=args.discordance_threshold,
        discordant_policy=args.discordant_policy,
        add_alerts=not args.no_alerts,
        source=str(input_path),
    )

    result = curate_dataset(input_path, config=config)
    written = result.write(
        output=args.output,
        dropped=args.dropped,
        report=args.report,
        report_json=args.report_json,
    )

    report = result.report
    sys.stdout.write(
        f"chem-curate {__version__}: {report.n_input} input rows → "
        f"{report.n_final} ML-ready structures\n"
        f"  valid SMILES {report.n_valid_smiles} | "
        f"standardized {report.n_standardized} | "
        f"unit-harmonized {report.n_unit_harmonized} | "
        f"deduplicated {report.n_deduplicated}\n"
        f"  PAINS {report.n_pains} | Brenk {report.n_brenk} | "
        f"discordant {report.n_discordant} | "
        f"censored dropped {report.n_censored}\n"
    )
    for label, path in written.items():
        sys.stdout.write(f"  wrote {label}: {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
