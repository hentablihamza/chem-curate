"""End-to-end tests for curate_dataset and the example file."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from chem_curate import CurationConfig, curate_dataset
from chem_curate.bioactivity import nm_from_pactivity, pactivity_from_nm



def test_hash_in_smiles_survives_csv_roundtrip(tmp_path: Path):
    csv_path = tmp_path / "triple_bond.csv"
    csv_path.write_text(
        "# comment line\n"
        "smiles,standard_value,standard_units,standard_relation,compound_name\n"
        "C#Cc1ccccc1,2,nM,=,phenylacetylene\n",
        encoding="utf-8",
    )
    result = curate_dataset(csv_path, config=CurationConfig(add_alerts=False))
    assert result.report.n_input == 1
    assert result.report.n_final == 1
    assert result.curated.iloc[0]["canonical_smiles"].startswith("C#C")


def test_example_dataset_end_to_end(example_csv: Path, tmp_path: Path):
    result = curate_dataset(example_csv)
    report = result.report

    # 35 data rows in the bundled demo (comment lines ignored).
    assert report.n_input == 35
    # Invalid SMILES: "C1CCCCC"
    assert report.n_invalid_smiles == 1
    # Valid SMILES include the mixture, missing value, zero value, censored, etc.
    assert report.n_valid_smiles == 34
    # Mixture dropped after a successful parse.
    assert report.n_dropped_mixtures == 1
    # Standardized: valid SMILES minus the mixture (inorganic/organometallic/MW not present).
    assert report.n_standardized == 33

    # Bioactivity drops: censored gefitinib, missing nicotine, non-positive theophylline.
    assert report.n_censored == 1
    assert report.counts_by_reason.get("missing_value") == 1
    assert report.counts_by_reason.get("non_positive_value") == 1
    assert report.counts_by_reason.get("censored_qualifier") == 1
    assert report.n_unit_harmonized == 30  # 33 standardized - 3 bioactivity drops

    # Unique structures: caffeine collapses 2 rows; imatinib collapses 3.
    # 30 unit-harmonized rows - 1 extra caffeine - 2 extra imatinib = 27 unique.
    assert report.n_deduplicated == 27
    assert report.n_final == 27  # discordant policy is flag, so imatinib is kept
    assert report.n_discordant == 1
    assert report.n_discordant_dropped == 0

    # PAINS: catechol and N-phenylrhodanine should both be flagged.
    assert report.n_pains >= 2
    pains = result.curated[result.curated["pains_flag"].astype(bool)]
    pains_names = [str(name) for name in pains["compound_name"].tolist()]
    pains_alerts = " ".join(str(x) for x in pains["pains_alerts"].tolist()).lower()
    assert any("catechol" in name.lower() for name in pains_names)
    assert any("rhodanine" in name.lower() for name in pains_names)
    assert "catechol" in pains_alerts
    assert "rhod" in pains_alerts

    # Salts stripped: aspirin sodium and diclofenac sodium and fluoxetine HCl / metformin HCl.
    curated = result.curated
    aspirin = curated[curated["compound_name"].str.contains("Aspirin", na=False)].iloc[0]
    assert aspirin["canonical_smiles"] == "CC(=O)Oc1ccccc1C(=O)O"
    assert aspirin["inchikey"] == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    fluoxetine = curated[curated["compound_name"].str.contains("Fluoxetine", na=False)].iloc[0]
    assert "." not in fluoxetine["canonical_smiles"]

    # Unit conversion: ibuprofen 25 uM -> 25000 nM, pActivity = 9 - log10(25000)
    ibuprofen = curated[curated["compound_name"] == "Ibuprofen"].iloc[0]
    assert ibuprofen["standard_value_nM"] == pytest.approx(25000.0)
    assert ibuprofen["pActivity"] == pytest.approx(pactivity_from_nm(25000.0))

    # Already-logged pIC50 for salicylic acid.
    sal = curated[curated["compound_name"] == "Salicylic acid"].iloc[0]
    assert sal["pActivity"] == pytest.approx(4.5)
    assert sal["standard_value_nM"] == pytest.approx(nm_from_pactivity(4.5))

    # pM: estradiol 50 pM = 0.05 nM
    estradiol = curated[curated["compound_name"] == "Estradiol"].iloc[0]
    assert estradiol["standard_value_nM"] == pytest.approx(0.05)
    assert estradiol["pActivity"] == pytest.approx(pactivity_from_nm(0.05))

    # mM: metformin 1 mM = 1e6 nM
    met = curated[curated["compound_name"].str.contains("Metformin", na=False)].iloc[0]
    assert met["standard_value_nM"] == pytest.approx(1e6)

    # Caffeine consistent pair survives, not discordant.
    caf = curated[curated["compound_name"] == "Caffeine"].iloc[0]
    assert caf["n_replicates"] == 2
    assert caf["discordant"] == False
    # Median of 50000 nM and 45000 nM pActivities.
    expected_caf = pd.Series([pactivity_from_nm(50000), pactivity_from_nm(45000)]).median()
    assert caf["pActivity"] == pytest.approx(expected_caf)

    # Imatinib is discordant and flagged (kept).
    ima = curated[curated["compound_name"] == "Imatinib"].iloc[0]
    assert ima["n_replicates"] == 3
    assert ima["discordant"] == True
    assert ima["pActivity_range"] > 1.0

    # Gefitinib (censored), mixture, invalid, nicotine, theophylline are in the audit.
    dropped = result.dropped
    reasons = set(dropped["reason"].dropna())
    assert "censored_qualifier" in reasons
    assert "mixture" in reasons
    assert "invalid_smiles" in reasons
    assert "missing_value" in reasons
    assert "non_positive_value" in reasons
    assert "discordant_replicates" in reasons

    # Dropped compounds should not appear in curated (except flagged-but-kept).
    curated_names = set(curated["compound_name"].dropna())
    assert "Gefitinib" not in curated_names
    assert "Nicotine" not in curated_names
    assert "Theophylline" not in curated_names
    assert "Ethanol + acetic acid" not in curated_names
    assert "Invalid record" not in curated_names
    assert "Imatinib" in curated_names  # flagged, not dropped

    # Report exports.
    md_path = tmp_path / "report.md"
    json_path = tmp_path / "report.json"
    result.write(report=md_path, report_json=json_path)
    markdown = md_path.read_text(encoding="utf-8")
    assert "Final ML-ready rows" in markdown
    assert "| 35 |" in markdown or "| Input rows | 35 |" in markdown
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["n_input"] == 35
    assert payload["n_final"] == 27
    assert payload["n_pains"] >= 2


def test_discordant_drop_policy_removes_imatinib(example_csv: Path):
    result = curate_dataset(
        example_csv, config=CurationConfig(discordant_policy="drop")
    )
    assert result.report.n_discordant == 1
    assert result.report.n_discordant_dropped == 1
    assert result.report.n_final == result.report.n_deduplicated - 1
    assert "Imatinib" not in set(result.curated["compound_name"].dropna())


def test_keep_all_qualifiers_retains_gefitinib(example_csv: Path):
    result = curate_dataset(
        example_csv, config=CurationConfig(qualifier_policy="keep_all")
    )
    assert "Gefitinib" in set(result.curated["compound_name"].dropna())
    gef = result.curated[result.curated["compound_name"] == "Gefitinib"].iloc[0]
    assert gef["is_censored"] == True or gef["relation_normalized"] == ">"


def test_mw_filter_drops_small_molecules():
    df = pd.DataFrame(
        {
            "smiles": ["C", "CC(=O)Oc1ccccc1C(=O)O"],
            "standard_value": [1.0, 1.0],
            "standard_units": ["nM", "nM"],
            "standard_relation": ["=", "="],
        }
    )
    result = curate_dataset(df, config=CurationConfig(mw_min=50, add_alerts=False))
    assert result.report.n_dropped_mw == 1
    assert result.report.n_final == 1


def test_curate_dataframe_without_file(tmp_path: Path):
    df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCO", "CC(=O)O"],
            "standard_value": [10.0, 20.0, 1.0],
            "standard_units": ["nM", "nM", "uM"],
            "standard_relation": ["=", "=", "="],
            "compound_id": ["A", "A", "B"],
        }
    )
    result = curate_dataset(df, config=CurationConfig(add_alerts=False))
    assert result.report.n_input == 3
    assert result.report.n_final == 2
    ethanol = result.curated[result.curated["canonical_smiles"] == "CCO"].iloc[0]
    assert ethanol["n_replicates"] == 2
    out = tmp_path / "curated.csv"
    dropped = tmp_path / "dropped.csv"
    result.write(output=out, dropped=dropped)
    assert out.exists() and dropped.exists()
    assert len(pd.read_csv(out)) == 2


def test_missing_smiles_column_raises():
    df = pd.DataFrame({"value": [1]})
    with pytest.raises(KeyError, match="SMILES column"):
        curate_dataset(df)


def test_report_stage_counts_are_monotonic(example_csv: Path):
    report = curate_dataset(example_csv).report
    assert report.n_input >= report.n_valid_smiles
    assert report.n_valid_smiles >= report.n_standardized
    assert report.n_standardized >= report.n_unit_harmonized
    assert report.n_unit_harmonized >= report.n_deduplicated
    assert report.n_deduplicated >= report.n_final
