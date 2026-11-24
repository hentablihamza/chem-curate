"""CLI tests for the chem-curate entry point."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from chem_curate.cli import build_parser, main


def test_help_and_version(capsys: pytest.CaptureFixture[str]):
    parser = build_parser()
    with pytest.raises(SystemExit) as exited:
        parser.parse_args(["--help"])
    assert exited.value.code == 0

    with pytest.raises(SystemExit) as exited:
        main(["--version"])
    captured = capsys.readouterr()
    assert exited.value.code == 0
    assert "chem-curate" in captured.out
    assert "0.1.0" in captured.out


def test_cli_on_example_dataset(example_csv: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    curated = tmp_path / "curated.csv"
    dropped = tmp_path / "dropped.csv"
    report = tmp_path / "report.md"
    report_json = tmp_path / "report.json"

    code = main(
        [
            str(example_csv),
            "-o",
            str(curated),
            "--dropped",
            str(dropped),
            "--report",
            str(report),
            "--report-json",
            str(report_json),
            "--smiles-col",
            "smiles",
            "--value-col",
            "standard_value",
            "--units-col",
            "standard_units",
            "--relation-col",
            "standard_relation",
        ]
    )
    assert code == 0
    assert curated.exists() and dropped.exists() and report.exists() and report_json.exists()

    out = capsys.readouterr().out
    assert "35 input rows" in out
    assert "27 ML-ready structures" in out

    curated_df = pd.read_csv(curated)
    dropped_df = pd.read_csv(dropped)
    assert len(curated_df) == 27
    assert "pActivity" in curated_df.columns
    assert "inchikey" in curated_df.columns
    assert "pains_flag" in curated_df.columns
    assert "discordant" in curated_df.columns
    assert "reason" in dropped_df.columns
    markdown = report.read_text(encoding="utf-8")
    assert "Pipeline counts" in markdown
    assert "27" in markdown


def test_cli_missing_input_errors(tmp_path: Path):
    with pytest.raises(SystemExit) as exited:
        main([str(tmp_path / "nope.csv"), "-o", str(tmp_path / "out.csv")])
    assert exited.value.code != 0
