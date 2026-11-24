# chem-curate

**Reproducible bioactivity and chemical structure curation for QSAR and ML drug discovery.**

[![CI](https://github.com/hentablihamza/chem-curate/actions/workflows/ci.yml/badge.svg)](https://github.com/hentablihamza/chem-curate/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)

`chem-curate` turns messy ChEMBL-, PubChem-, or spreadsheet-style bioactivity exports into a clean, ML-ready table. It standardizes structures with RDKit, harmonizes activity units to nanomolar and pActivity (`-log10(M)`), aggregates replicate measurements, flags (or drops) discordant values, and annotates PAINS / Brenk alerts plus core drug-likeness descriptors — with a full audit trail of every dropped or flagged row.

## Why chem-curate?

Anyone who has built a QSAR or ML model from public bioactivity data has run into the same problems:

- Salt forms, tautomer variants, and typo-ridden SMILES silently split one compound into many.
- IC50 values arrive mixed in M, mM, µM, nM, and pM, or already as pIC50.
- Censored results (`> 10 µM`) get treated as exact measurements.
- Replicates of the same structure disagree by more than an order of magnitude.
- PAINS and other frequent-hitter chemotypes sneak into training sets.

These are well-documented failure modes (see Fourches et al., *J. Chem. Inf. Model.* 2010, and standard ChEMBL curation practice). `chem-curate` applies those rules in one reproducible command, and tells you exactly what happened at each stage.

It is aimed at drug-discovery researchers and Ph.D. students who need a transparent, citable preprocessing step — not a black box.

## Pipeline overview

| Stage | What happens | Default rule |
| --- | --- | --- |
| 1. Parse SMILES | Flag empty or invalid SMILES with a reason | Drop |
| 2. Standardize | Remove salts / keep largest organic fragment, neutralize charges; optional metal disconnection and tautomer canonicalization | Keep parent |
| 3. Structure filters | Drop multi-organic mixtures, inorganics, organometallics; optional MW bounds | Drop |
| 4. Harmonize activity | Convert M / mM / µM / nM / pM → nM and `pActivity`; accept already-logged pIC50 / pKi / pKd / pEC50 | — |
| 5. Qualifiers | Handle `=`, `<`, `<=`, `>`, `>=`, `~` | Keep exact `=` only |
| 6. Deduplicate | Group by InChIKey (or canonical SMILES); median or mean of `pActivity` | Median |
| 7. Discordance | Flag groups with `pActivity_range > 1.0` log unit | Flag (keep) |
| 8. Alerts | PAINS A/B/C and Brenk via RDKit `FilterCatalog`; MW, cLogP, HBD, HBA, TPSA, RotBonds, QED, Lipinski Ro5 | Annotate |

Every dropped or flagged row is written to an audit table with a reason code. A Markdown / JSON report records exact counts at every stage.

## Installation

**From GitHub (recommended):**

```bash
pip install git+https://github.com/hentablihamza/chem-curate.git
```

**For development:**

```bash
git clone https://github.com/hentablihamza/chem-curate.git
cd chem-curate
pip install -e ".[dev]"
```

**With conda:**

```bash
conda env create -f environment.yml
conda activate chem-curate
```

Requires Python 3.10+ and a working RDKit installation (`rdkit` on PyPI or `conda-forge`).

## Quick start

### Command line

```bash
chem-curate examples/sample_chembl_like.csv \
    -o curated.csv \
    --report report.md \
    --dropped dropped.csv \
    --smiles-col smiles \
    --value-col standard_value \
    --units-col standard_units \
    --relation-col standard_relation
```

`chem-curate --help` lists all options (tautomer canonicalization, MW bounds, qualifier and discordance policies, and more).

### Python API

```python
from chem_curate import CurationConfig, curate_dataset

result = curate_dataset(
    "examples/sample_chembl_like.csv",
    config=CurationConfig(
        smiles_col="smiles",
        value_col="standard_value",
        units_col="standard_units",
        relation_col="standard_relation",
    ),
)

result.curated.head()      # ML-ready table (one row per unique structure)
result.dropped.head()      # audit of dropped and flagged rows
print(result.report.to_markdown())

result.write(output="curated.csv", dropped="dropped.csv", report="report.md")
```

A beginner-friendly walkthrough is in [`examples/quickstart.ipynb`](examples/quickstart.ipynb).

## Example output

The bundled file [`examples/sample_chembl_like.csv`](examples/sample_chembl_like.csv) is a **synthetic demo**. The structures are real, well-known drugs and tool compounds, but the activity values, assay IDs, and qualifiers are invented to illustrate common curation warts (salt forms, mixed units, a discordant replicate, a censored `>` value, PAINS chemotypes, an invalid SMILES, a mixture, a missing value, and a non-positive concentration). **Do not use it as training or benchmark data.**

Running the command above on that file produces:

```
chem-curate 0.1.0: 35 input rows → 27 ML-ready structures
  valid SMILES 34 | standardized 33 | unit-harmonized 30 | deduplicated 27
  PAINS 2 | Brenk 10 | discordant 1 | censored dropped 1
```

| Stage | Rows |
| --- | ---: |
| Input rows | 35 |
| Valid SMILES | 34 |
| Standardized | 33 |
| Unit-harmonized | 30 |
| Deduplicated (unique structures) | 27 |
| Final ML-ready rows | 27 |

What was removed or flagged (highlights):

- 1 invalid SMILES, 1 organic mixture, 1 censored `>` value, 1 missing value, 1 non-positive concentration.
- Salt forms (aspirin sodium, diclofenac sodium, fluoxetine HCl, metformin HCl) collapsed to the parent structure.
- Caffeine’s two consistent replicates (50 µM as 50 000 nM and 45 µM) were aggregated and kept.
- Imatinib’s three replicates (12, 15, and 2 000 nM) have a pActivity range above 1 log unit: the group is **flagged as discordant** and kept by default (`--discordant-policy drop` will remove it).
- Catechol and N-phenylrhodanine are annotated with PAINS / Brenk alert descriptions.

Exact counts are written to the report file; see `chem-curate --help` if you want the JSON form as well (`--report-json`).

## Curation rules, in brief

**Structures.** SMILES are parsed with RDKit. Salts and solvents are removed with `LargestFragmentChooser`; remaining charges are neutralized with `Uncharger`. A record is treated as a *mixture* only when it contains more than one **organic** fragment (a parent plus `[Na+]` or `.Cl` is a salt, not a mixture). Inorganic (no carbon) and organometallic (contains a metal in the parent) compounds are dropped. Tautomer canonicalization and metal disconnection are optional because they change identifiers and are slower.

**Activity values.** Concentrations are converted to nM and to `pActivity = 9 - log10(nM)` (equivalently `-log10(M)`). Inputs already labeled as pIC50, pKi, pKd, or pEC50 are kept on the p-scale and back-converted to nM. Missing or non-positive raw concentrations are dropped.

**Qualifiers.** The default policy (`keep_exact`) keeps only exact (`=`) measurements, which is the conservative choice for model training. `drop_censored` also keeps approximate (`~`) values. `keep_all` retains `<` / `>` results and marks them as censored.

**Replicates.** Measurements that share a standardized InChIKey are aggregated with the median (or mean). The spread `pActivity_range = max − min` is reported together with `n_replicates`. A range above 1.0 log unit is the classic ChEMBL / Fourches threshold for discordance: by default those structures are flagged and kept, because the disagreement itself is useful information.

**Alerts.** PAINS (A/B/C) and Brenk matches come from RDKit’s `FilterCatalog` and include the catalog’s alert descriptions. Descriptor columns follow common medicinal-chemistry convention; Lipinski violations count how many of MW > 500, cLogP > 5, HBD > 5, and HBA > 10 are exceeded.

## Project layout

```
src/chem_curate/
  standardize.py   # SMILES parsing, salt stripping, filters, InChIKey
  bioactivity.py   # unit conversion, pActivity, qualifier policy
  deduplicate.py   # replicate aggregation and discordance
  alerts.py        # PAINS / Brenk and descriptors
  pipeline.py      # curate_dataset(), CurationConfig, CurationResult
  report.py        # Markdown / JSON report
  cli.py           # chem-curate entry point
examples/
  sample_chembl_like.csv
  quickstart.ipynb
tests/             # pytest suite
```

## Citation

If `chem-curate` is useful in your work, please cite this repository (GitHub’s “Cite this repository” button uses [`CITATION.cff`](CITATION.cff)):

```
Hentabli, H. (2026). chem-curate (version 0.1.0) [Computer software].
https://github.com/hentablihamza/chem-curate
```

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 Hamza Hentabli.
