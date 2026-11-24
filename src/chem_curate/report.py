"""Structured curation reports (JSON and Markdown)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _chicago_now() -> datetime:
    """Return the current time in America/Chicago (fallback: UTC)."""
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/Chicago"))
    except Exception:  # noqa: BLE001
        return datetime.now(timezone.utc)


@dataclass
class CurationReport:
    """Counts and notes from a single ``curate_dataset`` run."""

    n_input: int = 0
    n_valid_smiles: int = 0
    n_standardized: int = 0
    n_unit_harmonized: int = 0
    n_deduplicated: int = 0
    n_final: int = 0
    n_invalid_smiles: int = 0
    n_empty_smiles: int = 0
    n_dropped_mixtures: int = 0
    n_dropped_inorganic: int = 0
    n_dropped_organometallic: int = 0
    n_dropped_mw: int = 0
    n_dropped_bioactivity: int = 0
    n_censored: int = 0
    n_discordant: int = 0
    n_discordant_dropped: int = 0
    n_pains: int = 0
    n_brenk: int = 0
    counts_by_reason: dict[str, int] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    source: str | None = None
    timestamp: str = ""
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _chicago_now().isoformat(timespec="seconds")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_markdown(self) -> str:
        rows = [
            ("Input rows", self.n_input),
            ("Valid SMILES", self.n_valid_smiles),
            ("Standardized", self.n_standardized),
            ("Unit-harmonized", self.n_unit_harmonized),
            ("Deduplicated (unique structures)", self.n_deduplicated),
            ("Final ML-ready rows", self.n_final),
        ]
        stage_table = "\n".join(
            [
                "| Stage | Rows |",
                "| --- | ---: |",
                *[f"| {name} | {count} |" for name, count in rows],
            ]
        )
        reason_items = self.counts_by_reason or {}
        if reason_items:
            reason_table = "\n".join(
                [
                    "| Reason | Count |",
                    "| --- | ---: |",
                    *[f"| `{reason}` | {count} |" for reason, count in sorted(reason_items.items())],
                ]
            )
        else:
            reason_table = "_No rows were dropped or flagged._"

        flags = "\n".join(
            [
                "| Flag | Count |",
                "| --- | ---: |",
                f"| PAINS alerts in final set | {self.n_pains} |",
                f"| Brenk alerts in final set | {self.n_brenk} |",
                f"| Discordant structure groups | {self.n_discordant} |",
                f"| Discordant groups dropped | {self.n_discordant_dropped} |",
                f"| Censored qualifiers dropped/flagged | {self.n_censored} |",
            ]
        )
        notes = "\n".join(f"- {note}" for note in self.notes) if self.notes else "_None._"
        source = self.source or "_not recorded_"
        return (
            "# chem-curate report\n\n"
            f"- **Source:** {source}\n"
            f"- **Generated:** {self.timestamp}\n"
            f"- **Input rows → final ML-ready rows:** "
            f"{self.n_input} → {self.n_final}\n\n"
            "## Pipeline counts\n\n"
            f"{stage_table}\n\n"
            "## Alerts and discordance\n\n"
            f"{flags}\n\n"
            "## Drops and flags by reason\n\n"
            f"{reason_table}\n\n"
            "## Notes\n\n"
            f"{notes}\n"
        )

    def write(self, path: str | Path) -> Path:
        """Write the report to ``path``. Suffix selects JSON or Markdown."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        suffix = destination.suffix.lower()
        if suffix == ".json":
            destination.write_text(self.to_json() + "\n", encoding="utf-8")
        else:
            destination.write_text(self.to_markdown(), encoding="utf-8")
        return destination
