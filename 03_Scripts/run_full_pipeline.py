"""Single-command end-to-end runner for OSCER 2026 Outdoor Heat Assessment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import subprocess
import sys
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOGGER = logging.getLogger(__name__)


def _resolve_project_root(anchor_file: Path) -> Path:
    """Resolves the project root whether invoked from root or 03_Scripts/."""
    cand = anchor_file.resolve().parent.parent
    if (cand / "03_Scripts").exists() and (cand / "01_Raw_Data").exists():
        return cand
    cwd = Path.cwd().resolve()
    if (cwd / "03_Scripts").exists() and (cwd / "01_Raw_Data").exists():
        return cwd
    if cwd.name == "03_Scripts" and (cwd.parent / "01_Raw_Data").exists():
        return cwd.parent
    return cand


def clean_generated_outputs(project_root: Path) -> None:
    """Clears derived processed/output files while leaving raw data untouched."""
    targets = [
        project_root / "02_Processed_Data" / "01_ingestion_audit_report.csv",
        project_root / "02_Processed_Data" / "02_site_thermal_summary.csv",
        project_root / "02_Processed_Data" / "03_island_overlap_comparison.csv",
        project_root / "02_Processed_Data" / "03_mi_geographic_proxy_scores.csv",
        project_root / "02_Processed_Data" / "03_vif_collinearity_diagnostics.csv",
        project_root / "02_Processed_Data" / "04_elevation_lapse_models_2026.csv",
        project_root / "02_Processed_Data" / "04_mesonet_paired_hourly_deltas_2026.csv",
        project_root / "02_Processed_Data" / "04_mesonet_site_delta_summary_2026.csv",
        project_root / "02_Processed_Data" / "04_spatial_regime_summary_2026.csv",
        project_root / "02_Processed_Data" / "master_daily_2026.csv",
        project_root / "02_Processed_Data" / "master_hourly_2026.csv",
        project_root / "04_Outputs" / "report_draft_2026.html",
        project_root / "04_Outputs" / "OSCER_2026_Hawaii_Island_Heat_Assessment.pdf",
        project_root / "04_Outputs" / "OSCER_2026_Scorecard_Staff_Guide.md",
        project_root / "04_Outputs" / "OSCER_2026_Scorecard_Staff_Guide.pdf",
    ]
    for path in targets:
        if path.exists():
            path.unlink()
            LOGGER.info("Removed derived artifact: %s", path.name)

    for sub in ("host_packets", "host_clean_csv"):
        sdir = project_root / "02_Processed_Data" / sub
        if sdir.exists():
            for csv_file in sdir.glob("*.csv"):
                csv_file.unlink()
            LOGGER.info("Cleared %s/*.csv", sub)

    scorecards_dir = project_root / "04_Outputs" / "host_scorecards"
    if scorecards_dir.exists():
        for pdf_file in scorecards_dir.glob("*.pdf"):
            pdf_file.unlink()
        LOGGER.info("Cleared host_scorecards/*.pdf")


def run_full_pipeline(project_root: Path, python_exe: str) -> None:
    """Runs Stages 1 through 5 sequentially from the resolved project root."""
    stages = [
        (
            "Stage 1/5: Ingest & Truncate",
            project_root / "03_Scripts" / "01_ingest_and_truncate.py",
        ),
        (
            "Stage 2/5: Thermal Metrics & Scorecards",
            project_root / "03_Scripts" / "02_thermal_metrics.py",
        ),
        (
            "Stage 3/5: Island Synthesis",
            project_root / "03_Scripts" / "03_island_synthesis.py",
        ),
        (
            "Stage 4/5: Mesonet Integration & Spatial EDA",
            project_root / "03_Scripts" / "04_mesonet_integration.py",
        ),
        (
            "Stage 5/5: Final Island Report",
            project_root / "03_Scripts" / "05_build_island_report.py",
        ),
    ]
    for label, script_path in stages:
        if not script_path.exists():
            raise FileNotFoundError(
                f"Missing pipeline stage script: {script_path}"
            )
        LOGGER.info("Executing %s (%s)...", label, script_path.name)
        subprocess.run(
            [python_exe, str(script_path)],
            cwd=str(project_root),
            check=True,
        )


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for full cleanup and Stages 1-5 rebuild."""
    parser = argparse.ArgumentParser(
        description="Clean derived outputs and rerun Stages 1-5 after adding new raw logger data."
    )
    parser.add_argument(
        "--keep-derived",
        action="store_true",
        help="Overwrite derived files in place without deleting them first.",
    )
    args, _ = parser.parse_known_args(argv)

    root = _resolve_project_root(Path(__file__))
    if not args.keep_derived:
        clean_generated_outputs(root)
    run_full_pipeline(root, sys.executable)
    LOGGER.info(
        "All stages complete. Final report: %s",
        root / "04_Outputs" / "OSCER_2026_Hawaii_Island_Heat_Assessment.pdf",
    )


if __name__ == "__main__":
    main()