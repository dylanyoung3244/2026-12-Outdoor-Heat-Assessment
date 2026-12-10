"""Cleanup & sequential runner for OSCER 2026 Outdoor Heat Stages 3-5."""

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
    """Resolves the project root whether run from root or 03_Scripts/."""
    cand = anchor_file.resolve().parent.parent
    if (cand / "03_Scripts").exists() and (cand / "02_Processed_Data").exists():
        return cand
    cwd = Path.cwd().resolve()
    if (cwd / "03_Scripts").exists():
        return cwd
    if cwd.name == "03_Scripts" and (cwd.parent / "03_Scripts").exists():
        return cwd.parent
    return cand


def cleanup_stale_artifacts(project_root: Path) -> None:
    """Removes stale synthesis/Mesonet CSVs, old chunks, and prior reports."""
    stale_files = [
        project_root / "02_Processed_Data" / "master_hourly_2026.csv",
        project_root / "02_Processed_Data" / "master_daily_2026.csv",
        project_root / "02_Processed_Data" / "03_island_overlap_comparison.csv",
        project_root / "02_Processed_Data" / "03_mi_geographic_proxy_scores.csv",
        project_root / "02_Processed_Data" / "03_vif_collinearity_diagnostics.csv",
        project_root / "02_Processed_Data" / "04_elevation_lapse_models_2026.csv",
        project_root / "02_Processed_Data" / "04_mesonet_paired_hourly_deltas_2026.csv",
        project_root / "02_Processed_Data" / "04_mesonet_site_delta_summary_2026.csv",
        project_root / "02_Processed_Data" / "04_spatial_regime_summary_2026.csv",
        project_root / "04_Outputs" / "report_draft_2026.html",
        project_root / "04_Outputs" / "OSCER_2026_Hawaii_Island_Heat_Assessment.pdf",
        project_root / "04_Outputs" / "OSCER_2026_Scorecard_Staff_Guide.md",
        project_root / "04_Outputs" / "OSCER_2026_Scorecard_Staff_Guide.pdf",
    ]
    for path in stale_files:
        if path.exists():
            path.unlink()
            LOGGER.info("Removed stale artifact: %s", path.name)

    mesonet_dir = project_root / "01_Raw_Data" / "mesonet"
    if mesonet_dir.exists():
        for old_chunk in mesonet_dir.glob(
            "mesonet_02*_2026-07-16_2026-12-03.csv"
        ):
            old_chunk.unlink()
            LOGGER.info("Removed old chunk file: %s", old_chunk.name)


def run_stages_3_to_5(project_root: Path, python_exe: str) -> None:
    """Executes Stages 3, 4, and 5 sequentially using sys.executable."""
    scripts = [
        (
            "Stage 3/5 (Island Synthesis)",
            project_root / "03_Scripts" / "03_island_synthesis.py",
        ),
        (
            "Stage 4/5 (Mesonet & Spatial EDA)",
            project_root / "03_Scripts" / "04_mesonet_integration.py",
        ),
        (
            "Stage 5/5 (Report Compiler)",
            project_root / "03_Scripts" / "05_build_island_report.py",
        ),
    ]
    for label, script_path in scripts:
        if not script_path.exists():
            raise FileNotFoundError(f"Missing pipeline script: {script_path}")
        LOGGER.info("Running %s -> %s", label, script_path.name)
        subprocess.run(
            [python_exe, str(script_path)],
            cwd=str(project_root),
            check=True,
        )


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for cleanup and sequential execution of Stages 3-5."""
    parser = argparse.ArgumentParser(
        description="Clean stale outputs and run Stages 3-5 of the 2026 Outdoor Heat pipeline."
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Skip removing stale synthesis/Mesonet/report files before running.",
    )
    args, _ = parser.parse_known_args(argv)

    root = _resolve_project_root(Path(__file__))
    if not args.no_clean:
        cleanup_stale_artifacts(root)
    run_stages_3_to_5(root, sys.executable)
    LOGGER.info(
        "Finished Stages 3-5. Final report: %s",
        root / "04_Outputs" / "OSCER_2026_Hawaii_Island_Heat_Assessment.pdf",
    )


if __name__ == "__main__":
    main()