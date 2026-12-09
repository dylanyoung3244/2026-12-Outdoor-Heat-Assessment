"""Centralized Workspace Path & Manifest Discovery Contract.

Anchors all Phase 1 and Phase 2 scripts to the repository root regardless of
current working directory, discovers site_manifest.csv across 00_Config /
config / 01_Raw_Data/config, and synchronizes the newest cleaned host CSV
packets into 02_Processed_Data/host_packets so stale snapshots never win.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import shutil
from typing import Optional

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProjectWorkspace:
    """Canonical directory contract for 2026-12-Outdoor-Heat-Assessment.

    Attributes:
        root_dir: Absolute path to the project root directory.
        raw_dir: Directory holding unmodified HOBOconnect CSV exports.
        manifest_path: Resolved path to site_manifest.csv.
        processed_dir: Root directory for cleaned and aggregated datasets.
        host_packets_dir: Canonical directory for [Site_ID]_Heat_Data_2026.csv.
        outputs_dir: Root directory for deliverables (PDFs, figures, web,
            geojson).
        scorecards_dir: Destination directory for 2-page host PDF scorecards.
        figures_dir: Destination directory for static EDA figures.
        geojson_dir: Destination directory for spatial GeoJSON outputs.
        web_dir: Destination directory for static HTML data explorer outputs.
    """

    root_dir: Path
    raw_dir: Path
    manifest_path: Path
    processed_dir: Path
    host_packets_dir: Path
    outputs_dir: Path
    scorecards_dir: Path
    figures_dir: Path
    geojson_dir: Path
    web_dir: Path

    @classmethod
    def resolve(
        cls,
        anchor_file: Optional[Path] = None,
        manifest_override: Optional[Path] = None,
        clean_dir_override: Optional[Path] = None,
        scorecard_dir_override: Optional[Path] = None,
    ) -> ProjectWorkspace:
        """Resolves workspace paths deterministically and syncs newest packets.

        Args:
            anchor_file: __file__ path of the calling script inside 03_Scripts.
            manifest_override: Optional explicit CLI path to site_manifest.csv.
            clean_dir_override: Optional explicit CLI path to host packets dir.
            scorecard_dir_override: Optional explicit CLI path to PDF output dir.

        Returns:
            A validated ProjectWorkspace instance with required folders created.
        """
        root_dir = cls._locate_project_root(anchor_file)
        raw_dir = root_dir / "01_Raw_Data"
        processed_dir = root_dir / "02_Processed_Data"
        outputs_dir = root_dir / "04_Outputs"

        manifest_path = cls._resolve_manifest(root_dir, manifest_override)
        host_packets_dir = (
            clean_dir_override.resolve()
            if clean_dir_override is not None
            else processed_dir / "host_packets"
        )
        host_packets_dir.mkdir(parents=True, exist_ok=True)

        if clean_dir_override is None:
            cls._sync_newest_packets(root_dir, processed_dir, host_packets_dir)

        scorecards_dir = (
            scorecard_dir_override.resolve()
            if scorecard_dir_override is not None
            else outputs_dir / "host_scorecards"
        )
        figures_dir = outputs_dir / "figures"
        geojson_dir = (
            outputs_dir / "geojson"
            if (outputs_dir / "geojson").exists()
            or not (outputs_dir / "geoson").exists()
            else outputs_dir / "geoson"
        )
        web_dir = outputs_dir / "web"

        for folder in (scorecards_dir, figures_dir, geojson_dir, web_dir):
            folder.mkdir(parents=True, exist_ok=True)

        return cls(
            root_dir=root_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            processed_dir=processed_dir,
            host_packets_dir=host_packets_dir,
            outputs_dir=outputs_dir,
            scorecards_dir=scorecards_dir,
            figures_dir=figures_dir,
            geojson_dir=geojson_dir,
            web_dir=web_dir,
        )

    @staticmethod
    def _sync_newest_packets(
        root_dir: Path, processed_dir: Path, target_dir: Path
    ) -> None:
        """Selects the most recently generated *_Heat_Data_2026.csv directory.

        Args:
            root_dir: Resolved project root directory.
            processed_dir: Canonical processed data directory.
            target_dir: Canonical host_packets destination directory.
        """
        candidate_dirs = [
            target_dir,
            root_dir / "02_Clean_Host_Packets",
            processed_dir / "host_clean_csv",
        ]

        best_dir: Optional[Path] = None
        best_mtime: float = -1.0

        for cdir in candidate_dirs:
            if not cdir.exists():
                continue
            packets = list(cdir.glob("*_Heat_Data_2026.csv"))
            if not packets:
                continue
            audit_file = cdir / "01_ingestion_audit_report.csv"
            ref_mtime = (
                audit_file.stat().st_mtime
                if audit_file.exists()
                else max(p.stat().st_mtime for p in packets)
            )
            if ref_mtime > best_mtime:
                best_mtime = ref_mtime
                best_dir = cdir

        if best_dir is not None and best_dir.resolve() != target_dir.resolve():
            csv_files = list(best_dir.glob("*.csv"))
            for src_file in csv_files:
                shutil.copy2(src_file, target_dir / src_file.name)
            LOGGER.info(
                "Synced %d newest CSVs from %s -> %s.",
                len(csv_files),
                best_dir.relative_to(root_dir),
                target_dir.relative_to(root_dir),
            )

    @staticmethod
    def _locate_project_root(anchor_file: Optional[Path]) -> Path:
        """Finds project root containing 00_Config, 01_Raw_Data, or 03_Scripts.

        Args:
            anchor_file: Optional path of the calling script.

        Returns:
            Resolved project root directory.
        """
        candidates: list[Path] = []
        if anchor_file is not None:
            resolved = anchor_file.resolve()
            candidates.extend([resolved.parent.parent, resolved.parent])
        cwd = Path.cwd().resolve()
        candidates.extend([cwd, cwd.parent])

        for cand in candidates:
            if (
                (cand / "00_Config").exists()
                or (cand / "01_Raw_Data").exists()
                or (cand / "03_Scripts").exists()
            ):
                return cand
        return cwd

    @staticmethod
    def _resolve_manifest(
        root_dir: Path, manifest_override: Optional[Path]
    ) -> Path:
        """Locates site_manifest.csv across 00_Config, config, and 01_Raw_Data.

        Args:
            root_dir: Resolved project root directory.
            manifest_override: Optional explicit CLI path to site_manifest.csv.

        Returns:
            Resolved path to site_manifest.csv.

        Raises:
            FileNotFoundError: If site_manifest.csv cannot be located in any
                checked path.
        """
        search_paths: list[Path] = []
        if manifest_override is not None:
            search_paths.append(manifest_override)
            if not manifest_override.is_absolute():
                search_paths.append(root_dir / manifest_override)

        search_paths.extend(
            [
                root_dir / "00_Config" / "site_manifest.csv",
                root_dir / "config" / "site_manifest.csv",
                root_dir / "01_Raw_Data" / "config" / "site_manifest.csv",
                root_dir / "site_manifest.csv",
            ]
        )

        for candidate in search_paths:
            if candidate.exists() and candidate.is_file():
                LOGGER.info("Resolved site manifest: %s", candidate)
                return candidate.resolve()

        checked = ", ".join(str(p) for p in search_paths)
        raise FileNotFoundError(
            f"Could not locate site_manifest.csv. Checked: {checked}"
        )
