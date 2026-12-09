"""Phase 1 Intake, Unstopped-Log Truncation, and QC Pipeline for HOBO MX2302A.

This module ingests unmodified HOBOconnect CSV exports, normalizes encodings,
units, and timezones to Pacific/Honolulu (HST), joins unified site metadata,
strips unstopped pickup/transit/office-staging tails (via explicit manifest
bounds or automated thermodynamic change-point detection), scrubs hardware
probe lockups, and writes privacy-safe host deliverable CSV packets.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOGGER = logging.getLogger(__name__)

FEET_TO_METERS: float = 0.3048
MAX_HABITABLE_ELEVATION_M: float = 1600.0
MAUNA_KEA_SUMMIT_M: float = 4250.0

TIMEZONE_MAP: dict[str, str] = {
    "HST": "Pacific/Honolulu",
    "GMT-10:00": "Pacific/Honolulu",
    "GMT-10": "Pacific/Honolulu",
    "PDT": "Etc/GMT+7",
    "GMT-07:00": "Etc/GMT+7",
    "GMT-7": "Etc/GMT+7",
    "PST": "Etc/GMT+8",
    "GMT-08:00": "Etc/GMT+8",
    "UTC": "UTC",
    "GMT": "UTC",
}


@dataclass(frozen=True)
class SiteManifestRecord:
    """Unified metadata contract for a single heat monitoring site.

    All sites—whether hosted at a resilience hub coordinator's residence, an
    OSCER staff residence, or Na'alehu Hongwanji Mission—share the exact same
    data processing contract. Exact coordinates remain strictly internal for
    Phase 2 Mesonet pairing and are never written to host or public CSVs unless
    is_public_location is True.

    Attributes:
        serial_number: Eight-digit HOBO logger serial number (or PENDING_* key).
        site_id: Short filesystem-safe identifier (e.g., 'Kanaka', 'Naalehu').
        display_name: Private human-readable title for the host's 2-page PDF.
        public_region_label: District/community label safe for island-wide charts.
        is_public_location: True only for public venues (Na'alehu temple); False
            for all private residences to prevent address doxxing.
        status: Deployment record state ('active' or 'pending').
        latitude: Internal site latitude in decimal degrees for Mesonet pairing.
        longitude: Internal site longitude in decimal degrees for Mesonet pairing.
        elevation_m: Validated site elevation in meters above sea level.
        deploy_hst: Optional explicit deployment timestamp in Pacific/Honolulu.
        retrieve_hst: Optional explicit pickup timestamp in Pacific/Honolulu.
        nearest_mesonet_id: Station code for Phase 2 Hawai'i Mesonet pairing.
        micro_exposure: Siting description (e.g., 'Residential shaded eave').
    """

    serial_number: str
    site_id: str
    display_name: str
    public_region_label: str
    is_public_location: bool
    status: str
    latitude: Optional[float]
    longitude: Optional[float]
    elevation_m: float
    deploy_hst: Optional[pd.Timestamp]
    retrieve_hst: Optional[pd.Timestamp]
    nearest_mesonet_id: str
    micro_exposure: str

    @classmethod
    def from_series(cls, row: pd.Series) -> SiteManifestRecord:
        """Constructs and validates a SiteManifestRecord from a manifest row.

        Args:
            row: A pandas Series representing one row of site_manifest.csv.

        Returns:
            A validated SiteManifestRecord instance with elevation in meters.

        Raises:
            ValueError: If timestamps are inverted or elevation exceeds physical
                Hawai'i Island bounds.
        """
        serial = str(row["serial_number"]).strip()
        site_id = str(row["site_id"]).strip()
        status = str(row.get("status", "active")).strip().lower()

        elev_m_raw = row.get("elevation_m")
        elev_ft_raw = row.get("elevation_ft")
        if pd.notna(elev_m_raw) and str(elev_m_raw).strip() != "":
            elevation_m = float(elev_m_raw)
        elif pd.notna(elev_ft_raw) and str(elev_ft_raw).strip() != "":
            elevation_m = round(float(elev_ft_raw) * FEET_TO_METERS, 2)
        else:
            elevation_m = 0.0

        if elevation_m < -5.0 or elevation_m > MAUNA_KEA_SUMMIT_M:
            raise ValueError(
                f"Site {site_id} ({serial}): elevation_m={elevation_m} is outside "
                f"physical bounds [-5, {MAUNA_KEA_SUMMIT_M}]."
            )
        if elevation_m > MAX_HABITABLE_ELEVATION_M:
            LOGGER.warning(
                "Site %s (%s): elevation_m=%.1f m (> %.0f m). Verify feet were "
                "not entered into elevation_m by mistake.",
                site_id,
                serial,
                elevation_m,
                MAX_HABITABLE_ELEVATION_M,
            )

        deploy_hst = cls._parse_hst_timestamp(row.get("deploy_hst"))
        retrieve_hst = cls._parse_hst_timestamp(row.get("retrieve_hst"))

        if (
            status == "active"
            and deploy_hst is not None
            and retrieve_hst is not None
            and retrieve_hst <= deploy_hst
        ):
            raise ValueError(
                f"Site {site_id} ({serial}): retrieve_hst ({retrieve_hst}) must "
                f"be strictly after deploy_hst ({deploy_hst})."
            )

        is_pub_raw = str(row.get("is_public_location", "false")).strip().lower()
        is_public = is_pub_raw in {"true", "1", "yes", "y"}

        lat = float(row["latitude"]) if pd.notna(row.get("latitude")) else None
        lon = float(row["longitude"]) if pd.notna(row.get("longitude")) else None

        return cls(
            serial_number=serial,
            site_id=site_id,
            display_name=str(row.get("display_name", site_id)).strip(),
            public_region_label=str(
                row.get("public_region_label", site_id)
            ).strip(),
            is_public_location=is_public,
            status=status,
            latitude=lat,
            longitude=lon,
            elevation_m=elevation_m,
            deploy_hst=deploy_hst,
            retrieve_hst=retrieve_hst,
            nearest_mesonet_id=str(row.get("nearest_mesonet_id", "")).strip(),
            micro_exposure=str(row.get("micro_exposure", "")).strip(),
        )

    @staticmethod
    def _parse_hst_timestamp(value: object) -> Optional[pd.Timestamp]:
        """Parses an optional timestamp string into Pacific/Honolulu tz."""
        if pd.isna(value) or str(value).strip() == "":
            return None
        ts = pd.to_datetime(str(value).strip())
        if ts.tzinfo is None:
            return ts.tz_localize("Pacific/Honolulu")
        return ts.tz_convert("Pacific/Honolulu")


class BaseSensorIngestor:
    """Abstract parent ingestor for environmental time-series loggers."""

    def read_raw_file(self, filepath: Path) -> pd.DataFrame:
        """Reads a raw logger export and returns standardized time-series data.

        Args:
            filepath: Path to the raw input file.

        Returns:
            Standardized DataFrame with timezone-aware timestamps and SI/US units.

        Raises:
            NotImplementedError: Must be implemented by concrete subclasses.
        """
        raise NotImplementedError("Subclasses must implement read_raw_file().")

    @staticmethod
    def extract_serial_from_filename(filepath: Path) -> str:
        """Extracts leading digits representing the hardware serial number.

        Args:
            filepath: Path to the raw sensor file.

        Returns:
            Extracted serial number string, or 'UNKNOWN' if no leading digits.
        """
        match = re.match(r"^(\d{6,10})", filepath.name)
        return match.group(1) if match else "UNKNOWN"


class HoboMX2302AIngestor(BaseSensorIngestor):
    """Concrete ingestor for unmodified Onset HOBOconnect MX2302A CSV exports.

    HOBOconnect dynamically emits and orders hardware event columns ('Started',
    'Button Down', 'Host Connected', 'Stopped', 'End of File') in the order each
    event first occurred in flash memory, and omits 'Stopped' when downloaded
    while still logging. This class locates measurement columns by header regex
    and discards non-measurement BLE event rows cleanly.
    """

    ENCODING_CANDIDATES: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252")

    def read_raw_file(self, filepath: Path) -> pd.DataFrame:
        """Reads and normalizes an unmodified HOBOconnect MX2302A CSV file.

        Args:
            filepath: Path to the raw HOBO CSV export.

        Returns:
            A cleaned DataFrame containing columns:
            ['serial_number', 'timestamp_hst', 'temp_c', 'temp_f',
             'rh_pct', 'dew_point_c'].

        Raises:
            ValueError: If required Date-Time, Temperature, or RH columns
                cannot be located in the file header.
        """
        serial = self.extract_serial_from_filename(filepath)
        raw_df = self._load_csv_with_fallback(filepath)
        raw_df.columns = [str(col).strip().lstrip("\\") for col in raw_df.columns]

        dt_col = self._find_column(raw_df.columns, r"date[-_\s]?time")
        temp_col = self._find_column(raw_df.columns, r"^temperature")
        rh_col = self._find_column(raw_df.columns, r"^rh\b|relative\s+humidity")
        dp_col = self._find_column(raw_df.columns, r"^dew\s*point", required=False)

        source_tz = self._detect_timezone(dt_col)
        temp_is_celsius = self._detect_is_celsius(temp_col, raw_df[temp_col])

        parsed_dt = pd.to_datetime(
            raw_df[dt_col], format="%m/%d/%Y %H:%M:%S", errors="coerce"
        )
        if parsed_dt.isna().all():
            parsed_dt = pd.to_datetime(raw_df[dt_col], errors="coerce")

        raw_df["timestamp_hst"] = (
            parsed_dt.dt.tz_localize(source_tz)
            .dt.tz_convert("Pacific/Honolulu")
        )
        raw_df["temp_raw"] = pd.to_numeric(raw_df[temp_col], errors="coerce")
        raw_df["rh_pct"] = pd.to_numeric(raw_df[rh_col], errors="coerce")
        raw_df["dp_raw"] = (
            pd.to_numeric(raw_df[dp_col], errors="coerce")
            if dp_col is not None
            else np.nan
        )

        # Strip non-measurement BLE event rows (Button Down, Host Connected, etc.)
        clean_df = raw_df.dropna(
            subset=["timestamp_hst", "temp_raw", "rh_pct"]
        ).copy()

        if temp_is_celsius:
            clean_df["temp_c"] = clean_df["temp_raw"]
            clean_df["temp_f"] = clean_df["temp_c"] * 9.0 / 5.0 + 32.0
        else:
            clean_df["temp_f"] = clean_df["temp_raw"]
            clean_df["temp_c"] = (clean_df["temp_f"] - 32.0) * 5.0 / 9.0

        if dp_col is not None:
            dp_is_celsius = self._detect_is_celsius(dp_col, clean_df["dp_raw"])
            clean_df["dew_point_c"] = (
                clean_df["dp_raw"]
                if dp_is_celsius
                else (clean_df["dp_raw"] - 32.0) * 5.0 / 9.0
            )
        else:
            clean_df["dew_point_c"] = np.nan

        clean_df["serial_number"] = serial
        clean_df = (
            clean_df.drop_duplicates(subset=["serial_number", "timestamp_hst"])
            .sort_values("timestamp_hst")
            .reset_index(drop=True)
        )

        return clean_df[
            [
                "serial_number",
                "timestamp_hst",
                "temp_c",
                "temp_f",
                "rh_pct",
                "dew_point_c",
            ]
        ]

    def _load_csv_with_fallback(self, filepath: Path) -> pd.DataFrame:
        """Attempts CSV parsing across candidate encodings and header offsets."""
        last_error: Optional[Exception] = None
        for encoding in self.ENCODING_CANDIDATES:
            try:
                with open(filepath, "r", encoding=encoding) as handle:
                    first_line = handle.readline()
                skiprows = 1 if "Plot Title" in first_line else 0
                return pd.read_csv(
                    filepath, encoding=encoding, skiprows=skiprows, low_memory=False
                )
            except UnicodeDecodeError as exc:
                last_error = exc
        raise ValueError(
            f"Unable to decode {filepath.name} with {self.ENCODING_CANDIDATES}."
        ) from last_error

    @staticmethod
    def _find_column(
        columns: pd.Index, pattern: str, required: bool = True
    ) -> Optional[str]:
        """Finds the first column matching a case-insensitive regex pattern."""
        regex = re.compile(pattern, flags=re.IGNORECASE)
        for col in columns:
            if regex.search(str(col)):
                return str(col)
        if required:
            raise ValueError(
                f"Required column pattern '{pattern}' not found in {list(columns)}."
            )
        return None

    @staticmethod
    def _detect_timezone(dt_col_name: str) -> str:
        """Extracts timezone token from Date-Time column header."""
        match = re.search(r"\(([^)]+)\)", dt_col_name)
        if match:
            token = match.group(1).strip().upper()
            if token in TIMEZONE_MAP:
                return TIMEZONE_MAP[token]
        LOGGER.warning(
            "Unrecognized or missing timezone in header '%s'; defaulting to HST.",
            dt_col_name,
        )
        return "Pacific/Honolulu"

    @staticmethod
    def _detect_is_celsius(col_name: str, series: pd.Series) -> bool:
        """Determines whether a temperature column is in Celsius or Fahrenheit."""
        upper_name = col_name.upper()
        if "°C" in upper_name or " C)" in upper_name or ", C" in upper_name:
            return True
        if "°F" in upper_name or " F)" in upper_name or ", F" in upper_name:
            return False
        median_val = float(pd.to_numeric(series, errors="coerce").median())
        return median_val < 48.0


class TruncationAndQCProcessor:
    """Truncates unstopped pickup/staging tails and scrubs hardware probe faults.

    Because sensors could not be stopped in the field upon pickup (and pending
    staff sensors from Molly and Laura may also arrive at 32 Kino'ole still
    logging), this processor supports both explicit manifest timestamps and an
    automated thermodynamic change-point fallback when deploy_hst or
    retrieve_hst is omitted.

    Attributes:
        deploy_buffer_min: Minutes trimmed after deploy_hst for shield settling.
        retrieve_buffer_min: Minutes trimmed before retrieve_hst to exclude
            handling/vehicle cabin air.
        edge_spike_temp_f: 15-minute delta-T (°F) threshold for boundary alerts.
        edge_spike_rh_pct: 15-minute delta-RH (%) threshold for boundary alerts.
    """

    def __init__(
        self,
        deploy_buffer_min: int = 60,
        retrieve_buffer_min: int = 30,
        edge_spike_temp_f: float = 8.0,
        edge_spike_rh_pct: float = 15.0,
    ) -> None:
        """Initializes truncation buffers and QC thresholds."""
        self.deploy_buffer_min = deploy_buffer_min
        self.retrieve_buffer_min = retrieve_buffer_min
        self.edge_spike_temp_f = edge_spike_temp_f
        self.edge_spike_rh_pct = edge_spike_rh_pct

    def process_site(
        self, df: pd.DataFrame, record: SiteManifestRecord
    ) -> tuple[pd.DataFrame, dict[str, object]]:
        """Truncates a standardized sensor DataFrame and scrubs hardware faults.

        Args:
            df: Standardized sensor DataFrame from HoboMX2302AIngestor.
            record: Matching SiteManifestRecord from site_manifest.csv.

        Returns:
            A tuple of (cleaned_host_dataframe, audit_metrics_dict).
        """
        raw_count = len(df)
        auto_start, auto_end = self.infer_unstopped_bounds(df)

        if record.deploy_hst is not None:
            start_bound = record.deploy_hst + pd.Timedelta(
                minutes=self.deploy_buffer_min
            )
            start_source = "manifest"
        else:
            start_bound = auto_start
            start_source = "auto_detected"

        if record.retrieve_hst is not None:
            end_bound = record.retrieve_hst - pd.Timedelta(
                minutes=self.retrieve_buffer_min
            )
            end_source = "manifest"
        else:
            end_bound = auto_end
            end_source = "auto_detected"

        truncated = df[
            (df["timestamp_hst"] >= start_bound)
            & (df["timestamp_hst"] <= end_bound)
        ].copy()

        transit_rows_removed = raw_count - len(truncated)

        # Scrub physical probe lockups (e.g., Kendra 2026-08-15 0% RH / -273°C DP)
        fault_mask = (
            (truncated["rh_pct"] <= 1.0)
            | (truncated["rh_pct"] > 100.0)
            | (truncated["temp_c"] < -10.0)
            | (truncated["temp_c"] > 60.0)
            | (
                truncated["dew_point_c"].notna()
                & (truncated["dew_point_c"] <= -50.0)
            )
        )
        fault_rows = int(fault_mask.sum())
        if fault_rows > 0:
            fault_start = truncated.loc[fault_mask, "timestamp_hst"].min()
            fault_end = truncated.loc[fault_mask, "timestamp_hst"].max()
            LOGGER.warning(
                "Site %s (%s): scrubbed %d hardware fault rows (%s to %s).",
                record.site_id,
                record.serial_number,
                fault_rows,
                fault_start.isoformat(),
                fault_end.isoformat(),
            )
            truncated = truncated.loc[~fault_mask].copy()

        truncated = truncated.reset_index(drop=True)
        edge_warnings = self._check_boundary_spikes(truncated, record)

        # Privacy-safe host packet: NO exact GPS coordinates written to CSV
        truncated["site_id"] = record.site_id
        truncated["public_region_label"] = record.public_region_label
        truncated["elevation_m"] = record.elevation_m
        truncated["timestamp_iso"] = truncated["timestamp_hst"].map(
            lambda ts: ts.isoformat()
        )

        host_df = truncated[
            [
                "serial_number",
                "site_id",
                "public_region_label",
                "timestamp_iso",
                "temp_c",
                "temp_f",
                "rh_pct",
                "dew_point_c",
                "elevation_m",
            ]
        ].copy()

        for col in ("temp_c", "temp_f", "rh_pct", "dew_point_c"):
            host_df[col] = host_df[col].round(2)

        audit: dict[str, object] = {
            "serial_number": record.serial_number,
            "site_id": record.site_id,
            "is_public_location": record.is_public_location,
            "bounds_mode": f"{start_source}/{end_source}",
            "raw_rows": raw_count,
            "transit_rows_stripped": transit_rows_removed,
            "fault_rows_scrubbed": fault_rows,
            "clean_rows": len(host_df),
            "active_start_iso": (
                host_df["timestamp_iso"].iloc[0] if not host_df.empty else None
            ),
            "active_end_iso": (
                host_df["timestamp_iso"].iloc[-1] if not host_df.empty else None
            ),
            "temp_min_f": (
                float(host_df["temp_f"].min()) if not host_df.empty else np.nan
            ),
            "temp_max_f": (
                float(host_df["temp_f"].max()) if not host_df.empty else np.nan
            ),
            "rh_min_pct": (
                float(host_df["rh_pct"].min()) if not host_df.empty else np.nan
            ),
            "elevation_m": record.elevation_m,
            "edge_qc": "; ".join(edge_warnings) if edge_warnings else "OK",
        }
        return host_df, audit

    @staticmethod
    def infer_unstopped_bounds(
        df: pd.DataFrame,
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Infers active outdoor window when unstopped sensors log transit/office air.

        Detects pre-mount indoor staging days at the start of the log and
        unstopped vehicle transit shocks (A/C humidity cliff <= -10% RH or cabin
        heat jump >= +5.5°F per 15 min) preceding indoor office flatlining at
        the end of the log.

        Args:
            df: Standardized sensor DataFrame sorted by timestamp_hst.

        Returns:
            Tuple of (inferred_start_hst, inferred_end_hst).
        """
        work = df.sort_values("timestamp_hst").reset_index(drop=True).copy()
        if len(work) < 16:
            return work["timestamp_hst"].iloc[0], work["timestamp_hst"].iloc[-1]

        work["date"] = work["timestamp_hst"].dt.date
        work["dT"] = work["temp_f"].diff()
        work["dRH"] = work["rh_pct"].diff()

        daily = work.groupby("date").agg(
            t_range=("temp_f", lambda s: float(s.max() - s.min())),
            rh_mean=("rh_pct", "mean"),
            n=("temp_f", "count"),
        )
        dates = list(daily.index)

        # 1. Start bound: skip full indoor staging days (range < 8.2°F & RH < 68%)
        first_outdoor_date = dates[0]
        for day in dates[:6]:
            if (
                daily.loc[day, "n"] >= 40
                and daily.loc[day, "t_range"] < 8.2
                and daily.loc[day, "rh_mean"] < 68.0
            ):
                continue
            first_outdoor_date = day
            break

        if first_outdoor_date > dates[0]:
            f_slice = work[work["date"] == first_outdoor_date]
            jumps = f_slice[
                (f_slice["dRH"].abs() >= 8.0) | (f_slice["dT"].abs() >= 3.5)
            ]
            start_idx = (
                int(jumps.index[0]) + 4
                if not jumps.empty
                else int(f_slice.index[0]) + 4
            )
        else:
            start_idx = 4

        # 2. End bound: skip partial download morning and indoor office flatline days
        last_outdoor_date = dates[-1]
        for day in reversed(dates):
            if daily.loc[day, "n"] < 60 or daily.loc[day, "t_range"] < 7.5:
                continue
            last_outdoor_date = day
            break

        day_slice = work[work["date"] == last_outdoor_date]
        eve_slice = day_slice[day_slice["timestamp_hst"].dt.hour >= 18]
        if (
            not eve_slice.empty
            and float(eve_slice["temp_f"].std()) < 0.8
            and float(eve_slice["temp_f"].min()) > 71.5
        ):
            shocks = day_slice[
                (day_slice["dRH"] <= -10.0) | (day_slice["dT"] >= 5.5)
            ]
            cutoff_idx = (
                max(start_idx, int(shocks.index[0]) - 2)
                if not shocks.empty
                else max(start_idx, int(eve_slice.index[0]) - 16)
            )
        else:
            next_days = work[work["date"] > last_outdoor_date]
            shocks = next_days[
                (next_days["dRH"] <= -10.0) | (next_days["dT"] >= 5.5)
            ]
            cutoff_idx = (
                max(start_idx, int(shocks.index[0]) - 2)
                if not shocks.empty
                else int(day_slice.index[-1])
            )

        start_idx = min(start_idx, len(work) - 1)
        cutoff_idx = min(max(start_idx, cutoff_idx), len(work) - 1)
        return (
            work.loc[start_idx, "timestamp_hst"],
            work.loc[cutoff_idx, "timestamp_hst"],
        )

    def _check_boundary_spikes(
        self, df: pd.DataFrame, record: SiteManifestRecord
    ) -> list[str]:
        """Checks first and last 2 hours of truncated data for transit leaks."""
        warnings: list[str] = []
        if len(df) < 16:
            return ["Insufficient rows (<16) after truncation"]

        edges = {
            "post-deploy": df.iloc[:8],
            "pre-retrieval": df.iloc[-8:],
        }
        for label, window in edges.items():
            max_dt = float(window["temp_f"].diff().abs().max())
            max_drh = float(window["rh_pct"].diff().abs().max())
            if max_dt > self.edge_spike_temp_f or max_drh > self.edge_spike_rh_pct:
                msg = (
                    f"{label} jump (|dT|={max_dt:.1f}F, |dRH|={max_drh:.1f}%)"
                )
                warnings.append(msg)
                LOGGER.warning(
                    "Site %s (%s): %s — verify pickup/install boundary.",
                    record.site_id,
                    record.serial_number,
                    msg,
                )
        return warnings


def load_site_manifest(manifest_path: Path) -> dict[str, SiteManifestRecord]:
    """Loads and validates site_manifest.csv keyed by serial_number.

    Args:
        manifest_path: Path to config/site_manifest.csv.

    Returns:
        Dictionary mapping serial_number strings to SiteManifestRecord objects.
    """
    manifest_df = pd.read_csv(manifest_path, dtype={"serial_number": str})
    records: dict[str, SiteManifestRecord] = {}
    for _, row in manifest_df.iterrows():
        rec = SiteManifestRecord.from_series(row)
        records[rec.serial_number] = rec
    return records


def run_phase1_intake(
    raw_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    deploy_buffer_min: int = 60,
    retrieve_buffer_min: int = 30,
) -> pd.DataFrame:
    """Executes Phase 1 ingestion, truncation, and host CSV export.

    Args:
        raw_dir: Directory containing unmodified HOBOconnect .csv exports.
        manifest_path: Path to config/site_manifest.csv.
        output_dir: Destination directory for [Site_ID]_Heat_Data_2026.csv files.
        deploy_buffer_min: Minutes trimmed after deploy_hst.
        retrieve_buffer_min: Minutes trimmed before retrieve_hst.

    Returns:
        Audit summary DataFrame covering all 12 manifest sites (10 active +
        Molly and Laura pending).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_site_manifest(manifest_path)
    ingestor = HoboMX2302AIngestor()
    processor = TruncationAndQCProcessor(
        deploy_buffer_min=deploy_buffer_min,
        retrieve_buffer_min=retrieve_buffer_min,
    )

    csv_files = sorted(raw_dir.rglob("*.csv"))
    file_by_serial: dict[str, Path] = {}
    for fpath in csv_files:
        if fpath.resolve() == manifest_path.resolve():
            continue
        serial = ingestor.extract_serial_from_filename(fpath)
        if serial != "UNKNOWN":
            file_by_serial[serial] = fpath

    unmapped_serials = set(file_by_serial.keys()) - set(manifest.keys())
    for unmapped in sorted(unmapped_serials):
        LOGGER.warning(
            "Raw file '%s' (serial %s) is not in %s — assign it to Molly or "
            "Laura's row to process.",
            file_by_serial[unmapped].name,
            unmapped,
            manifest_path.name,
        )

    audit_rows: list[dict[str, object]] = []
    for serial, record in manifest.items():
        if serial not in file_by_serial:
            LOGGER.info(
                "Site %s (%s) pending — awaiting raw CSV drop-off.",
                record.site_id,
                serial,
            )
            audit_rows.append(
                {
                    "serial_number": serial,
                    "site_id": record.site_id,
                    "is_public_location": record.is_public_location,
                    "bounds_mode": "pending",
                    "raw_rows": 0,
                    "transit_rows_stripped": 0,
                    "fault_rows_scrubbed": 0,
                    "clean_rows": 0,
                    "active_start_iso": None,
                    "active_end_iso": None,
                    "temp_min_f": np.nan,
                    "temp_max_f": np.nan,
                    "rh_min_pct": np.nan,
                    "elevation_m": record.elevation_m,
                    "edge_qc": "Awaiting Molly/Laura logger drop-off",
                }
            )
            continue

        raw_df = ingestor.read_raw_file(file_by_serial[serial])
        host_df, audit = processor.process_site(raw_df, record)

        host_csv_path = output_dir / f"{record.site_id}_Heat_Data_2026.csv"
        host_df.to_csv(host_csv_path, index=False, encoding="utf-8")
        LOGGER.info(
            "Wrote %s (%d clean rows; stripped %d transit/office, %d fault).",
            host_csv_path.name,
            len(host_df),
            audit["transit_rows_stripped"],
            audit["fault_rows_scrubbed"],
        )
        audit_rows.append(audit)

    audit_df = pd.DataFrame(audit_rows)
    audit_path = output_dir / "01_ingestion_audit_report.csv"
    audit_df.to_csv(audit_path, index=False, encoding="utf-8")
    return audit_df


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point anchored via ProjectWorkspace.

    Args:
        argv: Optional CLI argument list for programmatic or notebook runs.
    """
    import sys as _sys  # pylint: disable=import-outside-toplevel

    anchor_file: Path = (
        Path(__file__).resolve() if "__file__" in globals() else Path.cwd()
    )
    script_dir: Path = (
        anchor_file.parent
        if "__file__" in globals()
        else (
            Path.cwd() / "03_Scripts"
            if (Path.cwd() / "03_Scripts").is_dir()
            else Path.cwd()
        )
    )
    if str(script_dir) not in _sys.path:
        _sys.path.insert(0, str(script_dir))
    # pylint: disable=import-outside-toplevel
    from project_workspace import ProjectWorkspace

    parser = argparse.ArgumentParser(
        description="Phase 1 HOBO MX2302A Intake, Unstopped-Log Scrubber, & QC."
    )
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--deploy-buffer-min", type=int, default=60)
    parser.add_argument("--retrieve-buffer-min", type=int, default=30)
    args, _ = parser.parse_known_args(argv)

    ws = ProjectWorkspace.resolve(
        anchor_file=anchor_file,
        manifest_override=args.manifest,
        clean_dir_override=args.output_dir,
    )
    audit_df = run_phase1_intake(
        raw_dir=args.raw_dir or ws.raw_dir,
        manifest_path=ws.manifest_path,
        output_dir=ws.host_packets_dir,
        deploy_buffer_min=args.deploy_buffer_min,
        retrieve_buffer_min=args.retrieve_buffer_min,
    )
    print("\n=== PHASE 1 INTAKE AUDIT SUMMARY ===")
    print(audit_df.to_string(index=False))


if __name__ == "__main__":
    main()

