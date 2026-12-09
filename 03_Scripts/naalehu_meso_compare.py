"""Compare Na'alehu HOBO temperature & relative humidity against paired Mesonet."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Optional

import numpy as np
import pandas as pd

SCRIPT_DIR: Path = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else (
        Path.cwd() / "03_Scripts"
        if (Path.cwd() / "03_Scripts").is_dir()
        else Path.cwd()
    )
)
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from project_workspace import ProjectWorkspace  # noqa: E402


def _load_mesonet_naalehu_hourly(
    mesonet_dir: Path,
    station_id: str = "0231",
    temp_var: Optional[str] = None,
) -> pd.DataFrame:
    """Loads 5-min or hourly Mesonet CSVs for station_id and resamples to 1h.

    Args:
        mesonet_dir: Directory containing downloaded or local Mesonet CSVs.
        station_id: Target Mesonet station identifier (zero-padded to 4 chars).
        temp_var: Optional preferred temperature variable name (defaults to
            'Tair_2_Avg' when station_id == '0231', else 'Tair_1_Avg').

    Returns:
        DataFrame with hourly HST columns ['hour_iso', 'meso_temp_c',
        'meso_temp_f', 'meso_rh_pct'].

    Raises:
        FileNotFoundError: If no Mesonet CSV rows match station_id.
        ValueError: If no temperature column can be identified.
    """
    stn_norm = station_id.strip().zfill(4)
    preferred_temp_var = (
        temp_var.strip()
        if temp_var
        else ("Tair_2_Avg" if stn_norm == "0231" else "Tair_1_Avg")
    )
    candidates = sorted(mesonet_dir.glob("*.csv"))
    frames: list[pd.DataFrame] = []

    for path in candidates:
        if path.name == "mesonet_stations_cache.csv":
            continue
        df = pd.read_csv(path, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]

        if "station_id" in df.columns:
            matched = df[
                df["station_id"].astype(str).str.strip().str.zfill(4)
                == stn_norm
            ].copy()
        elif stn_norm in path.stem or stn_norm.lstrip("0") in path.stem:
            matched = df.copy()
            matched["station_id"] = stn_norm
        else:
            continue

        if not matched.empty:
            frames.append(matched)

    if not frames:
        raise FileNotFoundError(
            f"No Mesonet CSV rows found for station {stn_norm} in {mesonet_dir}."
        )

    raw = pd.concat(frames, ignore_index=True)

    if {"variable", "value"}.issubset(set(raw.columns)):
        ts_col = next(
            c for c in raw.columns if "time" in c.lower() or "date" in c.lower()
        )
        raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
        raw = raw.pivot_table(
            index=ts_col,
            columns="variable",
            values="value",
            aggfunc="mean",
        ).reset_index()

    ts_col = next(
        c for c in raw.columns if "time" in c.lower() or "date" in c.lower()
    )
    parsed_ts = pd.to_datetime(raw[ts_col], utc=True, errors="coerce")
    if parsed_ts.isna().all():
        parsed_ts = pd.to_datetime(raw[ts_col], errors="coerce")
        if parsed_ts.dt.tz is None:
            parsed_ts = parsed_ts.dt.tz_localize("Pacific/Honolulu")
        else:
            parsed_ts = parsed_ts.dt.tz_convert("Pacific/Honolulu")
    else:
        parsed_ts = parsed_ts.dt.tz_convert("Pacific/Honolulu")

    raw["hour_hst"] = parsed_ts.dt.floor("h")

    t_col = next(
        (c for c in raw.columns if c.lower() == preferred_temp_var.lower()),
        None,
    )
    if t_col is None:
        t_col = next(
            (
                c
                for c in raw.columns
                if re.search(
                    r"^tair_[12]_avg|^tair|temp",
                    c,
                    flags=re.IGNORECASE,
                )
            ),
            None,
        )
        if t_col is not None:
            print(
                f"Note: requested temp variable '{preferred_temp_var}' "
                f"not found for station {stn_norm}; using '{t_col}'."
            )
    rh_col = next(
        (
            c
            for c in raw.columns
            if re.search(r"^rh|humidity", c, flags=re.IGNORECASE)
        ),
        None,
    )
    if t_col is None:
        raise ValueError(
            f"Could not find temperature column in {list(raw.columns)}."
        )

    t_vals = pd.to_numeric(raw[t_col], errors="coerce")
    if float(t_vals.dropna().median()) < 48.0:
        raw["meso_temp_c"] = t_vals
        raw["meso_temp_f"] = t_vals * 9.0 / 5.0 + 32.0
    else:
        raw["meso_temp_f"] = t_vals
        raw["meso_temp_c"] = (t_vals - 32.0) * 5.0 / 9.0

    if rh_col is not None:
        rh_vals = pd.to_numeric(raw[rh_col], errors="coerce")
        raw["meso_rh_pct"] = rh_vals.where(
            (rh_vals >= 0.0) & (rh_vals <= 100.0)
        )
    else:
        raw["meso_rh_pct"] = np.nan

    hourly = (
        raw.dropna(subset=["hour_hst", "meso_temp_f"])
        .groupby("hour_hst", as_index=False)
        .agg(
            meso_temp_c=("meso_temp_c", "mean"),
            meso_temp_f=("meso_temp_f", "mean"),
            meso_rh_pct=("meso_rh_pct", "mean"),
        )
    )
    hourly["hour_iso"] = hourly["hour_hst"].map(lambda ts: ts.isoformat())
    return hourly[["hour_iso", "meso_temp_c", "meso_temp_f", "meso_rh_pct"]]


def main(argv: Optional[list[str]] = None) -> None:
    """Prints Na'alehu vs. Mesonet temperature and RH comparison.

    Args:
        argv: Optional CLI argument list for programmatic or notebook runs.
    """
    parser = argparse.ArgumentParser(
        description="Compare Na'alehu HOBO vs. Mesonet Temp & RH."
    )
    parser.add_argument("--station-id", type=str, default="0231")
    parser.add_argument(
        "--temp-var",
        type=str,
        default=None,
        help=(
            "Mesonet temperature variable to use "
            "(defaults to Tair_2_Avg for station 0231, else Tair_1_Avg)."
        ),
    )
    parser.add_argument("--rows", type=int, default=24)
    args, _ = parser.parse_known_args(argv)

    stn_norm = args.station_id.strip().zfill(4)
    temp_var = (
        args.temp_var.strip()
        if args.temp_var
        else ("Tair_2_Avg" if stn_norm == "0231" else "Tair_1_Avg")
    )

    anchor_file: Optional[Path] = (
        Path(__file__).resolve() if "__file__" in globals() else None
    )
    ws = ProjectWorkspace.resolve(anchor_file=anchor_file)
    master_path = ws.processed_dir / "master_hourly_2026.csv"
    hobo_df = pd.read_csv(master_path, dtype={"serial_number": str})
    naal_hobo = hobo_df[hobo_df["site_id"] == "Naalehu"][
        ["hour_iso", "temp_c", "temp_f", "rh_pct"]
    ].copy()

    meso_df = _load_mesonet_naalehu_hourly(
        ws.raw_dir / "mesonet",
        station_id=args.station_id,
        temp_var=temp_var,
    )
    joined = naal_hobo.merge(meso_df, on="hour_iso", how="inner")
    joined["diff_temp_f"] = joined["temp_f"] - joined["meso_temp_f"]
    joined["diff_rh_pct"] = joined["rh_pct"] - joined["meso_rh_pct"]

    view_cols = [
        "hour_iso",
        "temp_f",
        "meso_temp_f",
        "diff_temp_f",
        "rh_pct",
        "meso_rh_pct",
        "diff_rh_pct",
    ]
    print(
        f"Matched Na'alehu <-> Mesonet ({stn_norm}, requested {temp_var}) "
        f"hours: {len(joined)}"
    )
    if not joined.empty:
        print("\nSummary stats:")
        print(joined[view_cols[1:]].describe().round(2).to_string())
        print(f"\nFirst {args.rows} paired hours:")
        print(
            joined[view_cols].head(args.rows).round(2).to_string(index=False)
        )


if __name__ == "__main__":
    main()
