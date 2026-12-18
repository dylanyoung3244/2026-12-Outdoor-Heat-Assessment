"""Phase 1 Island Synthesis, Staff Guide, Proxy Diagnostics, & Web Explorer.

This module completes Phase 1 and prepares the master time-series tables for
Phase 2 Hawai'i Mesonet integration. Specifically, it:
  1. Merges all enriched host packets into master hourly and daily tables
     (02_Processed_Data/master_hourly_2026.csv & master_daily_2026.csv) plus
     a simultaneous overlap-window benchmark (03_island_overlap_comparison.csv).
  2. Exports a privacy-safe GeoJSON (04_Outputs/geojson/island_sites_public_2026.geojson)
     preserving exact coordinates ONLY for public venues (is_public_location=True)
     and applying deterministic ~1.3 km regional jitter to private residences.
  3. Runs Mutual Information (MI) and Variance Inflation Factor (VIF) proxy
     and multicollinearity diagnostics against geographic microclimate regions,
     saving publication figures to 04_Outputs/figures/.
  4. Compiles a self-contained Jinja2 interactive HTML Data Explorer in
     04_Outputs/web/index.html (zero Power BI license dependencies).
  5. Renders a 2-page OSCER Staff & Coordinator Scorecard Reference Guide
     (Markdown + PDF via headless Chrome/Edge) in 04_Outputs/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

import jinja2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from project_workspace import ProjectWorkspace  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOGGER = logging.getLogger(__name__)


def _place_non_overlapping_annotations(
    ax: plt.Axes,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    labels: list[str],
    fontsize: float = 7.4,
    xlim: Optional[tuple[float, float]] = None,
    ylim: Optional[tuple[float, float]] = None,
) -> None:
    """Places point labels using bounding-box overlap checks and fallback nudges.

    Args:
        ax: Target Matplotlib Axes instance.
        x_vals: Horizontal data coordinates for each point.
        y_vals: Vertical data coordinates for each point.
        labels: Text label corresponding to each `(x, y)` coordinate.
        fontsize: Annotation font size in points.
        xlim: Optional `(xmin, xmax)` limits applied before collision checks.
        ylim: Optional `(ymin, ymax)` limits applied before collision checks.
    """
    from matplotlib.transforms import Bbox  # pylint: disable=import-outside-toplevel

    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    ax_box = ax.get_window_extent(renderer=renderer)
    placed_boxes: list[Bbox] = []
    legend = ax.get_legend()
    if legend is not None:
        placed_boxes.append(
            legend.get_window_extent(renderer=renderer).expanded(1.03, 1.05)
        )

    point_boxes: list[Bbox] = []
    for px_val, py_val in zip(x_vals, y_vals):
        px_disp, py_disp = ax.transData.transform(
            (float(px_val), float(py_val))
        )
        point_boxes.append(
            Bbox.from_bounds(px_disp - 9.0, py_disp - 9.0, 18.0, 18.0)
        )

    def _in_bounds(bbox: Bbox) -> bool:
        return (
            bbox.x0 >= ax_box.x0 + 3.0
            and bbox.x1 <= ax_box.x1 - 3.0
            and bbox.y0 >= ax_box.y0 + 3.0
            and bbox.y1 <= ax_box.y1 - 3.0
        )

    order = np.argsort(-np.asarray(y_vals, dtype=float))
    offsets: list[tuple[float, float, str]] = [
        (8.0, 5.0, "left"),
        (8.0, -11.0, "left"),
        (-8.0, 5.0, "right"),
        (-8.0, -11.0, "right"),
        (8.0, 15.0, "left"),
        (8.0, -18.0, "left"),
        (-8.0, 15.0, "right"),
        (-8.0, -18.0, "right"),
        (11.0, 0.0, "left"),
        (-11.0, 0.0, "right"),
        (0.0, 12.0, "center"),
        (0.0, -14.0, "center"),
        (10.0, 23.0, "left"),
        (-10.0, 23.0, "right"),
        (10.0, -25.0, "left"),
        (-10.0, -25.0, "right"),
        (6.0, 32.0, "left"),
        (-6.0, 32.0, "right"),
    ]

    x_mid = 0.5 * sum(ax.get_xlim())
    for idx in order:
        x = float(x_vals[idx])
        y = float(y_vals[idx])
        text = str(labels[idx])
        accepted = None

        for check_points in (True, False):
            for dx, dy, ha in offsets:
                ann = ax.annotate(
                    text,
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    fontsize=fontsize,
                    clip_on=True,
                )
                raw_bbox = ann.get_window_extent(renderer=renderer)
                pad_bbox = raw_bbox.expanded(1.04, 1.15)
                hits_label = any(
                    pad_bbox.overlaps(prev) for prev in placed_boxes
                )
                hits_point = check_points and any(
                    raw_bbox.overlaps(pt) for pt in point_boxes
                )
                if _in_bounds(raw_bbox) and not hits_label and not hits_point:
                    if abs(dy) >= 15.0:
                        ann.remove()
                        ann = ax.annotate(
                            text,
                            (x, y),
                            xytext=(dx, dy),
                            textcoords="offset points",
                            ha=ha,
                            fontsize=fontsize,
                            arrowprops={
                                "arrowstyle": "-",
                                "color": "#94a3b8",
                                "lw": 0.6,
                            },
                            clip_on=True,
                        )
                    placed_boxes.append(pad_bbox)
                    accepted = ann
                    break
                ann.remove()
            if accepted is not None:
                break

        if accepted is None:
            fb_dx, fb_dy, fb_ha = (
                (-8.0, 4.0, "right") if x >= x_mid else (8.0, -10.0, "left")
            )
            fallback = ax.annotate(
                text,
                (x, y),
                xytext=(fb_dx, fb_dy),
                textcoords="offset points",
                ha=fb_ha,
                fontsize=fontsize,
                clip_on=True,
            )
            placed_boxes.append(fallback.get_window_extent(renderer=renderer))


class IslandSynthesisAggregator:
    """Aggregates host time-series packets into aligned island-wide datasets."""

    def __init__(self, workspace: ProjectWorkspace) -> None:
        """Initializes aggregator with resolved ProjectWorkspace."""
        self.workspace = workspace
        self.manifest_df = pd.read_csv(
            workspace.manifest_path, dtype={"serial_number": str}
        )

    def load_all_enriched_packets(self) -> pd.DataFrame:
        """Loads and concatenates all enriched *_Heat_Data_2026.csv packets."""
        packet_paths = sorted(
            self.workspace.host_packets_dir.glob("*_Heat_Data_2026.csv")
        )
        if not packet_paths:
            raise FileNotFoundError(
                f"No *_Heat_Data_2026.csv files found in "
                f"{self.workspace.host_packets_dir}. Run Stage 1 & 2 first."
            )

        frames: list[pd.DataFrame] = []
        for path in packet_paths:
            df = pd.read_csv(path, dtype={"serial_number": str})
            if "heat_index_f" not in df.columns:
                raise ValueError(
                    f"{path.name} is missing psychrometric columns. "
                    f"Run 02_thermal_metrics.py first."
                )
            frames.append(df)

        merged = pd.concat(frames, ignore_index=True)
        merged["timestamp_hst"] = pd.to_datetime(merged["timestamp_iso"])
        return merged.sort_values(["site_id", "timestamp_hst"]).reset_index(
            drop=True
        )

    def build_hourly_and_daily_tables(
        self, master_15m: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Builds aligned hourly, daily, and simultaneous overlap tables.

        Hourly buckets align to the top of each hour (HST) so Phase 2 Hawai'i
        Mesonet 5-minute observations join cleanly without clock-minute drift.

        Args:
            master_15m: Concatenated 15-minute DataFrame across all active sites.

        Returns:
            Tuple of (hourly_df, daily_df, overlap_summary_df).
        """
        work = master_15m.copy()
        work["hour_hst"] = work["timestamp_hst"].dt.floor("h")

        hourly_df = (
            work.groupby(
                ["serial_number", "site_id", "public_region_label", "hour_hst"],
                as_index=False,
            )
            .agg(
                temp_c=("temp_c", "mean"),
                temp_f=("temp_f", "mean"),
                rh_pct=("rh_pct", "mean"),
                dew_point_c=("dew_point_c", "mean"),
                elevation_m=("elevation_m", "first"),
                barometric_pressure_hpa=("barometric_pressure_hpa", "first"),
                vapor_pressure_hpa=("vapor_pressure_hpa", "mean"),
                vpd_hpa=("vpd_hpa", "mean"),
                mixing_ratio_g_kg=("mixing_ratio_g_kg", "mean"),
                wet_bulb_c=("wet_bulb_c", "mean"),
                wet_bulb_f=("wet_bulb_f", "mean"),
                heat_index_f=("heat_index_f", "mean"),
                intervals_in_hour=("temp_f", "count"),
            )
            .sort_values(["site_id", "hour_hst"])
            .reset_index(drop=True)
        )

        num_cols = [
            "temp_c", "temp_f", "rh_pct", "dew_point_c",
            "vapor_pressure_hpa", "vpd_hpa", "mixing_ratio_g_kg",
            "wet_bulb_c", "wet_bulb_f", "heat_index_f",
        ]
        hourly_df[num_cols] = hourly_df[num_cols].round(2)
        hourly_df["hour_iso"] = hourly_df["hour_hst"].map(
            lambda ts: ts.isoformat()
        )
        hourly_df["date_hst"] = hourly_df["hour_hst"].dt.strftime("%Y-%m-%d")
        hourly_df["hour_of_day"] = hourly_df["hour_hst"].dt.hour

        daily_df = (
            hourly_df.groupby(
                ["serial_number", "site_id", "public_region_label", "date_hst"],
                as_index=False,
            )
            .agg(
                elevation_m=("elevation_m", "first"),
                hours_logged=("temp_f", "count"),
                temp_avg_f=("temp_f", "mean"),
                temp_max_f=("temp_f", "max"),
                temp_min_f=("temp_f", "min"),
                rh_avg_pct=("rh_pct", "mean"),
                hi_avg_f=("heat_index_f", "mean"),
                hi_max_f=("heat_index_f", "max"),
                hi_min_f=("heat_index_f", "min"),
                wet_bulb_avg_f=("wet_bulb_f", "mean"),
                wet_bulb_max_f=("wet_bulb_f", "max"),
                hrs_hi_ge_80=("heat_index_f", lambda s: int((s >= 80.0).sum())),
                hrs_hi_ge_90=("heat_index_f", lambda s: int((s >= 90.0).sum())),
            )
            .query("hours_logged >= 20")
            .sort_values(["site_id", "date_hst"])
            .reset_index(drop=True)
        )
        daily_round_cols = [
            "temp_avg_f", "temp_max_f", "temp_min_f", "rh_avg_pct",
            "hi_avg_f", "hi_max_f", "hi_min_f",
            "wet_bulb_avg_f", "wet_bulb_max_f",
        ]
        daily_df[daily_round_cols] = daily_df[daily_round_cols].round(2)

        bounds = work.groupby("site_id")["timestamp_hst"].agg(["min", "max"])
        overlap_start = bounds["min"].max().ceil("D")
        overlap_end = bounds["max"].min().floor("D")

        ov_slice = work[
            (work["timestamp_hst"] >= overlap_start)
            & (work["timestamp_hst"] < overlap_end)
        ].copy()
        ov_slice["hour"] = ov_slice["timestamp_hst"].dt.hour
        ov_night = ov_slice[(ov_slice["hour"] >= 22) | (ov_slice["hour"] <= 5)]

        overlap_summary = (
            ov_slice.groupby(
                ["site_id", "public_region_label", "elevation_m"],
                as_index=False,
            )
            .agg(
                overlap_start_date=(
                    "timestamp_hst",
                    lambda s: overlap_start.strftime("%Y-%m-%d"),
                ),
                overlap_end_date=(
                    "timestamp_hst",
                    lambda s: (overlap_end - pd.Timedelta(days=1)).strftime(
                        "%Y-%m-%d"
                    ),
                ),
                overlap_days=(
                    "timestamp_hst",
                    lambda s: int((overlap_end - overlap_start).days),
                ),
                mean_temp_f=("temp_f", "mean"),
                peak_temp_f=("temp_f", "max"),
                min_temp_f=("temp_f", "min"),
                mean_rh_pct=("rh_pct", "mean"),
                mean_hi_f=("heat_index_f", "mean"),
                peak_hi_f=("heat_index_f", "max"),
                mean_wet_bulb_f=("wet_bulb_f", "mean"),
                peak_wet_bulb_f=("wet_bulb_f", "max"),
                hrs_caution_80f=(
                    "heat_index_f",
                    lambda s: float((s >= 80.0).sum() * 0.25),
                ),
                hrs_extreme_90f=(
                    "heat_index_f",
                    lambda s: float((s >= 90.0).sum() * 0.25),
                ),
            )
        )
        night_pct = (
            ov_night.groupby("site_id")["heat_index_f"]
            .apply(lambda s: float((s >= 75.0).mean() * 100.0))
            .rename("pct_night_hi_75")
        )
        overlap_summary = (
            overlap_summary.merge(night_pct, on="site_id")
            .sort_values("mean_hi_f", ascending=False)
            .reset_index(drop=True)
            .round(2)
        )

        hourly_out = self.workspace.processed_dir / "master_hourly_2026.csv"
        daily_out = self.workspace.processed_dir / "master_daily_2026.csv"
        overlap_out = (
            self.workspace.processed_dir / "03_island_overlap_comparison.csv"
        )

        hourly_df.drop(columns=["hour_hst"]).to_csv(
            hourly_out, index=False, encoding="utf-8"
        )
        daily_df.to_csv(daily_out, index=False, encoding="utf-8")
        overlap_summary.to_csv(overlap_out, index=False, encoding="utf-8")
        LOGGER.info(
            "Saved master_hourly_2026.csv (%d rows), master_daily_2026.csv (%d rows), "
            "and %d-day simultaneous overlap benchmark.",
            len(hourly_df),
            len(daily_df),
            int((overlap_end - overlap_start).days),
        )
        return hourly_df, daily_df, overlap_summary

    def export_privacy_safe_geojson(
        self, overlap_summary: pd.DataFrame
    ) -> Path:
        """Exports public GeoJSON masking residential coordinates via jitter.

        Public venues (is_public_location == True, e.g., Na'alehu Hongwanji
        Mission) retain exact coordinates. Private residences receive a
        deterministic +/- 0.012 deg (~1.3 km) hash jitter so neighborhood
        microclimates plot accurately at island scale without doxxing homes.
        """
        meta = self.manifest_df.copy()
        merged = overlap_summary.merge(
            meta[
                [
                    "site_id",
                    "is_public_location",
                    "latitude",
                    "longitude",
                    "nearest_mesonet_id",
                ]
            ],
            on="site_id",
            how="left",
        )

        features: list[dict[str, object]] = []
        for _, row in merged.iterrows():
            if pd.isna(row["latitude"]) or pd.isna(row["longitude"]):
                continue
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            is_pub = str(row["is_public_location"]).strip().lower() in {
                "true", "1", "yes",
            }

            if is_pub:
                out_lat, out_lon = round(lat, 5), round(lon, 5)
                precision = "exact_public_venue"
            else:
                digest = hashlib.sha256(
                    f"oscer2026:{row['site_id']}".encode("utf-8")
                ).digest()
                d_lat = ((digest[0] / 255.0) - 0.5) * 0.024
                d_lon = ((digest[1] / 255.0) - 0.5) * 0.024
                out_lat, out_lon = round(lat + d_lat, 3), round(lon + d_lon, 3)
                precision = "anonymized_regional_jitter_1.3km"

            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [out_lon, out_lat],
                    },
                    "properties": {
                        "public_region_label": str(row["public_region_label"]),
                        "coordinate_precision": precision,
                        "elevation_m": float(row["elevation_m"]),
                        "nearest_mesonet_id": str(row["nearest_mesonet_id"]),
                        "mean_temp_f": float(row["mean_temp_f"]),
                        "mean_rh_pct": float(row["mean_rh_pct"]),
                        "mean_hi_f": float(row["mean_hi_f"]),
                        "peak_hi_f": float(row["peak_hi_f"]),
                        "mean_wet_bulb_f": float(row["mean_wet_bulb_f"]),
                        "hrs_caution_80f": float(row["hrs_caution_80f"]),
                        "hrs_extreme_90f": float(row["hrs_extreme_90f"]),
                        "pct_night_hi_75": float(row["pct_night_hi_75"]),
                    },
                }
            )

        geojson_payload = {
            "type": "FeatureCollection",
            "name": "OSCER_2026_Hawaii_Island_Heat_Assessment_Public",
            "features": features,
        }
        out_path = (
            self.workspace.geojson_dir / "island_sites_public_2026.geojson"
        )
        out_path.write_text(
            json.dumps(geojson_payload, indent=2), encoding="utf-8"
        )
        LOGGER.info(
            "Exported privacy-safe GeoJSON (%d sites) -> %s",
            len(features),
            out_path.name,
        )
        return out_path


class ProxyAndSynthesisVisualizer:
    """Generates MI/VIF proxy diagnostics and island-wide synthesis figures."""

    @staticmethod
    def run_mi_and_vif_diagnostics(
        hourly_df: pd.DataFrame,
        figures_dir: Path,
        processed_dir: Path,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Visualizes Mutual Information (MI) and Variance Inflation Factor (VIF).

        Evaluates:
          1. Multicollinearity (VIF) comparing a redundant psychrometric feature
             set [temp_f, rh_pct, mixing_ratio_g_kg, elevation_m] against the
             orthogonal base sensor set [temp_f, rh_pct, elevation_m].
          2. Mutual Information (MI) quantifying how strongly neutral physical
             measurements act as proxies for localized geographic microclimate
             regions (public_region_label).

        Args:
            hourly_df: Master hourly DataFrame across all active sites.
            figures_dir: Destination directory for diagnostic PNG figures.
            processed_dir: Destination directory for diagnostic CSV tables.

        Returns:
            Tuple of (vif_comparison_df, mi_scores_df).
        """
        full_feats = ["temp_f", "rh_pct", "mixing_ratio_g_kg", "elevation_m"]
        base_feats = ["temp_f", "rh_pct", "elevation_m"]
        mi_feats = [
            "elevation_m",
            "rh_pct",
            "temp_f",
            "heat_index_f",
            "wet_bulb_f",
            "mixing_ratio_g_kg",
        ]

        clean = hourly_df.dropna(
            subset=mi_feats + ["public_region_label"]
        ).copy()

        x_full = sm.add_constant(clean[full_feats])
        vif_full = {
            col: float(variance_inflation_factor(x_full.values, idx))
            for idx, col in enumerate(x_full.columns)
            if col != "const"
        }

        x_base = sm.add_constant(clean[base_feats])
        vif_base = {
            col: float(variance_inflation_factor(x_base.values, idx))
            for idx, col in enumerate(x_base.columns)
            if col != "const"
        }

        vif_rows = []
        for feat in full_feats:
            vif_rows.append(
                {
                    "feature": feat,
                    "vif_with_mixing_ratio": round(vif_full[feat], 2),
                    "vif_orthogonal_base": (
                        round(vif_base[feat], 2)
                        if feat in vif_base
                        else np.nan
                    ),
                }
            )
        vif_df = pd.DataFrame(vif_rows)

        y_region = pd.factorize(clean["public_region_label"])[0]
        mi_vals = mutual_info_classif(
            clean[mi_feats], y_region, discrete_features=False, random_state=42
        )
        mi_df = (
            pd.DataFrame(
                {
                    "feature": mi_feats,
                    "mutual_information_nats": np.round(mi_vals, 4),
                }
            )
            .sort_values("mutual_information_nats", ascending=True)
            .reset_index(drop=True)
        )

        vif_df.to_csv(
            processed_dir / "03_vif_collinearity_diagnostics.csv",
            index=False,
            encoding="utf-8",
        )
        mi_df.sort_values(
            "mutual_information_nats", ascending=False
        ).to_csv(
            processed_dir / "03_mi_geographic_proxy_scores.csv",
            index=False,
            encoding="utf-8",
        )

        fig, (ax_mi, ax_vif) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=220)

        ax_mi.barh(
            mi_df["feature"],
            mi_df["mutual_information_nats"],
            color="#0f766e",
            height=0.58,
        )
        ax_mi.set_title(
            "Mutual Information vs. Geographic Region\n(Proxy Dependency Detection)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_mi.set_xlabel("Mutual Information (nats)", fontweight="bold")
        ax_mi.grid(axis="x", linestyle="--", alpha=0.4)

        y_idx = np.arange(len(vif_df))
        ax_vif.barh(
            y_idx - 0.18,
            vif_df["vif_with_mixing_ratio"],
            height=0.34,
            color="#dc2626",
            label="Redundant Set (incl. Mixing Ratio)",
        )
        ax_vif.barh(
            y_idx + 0.18,
            vif_df["vif_orthogonal_base"].fillna(0.0),
            height=0.34,
            color="#0284c7",
            label="Orthogonal Base (T, RH, Elev)",
        )
        ax_vif.axvline(
            5.0,
            color="#d97706",
            linestyle="--",
            linewidth=1.2,
            label="VIF = 5.0 Collinearity Threshold",
        )
        ax_vif.set_yticks(y_idx)
        ax_vif.set_yticklabels(vif_df["feature"])
        ax_vif.set_title(
            "Variance Inflation Factor (VIF)\n(Psychrometric Collinearity Audit)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax_vif.set_xlabel("VIF Score", fontweight="bold")
        ax_vif.grid(axis="x", linestyle="--", alpha=0.4)
        ax_vif.legend(loc="upper right", fontsize=8.2)

        fig.suptitle(
            "OSCER 2026 Heat Assessment — Proxy Variable (MI) & Multicollinearity (VIF) Diagnostics",
            fontsize=12,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(
            figures_dir / "03_mi_vif_proxy_diagnostics.png",
            bbox_inches="tight",
        )
        plt.close(fig)
        return vif_df, mi_df

    @staticmethod
    def plot_island_regimes(
        hourly_df: pd.DataFrame,
        overlap_summary: pd.DataFrame,
        figures_dir: Path,
    ) -> None:
        """Saves island-wide diurnal profiles and elevation vs. sleep deficit plots."""
        work = hourly_df.copy()
        work["hour"] = pd.to_datetime(work["hour_iso"]).dt.hour
        diurnal = (
            work.groupby(["public_region_label", "hour"])["heat_index_f"]
            .mean()
            .unstack(level=0)
        )

        fig1, ax1 = plt.subplots(figsize=(11.5, 5.8), dpi=220)
        for col in diurnal.columns:
            ax1.plot(
                diurnal.index,
                diurnal[col],
                marker="o",
                markersize=3.5,
                linewidth=1.8,
                label=col,
            )
        ax1.axhline(
            80.0, color="#d97706", linestyle="--", linewidth=1.1, label="NWS Caution (80°F)"
        )
        ax1.axhline(
            90.0, color="#dc2626", linestyle=":", linewidth=1.1, label="Extreme Caution (90°F)"
        )
        ax1.set_xticks(range(0, 24))
        ax1.set_xlabel("Hour of Day (HST)", fontweight="bold")
        ax1.set_ylabel("Mean Heat Index (°F)", fontweight="bold")
        ax1.set_title(
            "2026 Hawaiʻi Island Diurnal Heat Index Regimes by Region",
            fontsize=12,
            fontweight="bold",
        )
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
        fig1.tight_layout()
        fig1.savefig(
            figures_dir / "03_island_diurnal_profiles_2026.png",
            bbox_inches="tight",
        )
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(9.2, 5.2), dpi=220)
        elev_ft = overlap_summary["elevation_m"] * 3.28084
        sc = ax2.scatter(
            elev_ft,
            overlap_summary["pct_night_hi_75"],
            c=overlap_summary["mean_rh_pct"],
            cmap="YlGnBu",
            s=110,
            edgecolors="#0f172a",
            linewidth=1.1,
            zorder=4,
        )
        cbar = fig2.colorbar(sc, ax=ax2)
        cbar.set_label("Mean Relative Humidity (%)", fontweight="bold")
        ax2.set_xlabel("Site Elevation (feet above sea level)", fontweight="bold")
        ax2.set_ylabel(
            "% of Nighttime Hours (10 PM – 6 AM) >= 75°F HI", fontweight="bold"
        )
        overlap_days = (
            int(overlap_summary["overlap_days"].iloc[0])
            if "overlap_days" in overlap_summary.columns
            and not overlap_summary.empty
            else 0
        )
        overlap_lbl = (
            f"{overlap_days}-Day Overlap"
            if overlap_days > 0
            else "Simultaneous Overlap"
        )
        ax2.set_title(
            "Elevation Lapse vs. Overnight Humidity & Thermal Sleep "
            f"Disruption ({overlap_lbl})",
            fontsize=11,
            fontweight="bold",
        )
        ax2.grid(True, linestyle="--", alpha=0.35)
        fig2.tight_layout()
        _place_non_overlapping_annotations(
            ax2,
            elev_ft.to_numpy(),
            overlap_summary["pct_night_hi_75"].to_numpy(),
            [str(v) for v in overlap_summary["public_region_label"]],
            fontsize=7.6,
            xlim=(-150.0, 4450.0),
            ylim=(
                -6.0,
                max(92.0, float(overlap_summary["pct_night_hi_75"].max()) + 10.0),
            ),
        )
        fig2.savefig(
            figures_dir / "03_elevation_vs_nighttime_deficit_2026.png",
            bbox_inches="tight",
        )
        plt.close(fig2)


class StaticWebExplorerGenerator:
    """Compiles an interactive HTML Data Explorer to 04_Outputs/web/index.html."""

    WEB_TEMPLATE: str = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OSCER 2026 Hawaiʻi Island Outdoor Heat Explorer</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #2dd4bf;
  }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: "Plus Jakarta Sans", "Segoe UI", system-ui, sans-serif;
    margin: 0;
    padding: 20px 28px;
  }
  header {
    border-bottom: 1px solid var(--border);
    padding-bottom: 14px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  .badge {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--accent);
    font-weight: 700;
  }
  h1 { font-size: 22px; margin: 4px 0 0 0; }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    background: #162032;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    margin-bottom: 16px;
  }
  label { font-size: 13px; color: #cbd5e1; }
  select, input, button {
    background: var(--panel);
    color: var(--text);
    border: 1px solid #475569;
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 13px;
  }
  button { cursor: pointer; border-color: var(--accent); }
  button:hover { background: #134e4a; }
  .top-grid {
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 14px;
    margin-bottom: 16px;
  }
  @media (max-width: 960px) {
    .top-grid { grid-template-columns: 1fr; }
  }
  #hubMap {
    height: 330px;
    border-radius: 8px;
    border: 1px solid var(--border);
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    align-content: start;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
  }
  .card-lbl { font-size: 11px; text-transform: uppercase; color: var(--muted); font-weight: 700; }
  .card-val { font-size: 22px; font-weight: 700; color: var(--accent); margin-top: 4px; }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    margin-bottom: 16px;
  }
  footer { font-size: 12px; color: #64748b; margin-top: 12px; }
</style>
</head>
<body>
<header>
  <div>
    <div class="badge">County of Hawaiʻi • OSCER Climate Resilience</div>
    <h1>2026 Outdoor Heat Monitoring Interactive Explorer</h1>
  </div>
  <div style="display:flex;gap:8px;">
    <button type="button" id="exportCsvBtn">Download Filtered CSV</button>
    <button type="button" id="copyUrlBtn">Copy View Link</button>
  </div>
</header>

<div class="controls">
  <label>Primary Region:
    <select id="primarySelect"></select>
  </label>
  <label>Overlay Region:
    <select id="overlaySelect">
      <option value="">None</option>
    </select>
  </label>
  <label>Daily Metric:
    <select id="dailyMetricSelect">
      <option value="hi_max_f">Daily Max Heat Index (°F)</option>
      <option value="hi_avg_f">Daily Mean Heat Index (°F)</option>
      <option value="temp_avg_f">Daily Mean Dry-Bulb Temp (°F)</option>
      <option value="wet_bulb_avg_f">Daily Mean Wet-Bulb (°F)</option>
    </select>
  </label>
  <label>Display Mode:
    <select id="modeSelect">
      <option value="abs">Absolute</option>
      <option value="delta">Delta vs. Primary Region</option>
    </select>
  </label>
  <label>From: <input type="date" id="startDate"></label>
  <label>To: <input type="date" id="endDate"></label>
</div>

<div class="top-grid">
  <div id="hubMap"></div>
  <div class="kpi-grid" id="kpiGrid"></div>
</div>

<div class="panel"><div id="dailyChart" style="height:370px;"></div></div>
<div class="panel"><div id="diurnalChart" style="height:340px;"></div></div>

<footer>
  Anonymized regional aggregation ({{ overlap_days }}-day simultaneous overlap & full 2026 season). Exact residential host coordinates are masked.
</footer>

<script>
const SUMMARY = {{ summary_json | safe }};
const DAILY = {{ daily_json | safe }};
const DIURNAL = {{ diurnal_json | safe }};
const SITES = {{ sites_json | safe }};
const CARTO_KEY = {{ carto_key_json | safe }};

const primarySel = document.getElementById("primarySelect");
const overlaySel = document.getElementById("overlaySelect");
const metricSel = document.getElementById("dailyMetricSelect");
const modeSel = document.getElementById("modeSelect");
const startDate = document.getElementById("startDate");
const endDate = document.getElementById("endDate");

const regions = SUMMARY.map(r => r.public_region_label);
regions.forEach(reg => {
  const row = SUMMARY.find(r => r.public_region_label === reg);
  const ft = row && typeof row.elevation_m === "number"
    ? ` (${Math.round(row.elevation_m * 3.28084)} ft)`
    : "";
  primarySel.add(new Option(`${reg}${ft}`, reg));
  overlaySel.add(new Option(`${reg}${ft}`, reg));
});

const allDates = DAILY.map(d => String(d.date_hst).slice(0, 10)).filter(Boolean).sort();
if (allDates.length) {
  startDate.min = allDates[0];
  endDate.max = allDates[allDates.length - 1];
  startDate.value = allDates[0];
  endDate.value = allDates[allDates.length - 1];
}

function filteredDaily(reg) {
  return DAILY.filter(d => {
    if (d.public_region_label !== reg) return false;
    const day = String(d.date_hst).slice(0, 10);
    return (!startDate.value || day >= startDate.value) &&
           (!endDate.value || day <= endDate.value);
  });
}

function render(activeReg) {
  const kpiDiv = document.getElementById("kpiGrid");
  const rows = SUMMARY.filter(r => r.public_region_label === activeReg);
  const baseRow = rows[0] || SUMMARY[0] || {};
  const pRows = filteredDaily(activeReg);
  const metric = metricSel.value;
  const mode = modeSel.value;
  const oReg = overlaySel.value;

  const meanHI = typeof baseRow.mean_hi_f === "number" ? `${baseRow.mean_hi_f.toFixed(1)}°F` : "N/A";
  const peakHI = typeof baseRow.peak_hi_f === "number" ? `${baseRow.peak_hi_f.toFixed(1)}°F` : "N/A";
  const peakTW = typeof baseRow.peak_wet_bulb_f === "number" ? `${baseRow.peak_wet_bulb_f.toFixed(1)}°F` : "N/A";
  const nightPct = typeof baseRow.pct_night_hi_75 === "number" ? `${baseRow.pct_night_hi_75.toFixed(1)}%` : "N/A";

  kpiDiv.innerHTML = `
    <div class="card"><div class="card-lbl">Mean Heat Index</div><div class="card-val">${meanHI}</div></div>
    <div class="card"><div class="card-lbl">Peak Heat Index</div><div class="card-val" style="color:#f87171">${peakHI}</div></div>
    <div class="card"><div class="card-lbl">Peak Altitude Wet-Bulb</div><div class="card-val">${peakTW}</div></div>
    <div class="card"><div class="card-lbl">Night Hours ≥75°F HI</div><div class="card-val" style="color:#fbbf24">${nightPct}</div></div>
  `;

  const primaryMap = new Map(pRows.map(r => [r.date_hst, r[metric]]));
  const dailyTraces = [
    {
      x: pRows.map(p => p.date_hst),
      y: pRows.map(p => mode === "delta" ? 0 : p[metric]),
      mode: "lines",
      name: mode === "delta" ? `${activeReg} (Ref = 0)` : activeReg
    }
  ];

  if (oReg && oReg !== activeReg) {
    const oRows = filteredDaily(oReg);
    dailyTraces.push({
      x: oRows.map(p => p.date_hst),
      y: oRows.map(p => {
        const val = p[metric];
        if (mode === "delta" && primaryMap.has(p.date_hst) && typeof val === "number") {
          return Number((val - primaryMap.get(p.date_hst)).toFixed(2));
        }
        return val;
      }),
      mode: "lines",
      name: mode === "delta" ? `${oReg} Δ vs ${activeReg}` : oReg
    });
  }

  const shapes = [];
  if (metric.startsWith("hi_") && mode === "abs") {
    [
      { y: 80, color: "#facc15" },
      { y: 90, color: "#fb923c" },
      { y: 103, color: "#ef4444" }
    ].forEach(t => {
      shapes.push({
        type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: t.y, y1: t.y,
        line: { color: t.color, width: 1.5, dash: "dash" }
      });
    });
  }

  Plotly.newPlot("dailyChart", dailyTraces, {
    title: `${metricSel.options[metricSel.selectedIndex].text} — ${activeReg}`,
    paper_bgcolor: "#1e293b", plot_bgcolor: "#1e293b",
    font: { color: "#e2e8f0" },
    xaxis: { gridcolor: "#334155" },
    yaxis: { title: metricSel.options[metricSel.selectedIndex].text, gridcolor: "#334155" },
    shapes
  }, { responsive: true });

  const targetDiurnalRegs = oReg && oReg !== activeReg ? [activeReg, oReg] : [activeReg];
  const diurnalTraces = targetDiurnalRegs.map(reg => {
    const pts = DIURNAL.filter(d => d.public_region_label === reg);
    return {
      x: pts.map(p => p.hour_of_day),
      y: pts.map(p => p.heat_index_f),
      mode: "lines+markers",
      name: reg
    };
  });

  Plotly.newPlot("diurnalChart", diurnalTraces, {
    title: "24-Hour Diurnal Heat Index & Nighttime Cooling Curve (HST)",
    paper_bgcolor: "#1e293b", plot_bgcolor: "#1e293b",
    font: { color: "#e2e8f0" },
    xaxis: { title: "Hour of Day (0 = Midnight, 12 = Noon HST)", dtick: 1, gridcolor: "#334155" },
    yaxis: { title: "Mean HI (°F)", gridcolor: "#334155" }
  }, { responsive: true });

  const hash = new URLSearchParams({
    primary: activeReg,
    overlay: oReg,
    metric,
    mode,
    start: startDate.value,
    end: endDate.value
  });
  history.replaceState(null, "", `#${hash.toString()}`);
  updateMapMarkers(activeReg);
}

function thermalColor(val, metric) {
  if (typeof val !== "number" || Number.isNaN(val)) return "#64748b";
  if (metric === "pct_night_hi_75") {
    if (val >= 60) return "#dc2626";
    if (val >= 35) return "#f97316";
    if (val >= 15) return "#facc15";
    return "#0ea5e9";
  }
  if (metric === "peak_hi_f") {
    if (val >= 110) return "#dc2626";
    if (val >= 103) return "#f97316";
    if (val >= 95) return "#facc15";
    return "#0d9488";
  }
  if (val >= 81) return "#dc2626";
  if (val >= 77) return "#f97316";
  if (val >= 73) return "#facc15";
  return "#0ea5e9";
}

function thermalRadius(peakHi) {
  if (typeof peakHi !== "number" || Number.isNaN(peakHi)) return 8;
  const clamped = Math.max(85, Math.min(120, peakHi));
  return Number((7 + ((clamped - 85) / 35) * 9).toFixed(1));
}

let hubMapInstance = null;
let markerLayerGroup = null;

function updateMapMarkers(selectedRegion) {
  if (!hubMapInstance || !markerLayerGroup) return;
  markerLayerGroup.clearLayers();
  const validSites = (SITES || []).filter(
    s => typeof s.lat === "number" && typeof s.lon === "number"
  );
  validSites.forEach(s => {
    const label = s.public_region_label || s.region || "Monitoring Hub";
    const sumRow = SUMMARY.find(r => r.public_region_label === label) || {};
    const meanHi = typeof sumRow.mean_hi_f === "number" ? sumRow.mean_hi_f : null;
    const peakHi = typeof sumRow.peak_hi_f === "number" ? sumRow.peak_hi_f : null;
    const nightPct = typeof sumRow.pct_night_hi_75 === "number" ? sumRow.pct_night_hi_75 : null;
    const elevFt = typeof sumRow.elevation_m === "number"
      ? Math.round(sumRow.elevation_m * 3.28084)
      : null;
    const isSelected = Boolean(selectedRegion && label === selectedRegion);

    const marker = L.circleMarker([s.lat, s.lon], {
      radius: thermalRadius(peakHi),
      color: isSelected ? "#ffffff" : "#0f172a",
      weight: isSelected ? 3 : 1.5,
      fillColor: thermalColor(meanHi, "mean_hi_f"),
      fillOpacity: 0.92
    });
    const popupHtml = [
      `<strong>${label}</strong>`,
      elevFt !== null ? `Elevation: ${elevFt.toLocaleString()} ft` : null,
      meanHi !== null ? `Mean HI: ${meanHi.toFixed(1)}°F` : null,
      peakHi !== null ? `Peak HI: ${peakHi.toFixed(1)}°F` : null,
      nightPct !== null ? `Night ≥75°F HI: ${nightPct.toFixed(1)}%` : null
    ].filter(Boolean).join("<br>");
    marker.bindPopup(popupHtml);
    marker.on("click", () => {
      if (regions.includes(label)) {
        primarySel.value = label;
        render(label);
      }
    });
    marker.addTo(markerLayerGroup);
  });
}

function initMap() {
  const validSites = (SITES || []).filter(
    s => typeof s.lat === "number" && typeof s.lon === "number"
  );
  const center = validSites.length
    ? [validSites[0].lat, validSites[0].lon]
    : [19.65, -155.45];
  hubMapInstance = L.map("hubMap").setView(center, 8);
  const tileUrl = CARTO_KEY
    ? `https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key=${encodeURIComponent(CARTO_KEY)}`
    : "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}";
  const attribution = CARTO_KEY
    ? "© OpenStreetMap contributors © CARTO"
    : "Tiles © Esri";

  L.tileLayer(tileUrl, {
    maxZoom: 19,
    attribution: attribution
  }).addTo(hubMapInstance);

  markerLayerGroup = L.layerGroup().addTo(hubMapInstance);
  updateMapMarkers(primarySel.value);

  const legend = L.control({ position: "bottomright" });
  legend.onAdd = function() {
    const div = L.DomUtil.create("div");
    div.style.cssText =
      "background:rgba(15,23,42,0.9);color:#f8fafc;padding:7px 9px;" +
      "border-radius:6px;border:1px solid #334155;font-size:11px;line-height:1.45;";
    div.innerHTML =
      "<strong>Mean HI / Size = Peak HI</strong><br>" +
      '<span style="color:#0ea5e9;">●</span> &lt;73°F &nbsp;' +
      '<span style="color:#facc15;">●</span> 73–77°F &nbsp;' +
      '<span style="color:#f97316;">●</span> 77–81°F &nbsp;' +
      '<span style="color:#dc2626;">●</span> ≥81°F';
    return div;
  };
  legend.addTo(hubMapInstance);
}

document.getElementById("exportCsvBtn").addEventListener("click", () => {
  const reg = primarySel.value;
  const rows = filteredDaily(reg);
  const header = ["public_region_label", "date_hst", "temp_avg_f", "hi_avg_f", "hi_max_f", "wet_bulb_avg_f"];
  const lines = [header.join(",")].concat(
    rows.map(r => header.map(h => r[h] ?? "").join(","))
  );
  const blob = new Blob([lines.join("\\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${reg.replace(/[^a-z0-9]+/gi, "_")}_${startDate.value}_${endDate.value}.csv`;
  a.click();
  URL.revokeObjectURL(url);
});

document.getElementById("copyUrlBtn").addEventListener("click", () => {
  navigator.clipboard?.writeText(window.location.href);
});

[primarySel, overlaySel, metricSel, modeSel, startDate, endDate].forEach(el => {
  el.addEventListener("change", () => render(primarySel.value));
});

if (regions.length) primarySel.value = regions[0];
if (window.location.hash.length > 1) {
  const h = new URLSearchParams(window.location.hash.slice(1));
  if (h.get("primary") && regions.includes(h.get("primary"))) primarySel.value = h.get("primary");
  if (h.get("overlay")) overlaySel.value = h.get("overlay");
  if (h.get("metric")) metricSel.value = h.get("metric");
  if (h.get("mode")) modeSel.value = h.get("mode");
  if (h.get("start")) startDate.value = h.get("start");
  if (h.get("end")) endDate.value = h.get("end");
}

initMap();
render(primarySel.value);
</script>
</body>
</html>
"""

    @staticmethod
    def _load_carto_key(web_dir: Path) -> str:
        """Reads CARTO_BASEMAP_KEY from env or gitignored .env files.

        Args:
            web_dir: Output web directory used to locate the repository root.

        Returns:
            Resolved CARTO API key string, or empty string if unset.
        """
        env_key = os.getenv("CARTO_BASEMAP_KEY", "").strip()
        if env_key:
            return env_key

        root_dir = web_dir.resolve().parent.parent
        for env_path in (
            root_dir / "00_Config" / ".env",
            root_dir / "config" / ".env",
            root_dir / ".env",
        ):
            if not env_path.exists():
                continue
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "CARTO_BASEMAP_KEY":
                    val = v.strip().strip("'").strip('"')
                    if val:
                        return val
        return ""

    @classmethod
    def generate(
        cls,
        hourly_df: pd.DataFrame,
        daily_df: pd.DataFrame,
        overlap_summary: pd.DataFrame,
        web_dir: Path,
        sites_geojson_path: Optional[Path] = None,
        carto_api_key: Optional[str] = None,
    ) -> Path:
        """Renders interactive HTML explorer to 04_Outputs/web/index.html.

        Args:
            hourly_df: Master hourly DataFrame across active sites.
            daily_df: Master daily summary DataFrame across active sites.
            overlap_summary: Simultaneous overlap benchmark DataFrame.
            web_dir: Destination directory for static web outputs.
            sites_geojson_path: Optional path to privacy-safe site GeoJSON.
            carto_api_key: Optional CARTO basemap API key override.

        Returns:
            Path to the compiled `index.html` file.
        """
        resolved_key: str = (
            carto_api_key
            if carto_api_key is not None
            else cls._load_carto_key(web_dir)
        )

        diurnal_df = (
            hourly_df.groupby(
                ["public_region_label", "hour_of_day"], as_index=False
            )["heat_index_f"]
            .mean()
            .round(2)
        )
        public_daily = daily_df[
            [
                "public_region_label",
                "date_hst",
                "temp_avg_f",
                "hi_avg_f",
                "hi_max_f",
                "wet_bulb_avg_f",
            ]
        ].copy()

        resolved_geojson = sites_geojson_path
        if resolved_geojson is None:
            fallback_geojson = (
                web_dir.parent / "geojson" / "island_sites_public_2026.geojson"
            )
            if fallback_geojson.exists():
                resolved_geojson = fallback_geojson

        sites_records: list[dict[str, object]] = []
        if resolved_geojson is not None and resolved_geojson.exists():
            geo = json.loads(resolved_geojson.read_text(encoding="utf-8"))
            for feat in geo.get("features", []):
                geom = feat.get("geometry") or {}
                coords = geom.get("coordinates") or []
                props = feat.get("properties") or {}
                if len(coords) >= 2:
                    sites_records.append(
                        {
                            "lon": coords[0],
                            "lat": coords[1],
                            "public_region_label": props.get(
                                "public_region_label"
                            ),
                        }
                    )

        env = jinja2.Environment(autoescape=False)
        tmpl = env.from_string(cls.WEB_TEMPLATE)
        html_out = tmpl.render(
            overlap_days=(
                int(overlap_summary["overlap_days"].iloc[0])
                if not overlap_summary.empty
                else 0
            ),
            summary_json=overlap_summary.to_json(orient="records"),
            daily_json=public_daily.to_json(orient="records"),
            diurnal_json=diurnal_df.to_json(orient="records"),
            sites_json=json.dumps(sites_records),
            carto_key_json=json.dumps(resolved_key),
        )
        index_path = web_dir / "index.html"
        index_path.write_text(html_out, encoding="utf-8")
        LOGGER.info("Compiled interactive web explorer -> %s", index_path)
        return index_path


class StaffGuideGenerator:
    """Generates the OSCER Staff & Hub Coordinator Scorecard Reference Sheet."""

    GUIDE_MD: str = """# OSCER 2026 Outdoor Heat Scorecard — Staff & Coordinator Reference Guide

Use this quick-reference sheet when walking hosts, residents, or Resilience Hub coordinators through their **2-Page Executive Heat Scorecard**.

## 1. Page 1 KPI Cards ("The Big Numbers")
* **Peak Air Temp (Dry-Bulb Temperature, °F):** Highest shaded air temperature inside the white RS3-B solar radiation shield after stripping transit/indoor staging logs.
* **Peak Heat Index (°F) & Humidity Boost:** NWS / Steadman apparent temperature combining air temp + relative humidity. "Humidity boost" is the largest gap (`HI - Air Temp`).
* **Caution (>= 80°F HI) & Extreme Caution (>= 90°F HI):** Total cumulative hours spent in NWS heat-stress zones (`1` log = `0.25 hr`). Danger begins at `>= 103°F` HI.

## 2. Page 1 Chart: Nighttime Cooling Deficit Curve (Noon -> Midnight -> 11 AM)
* **Site Mean Heat Index (Solid Red Line):** Season-long average "feels-like" temperature at each hour of the day.
* **Site Dry-Bulb Temp (Dashed Blue Line):** Season-long average air-only temperature at each hour. The vertical gap between blue and red shows extra heat stress added by humidity.
* **Site IQR / 25th–75th Percentile (Teal Shaded Band):** Middle 50% of all monitored days at each hour (filters out freak storms or single-day spikes).
* **Island Cohort Median HI (Dash-Dot Charcoal Line):** Exact 50th-percentile (middle) Heat Index across all monitored Hawaiʻi Island sites at that hour (`50%` of sites warmer, `50%` cooler). Using the median prevents extreme high/low elevation sites from skewing the island baseline.
* **Sleep Comfort Reference (75°F) & 6 PM–3 AM Drop:** Nocturnal sleep recovery threshold (`75°F` HI) paired with post-sunset Heat Index drop.

## 3. Page 2 Chart & Altitude-Corrected Psychrometrics
* **Anonymized Bar vs. Peak Dot:** Horizontal bar = full-season **mean** Heat Index; dark red dot = single highest 15-minute **peak** Heat Index spike.
* **Overnight Stifling-Heat Frequency:** Percentage of sleeping hours (`10:00 PM – 6:00 AM` HST) at or above `75°F` HI.
* **Barometric Pressure (hPa) & Thermodynamic Wet-Bulb (°F / °C):** Air pressure drops with elevation (`~1012 hPa` coastal vs. `~919 hPa` at `2,670 ft` in Waimea). Thermodynamic Wet-Bulb measures the lowest temperature sweating skin can reach via evaporation at that exact site pressure.
* **Water Vapor Mixing Ratio (g/kg):** Actual grams of water vapor per kg of dry air. Unlike Relative Humidity (`%`)—which rises at night simply because air cools down—Mixing Ratio measures true physical moisture mass (`~14.4 g/kg` drier vs. `~17.4 g/kg` heavy tropical moisture).
"""

    STAFF_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  @page { size: letter portrait; margin: 0.42in 0.48in; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", Arial, sans-serif; color: #1e293b;
    font-size: 9.1pt; line-height: 1.4; -webkit-print-color-adjust: exact;
  }
  .page-break { page-break-before: always; break-before: page; }
  .hdr {
    border-bottom: 3px solid #0f766e; padding-bottom: 7px; margin-bottom: 11px;
    display: flex; justify-content: space-between; align-items: flex-end;
  }
  .eyebrow { font-size: 7.5pt; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #0f766e; }
  h1 { font-size: 15.5pt; color: #0f172a; margin-top: 2px; }
  h2 {
    font-size: 10.6pt; color: #0f172a; background: #f0fdfa;
    border-left: 4px solid #0f766e; padding: 4px 8px; margin: 9px 0 6px 0;
  }
  .term-grid { width: 100%; border-collapse: collapse; margin-bottom: 8px; font-size: 8.5pt; }
  .term-grid th { background: #0f172a; color: #fff; text-align: left; padding: 5px 8px; }
  .term-grid td { padding: 5.5px 8px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }
  .term-grid tr:nth-child(even) td { background: #f8fafc; }
  .term { font-weight: 700; color: #0f172a; width: 26%; }
  .plain { width: 39%; }
  .talk { width: 35%; color: #0f766e; }
  .tip-box {
    background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid #d97706;
    border-radius: 4px; padding: 7px 10px; font-size: 8.4pt; margin-top: 6px;
  }
  .ftr { margin-top: 10px; font-size: 7.4pt; color: #64748b; border-top: 1px solid #cbd5e1; padding-top: 4px; }
</style>
</head>
<body>
<div class="hdr">
  <div>
    <div class="eyebrow">County of Hawaiʻi • OSCER Internal Staff & Hub Coordinator Cheat Sheet</div>
    <h1>How to Read & Explain the 2-Page Host Heat Scorecard</h1>
  </div>
  <div style="font-size:8pt;color:#475569;text-align:right;">2026 Outdoor Heat Assessment</div>
</div>

<h2>Page 1: Top KPI Cards (“The Big Numbers”)</h2>
<table class="term-grid">
  <thead>
    <tr><th>Scorecard Term</th><th>What It Measures</th><th>Plain-Language Talking Point for Hosts</th></tr>
  </thead>
  <tbody>
    <tr>
      <td class="term">Peak Air Temp (°F)<br><span style="font-weight:400;color:#64748b;">(Dry-Bulb Temp)</span></td>
      <td class="plain">Actual shaded air temperature logged inside the white RS3-B solar radiation shield (transit & indoor rows removed).</td>
      <td class="talk">“This is what a standard shaded outdoor thermometer hit at your home—without direct sun baking the sensor.”</td>
    </tr>
    <tr>
      <td class="term">Peak Heat Index (°F) & Humidity Boost</td>
      <td class="plain">NWS / Steadman apparent temperature combining air temp + relative humidity. “Humidity boost” is the largest gap (HI minus Air Temp).</td>
      <td class="talk">“Because humid air blocks sweat from evaporating, a 92°F day in Puna can feel like 113°F+ to your body.”</td>
    </tr>
    <tr>
      <td class="term">Caution (≥80°F HI) & Extreme (≥90°F HI)</td>
      <td class="plain">Total cumulative hours spent in NWS heat-stress zones (each 15-min log = 0.25 hr). Danger begins at ≥103°F HI.</td>
      <td class="talk">“This counts persistence, not just a 15-minute spike—showing how many hours yard work or kūpuna comfort required cooling.”</td>
    </tr>
  </tbody>
</table>

<h2>Page 1 Chart: Nighttime Cooling Deficit Curve (Noon → Midnight → 11 AM)</h2>
<table class="term-grid">
  <thead>
    <tr><th>Chart Line / Metric</th><th>Technical Definition</th><th>How to Explain It to a Resident</th></tr>
  </thead>
  <tbody>
    <tr>
      <td class="term">Site Mean Heat Index<br><span style="font-weight:400;color:#dc2626;">(Solid Red Line)</span></td>
      <td class="plain">Season-long average “feels-like” Heat Index at each hour of the day for this specific site.</td>
      <td class="talk">“Follow the red curve into the gray shaded night box to see how fast your yard actually cools off after sunset.”</td>
    </tr>
    <tr>
      <td class="term">Site Dry-Bulb Temp<br><span style="font-weight:400;color:#0284c7;">(Dashed Blue Line)</span></td>
      <td class="plain">Season-long average air-only temperature at each hour of the day.</td>
      <td class="talk">“The gap between the blue dashed line and red solid line shows exactly how much extra mugginess humidity adds.”</td>
    </tr>
    <tr>
      <td class="term">Site IQR (25th–75th pct)<br><span style="font-weight:400;color:#0f766e;">(Teal Shaded Band)</span></td>
      <td class="plain">Interquartile Range: the middle 50% of all monitored days at each hour (cuts out one-off freak storms or heat waves).</td>
      <td class="talk">“Half of all days sat inside this shaded band—the top edge is a typical warm week; the bottom edge is a breezy/rainy day.”</td>
    </tr>
    <tr>
      <td class="term">Island Cohort Median HI<br><span style="font-weight:400;color:#475569;">(Dash-Dot Charcoal Line)</span></td>
      <td class="plain">The exact 50th-percentile (middle) Heat Index across all monitored Hawaiʻi Island sites at that hour of the day.</td>
      <td class="talk">“This is the island middle line—half of our monitored sites were hotter, half were cooler. Above it at night means above-average heat retention.”</td>
    </tr>
    <tr>
      <td class="term">Sleep Comfort Ref (75°F) & 6 PM–3 AM Drop</td>
      <td class="plain">Reference threshold (75°F HI) above which humid tropical air disrupts sleep recovery, paired with evening cooling drop.</td>
      <td class="talk">“If your red line stays above 75°F past midnight—or RH stays >88%—opening windows alone won't cool bedrooms; use fans/dehumidifiers.”</td>
    </tr>
  </tbody>
</table>

<div class="tip-box">
  <strong>Why “Median” Instead of “Average” for the Island Cohort?</strong>
  Hawaiʻi Island spans from 2,670 ft in cool Waimea to sea-level Kona and Puna. A simple arithmetic average gets pulled around by extreme high/low elevation sites; the <strong>Cohort Median</strong> guarantees an honest 50/50 middle benchmark.
</div>

<div class="ftr">Page 1 of 2 • OSCER Staff Reference Sheet • 2026 Outdoor Heat Monitoring Program</div>

<div class="page-break"></div>

<div class="hdr">
  <div>
    <div class="eyebrow">Page 2 Reference • Island Comparison & Altitude Psychrometrics</div>
    <h1>Explaining Anonymized Rankings, Wet-Bulb, & Mixing Ratio</h1>
  </div>
  <div style="font-size:8pt;color:#475569;text-align:right;">OSCER Staff Cheat Sheet</div>
</div>

<h2>Page 2 Visuals & Psychrometric Terms</h2>
<table class="term-grid">
  <thead>
    <tr><th>Page 2 Element</th><th>What It Means Technically</th><th>How to Explain It Clearly</th></tr>
  </thead>
  <tbody>
    <tr>
      <td class="term">Anonymized Bar vs. Peak Dot (Left Chart)</td>
      <td class="plain">Horizontal bar = full-season <strong>mean</strong> Heat Index. Dark red dot = single highest 15-minute <strong>peak</strong> Heat Index spike.</td>
      <td class="talk">“Kona sites have the highest everyday average bars, while humid windward/coastal sites (like Lower Puna or Pāhoa) can throw the highest peak dots when sun hits saturated air.”</td>
    </tr>
    <tr>
      <td class="term">Overnight Stifling-Heat Frequency (Right Chart)</td>
      <td class="plain">Percentage of late-night sleeping hours (10:00 PM – 6:00 AM HST) with Heat Index ≥ 75°F.</td>
      <td class="talk">“Shows how often nights stayed warm and muggy—from 0% up in Waimea/upper Hilo to 50%–81% along low-elevation Kona and Lower Puna.”</td>
    </tr>
    <tr>
      <td class="term">Barometric Pressure (hPa)</td>
      <td class="plain">Atmospheric air pressure computed from site elevation: 1013.25 hPa at sea level vs. ~919 hPa at 2,670 ft in Waimea.</td>
      <td class="talk">“Thinner air higher up the mountain changes how moisture evaporates. Unlike generic reports that assume everyone lives at sea level, we corrected for your exact elevation.”</td>
    </tr>
    <tr>
      <td class="term">Thermodynamic Wet-Bulb Temp (°F / °C)</td>
      <td class="plain">The lowest temperature a wet surface (like sweating skin) can cool down to via evaporation at local pressure, Temp, and RH.</td>
      <td class="talk">“Heat Index measures how muggy it feels; Wet-Bulb measures how well sweat can physically cool you. Once Wet-Bulb climbs into the mid-80s°F, your body struggles to shed heat.”</td>
    </tr>
    <tr>
      <td class="term">Water Vapor Mixing Ratio (g/kg)</td>
      <td class="plain">Grams of actual water vapor per kilogram of dry air (altitude-pressure corrected). Independent of daily temperature swings.</td>
      <td class="talk">“Relative Humidity (%) is tricky—93% RH at 62°F in Waimea feels cool and crisp, while 74% RH at 86°F in Kona feels heavy. Mixing Ratio measures the actual weight of water in the air (~14.5 g/kg drier vs. ~17.4 g/kg heavy tropical moisture).”</td>
    </tr>
  </tbody>
</table>

<h2>Quick Staff FAQ for Community & Host Conversations</h2>
<table class="term-grid">
  <thead>
    <tr><th>Common Host Question</th><th colspan="2">Recommended OSCER Staff Answer</th></tr>
  </thead>
  <tbody>
    <tr>
      <td class="term">“Can my neighbors see my address on their scorecard?”</td>
      <td colspan="2" class="plain"><strong>No.</strong> Exact GPS coordinates are used strictly inside OSCER's internal Phase 2 weather-station pairing and are stripped from all host CSVs, public maps, and comparison charts. Other sites only see broad regional labels like <em>“Site 03 (Pahoa)”</em>.</td>
    </tr>
    <tr>
      <td class="term">“Why does my active start/end time differ by an hour from when Dylan visited?”</td>
      <td colspan="2" class="plain">We automatically trim vehicle transit time plus a <strong>60-minute thermal settling buffer</strong> after mounting (and 30 minutes before pickup) so heat trapped inside the plastic radiation shield from the truck never inflates your home's numbers.</td>
    </tr>
    <tr>
      <td class="term">“Why did Waimea have 93% RH at 3 AM if it's not stifling?”</td>
      <td colspan="2" class="plain">Cool air holds much less moisture than warm air, so nighttime air at 2,670 ft hits ~93% saturation at just 64°F. Because the temperature is cool (0% of nights ≥75°F HI), high RH causes dampness/condensation rather than heat stress—which is why we pair fan airflow advice with temperature thresholds.</td>
    </tr>
  </tbody>
</table>

<div class="ftr">Page 2 of 2 • County of Hawaiʻi Office of Sustainability, Climate, Equity, and Resilience (OSCER)</div>
</body>
</html>
"""

    @classmethod
    def render_guide(cls, outputs_dir: Path) -> tuple[Path, Optional[Path]]:
        """Writes Markdown staff guide and renders 2-page PDF via Chrome/Edge."""
        md_path = outputs_dir / "OSCER_2026_Scorecard_Staff_Guide.md"
        md_path.write_text(cls.GUIDE_MD, encoding="utf-8")

        pdf_path = outputs_dir / "OSCER_2026_Scorecard_Staff_Guide.pdf"
        browser = cls._discover_browser()
        if browser is not None:
            try:
                with tempfile.TemporaryDirectory(prefix="oscer_guide_") as tdir:
                    tpath = Path(tdir)
                    html_file = tpath / "guide.html"
                    temp_pdf = tpath / "guide.pdf"
                    prof_dir = tpath / "prof"
                    prof_dir.mkdir(parents=True, exist_ok=True)
                    html_file.write_text(cls.STAFF_HTML, encoding="utf-8")
                    cmd = [
                        str(browser),
                        "--headless=new",
                        "--disable-gpu",
                        "--no-sandbox",
                        "--disable-extensions",
                        "--no-first-run",
                        "--no-pdf-header-footer",
                        "--print-to-pdf-no-header",
                        f"--user-data-dir={prof_dir}",
                        f"--print-to-pdf={temp_pdf}",
                        html_file.resolve().as_uri(),
                    ]
                    subprocess.run(
                        cmd,
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=45,
                    )
                    if temp_pdf.exists() and temp_pdf.stat().st_size > 1024:
                        shutil.copy2(temp_pdf, pdf_path)
                        LOGGER.info(
                            "Rendered 2-page Staff Reference Guide PDF -> %s",
                            pdf_path.name,
                        )
                        return md_path, pdf_path
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning(
                    "Browser PDF render skipped for staff guide: %s", exc
                )
        return md_path, None

    @staticmethod
    def _discover_browser() -> Optional[Path]:
        """Finds Chrome or Edge executable for headless PDF generation."""
        prog = os.environ.get("ProgramFiles", r"C:\Program Files")
        prog_x86 = os.environ.get(
            "ProgramFiles(x86)", r"C:\Program Files (x86)"
        )
        local = os.environ.get("LOCALAPPDATA", "")
        cands = [
            Path(prog) / "Google/Chrome/Application/chrome.exe",
            Path(prog_x86) / "Google/Chrome/Application/chrome.exe",
            Path(prog_x86) / "Microsoft/Edge/Application/msedge.exe",
            Path(prog) / "Microsoft/Edge/Application/msedge.exe",
        ]
        if local:
            cands.extend(
                [
                    Path(local) / "Google/Chrome/Application/chrome.exe",
                    Path(local) / "Microsoft/Edge/Application/msedge.exe",
                ]
            )
        for name in ("google-chrome", "msedge", "chromium", "chromium-browser"):
            found = shutil.which(name)
            if found:
                cands.append(Path(found))
        for cand in cands:
            if cand.exists() and cand.is_file():
                return cand
        return None


def run_phase1_synthesis(workspace: ProjectWorkspace) -> dict[str, object]:
    """Executes Stage 3 island synthesis, diagnostics, web explorer, & staff guide."""
    aggregator = IslandSynthesisAggregator(workspace)
    master_15m = aggregator.load_all_enriched_packets()
    hourly_df, daily_df, overlap_df = aggregator.build_hourly_and_daily_tables(
        master_15m
    )
    geojson_path = aggregator.export_privacy_safe_geojson(overlap_df)

    vif_df, mi_df = ProxyAndSynthesisVisualizer.run_mi_and_vif_diagnostics(
        hourly_df=hourly_df,
        figures_dir=workspace.figures_dir,
        processed_dir=workspace.processed_dir,
    )
    ProxyAndSynthesisVisualizer.plot_island_regimes(
        hourly_df=hourly_df,
        overlap_summary=overlap_df,
        figures_dir=workspace.figures_dir,
    )
    web_path = StaticWebExplorerGenerator.generate(
        hourly_df=hourly_df,
        daily_df=daily_df,
        overlap_summary=overlap_df,
        web_dir=workspace.web_dir,
        sites_geojson_path=geojson_path,
    )
    guide_md, guide_pdf = StaffGuideGenerator.render_guide(
        workspace.outputs_dir
    )

    return {
        "overlap_summary": overlap_df,
        "vif_diagnostics": vif_df,
        "mi_diagnostics": mi_df,
        "geojson_path": geojson_path,
        "web_path": web_path,
        "guide_md": guide_md,
        "guide_pdf": guide_pdf,
    }


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for Phase 1 Stage 3 Island Synthesis."""
    parser = argparse.ArgumentParser(
        description="Phase 1 Stage 3: Island Synthesis, MI/VIF, Web Explorer, & Staff Guide."
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--clean-dir", type=Path, default=None)
    args, _ = parser.parse_known_args(argv)

    workspace = ProjectWorkspace.resolve(
        anchor_file=Path(__file__),
        manifest_override=args.manifest,
        clean_dir_override=args.clean_dir,
    )
    results = run_phase1_synthesis(workspace)

    ov_df = results["overlap_summary"]
    ov_days = (
        int(ov_df["overlap_days"].iloc[0])
        if "overlap_days" in ov_df.columns and not ov_df.empty
        else 0
    )
    ov_banner = (
        f"{ov_days}-DAY SIMULTANEOUS OVERLAP BENCHMARK"
        if ov_days > 0
        else "SIMULTANEOUS OVERLAP BENCHMARK"
    )
    print(f"\n=== {ov_banner} ===")
    print(results["overlap_summary"].to_string(index=False))
    print("\n=== VIF MULTICOLLINEARITY AUDIT ===")
    print(results["vif_diagnostics"].to_string(index=False))
    print("\n=== MUTUAL INFORMATION (GEOGRAPHIC PROXY SCORES) ===")
    print(
        results["mi_diagnostics"]
        .sort_values("mutual_information_nats", ascending=False)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()