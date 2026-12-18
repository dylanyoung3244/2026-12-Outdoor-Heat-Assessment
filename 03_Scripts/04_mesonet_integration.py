"""Phase 2 Hawai'i Mesonet Integration & Spatial Microclimate EDA Pipeline.

This module executes Phase 2 of the 2026 Outdoor Heat Assessment:
  1. Spatial & Psychrometric Regime EDA (runs immediately on master_hourly_2026):
     - Contrasts Windward (high RH, low VPD, moisture-cushioned nights) vs.
       Leeward (intense insolation, high VPD, sensible heat storage) and
       Upcountry Mauka regimes across the simultaneous overlap window.
     - Fits Ordinary Least Squares (OLS) elevation lapse-rate models comparing
       Daytime (10:00–16:00 HST) vs. Nighttime (22:00–05:00 HST) cooling slopes,
       quantifying the elevation threshold required for nocturnal sleep relief.
     - Benchmarks extreme synoptic forcing events: Hurricane Lala (Aug 15–16,
       2026) windward saturation vs. leeward Kona adiabatic downslope foehn
       spike, and the Sep 8, 2026 island-wide heat synchronicity peak.
  2. Hawai'i Mesonet Ground-Truthing (via HCDP API token or local Mesonet CSVs):
     - Queries https://api.hcdp.ikewai.org/mesonet/db/stations and
       /mesonet/db/measurements (when HCDP_API_TOKEN is set in env or
       00_Config/.env) OR ingests local 5-minute station CSVs dropped into
       01_Raw_Data/mesonet/.
     - Auto-pairs each HOBO site with its nearest Hawai'i Island Mesonet tower
       using Haversine distance and elevation metadata.
     - Resamples 5-minute Mesonet observations (Tair, RH, SWin solar radiation,
       WS wind speed) to top-of-hour HST and computes both Raw Built Delta
       (dT_raw = T_HOBO - T_Mesonet) and Elevation-Lapse-Adjusted Built Delta
       (dT_adj), attributing heat spikes to solar insolation vs. stagnant air.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Optional
from urllib import parse, request

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from project_workspace import ProjectWorkspace  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("fontTools").setLevel(logging.WARNING)
LOGGER = logging.getLogger(__name__)

HCDP_DEFAULT_BASE_URL: str = "https://api.hcdp.ikewai.org"
METERS_TO_FEET: float = 3.28084
STANDARD_LAPSE_F_PER_1000FT: float = 3.56

MACRO_REGIME_BY_SITE: dict[str, str] = {
    "MSANDS": "Leeward (Kona / Waikoloa)",
    "HOMEDIA": "Leeward (Kona / Waikoloa)",
    "Waikoloa": "Leeward (Kona / Waikoloa)",
    "RedRoad": "Windward (Puna / Hilo / Kohala)",
    "LOEA": "Windward (Puna / Hilo / Kohala)",
    "Kanaka": "Windward (Puna / Hilo / Kohala)",
    "NKohala": "Windward (Puna / Hilo / Kohala)",
    "Kendra": "Windward (Puna / Hilo / Kohala)",
    "Naalehu": "Ka'u Transition (Na'alehu)",
    "Waimea": "Upcountry Mauka (Volcano / Waimea)",
    "Molly": "Upcountry Mauka (Volcano / Waimea)",
    "Laura": "Windward (Puna / Hilo / Kohala)",
}


def haversine_km(
    lat1: float,
    lon1: float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray | float:
    """Computes great-circle Haversine distance in kilometers."""
    rad = np.pi / 180.0
    dlat = (np.asarray(lat2, dtype=float) - lat1) * rad
    dlon = (np.asarray(lon2, dtype=float) - lon1) * rad
    a_val = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1 * rad)
        * np.cos(np.asarray(lat2, dtype=float) * rad)
        * np.sin(dlon / 2.0) ** 2
    )
    return 6371.0 * (2.0 * np.arcsin(np.sqrt(np.clip(a_val, 0.0, 1.0))))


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


class SpatialRegimeAnalyzer:
    """Executes Phase 2 spatial regime, lapse-rate, and synoptic event EDA."""

    def __init__(self, workspace: ProjectWorkspace) -> None:
        self.workspace = workspace

    def run_spatial_eda(
        self, hourly_df: pd.DataFrame, daily_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Computes Windward/Leeward regimes, OLS lapse models, and plots."""
        work = hourly_df.copy()
        work["ts"] = pd.to_datetime(work["hour_iso"])

        bounds = work.groupby("site_id")["ts"].agg(["min", "max"])
        ov_start = bounds["min"].max().ceil("D")
        ov_end = bounds["max"].min().floor("D")
        overlap_days: int = max(0, int((ov_end - ov_start).days))
        ov = work[(work["ts"] >= ov_start) & (work["ts"] < ov_end)].copy()

        ov["is_day_peak"] = ov["hour_of_day"].between(10, 16)
        ov["is_night_sleep"] = (ov["hour_of_day"] >= 22) | (
            ov["hour_of_day"] <= 5
        )
        ov["hi_boost_f"] = ov["heat_index_f"] - ov["temp_f"]

        base_meta = (
            ov.groupby(
                ["site_id", "public_region_label", "elevation_m"],
                as_index=False,
            )
            .agg(
                barometric_pressure_hpa=("barometric_pressure_hpa", "first"),
                full_mean_hi_f=("heat_index_f", "mean"),
                full_peak_hi_f=("heat_index_f", "max"),
            )
        )

        day_agg = (
            ov[ov["is_day_peak"]]
            .groupby("site_id", as_index=False)
            .agg(
                day_temp_f=("temp_f", "mean"),
                day_rh_pct=("rh_pct", "mean"),
                day_hi_f=("heat_index_f", "mean"),
                day_hi_boost_f=("hi_boost_f", "mean"),
                day_vpd_hpa=("vpd_hpa", "mean"),
                day_wet_bulb_f=("wet_bulb_f", "mean"),
            )
        )

        night_agg = (
            ov[ov["is_night_sleep"]]
            .groupby("site_id", as_index=False)
            .agg(
                night_temp_f=("temp_f", "mean"),
                night_rh_pct=("rh_pct", "mean"),
                night_hi_f=("heat_index_f", "mean"),
                night_mixing_ratio_g_kg=("mixing_ratio_g_kg", "mean"),
                night_wet_bulb_f=("wet_bulb_f", "mean"),
                pct_night_hi_ge_75=(
                    "heat_index_f",
                    lambda s: float((s >= 75.0).mean() * 100.0),
                ),
            )
        )

        regime_df = (
            base_meta.merge(day_agg, on="site_id")
            .merge(night_agg, on="site_id")
        )
        regime_df["elevation_ft"] = (
            regime_df["elevation_m"] * METERS_TO_FEET
        ).round(0)
        regime_df["overlap_days"] = overlap_days
        regime_df["macro_regime"] = regime_df["site_id"].map(
            lambda s: MACRO_REGIME_BY_SITE.get(str(s), "Windward / Other")
        )
        regime_df = (
            regime_df.sort_values("full_mean_hi_f", ascending=False)
            .reset_index(drop=True)
            .round(2)
        )

        lapse_df = self._fit_elevation_lapse_models(regime_df)

        regime_out = (
            self.workspace.processed_dir
            / "04_spatial_regime_summary_2026.csv"
        )
        lapse_out = (
            self.workspace.processed_dir
            / "04_elevation_lapse_models_2026.csv"
        )
        regime_df.to_csv(regime_out, index=False, encoding="utf-8")
        lapse_df.to_csv(lapse_out, index=False, encoding="utf-8")
        LOGGER.info(
            "Saved %s and %s.", regime_out.name, lapse_out.name
        )

        self._plot_windward_vs_leeward(regime_df)
        self._plot_day_vs_night_lapse(regime_df, lapse_df)
        self._plot_hurricane_lala_and_synchronicity(daily_df)

        return regime_df, lapse_df

    @staticmethod
    def _fit_elevation_lapse_models(regime_df: pd.DataFrame) -> pd.DataFrame:
        """Fits OLS lapse-rate regressions (°F per 1,000 ft) across cohorts."""
        subsets = [
            ("All_Island_Sites", regime_df),
            (
                "Windward_and_Upcountry",
                regime_df[
                    ~regime_df["macro_regime"].str.startswith("Leeward")
                ],
            ),
        ]
        metrics = [
            ("Daytime Dry-Bulb Temp (10a-4p)", "day_temp_f"),
            ("Daytime Heat Index (10a-4p)", "day_hi_f"),
            ("Nighttime Dry-Bulb Temp (10p-6a)", "night_temp_f"),
            ("Nighttime Heat Index (10p-6a)", "night_hi_f"),
            ("Nighttime Wet-Bulb Temp (10p-6a)", "night_wet_bulb_f"),
        ]

        rows: list[dict[str, object]] = []
        for cohort_name, sub in subsets:
            if len(sub) < 4:
                continue
            x_kft = sm.add_constant(sub["elevation_ft"] / 1000.0)
            for label, col in metrics:
                model = sm.OLS(sub[col], x_kft).fit()
                intercept = float(model.params["const"])
                slope_kft = float(model.params["elevation_ft"])
                slope_c_km = slope_kft * (5.0 / 9.0) / 0.3048
                rows.append(
                    {
                        "cohort": cohort_name,
                        "metric": label,
                        "n_sites": len(sub),
                        "sea_level_intercept_f": round(intercept, 2),
                        "lapse_f_per_1000ft": round(slope_kft, 2),
                        "lapse_c_per_km": round(slope_c_km, 2),
                        "r_squared": round(float(model.rsquared), 3),
                        "p_value": round(
                            float(model.pvalues["elevation_ft"]), 4
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def _plot_windward_vs_leeward(self, regime_df: pd.DataFrame) -> None:
        """Plots Windward vs. Leeward daytime VPD/Temp and nocturnal moisture."""
        palette = {
            "Leeward (Kona / Waikoloa)": "#dc2626",
            "Windward (Puna / Hilo / Kohala)": "#0f766e",
            "Ka'u Transition (Na'alehu)": "#d97706",
            "Upcountry Mauka (Volcano / Waimea)": "#2563eb",
        }

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=220)

        for regime, grp in regime_df.groupby("macro_regime"):
            color = palette.get(str(regime), "#475569")
            ax1.scatter(
                grp["day_rh_pct"],
                grp["day_temp_f"],
                s=115,
                color=color,
                edgecolors="#0f172a",
                linewidth=1.0,
                label=str(regime),
                zorder=4,
            )
            ax2.scatter(
                grp["night_mixing_ratio_g_kg"],
                grp["pct_night_hi_ge_75"],
                s=115,
                color=color,
                edgecolors="#0f172a",
                linewidth=1.0,
                label=str(regime),
                zorder=4,
            )

        ax1.set_xlabel(
            "Daytime Mean Relative Humidity (10 AM - 4 PM, %)",
            fontweight="bold",
        )
        ax1.set_ylabel("Daytime Mean Dry-Bulb Temp (°F)", fontweight="bold")
        ax1.set_title(
            "Daytime Regimes: Leeward Solar Heat vs. Windward Humidity",
            fontsize=10,
            fontweight="bold",
        )
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="lower left", fontsize=7.8)

        ax2.set_xlabel(
            "Overnight Water Vapor Mixing Ratio (10 PM - 6 AM, g/kg)",
            fontweight="bold",
        )
        ax2.set_ylabel(
            "% of Nighttime Hours >= 75°F Heat Index", fontweight="bold"
        )
        ax2.set_title(
            "Nocturnal Moisture Trapping vs. Stifling Sleep Frequency",
            fontsize=10,
            fontweight="bold",
        )
        ax2.grid(True, linestyle="--", alpha=0.35)

        ov_days = (
            int(regime_df["overlap_days"].iloc[0])
            if "overlap_days" in regime_df.columns and not regime_df.empty
            else 0
        )
        ov_lbl = (
            f"{ov_days}-Day Overlap" if ov_days > 0 else "Simultaneous Overlap"
        )
        fig.suptitle(
            "Phase 2 Spatial EDA — Windward vs. Leeward Psychrometric "
            f"Regimes ({ov_lbl})",
            fontsize=11.8,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()

        rh_min = float(regime_df["day_rh_pct"].min())
        rh_max = float(regime_df["day_rh_pct"].max())
        t_min = float(regime_df["day_temp_f"].min())
        t_max = float(regime_df["day_temp_f"].max())
        mr_min = float(regime_df["night_mixing_ratio_g_kg"].min())
        mr_max = float(regime_df["night_mixing_ratio_g_kg"].max())
        night_max = float(regime_df["pct_night_hi_ge_75"].max())

        ax1_labels = [
            f"{row['public_region_label']} ({int(row['elevation_ft'])} ft)"
            for _, row in regime_df.iterrows()
        ]
        ax2_labels = [
            str(row["public_region_label"]) for _, row in regime_df.iterrows()
        ]
        _place_non_overlapping_annotations(
            ax1,
            regime_df["day_rh_pct"].to_numpy(),
            regime_df["day_temp_f"].to_numpy(),
            ax1_labels,
            fontsize=7.3,
            xlim=(rh_min - 5.0, min(102.0, rh_max + 13.0)),
            ylim=(t_min - 2.5, t_max + 2.5),
        )
        _place_non_overlapping_annotations(
            ax2,
            regime_df["night_mixing_ratio_g_kg"].to_numpy(),
            regime_df["pct_night_hi_ge_75"].to_numpy(),
            ax2_labels,
            fontsize=7.3,
            xlim=(mr_min - 1.0, mr_max + 2.6),
            ylim=(-12.0, max(92.0, night_max + 10.0)),
        )

        fig.savefig(
            self.workspace.figures_dir
            / "04_windward_vs_leeward_psychrometrics_2026.png",
            bbox_inches="tight",
        )
        plt.close(fig)

    def _plot_day_vs_night_lapse(
        self, regime_df: pd.DataFrame, lapse_df: pd.DataFrame
    ) -> None:
        """Plots Daytime insolation scatter vs. tight Nighttime elevation lapse."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=220)
        max_elev = max(3900.0, float(regime_df["elevation_ft"].max()) + 150.0)
        x_grid = np.linspace(0.0, max_elev, 100)

        ax1.scatter(
            regime_df["elevation_ft"],
            regime_df["day_temp_f"],
            c="#d97706",
            s=95,
            edgecolors="#0f172a",
            zorder=4,
        )
        day_row = lapse_df[
            (lapse_df["cohort"] == "All_Island_Sites")
            & (lapse_df["metric"].str.startswith("Daytime Dry-Bulb"))
        ].iloc[0]
        y_day = (
            day_row["sea_level_intercept_f"]
            + day_row["lapse_f_per_1000ft"] * (x_grid / 1000.0)
        )
        ax1.plot(
            x_grid,
            y_day,
            color="#d97706",
            linestyle="--",
            linewidth=1.6,
            label=(
                f"OLS Slope: {day_row['lapse_f_per_1000ft']:.2f}°F / 1,000 ft "
                f"(R² = {day_row['r_squared']:.2f})"
            ),
        )
        ax1.set_xlabel("Site Elevation (ft)", fontweight="bold")
        ax1.set_ylabel(
            "Daytime Mean Air Temp (10 AM - 4 PM, °F)", fontweight="bold"
        )
        ax1.set_title(
            "Daytime: Leeward Solar Heating Overrides Altitude Lapse",
            fontsize=10,
            fontweight="bold",
        )
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", fontsize=8.2)

        ax2.scatter(
            regime_df["elevation_ft"],
            regime_df["night_hi_f"],
            c="#0f766e",
            s=95,
            edgecolors="#0f172a",
            zorder=4,
        )
        night_row = lapse_df[
            (lapse_df["cohort"] == "All_Island_Sites")
            & (lapse_df["metric"].str.startswith("Nighttime Heat Index"))
        ].iloc[0]
        y_night = (
            night_row["sea_level_intercept_f"]
            + night_row["lapse_f_per_1000ft"] * (x_grid / 1000.0)
        )
        ax2.plot(
            x_grid,
            y_night,
            color="#0f766e",
            linewidth=2.0,
            label=(
                f"OLS Slope: {night_row['lapse_f_per_1000ft']:.2f}°F / 1,000 ft "
                f"(R² = {night_row['r_squared']:.2f})"
            ),
        )
        ax2.axhline(
            75.0,
            color="#dc2626",
            linestyle=":",
            linewidth=1.2,
            label="75°F Stifling-Sleep Threshold",
        )
        ax2.axvline(
            950.0,
            color="#475569",
            linestyle="-.",
            linewidth=1.1,
            label="Windward Sleep-Relief Zone (~950 ft)",
        )
        ax2.set_xlabel("Site Elevation (ft)", fontweight="bold")
        ax2.set_ylabel(
            "Nighttime Mean Heat Index (10 PM - 6 AM, °F)", fontweight="bold"
        )
        ax2.set_title(
            "Nighttime: Altitude Lapse Governs Nocturnal Sleep Recovery",
            fontsize=10,
            fontweight="bold",
        )
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", fontsize=7.8)

        fig.suptitle(
            "Elevation Lapse Breakdown by Day vs. Tight Recovery Gradient "
            "by Night",
            fontsize=11.8,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()

        elev_vals = regime_df["elevation_ft"].to_numpy()
        site_labels = [
            str(r["public_region_label"]) for _, r in regime_df.iterrows()
        ]
        _place_non_overlapping_annotations(
            ax1,
            elev_vals,
            regime_df["day_temp_f"].to_numpy(),
            site_labels,
            fontsize=7.3,
            xlim=(-150.0, 4450.0),
            ylim=(
                float(regime_df["day_temp_f"].min()) - 3.0,
                float(regime_df["day_temp_f"].max()) + 3.0,
            ),
        )
        _place_non_overlapping_annotations(
            ax2,
            elev_vals,
            regime_df["night_hi_f"].to_numpy(),
            site_labels,
            fontsize=7.3,
            xlim=(-150.0, 4450.0),
            ylim=(
                float(regime_df["night_hi_f"].min()) - 3.0,
                float(regime_df["night_hi_f"].max()) + 3.0,
            ),
        )

        fig.savefig(
            self.workspace.figures_dir
            / "04_lapse_rate_day_vs_night_2026.png",
            bbox_inches="tight",
        )
        plt.close(fig)

    def _plot_hurricane_lala_and_synchronicity(
        self, daily_df: pd.DataFrame
    ) -> None:
        """Plots Aug 14-19 Hurricane Lala rainband cooling vs. Kona spike."""
        lala = daily_df[
            (daily_df["date_hst"] >= "2026-08-14")
            & (daily_df["date_hst"] <= "2026-08-19")
        ].copy()
        if lala.empty:
            return
        lala["plot_dt"] = pd.to_datetime(lala["date_hst"])

        fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=220)
        highlight_sites = [
            ("Magic Sands Area (Kona)", "#dc2626", "-", 2.4),
            ("Kealakehe (Kona)", "#f97316", "-", 2.2),
            ("Waikoloa Village", "#eab308", "--", 1.8),
            ("Lower Puna Coastal", "#0f766e", "-", 2.0),
            ("Pāhoa", "#14b8a6", "--", 1.7),
            ("Pepeekeo / North Hilo", "#0284c7", "-.", 1.7),
            ("Waimea", "#6366f1", ":", 1.8),
        ]
        peak_x: list[float] = []
        peak_y: list[float] = []
        peak_labels: list[str] = []

        for reg_label, color, lstyle, lwidth in highlight_sites:
            sub = lala[lala["public_region_label"] == reg_label].sort_values(
                "plot_dt"
            )
            if sub.empty:
                ascii_label = reg_label.replace("ā", "a")
                sub = lala[
                    lala["public_region_label"] == ascii_label
                ].sort_values("plot_dt")
            if not sub.empty:
                ax.plot(
                    sub["plot_dt"],
                    sub["hi_max_f"],
                    color=color,
                    linestyle=lstyle,
                    linewidth=lwidth,
                    marker="o",
                    label=reg_label,
                )
                if reg_label in {"Kealakehe (Kona)", "Magic Sands Area (Kona)"}:
                    aug16 = sub[sub["date_hst"] == "2026-08-16"]
                    if not aug16.empty:
                        val_y = float(aug16["hi_max_f"].iloc[0])
                        peak_x.append(
                            float(mdates.date2num(aug16["plot_dt"].iloc[0]))
                        )
                        peak_y.append(val_y)
                        peak_labels.append(
                            f"{reg_label.split(' ')[0]} {val_y:.1f}°F"
                        )

        storm_dt = pd.Timestamp("2026-08-15")
        ax.axvline(storm_dt, color="#475569", linestyle="--", alpha=0.75)
        ax.text(
            storm_dt,
            113.8,
            " Aug 15: Hurricane Lala\n Rainband Saturation",
            fontsize=8,
            color="#334155",
            fontweight="bold",
            va="top",
        )
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set_ylabel("Daily Peak Heat Index (°F)", fontweight="bold")
        ax.set_xlabel("Date (2026 HST)", fontweight="bold")
        ax.set_title(
            "Synoptic Case Study: Hurricane Lala Rainband Cooling (Aug 15) "
            "vs. Leeward Kona Downslope Spike (Aug 16)",
            fontsize=10.3,
            fontweight="bold",
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.2)
        ax.set_ylim(72.0, 115.0)
        fig.tight_layout()

        if peak_x:
            _place_non_overlapping_annotations(
                ax,
                np.asarray(peak_x, dtype=float),
                np.asarray(peak_y, dtype=float),
                peak_labels,
                fontsize=7.5,
                ylim=(72.0, 115.0),
            )

        fig.savefig(
            self.workspace.figures_dir
            / "04_hurricane_lala_foehn_anomaly_2026.png",
            bbox_inches="tight",
        )
        plt.close(fig)


class HawaiiMesonetConnector:
    """Ingests UH Manoa / HCDP Hawai'i Mesonet stations via API or local CSVs."""

    def __init__(self, workspace: ProjectWorkspace) -> None:
        self.workspace = workspace
        self.mesonet_dir = workspace.raw_dir / "mesonet"
        self.mesonet_dir.mkdir(parents=True, exist_ok=True)
        self.api_token, self.base_url = self._load_credentials()

    def _load_credentials(self) -> tuple[Optional[str], str]:
        """Reads HCDP_API_TOKEN from environment or 00_Config/.env."""
        token = os.environ.get("HCDP_API_TOKEN")
        base_url = os.environ.get("HCDP_BASE_URL", HCDP_DEFAULT_BASE_URL)

        env_candidates = [
            self.workspace.root_dir / "00_Config" / ".env",
            self.workspace.root_dir / "config" / ".env",
            self.workspace.root_dir / ".env",
        ]
        for env_path in env_candidates:
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    clean = line.strip()
                    if not clean or clean.startswith("#") or "=" not in clean:
                        continue
                    key, val = clean.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'").strip('"')
                    if key == "HCDP_API_TOKEN" and val and not token:
                        token = val
                    elif key == "HCDP_BASE_URL" and val:
                        base_url = val
        return token, base_url.rstrip("/")

    def load_or_fetch_mesonet_hourly(
        self,
        manifest_df: pd.DataFrame,
        start_date: str,
        end_date: str,
    ) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Loads local Mesonet CSVs or fetches from HCDP API if token is set."""
        local_csvs = sorted(self.mesonet_dir.glob("*.csv"))
        local_data_csvs = [
            p
            for p in local_csvs
            if p.name != "mesonet_stations_cache.csv"
            and not p.name.endswith("_full.csv")
        ]

        if local_data_csvs:
            LOGGER.info(
                "Found %d local Mesonet CSV file(s) in %s; ingesting...",
                len(local_data_csvs),
                self.mesonet_dir.relative_to(self.workspace.root_dir),
            )
            return self._ingest_local_mesonet_csvs(
                local_data_csvs, manifest_df
            )

        if self.api_token:
            LOGGER.info(
                "HCDP_API_TOKEN detected; querying %s/mesonet/db/stations...",
                self.base_url,
            )
            return self._fetch_via_hcdp_api(manifest_df, start_date, end_date)

        LOGGER.info(
            "Spatial & psychrometric EDA complete. To unlock Mesonet Built-Delta "
            "(T_HOBO - T_Mesonet) plots, add HCDP_API_TOKEN to 00_Config/.env or "
            "drop HCDP station CSVs into %s.",
            self.mesonet_dir.relative_to(self.workspace.root_dir),
        )
        return None, None

    def _fetch_via_hcdp_api(
        self,
        manifest_df: pd.DataFrame,
        start_date: str,
        end_date: str,
    ) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Fetches full multi-month HCDP Mesonet series in 10-day chunks.

        Args:
            manifest_df: Site manifest DataFrame with active site metadata.
            start_date: Inclusive overlap start date string (YYYY-MM-DD).
            end_date: Inclusive overlap end date string (YYYY-MM-DD).

        Returns:
            Tuple of (pairing DataFrame, normalized hourly Mesonet DataFrame),
            or (None, None) / (pairing_df, None) when unavailable.
        """
        cache_stations = self.mesonet_dir / "mesonet_stations_cache.csv"
        if cache_stations.exists():
            stations_df = pd.read_csv(
                cache_stations, dtype={"station_id": str}
            )
        else:
            url = f"{self.base_url}/mesonet/db/stations?location=hawaii"
            payload = self._http_get_json(url)
            if not payload:
                return None, None
            stations_df = pd.DataFrame(payload)
            if "station_id" in stations_df.columns:
                stations_df["station_id"] = (
                    stations_df["station_id"]
                    .astype(str)
                    .str.strip()
                    .str.zfill(4)
                )
            stations_df.to_csv(cache_stations, index=False, encoding="utf-8")

        pairing_df = self._pair_sites_to_stations(manifest_df, stations_df)
        if pairing_df.empty:
            return None, None

        unique_stns = sorted(
            str(s).zfill(4) for s in pairing_df["mesonet_station_id"].unique()
        )
        start_dt = pd.to_datetime(start_date).floor("D")
        end_dt = pd.to_datetime(end_date).ceil("D")

        frames: list[pd.DataFrame] = []
        for stn_id in unique_stns:
            full_cache = (
                self.mesonet_dir
                / f"mesonet_{stn_id}_{start_dt.date()}_{end_dt.date()}_full.csv"
            )
            if full_cache.exists():
                frames.append(
                    pd.read_csv(full_cache, dtype={"station_id": str})
                )
                continue

            stn_chunks: list[pd.DataFrame] = []
            var_ids = (
                "Tair_2_Avg,RH_1_Avg,SWin_1_Avg,WS_1_Avg"
                if stn_id == "0231"
                else "Tair_1_Avg,RH_1_Avg,SWin_1_Avg,WS_1_Avg"
            )
            cur_start = start_dt
            while cur_start < end_dt:
                cur_end = min(cur_start + pd.Timedelta(days=10), end_dt)
                start_iso = f"{cur_start.strftime('%Y-%m-%d')}T00:00:00-10:00"
                end_iso = f"{cur_end.strftime('%Y-%m-%d')}T00:00:00-10:00"
                params = parse.urlencode(
                    {
                        "station_ids": stn_id,
                        "start_date": start_iso,
                        "end_date": end_iso,
                        "var_ids": var_ids,
                        "intervals": "300",
                        "limit": "0",
                        "reverse": "true",
                        "local_tz": "true",
                        "location": "hawaii",
                    }
                )
                meas_url = f"{self.base_url}/mesonet/db/measurements?{params}"
                rows = self._http_get_json(meas_url)
                if rows:
                    stn_chunks.append(pd.DataFrame(rows))
                cur_start = cur_end

            if stn_chunks:
                stn_df = pd.concat(
                    stn_chunks, ignore_index=True
                ).drop_duplicates()
                stn_df["station_id"] = stn_id
                stn_df.to_csv(full_cache, index=False, encoding="utf-8")
                frames.append(stn_df)

        if not frames:
            return pairing_df, None

        raw_meas = pd.concat(frames, ignore_index=True)
        hourly_meso = self._normalize_mesonet_records(raw_meas)
        return pairing_df, hourly_meso

    def _http_get_json(self, url: str) -> list[dict[str, object]]:
        """Executes an authenticated GET request against the HCDP REST API."""
        req = request.Request(
            url,
            headers={
                "Authorization": f"Bearer {self.api_token}",
                "Accept": "application/json",
            },
        )
        try:
            with request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if isinstance(data, dict) and "result" in data:
                    return list(data["result"])  # type: ignore[arg-type]
                if isinstance(data, list):
                    return data
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("HCDP API request failed (%s): %s", url, exc)
        return []

    @staticmethod
    def _pair_sites_to_stations(
        manifest_df: pd.DataFrame, stations_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Pairs each active HOBO site to its nearest active Mesonet tower.

        Args:
            manifest_df: Site manifest DataFrame containing active HOBO sites.
            stations_df: Mesonet station metadata DataFrame from HCDP API.

        Returns:
            DataFrame mapping each active HOBO site to its paired Mesonet
            station with horizontal distance and elevation difference.
        """
        stns = stations_df.copy()
        id_col = next(
            (c for c in stns.columns if c in {"station_id", "id", "station"}),
            stns.columns[0],
        )
        lat_col = next(c for c in stns.columns if "lat" in c.lower())
        lon_col = next(
            c for c in stns.columns if "lon" in c.lower() or "lng" in c.lower()
        )
        elev_col = next(
            (c for c in stns.columns if "elev" in c.lower()), None
        )
        name_col = next(
            (c for c in stns.columns if "name" in c.lower()), id_col
        )

        stns["stn_code"] = stns[id_col].astype(str).str.strip().str.zfill(4)
        stns["lat"] = pd.to_numeric(stns[lat_col], errors="coerce")
        stns["lon"] = pd.to_numeric(stns[lon_col], errors="coerce")
        stns["elev_m"] = (
            pd.to_numeric(stns[elev_col], errors="coerce")
            if elev_col
            else np.nan
        )

        bi_stns = stns[
            stns["lat"].between(18.85, 20.30)
            & stns["lon"].between(-156.15, -154.75)
        ].copy()
        if "status" in bi_stns.columns:
            active_only = bi_stns[
                bi_stns["status"].astype(str).str.lower() == "active"
            ]
            if not active_only.empty:
                bi_stns = active_only.copy()
        bi_stns = bi_stns.dropna(subset=["lat", "lon"]).copy()
        bi_stns["elev_m_clean"] = bi_stns["elev_m"].fillna(0.0)

        active = manifest_df[
            manifest_df["status"].astype(str).str.lower() == "active"
        ].copy()
        pairs: list[dict[str, object]] = []

        for _, srow in active.iterrows():
            if pd.isna(srow.get("latitude")) or pd.isna(srow.get("longitude")):
                continue
            slat = float(srow["latitude"])
            slon = float(srow["longitude"])
            selev_m = (
                float(srow["elevation_m"])
                if pd.notna(srow.get("elevation_m"))
                and str(srow.get("elevation_m")).strip() != ""
                else float(srow.get("elevation_ft", 0.0)) * 0.3048
            )

            dists = haversine_km(
                slat,
                slon,
                bi_stns["lat"].to_numpy(),
                bi_stns["lon"].to_numpy(),
            )
            elev_diffs_km = (
                np.abs(bi_stns["elev_m_clean"].to_numpy() - selev_m) / 1000.0
            )
            score = np.asarray(dists) + 15.0 * elev_diffs_km
            best_idx = int(np.argmin(score))
            best_stn = bi_stns.iloc[best_idx]

            pairs.append(
                {
                    "site_id": str(srow["site_id"]),
                    "public_region_label": str(srow["public_region_label"]),
                    "hobo_elevation_m": round(selev_m, 2),
                    "mesonet_station_id": str(best_stn["stn_code"]),
                    "mesonet_station_name": str(best_stn[name_col]),
                    "mesonet_elevation_m": round(
                        float(best_stn["elev_m_clean"]), 2
                    ),
                    "distance_km": round(float(np.asarray(dists)[best_idx]), 2),
                    "elevation_diff_m": round(
                        selev_m - float(best_stn["elev_m_clean"]), 2
                    ),
                }
            )
        return pd.DataFrame(pairs)

    def _ingest_local_mesonet_csvs(
        self, csv_paths: list[Path], manifest_df: pd.DataFrame
    ) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """Ingests wide or long HCDP Mesonet CSV exports from 01_Raw_Data/mesonet."""
        frames: list[pd.DataFrame] = []
        for path in csv_paths:
            df = pd.read_csv(path, low_memory=False)
            if "station_id" not in df.columns:
                stem_token = path.stem.split("_")[0].strip()
                df["station_id"] = stem_token
            frames.append(df)

        combined = pd.concat(frames, ignore_index=True)
        hourly_meso = self._normalize_mesonet_records(combined)

        active = manifest_df[
            manifest_df["status"].astype(str).str.lower() == "active"
        ].copy()
        avail_stns = set(hourly_meso["mesonet_station_id"].unique())

        pairs: list[dict[str, object]] = []
        for _, row in active.iterrows():
            cand_id = str(row.get("nearest_mesonet_id", "")).strip()
            site_id = str(row["site_id"]).strip()
            matched_id = (
                cand_id
                if cand_id in avail_stns
                else (site_id if site_id in avail_stns else None)
            )
            if matched_id is None:
                continue
            selev_m = (
                float(row["elevation_m"])
                if pd.notna(row.get("elevation_m"))
                and str(row.get("elevation_m")).strip() != ""
                else float(row.get("elevation_ft", 0.0)) * 0.3048
            )
            stn_elev = float(
                hourly_meso.loc[
                    hourly_meso["mesonet_station_id"] == matched_id,
                    "mesonet_elevation_m",
                ].iloc[0]
            )
            pairs.append(
                {
                    "site_id": site_id,
                    "public_region_label": str(row["public_region_label"]),
                    "hobo_elevation_m": round(selev_m, 2),
                    "mesonet_station_id": matched_id,
                    "mesonet_station_name": matched_id,
                    "mesonet_elevation_m": round(stn_elev, 2),
                    "distance_km": np.nan,
                    "elevation_diff_m": round(selev_m - stn_elev, 2),
                }
            )
        return pd.DataFrame(pairs), hourly_meso

    @staticmethod
    def _normalize_mesonet_records(raw_df: pd.DataFrame) -> pd.DataFrame:
        """Normalizes long or wide 5-minute Mesonet logs into top-of-hour HST."""
        df = raw_df.copy()
        df.columns = [str(c).strip() for c in df.columns]

        if {"variable", "value"}.issubset(set(df.columns)):
            ts_col = next(
                c
                for c in df.columns
                if "time" in c.lower() or "date" in c.lower()
            )
            stn_col = next(c for c in df.columns if "station" in c.lower())
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.pivot_table(
                index=[stn_col, ts_col],
                columns="variable",
                values="value",
                aggfunc="mean",
            ).reset_index()

        stn_col = next(
            (c for c in df.columns if "station" in c.lower()), "station_id"
        )
        ts_col = next(
            c for c in df.columns if "time" in c.lower() or "date" in c.lower()
        )

        parsed_ts = pd.to_datetime(df[ts_col], errors="coerce")
        if parsed_ts.dt.tz is None:
            parsed_ts = parsed_ts.dt.tz_localize("Pacific/Honolulu")
        else:
            parsed_ts = parsed_ts.dt.tz_convert("Pacific/Honolulu")
        df["hour_hst"] = parsed_ts.dt.floor("h")

        def _pick(pattern: str) -> Optional[str]:
            rx = re.compile(pattern, re.IGNORECASE)
            return next((c for c in df.columns if rx.search(c)), None)

        rh_col = _pick(r"^rh|humidity")
        sw_col = _pick(r"^swin|solar|rad")
        ws_col = _pick(r"^ws|wind")
        el_col = _pick(r"elev")

        stn_norm_s = df[stn_col].astype(str).str.strip().str.zfill(4)
        df["mesonet_station_id"] = df[stn_col].astype(str).str.strip()

        if "Tair_2_Avg" in df.columns and "Tair_1_Avg" in df.columns:
            t1_vals = pd.to_numeric(df["Tair_1_Avg"], errors="coerce")
            t2_vals = pd.to_numeric(df["Tair_2_Avg"], errors="coerce")
            t_vals: pd.Series | float = pd.Series(
                np.where(stn_norm_s == "0231", t2_vals, t1_vals),
                index=df.index,
            )
        elif (
            "Tair_2_Avg" in df.columns
            and (stn_norm_s == "0231").any()
        ):
            t_vals = pd.to_numeric(df["Tair_2_Avg"], errors="coerce")
        else:
            t_col = _pick(r"^tair_[12]_avg|^tair|temp")
            t_vals = (
                pd.to_numeric(df[t_col], errors="coerce") if t_col else np.nan
            )

        if isinstance(t_vals, pd.Series) and float(t_vals.median()) < 48.0:
            df["mesonet_temp_c"] = t_vals
            df["mesonet_temp_f"] = t_vals * 9.0 / 5.0 + 32.0
        else:
            df["mesonet_temp_f"] = t_vals
            df["mesonet_temp_c"] = (t_vals - 32.0) * 5.0 / 9.0

        rh_raw = (
            pd.to_numeric(df[rh_col], errors="coerce") if rh_col else np.nan
        )
        if isinstance(rh_raw, pd.Series):
            df["mesonet_rh_pct"] = rh_raw.where(
                (rh_raw >= 0.0) & (rh_raw <= 100.0)
            )
        else:
            df["mesonet_rh_pct"] = rh_raw
        df["mesonet_solar_wm2"] = (
            pd.to_numeric(df[sw_col], errors="coerce") if sw_col else np.nan
        )
        df["mesonet_wind_ms"] = (
            pd.to_numeric(df[ws_col], errors="coerce") if ws_col else np.nan
        )
        df["mesonet_elevation_m"] = (
            pd.to_numeric(df[el_col], errors="coerce").fillna(0.0)
            if el_col
            else 0.0
        )

        hourly = (
            df.dropna(subset=["hour_hst", "mesonet_temp_f"])
            .groupby(["mesonet_station_id", "hour_hst"], as_index=False)
            .agg(
                mesonet_temp_c=("mesonet_temp_c", "mean"),
                mesonet_temp_f=("mesonet_temp_f", "mean"),
                mesonet_rh_pct=("mesonet_rh_pct", "mean"),
                mesonet_solar_wm2=("mesonet_solar_wm2", "mean"),
                mesonet_wind_ms=("mesonet_wind_ms", "mean"),
                mesonet_elevation_m=("mesonet_elevation_m", "first"),
            )
        )
        hourly["hour_iso"] = hourly["hour_hst"].map(lambda ts: ts.isoformat())
        return hourly.drop(columns=["hour_hst"])


class MicroclimateDeltaAnalyzer:
    """Computes raw & elevation-adjusted Built-Environment Deltas vs. Mesonet."""

    @staticmethod
    def compute_deltas(
        hourly_hobo: pd.DataFrame,
        pairing_df: pd.DataFrame,
        hourly_meso: pd.DataFrame,
        workspace: ProjectWorkspace,
        lapse_f_per_1000ft: float = -STANDARD_LAPSE_F_PER_1000FT,
    ) -> pd.DataFrame:
        """Joins hourly HOBO and Mesonet data and attributes built heat deltas."""
        merged = hourly_hobo.merge(
            pairing_df[
                [
                    "site_id",
                    "mesonet_station_id",
                    "mesonet_station_name",
                    "mesonet_elevation_m",
                    "distance_km",
                    "elevation_diff_m",
                ]
            ],
            on="site_id",
            how="inner",
        ).merge(
            hourly_meso.drop(columns=["mesonet_elevation_m"], errors="ignore"),
            on=["mesonet_station_id", "hour_iso"],
            how="inner",
        )

        if merged.empty:
            LOGGER.warning(
                "No overlapping hourly timestamps between HOBO and Mesonet."
            )
            return pd.DataFrame()

        merged["delta_temp_raw_f"] = (
            merged["temp_f"] - merged["mesonet_temp_f"]
        ).round(2)

        elev_diff_kft = (merged["elevation_diff_m"] * METERS_TO_FEET) / 1000.0
        expected_lapse_offset_f = lapse_f_per_1000ft * elev_diff_kft
        merged["delta_temp_lapse_adj_f"] = (
            merged["delta_temp_raw_f"] - expected_lapse_offset_f
        ).round(2)
        merged["delta_rh_pct"] = (
            merged["rh_pct"] - merged["mesonet_rh_pct"]
        ).round(2)

        merged["spike_driver"] = np.select(
            [
                merged["heat_index_f"] < 85.0,
                (merged["mesonet_solar_wm2"] >= 550.0)
                & (merged["mesonet_wind_ms"] < 2.0),
                merged["mesonet_solar_wm2"] >= 550.0,
                (merged["mesonet_wind_ms"] < 2.0)
                & (merged["rh_pct"] >= 75.0),
            ],
            [
                "Baseline (<85°F HI)",
                "Compound Solar + Stagnant Air",
                "High Solar Insolation",
                "Stagnant Humid Air Trapping",
            ],
            default="Advective / Trade-Wind Warmth",
        )

        merged.to_csv(
            workspace.processed_dir
            / "04_mesonet_paired_hourly_deltas_2026.csv",
            index=False,
            encoding="utf-8",
        )

        noon = merged[merged["hour_of_day"].between(11, 14)]
        midnight = merged[
            (merged["hour_of_day"] >= 22) | (merged["hour_of_day"] <= 4)
        ]

        noon_agg = noon.groupby("site_id", as_index=False).agg(
            noon_delta_raw_f=("delta_temp_raw_f", "mean"),
            noon_delta_adj_f=("delta_temp_lapse_adj_f", "mean"),
        )
        mid_agg = midnight.groupby("site_id", as_index=False).agg(
            night_delta_raw_f=("delta_temp_raw_f", "mean"),
            night_delta_adj_f=("delta_temp_lapse_adj_f", "mean"),
        )

        summary = (
            pairing_df.merge(noon_agg, on="site_id", how="left")
            .merge(mid_agg, on="site_id", how="left")
            .round(2)
        )
        summary.to_csv(
            workspace.processed_dir
            / "04_mesonet_site_delta_summary_2026.csv",
            index=False,
            encoding="utf-8",
        )

        fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=220)
        y_pos = np.arange(len(summary))
        ax.barh(
            y_pos - 0.18,
            summary["noon_delta_adj_f"],
            height=0.34,
            color="#dc2626",
            label="Solar Noon Built Delta (11a-2p, Lapse-Adjusted °F)",
        )
        ax.barh(
            y_pos + 0.18,
            summary["night_delta_adj_f"],
            height=0.34,
            color="#0f766e",
            label="Overnight Built Delta (10p-4a, Lapse-Adjusted °F)",
        )
        ax.axvline(0.0, color="#0f172a", linewidth=1.1)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(
            [
                f"{r['public_region_label']} vs. {r['mesonet_station_name']}"
                for _, r in summary.iterrows()
            ],
            fontsize=8.2,
        )
        ax.set_xlabel(
            "Elevation-Adjusted Built Microclimate Delta: dT_adj = T_HOBO - T_Mesonet (°F)",
            fontweight="bold",
        )
        ax.set_title(
            "Built/Residential Micro-Heat Trapping Penalty Relative to Open-Air Hawai'i Mesonet",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.2)
        fig.tight_layout()
        fig.savefig(
            workspace.figures_dir
            / "04_mesonet_built_environment_deltas_2026.png",
            bbox_inches="tight",
        )
        plt.close(fig)
        return summary


def run_phase2_pipeline(workspace: ProjectWorkspace) -> dict[str, object]:
    """Executes Phase 2 Spatial Regime EDA and Hawai'i Mesonet Integration."""
    hourly_path = workspace.processed_dir / "master_hourly_2026.csv"
    daily_path = workspace.processed_dir / "master_daily_2026.csv"
    if not hourly_path.exists() or not daily_path.exists():
        raise FileNotFoundError(
            "master_hourly_2026.csv or master_daily_2026.csv missing. "
            "Run 03_island_synthesis.py first."
        )

    hourly_df = pd.read_csv(hourly_path, dtype={"serial_number": str})
    daily_df = pd.read_csv(daily_path, dtype={"serial_number": str})
    manifest_df = pd.read_csv(
        workspace.manifest_path, dtype={"serial_number": str}
    )

    spatial_analyzer = SpatialRegimeAnalyzer(workspace)
    regime_df, lapse_df = spatial_analyzer.run_spatial_eda(hourly_df, daily_df)

    start_date = str(daily_df["date_hst"].min())
    end_date = str(daily_df["date_hst"].max())
    connector = HawaiiMesonetConnector(workspace)
    pairing_df, hourly_meso = connector.load_or_fetch_mesonet_hourly(
        manifest_df=manifest_df,
        start_date=start_date,
        end_date=end_date,
    )

    delta_summary = pd.DataFrame()
    if (
        pairing_df is not None
        and hourly_meso is not None
        and not pairing_df.empty
    ):
        night_lapse_row = lapse_df[
            (lapse_df["cohort"] == "Windward_and_Upcountry")
            & (lapse_df["metric"].str.startswith("Nighttime Dry-Bulb"))
        ]
        emp_lapse = (
            float(night_lapse_row["lapse_f_per_1000ft"].iloc[0])
            if not night_lapse_row.empty
            else -STANDARD_LAPSE_F_PER_1000FT
        )
        delta_summary = MicroclimateDeltaAnalyzer.compute_deltas(
            hourly_hobo=hourly_df,
            pairing_df=pairing_df,
            hourly_meso=hourly_meso,
            workspace=workspace,
            lapse_f_per_1000ft=emp_lapse,
        )

    return {
        "regime_summary": regime_df,
        "lapse_models": lapse_df,
        "mesonet_deltas": delta_summary,
    }


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for Phase 2 Spatial EDA & Hawai'i Mesonet Integration."""
    parser = argparse.ArgumentParser(
        description="Phase 2: Hawai'i Mesonet Ground-Truthing & Spatial Microclimate EDA."
    )
    parser.add_argument("--manifest", type=Path, default=None)
    args, _ = parser.parse_known_args(argv)

    workspace = ProjectWorkspace.resolve(
        anchor_file=Path(__file__),
        manifest_override=args.manifest,
    )
    results = run_phase2_pipeline(workspace)

    reg_df = results["regime_summary"]
    ov_days = (
        int(reg_df["overlap_days"].iloc[0])
        if "overlap_days" in reg_df.columns and not reg_df.empty
        else 0
    )
    ov_lbl = (
        f"{ov_days}-DAY OVERLAP" if ov_days > 0 else "SIMULTANEOUS OVERLAP"
    )
    print(f"\n=== PHASE 2 SPATIAL & PSYCHROMETRIC REGIMES ({ov_lbl}) ===")
    cols = [
        "site_id",
        "public_region_label",
        "elevation_ft",
        "macro_regime",
        "day_temp_f",
        "day_rh_pct",
        "day_vpd_hpa",
        "night_hi_f",
        "night_mixing_ratio_g_kg",
        "pct_night_hi_ge_75",
    ]
    print(results["regime_summary"][cols].to_string(index=False))

    print("\n=== PHASE 2 EMPIRICAL ELEVATION LAPSE MODELS ===")
    print(results["lapse_models"].to_string(index=False))

    if not results["mesonet_deltas"].empty:
        print("\n=== PHASE 2 HAWAI'I MESONET BUILT-ENVIRONMENT DELTAS ===")
        print(results["mesonet_deltas"].to_string(index=False))


if __name__ == "__main__":
    main()