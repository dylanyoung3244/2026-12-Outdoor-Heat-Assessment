"""Phase 1 Thermal Metrics, Psychrometrics, and 2-Page Host Scorecard Pipeline.

This module resolves workspace paths via ProjectWorkspace (eliminating CWD and
manifest location drift across 03_Scripts), enriches cleaned host CSV packets
with Steadman/NWS Heat Index and elevation-corrected psychrometric metrics
(barometric pressure, actual vapor pressure, VPD, mixing ratio, and vectorized
Newton-Raphson thermodynamic wet-bulb temperature), and compiles 2-page host
executive PDF scorecards using a zero-GTK 3-tier rendering architecture:
  1. Windows 11 Native Headless Chromium (msedge.exe / chrome.exe) — renders
     Jinja2 HTML/CSS @page scorecards natively with zero C/GTK dependencies.
  2. WeasyPrint — used automatically on Linux/container workers if installed.
  3. Pure-Python Matplotlib PdfPages — guaranteed air-gapped fallback inside
     locked Conda environments such as arcgispro-py3.
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Optional

import jinja2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logging.getLogger("fontTools").setLevel(logging.WARNING)
LOGGER = logging.getLogger(__name__)

SEA_LEVEL_PRESSURE_HPA: float = 1013.25
PSYCHROMETER_GAMMA_PER_K: float = 0.000662
METERS_TO_FEET: float = 3.28084


def fit_matplotlib_text_width(
    text_artist: Text,
    max_width_px: float,
    min_fontsize: float = 7.0,
) -> float:
    """Shrinks a Matplotlib Text artist's font size until its width fits.

    Args:
        text_artist: Matplotlib ``Text`` object already added to a
            figure or axes.
        max_width_px: Maximum allowed pixel width for the rendered text.
        min_fontsize: Floor font size in points.

    Returns:
        Final font size applied to ``text_artist``.
    """
    fig = text_artist.get_figure()
    if fig is None or fig.canvas is None:
        return float(text_artist.get_fontsize())

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = text_artist.get_window_extent(renderer=renderer)
    current_size = float(text_artist.get_fontsize())

    if bbox.width > max_width_px and bbox.width > 0:
        scaled = max(
            min_fontsize, current_size * (max_width_px / bbox.width)
        )
        text_artist.set_fontsize(round(scaled, 2))
        fig.canvas.draw()

    return float(text_artist.get_fontsize())


class PsychrometricCalculator:
    """Computes NWS Heat Index and altitude-corrected psychrometric properties."""

    @staticmethod
    def barometric_pressure_hpa(
        elevation_m: np.ndarray | float,
    ) -> np.ndarray | float:
        """Computes standard atmosphere barometric pressure (hPa) at altitude z (m).

        Formula:
            P = 1013.25 * (1 - 2.25577e-5 * z) ** 5.25588

        Args:
            elevation_m: Site elevation above sea level in meters.

        Returns:
            Atmospheric barometric pressure in hectopascals (hPa).
        """
        return SEA_LEVEL_PRESSURE_HPA * np.power(
            1.0 - 2.25577e-5 * np.asarray(elevation_m, dtype=float), 5.25588
        )

    @staticmethod
    def saturation_vapor_pressure_hpa(temp_c: np.ndarray) -> np.ndarray:
        """Computes Buck (1981) saturation vapor pressure over liquid water (hPa).

        Args:
            temp_c: Dry-bulb air temperature array in degrees Celsius.

        Returns:
            Saturation vapor pressure array in hPa.
        """
        t_c = np.asarray(temp_c, dtype=float)
        return 6.1121 * np.exp((18.678 - t_c / 234.5) * (t_c / (257.14 + t_c)))

    @classmethod
    def actual_vapor_pressure_hpa(
        cls, temp_c: np.ndarray, rh_pct: np.ndarray
    ) -> np.ndarray:
        """Computes ambient water vapor partial pressure e_a (hPa).

        Args:
            temp_c: Dry-bulb temperature array in degrees Celsius.
            rh_pct: Relative humidity array in percent [0, 100].

        Returns:
            Actual water vapor partial pressure in hPa.
        """
        rh_clamped = np.clip(np.asarray(rh_pct, dtype=float), 0.1, 100.0)
        return (rh_clamped / 100.0) * cls.saturation_vapor_pressure_hpa(temp_c)

    @staticmethod
    def mixing_ratio_g_kg(
        vapor_pressure_hpa: np.ndarray, pressure_hpa: np.ndarray
    ) -> np.ndarray:
        """Computes altitude-corrected water vapor mixing ratio (g/kg dry air).

        Args:
            vapor_pressure_hpa: Actual water vapor pressure in hPa.
            pressure_hpa: Total atmospheric barometric pressure in hPa.

        Returns:
            Water vapor mixing ratio in grams per kilogram of dry air.
        """
        e_a = np.asarray(vapor_pressure_hpa, dtype=float)
        p_tot = np.maximum(np.asarray(pressure_hpa, dtype=float), e_a + 10.0)
        return 621.97 * e_a / (p_tot - e_a)

    @classmethod
    def psychrometric_wet_bulb_c(
        cls,
        temp_c: np.ndarray,
        rh_pct: np.ndarray,
        pressure_hpa: np.ndarray,
        iterations: int = 6,
    ) -> np.ndarray:
        """Solves the thermodynamic psychrometric wet-bulb equation for T_w (°C).

        Uses Stull (2011) as an initial estimate followed by vectorized
        Newton-Raphson iteration on:
            f(T_w) = e_s(T_w) - gamma * P * (T - T_w) - e_a = 0

        Args:
            temp_c: Dry-bulb temperature array in Celsius.
            rh_pct: Relative humidity array in percent [0, 100].
            pressure_hpa: Site barometric pressure array/scalar in hPa.
            iterations: Newton-Raphson steps (6 converges to < 1e-7 °C).

        Returns:
            Elevation-corrected thermodynamic wet-bulb temperature in Celsius.
        """
        t_c = np.asarray(temp_c, dtype=float)
        rh_c = np.clip(np.asarray(rh_pct, dtype=float), 0.1, 100.0)
        p_hpa = np.asarray(pressure_hpa, dtype=float)

        e_a = cls.actual_vapor_pressure_hpa(t_c, rh_c)
        gamma_p = PSYCHROMETER_GAMMA_PER_K * p_hpa

        tw = (
            t_c * np.arctan(0.151977 * np.sqrt(rh_c + 8.313659))
            + np.arctan(t_c + rh_c)
            - np.arctan(rh_c - 1.676331)
            + 0.00391838 * np.power(rh_c, 1.5) * np.arctan(0.023101 * rh_c)
            - 4.686035
        )

        for _ in range(iterations):
            es_tw = cls.saturation_vapor_pressure_hpa(tw)
            des_dtw = es_tw * (
                (18.678 - 2.0 * tw / 234.5) / (257.14 + tw)
                - (18.678 * tw - (tw ** 2) / 234.5) / ((257.14 + tw) ** 2)
            )
            f_val = es_tw - gamma_p * (t_c - tw) - e_a
            tw = tw - f_val / (des_dtw + gamma_p)

        return np.minimum(tw, t_c)

    @staticmethod
    def nws_heat_index_f(temp_f: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
        """Computes NWS / Steadman Rothfusz Heat Index (°F) with RH adjustments.

        Applies Steadman's simple linear equation when HI < 80°F and the full
        Rothfusz polynomial with NWS low-RH (<13%) and high-RH (>85%, 80–87°F)
        adjustments when HI >= 80°F.

        Args:
            temp_f: Dry-bulb air temperature array in Fahrenheit.
            rh_pct: Relative humidity array in percent.

        Returns:
            NWS Heat Index array in Fahrenheit.
        """
        t = np.asarray(temp_f, dtype=float)
        r = np.clip(np.asarray(rh_pct, dtype=float), 0.0, 100.0)

        hi_simple = 0.5 * (t + 61.0 + ((t - 68.0) * 1.2) + (r * 0.094))
        hi_reg = (
            -42.379
            + 2.04901523 * t
            + 10.14333127 * r
            - 0.22475541 * t * r
            - 0.00683783 * (t ** 2)
            - 0.05481717 * (r ** 2)
            + 0.00122874 * (t ** 2) * r
            + 0.00085282 * t * (r ** 2)
            - 0.00000199 * (t ** 2) * (r ** 2)
        )

        low_rh_mask = (r < 13.0) & (t >= 80.0) & (t <= 112.0)
        adj_low = ((13.0 - r) / 4.0) * np.sqrt(
            np.maximum(0.0, (17.0 - np.abs(t - 95.0)) / 17.0)
        )
        hi_reg = np.where(low_rh_mask, hi_reg - adj_low, hi_reg)

        high_rh_mask = (r > 85.0) & (t >= 80.0) & (t <= 87.0)
        adj_high = ((r - 85.0) / 10.0) * ((87.0 - t) / 5.0)
        hi_reg = np.where(high_rh_mask, hi_reg + adj_high, hi_reg)

        return np.where(hi_simple >= 80.0, hi_reg, hi_simple)

    @classmethod
    def enrich_dataframe(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Appends barometric, vapor, wet-bulb, and NWS HI columns to a host CSV.

        Args:
            df: Cleaned host DataFrame containing elevation_m, temp_c, temp_f,
                and rh_pct columns.

        Returns:
            Copy of the input DataFrame enriched with psychrometric metrics
            and NWS heat-risk tiers.
        """
        out = df.copy()
        p_hpa = cls.barometric_pressure_hpa(out["elevation_m"].to_numpy())
        t_c = out["temp_c"].to_numpy()
        t_f = out["temp_f"].to_numpy()
        rh = out["rh_pct"].to_numpy()

        e_s = cls.saturation_vapor_pressure_hpa(t_c)
        e_a = cls.actual_vapor_pressure_hpa(t_c, rh)
        vpd = np.maximum(0.0, e_s - e_a)
        mix_r = cls.mixing_ratio_g_kg(e_a, p_hpa)
        tw_c = cls.psychrometric_wet_bulb_c(t_c, rh, p_hpa)
        tw_f = tw_c * 9.0 / 5.0 + 32.0
        hi_f = cls.nws_heat_index_f(t_f, rh)

        out["barometric_pressure_hpa"] = np.round(p_hpa, 2)
        out["vapor_pressure_hpa"] = np.round(e_a, 2)
        out["vpd_hpa"] = np.round(vpd, 2)
        out["mixing_ratio_g_kg"] = np.round(mix_r, 2)
        out["wet_bulb_c"] = np.round(tw_c, 2)
        out["wet_bulb_f"] = np.round(tw_f, 2)
        out["heat_index_f"] = np.round(hi_f, 2)
        out["nws_risk_tier"] = np.select(
            [
                hi_f >= 125.0,
                hi_f >= 103.0,
                hi_f >= 90.0,
                hi_f >= 80.0,
            ],
            [
                "Extreme Danger",
                "Danger",
                "Extreme Caution",
                "Caution",
            ],
            default="Normal",
        )
        return out


class BaseScorecardBackend:
    """Abstract parent interface for 2-page host PDF scorecard engines."""

    def write_pdf(
        self,
        html_str: str,
        output_pdf_path: Path,
        fallback_payload: dict[str, object],
    ) -> str:
        """Writes the 2-page PDF and returns the backend identifier string.

        Args:
            html_str: Rendered HTML document for HTML-capable PDF engines.
            output_pdf_path: Destination path for the compiled PDF.
            fallback_payload: Structured plotting payload for Matplotlib fallback.

        Returns:
            Identifier string naming the PDF engine used.
        """
        raise NotImplementedError("Subclasses must implement write_pdf().")


class ChromiumHeadlessBackend(BaseScorecardBackend):
    """Zero-dependency Windows 11 headless Edge/Chrome PDF engine."""

    def __init__(self, browser_exe: Path) -> None:
        """Initializes the Chromium headless backend.

        Args:
            browser_exe: Path to the discovered Chrome or Edge executable.
        """
        self.browser_exe = browser_exe

    @staticmethod
    def discover_browser() -> Optional[Path]:
        """Locates Microsoft Edge or Google Chrome on Windows/Linux/macOS.

        Returns:
            Path to the browser executable if found, otherwise None.
        """
        env_prog_x86 = os.environ.get(
            "ProgramFiles(x86)", r"C:\Program Files (x86)"
        )
        env_prog = os.environ.get("ProgramFiles", r"C:\Program Files")
        env_local = os.environ.get("LOCALAPPDATA", "")

        candidates = [
            Path(env_prog) / "Google/Chrome/Application/chrome.exe",
            Path(env_prog_x86) / "Google/Chrome/Application/chrome.exe",
            Path(env_prog_x86) / "Microsoft/Edge/Application/msedge.exe",
            Path(env_prog) / "Microsoft/Edge/Application/msedge.exe",
        ]
        if env_local:
            candidates.extend(
                [
                    Path(env_local) / "Google/Chrome/Application/chrome.exe",
                    Path(env_local) / "Microsoft/Edge/Application/msedge.exe",
                ]
            )

        for binary_name in (
            "google-chrome",
            "msedge",
            "chromium",
            "chromium-browser",
        ):
            found = shutil.which(binary_name)
            if found:
                candidates.append(Path(found))

        for cand in candidates:
            if cand.exists() and cand.is_file():
                return cand
        return None

    def write_pdf(
        self,
        html_str: str,
        output_pdf_path: Path,
        fallback_payload: dict[str, object],
    ) -> str:
        """Renders PDF in local %TEMP% first to bypass OneDrive sync locks.

        Args:
            html_str: Rendered HTML document to convert to PDF.
            output_pdf_path: Destination path for the compiled PDF.
            fallback_payload: Unused structured payload from parent contract.

        Returns:
            Identifier string formatted as 'chromium:<executable_name>'.

        Raises:
            RuntimeError: If headless browser fails after two attempts.
        """
        del fallback_payload
        last_err: Optional[Exception] = None

        for attempt in (1, 2):
            try:
                with tempfile.TemporaryDirectory(
                    prefix="oscer_pdf_"
                ) as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    html_file = tmp_path / "scorecard.html"
                    temp_pdf = tmp_path / "rendered_scorecard.pdf"
                    profile_dir = tmp_path / "browser_profile"
                    profile_dir.mkdir(parents=True, exist_ok=True)
                    html_file.write_text(html_str, encoding="utf-8")

                    headless_flag = (
                        "--headless=new" if attempt == 1 else "--headless"
                    )
                    cmd = [
                        str(self.browser_exe),
                        headless_flag,
                        "--disable-gpu",
                        "--no-sandbox",
                        "--disable-extensions",
                        "--disable-sync",
                        "--disable-background-networking",
                        "--disable-features=msEdgeStartupBoost",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--no-pdf-header-footer",
                        "--print-to-pdf-no-header",
                        f"--user-data-dir={profile_dir}",
                        f"--print-to-pdf={temp_pdf}",
                        html_file.resolve().as_uri(),
                    ]
                    subprocess.run(
                        cmd,
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=60,
                    )

                    if not temp_pdf.exists() or temp_pdf.stat().st_size < 1024:
                        raise RuntimeError(
                            f"{self.browser_exe.name} produced no PDF on "
                            f"attempt {attempt}."
                        )

                    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(temp_pdf, output_pdf_path)
                    return f"chromium:{self.browser_exe.name}"
            except Exception as exc:  # pylint: disable=broad-except
                last_err = exc
                LOGGER.warning(
                    "Chromium attempt %d failed for %s: %s",
                    attempt,
                    output_pdf_path.name,
                    exc,
                )

        raise RuntimeError(
            f"Chromium failed after 2 attempts for {output_pdf_path.name}."
        ) from last_err


class WeasyPrintBackend(BaseScorecardBackend):
    """WeasyPrint HTML/CSS PDF backend for Linux/container environments."""

    def __init__(self, weasyprint_module: object) -> None:
        """Initializes the WeasyPrint backend.

        Args:
            weasyprint_module: Imported weasyprint module object.
        """
        self._wp = weasyprint_module

    def write_pdf(
        self,
        html_str: str,
        output_pdf_path: Path,
        fallback_payload: dict[str, object],
    ) -> str:
        """Renders HTML string to PDF via WeasyPrint.

        Args:
            html_str: Rendered HTML document to convert to PDF.
            output_pdf_path: Destination path for the compiled PDF.
            fallback_payload: Unused structured payload from parent contract.

        Returns:
            Backend identifier string 'weasyprint'.
        """
        del fallback_payload
        self._wp.HTML(string=html_str).write_pdf(str(output_pdf_path))  # type: ignore[attr-defined]
        return "weasyprint"


class MatplotlibPdfBackend(BaseScorecardBackend):
    """Margin-safe pure-Python 2-page PDF fallback for arcgispro-py3."""

    def write_pdf(
        self,
        html_str: str,
        output_pdf_path: Path,
        fallback_payload: dict[str, object],
    ) -> str:
        """Renders a 2-page executive scorecard with strict text wrapping.

        Args:
            html_str: Unused HTML string from parent contract.
            output_pdf_path: Destination path for the compiled PDF.
            fallback_payload: Dictionary containing site data, metadata, KPIs,
                monthly summary rows, and island cohort benchmarks.

        Returns:
            Backend identifier string 'matplotlib_pdfpages'.
        """
        del html_str
        work: pd.DataFrame = fallback_payload["work"]  # type: ignore[assignment]
        meta_row: pd.Series = fallback_payload["meta_row"]  # type: ignore[assignment]
        stats: dict[str, object] = fallback_payload["stats"]  # type: ignore[assignment]
        monthly_rows: list[dict[str, str]] = (
            fallback_payload["monthly_rows"]  # type: ignore[assignment]
        )
        cohort_df: pd.DataFrame = (
            fallback_payload["cohort_summary_df"]  # type: ignore[assignment]
        )
        cohort_hr: pd.DataFrame = (
            fallback_payload["cohort_hourly_hi"]  # type: ignore[assignment]
        )

        with PdfPages(output_pdf_path) as pdf:
            fig1 = plt.figure(figsize=(8.5, 11.0), dpi=200)
            fig1.text(
                0.06,
                0.955,
                "COUNTY OF HAWAI'I • OSCER 2026 OUTDOOR HEAT ASSESSMENT",
                fontsize=8.5,
                fontweight="bold",
                color="#0f766e",
            )
            title1 = fig1.text(
                0.06,
                0.925,
                str(meta_row["display_name"]),
                fontsize=15.5,
                fontweight="bold",
                color="#0f172a",
            )
            fit_matplotlib_text_width(
                title1, max_width_px=fig1.bbox.width * 0.88, min_fontsize=8.5
            )
            meta_line = (
                f"Active: {stats['start_date']} – {stats['end_date']} "
                f"({stats['days_monitored']} days • "
                f"{stats['clean_intervals']} logs) | "
                f"Elev: {stats['elev_ft']} ft ({stats['pressure_hpa']} hPa) | "
                f"Serial: {meta_row['serial_number']}"
            )
            fig1.text(0.06, 0.898, meta_line, fontsize=8.0, color="#334155")

            kpi_lines = "\n".join(
                [
                    (
                        f"Peak Air Temp: {stats['peak_temp_f']}°F "
                        f"(Mean {stats['mean_temp_f']}°F)   |   "
                        f"Peak Heat Index: {stats['peak_hi_f']}°F "
                        f"(+{stats['max_hi_boost_f']}°F RH boost)"
                    ),
                    (
                        f"Caution (>=80°F HI): {stats['hrs_caution_80']} hrs "
                        f"({stats['pct_caution_80']}%)   |   "
                        f"Extreme (>=90°F HI): {stats['hrs_extreme_90']} hrs "
                        f"(Danger >=103°F: {stats['hrs_danger_103']} hrs)"
                    ),
                ]
            )
            fig1.text(
                0.06,
                0.835,
                kpi_lines,
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
                bbox={
                    "facecolor": "#f8fafc",
                    "edgecolor": "#0f766e",
                    "boxstyle": "round,pad=0.6",
                },
            )

            ax1 = fig1.add_axes([0.09, 0.35, 0.85, 0.43])
            hour_order = list(range(12, 24)) + list(range(0, 12))
            x_idx = np.arange(24)
            x_labels = [
                "12p", "1p", "2p", "3p", "4p", "5p",
                "6p", "7p", "8p", "9p", "10p", "11p",
                "12a", "1a", "2a", "3a", "4a", "5a",
                "6a", "7a", "8a", "9a", "10a", "11a",
            ]
            grp = work.groupby("hour")["heat_index_f"]
            site_temp = (
                work.groupby("hour")["temp_f"]
                .mean()
                .reindex(hour_order)
                .to_numpy()
            )
            ax1.axvspan(
                6,
                18,
                color="#0f172a",
                alpha=0.06,
                label="Nighttime Window (6 PM – 6 AM)",
            )
            ax1.axhline(
                80.0,
                color="#d97706",
                linestyle=":",
                linewidth=1.1,
                label="NWS Caution (80°F HI)",
            )
            ax1.axhline(
                75.0,
                color="#64748b",
                linestyle="--",
                linewidth=0.9,
                label="Sleep Ref (75°F)",
            )
            ax1.fill_between(
                x_idx,
                grp.quantile(0.25).reindex(hour_order).to_numpy(),
                grp.quantile(0.75).reindex(hour_order).to_numpy(),
                color="#0f766e",
                alpha=0.18,
                label="Site IQR (25th–75th pct)",
            )
            ax1.plot(
                x_idx,
                cohort_hr.median(axis=1).reindex(hour_order).to_numpy(),
                color="#475569",
                linestyle="-.",
                linewidth=1.5,
                label="Island Cohort Median HI",
            )
            ax1.plot(
                x_idx,
                site_temp,
                color="#0284c7",
                linestyle="--",
                linewidth=1.3,
                label="Site Dry-Bulb Temp (°F)",
            )
            ax1.plot(
                x_idx,
                grp.mean().reindex(hour_order).to_numpy(),
                color="#dc2626",
                linewidth=2.2,
                marker="o",
                markersize=3.5,
                label="Site Mean Heat Index (°F)",
            )
            ax1.set_xticks(x_idx)
            ax1.set_xticklabels(x_labels, fontsize=7.5)
            ax1.set_ylabel("Temperature / Heat Index (°F)", fontweight="bold")
            ax1.set_title(
                "Nighttime Cooling Deficit & Sleep Recovery Profile "
                "(12 PM – 11 AM HST)",
                fontweight="bold",
            )
            ax1.grid(True, linestyle="--", alpha=0.35)
            ax1.legend(loc="upper right", fontsize=7.2, ncol=2)

            captions: dict[str, str] = (
                fallback_payload.get("captions", {})  # type: ignore[assignment]
            )
            if captions.get("nighttime_caption"):
                night_cap_wrapped = "\n".join(
                    textwrap.wrap(
                        "How to Read This Chart: "
                        f"{captions.get('nighttime_caption', '')}",
                        width=102,
                    )
                )
                fig1.text(
                    0.06,
                    0.255,
                    night_cap_wrapped,
                    fontsize=7.4,
                    color="#334155",
                )

            wrapped_rec = "\n".join(
                textwrap.wrap(str(stats["ventilation_recommendation"]), width=92)
            )
            guidance = "\n".join(
                [
                    (
                        "Sleep Health & Ventilation Guidance — "
                        f"{stats['cooling_classification']}:"
                    ),
                    (
                        "• Sunset (6 PM) to 3 AM Heat Index Drop: "
                        f"{stats['drop_6pm_to_3am_f']}°F "
                        f"(3 AM Mean: {stats['hi_3am_f']}°F @ "
                        f"{stats['rh_3am_pct']}% RH)"
                    ),
                    (
                        "• Stifling Overnight Exposure "
                        "(10 PM – 6 AM >= 75°F HI): "
                        f"{stats['pct_night_above_75']}% of nighttime hours"
                    ),
                    wrapped_rec,
                ]
            )
            fig1.text(
                0.06,
                0.125,
                guidance,
                fontsize=8.1,
                color="#0f172a",
                bbox={
                    "facecolor": "#f0fdfa",
                    "edgecolor": "#0f766e",
                    "boxstyle": "round,pad=0.65",
                },
            )
            fig1.text(
                0.06,
                0.045,
                "Page 1 of 2 • Private Host Deliverable • County of Hawai'i "
                "OSCER • Residential coordinates excluded from public data.",
                fontsize=7.3,
                color="#64748b",
            )
            pdf.savefig(fig1)
            plt.close(fig1)

            fig2 = plt.figure(figsize=(8.5, 11.0), dpi=200)
            fig2.text(
                0.06,
                0.955,
                "MICROCLIMATE CONTEXT & ALTITUDE-CORRECTED PSYCHROMETRICS",
                fontsize=8.5,
                fontweight="bold",
                color="#0f766e",
            )
            title2 = fig2.text(
                0.06,
                0.925,
                f"{meta_row['display_name']} vs. 2026 Island Cohort",
                fontsize=14.5,
                fontweight="bold",
                color="#0f172a",
            )
            fit_matplotlib_text_width(
                title2, max_width_px=fig2.bbox.width * 0.88, min_fontsize=8.5
            )

            ordered = cohort_df.sort_values(
                "mean_hi_f", ascending=True
            ).reset_index(drop=True)
            y_pos = np.arange(len(ordered))
            labels = [
                f"* YOUR SITE ({r['public_region_label']})"
                if r["site_id"] == meta_row["site_id"]
                else f"Site {i + 1:02d} ({r['public_region_label']})"
                for i, (_, r) in enumerate(ordered.iterrows())
            ]
            bar_c = [
                "#dc2626" if r["site_id"] == meta_row["site_id"] else "#94a3b8"
                for _, r in ordered.iterrows()
            ]
            night_c = [
                "#0f766e" if r["site_id"] == meta_row["site_id"] else "#cbd5e1"
                for _, r in ordered.iterrows()
            ]

            ax_left = fig2.add_axes([0.33, 0.55, 0.29, 0.33])
            ax_right = fig2.add_axes([0.65, 0.55, 0.29, 0.33])

            ax_left.barh(y_pos, ordered["mean_hi_f"], color=bar_c, height=0.62)
            ax_left.scatter(
                ordered["peak_hi_f"],
                y_pos,
                color="#7f1d1d",
                s=20,
                zorder=4,
                label="Peak HI",
            )
            ax_left.axvline(80.0, color="#d97706", linestyle=":")
            ax_left.set_yticks(y_pos)
            ax_left.set_yticklabels(labels, fontsize=7.2)
            ax_left.set_xlim(
                65, max(122.0, float(ordered["peak_hi_f"].max()) + 4.0)
            )
            ax_left.set_xlabel("Mean Bar / Peak Dot HI (°F)", fontsize=8)
            ax_left.set_title(
                "Campaign Heat Index", fontsize=9, fontweight="bold"
            )
            ax_left.grid(axis="x", linestyle="--", alpha=0.35)
            ax_left.legend(loc="lower right", fontsize=7)

            ax_right.barh(
                y_pos, ordered["pct_night_hi_75"], color=night_c, height=0.62
            )
            ax_right.set_yticks(y_pos)
            ax_right.set_yticklabels([])
            ax_right.set_xlim(0, 100)
            ax_right.set_xlabel("% Night Hours >= 75°F HI", fontsize=8)
            ax_right.set_title(
                "Overnight Heat Retention", fontsize=9, fontweight="bold"
            )
            ax_right.grid(axis="x", linestyle="--", alpha=0.35)

            if captions.get("cohort_caption"):
                cohort_cap_wrapped = "\n".join(
                    textwrap.wrap(
                        "How to Read This Chart: "
                        f"{captions.get('cohort_caption', '')}",
                        width=102,
                    )
                )
                fig2.text(
                    0.06,
                    0.455,
                    cohort_cap_wrapped,
                    fontsize=7.4,
                    color="#334155",
                )

            ax_tbl = fig2.add_axes([0.06, 0.19, 0.88, 0.24])
            ax_tbl.axis("off")
            ax_tbl.set_title(
                "Monthly Thermal & Elevation-Corrected Psychrometric Summary",
                fontsize=9.5,
                fontweight="bold",
                loc="left",
            )
            col_labels = [
                "Month", "Mean T (°F)", "Peak T (°F)", "Mean RH",
                "Mean HI", "Peak HI", "Wet-Bulb", "Hrs >=80", "Hrs >=90",
            ]
            cell_data = [
                [
                    r["month"], r["mean_temp_f"], r["max_temp_f"],
                    f"{r['mean_rh']}%", r["mean_hi_f"], r["max_hi_f"],
                    r["mean_tw_f"], r["hrs_80"], r["hrs_90"],
                ]
                for r in monthly_rows
            ]
            tbl = ax_tbl.table(
                cellText=cell_data,
                colLabels=col_labels,
                loc="upper center",
                cellLoc="center",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.8)
            tbl.scale(1.0, 1.38)

            psychro_body = "\n".join(
                textwrap.wrap(
                    f"Correcting for local barometric pressure "
                    f"({stats['pressure_hpa']} hPa) yields a true peak "
                    "thermodynamic wet-bulb temperature of "
                    f"{stats['peak_tw_f']}°F ({stats['peak_tw_c']}°C) and a "
                    "mean water vapor mixing ratio of "
                    f"{stats['mean_mixing_ratio']} g/kg dry air, separating "
                    "evaporative heat stress from dry-bulb temperature spikes.",
                    width=92,
                )
            )
            fig2.text(
                0.06,
                0.085,
                f"Altitude-Corrected Psychrometrics ({stats['elev_ft']} ft / "
                f"{stats['pressure_hpa']} hPa):\n{psychro_body}",
                fontsize=8.1,
                color="#0f172a",
                bbox={
                    "facecolor": "#f0fdfa",
                    "edgecolor": "#0f766e",
                    "boxstyle": "round,pad=0.6",
                },
            )
            fig2.text(
                0.06,
                0.045,
                f"Page 2 of 2 • Accompanying Clean Data Packet: "
                f"{meta_row['site_id']}_Heat_Data_2026.csv • Neighboring "
                "sites anonymized.",
                fontsize=7.3,
                color="#64748b",
            )
            pdf.savefig(fig2)
            plt.close(fig2)

        return "matplotlib_pdfpages"


class HostScorecardRenderer:
    """Orchestrates HTML/CSS compilation and 3-tier PDF backend selection."""

    HTML_TEMPLATE: str = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  @page { size: letter portrait; margin: 0.40in 0.46in 0.40in 0.46in; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    color: #1e293b; font-size: 9.1pt; line-height: 1.36;
    -webkit-print-color-adjust: exact;
  }
  .page-break { page-break-before: always; break-before: page; }
  .header-bar {
    border-bottom: 3px solid #0f766e; padding-bottom: 7px; margin-bottom: 10px;
    display: flex; justify-content: space-between; align-items: flex-end;
  }
  .header-bar > div:first-child {
    flex: 0 1 74%; max-width: 74%; min-width: 0;
  }
  .eyebrow {
    font-size: 7.4pt; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: #0f766e;
  }
  h1 { font-size: 15.5pt; color: #0f172a; margin-top: 2px; }
  .auto-fit-title {
    white-space: nowrap; overflow: hidden; display: block; width: 100%;
  }
  .meta-right { text-align: right; font-size: 7.9pt; color: #475569; }
  .meta-strip {
    background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 5px;
    padding: 6px 10px; margin-bottom: 10px; font-size: 8.1pt; color: #334155;
  }
  .kpi-grid { display: flex; gap: 8px; width: 100%; margin-bottom: 10px; }
  .kpi-card {
    flex: 1; background: #ffffff; border: 1px solid #cbd5e1;
    border-top: 3.5px solid #0f766e; border-radius: 5px; padding: 7px 9px;
  }
  .kpi-card.warn { border-top-color: #d97706; }
  .kpi-card.danger { border-top-color: #dc2626; }
  .kpi-label {
    font-size: 7.2pt; text-transform: uppercase; letter-spacing: 0.05em;
    color: #64748b; font-weight: 700;
  }
  .kpi-val { font-size: 15pt; font-weight: 700; color: #0f172a; margin: 2px 0; }
  .kpi-sub { font-size: 7.3pt; color: #475569; }
  h2 {
    font-size: 10.6pt; color: #0f172a; margin: 6px 0 4px 0;
    border-left: 3.5px solid #0f766e; padding-left: 7px;
  }
  .chart-box {
    border: 1px solid #e2e8f0; border-radius: 5px; padding: 6px 8px;
    background: #ffffff; margin-bottom: 8px; text-align: center;
  }
  .chart-box img { width: 100%; height: auto; display: block; }
  .chart-caption {
    margin-top: 5px; padding-top: 5px; border-top: 1px dashed #cbd5e1;
    font-size: 7.9pt; line-height: 1.35; color: #334155; text-align: left;
  }
  .callout {
    background: #f0fdfa; border: 1px solid #99f6e4; border-left: 4px solid #0f766e;
    border-radius: 4px; padding: 7px 10px; margin-top: 6px; font-size: 8.4pt;
  }
  .callout strong { color: #0f172a; }
  table.summary-tbl {
    width: 100%; border-collapse: collapse; font-size: 8pt;
    margin-top: 5px; margin-bottom: 8px;
  }
  table.summary-tbl th {
    background: #0f172a; color: #ffffff; text-align: left;
    padding: 4px 7px; font-weight: 600;
  }
  table.summary-tbl td { padding: 4px 7px; border-bottom: 1px solid #e2e8f0; }
  table.summary-tbl tr:nth-child(even) td { background: #f8fafc; }
  .footer-note {
    margin-top: 7px; font-size: 7.2pt; color: #64748b;
    border-top: 1px solid #cbd5e1; padding-top: 4px;
  }
</style>
</head>
<body>

<div class="header-bar">
  <div>
    <div class="eyebrow">County of Hawaiʻi • OSCER & Vibrant Hawaiʻi Resilience Hub Network</div>
    <h1 class="auto-fit-title">{{ meta.display_name }}</h1>
  </div>
  <div class="meta-right">
    <div><strong>Logger Serial:</strong> {{ meta.serial_number }}</div>
    <div><strong>Region:</strong> {{ meta.public_region_label }}</div>
  </div>
</div>

<div class="meta-strip">
  <strong>Active On-Site Window:</strong> {{ stats.start_date }} to {{ stats.end_date }}
  ({{ stats.days_monitored }} days • {{ stats.clean_intervals }} 15-min logs)&nbsp;|&nbsp;
  <strong>Elevation:</strong> {{ stats.elev_ft }} ft ({{ stats.elev_m }} m • {{ stats.pressure_hpa }} hPa)&nbsp;|&nbsp;
  <strong>Mounting:</strong> {{ meta.micro_exposure }}
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-label">Peak Air Temp</div>
    <div class="kpi-val">{{ stats.peak_temp_f }}°F</div>
    <div class="kpi-sub">Mean: {{ stats.mean_temp_f }}°F (Min {{ stats.min_temp_f }}°F)</div>
  </div>
  <div class="kpi-card danger">
    <div class="kpi-label">Peak Heat Index</div>
    <div class="kpi-val">{{ stats.peak_hi_f }}°F</div>
    <div class="kpi-sub">Humidity boost: +{{ stats.max_hi_boost_f }}°F max</div>
  </div>
  <div class="kpi-card warn">
    <div class="kpi-label">Caution (≥80°F HI)</div>
    <div class="kpi-val">{{ stats.hrs_caution_80 }} hrs</div>
    <div class="kpi-sub">{{ stats.pct_caution_80 }}% of monitored hours</div>
  </div>
  <div class="kpi-card danger">
    <div class="kpi-label">Extreme Caution (≥90°F)</div>
    <div class="kpi-val">{{ stats.hrs_extreme_90 }} hrs</div>
    <div class="kpi-sub">Danger (≥103°F): {{ stats.hrs_danger_103 }} hrs</div>
  </div>
</div>

<h2>Nighttime Cooling Deficit & Sleep Recovery Profile (6:00 PM – 6:00 AM HST)</h2>
<div class="chart-box">
  <img src="data:image/png;base64,{{ charts.night_curve_b64 }}" alt="Nighttime Cooling Deficit Curve">
  <div class="chart-caption"><strong>How to Read This Chart:</strong> {{ captions.nighttime_caption }}</div>
</div>

<div class="callout">
  <strong>Sleep Health & Ventilation Guidance ({{ stats.cooling_classification }}):</strong>
  Between sunset (6:00 PM) and 3:00 AM, your site's average Heat Index dropped by
  <strong>{{ stats.drop_6pm_to_3am_f }}°F</strong> (reaching <strong>{{ stats.hi_3am_f }}°F</strong>
  with <strong>{{ stats.rh_3am_pct }}% RH</strong> at 3:00 AM). Overnight conditions (10:00 PM – 6:00 AM)
  remained above the 75°F stifling-sleep threshold during <strong>{{ stats.pct_night_above_75 }}%</strong>
  of nighttime hours. {{ stats.ventilation_recommendation }}
</div>

<div class="footer-note">
  Page 1 of 2 • Prepared by County of Hawaiʻi OSCER for participating Vibrant Hawaiʻi Resilience Hubs (vibranthawaii.org/hawaiihubs). Cohort scorecards are shared across participating hubs for peer comparison; exact residential coordinates are excluded from all public datasets.
</div>

<div class="page-break"></div>

<div class="header-bar">
  <div>
    <div class="eyebrow">Microclimate Context & Altitude Psychrometrics</div>
    <h1 class="auto-fit-title">{{ meta.display_name }} vs. Island Cohort</h1>
  </div>
  <div class="meta-right">
    <div><strong>Site ID:</strong> {{ meta.site_id }}</div>
    <div><strong>Barometric Pressure:</strong> {{ stats.pressure_hpa }} hPa</div>
  </div>
</div>

<h2>Where Your Microclimate Sat Relative to the 2026 Island Distribution</h2>
<div class="chart-box">
  <img src="data:image/png;base64,{{ charts.island_context_b64 }}" alt="Site vs Island Context">
  <div class="chart-caption"><strong>How to Read This Chart:</strong> {{ captions.cohort_caption }}</div>
</div>

<h2>Monthly Thermal & Elevation-Corrected Psychrometric Breakdown</h2>
<table class="summary-tbl">
  <thead>
    <tr>
      <th>Month (2026)</th>
      <th>Mean Temp (°F)</th>
      <th>Peak Temp (°F)</th>
      <th>Mean RH (%)</th>
      <th>Mean HI (°F)</th>
      <th>Peak HI (°F)</th>
      <th>Mean Wet-Bulb (°F)</th>
      <th>Hours ≥80°F HI</th>
      <th>Hours ≥90°F HI</th>
    </tr>
  </thead>
  <tbody>
    {% for row in monthly_rows %}
    <tr>
      <td><strong>{{ row.month }}</strong></td>
      <td>{{ row.mean_temp_f }}</td>
      <td>{{ row.max_temp_f }}</td>
      <td>{{ row.mean_rh }}%</td>
      <td>{{ row.mean_hi_f }}</td>
      <td>{{ row.max_hi_f }}</td>
      <td>{{ row.mean_tw_f }}</td>
      <td>{{ row.hrs_80 }}</td>
      <td>{{ row.hrs_90 }}</td>
    </tr>
    {% endfor %}
  </tbody>
</table>

<div class="callout">
  <strong>Why Elevation-Corrected Psychrometrics Matter at {{ stats.elev_ft }} ft:</strong>
  Standard sea-level summaries assume 1013.25 hPa atmospheric pressure. Correcting for your local barometric pressure
  (<strong>{{ stats.pressure_hpa }} hPa</strong>) yields a true peak thermodynamic wet-bulb temperature of
  <strong>{{ stats.peak_tw_f }}°F</strong> ({{ stats.peak_tw_c }}°C) and a mean water vapor mixing ratio of
  <strong>{{ stats.mean_mixing_ratio }} g/kg</strong>, separating real evaporative heat stress from dry-bulb temperature spikes.
</div>

<div class="footer-note">
  Page 2 of 2 • Accompanying clean time-series file: <strong>{{ meta.site_id }}_Heat_Data_2026.csv</strong> (ISO-8601 HST timestamps, transit-scrubbed, calibrated Temp, RH, Heat Index, and Wet-Bulb). Shared across Vibrant Hawaiʻi Resilience Hub coordinators; neighboring sites use anonymized regional labels.
</div>

<script>
function fitTextToWidth(el, maxPx, minPx = 11, stepPx = 0.5) {
  if (!el) return;
  let size = maxPx;
  el.style.fontSize = `${size}px`;
  while (el.scrollWidth > el.clientWidth && size > minPx) {
    size = Math.max(minPx, Number((size - stepPx).toFixed(2)));
    el.style.fontSize = `${size}px`;
  }
}

function fitAllTitles() {
  document.querySelectorAll(".auto-fit-title").forEach((el) => {
    fitTextToWidth(el, 21, 11, 0.5);
  });
}

fitAllTitles();
window.addEventListener("beforeprint", fitAllTitles);
</script>

</body>
</html>
"""

    def __init__(self, force_backend: Optional[str] = None) -> None:
        """Initializes Jinja2 template and ordered PDF backend chain.

        Args:
            force_backend: Optional explicit backend ('chromium', 'weasyprint',
                or 'matplotlib').
        """
        self.env = jinja2.Environment(autoescape=True)
        self.template = self.env.from_string(self.HTML_TEMPLATE)
        self.backends: list[BaseScorecardBackend] = self._build_backends(
            force_backend
        )

    @staticmethod
    def _build_backends(
        force_backend: Optional[str],
    ) -> list[BaseScorecardBackend]:
        """Constructs prioritized backend chain without requiring GTK on Windows.

        Args:
            force_backend: Optional backend selector override.

        Returns:
            Ordered list of PDF rendering backends to try.
        """
        if force_backend == "matplotlib":
            return [MatplotlibPdfBackend()]

        chain: list[BaseScorecardBackend] = []
        browser_path = ChromiumHeadlessBackend.discover_browser()
        if browser_path is not None and force_backend in (None, "chromium"):
            chain.append(ChromiumHeadlessBackend(browser_path))

        if force_backend in (None, "weasyprint"):
            try:
                import weasyprint  # pylint: disable=import-outside-toplevel
                chain.append(WeasyPrintBackend(weasyprint))
            except (ImportError, OSError):
                pass

        chain.append(MatplotlibPdfBackend())
        return chain

    @staticmethod
    def _build_chart_captions(
        display_name: str,
        kpis: dict[str, object],
        target_site_id: str,
        cohort_df: pd.DataFrame,
    ) -> dict[str, str]:
        """Builds two-sentence explanations for both scorecard charts.

        Args:
            display_name: Human-readable host or resilience hub title.
            kpis: Site KPI dictionary returned by ``_compute_site_kpis``.
            target_site_id: Identifier for the active site in ``cohort_df``.
            cohort_df: Island-wide cohort summary DataFrame.

        Returns:
            Dictionary with ``nighttime_caption`` and ``cohort_caption`` keys.
        """
        nighttime_caption: str = (
            f"The solid red curve tracks {display_name}'s average hourly "
            "Heat Index (with the shaded teal band showing the middle 50% of "
            "days) against dry-bulb temperature (dashed blue) and the "
            "islandwide cohort median (dash-dot gray) from noon through "
            "11:00 AM. Where the red curve stays above the 75°F dashed "
            "sleep-comfort line inside the shaded 6:00 PM–6:00 AM nighttime "
            f"window ({kpis['pct_night_above_75']}% of overnight hours here), "
            "lingering heat and humidity slow passive nocturnal recovery."
        )

        ordered = cohort_df.sort_values(
            "mean_hi_f", ascending=True
        ).reset_index(drop=True)
        matches = ordered.index[ordered["site_id"] == target_site_id].tolist()
        rank_num: int = matches[0] + 1 if matches else 1
        cohort_size: int = len(ordered)

        cohort_caption: str = (
            f"The left panel ranks all {cohort_size} monitored Vibrant "
            "Hawaiʻi cohort hubs from coolest to warmest campaign mean Heat "
            "Index (bars) alongside single-hour peak Heat Index (dots), "
            f"placing {display_name} at #{rank_num} of {cohort_size} "
            f"(peak {kpis['peak_hi_f']}°F HI). The right panel compares the "
            "share of overnight hours (10:00 PM–6:00 AM) at or above 75°F HI "
            f"({kpis['pct_night_above_75']}% at this hub), highlighting how "
            "coastal and leeward hubs retain overnight warmth compared to "
            "higher-elevation mauka sites."
        )
        return {
            "nighttime_caption": nighttime_caption,
            "cohort_caption": cohort_caption,
        }

    def render_pdf(
        self,
        site_df: pd.DataFrame,
        meta_row: pd.Series,
        cohort_summary_df: pd.DataFrame,
        cohort_hourly_hi: pd.DataFrame,
        output_pdf_path: Path,
    ) -> str:
        """Compiles the 2-page PDF scorecard across the fallback backend chain.

        Args:
            site_df: Enriched time-series DataFrame for a single site.
            meta_row: Manifest metadata Series for the target site.
            cohort_summary_df: Island-wide cohort summary DataFrame.
            cohort_hourly_hi: Hourly Heat Index matrix across cohort sites.
            output_pdf_path: Destination file path for the PDF scorecard.

        Returns:
            Identifier string naming the PDF backend that succeeded.

        Raises:
            RuntimeError: If every configured PDF backend fails.
        """
        ts = pd.to_datetime(site_df["timestamp_iso"])
        work = site_df.copy()
        work["ts"] = ts
        work["hour"] = ts.dt.hour
        work["month_str"] = ts.dt.strftime("%Y-%m (%b)")

        display_name = str(meta_row["display_name"])
        site_id = str(meta_row["site_id"])

        stats = self._compute_site_kpis(work)
        monthly_rows = self._compute_monthly_table(work)
        captions = self._build_chart_captions(
            display_name=display_name,
            kpis=stats,
            target_site_id=site_id,
            cohort_df=cohort_summary_df,
        )

        fig_night = self._build_nighttime_cooling_fig(
            work, cohort_hourly_hi, display_name
        )
        fig_context = self._build_island_context_fig(
            site_id,
            display_name,
            cohort_summary_df,
        )
        night_b64 = self._fig_to_base64(fig_night)
        context_b64 = self._fig_to_base64(fig_context)

        html_str = self.template.render(
            meta=meta_row.to_dict(),
            stats=stats,
            captions=captions,
            monthly_rows=monthly_rows,
            charts={
                "night_curve_b64": night_b64,
                "island_context_b64": context_b64,
            },
        )

        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "work": work,
            "meta_row": meta_row,
            "stats": stats,
            "captions": captions,
            "monthly_rows": monthly_rows,
            "cohort_summary_df": cohort_summary_df,
            "cohort_hourly_hi": cohort_hourly_hi,
        }

        for backend in self.backends:
            try:
                engine_used = backend.write_pdf(
                    html_str=html_str,
                    output_pdf_path=output_pdf_path,
                    fallback_payload=payload,
                )
                return engine_used
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning(
                    "PDF backend %s failed for %s (%s); trying next backend.",
                    backend.__class__.__name__,
                    output_pdf_path.name,
                    exc,
                )
        raise RuntimeError(f"All PDF backends failed for {output_pdf_path.name}.")

    @staticmethod
    def _compute_site_kpis(work: pd.DataFrame) -> dict[str, object]:
        """Calculates top-level scorecard KPIs and tailored sleep guidance.

        Args:
            work: Enriched single-site DataFrame with ts and hour columns.

        Returns:
            Dictionary of formatted KPI strings for template/plot rendering.
        """
        total_hrs = len(work) * 0.25
        hrs_80 = float((work["heat_index_f"] >= 80.0).sum() * 0.25)
        hrs_90 = float((work["heat_index_f"] >= 90.0).sum() * 0.25)
        hrs_103 = float((work["heat_index_f"] >= 103.0).sum() * 0.25)

        hr_grp = work.groupby("hour")[["temp_f", "heat_index_f", "rh_pct"]].mean()
        hi_6pm = float(hr_grp.loc[18, "heat_index_f"])
        hi_3am = float(hr_grp.loc[3, "heat_index_f"])
        rh_3am = float(hr_grp.loc[3, "rh_pct"])
        drop_6pm_3am = hi_6pm - hi_3am

        night_slice = work[(work["hour"] >= 22) | (work["hour"] <= 5)]
        pct_night_75 = float(
            (night_slice["heat_index_f"] >= 75.0).mean() * 100.0
        )

        if pct_night_75 >= 40.0 or hi_3am >= 75.5:
            classification = "Persistent Nighttime Heat & Humidity Retention"
            rec = (
                "Outdoor air stays warm and moisture-laden past midnight. "
                "Relying on passive window opening alone after sunset leaves "
                "indoor spaces muggy; pair continuous ceiling/whole-room air "
                "movement with targeted dehumidification during peak "
                "late-summer weeks."
            )
        elif rh_3am >= 88.0 and drop_6pm_3am < 4.5:
            classification = (
                "High Overnight Humidity Cushion (Slow Radiative Drop)"
            )
            rec = (
                "Temperatures cool moderately after dark, but near-saturated "
                "humidity (>88% RH) slows evaporative cooling. Prioritize "
                "cross-ventilation and overhead fan airflow to prevent "
                "moisture buildup under eaves and sleeping areas."
            )
        else:
            classification = "Effective Nocturnal Thermal Recovery"
            rec = (
                "Your microclimate sheds daytime heat reliably after sunset. "
                "Flushing indoor heat via evening cross-ventilation between "
                "6:00 PM and 10:00 PM effectively resets indoor sleeping "
                "temperatures."
            )

        elev_m = float(work["elevation_m"].iloc[0])
        hi_boost = float((work["heat_index_f"] - work["temp_f"]).max())

        return {
            "start_date": work["ts"].min().strftime("%b %d, %Y"),
            "end_date": work["ts"].max().strftime("%b %d, %Y"),
            "days_monitored": f"{total_hrs / 24.0:.1f}",
            "clean_intervals": f"{len(work):,}",
            "elev_m": f"{elev_m:.0f}",
            "elev_ft": f"{elev_m * METERS_TO_FEET:.0f}",
            "pressure_hpa": f"{work['barometric_pressure_hpa'].iloc[0]:.1f}",
            "peak_temp_f": f"{work['temp_f'].max():.1f}",
            "mean_temp_f": f"{work['temp_f'].mean():.1f}",
            "min_temp_f": f"{work['temp_f'].min():.1f}",
            "peak_hi_f": f"{work['heat_index_f'].max():.1f}",
            "max_hi_boost_f": f"{max(0.0, hi_boost):.1f}",
            "hrs_caution_80": f"{hrs_80:.1f}",
            "pct_caution_80": f"{(hrs_80 / total_hrs) * 100.0:.1f}",
            "hrs_extreme_90": f"{hrs_90:.1f}",
            "hrs_danger_103": f"{hrs_103:.1f}",
            "drop_6pm_to_3am_f": f"{drop_6pm_3am:.1f}",
            "hi_3am_f": f"{hi_3am:.1f}",
            "rh_3am_pct": f"{rh_3am:.0f}",
            "pct_night_above_75": f"{pct_night_75:.1f}",
            "cooling_classification": classification,
            "ventilation_recommendation": rec,
            "peak_tw_f": f"{work['wet_bulb_f'].max():.1f}",
            "peak_tw_c": f"{work['wet_bulb_c'].max():.1f}",
            "mean_mixing_ratio": f"{work['mixing_ratio_g_kg'].mean():.1f}",
        }

    @staticmethod
    def _compute_monthly_table(work: pd.DataFrame) -> list[dict[str, str]]:
        """Builds monthly thermal summary rows for Page 2.

        Args:
            work: Enriched single-site DataFrame with month_str column.

        Returns:
            List of formatted monthly metric dictionaries.
        """
        rows: list[dict[str, str]] = []
        for month_label, grp in work.groupby("month_str", sort=True):
            rows.append(
                {
                    "month": str(month_label),
                    "mean_temp_f": f"{grp['temp_f'].mean():.1f}",
                    "max_temp_f": f"{grp['temp_f'].max():.1f}",
                    "mean_rh": f"{grp['rh_pct'].mean():.1f}",
                    "mean_hi_f": f"{grp['heat_index_f'].mean():.1f}",
                    "max_hi_f": f"{grp['heat_index_f'].max():.1f}",
                    "mean_tw_f": f"{grp['wet_bulb_f'].mean():.1f}",
                    "hrs_80": f"{(grp['heat_index_f'] >= 80.0).sum() * 0.25:.1f}",
                    "hrs_90": f"{(grp['heat_index_f'] >= 90.0).sum() * 0.25:.1f}",
                }
            )
        return rows

    @staticmethod
    def _build_nighttime_cooling_fig(
        work: pd.DataFrame,
        cohort_hourly_hi: pd.DataFrame,
        display_name: str,
    ) -> plt.Figure:
        """Creates the 12 PM -> Midnight -> 11 AM Nighttime Cooling Deficit plot.

        Args:
            work: Enriched single-site DataFrame with hour column.
            cohort_hourly_hi: Hourly Heat Index matrix across cohort sites.
            display_name: Human-readable site title for chart heading.

        Returns:
            Rendered Matplotlib Figure object.
        """
        hour_order = list(range(12, 24)) + list(range(0, 12))
        x_idx = np.arange(24)
        x_labels = [
            "12p", "1p", "2p", "3p", "4p", "5p",
            "6p", "7p", "8p", "9p", "10p", "11p",
            "12a", "1a", "2a", "3a", "4a", "5a",
            "6a", "7a", "8a", "9a", "10a", "11a",
        ]

        grp = work.groupby("hour")["heat_index_f"]
        site_mean = grp.mean().reindex(hour_order).to_numpy()
        site_q25 = grp.quantile(0.25).reindex(hour_order).to_numpy()
        site_q75 = grp.quantile(0.75).reindex(hour_order).to_numpy()
        site_temp = (
            work.groupby("hour")["temp_f"].mean().reindex(hour_order).to_numpy()
        )
        island_med = (
            cohort_hourly_hi.median(axis=1).reindex(hour_order).to_numpy()
        )

        fig, ax = plt.subplots(figsize=(7.4, 3.35), dpi=220)
        ax.axvspan(
            6,
            18,
            color="#0f172a",
            alpha=0.06,
            label="Nighttime Window (6 PM – 6 AM)",
        )
        ax.axhline(
            80.0,
            color="#d97706",
            linestyle=":",
            linewidth=1.1,
            label="NWS Caution (80°F HI)",
        )
        ax.axhline(
            75.0,
            color="#64748b",
            linestyle="--",
            linewidth=0.9,
            label="Sleep Comfort Ref (75°F)",
        )
        ax.fill_between(
            x_idx,
            site_q25,
            site_q75,
            color="#0f766e",
            alpha=0.18,
            label="Site IQR (25th–75th pct)",
        )
        ax.plot(
            x_idx,
            island_med,
            color="#475569",
            linestyle="-.",
            linewidth=1.5,
            label="Island Cohort Median HI",
        )
        ax.plot(
            x_idx,
            site_temp,
            color="#0284c7",
            linestyle="--",
            linewidth=1.3,
            label="Site Dry-Bulb Temp (°F)",
        )
        ax.plot(
            x_idx,
            site_mean,
            color="#dc2626",
            linewidth=2.3,
            marker="o",
            markersize=3.5,
            label="Site Mean Heat Index (°F)",
        )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_labels, fontsize=7.5)
        ax.set_ylabel("Temp / Heat Index (°F)", fontsize=8.5, fontweight="bold")
        title_artist = ax.set_title(
            f"Diurnal Cycle & Nighttime Heat Retention — {display_name}",
            fontsize=9.5,
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=6.8, ncol=2, framealpha=0.92)
        fig.tight_layout()
        fit_matplotlib_text_width(
            title_artist, max_width_px=fig.bbox.width * 0.92, min_fontsize=7.0
        )
        return fig

    @staticmethod
    def _build_island_context_fig(
        target_site_id: str,
        display_name: str,
        cohort_df: pd.DataFrame,
    ) -> plt.Figure:
        """Creates the anonymized Island Cohort distribution comparison figure.

        Args:
            target_site_id: Site ID highlighted in the cohort comparison.
            display_name: Human-readable site title for figure suptitle.
            cohort_df: Island-wide cohort summary DataFrame.

        Returns:
            Rendered Matplotlib Figure object.
        """
        ordered = cohort_df.sort_values(
            "mean_hi_f", ascending=True
        ).reset_index(drop=True)
        labels = [
            f"★ YOUR SITE ({row['public_region_label']})"
            if row["site_id"] == target_site_id
            else f"Site {idx + 1:02d} ({row['public_region_label']})"
            for idx, (_, row) in enumerate(ordered.iterrows())
        ]
        bar_colors = [
            "#dc2626" if row["site_id"] == target_site_id else "#94a3b8"
            for _, row in ordered.iterrows()
        ]
        night_colors = [
            "#0f766e" if row["site_id"] == target_site_id else "#cbd5e1"
            for _, row in ordered.iterrows()
        ]

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(7.4, 3.15), dpi=220, sharey=True
        )
        y_pos = np.arange(len(ordered))

        ax1.barh(y_pos, ordered["mean_hi_f"], color=bar_colors, height=0.62)
        ax1.scatter(
            ordered["peak_hi_f"],
            y_pos,
            color="#7f1d1d",
            zorder=4,
            s=22,
            label="Peak Heat Index (°F)",
        )
        ax1.axvline(80.0, color="#d97706", linestyle=":", linewidth=1.1)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels, fontsize=7.3)
        ax1.set_xlim(65, max(122.0, float(ordered["peak_hi_f"].max()) + 4.0))
        ax1.set_xlabel(
            "Mean Bar / Peak Dot HI (°F)", fontsize=8, fontweight="bold"
        )
        ax1.set_title(
            "Day & Full-Campaign Heat Index", fontsize=8.8, fontweight="bold"
        )
        ax1.grid(axis="x", linestyle="--", alpha=0.35)
        ax1.legend(loc="lower right", fontsize=6.8)

        ax2.barh(
            y_pos, ordered["pct_night_hi_75"], color=night_colors, height=0.62
        )
        ax2.set_xlim(0, 100)
        ax2.set_xlabel(
            "% Night Hours (10p–6a) >= 75°F HI", fontsize=8, fontweight="bold"
        )
        ax2.set_title(
            "Overnight Stifling-Heat Frequency", fontsize=8.8, fontweight="bold"
        )
        ax2.grid(axis="x", linestyle="--", alpha=0.35)

        suptitle_artist = fig.suptitle(
            f"Anonymized Island-Wide Microclimate Comparison ({display_name})",
            fontsize=9.3,
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout()
        fit_matplotlib_text_width(
            suptitle_artist,
            max_width_px=fig.bbox.width * 0.94,
            min_fontsize=7.0,
        )
        return fig

    @staticmethod
    def _fig_to_base64(fig: plt.Figure) -> str:
        """Encodes a Matplotlib figure as a base64 PNG string and closes it.

        Args:
            fig: Matplotlib Figure instance to encode.

        Returns:
            ASCII base64-encoded PNG image string.
        """
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def run_phase1_thermal_metrics(
    workspace: ProjectWorkspace,
    pdf_backend: Optional[str] = None,
) -> pd.DataFrame:
    """Enriches clean host CSVs with psychrometrics and renders 2-page PDFs.

    Args:
        workspace: Resolved ProjectWorkspace containing canonical directories.
        pdf_backend: Optional override ('chromium', 'weasyprint', 'matplotlib').

    Returns:
        Site-level summary DataFrame saved to
        02_Processed_Data/02_site_thermal_summary.csv.

    Raises:
        FileNotFoundError: If no cleaned *_Heat_Data_2026.csv files exist.
    """
    manifest_df = pd.read_csv(
        workspace.manifest_path, dtype={"serial_number": str}
    )
    meta_by_site = {
        str(row["site_id"]).strip(): row for _, row in manifest_df.iterrows()
    }

    host_csvs = sorted(workspace.host_packets_dir.glob("*_Heat_Data_2026.csv"))
    if not host_csvs:
        raise FileNotFoundError(
            f"No *_Heat_Data_2026.csv files found in "
            f"{workspace.host_packets_dir}. "
            "Run 01_ingest_and_truncate.py first."
        )

    enriched_by_site: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict[str, object]] = []
    hourly_hi_dict: dict[str, pd.Series] = {}

    for csv_path in host_csvs:
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        site_id = str(df["site_id"].iloc[0]).strip()
        enriched = PsychrometricCalculator.enrich_dataframe(df)
        enriched.to_csv(csv_path, index=False, encoding="utf-8")
        enriched_by_site[site_id] = enriched

        ts = pd.to_datetime(enriched["timestamp_iso"])
        hours = ts.dt.hour
        hourly_hi = enriched.groupby(hours)["heat_index_f"].mean()
        hourly_hi_dict[site_id] = hourly_hi

        night_mask = (hours >= 22) | (hours <= 5)
        meta_row = meta_by_site.get(site_id)
        pub_label = (
            str(meta_row["public_region_label"])
            if meta_row is not None
            else str(enriched["public_region_label"].iloc[0])
        )

        summary_rows.append(
            {
                "serial_number": str(enriched["serial_number"].iloc[0]),
                "site_id": site_id,
                "public_region_label": pub_label,
                "elevation_m": float(enriched["elevation_m"].iloc[0]),
                "barometric_pressure_hpa": float(
                    enriched["barometric_pressure_hpa"].iloc[0]
                ),
                "clean_rows": len(enriched),
                "mean_temp_f": round(float(enriched["temp_f"].mean()), 2),
                "peak_temp_f": round(float(enriched["temp_f"].max()), 2),
                "min_temp_f": round(float(enriched["temp_f"].min()), 2),
                "mean_rh_pct": round(float(enriched["rh_pct"].mean()), 2),
                "mean_hi_f": round(float(enriched["heat_index_f"].mean()), 2),
                "peak_hi_f": round(float(enriched["heat_index_f"].max()), 2),
                "mean_wet_bulb_f": round(
                    float(enriched["wet_bulb_f"].mean()), 2
                ),
                "peak_wet_bulb_f": round(
                    float(enriched["wet_bulb_f"].max()), 2
                ),
                "hrs_caution_80f": round(
                    float((enriched["heat_index_f"] >= 80.0).sum() * 0.25), 2
                ),
                "hrs_extreme_caution_90f": round(
                    float((enriched["heat_index_f"] >= 90.0).sum() * 0.25), 2
                ),
                "hrs_danger_103f": round(
                    float((enriched["heat_index_f"] >= 103.0).sum() * 0.25), 2
                ),
                "drop_6pm_to_3am_hi_f": round(
                    float(hourly_hi.loc[18] - hourly_hi.loc[3]), 2
                ),
                "pct_night_hi_75": round(
                    float(
                        (
                            enriched.loc[night_mask, "heat_index_f"] >= 75.0
                        ).mean()
                        * 100.0
                    ),
                    2,
                ),
            }
        )

    cohort_summary_df = pd.DataFrame(summary_rows)
    cohort_hourly_hi = pd.DataFrame(hourly_hi_dict)

    summary_csv_path = workspace.processed_dir / "02_site_thermal_summary.csv"
    cohort_summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8")

    renderer = HostScorecardRenderer(force_backend=pdf_backend)
    for site_id, enriched_df in enriched_by_site.items():
        meta_row = meta_by_site[site_id]
        pdf_path = (
            workspace.scorecards_dir
            / f"{site_id}_Executive_Heat_Scorecard_2026.pdf"
        )
        engine = renderer.render_pdf(
            site_df=enriched_df,
            meta_row=meta_row,
            cohort_summary_df=cohort_summary_df,
            cohort_hourly_hi=cohort_hourly_hi,
            output_pdf_path=pdf_path,
        )
        LOGGER.info(
            "Rendered 2-page PDF scorecard: %s (engine=%s)",
            pdf_path.name,
            engine,
        )

    return cohort_summary_df


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point using ProjectWorkspace path resolution.

    Args:
        argv: Optional CLI argument list for programmatic or notebook runs.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Phase 1 Psychrometrics & 2-Page Host PDF Scorecard Generator."
        )
    )
    parser.add_argument(
        "--clean-dir",
        type=Path,
        default=None,
        help="Optional override for cleaned host CSV directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional override for site_manifest.csv path.",
    )
    parser.add_argument(
        "--scorecard-dir",
        type=Path,
        default=None,
        help="Optional override for PDF scorecard output directory.",
    )
    parser.add_argument(
        "--pdf-backend",
        choices=["chromium", "weasyprint", "matplotlib"],
        default=None,
        help=(
            "Optional PDF engine override "
            "(auto-selects Edge/Chrome -> WeasyPrint -> Matplotlib)."
        ),
    )
    args, _ = parser.parse_known_args(argv)

    anchor_file: Optional[Path] = (
        Path(__file__).resolve() if "__file__" in globals() else None
    )
    workspace = ProjectWorkspace.resolve(
        anchor_file=anchor_file,
        manifest_override=args.manifest,
        clean_dir_override=args.clean_dir,
        scorecard_dir_override=args.scorecard_dir,
    )
    summary_df = run_phase1_thermal_metrics(
        workspace=workspace,
        pdf_backend=args.pdf_backend,
    )
    print("\n=== PHASE 1 SITE THERMAL & PSYCHROMETRIC SUMMARY ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
