"""Phase 1/2 Final Report Compiler: OSCER 2026 Hawai'i Island Heat Assessment.

Reads the vetted CSV outputs from 02_Processed_Data/, embeds the generated PNG
figures from 04_Outputs/figures/, merges the editable narrative sections from
00_Config/report_narrative.md, and compiles a publication-ready executive PDF
(04_Outputs/OSCER_2026_Hawaii_Island_Heat_Assessment.pdf) via headless Chrome/Edge
with a pure-Python Matplotlib PdfPages fallback.
"""

from __future__ import annotations

import argparse
import base64
import html
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Optional

import jinja2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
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
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("fontTools").setLevel(logging.WARNING)
LOGGER = logging.getLogger(__name__)


class IslandReportBuilder:
    """Compiles the multi-section 2026 Hawai'i Island Heat Assessment PDF."""

    REPORT_HTML_TEMPLATE: str = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  @page {
    size: letter portrait;
    margin: 0.52in 0.55in 0.56in 0.55in;
    @bottom-left {
      content: "County of Hawaiʻi • OSCER 2026 Outdoor Heat Assessment";
      font-size: 7.5pt;
      color: #64748b;
    }
    @bottom-right {
      content: "Page " counter(page) " of " counter(pages);
      font-size: 7.5pt;
      color: #64748b;
    }
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", Arial, sans-serif;
    color: #1e293b;
    font-size: 9.6pt;
    line-height: 1.45;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
  .cover {
    border-top: 6px solid #0f766e;
    padding-top: 22px;
    margin-bottom: 20px;
  }
  .eyebrow {
    font-size: 8pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #0f766e;
    margin-bottom: 6px;
  }
  h1 {
    font-size: 21pt;
    line-height: 1.18;
    color: #0f172a;
    margin-bottom: 8px;
  }
  .subtitle {
    font-size: 11pt;
    color: #475569;
    margin-bottom: 16px;
  }
  .meta-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 8.6pt;
    color: #334155;
    margin-bottom: 18px;
  }
  .kpi-row {
    display: flex;
    gap: 10px;
    margin-bottom: 18px;
  }
  .kpi {
    flex: 1;
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-top: 3.5px solid #0f766e;
    border-radius: 5px;
    padding: 9px 10px;
  }
  .kpi.warn { border-top-color: #d97706; }
  .kpi.alert { border-top-color: #dc2626; }
  .kpi-lbl {
    font-size: 7.2pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748b;
  }
  .kpi-num {
    font-size: 15pt;
    font-weight: 700;
    color: #0f172a;
    margin: 3px 0 2px 0;
  }
  .kpi-sub { font-size: 7.4pt; color: #475569; }
  .section-break { page-break-before: always; break-before: page; }
  h2 {
    font-size: 13pt;
    color: #0f172a;
    border-bottom: 2px solid #0f766e;
    padding-bottom: 4px;
    margin: 14px 0 9px 0;
    page-break-after: avoid;
    break-after: avoid;
  }
  h3 {
    font-size: 10.4pt;
    color: #0f766e;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
    break-after: avoid;
  }
  p { margin-bottom: 8px; orphans: 3; widows: 3; }
  ul { margin: 4px 0 10px 18px; }
  li { margin-bottom: 4px; }
  .fig-card {
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px;
    margin: 10px 0 12px 0;
    background: #ffffff;
    page-break-inside: avoid;
    break-inside: avoid;
    text-align: center;
  }
  .fig-card img {
    max-width: 100%;
    max-height: 3.15in;
    width: auto;
    height: auto;
    display: inline-block;
  }
  .fig-cap {
    font-size: 7.8pt;
    color: #475569;
    margin-top: 5px;
    text-align: left;
  }
  table.data-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.6pt;
    margin: 8px 0 12px 0;
  }
  table.data-tbl th {
    background: #0f172a;
    color: #ffffff;
    padding: 5px 6px;
    text-align: left;
    font-weight: 600;
  }
  table.data-tbl td {
    padding: 4.5px 6px;
    border-bottom: 1px solid #e2e8f0;
  }
  table.data-tbl tr:nth-child(even) td { background: #f8fafc; }
  table.data-tbl tr { page-break-inside: avoid; break-inside: avoid; }
</style>
</head>
<body>

<div class="cover">
  <div class="eyebrow">County of Hawaiʻi • Office of Sustainability, Climate, Equity, and Resilience (OSCER)</div>
  <h1>2026 Hawaiʻi Island Outdoor Heat & Resilience Assessment</h1>
  <div class="subtitle">Stationary HOBO Microclimate Monitoring, Elevation-Corrected Psychrometrics, & Hawaiʻi Mesonet Ground-Truthing</div>

  <div class="meta-box">
    <strong>Active Monitored Sites:</strong> {{ kpis.active_sites }} of {{ kpis.total_manifest_sites }} manifest loggers ({{ kpis.pending_sites }} pending)  | 
    <strong>Master Hourly Rows:</strong> {{ kpis.hourly_rows }}  | 
    <strong>Simultaneous Overlap:</strong> {{ kpis.overlap_window }} ({{ kpis.overlap_days }} days)
  </div>

  <div class="kpi-row">
    <div class="kpi">
      <div class="kpi-lbl">Overlap Temp Span</div>
      <div class="kpi-num">{{ kpis.min_mean_t }}°F – {{ kpis.max_mean_t }}°F</div>
      <div class="kpi-sub">108-day site mean dry-bulb</div>
    </div>
    <div class="kpi alert">
      <div class="kpi-lbl">Highest Campaign HI</div>
      <div class="kpi-num">{{ kpis.max_peak_hi }}°F</div>
      <div class="kpi-sub">{{ kpis.max_peak_hi_site }}</div>
    </div>
    <div class="kpi warn">
      <div class="kpi-lbl">Max Night ≥75°F HI</div>
      <div class="kpi-num">{{ kpis.max_night_pct }}%</div>
      <div class="kpi-sub">{{ kpis.max_night_site_short }} (10 PM–6 AM)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Night HI Lapse Rate</div>
      <div class="kpi-num">{{ kpis.night_hi_lapse }}°F</div>
      <div class="kpi-sub">Per 1,000 ft (R² = {{ kpis.night_hi_r2 }})</div>
    </div>
  </div>
</div>

{{ narrative_html | safe }}

<div class="section-break"></div>
<h2>Visual Synthesis: Spatial Regimes, Lapse Rates, & Mesonet Deltas</h2>

{% for fig in figures %}
<div class="fig-card">
  <img src="data:image/png;base64,{{ fig.b64 }}" alt="{{ fig.title }}">
  <div class="fig-cap"><strong>{{ fig.title }}:</strong> {{ fig.caption }}</div>
</div>
{% endfor %}

<div class="section-break"></div>
<h2>Appendix A: Simultaneous Overlap & Mesonet Delta Matrix</h2>
<table class="data-tbl">
  <thead>
    <tr>
      <th>Site</th>
      <th>Region</th>
      <th>Elev (m)</th>
      <th>Overlap Mean T (°F)</th>
      <th>Overlap Mean HI (°F)</th>
      <th>Campaign Peak HI (°F)</th>
      <th>Night ≥75°F HI (%)</th>
      <th>Mesonet Pair</th>
      <th>Noon ΔT_adj (°F)</th>
      <th>Night ΔT_adj (°F)</th>
    </tr>
  </thead>
  <tbody>
    {% for r in matrix_rows %}
    <tr>
      <td><strong>{{ r.site_id }}</strong></td>
      <td>{{ r.public_region_label }}</td>
      <td>{{ r.elevation_m }}</td>
      <td>{{ r.overlap_mean_t }}</td>
      <td>{{ r.overlap_mean_hi }}</td>
      <td>{{ r.campaign_peak_hi }}</td>
      <td>{{ r.pct_night_hi_75 }}%</td>
      <td>{{ r.mesonet_pair }}</td>
      <td>{{ r.noon_delta_adj }}</td>
      <td>{{ r.night_delta_adj }}</td>
    </tr>
    {% endfor %}
  </tbody>
</table>

</body>
</html>
"""

    FIGURE_SPECS: list[tuple[str, str, str]] = [
        (
            "03_island_diurnal_profiles_2026.png",
            "Figure 1. 24-Hour Diurnal Heat Index Profiles",
            "Mean hourly Heat Index (HST) across monitored regions illustrating daytime peaks and nighttime cooling trajectories.",
        ),
        (
            "03_elevation_vs_nighttime_deficit_2026.png",
            "Figure 2. Elevation vs. Nocturnal Stifling-Heat Frequency",
            "Relationship between site elevation (ft), overnight relative humidity, and percentage of nighttime hours at or above 75°F Heat Index.",
        ),
        (
            "03_mi_vif_proxy_diagnostics.png",
            "Figure 3. Mutual Information (MI) & Variance Inflation Factor (VIF)",
            "Proxy dependency of physical thermal variables on geographic region alongside collinearity diagnostics.",
        ),
        (
            "04_windward_vs_leeward_psychrometrics_2026.png",
            "Figure 4. Windward vs. Leeward Psychrometric Regimes",
            "Contrast between high-humidity/low-VPD windward sites and warmer/higher-VPD leeward sites during daytime and nighttime windows.",
        ),
        (
            "04_lapse_rate_day_vs_night_2026.png",
            "Figure 5. Daytime vs. Nighttime OLS Elevation Lapse Rates",
            "Comparison of daytime insolation scatter against nighttime elevation cooling gradients across monitored sites.",
        ),
        (
            "04_hurricane_lala_foehn_anomaly_2026.png",
            "Figure 6. Mid-August 2026 Synoptic Event Trajectory",
            "Daily peak Heat Index across August 14–19, 2026 capturing windward rainband suppression and leeward rebound.",
        ),
        (
            "04_mesonet_built_environment_deltas_2026.png",
            "Figure 7. Hawaiʻi Mesonet Lapse-Adjusted Built Deltas",
            "Lapse-adjusted hourly temperature differences (dT_adj) between HOBO sites and paired Hawaiʻi Mesonet stations.",
        ),
    ]

    def __init__(self, workspace: ProjectWorkspace) -> None:
        self.workspace = workspace

    def build_report(
        self,
        narrative_path: Optional[Path] = None,
        output_pdf_path: Optional[Path] = None,
    ) -> dict[str, object]:
        """Compiles Markdown/HTML draft and renders the final report PDF.

        Args:
            narrative_path: Optional override path to `report_narrative.md`.
            output_pdf_path: Optional override path for the compiled PDF.

        Returns:
            Dictionary containing `pdf_path`, `html_path`, `engine`, and
            `figure_count`.
        """
        proc = self.workspace.processed_dir
        summary_df = pd.read_csv(
            proc / "02_site_thermal_summary.csv", dtype={"serial_number": str}
        )
        overlap_path = proc / "03_island_overlap_comparison.csv"
        overlap_df = (
            pd.read_csv(overlap_path) if overlap_path.exists() else pd.DataFrame()
        )
        hourly_path = proc / "master_hourly_2026.csv"
        hourly_df = (
            pd.read_csv(hourly_path, dtype={"serial_number": str})
            if hourly_path.exists()
            else pd.DataFrame()
        )
        lapse_path = proc / "04_elevation_lapse_models_2026.csv"
        lapse_df = (
            pd.read_csv(lapse_path) if lapse_path.exists() else pd.DataFrame()
        )
        delta_path = proc / "04_mesonet_site_delta_summary_2026.csv"
        delta_df = (
            pd.read_csv(delta_path, dtype={"mesonet_station_id": str})
            if delta_path.exists()
            else pd.DataFrame()
        )

        manifest_df = pd.read_csv(
            self.workspace.manifest_path, dtype={"serial_number": str}
        )
        total_manifest = len(manifest_df)
        active_count = len(summary_df)
        pending_count = max(0, total_manifest - active_count)

        peak_row = summary_df.loc[summary_df["peak_hi_f"].idxmax()]
        base_rank_df = overlap_df if not overlap_df.empty else summary_df
        night_row = base_rank_df.loc[base_rank_df["pct_night_hi_75"].idxmax()]

        night_hi_model = (
            lapse_df[
                (lapse_df["cohort"] == "All_Island_Sites")
                & (lapse_df["metric"].str.startswith("Nighttime Heat Index"))
            ]
            if not lapse_df.empty
            else pd.DataFrame()
        )
        kpis = {
            "active_sites": active_count,
            "total_manifest_sites": total_manifest,
            "pending_sites": pending_count,
            "hourly_rows": (
                f"{len(hourly_df):,}" if not hourly_df.empty else "N/A"
            ),
            "overlap_window": (
                f"{overlap_df['overlap_start_date'].iloc[0]} to "
                f"{overlap_df['overlap_end_date'].iloc[0]}"
                if not overlap_df.empty
                else "Full Campaign"
            ),
            "overlap_days": (
                int(overlap_df["overlap_days"].iloc[0])
                if not overlap_df.empty
                else 0
            ),
            "min_mean_t": f"{float(base_rank_df['mean_temp_f'].min()):.1f}",
            "max_mean_t": f"{float(base_rank_df['mean_temp_f'].max()):.1f}",
            "max_peak_hi": f"{float(peak_row['peak_hi_f']):.1f}",
            "max_peak_hi_site": str(peak_row["public_region_label"]),
            "max_night_pct": f"{float(night_row['pct_night_hi_75']):.1f}",
            "max_night_site": str(night_row["public_region_label"]),
            "max_night_site_short": (
                "Magic Sands"
                if "Magic Sands" in str(night_row["public_region_label"])
                else str(night_row["public_region_label"])
            ),
            "night_hi_lapse": (
                f"{float(night_hi_model['lapse_f_per_1000ft'].iloc[0]):+.2f}"
                if not night_hi_model.empty
                else "N/A"
            ),
            "night_hi_r2": (
                f"{float(night_hi_model['r_squared'].iloc[0]):.3f}"
                if not night_hi_model.empty
                else "N/A"
            ),
        }

        narr_file = narrative_path or (
            self.workspace.root_dir / "00_Config" / "report_narrative.md"
        )
        narr_md = (
            narr_file.read_text(encoding="utf-8")
            if narr_file.exists()
            else "# Executive Summary\n\nNarrative file not found."
        )
        narrative_html = self._markdown_to_html(narr_md)
        narrative_html = narrative_html.replace(
            "<h2>", '<div class="section-break"></div>\n<h2>'
        )

        embedded_figs: list[dict[str, str]] = []
        for fname, title, caption in self.FIGURE_SPECS:
            fpath = self.workspace.figures_dir / fname
            if fpath.exists() and fpath.stat().st_size > 0:
                b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
                embedded_figs.append(
                    {"title": title, "caption": caption, "b64": b64}
                )
            else:
                LOGGER.warning("Figure missing, skipping embed: %s", fname)

        matrix_rows = self._build_matrix_rows(
            overlap_df, summary_df, delta_df
        )

        env = jinja2.Environment(autoescape=True)
        html_doc = env.from_string(self.REPORT_HTML_TEMPLATE).render(
            kpis=kpis,
            narrative_html=narrative_html,
            figures=embedded_figs,
            matrix_rows=matrix_rows,
        )

        draft_html = self.workspace.outputs_dir / "report_draft_2026.html"
        draft_html.write_text(html_doc, encoding="utf-8")

        final_pdf = output_pdf_path or (
            self.workspace.outputs_dir
            / "OSCER_2026_Hawaii_Island_Heat_Assessment.pdf"
        )
        engine = self._render_pdf(
            html_doc=html_doc,
            output_pdf_path=final_pdf,
            kpis=kpis,
            narr_md=narr_md,
            matrix_rows=matrix_rows,
        )
        LOGGER.info(
            "Built final island report PDF: %s (engine=%s, figures=%d)",
            final_pdf.name,
            engine,
            len(embedded_figs),
        )
        return {
            "pdf_path": final_pdf,
            "html_path": draft_html,
            "engine": engine,
            "figure_count": len(embedded_figs),
        }

    @staticmethod
    def _markdown_to_html(md_text: str) -> str:
        """Converts clean Markdown headings, bullets, and paragraphs into HTML."""
        parts: list[str] = []
        in_list = False
        para_buf: list[str] = []

        def _flush_para() -> None:
            if para_buf:
                joined = " ".join(para_buf).strip()
                if joined:
                    esc = html.escape(joined)
                    esc = re.sub(
                        r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc
                    )
                    esc = re.sub(r"`(.+?)`", r"<code>\1</code>", esc)
                    parts.append(f"<p>{esc}</p>")
                para_buf.clear()

        def _close_list() -> None:
            nonlocal in_list
            if in_list:
                parts.append("</ul>")
                in_list = False

        for raw_line in md_text.splitlines():
            line = raw_line.strip()
            if not line:
                _flush_para()
                _close_list()
                continue
            if line.startswith("# "):
                _flush_para()
                _close_list()
                parts.append(f"<h2>{html.escape(line[2:].strip())}</h2>")
            elif line.startswith("## "):
                _flush_para()
                _close_list()
                parts.append(f"<h3>{html.escape(line[3:].strip())}</h3>")
            elif line.startswith(("- ", "* ")):
                _flush_para()
                if not in_list:
                    parts.append("<ul>")
                    in_list = True
                item_txt = html.escape(line[2:].strip())
                item_txt = re.sub(
                    r"\*\*(.+?)\*\*", r"<strong>\1</strong>", item_txt
                )
                item_txt = re.sub(r"`(.+?)`", r"<code>\1</code>", item_txt)
                parts.append(f"<li>{item_txt}</li>")
            else:
                if in_list:
                    _close_list()
                para_buf.append(line)

        _flush_para()
        _close_list()
        return "\n".join(parts)

    @staticmethod
    def _build_matrix_rows(
        overlap_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        delta_df: pd.DataFrame,
    ) -> list[dict[str, str]]:
        """Joins overlap stats, full-campaign peak HI, and Mesonet deltas."""
        peak_map = dict(
            zip(summary_df["site_id"], summary_df["peak_hi_f"])
        )
        delta_map: dict[str, pd.Series] = {}
        if not delta_df.empty:
            for _, drow in delta_df.iterrows():
                delta_map[str(drow["site_id"]).strip()] = drow

        src_df = overlap_df if not overlap_df.empty else summary_df
        rows: list[dict[str, str]] = []
        for _, orow in src_df.iterrows():
            sid = str(orow["site_id"]).strip()
            drow = delta_map.get(sid)
            if drow is not None:
                stn_id = str(drow.get("mesonet_station_id", "")).strip()
                stn_nm = str(drow.get("mesonet_station_name", "")).strip()
                dist_km = drow.get("distance_km")
                dist_str = (
                    f" ({float(dist_km):.1f} km)"
                    if pd.notna(dist_km)
                    else ""
                )
                pair_str = f"#{stn_id} {stn_nm}{dist_str}".strip()
                noon_adj = (
                    f"{float(drow['noon_delta_adj_f']):+.2f}"
                    if pd.notna(drow.get("noon_delta_adj_f"))
                    else "N/A"
                )
                night_adj = (
                    f"{float(drow['night_delta_adj_f']):+.2f}"
                    if pd.notna(drow.get("night_delta_adj_f"))
                    else "N/A"
                )
            else:
                pair_str, noon_adj, night_adj = "Unpaired", "N/A", "N/A"

            rows.append(
                {
                    "site_id": sid,
                    "public_region_label": str(
                        orow["public_region_label"]
                    ),
                    "elevation_m": f"{float(orow['elevation_m']):.1f}",
                    "overlap_mean_t": f"{float(orow['mean_temp_f']):.1f}",
                    "overlap_mean_hi": f"{float(orow['mean_hi_f']):.1f}",
                    "campaign_peak_hi": (
                        f"{float(peak_map[sid]):.1f}"
                        if sid in peak_map
                        else f"{float(orow['peak_hi_f']):.1f}"
                    ),
                    "pct_night_hi_75": f"{float(orow['pct_night_hi_75']):.1f}",
                    "mesonet_pair": pair_str,
                    "noon_delta_adj": noon_adj,
                    "night_delta_adj": night_adj,
                }
            )
        return rows

    @classmethod
    def _render_pdf(
        cls,
        html_doc: str,
        output_pdf_path: Path,
        kpis: dict[str, object],
        narr_md: str,
        matrix_rows: list[dict[str, str]],
    ) -> str:
        """Prints HTML via headless Chrome/Edge with Matplotlib PdfPages fallback."""
        del kpis
        browser = cls._discover_browser()
        if browser is not None:
            try:
                with tempfile.TemporaryDirectory(prefix="oscer_rep_") as tdir:
                    tpath = Path(tdir)
                    html_file = tpath / "report.html"
                    temp_pdf = tpath / "report.pdf"
                    prof_dir = tpath / "prof"
                    prof_dir.mkdir(parents=True, exist_ok=True)
                    html_file.write_text(html_doc, encoding="utf-8")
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
                        timeout=90,
                    )
                    if temp_pdf.exists() and temp_pdf.stat().st_size > 1024:
                        output_pdf_path.parent.mkdir(
                            parents=True, exist_ok=True
                        )
                        shutil.copy2(temp_pdf, output_pdf_path)
                        return f"chromium:{browser.name}"
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning(
                    "Browser PDF generation failed (%s); falling back to Matplotlib.",
                    exc,
                )

        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        with PdfPages(output_pdf_path) as pdf:
            fig = plt.figure(figsize=(8.5, 11.0), dpi=180)
            fig.text(
                0.07, 0.92,
                "COUNTY OF HAWAI'I • OSCER 2026 OUTDOOR HEAT ASSESSMENT",
                fontsize=9, fontweight="bold", color="#0f766e",
            )
            fig.text(
                0.07, 0.88,
                "2026 Hawai'i Island Outdoor Heat & Resilience Assessment",
                fontsize=15, fontweight="bold", color="#0f172a",
            )
            wrapped_body = "\n".join(
                textwrap.wrap(narr_md.replace("#", ""), width=90)[:38]
            )
            fig.text(0.07, 0.14, wrapped_body, fontsize=8.2, color="#1e293b")
            pdf.savefig(fig)
            plt.close(fig)

            fig2 = plt.figure(figsize=(8.5, 11.0), dpi=180)
            ax = fig2.add_axes([0.05, 0.12, 0.90, 0.78])
            ax.axis("off")
            ax.set_title("11-Site Overlap & Mesonet Delta Summary", fontweight="bold")
            cols = ["Site", "Region", "Elev(m)", "Mean T", "Mean HI", "Peak HI", "Night>=75%", "Noon dT_adj", "Night dT_adj"]
            tbl_data = [
                [
                    r["site_id"], r["public_region_label"][:22], r["elevation_m"],
                    r["overlap_mean_t"], r["overlap_mean_hi"], r["campaign_peak_hi"],
                    f"{r['pct_night_hi_75']}%", r["noon_delta_adj"], r["night_delta_adj"],
                ]
                for r in matrix_rows
            ]
            tbl = ax.table(cellText=tbl_data, colLabels=cols, loc="center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7.2)
            tbl.scale(1.0, 1.35)
            pdf.savefig(fig2)
            plt.close(fig2)
        return "matplotlib_pdfpages"

    @staticmethod
    def _discover_browser() -> Optional[Path]:
        """Locates headless-capable Chrome or Edge binary."""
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


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point for building the final 2026 Hawai'i Island Heat Assessment PDF."""
    parser = argparse.ArgumentParser(
        description="Compile final 2026 Hawai'i Island Outdoor Heat Assessment report."
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--narrative", type=Path, default=None)
    parser.add_argument("--output-pdf", type=Path, default=None)
    args, _ = parser.parse_known_args(argv)

    anchor_file: Optional[Path] = (
        Path(__file__).resolve() if "__file__" in globals() else None
    )
    ws = ProjectWorkspace.resolve(
        anchor_file=anchor_file,
        manifest_override=args.manifest,
    )
    builder = IslandReportBuilder(ws)
    res = builder.build_report(
        narrative_path=args.narrative,
        output_pdf_path=args.output_pdf,
    )
    print(f"Report compiled: {res['pdf_path']} (engine={res['engine']}, figures={res['figure_count']})")


if __name__ == "__main__":
    main()