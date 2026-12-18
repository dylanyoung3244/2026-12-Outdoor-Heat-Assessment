# Executive Summary: The Hawaiʻi Island Microclimate Paradox

Across twelve active HOBO MX2302A monitoring sites spanning from sea level (40 ft at Magic Sands Area in Kona and 50 ft in Lower Puna) up to 3,750 ft in upper mauka Volcano/Hawaiʻi Island, ambient thermal stress is governed by two competing physical regimes: **leeward sensible heat retention** and **windward moisture/humidity trapping**.

Rather than daytime peak air temperature alone, **nocturnal heat and humidity persistence** poses the sharpest day-to-day discomfort penalty for uncooled homes in coastal Kona (78.0% of nighttime hours at or above 75°F Heat Index at Magic Sands; 44.4% at Kealakehe) and low-elevation windward coastal sites (48.5% at Lower Puna Coastal). Conversely, higher-elevation sites achieve substantial nocturnal relief, with stifle-free nights (0.0% of nighttime hours at or above 75°F Heat Index) at Waimea (2,670 ft) and Volcano / Upper Mauka (3,750 ft), and near-complete relief (0.5%) at Hilo Residential (950 ft).

## Actionable Resilience Levers for OSCER & Partner Hubs
* **Targeted Nocturnal & Afternoon Cooling Support:** Prioritize evening/overnight thermal relief and cross-ventilation guidance for low-elevation leeward and coastal windward households where Heat Index remains elevated after sunset.
* **Elevation-Aware Guidance:** Calibrate household and hub expectations by elevation and moisture regime rather than applying uniform sea-level assumptions.
* **Living Roster & Reproducibility:** Twelve loggers were deployed and assigned in the 2026 campaign with all 12 active and offloaded through early December 2026 (0 pending, including Laura's Lower Hilo logger). Re-running the pipeline automatically refreshes all island tables, charts, and scorecards from the latest manifest and CSV packets.

# Methodology, Psychrometrics, & QA/QC Rigor

Each logger housed a temperature/RH probe inside an RS3-B solar radiation shield logging at 15-minute intervals in Hawaii Standard Time (HST, UTC-10). Raw HOBOconnect exports were normalized to timezone-aware ISO-8601 timestamps, stripped of vehicle transit and indoor staging/office tails, and audited for physical sensor anomalies (such as scrubbing probe lockup rows where relative humidity dropped to 0% / dew point hit -273°C).

Because standard heat index charts assume sea-level barometric pressure (1013.25 hPa), Phase 1 computes site-specific standard atmospheric barometric pressure from elevation (z in meters) and solves for altitude-corrected psychrometric properties including thermodynamic wet-bulb temperature, actual vapor pressure, vapor pressure deficit (VPD), and water vapor mixing ratio (g/kg).

# Regional Microclimates & Synoptic Case Studies

During the simultaneous overlap window (August 16 to December 1, 2026), daytime peak warmth (10:00 AM–4:00 PM HST) is dominated by leeward dry-bulb heating and higher VPD (e.g., Waikoloa Village at 85.1°F daytime mean temp and 17.72 hPa VPD; Magic Sands at 85.4°F), whereas windward sites such as Pāhoa (88.5% daytime RH, 4.00 hPa VPD) and Lower Puna Coastal (82.3% daytime RH) combine moderate temperatures with high moisture loads that drive sharp afternoon Heat Index spikes (up to 118.8°F peak HI at Lower Puna Coastal).

Synoptically, mid-August 2026 captures a sharp regional contrast around Hurricane Lala (August 15–16): rainband cloud cover and high moisture dampened windward peak Heat Index on August 15, whereas leeward Kona sites experienced a pronounced rebound/spike on August 16 as drying downslope/subsidence warmth returned.

# The Built-Environment Penalty (Hawaiʻi Mesonet Integration)

Pairing hourly HOBO averages with nearby UH Mānoa / HCDP Hawaiʻi Mesonet towers and subtracting expected elevation lapse offset isolates the lapse-adjusted built delta (dT_adj). Interpretation of dT_adj should account for station separation and elevation offset: near-colocated pairs such as Waimea vs. Lalamilo (0.62 km, +11.8 m elevation difference) and Kanaka vs. Pāhoa (0.70 km, +26.2 m elevation difference) provide tight local comparisons, whereas wider/steeper pairs (such as Kona Ag at 446 m vs. Magic Sands at 12.2 m, or Kaiholena at 631 m vs. Nāʻālehu at 205.7 m) carry larger topographic adjustments.

# Public Health Implications & Nocturnal Sleep Deficit

Overnight hours (10:00 PM–6:00 AM HST) at or above 75°F Heat Index disrupt passive cooling and rest recovery, especially where warm air coincides with elevated moisture. In off-grid or non-AC Puna, Kaʻū, and rural residential settings, high humidity and power reliability constraints make passive shade, ceiling/box airflow, and moisture management critical complements to daytime heat precautions.

# 12-Site Scorecard & Synthesis Matrix

All twelve active sites have generated 2-page host PDF scorecards in `04_Outputs/host_scorecards/` alongside anonymized regional comparisons in the island synthesis outputs (`03_island_overlap_comparison.csv` and `04_spatial_regime_summary_2026.csv`).
