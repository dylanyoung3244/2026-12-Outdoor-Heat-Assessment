[CmdletBinding()]
param(
    [switch]$SkipMesonetFetch
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectRoot = Split-Path -Parent $scriptDir
Set-Location $projectRoot

Write-Host "=== OSCER 2026 Outdoor Heat Pipeline: Cleanup & Stages 3-5 ===" -ForegroundColor Cyan
Write-Host "Workspace: $projectRoot"

# 1. Clean stale Stage 3/4/5 generated CSVs and previous report outputs
$staleFiles = @(
    "$projectRoot\02_Processed_Data\master_hourly_2026.csv",
    "$projectRoot\02_Processed_Data\master_daily_2026.csv",
    "$projectRoot\02_Processed_Data\03_island_overlap_comparison.csv",
    "$projectRoot\02_Processed_Data\03_mi_geographic_proxy_scores.csv",
    "$projectRoot\02_Processed_Data\03_vif_collinearity_diagnostics.csv",
    "$projectRoot\02_Processed_Data\04_elevation_lapse_models_2026.csv",
    "$projectRoot\02_Processed_Data\04_mesonet_paired_hourly_deltas_2026.csv",
    "$projectRoot\02_Processed_Data\04_mesonet_site_delta_summary_2026.csv",
    "$projectRoot\02_Processed_Data\04_spatial_regime_summary_2026.csv",
    "$projectRoot\04_Outputs\report_draft_2026.html",
    "$projectRoot\04_Outputs\OSCER_2026_Hawaii_Island_Heat_Assessment.pdf",
    "$projectRoot\04_Outputs\OSCER_2026_Scorecard_Staff_Guide.md",
    "$projectRoot\04_Outputs\OSCER_2026_Scorecard_Staff_Guide.pdf"
)

foreach ($path in $staleFiles) {
    if (Test-Path -LiteralPath $path) {
        Remove-Item -LiteralPath $path -Force
        Write-Host "Removed stale file: $path" -ForegroundColor DarkGray
    }
}

# Remove old 10,000-row chunked Mesonet CSVs if present (preserves *_full.csv and mesonet_stations_cache.csv)
$mesonetDir = Join-Path $projectRoot "01_Raw_Data\mesonet"
if (Test-Path -LiteralPath $mesonetDir) {
    Get-ChildItem -LiteralPath $mesonetDir -Filter "mesonet_02*_2026-07-16_2026-12-03.csv" -ErrorAction SilentlyContinue |
        Remove-Item -Force
}

# 2. Run Stage 3: Island Synthesis, Web Explorer, & Staff Guide
Write-Host "`n[Stage 3/5] Running 03_island_synthesis.py..." -ForegroundColor Yellow
python ".\03_Scripts\03_island_synthesis.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 3. Run Stage 4: Spatial Regimes, Elevation Lapse, & Hawai'i Mesonet Integration
Write-Host "`n[Stage 4/5] Running 04_mesonet_integration.py..." -ForegroundColor Yellow
python ".\03_Scripts\04_mesonet_integration.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 4. Run Stage 5: Final Island Report Compiler
Write-Host "`n[Stage 5/5] Running 05_build_island_report.py..." -ForegroundColor Yellow
python ".\03_Scripts\05_build_island_report.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== Completed Stages 3-5 ===" -ForegroundColor Green
Write-Host "Final Report PDF: $projectRoot\04_Outputs\OSCER_2026_Hawaii_Island_Heat_Assessment.pdf"
