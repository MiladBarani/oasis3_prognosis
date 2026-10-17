# Release v2.2 (2026-10-17) | this file last changed in v2.2
# Run the full v2 pipeline in order. Usage:
#   ..\oasis3_prognosis\oasis3\Scripts\Activate.ps1
#   .\run_all.ps1                 # paper label design
#   .\run_all.ps1 -K 5            # fewer seeds for a quick run
#   $env:OASIS_LABEL_MODE="landmark"; .\run_all.ps1 -Out results_landmark
param(
    [string]$Source = "data/integrated_data_dropin.csv",
    [string]$Raw = "data/raw",
    [string]$Csv = "data/integrated_data_rebuilt.csv",
    [int]$K = 20,
    [string]$Out = "results"
)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot

# All scripts write to ./results; when -Out differs, move results afterwards.
if (($Out -ne "results") -and (Test-Path "results")) {
    throw "Folder 'results' already exists; rename it before running with -Out $Out."
}

$steps = @(
    @("rebuild_features.py", $Source, $Raw, $Csv),
    @("oasis_prognosis_data.py", $Csv),
    @("lgbm_baseline.py", $Csv),
    @("grud_model.py", $Csv),
    @("transformer_ablation.py", $Csv),
    @("xai_grud.py"),
    @("sanity_grud.py", $Csv),
    @("faithfulness_grud.py"),
    @("triax_bootstrap.py"),
    @("treeshap_lgbm.py", $Csv),
    @("confusion_consistent.py", $Csv),
    @("multi_seed_experiment.py", $Csv, "$K"),
    @("triax_multiseed.py", $Csv, "$K"),
    @("missingness_robustness.py", $Csv, "$K"),
    @("make_figures.py"),
    @("make_figures_extended.py", $Csv),
    @("make_paradox_figure.py"),
    @("clinical_metrics.py")
)

foreach ($s in $steps) {
    Write-Host "`n==================== $($s -join ' ') ====================" -ForegroundColor Cyan
    python @s
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $($s -join ' ')" }
}

if ($Out -ne "results") { Rename-Item "results" $Out }
Write-Host "`nDone. Outputs in ./$Out" -ForegroundColor Green
