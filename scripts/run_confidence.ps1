param([switch]$Train)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"

if ($Train) {
    $missing = @(0..4 | Where-Object { -not (Test-Path "artifacts/independent/seed_$_/summary.json") })
    if ($missing.Count) {
        & $python -u -m lwtt.independent --seeds @missing
        if ($LASTEXITCODE -ne 0) { throw "Independent retraining failed" }
    }
}
foreach ($module in "lwtt.traces", "lwtt.sweep", "lwtt.check_confidence", "lwtt.plot_confidence") {
    & $python -u -m $module
    if ($LASTEXITCODE -ne 0) { throw "$module failed" }
}
