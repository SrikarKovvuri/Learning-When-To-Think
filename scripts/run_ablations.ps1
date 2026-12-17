param([switch]$Train, [int]$Workers = 8)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
& $python -u -m lwtt.history
if ($LASTEXITCODE -ne 0) { throw "Validation history extraction failed" }
$options = @("--workers", $Workers)
if ($Train) { $options += "--train" }
& $python -u -m lwtt.ablations @options
if ($LASTEXITCODE -ne 0) { throw "Gate ablations failed" }
foreach ($module in "lwtt.ablation_report", "lwtt.ablation_intervals", "lwtt.check_ablations") {
    & $python -u -m $module
    if ($LASTEXITCODE -ne 0) { throw "$module failed" }
}
