param([switch]$Train)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
$modules = @("lwtt.sweep_gates", "lwtt.check_gates", "lwtt.compare", "lwtt.plot_gates")
if ($Train) { $modules = @("lwtt.train_gates") + $modules }
foreach ($module in $modules) {
    & $python -u -m $module
    if ($LASTEXITCODE -ne 0) { throw "$module failed" }
}
