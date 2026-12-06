$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
& $python -u -m lwtt.download
if ($LASTEXITCODE -ne 0) { throw "Dataset download failed" }
& $python -u -m lwtt.data
if ($LASTEXITCODE -ne 0) { throw "Dataset audit failed" }
& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Invariant checks failed" }
& $python -u -m lwtt.extract
if ($LASTEXITCODE -ne 0) { throw "Feature extraction failed" }
& $python -u -m lwtt.train_heads
if ($LASTEXITCODE -ne 0) { throw "Head training failed" }
& $python -u -m lwtt.verify_heads
if ($LASTEXITCODE -ne 0) { throw "Checkpoint verification failed" }
