param([string]$Run="full_v1")
$ErrorActionPreference="Stop"
$python=Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
$script=Join-Path $PSScriptRoot "st1_ensemble.py"
& $python -B -u $script --run $Run
if ($LASTEXITCODE -ne 0) { throw "ST1 ensemble failed (exit $LASTEXITCODE)" }
