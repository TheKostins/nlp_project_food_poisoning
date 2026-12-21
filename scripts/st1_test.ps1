param(
    [switch]$NoSwift,
    [string]$Basalt="C:\Basalt\basalt-v0.9.0-windows-x64",
    [string]$GpuPython="C:\courses\nlp\nlp_project\giga\.venv\Scripts\python.exe"
)
$ErrorActionPreference="Stop"
$python=Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
$env:PYTHONUTF8="1"
$flags=@("--gpu",$GpuPython,"--basalt",$Basalt)
if ($NoSwift) { $flags+="--no-swift" }
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $python -B -u scripts\st1_test.py @flags
    if ($LASTEXITCODE -ne 0) { throw "ST1 test failed (exit $LASTEXITCODE)" }
} finally {
    Pop-Location
}
