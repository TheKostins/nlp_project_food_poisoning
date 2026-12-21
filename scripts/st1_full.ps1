param(
    [string]$Run="full_v1",
    [ValidateRange(1,32)][int]$Rank=32,
    [ValidateRange(1,20)][int]$Epochs=4,
    [switch]$NoSwift,
    [string]$Basalt="C:\Basalt\basalt-v0.9.0-windows-x64",
    [string]$GpuPython="C:\courses\nlp\nlp_project\giga\.venv\Scripts\python.exe"
)
$ErrorActionPreference="Stop"
$python=Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
foreach ($exe in @($python,$GpuPython)) {
    if (-not (Test-Path -LiteralPath $exe)) { throw "Missing interpreter $exe" }
}
$env:PYTHONUTF8="1"
$env:PYTHONUNBUFFERED="1"
$env:HF_HUB_OFFLINE="1"
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
$env:UNSLOTH_DISABLE_STATISTICS="1"
$env:UNSLOTH_LORA_BASE_INT8="0"
$env:TOKENIZERS_PARALLELISM="false"
$flags=@("--run",$Run,"--rank",$Rank,"--epochs",$Epochs,"--gpu",$GpuPython,"--basalt",$Basalt)
if ($NoSwift) { $flags+="--no-swift" }
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $python -B "$PSScriptRoot\st1_full.py" @flags
    if ($LASTEXITCODE -ne 0) { throw "ST1 full failed. See runs\st1\$Run\run.log" }
} finally {
    Pop-Location
}
