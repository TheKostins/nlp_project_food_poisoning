param(
    [Parameter(Position=0)]
    [ValidateSet("train","extend","report","test","svr","f1","f1test","stack","stacktest")][string]$Stage="train",
    [ValidateSet("lr","svr")][string]$Lexical="lr",
    [string]$Run="main",
    [ValidateSet(1,2,4,8,16)][int]$Batch=4,
    [ValidateRange(1,32)][int]$Rank=16,
    [ValidateRange(1,100)][int]$Epochs=2,
    [string]$GpuPython="C:\courses\nlp\nlp_project\giga\.venv\Scripts\python.exe"
)
$ErrorActionPreference="Stop"
if ($Stage -in @("extend","f1","f1test","stack","stacktest") -and -not $PSBoundParameters.ContainsKey("Epochs")) { $Epochs=4 }
$python=Join-Path (Split-Path -Parent $PSScriptRoot) ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { throw "Missing CPU Python: $python" }
$env:PYTHONUTF8="1"
$env:PYTHONUNBUFFERED="1"
$env:HF_HUB_OFFLINE="1"
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
& $python -B "$PSScriptRoot\st1.py" $Stage --run $Run --gpu-python $GpuPython --batch $Batch --rank $Rank --epochs $Epochs --lexical $Lexical
if ($LASTEXITCODE -ne 0) { throw "ST1 $Stage failed (exit $LASTEXITCODE)" }
