param(
    [Parameter(Mandatory, Position=0)]
    [ValidateSet("preview","rank","cache","giga","dense","tuned","infer","sft","qwen","swift","vote","report")]
    [string]$Stage,
    [ValidateSet("valid","test")][string]$Split="valid",
    [string]$Run="lex",
    [string]$GigaRun="giga",
    [string]$GpuPython="C:\courses\nlp\nlp_project\giga\.venv\Scripts\python.exe",
    [string[]]$Options=@()
)
$ErrorActionPreference="Stop"
$env:PYTHONUTF8="1"
$env:PYTHONUNBUFFERED="1"
$env:HF_HUB_OFFLINE="1"
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
$root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python=Join-Path $root ".venv\Scripts\python.exe"
$giga=Join-Path $root "runs\$GigaRun\$Split"
$flags=@("--split",$Split,"--run",$Run)
switch ($Stage) {
    "infer"   {
        if ($PSBoundParameters.ContainsKey("Split") -and $Split -ne "test") { throw "infer targets test only" }
        if (-not $PSBoundParameters.ContainsKey("Run")) { $Run="tuned_mix" }
        if (-not (Test-Path -LiteralPath $GpuPython)) { throw "Missing Windows interpreter $GpuPython" }
        $file="food_infer.py"
        $flags=@("--run",$Run,"--giga-run",$GigaRun)
    }
    "preview" {$file="food_rank.py"; $flags+="--preview"}
    "rank"    {$file="food_rank.py"}
    "cache"   {$file="food_giga.py"; $python=$GpuPython; $flags=@("cache","--split",$Split,"--run",$GigaRun)}
    "giga"    {$file="food_giga.py"; $python=$GpuPython; $flags=@("train","--split",$Split,"--run",$GigaRun)}
    "dense"   {$file="food_rank.py"; $flags+=@("--dense","$giga\dense.npz")}
    "tuned"   {$file="food_rank.py"; $flags+=@("--dense","$giga\dense.npz","--tuned",$giga)}
    "sft"     {$file="food_qwen.py"; $python=$GpuPython; $flags=@("train")+$flags}
    "qwen"    {$file="food_qwen.py"; $python=$GpuPython; $flags=@("predict")+$flags+@("--tag","qwen_predict")}
    "swift"   {$file="food_swift.py"}
    "vote"    {$file="food_swift.py"; $flags+=@("--vote","--tag","vote")}
    "report"  {$file="food_report.py"}
}
if (-not (Test-Path -LiteralPath $python)) { throw "Missing Windows interpreter $python" }
Push-Location $root
try {
    if ($Stage -eq "infer") {
        Write-Host "$GpuPython $PSScriptRoot\$file gpu $flags $Options"
        & $GpuPython -B "$PSScriptRoot\$file" gpu @flags @Options
        if ($LASTEXITCODE -ne 0) { throw "Giga inference failed (exit $LASTEXITCODE)" }
        $flags=@("rank")+$flags
    }
    Write-Host "$python $PSScriptRoot\$file $flags $Options"
    & $python -B "$PSScriptRoot\$file" @flags @Options
    if ($LASTEXITCODE -ne 0) { throw "$Stage failed (exit $LASTEXITCODE)" }
} finally {
    Pop-Location
}
