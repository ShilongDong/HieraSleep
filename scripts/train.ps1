param(
    [ValidateSet("edf20", "edf78", "isruc1", "ucd", "mhr")][string]$Dataset = "edf20",
    [ValidateSet("teacher", "student")][string]$Role = "teacher",
    [string]$TeacherRun,
    [int]$Fold = 0,
    [int]$Epochs = 100,
    [switch]$AllFolds,
    [switch]$Smoke,
    [switch]$EarlyStop,
    [int]$GPU = -1,
    [Nullable[double]]$MissingRate = $null,
    [string]$Resume,
    # 未指定时使用 HIERASLEEP_PYTHON 或当前 PATH 中的 python。请先激活 DLpytorch。
    [string]$PythonPath
)
$ErrorActionPreference = "Stop"
if (-not $PythonPath) {
    $PythonPath = if ($env:HIERASLEEP_PYTHON) { $env:HIERASLEEP_PYTHON }
        elseif ($env:SLEEPNET_PYTHON) { $env:SLEEPNET_PYTHON }
        else { "python" }
}
$PythonPath = (Get-Command $PythonPath -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$previousEncoding = $env:PYTHONIOENCODING
$env:PYTHONIOENCODING = "utf-8"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if ($Smoke) { $Epochs = 1 }
    $configName = "${Dataset}_${Role}.json"
    $trainArgs = @("-B", "-u", "train.py", "--config", "configs/$configName", "--mode", "both", "--fold", "$Fold", "--epochs", "$Epochs")
    if ($Resume) {
        $trainArgs = @("-B", "-u", "train.py", "--resume", $Resume, "--epochs", "$Epochs")
    } elseif ($Role -eq "student") {
        if (-not $TeacherRun) { throw "学生训练需要-TeacherRun指定对应完整教师实验目录" }
        $trainArgs += @("--teacher-run", $TeacherRun)
    }
    if ($GPU -lt -1) { throw "GPU必须是非负编号或默认值-1" }
    if ($GPU -ge 0) { $trainArgs += @("--gpu", "$GPU") }
    if ($null -ne $MissingRate) { $trainArgs += @("--missing-rate", [Convert]::ToString($MissingRate, [Globalization.CultureInfo]::InvariantCulture)) }
    if ($EarlyStop) { $trainArgs += "--early-stop" }
    if ($AllFolds) { $trainArgs += "--all-folds" }
    if ($Smoke) { $trainArgs += @("--max-train-batches", "8", "--max-eval-batches", "2") }
    & $PythonPath @trainArgs
    if ($LASTEXITCODE -ne 0) { throw "训练失败，退出码 $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:PYTHONIOENCODING = $previousEncoding
}
