param(
    [ValidateRange(0, 2147483647)][int]$GPU = 0,
    [string]$PythonPath,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$train = Join-Path $PSScriptRoot 'train.ps1'
$checkpoint = Join-Path $root 'outputs/edf78/student_PairedMask_FRD_CCD_DPD/missing/0.5_HieraSleep-PairedMask-FRD-CCD-DPD-DelayedPool-LocalGlobal_CIMMask_both_edf78_teacher_rho05_20261113_173213_515261_9edf69cf_SelectF1/fold_06/last.pt'
$teacher = Join-Path $root 'outputs/isruc1/teacher/HieraSleep-Teacher-Aux-DelayedPool-LocalGlobal_both_20261113_082416_161951_SelectF1'

if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
    throw "EDF78 checkpoint not found: $checkpoint"
}
if (-not (Test-Path -LiteralPath $teacher -PathType Container)) {
    throw "ISRUC-I teacher directory not found: $teacher"
}

$options = @{ GPU = $GPU; AllFolds = $true; Epochs = 100 }
if ($PythonPath) { $options.PythonPath = $PythonPath }

Write-Host "[1/2] Resume EDF78 student (rho=0.5, GPU $GPU)"
Write-Host "      $checkpoint"
if (-not $DryRun) {
    & $train @options -Resume $checkpoint
}

Write-Host "[2/2] Train ISRUC-I student (rho=0.5, GPU $GPU)"
Write-Host "      Teacher: $teacher"
if (-not $DryRun) {
    & $train @options -Dataset isruc1 -Role student -MissingRate 0.5 -TeacherRun $teacher
}
