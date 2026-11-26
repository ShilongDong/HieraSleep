param(
    [ValidateSet("edf20", "edf78", "isruc1", "ucd", "mhr")][string]$Dataset = "edf20",
    [string]$TeacherRun,
    [ValidateRange(1, 2147483647)][int]$Epochs = 100,
    # 未指定时使用 HIERASLEEP_PYTHON 或当前 PATH 中的 python。请先激活 DLpytorch。
    [string]$PythonPath,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$gpu = 0
$rates = @("0.1", "0.2", "0.3", "0.4", "0.5")
$root = $PSScriptRoot
$config = Join-Path $root "configs/${Dataset}_student.json"
$settings = Get-Content -LiteralPath $config -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $TeacherRun) {
    # 优先使用传入的教师目录，也可从学生配置读取。
    $TeacherRun = $settings.distillation.teacher_run
    if (-not $TeacherRun) { throw "Specify -TeacherRun for dataset $Dataset." }
}
if (-not [IO.Path]::IsPathRooted($TeacherRun)) { $TeacherRun = Join-Path $root $TeacherRun }
$TeacherRun = (Resolve-Path -LiteralPath $TeacherRun).Path
if (-not $PythonPath) {
    $PythonPath = if ($env:HIERASLEEP_PYTHON) { $env:HIERASLEEP_PYTHON }
        elseif ($env:SLEEPNET_PYTHON) { $env:SLEEPNET_PYTHON }
        else { "python" }
}
$python = (Get-Command $PythonPath -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
if ($PythonPath -eq "python" -and $env:CONDA_DEFAULT_ENV -ne "DLpytorch") {
    Write-Warning "当前conda环境为'$env:CONDA_DEFAULT_ENV'，不是DLpytorch；将使用 $python"
}
$folds = $settings.n_folds
$modalProto = $settings.distillation.modal_prototype_distillation
$variant = if ($settings.distillation.temporal_prototype_distillation.weight -gt 0) {
    if ($settings.distillation.temporal_prototype_distillation.variant -eq "valid_epoch_temporal_prototype_sinkhorn_v1") {
        "TemporalProtoSK_DKD_CAFD"
    } else { "TemporalProto_DKD_CAFD" }
} elseif ($modalProto.weight -gt 0) {
    $name = if ($modalProto.class_weighted) { "CWModalProto" } else { "ModalProto" }
    if ($modalProto.variant -eq "observed_modal_prototype_sinkhorn_v1") { $name += "SK" }
    if ($modalProto.weight -ne 0.1) {
        $weight = ([double]$modalProto.weight).ToString("G", [Globalization.CultureInfo]::InvariantCulture)
        $name += "W" + $weight.Replace('.', 'p')
    }
    "${name}_DKD_CAFD"
} else { "DKD_CAFD" }
if ($settings.model.local_readout) { $variant = "ClassReadout_$variant" }
if ($settings.distillation.prediction_variant -eq "label_rectified_dkd_v1") {
    $variant = $variant.Replace("DKD", "CorrectedDKD")
}
if ($settings.distillation.module_names) {
    $variant = "HieraSleep_FRD_CCD_DPD"
}
if ($settings.distillation.teacher_reliability) {
    $weight = ([double]$settings.distillation.teacher_reliability.wrong_weight).ToString("G", [Globalization.CultureInfo]::InvariantCulture)
    $variant += "_TeacherSoftW" + $weight.Replace('.', 'p')
}
if ($settings.model.eeg_eog_delayed_pool) { $variant += "_DelayedPool" }
$variant += "_SelectF1"
$batchId = (Get-Date -Format "yyyyMMdd_HHmmss_ffffff") + "_" + [guid]::NewGuid().ToString("N").Substring(0, 8)
$logDirectory = Join-Path $root "outputs/$Dataset/batch_runs/${variant}_gpu${gpu}_$batchId"
$jobs = @()
foreach ($rate in $rates) {
    $arguments = '-B -u "{0}" --config "{1}" --teacher-run "{2}" --mode both --missing-rate {3} --all-folds --epochs {4} --gpu {5} --run-name "CIMMask_both_{6}"' -f (Join-Path $root "train.py"), $config, $TeacherRun, $rate, $Epochs, $gpu, $batchId
    $jobs += [pscustomobject]@{
        rate = $rate; gpu = $gpu; arguments = $arguments
        stdout = (Join-Path $logDirectory "rho${rate}.stdout.log")
        stderr = (Join-Path $logDirectory "rho${rate}.stderr.log")
        status = "pending"; exit_code = $null; process = $null
    }
}
Write-Host "$variant | dataset=$Dataset | GPU=$gpu | five parallel experiments | $folds folds x $Epochs epochs"
Write-Host "Teacher: $TeacherRun"
Write-Host "Logs: $logDirectory"
foreach ($job in $jobs) { Write-Host ('"{0}" {1}' -f $python, $job.arguments) }
if ($DryRun) { return }

$null = New-Item -ItemType Directory -Path $logDirectory
$manifest = Join-Path $logDirectory "run.json"
function Save-RunStatus {
    $summary = @($jobs | Select-Object rate, gpu, arguments, stdout, stderr, status, exit_code)
    [pscustomobject]@{ variant = $variant; dataset = $Dataset; teacher = $TeacherRun; python = $python; jobs = $summary } |
        ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifest -Encoding UTF8
}
$previousEncoding = $env:PYTHONIOENCODING
$env:PYTHONIOENCODING = "utf-8"
try {
    Save-RunStatus
    # 先启动全部五个实验；下方的等待不会让实验串行执行。
    foreach ($job in $jobs) {
        $job.process = Start-Process -FilePath $python -ArgumentList $job.arguments -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $job.stdout -RedirectStandardError $job.stderr -PassThru
        $null = $job.process.Handle
        $job.status = "running"
        Write-Host "Started rho=$($job.rate), GPU=$gpu, PID=$($job.process.Id)"
    }
    Save-RunStatus
    while (@($jobs | Where-Object { $_.status -eq "running" }).Count -gt 0) {
        foreach ($job in $jobs) {
            if ($job.status -eq "running" -and $job.process.HasExited) {
                $job.process.WaitForExit()
                $job.exit_code = $job.process.ExitCode
                $job.status = if ($job.exit_code -eq 0) { "complete" } else { "failed" }
                Write-Host "Finished rho=$($job.rate): $($job.status), exit=$($job.exit_code)"
                Save-RunStatus
            }
        }
        if (@($jobs | Where-Object { $_.status -eq "running" }).Count -gt 0) { Start-Sleep -Seconds 2 }
    }
} finally {
    # Ctrl+C或启动失败时，只停止本脚本创建的子进程。
    foreach ($job in $jobs) {
        if ($null -ne $job.process -and $job.status -eq "running") {
            if (-not $job.process.HasExited) { Stop-Process -Id $job.process.Id -ErrorAction SilentlyContinue }
            $job.process.WaitForExit()
            $job.exit_code = $job.process.ExitCode
            $job.status = "interrupted"
        }
    }
    Save-RunStatus
    $env:PYTHONIOENCODING = $previousEncoding
}
$failed = @($jobs | Where-Object { $_.status -ne "complete" })
if ($failed.Count -gt 0) { throw "$($failed.Count) experiment(s) failed. See $manifest and rho*.stderr.log." }
Write-Host "All five experiments completed. Summary: $manifest"
