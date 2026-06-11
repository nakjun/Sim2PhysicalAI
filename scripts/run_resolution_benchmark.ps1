param(
    [int]$Frames = 500,
    [int]$WarmupFrames = 10,
    [int]$Substeps = 4,
    [int]$Iterations = 6,
    [string]$OutputDir = "outputs",
    [string]$RunPrefix = "",
    [string]$Sizes = "64,128,256,512,1024,2048",
    [switch]$RenderCuts,
    [int]$RenderEvery = 20,
    [switch]$PriorityRender,
    [switch]$QoSOnly,
    [switch]$UniformOnly,
    [switch]$SkipAnalysis
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")
Set-Location $ProjectRoot

if ($QoSOnly -and $UniformOnly) {
    throw "Use only one of -QoSOnly or -UniformOnly."
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
if ([string]::IsNullOrWhiteSpace($RunPrefix)) {
    $RunPrefix = "res_bench_$timestamp"
}

$sizeList = $Sizes.Split(",") | ForEach-Object {
    $value = $_.Trim()
    if ($value.Length -eq 0) {
        return
    }
    [int]$value
}

$modes = @()
if (-not $QoSOnly) {
    $modes += "uniform"
}
if (-not $UniformOnly) {
    $modes += "qos"
}

Write-Host "=== XPBD Resolution Benchmark ==="
Write-Host "ProjectRoot : $ProjectRoot"
Write-Host "Frames      : $Frames"
Write-Host "WarmupFrames: $WarmupFrames"
Write-Host "Substeps    : $Substeps"
Write-Host "Iterations  : $Iterations"
Write-Host "Sizes       : $($sizeList -join ', ')"
Write-Host "Modes       : $($modes -join ', ')"
Write-Host "OutputDir   : $OutputDir"
Write-Host "RunPrefix   : $RunPrefix"
Write-Host "================================="

$summaryPaths = New-Object System.Collections.Generic.List[string]

foreach ($size in $sizeList) {
    foreach ($mode in $modes) {
        $runName = "${RunPrefix}_${mode}_${size}"
        $cmdArgs = @(
            "examples\run_cloth.py",
            "--width", "$size",
            "--height", "$size",
            "--frames", "$Frames",
            "--warmup-frames", "$WarmupFrames",
            "--substeps", "$Substeps",
            "--iterations", "$Iterations",
            "--output-dir", "$OutputDir",
            "--run-name", "$runName"
        )

        if ($mode -eq "qos") {
            $cmdArgs += "--qos"
        }

        if ($RenderCuts) {
            $renderDir = Join-Path $OutputDir "${runName}_cuts"
            $cmdArgs += @("--render-dir", $renderDir, "--render-every", "$RenderEvery")
            if ($PriorityRender) {
                $cmdArgs += @("--render-mode", "priority")
            }
        }

        Write-Host ""
        Write-Host "[RUN] mode=$mode size=${size}x$size run=$runName"
        python @cmdArgs

        $summaryPath = Join-Path $OutputDir (Join-Path $runName "summary.json")
        if (Test-Path -LiteralPath $summaryPath) {
            $summaryPaths.Add($summaryPath)
        }
    }
}

$aggregatePath = Join-Path $OutputDir "${RunPrefix}_aggregate.csv"
$rows = foreach ($path in $summaryPaths) {
    $summary = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    [pscustomobject]@{
        run_name = $summary.run_name
        mode = $(if ($summary.qos) { "qos" } else { "uniform" })
        width = $summary.width
        height = $summary.height
        frames = $summary.frames
        warmup_frames = $summary.warmup_frames
        substeps = $summary.substeps
        iterations = $summary.iterations
        avg_step_ms = $summary.avg_step_ms
        avg_total_ms = $summary.avg_total_ms
        std_step_ms = $summary.std_step_ms
        p95_step_ms = $summary.p95_step_ms
        p99_step_ms = $summary.p99_step_ms
        std_total_ms = $summary.std_total_ms
        p95_total_ms = $summary.p95_total_ms
        p99_total_ms = $summary.p99_total_ms
        fps_step = $summary.fps_step
        fps_total = $summary.fps_total
        avg_gpu_util_pct = $summary.avg_gpu_util_pct
        peak_gpu_util_pct = $summary.peak_gpu_util_pct
        peak_gpu_memory_used_mb = $summary.peak_gpu_memory_used_mb
        peak_cuda_context_used_mb = $summary.peak_cuda_context_used_mb
        avg_gpu_temperature_c = $summary.avg_gpu_temperature_c
        peak_gpu_temperature_c = $summary.peak_gpu_temperature_c
        avg_gpu_power_w = $summary.avg_gpu_power_w
        peak_gpu_power_w = $summary.peak_gpu_power_w
        avg_all_constraint_rms = $summary.avg_all_constraint_rms
        avg_high_constraint_rms = $summary.avg_high_constraint_rms
        avg_medium_constraint_rms = $summary.avg_medium_constraint_rms
        peak_contact_max_penetration = $summary.peak_contact_max_penetration
        avg_contact_max_penetration = $summary.avg_contact_max_penetration
    }
}

$rows | Export-Csv -Path $aggregatePath -NoTypeInformation -Encoding UTF8

if (-not $SkipAnalysis) {
    $figuresDir = Join-Path $OutputDir "${RunPrefix}_figures"
    Write-Host ""
    Write-Host "[ANALYZE] aggregate=$aggregatePath figures=$figuresDir"
    python "scripts\analyze_benchmark_results.py" `
        "--aggregate" "$aggregatePath" `
        "--output-dir" "$figuresDir" `
        "--title" "XPBD Resolution Scaling"
}

Write-Host ""
Write-Host "=== Benchmark Complete ==="
Write-Host "Aggregate CSV: $aggregatePath"
if (-not $SkipAnalysis) {
    Write-Host "Figures Dir  : $figuresDir"
}
