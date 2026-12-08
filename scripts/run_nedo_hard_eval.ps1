param(
    [string[]]$Checkpoint,
    [ValidateSet('diagonal_slide', 'delayed_twist', 'reopen_refold')]
    [string[]]$Cases = @('diagonal_slide', 'delayed_twist', 'reopen_refold')
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Checkpoint) {
    $Checkpoint = Join-Path $repoRoot 'outputs/nedo-contact-student/contact_student.pt'
}
$checkpointPaths = $Checkpoint | ForEach-Object { (Resolve-Path -LiteralPath $_).Path }
$wslArgs = @('--distribution', 'NeDO-Ubuntu', '--user', 'nedo', '--cd', $repoRoot)
$nedoPython = '/home/nedo/.local/share/nedo-gpu/env/bin/python'
$oldWslUtf8 = $env:WSL_UTF8
$env:WSL_UTF8 = '1'
Push-Location -LiteralPath $repoRoot
try {
    foreach ($checkpointPath in $checkpointPaths) {
        $linuxCheckpointOutput = & wsl.exe @wslArgs --exec wslpath -a -u $checkpointPath
        if ($LASTEXITCODE -or -not $linuxCheckpointOutput) { throw 'Could not resolve the checkpoint in NeDO-Ubuntu' }
        $linuxCheckpoint = $linuxCheckpointOutput.Trim()
        foreach ($case in $Cases) {
            & wsl.exe @wslArgs --exec $nedoPython -u scripts/run_nedo_hard_tests.py --checkpoint $linuxCheckpoint --cases $case
            if ($LASTEXITCODE) { throw "Simulation failed for $case" }
            & python -u scripts/render_nedo_student_comparisons.py --checkpoint $checkpointPath
            if ($LASTEXITCODE) { throw "Rendering failed for $case" }
        }
    }
} finally {
    Pop-Location
    $env:WSL_UTF8 = $oldWslUtf8
}
