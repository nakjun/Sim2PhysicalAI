param(
    [string]$Distro = 'NeDO-Ubuntu',
    [string]$LinuxUser = 'nedo',
    [string]$LinuxPython = '/home/nedo/.local/share/nedo-gpu/env/bin/python'
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$pilotRoot = 'outputs/line-v014c'
$fullRoot = "$pilotRoot/full"
$winner = (Get-Content -Raw "$pilotRoot/selection.json" | ConvertFrom-Json).selected
if ($winner -notin @('physical', 'contact', 'features')) { throw 'The pilot selection is invalid.' }

function Invoke-LinePython {
    wsl -d $Distro -u $LinuxUser -- $LinuxPython -Bu @args
    if ($LASTEXITCODE -ne 0) { throw "LiNE command failed with exit code $LASTEXITCODE." }
}

Invoke-LinePython scripts/train_line_v014c.py --data $pilotRoot --output $fullRoot --variants $winner --steps-per-stage 5000 --accumulate 8 --checkpoint-every 1000 --validation-per-stage 8 --seed 905 --vary-material --repeatability-weight 0.04
foreach ($phase in @('timing', 'capture', 'audit')) {
    Invoke-LinePython scripts/benchmark_line_v014c.py $phase --output "$fullRoot/evaluation" --checkpoint "$fullRoot/selected.pt"
}
python -Bu scripts/render_line_v014c.py --input "$fullRoot/evaluation"
if ($LASTEXITCODE -ne 0) { throw "LiNE rendering failed with exit code $LASTEXITCODE." }
