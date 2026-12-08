param([Parameter(ValueFromRemainingArguments = $true)][string[]]$FoldArguments)

$ErrorActionPreference = 'Stop'
$env:WSL_UTF8 = '1'
$repo = Split-Path -Parent $PSScriptRoot
$python = '/home/nedo/.local/share/nedo-gpu/env/bin/python'
$distro = @('--distribution', 'NeDO-Ubuntu', '--user', 'nedo', '--cd', $repo)

wsl.exe @distro --exec $python scripts/run_nedo_fold.py --device cuda @FoldArguments
exit $LASTEXITCODE
