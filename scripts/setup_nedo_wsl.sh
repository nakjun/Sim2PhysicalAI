#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
root="$HOME/.local/share/nedo-gpu"
mamba="$root/bin/micromamba"
prefix="$root/env"
mkdir -p "$root"

if [[ ! -x "$mamba" ]]; then
    archive=$(mktemp)
    trap 'rm -f -- "$archive"' EXIT
    curl --fail --show-error --silent --location --retry 2 \
        https://micro.mamba.pm/api/micromamba/linux-64/latest --output "$archive"
    tar -xjf "$archive" -C "$root" bin/micromamba
fi

if [[ ! -x "$prefix/bin/python" ]]; then
    "$mamba" --root-prefix "$root/mamba" create --yes --prefix "$prefix" --override-channels \
        --channel conda-forge 'python=3.14.8' pip
fi

# Extract the project's pinned pip subsection. Install directly so pip can report and retry downloads.
requirements="$root/requirements-gpu.txt"
sed -n 's/^      - //p' "$repo_dir/nedo/environment.yml" > "$requirements"
printf '%s\n' 'ipctk==1.6.1' >> "$requirements"
if ! PYTHONPATH="$repo_dir/nedo" "$prefix/bin/python" -c 'import torch, triton, ipctk; from nedo.nn.fused import FusedOptimizer; assert torch.version.cuda == "12.6"' >/dev/null 2>&1; then
    "$prefix/bin/python" -m pip install --disable-pip-version-check --progress-bar off \
        --timeout 45 --retries 4 --requirement "$requirements"
fi
PYTHONPATH="$repo_dir/nedo" "$prefix/bin/python" - <<'PY'
from importlib.metadata import version
import platform

import torch
import triton
import warp
from nedo.nn.fused import FusedOptimizer

print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, Triton {triton.__version__}, Warp {warp.__version__}")
print(f"CUDA build {torch.version.cuda}, IPC Toolkit {version('ipctk')}, CUDA available {torch.cuda.is_available()}")
if torch.cuda.is_available():
    device = torch.device("cuda")
    assert (torch.arange(4, device=device).square().sum().item() == 14)
    warp.init()
    assert warp.is_cuda_available()
    print(f"GPU {torch.cuda.get_device_name(device)}, compute capability {torch.cuda.get_device_capability(device)}")
PY
