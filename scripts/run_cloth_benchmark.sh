#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: bash scripts/run_cloth_benchmark.sh [--shared-contact] [--robot-colliders DIR] [--vertex-robot-contact] [--scene SCENE] [--method METHOD] [--out DIR] [--plan]'
    echo 'Scenes: square-21 square-41 square-61 square-81 square-101 robot-tshirt robot-skirt robot-square robot-dangle'
    echo 'Methods: mss xpbd vbd nedo5 nedo10 nedo20 line5 vbd-shared5 vbd-shared20'
    echo 'Repeat --scene or --method to select several. Select robot-square or robot-dangle explicitly.'
    echo 'Use --shared-contact for LiNE, NeDO and integrated VBD in the same Warp runtime, each at five updates.'
    echo 'Robot scenes use edge and face contact with feasible guide intervals by default. Use --vertex-robot-contact to replay the prior comparison.'
    echo 'Set --out to the same directory to resume a run with matching settings.'
}

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo=$PWD
scenes=()
methods=()
out="${LINE_BENCHMARK_OUTPUT:-$repo/outputs/cloth-benchmark/$(date +%Y%m%d-%H%M%S)}"
robot_colliders="${LINE_BENCHMARK_ROBOT_COLLIDERS:-$repo/outputs/nedo-robot-demo/colliders}"
plan=false
shared_runtime=false
refined_robot_contact=${LINE_BENCHMARK_REFINED_ROBOT_CONTACT:-true}
while (($#)); do
    case $1 in
        --scene|--method|--out|--robot-colliders)
            if (($# < 2)) || [[ $2 == --* ]]; then echo "Missing value for $1" >&2; exit 2; fi
            case $1 in
                --scene) scenes+=("$2") ;;
                --method) methods+=("$2") ;;
                --out) out=$2 ;;
                --robot-colliders) robot_colliders=$2 ;;
            esac
            shift 2
            ;;
        --plan) plan=true; shift ;;
        --shared-contact) shared_runtime=true; shift ;;
        --refined-robot-contact) refined_robot_contact=true; shift ;;
        --vertex-robot-contact) refined_robot_contact=false; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if ((${#scenes[@]} == 0)); then
    scenes=(square-21 robot-tshirt robot-skirt square-41 square-61 square-81 square-101)
fi
if ((${#methods[@]} == 0)); then
    if $shared_runtime; then methods=(line5 nedo5 vbd-shared5); else methods=(line5 nedo10 vbd xpbd mss); fi
fi
native=()
classical=()
for method in "${methods[@]}"; do
    case $method in
        line5|nedo5|nedo10|nedo20) native+=("$method") ;;
        mss|xpbd|vbd) classical+=("$method") ;;
        vbd-shared5|vbd-shared20) shared_runtime=true ;;
        *) echo "Unknown method: $method" >&2; exit 2 ;;
    esac
done
for scene in "${scenes[@]}"; do
    case $scene in
        square-21|square-41|square-61|square-81|square-101|robot-tshirt|robot-skirt|robot-square|robot-dangle) ;;
        *) echo "Unknown scene: $scene" >&2; exit 2 ;;
    esac
done

python=${LINE_PYTHON:-$HOME/.local/share/nedo-gpu/env/bin/python}
if [[ ! -x $python && -z ${LINE_PYTHON:-} ]]; then python=python3; fi
newton_python=${LINE_NEWTON_PYTHON:-$python}
newton_source=${LINE_NEWTON_SOURCE:-$repo/outputs/line-solver-comparison/newton}
newton_site=${LINE_NEWTON_SITE:-$HOME/.cache/line-newton-benchmark}
newton_path=${LINE_NEWTON_PYTHONPATH:-$newton_site:$newton_source}
if [[ $out != /* ]]; then out="$repo/$out"; fi
if [[ $robot_colliders != /* ]]; then robot_colliders="$repo/$robot_colliders"; fi

if $plan; then
    printf 'Scenes: %s\nMethods: %s\nOutput: %s\nShared Warp runtime: %s\n' "${scenes[*]}" "${methods[*]}" "$out" "$shared_runtime"
    printf 'LiNE/NeDO Python: %s\nNewton Python: %s\nNewton path: %s\n' "$python" "$newton_python" "$newton_path"
    printf 'Common Panda colliders: %s\n' "$robot_colliders"
    printf 'Refined robot contact: %s\n' "$refined_robot_contact"
    exit 0
fi

mkdir -p -- "$out"
if ! mkdir -- "$out/.active"; then
    echo "Another run or stale lock exists at $out/.active" >&2
    exit 1
fi
gpu_logger=''
cleanup() {
    if [[ -n $gpu_logger ]]; then kill "$gpu_logger" 2>/dev/null || true; wait "$gpu_logger" 2>/dev/null || true; fi
    rmdir -- "$out/.active"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export LINE_BENCHMARK_OUTPUT="$out"
export LINE_BENCHMARK_ROBOT_COLLIDERS="$robot_colliders"
export LINE_BENCHMARK_REFINED_ROBOT_CONTACT="$refined_robot_contact"
export LINE_BENCHMARK_SHARED_RUNTIME="$shared_runtime"
LINE_BENCHMARK_REPO_COMMIT=$(git rev-parse HEAD 2>/dev/null || true)
LINE_BENCHMARK_NEWTON_COMMIT=$(git -C "$newton_source" rev-parse HEAD 2>/dev/null || true)
LINE_BENCHMARK_GPU_INFO=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || true)
export LINE_BENCHMARK_REPO_COMMIT LINE_BENCHMARK_NEWTON_COMMIT LINE_BENCHMARK_GPU_INFO

if $shared_runtime || ((${#classical[@]})); then
    PYTHONPATH="$newton_path${PYTHONPATH:+:$PYTHONPATH}" "$newton_python" -B -c 'import newton, warp; print("Newton Warp", warp.__version__)'
fi
runner=scripts/cloth_benchmark/runner.py
"$python" -Bu "$runner" --manifest --case "${scenes[@]}" --methods "${methods[@]}"

if command -v nvidia-smi >/dev/null; then
    gpu_fields=timestamp,index,name,pstate,temperature.gpu,utilization.gpu,utilization.memory,clocks.gr,clocks.mem,memory.used
    if [[ ! -s $out/gpu.csv ]]; then
        nvidia-smi --query-gpu="$gpu_fields" --format=csv,nounits > "$out/gpu.csv" || true
    fi
    nvidia-smi --query-gpu="$gpu_fields" --format=csv,noheader,nounits --loop=5 >> "$out/gpu.csv" 2> "$out/gpu-monitor.log" &
    gpu_logger=$!
fi

run_native() {
    if ((${#native[@]})); then "$python" -Bu "$runner" --case "$1" --methods "${native[@]}"; fi
}
run_newton() {
    if ((${#classical[@]})); then
        PYTHONPATH="$newton_path${PYTHONPATH:+:$PYTHONPATH}" "$newton_python" -Bu "$runner" --case "$1" --methods "${classical[@]}"
    fi
}

{
    for index in "${!scenes[@]}"; do
        scene=${scenes[index]}
        printf '\n[%s] %s\n' "$(date -Is)" "$scene"
        if $shared_runtime; then
            PYTHONPATH="$newton_path${PYTHONPATH:+:$PYTHONPATH}" "$newton_python" -Bu "$runner" --case "$scene" --methods "${methods[@]}"
        elif ((index % 2 == 0)); then run_native "$scene"; run_newton "$scene";
        else run_newton "$scene"; run_native "$scene"; fi
    done
    "$python" -Bu scripts/cloth_benchmark/audit.py
    if "$python" -B -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("matplotlib") is None)'; then
        "$python" -Bu scripts/cloth_benchmark/plot.py
    fi
} 2>&1 | tee -a "$out/run.log"
printf 'Results: %s\n' "$out"
