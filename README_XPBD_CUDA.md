# CUDA XPBD Cloth Simulator

This repository now includes a compact Python + Numba CUDA XPBD cloth simulator
under `xpbd_cuda/`. The implementation follows the structure of the reference
`PBD-Cloth-CUDA-Python` project: regular-grid cloth particles, graph-colored
constraints, CUDA prediction/projection/update kernels, and optional
QoS-aware adaptive solver passes for XR-style experiments.

## Features

- XPBD stretch, shear, and bending distance constraints
- Graph coloring to avoid write races during in-place CUDA projection
- Plane and sphere collision
- Optional QoS-aware scheduling:
  - base iterations for all constraints
  - extra iterations for medium/high priority regions near gaze or hand targets
  - per-particle and per-constraint priority buffers on GPU

## Quick Start

```powershell
pip install -r requirements_xpbd.txt
python tests\smoke_topology.py
python examples\run_cloth.py --width 64 --height 64 --frames 120
python examples\run_cloth.py --width 64 --height 64 --frames 120 --qos --preview outputs\xpbd_preview.png
python examples\run_cloth.py --width 64 --height 64 --frames 120 --qos --render-dir outputs\cuts --render-every 20
python examples\run_cloth.py --width 64 --height 64 --frames 120 --qos --render-dir outputs\priority --render-mode priority
python examples\run_cloth.py --width 64 --height 64 --frames 120 --run-name bench_64
python examples\run_cloth.py --width 64 --height 64 --frames 120 --qos --run-name qos_perceived_64
.\scripts\run_resolution_benchmark.ps1 -Frames 120
```

The first simulation run includes Numba CUDA compilation time. The benchmark
prints average step time after one warm-up step.

`--render-dir` saves PNG render cuts during the simulation. Render cuts include
the collision sphere by default; pass `--hide-sphere` to draw the cloth only.
Use `--render-mode priority` to visualize the QoS priority field used by the
adaptive solver.

Each run writes metrics to `outputs/<run-name>/` by default:

- `metrics.csv`: per-frame step, render, total, GPU utilization, memory,
  temperature, power, CUDA context memory, and quality metrics.
- `summary.json`: aggregate averages and peaks such as `avg_step_ms`,
  `avg_total_ms`, `fps_step`, `fps_total`, `p95_step_ms`, `p99_step_ms`,
  `peak_gpu_memory_used_mb`, and `peak_cuda_context_used_mb`.

`avg_step_ms` and `fps_step` are pure simulation timings. `avg_total_ms` and
`fps_total` include render-cut saving when enabled, but exclude metric sampling
overhead.

Quality metrics include all/medium/high-priority constraint RMS violation and
sphere contact penetration. The high-priority RMS is the main proxy for the
"same perceived quality, less time" claim.

For resolution scaling experiments, use:

```powershell
.\scripts\run_resolution_benchmark.ps1 -Frames 120
```

This runs uniform and QoS modes for `64,128,256,512,1024,2048` by default and
writes an aggregate CSV such as `outputs/res_bench_<timestamp>_aggregate.csv`.
It also runs `scripts/analyze_benchmark_results.py` to generate paper-ready
PNG/PDF figures and `comparison_summary.csv` under
`outputs/res_bench_<timestamp>_figures/`. You can change the set with `-Sizes
"64,128"`, run only one mode with `-QoSOnly` or `-UniformOnly`, or skip figure
generation with `-SkipAnalysis`.

Use `-WarmupFrames` to exclude CUDA compilation, GPU clock ramp, and early
simulation transients from the measured frames.

## Main API

```python
from xpbd_cuda import QoSConfig, XPBDClothSimulator, XPBDMaterial

sim = XPBDClothSimulator(
    64,
    64,
    material=XPBDMaterial(stretch_compliance=1e-7),
    qos=QoSConfig(enabled=True),
)
sim.set_qos_targets(gaze_point=(1.0, 1.0, 1.0), hand_point=(1.0, 0.5, 1.0))
sim.step()
positions = sim.get_positions()
```

## Notes for the QoS Scheduler Research Path

The current QoS scheduler is intentionally simple and hackable. It computes
particle priorities from gaze, hand proximity, and sphere contact proximity,
then assigns each constraint the maximum priority of its endpoints. The solver
performs low-priority passes for the full cloth and extra passes only for
medium/high-priority constraints.

The default QoS budget is tuned for a "same perceived quality, less time"
experiment:

- low-priority constraints: 2 passes
- medium-priority constraints: 4 passes
- high-priority constraints: 6 passes

With a uniform `--iterations 6` baseline, the gaze/hand/contact regions receive
the same number of XPBD projection passes while peripheral/background regions
receive fewer passes.

This is a good base for the next research iterations:

- replace point-distance priority with real eye-tracking and visibility terms
- add thermal or frame-time feedback to `QoSConfig`
- add contact-derived priority from collision kernels
- compare against uniform XPBD using foveal/contact-local constraint error
