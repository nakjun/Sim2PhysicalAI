# QoS-Aware CUDA XPBD Cloth Simulator

This repository contains a Python + Numba CUDA research prototype for
high-resolution XPBD cloth simulation. It was developed from the user's previous
`PBD-Cloth-CUDA-Python` research code style: regular-grid cloth particles,
graph-colored constraints, CUDA prediction/projection/update kernels, benchmark
logging, and render-cut generation.

The central research direction is:

```text
same perceived quality, less time
```

Instead of solving every XPBD constraint with the same iteration budget, this
prototype allocates more solver work to perceptually important regions such as
gaze, hand-proximity, and contact regions, while reducing work in background
regions.

## Research Gap

Uniform XPBD solvers spend the same numerical effort on all constraints, even
though not all simulation errors are equally visible or interaction-critical in
XR and interactive graphics. This becomes especially limiting at high
resolutions, where constraint projection dominates frame time.

Existing heterogeneous or GPU XPBD schedulers mainly optimize throughput,
parallelism, or device assignment. They do not directly optimize solver work
around perceptual or interaction-driven importance such as:

- gaze/foveal region
- hand/controller proximity
- contact with collision objects
- haptic or interaction-critical constraints
- frame-budget or thermal pressure

This prototype explores that gap by making XPBD scheduling QoS-aware.

## Novelty

The current project novelty is not just "skip some constraints." The intended
contribution is a constraint-level QoS scheduling framework for XPBD:

1. **Perceptual Constraint Prioritization**
   - Particle priority is computed from gaze target, hand target, and sphere
     contact proximity.
   - Constraint priority is derived from endpoint particle priorities.
   - This creates an XPBD analogue of foveated rendering: important simulation
     regions get more solver work.

2. **Quality-Preserving Adaptive Iteration Budget**
   - Uniform baseline: all constraints receive 6 XPBD projection passes.
   - QoS mode:
     - low-priority constraints: 2 passes
     - medium-priority constraints: 4 passes
     - high-priority constraints: 6 passes
   - Thus gaze/hand/contact regions can retain the same pass count as uniform
     XPBD, while background regions are cheaper.

3. **Filtered QoS Constraint Batches**
   - Medium/high-priority extra passes use pre-filtered graph-colored batches.
   - This avoids launching full batches only to skip work inside the kernel.
   - The result is a real reduction in high-resolution solver work.

4. **Overhead-Aware Adaptive QoS**
   - QoS is not always beneficial because priority and batch scheduling have
     fixed overhead.
   - Adaptive mode estimates uniform work and QoS work in constraint-pass units.
   - QoS is activated only when both:

```text
estimated_savings_ratio >= adaptive_threshold
saved_constraint_pass_work >= adaptive_min_saved_work
```

   - This is designed to keep low-resolution cases close to uniform XPBD while
     preserving QoS speedups at high resolutions.

5. **Quality-Speed Trade-off Metrics**
   - The benchmark records all/medium/high-priority constraint RMS violation.
   - Sphere contact penetration is logged.
   - The generated comparison CSV includes high-priority RMS ratio:

```text
QoS high-priority RMS / Uniform high-priority RMS
```

This is the current proxy for evaluating whether perceived or interaction-local
quality is preserved.

6. **Paper-Oriented Benchmark Pipeline**
   - Runs uniform vs QoS across resolutions.
   - Records average, p95, and p99 simulation step time.
   - Records GPU utilization, memory, temperature, and power.
   - Generates PNG/PDF figures automatically.

## Current Quantitative Status

Using `outputs/res_bench_20260611_110122_figures/comparison_summary.csv`, the
current prototype shows a clear high-resolution benefit but overhead at smaller
resolutions.

| Resolution | Uniform Step | QoS Step | Speedup | Step Reduction | High RMS Ratio |
|---:|---:|---:|---:|---:|---:|
| 64 | 23.16 ms | 23.74 ms | 0.98x | -2.5% | 1.10 |
| 128 | 23.60 ms | 27.68 ms | 0.85x | -17.3% | 0.32 |
| 256 | 31.80 ms | 35.66 ms | 0.89x | -12.2% | 1.74 |
| 512 | 29.24 ms | 31.84 ms | 0.92x | -8.9% | 1.07 |
| 1024 | 77.99 ms | 46.56 ms | 1.68x | 40.3% | 1.10 |
| 2048 | 276.72 ms | 161.78 ms | 1.71x | 41.5% | 1.07 |

The strongest current claim is:

```text
At 1024-2048 resolutions, QoS-aware XPBD reduces simulation step time by
about 40-42% and p99 latency by about 38-41%, while keeping high-priority
constraint RMS within about 7-10% of uniform XPBD.
```

This suggests the method is most promising as a high-resolution XPBD scalability
technique.

## Current Limitations

- QoS overhead dominates at 64-512 resolution.
- The high-priority RMS metric is only a proxy for perceived quality.
- The current QoS mask is mostly static after `set_qos_targets()` and
  `set_sphere_collision()`.
- Contact priority is based on proximity to the sphere surface, not yet on
  robust contact manifold or impulse history.
- There is no user study or perceptual validation yet.
- There is no direct comparison against advanced solvers such as VBD, MGPBD, or
  small-step XPBD variants.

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
python examples\run_cloth.py --width 64 --height 64 --frames 120 --qos-mode adaptive --run-name adaptive_64
```

The first simulation run includes Numba CUDA compilation time. Use
`--warmup-frames` to exclude compilation, GPU clock ramp, and early simulation
transients from measured frames.

## Render Cuts

`--render-dir` saves PNG render cuts during the simulation. Render cuts include
the collision sphere by default; pass `--hide-sphere` to draw the cloth only.
Use `--render-mode priority` to visualize the QoS priority field used by the
adaptive solver.

```powershell
python examples\run_cloth.py --width 64 --height 64 --frames 120 --qos --render-dir outputs\priority --render-mode priority
```

## Metrics

Each run writes metrics to `outputs/<run-name>/` by default:

- `metrics.csv`: per-frame step, render, total, GPU utilization, memory,
  temperature, power, CUDA context memory, and quality metrics.
- `summary.json`: aggregate averages and peaks such as `avg_step_ms`,
  `avg_total_ms`, `fps_step`, `fps_total`, `p95_step_ms`, `p99_step_ms`,
  `peak_gpu_memory_used_mb`, and `peak_cuda_context_used_mb`.

Timing interpretation:

- `avg_step_ms`, `fps_step`: pure `sim.step()` XPBD/CUDA simulation timing.
- `avg_total_ms`, `fps_total`: frame timing including render-cut saving when
  enabled, excluding metric sampling overhead.
- `p95_step_ms`, `p99_step_ms`: tail latency for frame-budget analysis.

Quality metrics:

- `all_constraint_rms`
- `medium_constraint_rms`
- `high_constraint_rms`
- `contact_max_penetration`
- `contact_active_particle_ratio`

The main current quality proxy is high-priority constraint RMS.

## Resolution Benchmark

Run uniform, QoS, and adaptive QoS modes across resolutions:

```powershell
.\scripts\run_resolution_benchmark.ps1 -Frames 500
```

By default this runs:

```text
64, 128, 256, 512, 1024, 2048
```

Outputs:

```text
outputs/<run_prefix>_aggregate.csv
outputs/<run_prefix>_figures/comparison_summary.csv
outputs/<run_prefix>_figures/figure_step_time.png/.pdf
outputs/<run_prefix>_figures/figure_fps.png/.pdf
outputs/<run_prefix>_figures/figure_speedup.png/.pdf
outputs/<run_prefix>_figures/figure_quality_tradeoff.png/.pdf
outputs/<run_prefix>_figures/figure_tail_latency.png/.pdf
outputs/<run_prefix>_figures/figure_gpu_metrics.png/.pdf
```

Useful options:

```powershell
.\scripts\run_resolution_benchmark.ps1 -Frames 120 -Sizes "64,128"
.\scripts\run_resolution_benchmark.ps1 -Frames 500 -WarmupFrames 20
.\scripts\run_resolution_benchmark.ps1 -Frames 120 -QoSOnly
.\scripts\run_resolution_benchmark.ps1 -Frames 120 -UniformOnly
.\scripts\run_resolution_benchmark.ps1 -Frames 120 -AdaptiveOnly
.\scripts\run_resolution_benchmark.ps1 -Frames 120 -AdaptiveThreshold 0.2 -AdaptiveMinSavedWork 1000000
.\scripts\run_resolution_benchmark.ps1 -Frames 120 -SkipAnalysis
```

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
sim.set_sphere_collision(center=(1.0, 0.55, 1.0), radius=0.35, enabled=True)
sim.step()

positions = sim.get_positions()
quality = sim.compute_quality_metrics(positions)
```

## Research Roadmap

High-priority next steps:

1. Add overhead-aware switching so QoS is disabled or simplified at low
   resolutions. Initial adaptive mode is implemented; it now needs full
   benchmark validation.
2. Tune QoS budgets to keep high-priority RMS ratio under 1.05 at 1024-2048.
3. Replace static QoS masks with dynamic gaze/hand/contact updates.
4. Add contact-history-aware priority from actual collision response.
5. Compare against stronger baselines such as small-step XPBD, VBD, and MGPBD.
6. Add visual/perceptual validation, ideally with XR interaction tasks.

## Target Venues

Current best-fit framing:

```text
QoS-aware XPBD scheduling for high-resolution cloth simulation.
```

Recommended venue direction:

- Primary: Computer Graphics Forum
- Stretch with XR/perceptual validation: IEEE TVCG
- Safer graphics systems target: Computers & Graphics
- Ambitious only with stronger solver novelty: ACM TOG
