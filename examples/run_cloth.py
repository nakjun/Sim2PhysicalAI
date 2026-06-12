"""Run a CUDA XPBD cloth benchmark and optionally save render cuts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
from numba import cuda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from xpbd_cuda import QoSConfig, XPBDClothSimulator, XPBDMaterial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--qos", action="store_true", help="Enable QoS mode; equivalent to --qos-mode qos")
    parser.add_argument(
        "--qos-mode",
        choices=("uniform", "qos", "adaptive"),
        default="uniform",
        help="Solver scheduling mode",
    )
    parser.add_argument("--qos-adaptive-threshold", type=float, default=0.20)
    parser.add_argument("--qos-adaptive-min-saved-work", type=float, default=1_000_000.0)
    parser.add_argument("--qos-gaze-radius", type=float, default=1.5)
    parser.add_argument("--qos-hand-radius", type=float, default=0.75)
    parser.add_argument("--qos-contact-radius", type=float, default=0.25)
    parser.add_argument("--qos-low-iterations", type=int, default=2)
    parser.add_argument("--qos-medium-extra", type=int, default=2)
    parser.add_argument("--qos-high-extra", type=int, default=2)
    parser.add_argument("--qos-medium-threshold", type=float, default=0.35)
    parser.add_argument("--qos-high-threshold", type=float, default=0.50)
    parser.add_argument("--preview", type=Path, default=None, help="Optional PNG path for final frame")
    parser.add_argument("--render-dir", type=Path, default=None, help="Directory for per-frame render cuts")
    parser.add_argument("--render-every", type=int, default=10, help="Save one render cut every N frames")
    parser.add_argument(
        "--render-mode",
        choices=("surface", "priority"),
        default="surface",
        help="Render cloth surface or QoS priority heatmap",
    )
    parser.add_argument("--render-dpi", type=int, default=140)
    parser.add_argument("--hide-sphere", action="store_true", help="Do not draw the collision sphere")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Experiment output root")
    parser.add_argument("--run-name", type=str, default=None, help="Optional experiment run folder name")
    parser.add_argument("--no-metrics", action="store_true", help="Disable CSV/JSON metric export")
    parser.add_argument("--no-quality-metrics", action="store_true", help="Disable CPU-side quality metric export")
    args = parser.parse_args()
    if args.render_every <= 0:
        raise ValueError("--render-every must be positive")

    run_name = args.run_name or datetime.now().strftime("xpbd_%Y%m%d_%H%M%S")
    output_dir = args.output_dir / run_name
    if not args.no_metrics:
        output_dir.mkdir(parents=True, exist_ok=True)

    requested_mode = "qos" if args.qos and args.qos_mode == "uniform" else args.qos_mode
    qos = QoSConfig(
        enabled=requested_mode != "uniform",
        mode=requested_mode,
        adaptive_threshold=args.qos_adaptive_threshold,
        adaptive_min_saved_work=args.qos_adaptive_min_saved_work,
        gaze_radius=args.qos_gaze_radius,
        hand_radius=args.qos_hand_radius,
        contact_radius=args.qos_contact_radius,
        low_iterations=args.qos_low_iterations,
        medium_extra_iterations=args.qos_medium_extra,
        high_extra_iterations=args.qos_high_extra,
        medium_threshold=args.qos_medium_threshold,
        high_threshold=args.qos_high_threshold,
    )
    material = XPBDMaterial(
        stretch_compliance=1.0e-7,
        shear_compliance=5.0e-7,
        bending_compliance=5.0e-4,
    )
    sim = XPBDClothSimulator(
        args.width,
        args.height,
        physical_width=2.0,
        substeps=args.substeps,
        solver_iterations=args.iterations,
        material=material,
        qos=qos,
        pin_mode="top_corners",
    )

    sim.set_sphere_collision(center=(1.0, 0.55, 1.0), radius=0.35, enabled=True)
    sim.set_qos_targets(gaze_point=(1.0, 1.0, 1.0), hand_point=(1.0, 0.55, 1.0))

    # Warm-up includes CUDA compilation and early GPU clock/physics transients.
    for _ in range(max(1, args.warmup_frames)):
        sim.step()

    started = time.perf_counter()
    metric_rows = []
    saved_cuts = 0
    if args.render_dir is not None:
        args.render_dir.mkdir(parents=True, exist_ok=True)

    for frame_idx in range(args.frames):
        frame_started = time.perf_counter()
        render_ms = 0.0
        stats = sim.step()
        frame_number = frame_idx + 1

        if args.render_dir is not None and (
            frame_number % args.render_every == 0 or frame_number == args.frames
        ):
            render_started = time.perf_counter()
            out_path = args.render_dir / f"frame_{frame_number:04d}.png"
            save_render_cut(
                sim,
                out_path,
                mode=args.render_mode,
                frame_number=frame_number,
                dpi=args.render_dpi,
                draw_sphere=not args.hide_sphere,
            )
            render_ms = (time.perf_counter() - render_started) * 1000.0
            saved_cuts += 1
        total_ms = (time.perf_counter() - frame_started) * 1000.0
        quality_metric_started = time.perf_counter()
        quality_metrics = (
            {}
            if args.no_quality_metrics
            else sim.compute_quality_metrics()
        )
        quality_sample_ms = (time.perf_counter() - quality_metric_started) * 1000.0
        gpu_metric_started = time.perf_counter()
        gpu_metrics = sample_gpu_metrics()
        metric_sample_ms = (time.perf_counter() - gpu_metric_started) * 1000.0
        metric_rows.append(
            {
                "frame": frame_number,
                "step_ms": stats.step_time_ms,
                "render_ms": render_ms,
                "total_ms": total_ms,
                "metric_sample_ms": metric_sample_ms,
                "quality_sample_ms": quality_sample_ms,
                "solver_passes": stats.solver_passes,
                "qos_enabled": stats.qos_enabled,
                "qos_mode": stats.qos_mode,
                "active_solver_mode": stats.active_solver_mode,
                "estimated_qos_savings_ratio": stats.estimated_qos_savings_ratio,
                "estimated_qos_saved_work": stats.estimated_qos_saved_work,
                **quality_metrics,
                **gpu_metrics,
            }
        )
    elapsed = time.perf_counter() - started
    summary = build_summary(args, sim, metric_rows, elapsed, saved_cuts, output_dir)

    if not args.no_metrics:
        write_metrics(output_dir, metric_rows, summary)

    print(f"frames={args.frames}")
    print(f"resolution={args.width}x{args.height}")
    print(f"qos_mode={summary['qos_mode']}")
    print(f"active_solver_mode={summary['active_solver_mode']}")
    print(f"estimated_qos_savings_ratio={summary['estimated_qos_savings_ratio']:.3f}")
    print(f"estimated_qos_saved_work={summary['estimated_qos_saved_work']:.0f}")
    print(f"avg_step_ms={summary['avg_step_ms']:.3f}")
    print(f"avg_total_ms={summary['avg_total_ms']:.3f}")
    print(f"fps_step={summary['fps_step']:.2f}")
    print(f"fps_total={summary['fps_total']:.2f}")
    print(f"avg_gpu_util_pct={summary['avg_gpu_util_pct']:.2f}")
    print(f"peak_gpu_util_pct={summary['peak_gpu_util_pct']:.2f}")
    print(f"peak_gpu_memory_used_mb={summary['peak_gpu_memory_used_mb']:.2f}")
    print(f"peak_cuda_context_used_mb={summary['peak_cuda_context_used_mb']:.2f}")
    print(f"last_solver_passes={sim.stats.solver_passes}")
    if not args.no_metrics:
        print(f"metrics_csv={output_dir / 'metrics.csv'}")
        print(f"summary_json={output_dir / 'summary.json'}")
    if args.render_dir is not None:
        print(f"render_cuts={saved_cuts}")
        print(f"render_dir={args.render_dir}")

    if args.preview is not None:
        save_render_cut(
            sim,
            args.preview,
            mode=args.render_mode,
            frame_number=args.frames,
            dpi=args.render_dpi,
            draw_sphere=not args.hide_sphere,
        )


def sample_gpu_metrics() -> dict[str, float | str | None]:
    metrics: dict[str, float | str | None] = {
        "gpu_util_pct": np.nan,
        "gpu_memory_used_mb": np.nan,
        "gpu_memory_total_mb": np.nan,
        "gpu_temperature_c": np.nan,
        "gpu_power_w": np.nan,
        "cuda_context_used_mb": np.nan,
        "cuda_context_free_mb": np.nan,
        "cuda_context_total_mb": np.nan,
        "gpu_metrics_source": "none",
    }

    try:
        free_bytes, total_bytes = cuda.current_context().get_memory_info()
        used_bytes = total_bytes - free_bytes
        metrics["cuda_context_used_mb"] = used_bytes / (1024.0 * 1024.0)
        metrics["cuda_context_free_mb"] = free_bytes / (1024.0 * 1024.0)
        metrics["cuda_context_total_mb"] = total_bytes / (1024.0 * 1024.0)
        metrics["gpu_metrics_source"] = "cuda_context"
    except Exception:
        pass

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        first_gpu = result.stdout.strip().splitlines()[0]
        values = [item.strip() for item in first_gpu.split(",")]
        metrics["gpu_util_pct"] = _parse_float(values[0])
        metrics["gpu_memory_used_mb"] = _parse_float(values[1])
        metrics["gpu_memory_total_mb"] = _parse_float(values[2])
        metrics["gpu_temperature_c"] = _parse_float(values[3])
        metrics["gpu_power_w"] = _parse_float(values[4])
        metrics["gpu_metrics_source"] = "nvidia-smi+cuda_context"
    except Exception:
        pass

    return metrics


def build_summary(
    args: argparse.Namespace,
    sim: XPBDClothSimulator,
    rows: list[dict[str, float | str | bool | None]],
    elapsed_s: float,
    saved_cuts: int,
    output_dir: Path,
) -> dict[str, object]:
    step_ms = _column(rows, "step_ms")
    total_ms = _column(rows, "total_ms")
    render_ms = _column(rows, "render_ms")
    gpu_util = _column(rows, "gpu_util_pct")
    gpu_memory = _column(rows, "gpu_memory_used_mb")
    cuda_context = _column(rows, "cuda_context_used_mb")
    temp = _column(rows, "gpu_temperature_c")
    power = _column(rows, "gpu_power_w")
    all_rms = _column(rows, "all_constraint_rms")
    high_rms = _column(rows, "high_constraint_rms")
    medium_rms = _column(rows, "medium_constraint_rms")
    contact_pen = _column(rows, "contact_max_penetration")
    quality_sample = _column(rows, "quality_sample_ms")
    requested_mode = "qos" if args.qos and args.qos_mode == "uniform" else args.qos_mode

    avg_step_ms = _nanmean(step_ms)
    avg_total_ms = _nanmean(total_ms)
    return {
        "run_name": output_dir.name,
        "frames": args.frames,
        "warmup_frames": args.warmup_frames,
        "resolution": f"{args.width}x{args.height}",
        "width": args.width,
        "height": args.height,
        "substeps": args.substeps,
        "iterations": args.iterations,
        "qos": requested_mode != "uniform",
        "qos_mode": requested_mode,
        "active_solver_mode": rows[-1].get("active_solver_mode", "uniform") if rows else "uniform",
        "estimated_qos_savings_ratio": _last_float(rows, "estimated_qos_savings_ratio"),
        "estimated_qos_saved_work": _last_float(rows, "estimated_qos_saved_work"),
        "qos_adaptive_threshold": args.qos_adaptive_threshold,
        "qos_adaptive_min_saved_work": args.qos_adaptive_min_saved_work,
        "qos_low_iterations": args.qos_low_iterations,
        "qos_medium_extra": args.qos_medium_extra,
        "qos_high_extra": args.qos_high_extra,
        "qos_medium_threshold": args.qos_medium_threshold,
        "qos_high_threshold": args.qos_high_threshold,
        "qos_gaze_radius": args.qos_gaze_radius,
        "qos_hand_radius": args.qos_hand_radius,
        "qos_contact_radius": args.qos_contact_radius,
        "render_enabled": args.render_dir is not None,
        "render_mode": args.render_mode,
        "render_cuts": saved_cuts,
        "quality_metrics_enabled": not args.no_quality_metrics,
        "wall_elapsed_s": elapsed_s,
        "avg_step_ms": avg_step_ms,
        "avg_total_ms": avg_total_ms,
        "avg_render_ms": _nanmean(render_ms),
        "avg_quality_sample_ms": _nanmean(quality_sample),
        "std_step_ms": _nanstd(step_ms),
        "p95_step_ms": _nanpercentile(step_ms, 95.0),
        "p99_step_ms": _nanpercentile(step_ms, 99.0),
        "std_total_ms": _nanstd(total_ms),
        "p95_total_ms": _nanpercentile(total_ms, 95.0),
        "p99_total_ms": _nanpercentile(total_ms, 99.0),
        "max_step_ms": _nanmax(step_ms),
        "max_total_ms": _nanmax(total_ms),
        "fps_step": 1000.0 / avg_step_ms if avg_step_ms > 0 else float("nan"),
        "fps_total": 1000.0 / avg_total_ms if avg_total_ms > 0 else float("nan"),
        "avg_gpu_util_pct": _nanmean(gpu_util),
        "peak_gpu_util_pct": _nanmax(gpu_util),
        "avg_gpu_memory_used_mb": _nanmean(gpu_memory),
        "peak_gpu_memory_used_mb": _nanmax(gpu_memory),
        "peak_cuda_context_used_mb": _nanmax(cuda_context),
        "avg_gpu_temperature_c": _nanmean(temp),
        "peak_gpu_temperature_c": _nanmax(temp),
        "avg_gpu_power_w": _nanmean(power),
        "peak_gpu_power_w": _nanmax(power),
        "avg_all_constraint_rms": _nanmean(all_rms),
        "avg_high_constraint_rms": _nanmean(high_rms),
        "avg_medium_constraint_rms": _nanmean(medium_rms),
        "peak_contact_max_penetration": _nanmax(contact_pen),
        "avg_contact_max_penetration": _nanmean(contact_pen),
        "last_solver_passes": sim.stats.solver_passes,
    }


def write_metrics(
    output_dir: Path,
    rows: list[dict[str, float | str | bool | None]],
    summary: dict[str, object],
) -> None:
    metrics_path = output_dir / "metrics.csv"
    summary_path = output_dir / "summary.json"
    fieldnames = list(rows[0].keys()) if rows else []
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=True)


def _parse_float(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return float("nan")


def _column(rows: list[dict[str, object]], key: str) -> np.ndarray:
    return np.asarray([row.get(key, np.nan) for row in rows], dtype=np.float64)


def _last_float(rows: list[dict[str, object]], key: str) -> float:
    if not rows:
        return float("nan")
    try:
        return float(rows[-1].get(key, float("nan")))
    except (TypeError, ValueError):
        return float("nan")


def _nanmean(values: np.ndarray) -> float:
    return float(np.nanmean(values)) if np.any(~np.isnan(values)) else float("nan")


def _nanmax(values: np.ndarray) -> float:
    return float(np.nanmax(values)) if np.any(~np.isnan(values)) else float("nan")


def _nanstd(values: np.ndarray) -> float:
    return float(np.nanstd(values)) if np.any(~np.isnan(values)) else float("nan")


def _nanpercentile(values: np.ndarray, percentile: float) -> float:
    return float(np.nanpercentile(values, percentile)) if np.any(~np.isnan(values)) else float("nan")


def save_render_cut(
    sim: XPBDClothSimulator,
    out_path: Path,
    *,
    mode: str = "surface",
    frame_number: int | None = None,
    dpi: int = 140,
    draw_sphere: bool = True,
) -> None:
    import matplotlib.pyplot as plt

    pos = sim.get_positions()
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")

    if mode == "priority":
        ax.plot_trisurf(
            pos[:, 0],
            pos[:, 2],
            pos[:, 1],
            triangles=sim.faces,
            linewidth=0.05,
            color="#a6adb7",
            alpha=0.22,
            shade=True,
        )
        priorities = sim.get_particle_priorities()
        scatter = ax.scatter(
            pos[:, 0],
            pos[:, 2],
            pos[:, 1],
            c=priorities,
            cmap="magma",
            s=6,
            vmin=0.0,
            vmax=1.0,
            depthshade=False,
        )
        fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.08, label="QoS priority")
        title = "CUDA XPBD Cloth - QoS Priority"
    else:
        ax.plot_trisurf(
            pos[:, 0],
            pos[:, 2],
            pos[:, 1],
            triangles=sim.faces,
            linewidth=0.1,
            color="#4c78a8",
            alpha=0.95,
            shade=True,
        )
        title = "CUDA XPBD Cloth"

    if draw_sphere:
        sphere = sim.get_sphere()
        if sphere is not None:
            _draw_sphere(ax, sphere)

    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_zlabel("y")
    if frame_number is not None:
        title = f"{title} | frame {frame_number}"
    ax.set_title(title)
    ax.view_init(elev=26, azim=-135)
    _set_equalish_axes(ax, pos)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"render={out_path}")


def _draw_sphere(ax, sphere: np.ndarray) -> None:
    import numpy as np

    cx, cy, cz, radius = [float(v) for v in sphere]
    u = np.linspace(0.0, 2.0 * np.pi, 40)
    v = np.linspace(0.0, np.pi, 20)
    x = cx + radius * np.outer(np.cos(u), np.sin(v))
    y = cz + radius * np.outer(np.sin(u), np.sin(v))
    z = cy + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(
        x,
        y,
        z,
        color="#d45b48",
        alpha=0.32,
        linewidth=0,
        shade=True,
    )
    ax.plot_wireframe(x, y, z, color="#8f2e24", linewidth=0.25, alpha=0.28)


def _set_equalish_axes(ax, pos: np.ndarray) -> None:
    mins = pos.min(axis=0)
    maxs = pos.max(axis=0)
    centers = (mins + maxs) * 0.5
    radius = max(float(np.max(maxs - mins)) * 0.58, 1.0e-3)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[2] - radius, centers[2] + radius)
    ax.set_zlim(centers[1] - radius, centers[1] + radius)


if __name__ == "__main__":
    main()
