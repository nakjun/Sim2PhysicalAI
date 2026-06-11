"""Analyze XPBD resolution benchmark CSVs and generate paper-ready figures."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class BenchmarkRow:
    run_name: str
    mode: str
    width: int
    height: int
    frames: int
    avg_step_ms: float
    avg_total_ms: float
    std_step_ms: float
    p95_step_ms: float
    p99_step_ms: float
    std_total_ms: float
    p95_total_ms: float
    p99_total_ms: float
    fps_step: float
    fps_total: float
    avg_gpu_util_pct: float
    peak_gpu_util_pct: float
    peak_gpu_memory_used_mb: float
    peak_cuda_context_used_mb: float
    avg_gpu_power_w: float
    peak_gpu_power_w: float
    avg_all_constraint_rms: float
    avg_high_constraint_rms: float
    avg_medium_constraint_rms: float
    peak_contact_max_penetration: float
    avg_contact_max_penetration: float


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", type=Path, required=True, help="Aggregate CSV from run_resolution_benchmark.ps1")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for generated figures and tables")
    parser.add_argument("--title", type=str, default="XPBD Resolution Scaling")
    args = parser.parse_args()

    rows = read_rows(args.aggregate)
    if not rows:
        raise ValueError(f"No benchmark rows found: {args.aggregate}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison = build_comparison(rows)
    write_comparison_csv(args.output_dir / "comparison_summary.csv", comparison)

    plot_step_time(rows, args.output_dir, args.title)
    plot_fps(rows, args.output_dir, args.title)
    plot_speedup(comparison, args.output_dir, args.title)
    plot_quality_tradeoff(comparison, args.output_dir, args.title)
    plot_tail_latency(rows, args.output_dir, args.title)
    plot_gpu_metrics(rows, args.output_dir, args.title)

    print(f"analysis_input={args.aggregate}")
    print(f"figures_dir={args.output_dir}")
    print(f"comparison_csv={args.output_dir / 'comparison_summary.csv'}")


def read_rows(path: Path) -> list[BenchmarkRow]:
    rows: list[BenchmarkRow] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            rows.append(
                BenchmarkRow(
                    run_name=raw["run_name"],
                    mode=raw["mode"],
                    width=int(float(raw["width"])),
                    height=int(float(raw["height"])),
                    frames=int(float(raw["frames"])),
                    avg_step_ms=to_float(raw["avg_step_ms"]),
                    avg_total_ms=to_float(raw["avg_total_ms"]),
                    std_step_ms=to_float(raw.get("std_step_ms", "")),
                    p95_step_ms=to_float(raw.get("p95_step_ms", "")),
                    p99_step_ms=to_float(raw.get("p99_step_ms", "")),
                    std_total_ms=to_float(raw.get("std_total_ms", "")),
                    p95_total_ms=to_float(raw.get("p95_total_ms", "")),
                    p99_total_ms=to_float(raw.get("p99_total_ms", "")),
                    fps_step=to_float(raw["fps_step"]),
                    fps_total=to_float(raw["fps_total"]),
                    avg_gpu_util_pct=to_float(raw["avg_gpu_util_pct"]),
                    peak_gpu_util_pct=to_float(raw["peak_gpu_util_pct"]),
                    peak_gpu_memory_used_mb=to_float(raw["peak_gpu_memory_used_mb"]),
                    peak_cuda_context_used_mb=to_float(raw["peak_cuda_context_used_mb"]),
                    avg_gpu_power_w=to_float(raw["avg_gpu_power_w"]),
                    peak_gpu_power_w=to_float(raw["peak_gpu_power_w"]),
                    avg_all_constraint_rms=to_float(raw.get("avg_all_constraint_rms", "")),
                    avg_high_constraint_rms=to_float(raw.get("avg_high_constraint_rms", "")),
                    avg_medium_constraint_rms=to_float(raw.get("avg_medium_constraint_rms", "")),
                    peak_contact_max_penetration=to_float(raw.get("peak_contact_max_penetration", "")),
                    avg_contact_max_penetration=to_float(raw.get("avg_contact_max_penetration", "")),
                )
            )
    return sorted(rows, key=lambda r: (r.width, r.mode))


def build_comparison(rows: Iterable[BenchmarkRow]) -> list[dict[str, float | int]]:
    by_size: dict[int, dict[str, BenchmarkRow]] = {}
    for row in rows:
        by_size.setdefault(row.width, {})[row.mode] = row

    comparison: list[dict[str, float | int]] = []
    for size in sorted(by_size):
        modes = by_size[size]
        if "uniform" not in modes or "qos" not in modes:
            continue
        uniform = modes["uniform"]
        qos = modes["qos"]
        speedup = uniform.avg_step_ms / qos.avg_step_ms if qos.avg_step_ms > 0 else np.nan
        reduction = (1.0 - qos.avg_step_ms / uniform.avg_step_ms) * 100.0 if uniform.avg_step_ms > 0 else np.nan
        high_error_ratio = (
            qos.avg_high_constraint_rms / uniform.avg_high_constraint_rms
            if uniform.avg_high_constraint_rms > 0
            else np.nan
        )
        comparison.append(
            {
                "width": size,
                "height": size,
                "uniform_avg_step_ms": uniform.avg_step_ms,
                "qos_avg_step_ms": qos.avg_step_ms,
                "uniform_fps_step": uniform.fps_step,
                "qos_fps_step": qos.fps_step,
                "uniform_p95_step_ms": uniform.p95_step_ms,
                "qos_p95_step_ms": qos.p95_step_ms,
                "uniform_p99_step_ms": uniform.p99_step_ms,
                "qos_p99_step_ms": qos.p99_step_ms,
                "speedup_x": speedup,
                "step_time_reduction_pct": reduction,
                "uniform_high_constraint_rms": uniform.avg_high_constraint_rms,
                "qos_high_constraint_rms": qos.avg_high_constraint_rms,
                "high_constraint_rms_ratio": high_error_ratio,
                "uniform_contact_penetration": uniform.avg_contact_max_penetration,
                "qos_contact_penetration": qos.avg_contact_max_penetration,
                "uniform_peak_memory_mb": uniform.peak_gpu_memory_used_mb,
                "qos_peak_memory_mb": qos.peak_gpu_memory_used_mb,
            }
        )
    return comparison


def write_comparison_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_step_time(rows: list[BenchmarkRow], output_dir: Path, title: str) -> None:
    sizes, uniform, qos = series_by_mode(rows, "avg_step_ms")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(sizes))
    width = 0.36
    ax.bar(x - width / 2, uniform, width, label="Uniform XPBD", color="#4c78a8")
    ax.bar(x + width / 2, qos, width, label="QoS XPBD", color="#f58518")
    ax.set_xticks(x, [f"{s}x{s}" for s in sizes])
    ax.set_ylabel("Average simulation step time (ms)")
    ax.set_xlabel("Cloth resolution")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    annotate_bars(ax)
    save_figure(fig, output_dir / "figure_step_time")


def plot_fps(rows: list[BenchmarkRow], output_dir: Path, title: str) -> None:
    sizes, uniform, qos = series_by_mode(rows, "fps_step")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(sizes, uniform, marker="o", linewidth=2.2, label="Uniform XPBD", color="#4c78a8")
    ax.plot(sizes, qos, marker="s", linewidth=2.2, label="QoS XPBD", color="#f58518")
    ax.axhline(60.0, linestyle="--", linewidth=1.2, color="#777777", label="60 FPS")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [f"{s}x{s}" for s in sizes])
    ax.set_ylabel("Pure simulation FPS")
    ax.set_xlabel("Cloth resolution")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    save_figure(fig, output_dir / "figure_fps")


def plot_speedup(comparison: list[dict[str, float | int]], output_dir: Path, title: str) -> None:
    if not comparison:
        return
    sizes = [int(row["width"]) for row in comparison]
    speedup = [float(row["speedup_x"]) for row in comparison]
    reduction = [float(row["step_time_reduction_pct"]) for row in comparison]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar([f"{s}x{s}" for s in sizes], speedup, color="#54a24b", width=0.55)
    ax.axhline(1.0, linestyle="--", linewidth=1.2, color="#777777")
    ax.set_ylabel("Speedup over uniform XPBD (x)")
    ax.set_xlabel("Cloth resolution")
    ax.set_title(f"{title}: QoS Speedup")
    ax.grid(axis="y", alpha=0.25)
    for bar, pct in zip(bars, reduction):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{bar.get_height():.2f}x\n{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    save_figure(fig, output_dir / "figure_speedup")


def plot_gpu_metrics(rows: list[BenchmarkRow], output_dir: Path, title: str) -> None:
    sizes, uniform_util, qos_util = series_by_mode(rows, "avg_gpu_util_pct")
    _, uniform_mem, qos_mem = series_by_mode(rows, "peak_gpu_memory_used_mb")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    axes[0].plot(sizes, uniform_util, marker="o", linewidth=2.0, label="Uniform", color="#4c78a8")
    axes[0].plot(sizes, qos_util, marker="s", linewidth=2.0, label="QoS", color="#f58518")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(sizes, [str(s) for s in sizes])
    axes[0].set_xlabel("Resolution")
    axes[0].set_ylabel("Average GPU utilization (%)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].plot(sizes, uniform_mem, marker="o", linewidth=2.0, label="Uniform", color="#4c78a8")
    axes[1].plot(sizes, qos_mem, marker="s", linewidth=2.0, label="QoS", color="#f58518")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(sizes, [str(s) for s in sizes])
    axes[1].set_xlabel("Resolution")
    axes[1].set_ylabel("Peak GPU memory (MB)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    fig.suptitle(f"{title}: GPU Metrics")
    fig.tight_layout()
    save_figure(fig, output_dir / "figure_gpu_metrics")


def plot_tail_latency(rows: list[BenchmarkRow], output_dir: Path, title: str) -> None:
    sizes, uniform_p95, qos_p95 = series_by_mode(rows, "p95_step_ms")
    _, uniform_p99, qos_p99 = series_by_mode(rows, "p99_step_ms")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    x = np.arange(len(sizes))
    width = 0.36
    labels = [f"{s}x{s}" for s in sizes]

    axes[0].bar(x - width / 2, uniform_p95, width, label="Uniform", color="#4c78a8")
    axes[0].bar(x + width / 2, qos_p95, width, label="QoS", color="#f58518")
    axes[0].set_title("P95 step time")
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("Step time (ms)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].bar(x - width / 2, uniform_p99, width, label="Uniform", color="#4c78a8")
    axes[1].bar(x + width / 2, qos_p99, width, label="QoS", color="#f58518")
    axes[1].set_title("P99 step time")
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)

    fig.suptitle(f"{title}: Tail Latency")
    save_figure(fig, output_dir / "figure_tail_latency")


def plot_quality_tradeoff(comparison: list[dict[str, float | int]], output_dir: Path, title: str) -> None:
    if not comparison:
        return
    sizes = [int(row["width"]) for row in comparison]
    reduction = [float(row["step_time_reduction_pct"]) for row in comparison]
    quality_ratio = [float(row["high_constraint_rms_ratio"]) for row in comparison]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(reduction, quality_ratio, s=82, color="#e45756")
    for size, x, y in zip(sizes, reduction, quality_ratio):
        if np.isfinite(x) and np.isfinite(y):
            ax.text(x, y, f" {size}", va="center", fontsize=9)
    ax.axhline(1.0, linestyle="--", linewidth=1.2, color="#777777")
    ax.set_xlabel("Step time reduction vs uniform (%)")
    ax.set_ylabel("High-priority RMS error ratio (QoS / Uniform)")
    ax.set_title(f"{title}: Quality-Speed Trade-off")
    ax.grid(alpha=0.25)
    save_figure(fig, output_dir / "figure_quality_tradeoff")


def series_by_mode(rows: list[BenchmarkRow], attr: str) -> tuple[list[int], list[float], list[float]]:
    by_size: dict[int, dict[str, BenchmarkRow]] = {}
    for row in rows:
        by_size.setdefault(row.width, {})[row.mode] = row
    sizes = sorted(size for size, modes in by_size.items() if "uniform" in modes and "qos" in modes)
    uniform = [float(getattr(by_size[size]["uniform"], attr)) for size in sizes]
    qos = [float(getattr(by_size[size]["qos"], attr)) for size in sizes]
    return sizes, uniform, qos


def annotate_bars(ax) -> None:
    for patch in ax.patches:
        height = patch.get_height()
        if not np.isfinite(height):
            continue
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            height,
            f"{height:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def save_figure(fig, stem: Path) -> None:
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def to_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


if __name__ == "__main__":
    main()
