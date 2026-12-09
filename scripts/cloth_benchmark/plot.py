"""Plot cloth benchmark latency and contact metrics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from runner import CASES, OUT, SHARED_METHODS


STYLE = {
    "mss": ("MSS", "#B94E27", "D", "-"),
    "xpbd": ("XPBD", "#6C5794", "^", "-."),
    "vbd": ("VBD", "#267766", "v", "-"),
    "vbd-shared5": ("VBD + DAT (5 sweeps)", "#267766", "v", "-"),
    "vbd-shared20": ("VBD + DAT (20 sweeps)", "#758348", "P", "--"),
    "nedo5": ("NeDO (5 updates)", "#536071", "o", "--"),
    "nedo10": ("NeDO (10 updates)", "#536071", "o", "--"),
    "nedo20": ("NeDO (20 updates)", "#526E81", "p", "-."),
    "line5": ("LiNE (5 updates)", "#006896", "s", "-"),
}
INK = "#172332"
GRID = "#D9E0E8"
AXIS = "#8996A4"
DEADLINE = 1000 / 60


def load_entries(path):
    if path.suffix.lower() != ".csv":
        entries = json.loads(path.read_text(encoding="utf-8"))
        for row in entries:
            if "unsafe_frames" in row:
                row["unsafe_path_count"] = len(row["unsafe_frames"])
        return entries
    with path.open(newline="", encoding="utf-8-sig") as stream:
        entries = list(csv.DictReader(stream))
    for row in entries:
        for key, parse in (("vertices", int), ("p95_ms", float), ("unsafe_path_count", int), ("sampled_paths", int)):
            row[key] = parse(row[key]) if row.get(key) else None
    return entries


def plot_scaling(entries, output):
    square = [row for row in entries if row["case"].startswith("square-")]
    if not any(row["status"] == "completed" and row.get("p95_ms") is not None for row in square):
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    for method, (label, color, marker, linestyle) in STYLE.items():
        rows = sorted((v for v in square if v["method"] == method), key=lambda v: v["vertices"])
        if not rows:
            continue
        ax.plot([v["vertices"] for v in rows],
                [v["p95_ms"] if v["status"] == "completed" and v.get("p95_ms") is not None else float("nan")
                 for v in rows], color=color, marker=marker, linestyle=linestyle,
                lw=2, label=label)
    ax.axhline(DEADLINE, ls="--", lw=1, color="#303030", alpha=.75, label="60 Hz budget · 16.67 ms")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sorted({v["vertices"] for v in square}))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in (1000 / 60, 25, 50, 100, 200) if low <= tick <= high])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}" if value > 17 else f"{value:.2f}"))
    ax.set(xlabel="Cloth vertices", ylabel="Output frame p95 (ms)")
    ax.set_title("Refold resolution sweep", loc="left", weight="bold", fontsize=14)
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.supxlabel("RTX 3070 Laptop GPU · 5 physics steps per output frame · three timing replays", fontsize=8)
    fig.savefig(output / "scaling.png", dpi=170)
    plt.close(fig)


def plot_cases(entries, output, *, unsafe=False):
    field = "unsafe_path_count" if unsafe else "p95_ms"
    values = {(row["case"], row["method"]): row for row in entries
              if row["status"] == "completed" and row.get(field) is not None}
    if not values:
        return
    scenes = [case for case in CASES if any((case, method) in values for method in STYLE)]
    positions = np.arange(len(scenes), dtype=float)
    square_count = sum(case.startswith("square-") for case in scenes)
    labels = []
    for case in scenes:
        row = next(values[case, method] for method in STYLE if (case, method) in values)
        robot = {"robot-square": "Robot square fold", "robot-tshirt": "T-shirt fold", "robot-skirt": "Skirt lift"}
        name = f"{row['vertices']:,} verts" if case.startswith("square-") else robot[case]
        detail = f"{row['sampled_paths']} paths" if unsafe else f"{row['vertices']:,} verts"
        labels.append(f"{name}\n{detail}" if unsafe or not case.startswith("square-") else name)

    title = "Unsafe frame paths (IPC)" if unsafe else "Frame latency (p95)"
    ylabel = "Sampled path count (log₁₀(1 + n) spacing)" if unsafe else "Milliseconds per output frame"
    largest = max(row[field] for row in values.values())
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK}):
        fig, ax = plt.subplots(figsize=(14.2, 5.35))
        fig.subplots_adjust(left=.112, right=.974, bottom=.23, top=.743)
        def transform(value):
            return np.log10(1 + np.asarray(value)) if unsafe else value
        handles = []
        active_styles = [(method, style) for method, style in STYLE.items()
                         if any((case, method) in values for case in scenes)]
        offsets = np.linspace(-.12, .12, len(active_styles)) if len(active_styles) > 1 else [0.]
        for offset, (method, (label, color, marker, linestyle)) in zip(offsets, active_styles):
            numbers = np.array([values.get((case, method), {}).get(field, np.nan) for case in scenes])
            if np.isnan(numbers).all():
                continue
            x = positions + offset
            y = transform(numbers)
            weight = 2.55 if method == "line5" else 1.6
            handle, = ax.plot(x[:square_count], y[:square_count], color=color, marker=marker, linestyle=linestyle,
                              linewidth=weight, markersize=5.5, markeredgewidth=1.5,
                              markerfacecolor=color if method == "line5" else "white", label=label)
            ax.plot(x[square_count:], y[square_count:], color=color, marker=marker, linestyle="none", markersize=5.5,
                    markeredgewidth=1.5, markerfacecolor=handle.get_markerfacecolor())
            handles.append(handle)
            if method == "line5":
                for case, px, py, number in zip(scenes, x, y, numbers):
                    if np.isfinite(number):
                        label = f"{number:,.0f}" if unsafe else f"{number:.2f}"
                        others = [values[case, key][field] - number for key in STYLE
                                  if key != method and (case, key) in values]
                        above = min((gap for gap in others if gap >= 0), default=np.inf)
                        below = min((-gap for gap in others if gap < 0), default=np.inf)
                        place_above = unsafe or above >= below
                        ax.annotate(label, (px, py), xytext=(0, 8 if place_above else -8), textcoords="offset points",
                                    ha="center", va="bottom" if place_above else "top",
                                    color=color, weight="bold", fontsize=10,
                                    bbox={"fc": "white", "ec": "none", "alpha": .92, "pad": .6}, zorder=6)

        if unsafe:
            ticks = [count for count in (0, 1, 10, 100, 1000) if count <= max(1, largest)]
            ax.set_yticks(transform(ticks), [f"{count:,}" for count in ticks])
            ax.set_ylim(-.10, transform(max(1, largest)) + .46)
            footer = "0 mm IPC · every 15th saved frame and its preceding path · sampled totals shown below each scene"
        else:
            ax.axhline(DEADLINE, ls=(0, (4, 3)), lw=.9, color=AXIS, zorder=0)
            ax.annotate("60 Hz budget · 16.67 ms", (1, DEADLINE), xycoords=("axes fraction", "data"),
                        xytext=(-6, 5), textcoords="offset points", ha="right", color=AXIS, fontsize=10)
            ax.set_ylim(0, max(25, largest * 1.16))
            footer = "RTX 3070 Laptop GPU · five physics steps per output frame · median of three run p95s"

        ax.set_xticks(positions, labels, fontsize=12)
        ax.set_xlim(-.46, len(scenes) - .54)
        ax.set_ylabel(ylabel, fontsize=13, labelpad=12)
        ax.tick_params(axis="y", labelsize=11, length=4, color=AXIS)
        ax.tick_params(axis="x", length=0, pad=10)
        ax.grid(axis="y", color=GRID, lw=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(AXIS)
        if 0 < square_count < len(scenes):
            ax.axvline(square_count - .5, color=GRID, linestyle="--", lw=1)
        for start, stop, label in ((0, square_count, "Square cloth · refold"), (square_count, len(scenes), "Garment tests")):
            if start < stop:
                ax.text((start + stop - 1) / 2, 1.045, label, transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", fontsize=12, weight="semibold")
        fig.text(.112, .88, title, fontsize=21, weight="bold")
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.978, .928), ncols=len(handles),
                   frameon=False, fontsize=11, handlelength=2.3, columnspacing=1.2)
        fig.text(.112, .071, footer, fontsize=10, color=AXIS)
        prefix = "shared-contact" if any(method in SHARED_METHODS for _, method in values) else "five-solvers"
        metric = "unsafe-frame-paths" if unsafe else "frame-latency"
        fig.savefig(output / f"{prefix}-{metric}.png", dpi=190, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT / "summary.json", help="Benchmark summary JSON or CSV")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--comparison-only", action="store_true", help="Render only the two per-scene comparison charts")
    args = parser.parse_args()
    entries = load_entries(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.comparison_only:
        plot_scaling(entries, args.output_dir)
    plot_cases(entries, args.output_dir)
    plot_cases(entries, args.output_dir, unsafe=True)


if __name__ == "__main__":
    main()
