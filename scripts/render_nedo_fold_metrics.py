"""Render the planar fold pilot with measured clearance, contact, and CCD status."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv

matplotlib.use("Agg")
from matplotlib import animation, font_manager, pyplot as plt
from matplotlib.lines import Line2D


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "nedo-fold-gpu"
BACKGROUND = "#f2f6f7"
INK = "#18333f"
MUTED = "#45616c"
BASE = "#6686a6"
FLAP = "#258078"
CONTACT = "#dc9025"


def newly_enters_zone(start, end, lo, hi):
    """Find first entries into the planar base's contact zone along linear trials."""
    delta = end - start
    moving = np.abs(delta) > 1e-12
    time_lo = np.divide(lo - start, delta, out=np.zeros_like(start), where=moving)
    time_hi = np.divide(hi - start, delta, out=np.zeros_like(start), where=moving)
    entry = np.where(moving, np.minimum(time_lo, time_hi), -np.inf).max(axis=-1)
    leave = np.where(moving, np.maximum(time_lo, time_hi), np.inf).min(axis=-1)
    inside = (start >= lo) & (start <= hi)
    valid_stationary_axes = (inside | moving).all(axis=-1)
    return valid_stationary_axes & ~inside.all(axis=-1) & (np.maximum(entry, 0) <= np.minimum(leave, 1))


def measure(path, trajectory, radius):
    positions = trajectory["positions"]
    base = trajectory["base"]
    fixed = positions[0, base].astype(np.float64)
    if not np.allclose(positions[:, base], fixed, rtol=0, atol=1e-7) or np.ptp(fixed[:, 1]) > 1e-7:
        raise ValueError("The contact overlay requires a fixed, horizontal lower half")

    lo = fixed.min(axis=0) - [1e-6, 0, 1e-6]
    hi = fixed.max(axis=0) + [1e-6, radius, 1e-6]
    upper = positions[:, ~base].astype(np.float64)
    gap_mm = (upper[..., 1] - lo[1]) * 1000
    xz = upper[..., [0, 2]]
    above = ((xz >= lo[[0, 2]]) & (xz <= hi[[0, 2]])).all(axis=-1)
    in_contact = above & (gap_mm >= 0) & (gap_mm <= radius * 1000)
    minimum, median = np.full(len(positions), np.nan), np.full(len(positions), np.nan)
    for i, mask in enumerate(above):
        if mask.any():
            minimum[i] = gap_mm[i, mask].min()
            median[i] = np.median(gap_mm[i, mask])

    with np.load(path / "fold_dat_trace.npz") as trace:
        entry = newly_enters_zone(trace["current"][:, ~base], trace["raw_proposal"][:, ~base], lo, hi)
        step_entry = np.zeros_like(in_contact)
        trial_frames = trace["frame"]
        np.logical_or.at(step_entry, trial_frames, entry)
    ever_entered = np.logical_or.accumulate(step_entry, axis=0)

    report = json.loads((path / "fold_ccd_summary.json").read_text(encoding="utf-8"))
    if report["poses_checked"] != len(positions) or report["frame_segments_checked"] != len(positions) - 1:
        raise ValueError("CCD report does not match the displayed trajectory")
    crossed = np.zeros(len(positions), dtype=int)
    crossed[report["unsafe_committed_frame_segments"]] = 1
    raw_crossed = np.bincount(trial_frames[report["unsafe_raw_proposal_traces"]], minlength=len(positions))
    return {
        "axes_height_m": float(lo[1]), "above": above, "contact": in_contact,
        "minimum_mm": minimum, "median_mm": median, "step_entry": step_entry.sum(axis=1),
        "cumulative_entry": ever_entered.sum(axis=1), "crossed": crossed, "cumulative_crossed": crossed.cumsum(),
        "raw_crossed": raw_crossed, "cumulative_raw_crossed": raw_crossed.cumsum(),
    }


def write_metrics(path, time_s, metrics):
    columns = ("frame", "time_s", "upper_vertices_over_base", "upper_vertices_in_contact_zone",
               "min_gap_mm", "median_gap_mm", "raw_new_entry_vertices_this_step",
               "raw_new_entry_vertices_cumulative_unique", "accepted_path_crossed_0mm",
               "accepted_path_crossed_0mm_cumulative", "raw_trial_crossings_0mm",
               "raw_trial_crossings_0mm_cumulative")
    with (path / "fold_contact_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for i, time in enumerate(time_s):
            gap = [f"{metrics[key][i]:.6f}" if np.isfinite(metrics[key][i]) else ""
                   for key in ("minimum_mm", "median_mm")]
            writer.writerow((i, f"{time:.9f}", metrics["above"][i].sum(), metrics["contact"][i].sum(), *gap,
                             *(metrics[key][i] for key in ("step_entry", "cumulative_entry", "crossed",
                                                          "cumulative_crossed", "raw_crossed",
                                                          "cumulative_raw_crossed"))))


def make_scene(start, faces, base, grip_markers):
    mesh = pv.PolyData(start.copy(), np.column_stack((np.full(len(faces), 3), faces)).ravel())
    base_triangles = np.all(base[faces], axis=1)
    mesh.cell_data["sheet_color"] = np.where(base_triangles[:, None], [119, 154, 183], [53, 145, 132]).astype("uint8")
    markers = pv.PolyData(np.repeat([[-2.0, -3.0, 0.0]], int((~base).sum()), axis=0))
    grips = pv.PolyData(start[grip_markers].copy())
    plotter = pv.Plotter(off_screen=True, window_size=(800, 475))
    plotter.set_background(BACKGROUND)
    plotter.add_mesh(mesh, scalars="sheet_color", rgb=True, preference="cell", show_edges=True,
                     edge_color="#385e67", line_width=0.55, ambient=0.5, diffuse=0.6)
    plotter.add_points(markers, color=CONTACT, point_size=8, render_points_as_spheres=True)
    plotter.add_points(grips, color="#694b91", point_size=8, render_points_as_spheres=True)
    plotter.camera_position = [(1.03, 0.63, 1.12), (0, 0.115, 0), (0, 1, 0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 0.365
    plotter.camera.clipping_range = (0.15, 3.5)
    return plotter, mesh, markers, grips


def render(path, trajectory, metrics, radius, case):
    font = Path("C:/Windows/Fonts/malgun.ttf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    positions, faces, time_s = (trajectory[key] for key in ("positions", "faces", "time_s"))
    base, grip, rest = (trajectory[key] for key in ("base", "grip", "rest"))
    gripped = np.flatnonzero(grip)
    grip_markers = gripped[[0, -1]] if len(gripped) > 1 else gripped
    one_point = len(gripped) == 1
    center = np.isclose(rest[:, 2], 0)
    center_upper = center[~base]
    section = np.flatnonzero(center & (rest[:, 0] >= 0))
    section = section[np.argsort(rest[section, 0])]
    lower = np.flatnonzero(center & base)
    lower = lower[np.argsort(rest[lower, 0])]
    height = metrics["axes_height_m"]

    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BACKGROUND)
    title = f"한 점을 잡아 접기 {case:02d}" if case is not None else "천 한 장을 반으로 접기"
    fig.text(0.055, 0.934, title, fontsize=25, color=INK, weight="bold")
    time_label = fig.text(0.947, 0.941, "", fontsize=13, color=MUTED, ha="right")
    subtitle = (f"NeDO GPU 궤적  ·  보라색 정점 {gripped[0]} 하나를 이동" if one_point
                else "NeDO GPU 궤적  ·  고정된 아래층을 기준으로 측정")
    fig.text(0.056, 0.882, subtitle, fontsize=12, color=MUTED)
    for y in (0.852, 0.710):
        fig.add_artist(Line2D([0.055, 0.948], [y, y], color="#cbd8de", linewidth=0.8))
    labels = ("3 mm 범위 내 윗면 정점", "최소 / 중앙 간격", "후보 변위 3 mm 신규 진입", "CCD 관통 구간 (0 mm)")
    values = []
    for x, label in zip((0.055, 0.280, 0.505, 0.755), labels):
        fig.text(x, 0.808, label, fontsize=11.5, color=MUTED)
        values.append(fig.text(x, 0.748, "", fontsize=16, weight="bold", color=INK))
    raw_crossing_label = fig.text(0.755, 0.722, "", fontsize=8.5, color=MUTED)

    left = fig.add_axes((0.046, 0.157, 0.55, 0.526))
    left.set_axis_off()
    image = left.imshow(np.zeros((475, 800, 3), dtype=np.uint8), interpolation="nearest")
    fig.text(0.067, 0.124, "●", color=CONTACT, fontsize=13)
    fig.text(0.085, 0.126, "3 mm 접촉 범위 안의 윗면 정점", color=MUTED, fontsize=11)
    fig.text(0.067, 0.083, "후보 신규 진입은 DAT 적용 전 변위 경로에서 처음 진입한 고유 정점의 누적값입니다.",
             color=MUTED, fontsize=9)

    overview = fig.add_axes((0.666, 0.437, 0.277, 0.224), facecolor="#fafcfc")
    zoom = fig.add_axes((0.666, 0.115, 0.277, 0.221), facecolor="#fafcfc")
    low_x = 100 * rest[base, 0].min()
    high_x = 100 * rest[:, 0].max()
    section_height = 1000 * (positions[:, section, 1] - height)
    overview.set(xlim=(low_x - 2, high_x + 2),
                 ylim=(min(-12, float(section_height.min()) - 5), max(320, float(section_height.max()) + 5)),
                 xlabel="폭 (cm)", ylabel="높이 (mm)", title="중앙 정점열의 옆모습" if one_point else "중앙 단면")
    zoom_top = 10.5 if one_point else max(10.5, float(1000 * (positions[-1, section, 1].max() - height) + 1))
    zoom.set(xlim=(low_x - 1, 1), ylim=(-0.5, zoom_top), xlabel="폭 (cm)",
             ylabel="높이 (mm)", title="접촉 구간 확대")
    zoom.axhspan(0, radius * 1000, color="#e5f1eb", zorder=0)
    zoom.axhline(radius * 1000, color="#819890", linestyle="--", linewidth=1)
    zoom.text(low_x + 0.5, 0.55, "3 mm 접촉 범위", color=MUTED, fontsize=8.5)
    artists = []
    for ax in (overview, zoom):
        ax.grid(axis="y", color="#dce5e8", linewidth=0.65)
        ax.tick_params(labelsize=8.5, colors=MUTED)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
        ax.title.set_fontsize(11)
        ax.plot(100 * rest[lower, 0], np.zeros(len(lower)), color=BASE, linewidth=2.0)
        line, = ax.plot([], [], color=FLAP, linewidth=2.2)
        points, = ax.plot([], [], "o", color=CONTACT, markersize=4.0)
        artists.append((line, points))

    plotter, mesh, markers, grips = make_scene(positions[0], faces, base, grip_markers)
    frames = np.unique(np.linspace(0, len(positions)-1, 140, dtype=int))
    writer = animation.FFMpegWriter(fps=25, codec="libx264",
                                    extra_args=["-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart"])
    try:
        with writer.saving(fig, str(path / "fold_rollout_contact_metrics.mp4"), dpi=100):
            for n, i in enumerate(frames, 1):
                current = positions[i]
                contact = metrics["contact"][i]
                mesh.points = current
                marker_pos = current[~base].copy()
                marker_pos[~contact] = (-2.0, -3.0, 0.0)
                marker_pos[contact, 1] += 0.0007
                markers.points = marker_pos
                grips.points = current[grip_markers].copy()
                plotter.render()
                image.set_data(plotter.screenshot())
                for line, points in artists:
                    line.set_data(100 * current[section, 0], 1000 * (current[section, 1] - height))
                    pts = current[~base][contact & center_upper]
                    points.set_data(100 * pts[:, 0], 1000 * (pts[:, 1] - height))
                time_label.set_text(f"시뮬레이션 {time_s[i]:.3f} / {time_s[-1]:.3f} s")
                values[0].set_text(f"{contact.sum()} / {metrics['above'][i].sum()}개")
                if np.isfinite(metrics["minimum_mm"][i]):
                    values[1].set_text(f"{metrics['minimum_mm'][i]:.2f} / {metrics['median_mm'][i]:.2f} mm")
                else:
                    values[1].set_text("측정 범위 밖")
                values[2].set_text(f"{metrics['cumulative_entry'][i]}개 누적")
                values[3].set_text(f"{metrics['cumulative_crossed'][i]} / {i} 구간")
                raw_crossing_label.set_text(f"DAT 적용 전 관통 후보 {metrics['cumulative_raw_crossed'][i]}회 누적")
                writer.grab_frame()
                if n % 35 == 0:
                    print(f"Rendered {n}/{len(frames)} frames", flush=True)
            for _ in range(30):
                writer.grab_frame()
            fig.savefig(path / "fold_rollout_contact_metrics_final.png", dpi=135)
    finally:
        plotter.close()
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    with np.load(args.output / "fold_trajectory.npz") as file:
        trajectory = {key: file[key] for key in ("positions", "rest", "base", "grip", "faces", "time_s")}
    summary = json.loads((args.output / "fold_summary.json").read_text(encoding="utf-8"))
    radius = float(summary["contact_activation_m"])
    metrics = measure(args.output, trajectory, radius)
    write_metrics(args.output, trajectory["time_s"], metrics)
    render(args.output, trajectory, metrics, radius, summary.get("case_number"))
    print(f"Final contact zone vertices: {metrics['contact'][-1].sum()} / {metrics['above'][-1].sum()}")
    print(f"Final gap (mm): {metrics['minimum_mm'][-1]:.3f} / {metrics['median_mm'][-1]:.3f}")
    print(f"Raw entry vertices, cumulative unique: {metrics['cumulative_entry'][-1]}")
    print(f"Accepted path CCD crossings: {metrics['cumulative_crossed'][-1]}")


if __name__ == "__main__":
    main()
