"""Independently check a NeDO fold trace, export CCD labels, and render the result."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "nedo-fold"
if sys.platform == "win32":
    sys.path.insert(0, str(DEFAULT_OUTPUT / "deps"))

import ipctk as ipc


def labels_for_trial(mesh, start, trial, broad_phase, ccd):
    candidates = ipc.Candidates()
    candidates.build(mesh, start, trial, 0.0015, broad_phase)
    collision_kinds = (candidates.fv_candidates, candidates.ee_candidates)
    for kind, pairs in enumerate(collision_kinds):
        for pair in pairs:
            start_dof = pair.dof(start, mesh.edges, mesh.faces)
            trial_dof = pair.dof(trial, mesh.edges, mesh.faces)
            hit, toi = pair.ccd(start_dof, trial_dof, 0.0, 1.0, ccd)
            first, second = ((pair.vertex_id, pair.face_id) if kind == 0
                             else (pair.edge0_id, pair.edge1_id))
            yield kind, first, second, hit, toi if hit else np.nan


def check(path, *, label_candidates=True):
    with np.load(path / "fold_trajectory.npz") as data:
        positions = data["positions"].astype(np.float64)
        mesh = ipc.CollisionMesh(data["rest"].astype(np.float64), data["edges"].astype(np.int32),
                                 data["faces"].astype(np.int32))
    with np.load(path / "fold_dat_trace.npz") as trace:
        # Preserve the archive dtype in memory. Dense traces take substantially
        # more space when all four trajectory arrays are promoted at once.
        current, raw, planned, accepted = (trace[key] for key in ("current", "raw_proposal", "proposed", "accepted"))
        frames, iterations = trace["frame"], trace["iteration"]
    broad_phase = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(conservative_rescaling=1.0)

    def unsafe(a, b):
        return not ipc.is_step_collision_free(mesh, np.asfortranarray(a, dtype=np.float64),
                                              np.asfortranarray(b, dtype=np.float64), 0.0, broad_phase, ccd)

    intersections = [i for i, x in enumerate(positions) if ipc.has_intersections(mesh, x, broad_phase)]
    unsafe_frames = [i for i, (a, b) in enumerate(zip(positions[:-1], positions[1:]), 1) if unsafe(a, b)]
    unsafe_accepted, unsafe_raw, unsafe_planned = [], [], []
    for i, (start, a, b, c) in enumerate(zip(current, raw, planned, accepted)):
        start = np.asfortranarray(start, dtype=np.float64)
        hit_a = unsafe(start, a)
        hit_b = hit_a if np.array_equal(a, b) else unsafe(start, b)
        hit_c = hit_b if np.array_equal(b, c) else unsafe(start, c)
        if hit_a:
            unsafe_raw.append(i)
        if hit_b:
            unsafe_planned.append(i)
        if hit_c:
            unsafe_accepted.append(i)
        if (i + 1) % 600 == 0:
            print(f"CCD checked {i + 1}/{len(current)} trial paths", flush=True)

    delta = np.empty(len(current))
    for lo in range(0, len(current), 128):
        sl = slice(lo, lo + 128)
        delta[sl] = 1000 * np.linalg.norm(planned[sl].astype(np.float64) - accepted[sl], axis=2).max(axis=1)
    report = {
        "checker": "IPC Toolkit 1.6.1, SweepAndPrune and TightInclusionCCD, min_distance=0 m",
        "pose_intersections_frames": intersections,
        "unsafe_committed_frame_segments": unsafe_frames,
        "unsafe_accepted_iteration_traces": unsafe_accepted,
        "unsafe_raw_proposal_traces": unsafe_raw,
        "unsafe_scale_limited_proposal_traces": unsafe_planned,
        "poses_checked": len(positions), "frame_segments_checked": len(positions) - 1,
        "iterations_including_inertial_checked": len(current),
        "dat_truncated_trials_over_0_01_mm": int(np.count_nonzero(delta > 0.01)),
        "dat_max_vertex_truncation_mm": float(delta.max()),
    }
    if label_candidates:
        # Label regular samples, plus every raw-proposal crossing found in the full sweep.
        sample = (frames % 4 == 0) & np.isin(iterations, (-1, 0, iterations.max()))
        indices = np.union1d(np.flatnonzero(sample), unsafe_raw).astype(int)
        dtype = [("trace_idx", "i4"), ("kind", "u1"), ("first", "i4"), ("second", "i4"),
                 ("hit", "?"), ("toi_fraction", "f4")]
        labels = np.fromiter(((i, *row) for i in indices
                              for row in labels_for_trial(mesh, np.asfortranarray(current[i], dtype=np.float64),
                                                          np.asfortranarray(raw[i], dtype=np.float64), broad_phase, ccd)), dtype=dtype)
        np.savez_compressed(path / "fold_ccd_candidates.npz", labels=labels, labeled_trace_indices=indices)
        hit = labels["hit"]
        report.update({
            "dat_traces_labeled": len(indices), "ccd_labeled_pairs": len(labels),
            "ccd_hit_pairs": int(np.count_nonzero(hit)),
            "ccd_hit_vt": int(np.count_nonzero(hit & (labels["kind"] == 0))),
            "ccd_hit_ee": int(np.count_nonzero(hit & (labels["kind"] == 1))),
            "ccd_hit_physical_steps": np.unique(frames[labels["trace_idx"][hit]]).tolist(),
            "label_schema": {"kind": {"0": "vertex-triangle", "1": "edge-edge"},
                             "first_second": "vertex_id, face_id for VT; edge_id, edge_id for EE",
                             "toi_fraction": "fraction of the straight start-to-raw-proposal path; NaN for misses"},
        })
    (path / "fold_ccd_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    printable = {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
    print(json.dumps(printable, indent=2), flush=True)


def render(path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import animation, pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with np.load(path / "fold_trajectory.npz") as data:
        positions, faces, time = data["positions"], data["faces"], data["time_s"]
        base, grip = data["base"], data["grip"]
        angles = np.degrees(data["angle_rad"])
        z = data["rest"][:, 2]
    # Render physical y as the vertical axis and retain the same camera and limits throughout.
    positions = positions[..., [0, 2, 1]]
    colors = np.where(np.all(base[faces], axis=1), "#82a3c6", "#166e71")
    section = np.flatnonzero(np.isclose(z, 0))
    original_order = np.argsort(positions[0, section, 0])
    section = section[original_order]

    def draw_3d(ax, i):
        points = positions[i]
        ax.add_collection3d(Poly3DCollection(points[faces], facecolor=colors, edgecolor="#294c5d",
                                             linewidth=0.28, alpha=0.94))
        ax.scatter(*points[grip][[0, -1]].T, color="#cf6644", s=14, depthshade=False)
        ax.set(xlim=(-0.34, 0.34), ylim=(-0.34, 0.34), zlim=(-0.06, 0.36))
        ax.set_box_aspect((1, 1, 0.65))
        ax.view_init(elev=26, azim=-65)
        ax.set_axis_off()

    frames = [0, int(np.abs(angles - 90).argmin()), len(positions) - 1]
    fig = plt.figure(figsize=(10.5, 3.3), facecolor="#f4f7f8")
    fig.suptitle("Single-sheet fold with NeDO", x=0.04, ha="left", fontsize=15, color="#233b49")
    for column, (label, i) in enumerate(zip(("Flat sheet", "Lift and turn", "Fold and hold"), frames), 1):
        ax = fig.add_subplot(1, 3, column, projection="3d", facecolor="#f4f7f8")
        draw_3d(ax, i)
        ax.set_title(f"{label}  ·  {time[i]:.2f} s", fontsize=11, color="#233b49", pad=-1)
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.02, top=0.84, wspace=0.04)
    fig.savefig(path / "fold_preview.png", dpi=150)
    plt.close(fig)

    fig = plt.figure(figsize=(9.6, 5.4), facecolor="#f4f7f8")
    label = fig.suptitle("", x=0.055, y=0.93, ha="left", fontsize=16, color="#233b49")
    primary = fig.add_axes((0.015, 0.06, 0.64, 0.79), projection="3d", facecolor="#f4f7f8")
    cross = fig.add_axes((0.65, 0.24, 0.30, 0.50), facecolor="#f4f7f8")
    cross.set(xlim=(-0.34, 0.34), ylim=(-0.06, 0.36), xlabel="Width (m)", ylabel="Height (m)")
    cross.set_title("Center section", fontsize=11, color="#233b49")
    cross.set_aspect("equal", adjustable="box")
    cross.grid(color="#d9e2e6", linewidth=0.7)
    cross.axhline(0, color="#a3b4be", linewidth=0.9)
    cross.plot(positions[0, section[base[section]], 0], positions[0, section[base[section]], 2],
               color="#82a3c6", linewidth=2.6)
    moving = section[(positions[0, section, 0] >= 0)]
    line, = cross.plot([], [], color="#166e71", linewidth=2.1)
    point, = cross.plot([], [], ".", color="#cf6644", markersize=9)
    video_frames = np.unique(np.linspace(0, len(positions) - 1, 95, dtype=int))
    writer = animation.FFMpegWriter(fps=25, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(path / "fold_rollout.mp4"), dpi=100):
        for i in video_frames:
            primary.clear()
            draw_3d(primary, i)
            primary.set_facecolor("#f4f7f8")
            label.set_text(f"NeDO cloth fold    {time[i]:.2f} s   |   {angles[i]:.0f}° gripper")
            line.set_data(positions[i, moving, 0], positions[i, moving, 2])
            point.set_data([positions[i, moving[-1], 0]], [positions[i, moving[-1], 2]])
            writer.grab_frame()
    plt.close(fig)


def render_clearance(path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.collections import PolyCollection

    with np.load(path / "fold_trajectory.npz") as data:
        final = data["positions"][-1]
        rest = data["rest"]
        faces = data["faces"]
        base = data["base"]
        time = float(data["time_s"][-1])
    summary = json.loads((path / "fold_summary.json").read_text(encoding="utf-8"))
    contact_mm = 1000 * summary["contact_activation_m"]

    fig, (plan, section) = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained",
                                       gridspec_kw={"width_ratios": [1, 1.7]})
    fig.suptitle(f"Folded cloth at {time:.2f} s", fontsize=16, x=0.025, ha="left")
    top_triangles = faces[~np.all(base[faces], axis=1)]
    projection = 100 * final[:, [0, 2]]
    plan.add_collection(PolyCollection(projection[top_triangles], facecolor="#b9ded8",
                                        edgecolor="#557971", linewidth=0.35))
    low, high = projection[base].min(axis=0), projection[base].max(axis=0)
    outline = np.array([low, (low[0], high[1]), high, (high[0], low[1]), low])
    plan.plot(*outline.T, color="#2c568a", linestyle="--", linewidth=1.6, label="Lower sheet outline")
    plan.set(xlim=(low[0] - 3, high[0] + 3), ylim=(low[1] - 3, high[1] + 3),
             xlabel="X (cm)", ylabel="Z (cm)", title="Top projection")
    plan.set_aspect("equal")
    plan.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=9)

    upper_color = "#16736d"
    lower_color = "#2c568a"
    section.axhspan(0, contact_mm, color="#e6f2ef", zorder=0)
    section.axhline(contact_mm, color="#7e8e88", linestyle="--", linewidth=1,
                   label=f"Contact activation distance ({contact_mm:g} mm)")
    center = np.isclose(rest[:, 2], 0)
    lower = np.flatnonzero(center & base)
    lower = lower[np.argsort(rest[lower, 0])]
    section.plot(100 * final[lower, 0], 1000 * final[lower, 1], color=lower_color, linewidth=2.4,
                 label="Lower sheet")
    rows = np.unique(rest[:, 2])
    for z in rows[np.abs(rows) > 1e-6]:
        row = np.flatnonzero(np.isclose(rest[:, 2], z) & (rest[:, 0] >= 0))
        row = row[np.argsort(rest[row, 0])]
        section.plot(100 * final[row, 0], 1000 * final[row, 1], color=upper_color, alpha=0.12, linewidth=0.9)
    lifted = np.flatnonzero(center & (rest[:, 0] >= 0))
    lifted = lifted[np.argsort(rest[lifted, 0])]
    section.plot(100 * final[lifted, 0], 1000 * final[lifted, 1], "o-", color=upper_color,
                 linewidth=2, markersize=3.5, label="Upper sheet, center cross-section")
    section.scatter([0], [0], color="#233b49", s=24, zorder=5)
    section.annotate("Shared fold line", xy=(0, 0), xytext=(-7, 1.25), fontsize=9,
                     arrowprops={"arrowstyle": "->", "color": "#586465"})
    section.set(xlim=(low[0] - 1, high[0] + 1), ylim=(-0.55, 1000 * final[:, 1].max() + 1.65),
                xlabel="X (cm)", ylabel="Height above lower sheet (mm)", title="Side cross-sections")
    section.grid(axis="y", linewidth=0.6, color="#dce4e2")
    section.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.savefig(path / "fold_final_clearance.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "render", "clearance"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-candidate-labels", action="store_true",
                        help="Keep all path safety checks but skip the per-pair label export")
    args = parser.parse_args()
    if args.action == "check":
        check(args.output, label_candidates=not args.skip_candidate_labels)
    else:
        {"render": render, "clearance": render_clearance}[args.action](args.output)


if __name__ == "__main__":
    main()
