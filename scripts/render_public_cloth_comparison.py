"""Render synchronized NeDO and student rollouts from evaluated cloth cases."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from render_nedo_robot_compact import write_gif
from render_nedo_robot_demo import BG, INK, LINE, MUTED, font, read_json


WIDTH, HEIGHT, SCENE_HEIGHT, FPS = 1440, 758, 458, 25
METHODS = (("gt", "GT / NeDO 10 + DAT"), ("before", "Student / Before fine-tuning"),
           ("after", "Student / After fine-tuning"))
TITLE = {"diffcloth-flag-cross": "DiffCloth flag / Cross double fold",
         "diffcloth-flag-offset": "DiffCloth flag / Offset double fold",
         "vto-dress": "VTO dress / Full garment manipulation",
         "diagonal_slide": "Diagonal fold and slide",
         "delayed_twist": "Asynchronous two-point twist",
         "reopen_refold": "Reopen and refold"}
ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DATASET = ROOT / "outputs" / "nedo-endtoend" / "public-double-folds" / "dataset.json"


def selected_frames(data):
    if "phase" not in data:
        return np.linspace(0, len(data["time_s"]) - 1, 130, dtype=int)
    chunks = (np.flatnonzero(data["phase"] == i) for i in range(len(data["phase_names"])))
    return np.concatenate([np.linspace(chunk[0], chunk[-1], count, dtype=int)
                           for chunk, count in zip(chunks, (35, 10, 15, 43, 12, 16))])


def render(folder, methods=METHODS, *, mixed=False, prediction_label=None):
    paired = prediction_label is not None
    fps = 15 if mixed and not paired else FPS
    source = "rollout.npz" if mixed else "comparison.npz"
    with np.load(folder / source) as raw:
        data = {key: raw[key] for key in raw.files}
    metrics = read_json(folder / "metrics.json")
    if mixed:
        labels = {"gt": "teacher10", "before": "previous", "after": "student"}
        methods = (("gt", "GT / NeDO 10 + DAT"), ("before", "Pred / Before training"), ("after", "Pred / After training"))
        if paired:
            methods = (methods[0], ("after", prediction_label))
            labels.pop("before")
        rows = metrics["methods"]
        audit = {key: rows[label]["ccd"] for key, label in labels.items()}
        for key, label in labels.items():
            data[key] = data[label + "_positions"]
            row = rows[label]
            metrics[key] = {"step_p95_ms": row.get("timing", {}).get("p95_ms"), "free_rmse_mm": row["free_rollout_rmse_mm"]}
            if "final_stack" in row:
                metrics[key]["final_stack"] = row["final_stack"]
    else:
        audit = read_json(folder / "ccd.json")
    total = len(data["time_s"])
    running_hits = {key: [np.bincount(audit[key][field], minlength=total).cumsum()
                          for field in ("pose_intersections_frames", "unsafe_committed_frame_segments")]
                    for key, _ in methods}
    output = folder / ("gt_pred.mp4" if paired else "gt_before_after.mp4")
    panel_width = WIDTH // len(methods)
    temporary = output.with_suffix(".tmp.mp4")
    plotter = pv.Plotter(shape=(1, len(methods)), off_screen=True, window_size=(WIDTH, SCENE_HEIGHT), border=False)
    elements = {}
    faces = np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel()
    rest = data["rest"]
    for col, (key, _) in enumerate(methods):
        plotter.subplot(0, col)
        plotter.set_background(BG)
        surface = pv.PolyData(data[key][0].copy(), faces)
        elements[key] = surface
        if mixed:
            surface.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            actor = plotter.add_mesh(surface, color="#169FE8", ambient=0.35, diffuse=0.65, specular=0.1,
                                     show_edges=False)
            actor.prop.interpolation = "phong"
        else:
            plotter.add_mesh(surface, color="#5d9cab", smooth_shading=True, ambient=0.5, diffuse=0.67,
                             show_edges="phase" in data, edge_color="#39616c", line_width=0.65)
        if "phase" in data:
            plotter.add_mesh(pv.Box(bounds=(-.37, .37, -.033, -.013, -.37, .37)), color="#d1dbde")
            plotter.camera_position = [(0.88, 0.77, 0.92), (-.044, .024, -.040), (0, 1, 0)]
            scale = 0.44
        else:
            center = (rest.max(0) + rest.min(0)) / 2
            plotter.camera_position = [tuple(center + [1.05, 1.35 if mixed else .18, 2.3]), tuple(center), (0, 1, 0)]
            scale = 0.64 * np.ptp(rest, axis=0).max()
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = scale
    plotter.link_views()
    title, label, small = font(33, bold=True), font(23, bold=True), font(18)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            if paired:
                times = data["time_s"]
                ticks = np.linspace(times[0], times[-1], round((times[-1] - times[0]) * fps) + 1)
                frames = np.searchsorted(times, ticks)
            else:
                frames = selected_frames(data)
                if mixed:
                    indices = np.linspace(0, len(frames) - 1, round(len(frames) * fps / FPS), dtype=int)
                    frames = frames[indices]
            for frame in frames:
                for key, mesh in elements.items():
                    mesh.points = data[key][frame]
                    if mixed:
                        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
                plotter.render()
                picture = Image.new("RGB", (WIDTH, HEIGHT), BG)
                picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, 150))
                draw = ImageDraw.Draw(picture)
                draw.text((30, 19), TITLE.get(folder.name, folder.name), fill=INK, font=title)
                phase = (data["phase_names"][data["phase"][frame]].replace("_", " ").capitalize()
                         if "phase" in data else "Held-out manipulation" if mixed else "Single-point manipulation")
                guide = "  /  Feasible virtual guides; original grasps" if metrics.get("virtual_guide_policy") == "teacher_committed" else ""
                draw.text((31, 68), f"{phase}  /  {data['time_s'][frame]:.2f} s  /  {metrics['vertices']:,} vertices{guide}",
                          fill=MUTED, font=small)
                draw.line((30, 103, WIDTH - 30, 103), fill=LINE, width=2)
                for col, (key, name) in enumerate(methods):
                    x = panel_width * col + 25
                    draw.text((x, 118), name, fill=INK, font=label)
                    if col:
                        draw.line((col * panel_width, 113, col * panel_width, 721), fill=LINE, width=2)
                    poses, paths = (series[frame] for series in running_hits[key])
                    color = "#a33e37" if poses or paths else "#227567"
                    draw.text((x, 626), f"IPC  {poses} intersecting poses / {paths} unsafe paths", fill=color, font=small)
                    row = metrics[key]
                    timing_label = "Replay p95" if key == "gt" and not paired else "Step p95"
                    p95 = row["step_p95_ms"]
                    timing = f"{timing_label} {p95:.2f} ms   •   " if p95 is not None else ""
                    draw.text((x, 659), f"{timing}Rollout RMSE {row['free_rmse_mm']:.1f} mm", fill=INK, font=small)
                    if "final_stack" in row and frame == total - 1:
                        stack = row["final_stack"]
                        draw.text((x, 692), f"Final 4-layer targets  {stack['matched_rays']}/{stack['reference_overlap_rays']}",
                                  fill=MUTED, font=small)
                encoder.stdin.write(picture.tobytes())
            for _ in range(fps):
                encoder.stdin.write(picture.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"FFmpeg could not encode {output}")
    finally:
        plotter.close()
    picture.save(output.with_name(output.stem + "_final.png"))
    if mixed:
        gif = output.with_suffix(".gif")
        write_gif(temporary, gif)
        if not paired:
            temporary.unlink()
            return gif
    temporary.replace(output)
    return output


def render_compact_public(summary_path, baseline_path, dataset):
    result, baseline = (read_json(path) for path in (summary_path, baseline_path))
    entries = {row["name"]: row for row in read_json(dataset)["episodes"]}
    selected = result["selected_method"]
    previous = baseline["selected_method"]
    if result.get("screened_commit") or result.get("local_recovery"):
        titles = "Compact / Baseline", "Compact / Contact recovery"
    elif selected == "compact5":
        titles = "Compact / Baseline", "Compact / Five updates"
    else:
        titles = "Compact / Before contact training", "Compact / After contact training"
    labels = (("gt", "GT / NeDO 10 + DAT"), ("before", titles[0]), ("after", titles[1]))
    for name, case in result["cases"].items():
        with np.load(ROOT / entries[name]["path"]) as episode:
            data = {key: episode[key] for key in ("time_s", "faces", "rest", "phase", "phase_names")}
            free = ~episode["pinned"]
        sources = (("gt", summary_path.parent, "teacher10", case),
                   ("before", baseline_path.parent, previous, baseline["cases"][name]),
                   ("after", summary_path.parent, selected, case))
        audits = {}
        metrics = {"vertices": len(data["rest"]), "virtual_guide_policy": "teacher_committed"}
        for key, root, method, row in sources:
            folder = root / "public" / name / method
            with np.load(folder / "fold_trajectory.npz") as rollout:
                for field in ("time_s", "faces", "rest"):
                    np.testing.assert_array_equal(rollout[field], data[field])
                data[key] = rollout["positions"]
            audits[key] = read_json(folder / "fold_ccd_summary.json")
            diff = (data[key] - data["gt"])[free]
            stats = row["methods"][method]
            metrics[key] = {"step_p95_ms": stats["timing"]["p95_ms"], "final_stack": stats["final_stack"],
                            "free_rmse_mm": float(np.sqrt(np.square(diff).sum(-1).mean()) * 1000)}
        folder = summary_path.parent / "videos" / name
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "comparison.npz", **data)
        for filename, payload in (("ccd", audits), ("metrics", metrics)):
            (folder / f"{filename}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(render(folder, methods=labels), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument("--compact-benchmark", type=Path)
    parser.add_argument("--compact-baseline", type=Path)
    parser.add_argument("--dataset", type=Path, default=PUBLIC_DATASET)
    parser.add_argument("--mixed", action="store_true", help="Render the mixed-data benchmark")
    parser.add_argument("--prediction-label", help="Render only NeDO and this labeled mixed-data prediction as MP4 and GIF")
    args = parser.parse_args()
    if args.compact_benchmark is not None or args.compact_baseline is not None:
        if args.folders or args.compact_benchmark is None or args.compact_baseline is None:
            parser.error("Provide both compact summaries, or provide rendered comparison folders")
        render_compact_public(args.compact_benchmark, args.compact_baseline, args.dataset)
        return
    if not args.folders:
        parser.error("Provide at least one comparison folder")
    if args.prediction_label is not None and not args.mixed:
        parser.error("--prediction-label requires --mixed")
    for folder in args.folders:
        print(render(folder, mixed=args.mixed, prediction_label=args.prediction_label), flush=True)


if __name__ == "__main__":
    main()
