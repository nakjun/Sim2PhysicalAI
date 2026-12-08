"""Export time-aligned, side-by-side GT/Pred videos with collision audit overlays."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render_nedo_fold_metrics import make_scene


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "nedo-contact-student"
W, H, FPS = 1280, 720, 25
BG, INK, MUTED, GREEN, RED = "#f2f6f7", "#18333f", "#45616c", "#1f6d62", "#a03932"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def font(size, *, bold=False):
    windows = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    candidates = (str(windows), "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def cumulative_frames(frames, length):
    return np.bincount(np.asarray(frames, dtype=int), minlength=length).cumsum()


def scene(directory):
    with np.load(directory / "fold_trajectory.npz") as archive:
        data = {key: archive[key] for key in ("positions", "faces", "pinned", "base", "grip", "time_s")}
    poses = data["positions"]
    plotter, mesh, _, grips = make_scene(poses[0], data["faces"], data["base"], np.flatnonzero(data["grip"]))
    plotter.camera_position = [(1.04, 0.61, 1.22), (0.0, 0.105, 0.0), (0, 1, 0)]
    plotter.camera.parallel_scale = 0.33
    ccd = read_json(directory / "fold_ccd_summary.json")
    with np.load(directory / "fold_dat_trace.npz") as trials:
        unsafe = trials["frame"][ccd["unsafe_scale_limited_proposal_traces"]]
    counts = {
        "pose": cumulative_frames(ccd["pose_intersections_frames"], len(poses)),
        "segment": cumulative_frames(ccd["unsafe_committed_frame_segments"], len(poses)),
        "precheck": cumulative_frames(unsafe, len(poses)),
    }
    return data, plotter, mesh, grips, counts


def render_case(gt, pred, case, *, frames=112, output_dir=None):
    destination = pred if output_dir is None else output_dir
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "gt_pred.mp4"
    temporary = destination / "gt_pred.tmp.mp4"
    gt_scene, pred_scene = scene(gt), scene(pred)
    gt_data, pred_data = gt_scene[0], pred_scene[0]
    np.testing.assert_array_equal(gt_data["time_s"], pred_data["time_s"])
    time = gt_data["time_s"]
    free = ~gt_data["pinned"]
    diff = pred_data["positions"][:, free] - gt_data["positions"][:, free]
    errors = np.sqrt(np.square(diff).sum(axis=-1).mean(axis=-1)) * 1000
    if "timing" not in case:
        activity = case["pred_projection"]["decision_frames"]
        counts = {name: cumulative_frames(activity[name], len(time)) for name in ("student", "teacher", "held")}
    title, large, text, small = font(34, bold=True), font(24, bold=True), font(20), font(17)
    indices = np.unique(np.linspace(0, len(time) - 1, frames, dtype=int)).tolist()
    indices.extend([indices[-1]] * 22)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            previous, image = None, None
            for frame in indices:
                if frame != previous:
                    image = Image.new("RGB", (W, H), BG)
                    draw = ImageDraw.Draw(image)
                    draw.text((37, 20), case["spec"]["title"], font=title, fill=INK)
                    n = case["spec"]["resolution"]
                    draw.text((38, 70), f"Held-out cloth manipulation  /  {n} x {n} mesh  /  {n*n:,} vertices",
                              font=text, fill=MUTED)
                    draw.text((1240, 28), f"{time[frame]:.3f} / {time[-1]:.3f} s", font=large, fill=INK, anchor="ra")
                    draw.line((36, 110, 1244, 110), fill="#c7d5da", width=2)
                    draw.line((640, 128, 640, 608), fill="#c7d5da", width=2)
                    title_pred = case.get("prediction_title", "PRED / Student + CCD")
                    for panel, x, name in ((gt_scene, 36, "GT / NeDO + DAT"), (pred_scene, 658, title_pred)):
                        data, plotter, mesh, grips, audit = panel
                        mesh.points = data["positions"][frame].copy()
                        grips.points = data["positions"][frame, data["grip"]].copy()
                        plotter.render()
                        view = Image.fromarray(plotter.screenshot()).resize((586, 348), Image.Resampling.LANCZOS)
                        image.paste(view, (x, 165))
                        draw.text((x + 9, 128), name, font=large, fill=INK)
                        poses, segments = audit["pose"][frame], audit["segment"][frame]
                        color = RED if poses or segments else GREEN
                        draw.text((x + 9, 529), f"0 mm CCD hits   {poses} poses / {segments} frame segments",
                                  font=text, fill=color)
                        draw.text((x + 9, 564), f"Unsafe proposals before correction   {audit['precheck'][frame]}",
                                  font=small, fill=MUTED)
                    draw.rounded_rectangle((37, 616, 1243, 685), radius=13, fill="#e1ecec")
                    draw.text((55, 637), f"Free-vertex RMSE   {errors[frame]:.2f} mm", font=text, fill=INK)
                    if "timing" in case:
                        gt_ms, pred_ms = case["timing"]
                        route = f"Step p95   GT {gt_ms:.2f} ms  /  Pred {pred_ms:.2f} ms"
                        if frame and "iteration_counts" in case:
                            route += f"     Iterations  {case['iteration_counts'][frame - 1]}"
                    else:
                        route = f"Student fixes  {counts['student'][frame]}    DAT fallbacks  {counts['teacher'][frame]}    Held steps  {counts['held'][frame]}"
                    draw.text((1223, 637), route, font=text, fill=INK, anchor="ra")
                    previous = frame
                encoder.stdin.write(image.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"FFmpeg could not render {output}")
    finally:
        gt_scene[1].close()
        pred_scene[1].close()
    temporary.replace(output)
    image.save(destination / "gt_pred_final.png")
    print(f"Rendered {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_OUTPUT / "contact_student.pt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "hard-tests")
    parser.add_argument("--compact-benchmark", type=Path, help="Render the fixed tests from a compact bench test.json")
    parser.add_argument("--frames", type=int, default=112)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("at least two frames are required")
    if args.compact_benchmark is not None:
        render_compact_benchmark(args.compact_benchmark, frames=args.frames, overwrite=args.overwrite)
        return
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    folder = args.output / "predictions" / digest[:12]
    comparison = read_json(folder / "comparison.json")
    if comparison["checkpoint_sha256"] != digest:
        raise ValueError("Checkpoint hash does not match the comparison")
    videos = []
    for case, metrics in comparison["cases"].items():
        pred = folder / case
        path = pred / "gt_pred.mp4"
        if not path.is_file() or args.overwrite:
            render_case(args.output / "ground-truth" / case, pred, metrics, frames=args.frames)
        videos.append(path)
    join_videos(folder, videos)


def render_compact_benchmark(summary_path, *, frames, overwrite):
    summary = read_json(summary_path)
    method = summary["selected_method"]
    root = summary_path.parent
    folder = root / "videos"
    videos = []
    for name, result in summary["cases"].items():
        source = root / "test" / name
        teacher, student = (result["methods"][label] for label in ("teacher10", method))
        timing = (teacher["timing"]["p95_ms"], student["timing"]["p95_ms"])
        case = {"spec": result["spec"], "timing": timing,
                "prediction_title": f"PRED / Compact {student['iterations']} + DAT"}
        destination = folder / name
        path = destination / "gt_pred.mp4"
        if overwrite or not path.is_file():
            render_case(source / "teacher10", source / method, case, frames=frames, output_dir=destination)
        videos.append(path)
    join_videos(folder, videos)


def join_videos(folder, videos):
    listing = folder / "clips.ffconcat"
    listing.write_text("ffconcat version 1.0\n" + "".join(f"file {path.relative_to(folder).as_posix()}\n" for path in videos),
                       encoding="utf-8")
    temporary = folder / "gt_pred_all.tmp.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart", str(temporary)], check=True)
    temporary.replace(folder / "gt_pred_all.mp4")


if __name__ == "__main__":
    main()
