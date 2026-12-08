"""Render synchronized NeDO / before / after rollouts from evaluated public cases."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from render_nedo_robot_demo import BG, INK, LINE, MUTED, font, read_json


WIDTH, HEIGHT, SCENE_HEIGHT, FPS = 1440, 758, 458, 25
METHODS = (("gt", "GT / NeDO 10 + DAT"), ("before", "Student / Before fine-tuning"),
           ("after", "Student / After fine-tuning"))
TITLE = {"diffcloth-flag-cross": "DiffCloth flag / Cross double fold",
         "diffcloth-flag-offset": "DiffCloth flag / Offset double fold",
         "vto-dress": "VTO dress / Full garment manipulation"}


def selected_frames(data):
    if "phase" not in data:
        return np.linspace(0, len(data["time_s"]) - 1, 130, dtype=int)
    chunks = (np.flatnonzero(data["phase"] == i) for i in range(len(data["phase_names"])))
    return np.concatenate([np.linspace(chunk[0], chunk[-1], count, dtype=int)
                           for chunk, count in zip(chunks, (35, 10, 15, 43, 12, 16))])


def render(folder):
    with np.load(folder / "comparison.npz") as raw:
        data = {key: raw[key] for key in raw.files}
    audit, metrics = (read_json(folder / f"{name}.json") for name in ("ccd", "metrics"))
    total = len(data["time_s"])
    running_hits = {key: [np.bincount(audit[key][field], minlength=total).cumsum()
                          for field in ("pose_intersections_frames", "unsafe_committed_frame_segments")]
                    for key, _ in METHODS}
    output = folder / "gt_before_after.mp4"
    temporary = output.with_suffix(".tmp.mp4")
    plotter = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(WIDTH, SCENE_HEIGHT), border=False)
    elements = {}
    faces = np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel()
    rest = data["rest"]
    for col, (key, _) in enumerate(METHODS):
        plotter.subplot(0, col)
        plotter.set_background(BG)
        surface = pv.PolyData(data[key][0].copy(), faces)
        elements[key] = surface
        plotter.add_mesh(surface, color="#5d9cab", smooth_shading=True, ambient=0.5, diffuse=0.67,
                         show_edges="phase" in data, edge_color="#39616c", line_width=0.65)
        if "phase" in data:
            plotter.add_mesh(pv.Box(bounds=(-.37, .37, -.033, -.013, -.37, .37)), color="#d1dbde")
            plotter.camera_position = [(0.88, 0.77, 0.92), (-.044, .024, -.040), (0, 1, 0)]
            scale = 0.44
        else:
            center = (rest.max(0) + rest.min(0)) / 2
            plotter.camera_position = [tuple(center + [1.05, .18, 2.3]), tuple(center), (0, 1, 0)]
            scale = 0.64 * np.ptp(rest, axis=0).max()
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = scale
    plotter.link_views()
    title, label, small = font(33, bold=True), font(23, bold=True), font(18)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame in selected_frames(data):
                for key, mesh in elements.items():
                    mesh.points = data[key][frame]
                plotter.render()
                picture = Image.new("RGB", (WIDTH, HEIGHT), BG)
                picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, 150))
                draw = ImageDraw.Draw(picture)
                draw.text((30, 19), TITLE.get(folder.name, folder.name), fill=INK, font=title)
                phase = (data["phase_names"][data["phase"][frame]].replace("_", " ").capitalize()
                         if "phase" in data else "Single-point manipulation")
                guide = "  /  Feasible virtual guides; original grasps" if metrics.get("virtual_guide_policy") == "teacher_committed" else ""
                draw.text((31, 68), f"{phase}  /  {data['time_s'][frame]:.2f} s  /  {metrics['vertices']:,} vertices{guide}",
                          fill=MUTED, font=small)
                draw.line((30, 103, WIDTH - 30, 103), fill=LINE, width=2)
                for col, (key, name) in enumerate(METHODS):
                    x = 480 * col + 25
                    draw.text((x, 118), name, fill=INK, font=label)
                    if col:
                        draw.line((col * 480, 113, col * 480, 721), fill=LINE, width=2)
                    poses, paths = (series[frame] for series in running_hits[key])
                    color = "#a33e37" if poses or paths else "#227567"
                    draw.text((x, 626), f"IPC  {poses} intersecting poses / {paths} unsafe paths", fill=color, font=small)
                    row = metrics[key]
                    timing_label = "Replay p95" if key == "gt" else "Step p95"
                    draw.text((x, 659), f"{timing_label} {row['step_p95_ms']:.2f} ms   •   Rollout RMSE {row['free_rmse_mm']:.1f} mm",
                              fill=INK, font=small)
                    if "final_stack" in row and frame == total - 1:
                        stack = row["final_stack"]
                        draw.text((x, 692), f"Final 4-layer targets  {stack['matched_rays']}/{stack['reference_overlap_rays']}",
                                  fill=MUTED, font=small)
                encoder.stdin.write(picture.tobytes())
            for _ in range(FPS):
                encoder.stdin.write(picture.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"FFmpeg could not encode {output}")
    finally:
        plotter.close()
    picture.save(folder / "gt_before_after_final.png")
    temporary.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        print(render(folder), flush=True)


if __name__ == "__main__":
    main()
