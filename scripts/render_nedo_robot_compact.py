"""Render the compact robot fold at a shared simulation and a shared solver clock."""

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from render_nedo_four_layer import COLORS, stage
from render_nedo_robot_demo import BG, INK, LINE, MUTED, RobotGeometry, font, make_panel, read_json
from run_nedo_robot_demo import load_mujoco, to_world
from run_nedo_robot_four_layer import OUTPUT as ROBOT, SCHEDULE, stack_summary


OUTPUT = ROBOT.parent.parent / "nedo-compact" / "startup-stability" / "robot-square-fold"
WIDTH, HEIGHT, SCENE_HEIGHT, FPS = 1440, 800, 465, 25
LABELS = {"teacher10": "NeDO / 10 updates", "compact5": "Ours / 5 updates"}
BAR_COLORS = {"teacher10": "#376484", "compact5": "#22896f"}


def render(scene, data_dir, output):
    with np.load(data_dir / "robot_compact.npz") as data:
        time, qpos, rest, faces = (data[key] for key in ("time_s", "qpos", "rest", "faces"))
        poses = {label: data[label + "_positions"] for label in LABELS}
        wall = {label: data[label + "_wall_s"] for label in LABELS}
    report = read_json(data_dir / "metrics.json")["methods"]
    audits = {label: {key: np.asarray(report[label]["ccd"][key], dtype=int)
                      for key in ("pose_intersections_frames", "unsafe_committed_frame_segments")}
              for label in LABELS}
    robot_cfg = read_json(scene / "robot_metrics.json") | {"visible_edge_clamp": False}
    mj = load_mujoco()
    robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(scene / "workcell.xml")))
    start_points = robot.points(qpos[0])
    center = rest[faces].mean(axis=1)
    colors = COLORS[2 * (center[:, 0] > 0).astype(int) + (center[:, 2] > 0).astype(int)]
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(WIDTH, SCENE_HEIGHT), border=False)
    panels = {}
    for col, (label, points) in enumerate(poses.items()):
        plotter.subplot(0, col)
        panels[label] = make_panel(plotter, robot, start_points, {"positions": points, "faces": faces,
                                                                 "base": rest[:, 0] <= 0}, robot_cfg)
        panels[label][1].cell_data["cloth"] = colors
        plotter.camera_position = [(1.42, -1.35, 1.95), (-0.07, 0.0, 0.86), (0.0, 0.0, 1.0)]
        plotter.camera.parallel_scale = 0.76
    plotter.link_views()

    @lru_cache(maxsize=384)
    def layers(label, frame):
        after_first = time[frame] < SCHEDULE.b_start
        row = stack_summary(poses[label][frame], faces, after_first)
        return row["expected_layer_count"], row["probes_with_expected_layers"], row["probe_count"]

    title, heading, body, small = font(34, bold=True), font(25, bold=True), font(19), font(17)
    final_clock = max(seconds[-1] for seconds in wall.values())
    ticks = round(time[-1] * FPS) + 1
    same_time = [("simulation", float(time[k]), {label: int(k) for label in LABELS})
                 for k in np.linspace(0, len(time) - 1, ticks, dtype=int)]
    clocks = np.linspace(0, final_clock, ticks)
    finish = int(np.abs(clocks - wall["compact5"][-1]).argmin())
    clocks[finish] = wall["compact5"][-1]
    same_compute = [("solver", float(tick), {label: int(np.searchsorted(seconds, tick, side="right") - 1)
                                             for label, seconds in wall.items()}) for tick in clocks]
    sequence = same_time + [same_time[-1]] * (FPS // 2) + same_compute + [same_compute[-1]] * FPS
    poster_frame = len(same_time) + FPS // 2 + finish
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.mp4")
    codec = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    last = None
    try:
        with subprocess.Popen(codec, stdin=subprocess.PIPE) as encoder:
            for frame_index, (mode, clock, indices) in enumerate(sequence):
                frame_key = mode, clock, tuple(indices.values())
                if frame_key != last:
                    for label, (robot_mesh, cloth_mesh) in panels.items():
                        frame = indices[label]
                        robot_mesh.points = robot.points(qpos[frame])
                        cloth_mesh.points = to_world(poses[label][frame])
                    plotter.render()
                    picture = Image.new("RGB", (WIDTH, HEIGHT), BG)
                    picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, 150))
                    draw = ImageDraw.Draw(picture)
                    draw.text((34, 21), "Two-grasp square fold", font=title, fill=INK)
                    synchronized = mode == "simulation"
                    title_line = "Same simulated time" if synchronized else "Same elapsed solver time"
                    limit = time[-1] if synchronized else final_clock
                    draw.text((34, 70), title_line, font=body, fill=MUTED)
                    draw.text((WIDTH - 35, 67), f"Shared clock   {clock:.2f} / {limit:.2f} s", font=heading,
                              fill=INK, anchor="ra")
                    draw.line((34, 106, WIDTH - 34, 106), fill=LINE, width=2)
                    draw.line((WIDTH // 2, 118, WIDTH // 2, 734), fill=LINE, width=2)
                    for col, label in enumerate(LABELS):
                        frame = indices[label]
                        x = 35 + col * (WIDTH // 2)
                        elapsed = wall[label][frame]
                        draw.text((x, 118), LABELS[label], font=heading, fill=INK)
                        draw.text((x + 650, 121), f"{time[frame]:.2f} s simulated", font=body, fill=INK, anchor="ra")
                        draw.text((x, 625), stage(time[frame]).split("  /  ", 1)[-1], font=body, fill=INK)
                        p95 = report[label]["timing"]["p95_ms"]
                        draw.text((x, 657), f"Solver elapsed  {elapsed:.2f} s     Step p95  {p95:.2f} ms", font=body, fill=INK)
                        count_pose, count_path = (np.searchsorted(hits, frame, side="right") for hits in audits[label].values())
                        target, good, probes = layers(label, frame)
                        draw.text((x, 691), f"{target} layers  {good}/{probes}     IPC crossings  {count_pose} poses / {count_path} paths",
                                  font=small, fill="#a33e37" if count_pose or count_path else MUTED)
                        draw.rounded_rectangle((x, 724, x + 650, 734), 5, fill="#cfdce0")
                        progress = round(650 * time[frame] / time[-1])
                        if progress > 0:
                            draw.rounded_rectangle((x, 724, x + progress, 734), 5, fill=BAR_COLORS[label])
                    draw.text((35, 765), "Same MuJoCo hand motion and virtual guides  /  Solver time measured separately",
                              font=small, fill=MUTED)
                    last = frame_key
                if frame_index == poster_frame:
                    poster = picture.copy()
                encoder.stdin.write(picture.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"FFmpeg could not encode {output}")
    finally:
        plotter.close()
    temporary.replace(output)
    poster.save(output.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=ROBOT)
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT / "nedo-v0.10-robot-fold.mp4")
    args = parser.parse_args()
    render(args.scene, args.data, args.output)


if __name__ == "__main__":
    main()
