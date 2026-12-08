"""Compare the held-out two-arm fold from NeDO and the single-pass Student."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from build_nedo_endtoend import OUTPUT
from render_nedo_four_layer import COLORS, stage
from render_nedo_robot_demo import BG, INK, LINE, MUTED, RobotGeometry, font, make_panel, read_json
from run_nedo_robot_demo import load_mujoco, to_world
from run_nedo_robot_four_layer import OUTPUT as ROBOT


WIDTH, HEIGHT, FPS = 1440, 792, 25


def render(output):
    path = output / "evaluation" / "sequential_robot_33"
    with np.load(path / "rollout.npz") as data, np.load(ROBOT / "robot_motion.npz") as robot:
        time, qpos, rest, faces = data["time_s"], robot["qpos"], data["rest"], data["faces"]
        tracks = (data["gt"], data["positions"])
    record = read_json(path / "metrics.json")
    audits = (read_json(ROBOT / "fixed10" / "frame_audit.json"), read_json(path / "ccd.json"))
    speeds = (record["reference_nedo10_p95_ms_previously_measured"], record["student_p95_ms"])
    gt_stack = read_json(ROBOT / "fixed10" / "cloth_metrics.json")["final"]
    stacks = (gt_stack, record["stack"])
    fixture = read_json(ROBOT / "robot_metrics.json") | {"visible_edge_clamp": False}
    mj = load_mujoco()
    geometry = RobotGeometry(mj, mj.MjModel.from_xml_path(str(ROBOT / "workcell.xml")))
    initial = geometry.points(qpos[0])
    center = rest[faces].mean(axis=1)
    quadrant = 2 * (center[:, 0] > 0).astype(int) + (center[:, 2] > 0).astype(int)
    render_frames = np.linspace(0, len(time) - 1, round(time[-1] * FPS) + 1, dtype=int)
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(WIDTH, 510), border=False)
    panels = []
    for index, track in enumerate(tracks):
        plotter.subplot(0, index)
        panel = make_panel(plotter, geometry, initial, {"positions": track, "faces": faces, "base": rest[:, 0] <= 0}, fixture)
        panel[1].cell_data["cloth"] = COLORS[quadrant]
        plotter.camera_position = [(1.42, -1.35, 1.95), (-0.07, 0.0, 0.86), (0.0, 0.0, 1.0)]
        plotter.camera.parallel_scale = 0.78
        panels.append(panel)
    plotter.link_views()
    title, heading, body = font(36, bold=True), font(26, bold=True), font(19)
    tmp = output / "sequential_comparison.tmp.mp4"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for k in render_frames:
                robot = geometry.points(qpos[k])
                for (robot_poly, cloth_poly), track in zip(panels, tracks):
                    robot_poly.points = robot
                    cloth_poly.points = to_world(track[k])
                plotter.render()
                picture = Image.new("RGB", (WIDTH, HEIGHT), BG)
                picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, 160))
                draw = ImageDraw.Draw(picture)
                draw.text((32, 22), "Sim2PhysicalAI  /  Held-out sequential fold", fill=INK, font=title)
                draw.text((34, 74), stage(time[k]), fill=MUTED, font=body)
                draw.text((WIDTH-34, 32), f"{time[k]:.2f} / {time[-1]:.2f} s", fill=INK, font=heading, anchor="ra")
                draw.line((32, 107, WIDTH - 32, 107), fill=LINE, width=2)
                draw.line((WIDTH//2, 119, WIDTH//2, 771), fill=LINE, width=2)
                for j, label in enumerate(("GT / NeDO 10 + DAT", "Pred / Single-pass Student")):
                    x = 34 + j * WIDTH // 2
                    draw.text((x, 122), label, fill=INK, font=heading)
                    poses, steps = (np.searchsorted(audits[j][key], k, side="right") for key in
                                    ("pose_intersections_frames", "unsafe_committed_frame_segments"))
                    draw.text((x, 688), f"IPC  {poses} intersecting poses / {steps} unsafe steps", font=body,
                              fill="#97372b" if poses or steps else "#23695a")
                    draw.text((x, 722), f"Step p95  {speeds[j]:.2f} ms", fill=MUTED, font=body)
                    if k == len(time) - 1:
                        draw.text((x, 752), f"Final four-layer probes   {stacks[j]['probes_with_expected_layers']} / "
                                  f"{stacks[j]['probe_count']}", fill=INK, font=body)
                encoder.stdin.write(picture.tobytes())
            for _ in range(FPS):
                encoder.stdin.write(picture.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the rollout")
    finally:
        plotter.close()
    picture.save(output / "sequential_comparison_final.png")
    tmp.replace(output / "sequential_comparison.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(args.output)


if __name__ == "__main__":
    main()
