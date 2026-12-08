"""Render synchronized NeDO, hybrid, and Student-only sequential robot folds."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from render_nedo_robot_demo import BG, INK, LINE, MUTED, RobotGeometry, font, make_panel, read_json
from run_nedo_robot_demo import load_mujoco, to_world
from run_nedo_robot_four_layer import METHODS, OUTPUT, SCHEDULE, probe_columns


WIDTH, HEIGHT, SCENE_HEIGHT, FPS = 1560, 882, 476, 25
TILE = WIDTH // 3
COLORS = np.array([[61, 112, 157], [46, 157, 131], [232, 153, 76], [153, 105, 171]], dtype=np.uint8)
CAPTIONS = {"fixed10": "10 NeDO updates + DAT", "warm6": "1 Student + 5 NeDO updates + DAT",
            "warm1": "1 Student update + DAT"}


def stage(t):
    if t < SCHEDULE.a_start:
        return "01  /  Arm A grips the cloth"
    if t < SCHEDULE.a_folded:
        return "01  /  Arm A folds in half"
    if t < SCHEDULE.a_released:
        return "01  /  First fold complete"
    if t < SCHEDULE.b_touch:
        return "02  /  Arm A releases, Arm B approaches"
    if t < SCHEDULE.b_start:
        return "02  /  Arm B grips both layers at one site"
    if t < SCHEDULE.b_folded:
        return "03  /  Arm B folds across the first crease"
    return "03  /  Four-layer stack check"


def render(output, count):
    mj = load_mujoco()
    geometry = RobotGeometry(mj, mj.MjModel.from_xml_path(str(output / "workcell.xml")))
    with np.load(output / "robot_motion.npz") as data:
        time, qpos = data["time_s"], data["qpos"]
    fixture = read_json(output / "robot_metrics.json") | {"visible_edge_clamp": False}
    cloth, frames, metrics, table_frames = {}, {}, {}, {}
    for method in METHODS:
        folder = output / method
        with np.load(folder / "fold_trajectory.npz") as data:
            cloth[method] = {key: data[key] for key in ("positions", "rest", "faces")}
        cloth[method]["base"] = cloth[method]["rest"][:, 0] <= 0
        metrics[method] = read_json(folder / "cloth_metrics.json")
        audit = read_json(folder / "frame_audit.json")
        frames[method] = {key: np.asarray(audit[key], dtype=int)
                          for key in ("pose_intersections_frames", "unsafe_committed_frame_segments")}
        table_frames[method] = audit["table_clearance"]["frames_with_vertex_below_support_top"]

    plotter = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(WIDTH, SCENE_HEIGHT), border=False)
    initial = geometry.points(qpos[0])
    panels = {}
    for column, method in enumerate(METHODS):
        plotter.subplot(0, column)
        panels[method] = make_panel(plotter, geometry, initial, cloth[method], fixture)
        center = cloth[method]["rest"][cloth[method]["faces"]].mean(axis=1)
        quadrant = 2 * (center[:, 0] > 0).astype(int) + (center[:, 2] > 0).astype(int)
        panels[method][1].cell_data["cloth"] = COLORS[quadrant]
        plotter.camera_position = [(1.42, -1.35, 1.95), (-0.07, 0.0, 0.86), (0.0, 0.0, 1.0)]
        plotter.camera.parallel_scale = 0.78
    plotter.link_views()

    title, heading, body, small = font(36, bold=True), font(26, bold=True), font(19), font(16)
    requested = np.linspace(0, len(time) - 1, count, dtype=int)
    panel_y, data_y = 190, 682
    codec = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             str(output / "four_layer_comparison.tmp.mp4")]
    try:
        with subprocess.Popen(codec, stdin=subprocess.PIPE) as encoder:
            for k in requested:
                robot = geometry.points(qpos[k])
                for method, (robot_poly, cloth_poly) in panels.items():
                    robot_poly.points = robot
                    cloth_poly.points = to_world(cloth[method]["positions"][k])
                plotter.render()
                picture = Image.new("RGB", (WIDTH, HEIGHT), BG)
                picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, panel_y))
                draw = ImageDraw.Draw(picture)
                draw.text((32, 20), "Sim2PhysicalAI  /  Sequential cloth folding", fill=INK, font=title)
                draw.text((34, 74), stage(time[k]), fill=MUTED, font=body)
                draw.text((WIDTH - 34, 32), f"{time[k]:.2f} / {time[-1]:.2f} s", fill=INK, font=heading, anchor="ra")
                draw.line((32, 107, WIDTH - 32, 107), fill=LINE, width=2)
                for column, method in enumerate(METHODS):
                    x = column * TILE + 33
                    draw.text((x, 122), METHODS[method], fill=INK, font=heading)
                    draw.text((x, 158), CAPTIONS[method], fill=MUTED, font=small)
                    if column:
                        draw.line((column * TILE, 123, column * TILE, 813), fill=LINE, width=2)
                    poses, paths = (np.searchsorted(indices, k, side="right") for indices in frames[method].values())
                    draw.text((x, data_y), f"Self-crossing  {poses} poses / {paths} frame paths", font=body,
                              fill="#97372b" if poses or paths else "#23695a")
                    if time[k] >= SCHEDULE.b_folded:
                        summary = metrics[method]["final"]
                        draw.text((x, data_y + 34), f"Four layers at end   {summary['probes_with_expected_layers']} / "
                                  f"{summary['probe_count']} probes", fill=INK, font=body)
                        sample = cloth[method]
                        column_hit = probe_columns(sample["positions"][k], sample["faces"],
                                                   (-0.15, -0.15), (-0.15, -0.15), 1)[0]
                        heights = "  /  ".join(f"{1000 * y:.1f}" for y in column_hit)
                        if heights:
                            draw.text((x, data_y + 69), f"Center layer heights   {heights} mm", fill=MUTED, font=small)
                        below = table_frames[method]
                        draw.text((x, data_y + 100), f"Below tabletop   {below} / {len(time)} poses", font=small,
                                  fill="#97372b" if below else MUTED)
                draw.rounded_rectangle((32, 823, WIDTH - 32, 862), radius=7, fill="#dce9eb")
                draw.text((48, 830), "Shared virtual fold guides  /  MuJoCo Panda arms  /  "
                          "Independent IPC checks on cloth geometry", font=body, fill=INK)
                encoder.stdin.write(picture.tobytes())
            for _ in range(FPS):
                encoder.stdin.write(picture.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the comparison")
    finally:
        plotter.close()
    picture.save(output / "four_layer_comparison_final.png")
    (output / "four_layer_comparison.tmp.mp4").replace(output / "four_layer_comparison.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--frames", type=int, default=151)
    args = parser.parse_args()
    if not 2 <= args.frames <= 1801:
        parser.error("frame count must be between 2 and 1801")
    render(args.output, args.frames)


if __name__ == "__main__":
    main()
