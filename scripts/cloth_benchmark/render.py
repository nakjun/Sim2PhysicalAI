"""Show the same five solver replays on simulation and measured solver clocks."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw

from runner import ARCHIVE, OUT, STEPS_PER_FRAME
from render_nedo_robot_compact import CLOTH_COLOR, write_gif
from render_nedo_robot_demo import BG, INK, LINE, MUTED, RobotGeometry, font, make_panel, read_json
from run_nedo_robot_demo import load_mujoco, to_world
from run_nedo_robot_dangle import SCENE as DANGLE
from run_nedo_robot_four_layer import OUTPUT as SQUARE
from run_nedo_robot_skirt import SCENE as SKIRT
from run_nedo_robot_tshirt import SCENE as TSHIRT


METHODS = {
    "mss": ("MSS", "#B94E27"),
    "xpbd": ("XPBD", "#6C5794"),
    "vbd-shared5": ("VBD + DAT", "#267766"),
    "nedo5": ("NeDO + DAT", "#536071"),
    "line5": ("LiNE", "#006896"),
}
SCENES = {
    "robot-square": (SQUARE, "sheet", "Square cloth · two folds"),
    "robot-tshirt": (TSHIRT, "tshirt", "T-shirt · quarter fold"),
    "robot-skirt": (SKIRT, "skirt", "Skirt · lift and hold"),
    "robot-dangle": (DANGLE, "dangle", "Single Panda · hanging cloth"),
}
PANEL_WIDTH, SCENE_HEIGHT, HEIGHT, FPS = 280, 275, 446, 15
WIDTH = PANEL_WIDTH * len(METHODS)


def load_tracks(case, directory, count):
    tracks = {}
    for method in METHODS:
        stem = directory / f"{case}--{method}"
        report = read_json(stem.with_suffix(".json"))
        if report["status"] != "completed":
            tracks[method] = {"report": report}
            continue
        with np.load(stem.with_suffix(".npz")) as archive:
            poses, timing = archive["positions"], archive["frame_ms"]
        if len(poses) != count or 1 + timing.shape[1] * STEPS_PER_FRAME != count:
            raise ValueError(f"{case}: geometry and timing samples do not agree for {method}")
        total = timing.sum(axis=1)
        representative = np.abs(total - np.median(total)).argmin()
        wall = np.r_[0., np.cumsum(timing[representative]) / 1000.]
        tracks[method] = {"report": report, "poses": poses, "wall": wall}
    return tracks


def timeline(time, tracks):
    count = round(time[-1] * FPS) + 1
    simulated = [(False, time[k], {method: k for method in tracks})
                 for k in np.linspace(0, len(time) - 1, count, dtype=int)]
    final_wall = max(track["wall"][-1] for track in tracks.values() if "wall" in track)
    elapsed = [(True, clock, {method: (np.searchsorted(track["wall"], clock, side="right") - 1) * STEPS_PER_FRAME
                              for method, track in tracks.items() if "wall" in track})
               for clock in np.linspace(0, final_wall, count)]
    return simulated + [simulated[-1]] * (FPS // 2) + elapsed + [elapsed[-1]] * FPS, final_wall


def render(case, directory, output):
    scene, kind, title = SCENES[case]
    if case == "robot-dangle":
        with np.load(scene / "robot_motion.npz") as motion, np.load(scene / "suspension_reference.npz") as cloth:
            time, qpos, faces = motion["time_s"], motion["qpos"], cloth["faces"]
    else:
        with np.load(ARCHIVE / case / "rollout.npz") as archive:
            time, qpos, faces = (archive[key] for key in ("time_s", "qpos", "faces"))
    time = time - time[0]
    tracks = load_tracks(case, directory, len(time))
    frames, final_wall = timeline(time, tracks)
    summary = {(row["case"], row["method"]): row for row in read_json(directory / "summary.json")}
    fixture = read_json(scene / "robot_metrics.json") | {"visible_edge_clamp": False}
    mj = load_mujoco()
    robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(scene / "workcell.xml")))
    start = robot.points(qpos[0])
    plotter = pv.Plotter(shape=(1, len(METHODS)), off_screen=True, window_size=(WIDTH, SCENE_HEIGHT), border=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    source = output.with_suffix(".tmp.mp4")
    codec = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(source)]
    heading, body, small = font(30, bold=True), font(22, bold=True), font(18)

    with ExitStack() as stack:
        stack.callback(plotter.close)
        panels = {}
        for column, (method, track) in enumerate(tracks.items()):
            plotter.subplot(0, column)
            plotter.set_background(BG)
            if "poses" not in track:
                continue
            panels[method] = make_panel(plotter, robot, start, {"positions": track["poses"], "faces": faces}, fixture,
                                        cloth_color=CLOTH_COLOR[kind])
            plotter.camera_position = ([(2.30, -.38, 1.50), (0., 0., .83), (0., 0., 1.)] if kind == "skirt" else
                                       [(1.42, -1.35, 1.95), (-.07, 0., .88), (0., 0., 1.)])
            plotter.camera.parallel_scale = .82
        encoder = stack.enter_context(subprocess.Popen(codec, stdin=subprocess.PIPE))
        previous = None
        for is_wall, clock, indices in frames:
            frame_key = is_wall, clock, tuple(indices.values())
            if frame_key != previous:
                for method, (arm, cloth) in panels.items():
                    k = indices[method]
                    arm.points = robot.points(qpos[k])
                    cloth.points = to_world(tracks[method]["poses"][k])
                    cloth.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
                plotter.render()
                picture = Image.new("RGB", (WIDTH, HEIGHT), BG)
                picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, 103))
                draw = ImageDraw.Draw(picture)
                draw.text((21, 13), title, font=heading, fill=INK)
                clock_label = "Same elapsed solver time" if is_wall else "Same simulated time"
                clock_end = final_wall if is_wall else time[-1]
                draw.text((22, 56), clock_label, font=small, fill=MUTED)
                draw.text((WIDTH - 23, 51), f"{clock:.2f} / {clock_end:.2f} s", font=body, fill=INK, anchor="ra")
                for column, (method, (label, color)) in enumerate(METHODS.items()):
                    x = column * PANEL_WIDTH
                    draw.text((x + 14, 81), label, font=body, fill=color)
                    if column:
                        draw.line((x, 104, x, HEIGHT - 12), fill=LINE, width=2)
                    if method not in panels:
                        draw.text((x + PANEL_WIDTH / 2, 235), "Replay failed", font=body, fill=MUTED, anchor="mm")
                        continue
                    local = time[indices[method]]
                    row = summary[case, method]
                    unsafe = len(row["unsafe_frames"])
                    draw.text((x + 14, 383), f"{local:.2f} s simulated  ·  {row['p95_ms']:.1f} ms p95", font=small, fill=INK)
                    robot = row.get("robot_unsafe_path_count")
                    collision_text = f"IPC flagged {unsafe}/{row['sampled_paths']} paths"
                    if robot is not None:
                        collision_text = f"IPC paths  Cloth {unsafe}/{row['sampled_paths']}  Robot {robot}"
                    draw.text((x + 14, 405), collision_text, font=small, fill="#a33e37" if unsafe or robot else MUTED)
                    bar_left, bar_right = x + 14, x + PANEL_WIDTH - 14
                    draw.line((bar_left, 435, bar_right, 435), fill=LINE, width=4)
                    endpoint = bar_left + round(local / time[-1] * (bar_right - bar_left))
                    if endpoint > bar_left:
                        draw.line((bar_left, 435, endpoint, 435), fill=color, width=4)
                previous = frame_key
            encoder.stdin.write(picture.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"FFmpeg could not encode {output}")
    write_gif(source, output)
    source.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT, help="Measured replays and IPC summary")
    parser.add_argument("--case", choices=SCENES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".gif":
        parser.error("--output must be a GIF")
    render(args.case, args.input, args.output)


if __name__ == "__main__":
    main()
