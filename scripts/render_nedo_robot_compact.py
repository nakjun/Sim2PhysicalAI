"""Render robot manipulation at a shared simulation and a shared solver clock."""

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from render_nedo_four_layer import stage
from render_nedo_robot_demo import BG, INK, LINE, MUTED, RobotGeometry, font, make_panel, read_json
from run_nedo_robot_demo import load_mujoco, to_world
from run_nedo_robot_four_layer import OUTPUT as ROBOT, SCHEDULE, stack_summary


OUTPUT = ROBOT.parent.parent / "nedo-compact" / "startup-stability" / "robot-square-fold"
WIDTH, HEIGHT, SCENE_HEIGHT, FPS = 1440, 800, 465, 25
LABELS = {"teacher10": "NeDO / 10 updates", "compact5": "Ours / 5 updates"}
BAR_COLORS = {"teacher10": "#376484", "compact5": "#22896f"}
CLOTH_COLOR = {"tshirt": "#F7A620", "tshirt_lift": "#F7A620", "sheet": "#169FE8", "skirt": "#EB3186", "dangle": "#0FBFA8"}
SCENE_TITLE = {"tshirt": "T-shirt quarter fold", "sheet": "Two-grasp square fold",
               "skirt": "Two-hand skirt lift & hold", "dangle": "Single-point hanging cloth",
               "tshirt_lift": "T-shirt neckline lift and pull"}


def action_at(time, garment, lift, dangle=False, neck_lift=False):
    if neck_lift:
        if time < lift["lift_start_s"]:
            return "Neckline gripped on the worktop"
        if time < lift["pull_start_s"]:
            return "Lift the shirt off the worktop"
        if time < lift["hold_start_s"]:
            return "Pull the shirt sideways"
        return "Hold and settle"
    if dangle:
        if time < lift["lift_start_s"]:
            return "One Panda holds a single cloth vertex"
        if time < lift["hold_start_s"]:
            return "Lift and move sideways"
        return "Gripper stopped  /  Cloth swinging freely"
    if lift is not None:
        if time < lift["lift_start_s"]:
            return "Both hands grasp the waistband"
        if time < lift["hold_start_s"]:
            return f"Lift {lift['target_lift_m'] * 1000:.0f} mm"
        return "Hands stopped  /  skirt settling"
    action = stage(time).split("  /  ", 1)[-1]
    if garment:
        return action.replace("both layers", "the stack").replace("Four-layer stack", "Folded garment")
    return action


def write_gif(video, output):
    temporary = output.with_suffix(".tmp.gif")
    palette = ("fps=15,scale=1080:-2:flags=lanczos,split[a][b];"
               "[a]palettegen[p];[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
                    "-filter_complex", palette, "-loop", "0", str(temporary)], check=True)
    temporary.replace(output)


def render(scene, data_dir, output, *, mixed=False, simulation_only=False, labels_override=None, final_replays=None):
    fps = 15 if mixed and output.suffix.lower() == ".gif" else FPS
    candidate = "student" if mixed else "compact5"
    metrics = read_json(data_dir / "metrics.json")
    report = metrics["methods"]
    labels = LABELS
    if mixed:
        passes = report[candidate]["passes"]
        count = "1 pass" if passes == 1 else f"{passes} updates"
        labels = {"teacher10": "GT / NeDO 10 + DAT", candidate: f"Pred / Ours {count}"}
    if labels_override is not None:
        labels = labels_override
    source = "rollout.npz" if mixed else "robot_compact.npz"
    with np.load(data_dir / source) as data:
        time, qpos, rest, faces = (data[key] for key in ("time_s", "qpos", "rest", "faces"))
        poses = {label: data[label + "_positions"] for label in labels}
        wall = {} if simulation_only else {label: data[label + "_wall_s"] for label in labels}
    garment = "garment" in metrics
    dangle = bool(metrics.get("dangle", False))
    neck_lift = bool(metrics.get("neck_lift", False))
    lift = metrics.get("lift")
    scene_type = ("tshirt_lift" if neck_lift else "dangle" if dangle else "skirt" if lift is not None
                  else "tshirt" if garment else "sheet")
    audits = {label: {key: np.asarray(report[label]["ccd"][key], dtype=int)
                      for key in ("pose_intersections_frames", "unsafe_committed_frame_segments")}
              for label in labels}
    robot_audits = {
        label: tuple(np.asarray(report[label]["robot_contact_ccd"][key], dtype=int)
                     for key in ("penetrating_frames", "unsafe_frame_paths"))
        for label in labels if "robot_contact_ccd" in report[label]
    }
    robot_cfg = read_json(scene / "robot_metrics.json") | {"visible_edge_clamp": False}
    mj = load_mujoco()
    robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(scene / "workcell.xml")))
    start_points = robot.points(qpos[0])
    cloth_color = CLOTH_COLOR[scene_type]
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(WIDTH, SCENE_HEIGHT), border=False)
    panels = {}
    for col, (label, points) in enumerate(poses.items()):
        plotter.subplot(0, col)
        panels[label] = make_panel(plotter, robot, start_points, {"positions": points, "faces": faces}, robot_cfg,
                                   cloth_color=cloth_color)
        if neck_lift:
            plotter.camera_position = [(1.08, -1.20, 1.61), (-.25, 0., .83), (0., 0., 1.)]
            plotter.camera.parallel_scale = .72
        elif dangle:
            plotter.camera_position = [(1.50, -1.14, 1.47), (-.10, .20, .88), (0.0, 0.0, 1.0)]
            plotter.camera.parallel_scale = .71
        elif lift is not None:
            plotter.camera_position = [(2.30, -.38, 1.50), (0.0, 0.0, .77), (0.0, 0.0, 1.0)]
            plotter.camera.parallel_scale = .79
        else:
            plotter.camera_position = [(1.42, -1.35, 1.95), (-0.07, 0.0, 0.86), (0.0, 0.0, 1.0)]
            plotter.camera.parallel_scale = 0.76
    plotter.link_views()

    @lru_cache(maxsize=384)
    def layers(label, frame):
        after_first = time[frame] < SCHEDULE.b_start
        row = stack_summary(poses[label][frame], faces, after_first)
        return row["expected_layer_count"], row["probes_with_expected_layers"], row["probe_count"]

    title, heading, body, small = font(34, bold=True), font(25, bold=True), font(19), font(17)
    final_clock = max((seconds[-1] for seconds in wall.values()), default=0.)
    ticks = round(time[-1] * fps) + 1
    same_time = [("simulation", float(time[k]), {label: int(k) for label in labels})
                 for k in np.linspace(0, len(time) - 1, ticks, dtype=int)]
    if simulation_only:
        sequence = same_time + [same_time[-1]] * fps
        poster_frame = len(same_time) - 1
    else:
        clocks = np.linspace(0, final_clock, ticks)
        finish = int(np.abs(clocks - wall[candidate][-1]).argmin())
        clocks[finish] = wall[candidate][-1]
        same_compute = [("solver", float(tick), {label: int(np.searchsorted(seconds, tick, side="right") - 1)
                                                 for label, seconds in wall.items()}) for tick in clocks]
        sequence = same_time + [same_time[-1]] * (fps // 2) + same_compute + [same_compute[-1]] * fps
        poster_frame = 0 if garment else len(same_time) + fps // 2 + finish
    if final_replays is not None:
        count = len(final_replays[candidate])
        indices = {label: len(time) - 1 for label in labels}
        if any(len(final_replays[label]) != count for label in labels):
            raise ValueError("The two methods must have the same number of terminal replays")
        for index in range(count):
            sequence.extend([("repeat", index, indices)] * fps)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.mp4")
    codec = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    last = None
    try:
        with subprocess.Popen(codec, stdin=subprocess.PIPE) as encoder:
            for frame_index, (mode, clock, indices) in enumerate(sequence):
                frame_key = mode, clock, tuple(indices.values())
                if frame_key != last:
                    terminal = mode == "repeat"
                    for label, (robot_mesh, cloth_mesh) in panels.items():
                        frame = indices[label]
                        robot_mesh.points = robot.points(qpos[frame])
                        points = final_replays[label][clock][0] if terminal else poses[label][frame]
                        cloth_mesh.points = to_world(points)
                        cloth_mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
                    plotter.render()
                    picture = Image.new("RGB", (WIDTH, HEIGHT), BG)
                    picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, 150))
                    draw = ImageDraw.Draw(picture)
                    draw.text((34, 21), SCENE_TITLE[scene_type], font=title, fill=INK)
                    synchronized = mode == "simulation"
                    title_line = ("Final pose across repeated runs" if terminal else "Same simulated time" if synchronized
                                  else "Same elapsed solver time")
                    limit = time[-1] if synchronized else final_clock
                    draw.text((34, 70), title_line, font=body, fill=MUTED)
                    clock_text = f"Replay {clock + 1} / {count}" if terminal else f"Shared clock   {clock:.2f} / {limit:.2f} s"
                    draw.text((WIDTH - 35, 67), clock_text, font=heading, fill=INK, anchor="ra")
                    draw.line((34, 106, WIDTH - 34, 106), fill=LINE, width=2)
                    draw.line((WIDTH // 2, 118, WIDTH // 2, 734), fill=LINE, width=2)
                    for col, label in enumerate(labels):
                        frame = indices[label]
                        x = 35 + col * (WIDTH // 2)
                        draw.text((x, 118), labels[label], font=heading, fill=INK)
                        draw.text((x + 650, 121), f"{time[frame]:.2f} s simulated", font=body, fill=INK, anchor="ra")
                        if terminal:
                            row = final_replays[label][clock][1]
                            rmse = row["final_rmse_to_nedo_first_mm"]
                            rotation = row["final_angle_to_nedo_first_deg"]
                            heading_text = "—" if rotation is None else f"{rotation:.2f}°"
                            draw.text((x, 625), "Final pose relative to NeDO replay 1", font=body, fill=MUTED)
                            draw.text((x, 655), f"RMSE {rmse:.2f} mm     Edge angle {heading_text}", font=heading, fill=INK)
                            draw.text((x, 687), f"Cloth IPC  {row['self_poses']} poses / {row['self_paths']} paths", font=small, fill=INK)
                            draw.text((x, 711), f"Robot–cloth IPC  {row['robot_poses']} poses / {row['robot_paths']} paths",
                                      font=small, fill=INK)
                            continue
                        draw.text((x, 625), action_at(time[frame], garment, lift, dangle, neck_lift), font=body, fill=INK)
                        if not simulation_only:
                            elapsed = wall[label][frame]
                            p95 = report[label]["timing"]["p95_ms"]
                            params = f"     {report[label]['parameters']:,} params" if mixed else ""
                            draw.text((x, 657), f"Solver elapsed  {elapsed:.2f} s     Step p95  {p95:.2f} ms{params}",
                                      font=body, fill=INK)
                        count_pose, count_path = (np.searchsorted(hits, frame, side="right") for hits in audits[label].values())
                        if lift is not None:
                            late = metrics["jitter"]["methods"][label]["by_cutoff_hz"]["20"]["settling"]["rms_mm"]
                            layer_text = f"Hold RMS {late:.3f} mm     " if frame == len(time) - 1 else ""
                        elif garment:
                            stack = report[label]["final_stack"]
                            layer_text = (f"Final stack {stack['matched_rays']}/{stack['reference_overlap_rays']}     "
                                          if frame == len(time) - 1 else "")
                        else:
                            target, good, probes = layers(label, frame)
                            layer_text = f"{target} layers  {good}/{probes}     "
                        draw.text((x, 683 if robot_audits else 691),
                                  f"{layer_text}Cloth IPC  {count_pose} poses / {count_path} paths",
                                  font=small, fill="#a33e37" if count_pose or count_path else MUTED)
                        if label in robot_audits:
                            robot_poses, robot_paths = (np.searchsorted(hits, frame, side="right")
                                                       for hits in robot_audits[label])
                            draw.text((x, 704), f"Robot–cloth IPC  {robot_poses} poses / {robot_paths} paths",
                                      font=small, fill="#a33e37" if robot_poses or robot_paths else MUTED)
                        draw.rounded_rectangle((x, 724, x + 650, 734), 5, fill="#cfdce0")
                        progress = round(650 * time[frame] / time[-1])
                        if progress > 0:
                            draw.rounded_rectangle((x, 724, x + progress, 734), 5,
                                                   fill=BAR_COLORS["teacher10" if label == "teacher10" else "compact5"])
                    footnote = ("Same MuJoCo hand motion  /  Only two waistband grasp patches are constrained" if lift is not None
                                else "Same MuJoCo hand motion and virtual guides  /  Solver time measured separately")
                    if robot_audits:
                        footnote = "Same MuJoCo motion  /  Moving Panda collision shapes supplied to both solvers"
                    if dangle:
                        footnote = "One prescribed grasp vertex  /  Same MuJoCo arm and collider motion"
                    if neck_lift:
                        footnote = "One prescribed neckline grip / Same Panda and worktop colliders"
                    draw.text((35, 765), footnote, font=small, fill=MUTED)
                    last = frame_key
                if frame_index == poster_frame:
                    poster = picture.copy()
                encoder.stdin.write(picture.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(f"FFmpeg could not encode {output}")
    finally:
        plotter.close()
    if output.suffix.lower() == ".gif":
        write_gif(temporary, output)
        temporary.unlink()
    else:
        temporary.replace(output)
        poster.save(output.with_suffix(".png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=ROBOT)
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT / "nedo-v0.10-robot-fold.gif")
    parser.add_argument("--mixed", "--single-pass", action="store_true", help="Render the mixed-data benchmark")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".gif", ".mp4"}:
        parser.error("Output extension must be .gif or .mp4")
    render(args.scene, args.data, args.output, mixed=args.mixed)


if __name__ == "__main__":
    main()
