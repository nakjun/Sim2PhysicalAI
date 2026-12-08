"""Render the simulated robot workcell and its synchronized GT/Pred cloth states."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from analyze_nedo_jitter import high_pass, rest_area_weights, rms, rms_over_space
from render_nedo_student_comparisons import font
from run_nedo_robot_demo import OUTPUT, PROJECT_NAME, load_mujoco, to_world


METHODS = {"fixed10": "GT / NeDO 10 iterations", "warm6": "PRED / Student + NeDO 5 iterations"}
W, H, FPS = 1440, 840, 25
BG, INK, MUTED, LINE = "#edf2f4", "#153745", "#46616e", "#c6d4da"
ARM_COLORS = {"A": (0.05, 0.52, 0.68), "B": (0.91, 0.49, 0.18)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class RobotGeometry:
    def __init__(self, mj, model):
        self.mj, self.model = mj, model
        self.data = mj.MjData(model)
        self.parts, faces, colors = [], [], []
        offset = 0
        for gid in np.flatnonzero(model.geom_group == 2):
            mid = model.geom_dataid[gid]
            if model.geom_type[gid] != mj.mjtGeom.mjGEOM_MESH or mid < 0:
                continue
            i = model.mesh_vertadr[mid]
            local = model.mesh_vert[i:i + model.mesh_vertnum[mid]].copy()
            j = model.mesh_faceadr[mid]
            tri = model.mesh_face[j:j + model.mesh_facenum[mid]]
            faces.append(tri + offset)
            offset += len(local)
            mid_color = model.geom_matid[gid]
            rgba = model.geom_rgba[gid] if mid_color < 0 else model.mat_rgba[mid_color]
            name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid])
            rgb = np.asarray(ARM_COLORS[name[0]]) if np.ptp(rgba[:3]) > 0.45 else rgba[:3]
            colors.append(np.repeat(np.uint8(rgb[None, :] * 255), len(tri), axis=0))
            self.parts.append((gid, local))
        face = np.concatenate(faces)
        self.faces = np.column_stack((np.full(len(face), 3), face)).ravel()
        self.rgb = np.concatenate(colors)

    def points(self, qpos):
        self.data.qpos[:] = qpos
        self.mj.mj_kinematics(self.model, self.data)
        return np.vstack([points @ self.data.geom_xmat[gid].reshape(3, 3).T + self.data.geom_xpos[gid]
                          for gid, points in self.parts])


def make_panel(plotter, robot, points, cloth, fixture):
    plotter.set_background(BG)
    robot_poly = pv.PolyData(points.copy(), robot.faces)
    robot_poly.cell_data["paint"] = robot.rgb
    plotter.add_mesh(robot_poly, scalars="paint", rgb=True, smooth_shading=True, ambient=0.29, diffuse=0.70,
                     specular=0.24, specular_power=22)
    poses = cloth["positions"]
    faces = cloth["faces"]
    cloth_poly = pv.PolyData(to_world(poses[0]), np.column_stack((np.full(len(faces), 3), faces)).ravel())
    cloth_poly.cell_data["cloth"] = np.where(cloth["base"][faces].all(axis=1)[:, None],
                                             [62, 104, 139], [30, 145, 122]).astype(np.uint8)
    plotter.add_mesh(cloth_poly, scalars="cloth", rgb=True, show_edges=True, edge_color="#205461",
                     line_width=0.45, ambient=0.36, diffuse=0.64)
    x0, x1 = fixture["support_x_m"]
    y0, y1 = fixture["support_y_m"]
    z = fixture["support_height_m"]
    plotter.add_mesh(pv.Box(bounds=(x0, x1, y0, y1, z-0.054, z)), color="#9aabb4", smooth_shading=False)
    plotter.add_mesh(pv.Box(bounds=(x0+0.028, x0+0.11, y0+0.04, y1-0.04, 0, z-0.054)), color="#617681")
    plotter.add_mesh(pv.Box(bounds=(x0-0.004, x0+0.047, -0.31, 0.31, z+0.01, z+0.027)), color="#465966")
    for i, y in enumerate((0.647, -0.647)):
        color = ARM_COLORS[("A", "B")[i]]
        plotter.add_mesh(pv.Cylinder(center=(0.02, y, 0.345), direction=(0, 0, 1), height=0.69, radius=0.117),
                         color="#516671", smooth_shading=True)
        plotter.add_mesh(pv.Cylinder(center=(0.02, y, 0.677), direction=(0, 0, 1), height=0.018, radius=0.125),
                         color=color, smooth_shading=True)
    plotter.add_mesh(pv.Box(bounds=(-1.4, 1.4, -1.4, 1.4, -0.04, -0.015)), color="#dae3e7",
                     smooth_shading=False)
    plotter.camera_position = [(1.53, -1.17, 1.54), (0.0, 0.0, 0.76), (0.0, 0.0, 1.0)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 0.88
    return robot_poly, cloth_poly


def support_clearance(cloth, fixture):
    # A vertex-footprint measurement for the rigid support, separate from cloth CCD.
    xyz = to_world(cloth["positions"])
    x, y, z = xyz.transpose(2, 0, 1)
    x0, x1 = fixture["support_x_m"]
    y0, y1 = fixture["support_y_m"]
    over = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    clearance = z - fixture["support_height_m"]
    return {"minimum_vertex_clearance_mm": 1000 * float(clearance[over].min()),
            "frames_with_vertex_below_support_top": int(np.sum(np.any(over & (clearance < -1e-5), axis=1)))}


def evaluate(args):
    root = args.output
    robot = read_json(root / "robot_metrics.json")
    with np.load(root / "robot_motion.npz") as pack:
        motion = {key: pack[key] for key in ("time_s", "qpos", "actual_tcp_world_m", "desired_tcp_world_m", "cloth_pin_m")}
    cloth, audited, report = {}, {}, {}
    timing = read_json(root / "cloth_timing.json")["runs"]
    for method in METHODS:
        folder = root / "cloth" / method
        with np.load(folder / "fold_trajectory.npz") as pack:
            cloth[method] = {name: pack[name] for name in ("positions", "time_s", "pinned", "grip", "base", "faces", "rest",
                                                           "pin_targets")}
        np.testing.assert_allclose(motion["time_s"], cloth[method]["time_s"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(cloth[method]["pin_targets"][:, cloth[method]["grip"][cloth[method]["pinned"]]],
                                   motion["cloth_pin_m"], rtol=0, atol=4e-8)
        audited[method] = read_json(folder / "fold_ccd_summary.json")
        pin_error = to_world(cloth[method]["positions"][:, cloth[method]["grip"]]) - motion["actual_tcp_world_m"]
        free = ~cloth[method]["pinned"]
        positions = cloth[method]["positions"][:, free].astype(np.float64) * 1000
        weights = rest_area_weights(cloth[method]["rest"], cloth[method]["faces"], free)
        ft = motion["time_s"]
        hold = (ft >= ft[-1] - 0.30 * robot["playback_scale"] + 0.10) & (ft < ft[-1] - 0.05)
        late = rms(rms_over_space(high_pass(positions, 300, 20), weights)[hold])
        report[method] = {"step_p95_ms": median(v["p95_ms"] for v in timing[method]),
                          "total_ms": median(v["total_ms"] for v in timing[method]),
                          "pose_intersections": len(audited[method]["pose_intersections_frames"]),
                          "frame_segment_crossings": len(audited[method]["unsafe_committed_frame_segments"]),
                          "accepted_solver_crossings": len(audited[method]["unsafe_accepted_iteration_traces"]),
                          "unsafe_pre_dat_proposals": len(audited[method]["unsafe_scale_limited_proposal_traces"]),
                          "max_tcp_to_cloth_pin_mm": 1000 * float(np.linalg.norm(pin_error, axis=-1).max()),
                          "late_hold_highpass_rms_mm": late, "support": support_clearance(cloth[method], robot)}
    gt, pred = (cloth[method] for method in METHODS)
    np.testing.assert_array_equal(gt["pin_targets"], pred["pin_targets"])
    np.testing.assert_array_equal(gt["faces"], pred["faces"])
    diff = (pred["positions"] - gt["positions"])[:, ~gt["pinned"]].astype(float)
    rmse = 1000 * np.sqrt(np.square(diff).sum(axis=-1).mean(axis=-1))
    payload = {"robot": robot, "cloth": report, "final_free_node_rmse_mm": float(rmse[-1]),
               "p95_free_node_rmse_mm": float(np.percentile(rmse, 95)), "timing_repeats": len(timing["fixed10"]),
               "p95_reduction": 1 - report["warm6"]["step_p95_ms"] / report["fixed10"]["step_p95_ms"]}
    (root / "demo_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return motion, cloth, audited, rmse, payload


def render(output, geometry, motion, cloth, audit, rmse, payload, frames, interactive):
    plotter = pv.Plotter(shape=(1, 2), off_screen=not interactive, window_size=(W, 570), border=False)
    initial = geometry.points(motion["qpos"][0])
    actors = {}
    for j, method in enumerate(METHODS):
        plotter.subplot(0, j)
        actors[method] = make_panel(plotter, geometry, initial, cloth[method], payload["robot"])
        if interactive:
            plotter.add_text(METHODS[method], position="upper_left", font_size=11, color=INK)
    plotter.link_views()
    time = motion["time_s"]

    def set_frame(frame):
        points = geometry.points(motion["qpos"][frame])
        for method, (robot_poly, cloth_poly) in actors.items():
            robot_poly.points = points.copy()
            cloth_poly.points = to_world(cloth[method]["positions"][frame])
        plotter.render()

    if interactive:
        plotter.subplot(0, 0)
        plotter.add_slider_widget(lambda val: set_frame(round(val * 300)), [0, time[-1]], value=0,
                                  title="Simulation time (s)", pointa=(0.09, 0.08), pointb=(0.85, 0.08))
        plotter.show(title=PROJECT_NAME)
        return

    n = cloth["fixed10"]["positions"].shape[1]
    title, label, body, small = font(37, bold=True), font(24, bold=True), font(20), font(17)
    requested = np.unique(np.linspace(0, len(time)-1, frames, dtype=int)).tolist()
    ffmpeg = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
              "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast",
              "-crf", "18", "-pix_fmt", "yuv420p", "-metadata", f"title={PROJECT_NAME}",
              "-movflags", "+faststart", str(output / "robot_demo.tmp.mp4")]
    t_error = 1000 * np.linalg.norm(motion["actual_tcp_world_m"] - motion["desired_tcp_world_m"], axis=2)
    try:
        with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as encoder:
            for k in requested:
                set_frame(k)
                picture = Image.new("RGB", (W, H), BG)
                picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, 120))
                draw = ImageDraw.Draw(picture)
                draw.text((40, 25), PROJECT_NAME, font=title, fill=INK)
                draw.text((42, 76), f"Dual-arm cloth manipulation  /  MuJoCo + NeDO  /  {n:,} vertices",
                          font=body, fill=MUTED)
                draw.text((1399, 37), f"{time[k]:.3f} / {time[-1]:.3f} s", font=label, fill=INK, anchor="ra")
                draw.line((40, 111, 1400, 111), fill=LINE, width=2)
                draw.line((720, 135, 720, 750), fill=LINE, width=2)
                for method, x in zip(METHODS, (40, 760)):
                    draw.text((x, 133), METHODS[method], font=label, fill=INK)
                    crossings = sum(f <= k for f in audit[method]["unsafe_committed_frame_segments"])
                    poses = sum(f <= k for f in audit[method]["pose_intersections_frames"])
                    text_color = "#97372b" if crossings or poses else "#23695a"
                    draw.text((x, 705), f"Self-crossing   {poses} poses / {crossings} frame paths", font=body, fill=text_color)
                    draw.text((x, 736), f"Cloth step p95   {payload['cloth'][method]['step_p95_ms']:.2f} ms", font=small, fill=MUTED)
                draw.rounded_rectangle((40, 773, 1400, 819), 9, fill="#dce9eb")
                draw.text((55, 783), f"Free-vertex RMSE   {rmse[k]:.2f} mm", font=body, fill=INK)
                draw.text((1384, 783), f"Robot TCP tracking   A {t_error[k, 0]:.2f} mm  /  B {t_error[k, 1]:.2f} mm",
                          font=body, fill=INK, anchor="ra")
                encoder.stdin.write(picture.tobytes())
            for _ in range(20):
                encoder.stdin.write(picture.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg did not complete the demo")
    finally:
        plotter.close()
    (output / "robot_demo.tmp.mp4").replace(output / "robot_demo.mp4")
    picture.save(output / "robot_demo_final.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--frames", type=int, default=126)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("At least two frames are required")
    mj = load_mujoco()
    model = mj.MjModel.from_xml_path(str(args.output / "workcell.xml"))
    geometry = RobotGeometry(mj, model)
    motion, cloth, audit, rmse, payload = evaluate(args)
    render(args.output, geometry, motion, cloth, audit, rmse, payload, args.frames, args.interactive)


if __name__ == "__main__":
    main()
