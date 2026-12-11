"""Render synchronized v0.14C/refinement cloth with the actual collision geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyvista as pv

from run_nedo_robot_demo import to_world

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/line-v014c-refinement"
DATA = ROOT / "outputs/line-v014c/stability/data-draped"


def render(trial, name):
    folder = RUN / "validation" / trial
    report = json.loads((folder / "summary.json").read_text())["cases"][name]
    before = json.loads((RUN / "validation/baseline/summary.json").read_text())["cases"][name]
    row = next(row for row in json.loads((DATA / "dataset.json").read_text())["episodes"] if row["name"] == name)
    with np.load(DATA / row["episode"]) as cloth:
        faces, time = cloth["faces"], cloth["time_s"]
    with np.load(DATA / row["colliders"]) as robot:
        body, body_faces = robot["body_positions"], robot["body_faces"]
    poses = [np.load(RUN / "validation/baseline" / f"{name}.npz")["positions"],
             np.load(folder / f"{name}.npz")["positions"]]
    faces = np.column_stack((np.full(len(faces), 3), faces)).ravel()
    body_faces = np.column_stack((np.full(len(body_faces), 3), body_faces)).ravel()
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1280, 680), border=False)
    meshes, bodies = [], []
    labels = ("LiNE v0.14C\nDeterministic / 5 calls", f"{trial}\nExperimental / 5 calls")
    for col, (points, metrics) in enumerate(zip(poses, (before, report))):
        plotter.subplot(0, col)
        plotter.set_background("white")
        mesh = pv.PolyData(to_world(points[0]), faces)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        actor = plotter.add_mesh(mesh, color="#129EE7", show_edges=False, ambient=.35, specular=.1)
        actor.prop.interpolation = "phong"
        body_mesh = pv.PolyData(to_world(body[0]), body_faces)
        plotter.add_mesh(body_mesh, color="#BEC4CA", show_edges=False, smooth_shading=True, ambient=.3, specular=.2)
        plotter.add_text(labels[col], position="upper_left", font_size=11, color="#111111")
        plotter.add_text(f"Full trajectory unsafe paths\nSelf {metrics['self_paths']}  /  Robot {metrics['robot_paths']}\nAudited reference RMSE {metrics['audited_rmse_mm']:.2f} mm",
                         position="lower_left", font_size=10, color="#111111")
        plotter.camera_position = [(1.45, -1.6, 1.85), (-.08, 0., 1.0), (0., 0., 1.)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = .70
        meshes.append(mesh)
        bodies.append(body_mesh)
    frames = []
    ticks = np.unique(np.linspace(0, len(time) - 1, round(float(time[-1] - time[0]) * 20) + 1, dtype=int))
    for frame in ticks:
        for col in (0, 1):
            plotter.subplot(0, col)
            meshes[col].points = to_world(poses[col][frame])
            meshes[col].compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            bodies[col].points = to_world(body[frame])
            plotter.add_text(f"t = {time[frame]:.2f} s", position="upper_right", font_size=10, name="clock", color="#333333")
        frames.append(Image.fromarray(plotter.screenshot(return_img=True)))
    plotter.close()
    frames[len(frames) // 2].save(folder / f"{name}.png")
    pending = folder / f"{name}.tmp.gif"
    frames[0].save(pending, save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=False)
    pending.replace(folder / f"{name}.gif")
    print(folder / f"{name}.gif", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    args = parser.parse_args()
    for name in json.loads((RUN / "validation" / args.trial / "summary.json").read_text())["cases"]:
        render(args.trial, name)


if __name__ == "__main__":
    main()
