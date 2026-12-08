"""Render phase-synchronized NeDO double folds of audited public cloth shapes."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from build_nedo_endtoend import ROOT
from build_public_double_folds import OUTPUT
from render_nedo_robot_demo import BG, INK, LINE, MUTED, font, read_json


WIDTH, HEIGHT, FPS = 1500, 784, 25
SCENE_TOP, SCENE_HEIGHT = 184, 452
PALETTE = np.array([[101, 153, 203], [42, 161, 135], [223, 146, 85], [151, 105, 173]], dtype=np.uint8)
STAGES = (
    ("first_fold", "First half fold", 36), ("first_hold", "First fold complete", 12),
    ("handoff", "Release and change grip", 15), ("second_fold", "Second fold across the first", 44),
    ("second_hold", "Second fold complete", 13), ("settle", "Final stack check", 18),
)
SOURCES = {"diffcloth": "DiffCloth", "codim": "Codim-IPC", "garmentcode": "GarmentCode"}
DEMO_CASES = {"diffcloth": "diffcloth-tshirt-offset", "codim": "codim-mat-cross",
              "garmentcode": "garmentcode-dress-cross"}
TITLES = {"tshirt": "T-shirt outline", "flag": "Flag outline", "fabric": "Fabric panel", "sheet": "Rectangular sheet",
          "mat": "Mat outline", "shirt": "Shirt front panel", "dress": "Skirt front panel",
          "hoody": "Hoodie back panel", "jumpsuit": "Trouser front panel"}


def select_clips(entries, requested):
    eligible = {row["name"]: row for row in entries if row["eligible"]}
    if requested:
        missing = set(requested) - set(eligible)
        if missing:
            raise ValueError(f"Unavailable audited episodes: {sorted(missing)}")
        return [eligible[name] for name in requested]
    chosen = []
    for collection in SOURCES:
        candidates = [row for row in eligible.values() if row["source_asset"].startswith(collection + "-")]
        if candidates:
            preferred = DEMO_CASES[collection]
            candidates.sort(key=lambda row: (row["name"] != preferred, -row["second_fold"]["matched_rays"]))
            chosen.append(candidates[0])
    if not chosen:
        raise ValueError("No audited public folds are available to render")
    return chosen


def render(output, clips):
    data = []
    for row in clips:
        with np.load(ROOT / row["path"]) as episode:
            data.append({key: episode[key] for key in ("positions", "rest", "faces", "phase", "phase_names", "grip_ids")})
    plotter = pv.Plotter(shape=(1, len(clips)), off_screen=True, window_size=(WIDTH, SCENE_HEIGHT), border=False)
    panels = []
    for index, arrays in enumerate(data):
        plotter.subplot(0, index)
        plotter.set_background(BG)
        triangles = arrays["faces"]
        poly = pv.PolyData(arrays["positions"][0].copy(), np.column_stack((np.full(len(triangles), 3), triangles)).ravel())
        center = arrays["rest"][triangles].mean(axis=1)
        quadrant = (center[:, 0] > 0).astype(int) + 2 * (center[:, 2] > 0).astype(int)
        poly.cell_data["cloth"] = PALETTE[quadrant]
        plotter.add_mesh(poly, scalars="cloth", rgb=True, show_edges=True, edge_color="#375466", line_width=0.65,
                         ambient=0.40, diffuse=0.65, specular=0.14)
        table = pv.Box(bounds=(-.40, .40, -.038, -.015, -.40, .40))
        plotter.add_mesh(table, color="#d1dbde", ambient=0.50, diffuse=0.50)
        marker = plotter.add_mesh(pv.Sphere(radius=.011, theta_resolution=16, phi_resolution=12), color="#cf5a51")
        plotter.camera_position = [(0.88, 0.82, 0.94), (-0.054, 0.015, -0.04), (0.0, 1.0, 0.0)]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale = 0.462
        panels.append((poly, marker))
    plotter.link_views()

    heading, name_font, body, small = font(35, bold=True), font(22, bold=True), font(19), font(17)
    temp = output / "public_double_fold_demo.tmp.mp4"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for phase, (key, title, count) in enumerate(STAGES):
                tracks = []
                for arrays in data:
                    digit = int(np.flatnonzero(arrays["phase_names"] == key)[0])
                    frames = np.flatnonzero(arrays["phase"] == digit)
                    tracks.append(np.linspace(frames[0], frames[-1], count, dtype=int))
                for frames in zip(*tracks):
                    for (mesh, marker), arrays, frame in zip(panels, data, frames):
                        pose = arrays["positions"][frame]
                        mesh.points = pose
                        grabbed = arrays["grip_ids"][:1] if phase <= 1 else arrays["grip_ids"][1:]
                        point = pose[grabbed].mean(0)
                        marker.position = tuple(point + [0, .013, 0])
                        marker.SetVisibility(phase not in (2, 5))
                    plotter.render()
                    picture = Image.new("RGB", (WIDTH, HEIGHT), BG)
                    picture.paste(Image.fromarray(plotter.screenshot()).convert("RGB"), (0, SCENE_TOP))
                    draw = ImageDraw.Draw(picture)
                    draw.text((34, 22), "Sim2PhysicalAI  /  Double folding public cloth assets", fill=INK, font=heading)
                    draw.text((36, 78), title, fill=MUTED, font=body)
                    draw.line((34, 110, WIDTH - 34, 110), fill=LINE, width=2)
                    for c, row in enumerate(clips):
                        span = WIDTH / len(clips)
                        x = int(c * span + 30)
                        source_key, shape = Path(row["source_asset"]).stem.split("-", 1)
                        label = TITLES[shape]
                        if row["geometry"] == "layered_garment":
                            label = "Layered T-shirt mesh"
                        draw.text((x, 129), f"{SOURCES[source_key]}  /  {label}", fill=INK, font=name_font)
                        draw.text((x, 160), f"{row['vertices']:,} vertices · {row['variant']['name']} fold", fill=MUTED, font=small)
                        if c:
                            draw.line((int(c * span), 123, int(c * span), 721), fill=LINE, width=2)
                        draw.text((x, 651), "IPC  0 intersecting poses / 0 unsafe paths", fill="#23695a", font=small)
                        if phase >= 5:
                            counts = row["second_fold"]
                            stack = "Four layers" if list(counts["reference_layer_histogram"]) == ["4"] else "Final stack"
                            draw.text((x, 686), f"{stack}  {counts['matched_rays']} / {counts['reference_overlap_rays']} probes",
                                      fill=INK, font=body)
                    draw.rounded_rectangle((35, 735, WIDTH - 35, 771), radius=6, fill="#dce9eb")
                    draw.text((52, 741), "NeDO teacher trajectories  /  Scripted grips and crease guides  /  Independent IPC verification",
                              fill=INK, font=small)
                    encoder.stdin.write(picture.tobytes())
            for _ in range(FPS):
                encoder.stdin.write(picture.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the public fold demo")
    finally:
        plotter.close()
    picture.save(output / "public_double_fold_demo_final.png")
    temp.replace(output / "public_double_fold_demo.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    if args.cases and len(args.cases) > 3:
        parser.error("choose up to three cases for one video")
    clips = select_clips(read_json(args.output / "public-folds.json")["episodes"], args.cases)
    print("Rendering", ", ".join(row["name"] for row in clips), flush=True)
    render(args.output, clips)


if __name__ == "__main__":
    main()
