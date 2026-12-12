"""Synchronized LiNE initialization comparison with IPC timelines and a full view of B."""
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw

from compare_line_gravity import stretch
from replay_line_v014c_confirmation import COMPARISON, MODES, DATA, inputs, read
from render_line_v014c_confirmation import CASES, INK, ACCENT, MUTED, RISK
from render_nedo_robot_demo import RobotGeometry, font, make_panel, load_mujoco, to_world

PANEL, SIDE, HEIGHT, TOP = 366, 144, 364, 94
WIDTH = PANEL * 3 + SIDE


def render(row, spec):
    slug, title, garment, color, direction = spec
    name = row["name"]
    assert name.startswith(slug)
    folder = (DATA / row["colliders"]).resolve().parent
    fixture = read(folder / "robot_metrics.json") | {"visible_worktable": False}
    with np.load(DATA / row["episode"]) as cloth:
        time, faces, grip = cloth["time_s"], cloth["faces"], cloth["active_grasp"]
        rest, edges = cloth["rest"], cloth["edges"]
    with np.load(DATA / row["colliders"]) as collider:
        qpos = collider["qpos"]
        np.testing.assert_array_equal(time, collider["time_s"])
    mj = load_mujoco()
    robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(folder / "workcell.xml")))
    plot = pv.Plotter(shape=(1, 4), col_weights=[PANEL]*3+[SIDE],
                      window_size=(WIDTH, HEIGHT), off_screen=True, border=False)
    plot.ren_win.SetMultiSamples(0)
    template = Image.new("RGB", (WIDTH, TOP+HEIGHT+144), "white")
    draw = ImageDraw.Draw(template)
    draw.text((16, 9), title, font=font(25, bold=True), fill=INK)
    draw.text((WIDTH-16, 15), f"LiNE v0.14C    /    {garment}    /    5 updates    /    0.5x",
              font=font(17), fill=MUTED, anchor="ra")
    panels, xyz, peaks = [], [], []

    def pixel(frame):
        return int(90+(PANEL-160)*frame/(len(time)-1))

    for k, (letter, mode) in enumerate(MODES.items()):
        base = COMPARISON / letter
        with np.load(base / f"{name}.npz") as saved:
            pos = saved["positions"]
        peaks.append(stretch(pos, rest, edges).max(axis=1))
        xyz.append(to_world(pos))
        plot.subplot(0, k)
        panels.append(make_panel(plot, robot, robot.points(qpos[0]), {"positions": pos, "faces": faces},
                                 fixture, cloth_color=color))
        audit = read(base / f"{name}-audit.json")
        paths = [audit["self"]["unsafe_committed_frame_segments"], audit["robot"]["unsafe_frame_paths"]]
        x = k*PANEL
        draw.text((x+16, 55), f"LiNE-{letter}", font=font(23, bold=True), fill=ACCENT)
        draw.text((x+116, 59), mode.capitalize(), font=font(19), fill=INK)
        for index, (label, ids) in enumerate(zip(("Self", "Robot"), paths)):
            y = TOP+HEIGHT+61+index*29
            draw.text((x+16, y), label, font=font(16), fill=INK, anchor="lm")
            draw.rectangle((x+pixel(0), y-4, x+pixel(len(time)-1), y+4), fill="#DAE5EB")
            for j in ids:
                draw.rectangle((x+pixel(j-1), y-4, x+pixel(j), y+4), fill=RISK[index])
            draw.text((x+PANEL-18, y), str(len(ids)), font=font(17, bold=True),
                      fill=RISK[index] if ids else ACCENT, anchor="rm")
    draw.text((16, TOP+HEIGHT+113), "Max edge = length / rest length     |     Bars count unsafe intervals across all 300 Hz steps.",
              font=font(15), fill=MUTED)
    draw.text((WIDTH-SIDE//2, 60), "B  /  full view", font=font(16, bold=True), fill=INK, anchor="ma")
    plot.subplot(0, 3)
    overview = pv.PolyData(xyz[1][0].copy(), np.column_stack((np.full(len(faces), 3), faces)).ravel())
    overview.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
    actor = plot.add_mesh(overview, color=color, show_edges=False, ambient=.45)
    actor.prop.interpolation = "phong"
    plot.enable_parallel_projection()
    plot.set_background("#E1EBF0")
    for k in range(4):
        plot.subplot(0, k)
        points = xyz[1] if k == 3 else np.concatenate([xyz[0], xyz[2]] if slug != "sequential-fold" else xyz)
        center = (points.min((0, 1))+points.max((0, 1)))/2
        normal = np.array(direction)/np.linalg.norm(direction)
        right = np.cross([0, 0, 1], normal)
        right /= np.linalg.norm(right)
        up = np.cross(normal, right)
        scale = max(abs((points-center)@up).max(),
                    abs((points-center)@right).max()*HEIGHT/(SIDE if k == 3 else PANEL))
        plot.camera_position = [center+normal*4, center, (0, 0, 1)]
        plot.camera.parallel_scale = scale*1.10
    frames = []
    ticks = np.linspace(0, len(time)-1, round(time[-1]*40)+1).round().astype(int)
    for i in ticks:
        body = robot.points(qpos[i])
        for k, (rig, mesh) in enumerate(panels+[(None, overview)]):
            plot.subplot(0, k)
            if rig is not None:
                rig.points = body.copy()
            mesh.points = xyz[1 if k == 3 else k][i].copy()
            mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            plot.reset_camera_clipping_range()
        plot.render()
        image = template.copy()
        image.paste(Image.fromarray(plot.screenshot(return_img=True)), (0, TOP))
        draw = ImageDraw.Draw(image)
        for k in range(3):
            x, y = k*PANEL, TOP+HEIGHT
            draw.line((x+PANEL, TOP, x+PANEL, y), fill="white", width=3)
            draw.text((x+16, y+12), "Max edge", font=font(17), fill=MUTED)
            value = peaks[k][i]
            draw.text((x+PANEL-18, y+10), f"{value:.2f}x", font=font(19, bold=True),
                      fill=RISK[0] if value>2 else INK, anchor="ra")
            draw.line((x+pixel(i), y+50, x+pixel(i), y+101), width=2, fill=INK)
        draw.text((WIDTH-SIDE//2, TOP+HEIGHT+17), f"{time[i]:.2f} s",
                  font=font(21, bold=True), anchor="ma", fill=INK)
        draw.text((WIDTH-SIDE//2, TOP+HEIGHT+55), f"{grip[i].sum()} grasped",
                  font=font(15), anchor="ma", fill=MUTED)
        frames.append(image.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
    plot.close()
    path = COMPARISON / f"{slug}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], optimize=False, loop=0,
                   duration=[50]*(len(frames)-1)+[850])
    print(path, len(frames), flush=True)


def plot_gravity():
    import matplotlib.pyplot as plt

    data = read(COMPARISON / "comparison.json")
    dt = data["physics"]["dt"]
    ticks = np.arange(data["steps"]+1)*dt*1000
    row = inputs()[0]
    with np.load(DATA / row["episode"]) as cloth:
        time, rest, edges = cloth["time_s"], cloth["rest"], cloth["edges"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    fig.subplots_adjust(left=.08, right=.98, bottom=.18, top=.77, wspace=.32)
    for letter, color in zip(MODES, ("#215DB0", "#D34723", "#008473")):
        case = data["isolated"][letter]["shirt"]
        left.plot(ticks, case["trajectory_mm"], color=color, label=f"LiNE-{letter}", lw=2.5)
        with np.load(COMPARISON / letter / (row["name"]+".npz")) as saved:
            ratio = stretch(saved["positions"], rest, edges)
        right.plot(time, ratio.max(axis=1), color=color, lw=1.7)
    left.plot(ticks, data["isolated"]["A"]["shirt"]["reference_trajectory_mm"],
              color="#1C2834", lw=1.6, ls="--", label="Damped free fall")
    left.set(xlabel="Elapsed time (ms)", ylabel="Center of mass drop (mm)", xlim=(0, 240),
             xticks=np.arange(0, 241, 40), ylim=(-5, 235))
    right.set(xlabel="Simulation time (s)", ylabel="Max edge length / rest length",
              xlim=(0, time[-1]), yscale="log", ylim=(.9, 270))
    right.set_yticks([1, 2, 5, 10, 50, 100, 200], ["1", "2", "5", "10", "50", "100", "200"])
    release = time[data["release_frame"]]
    right.axvline(release, ls=":", color=INK)
    right.text(release-.03, 11, "Release", ha="right", color=INK, fontsize=9)
    for axis, label in zip((left, right), ("(a)   Same shirt, no robot", "(b)   Robot lift and release")):
        axis.set_title(label, loc="left", weight="bold", fontsize=12, color=INK, pad=10)
        axis.grid(axis="y", color="#E2E7EB")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.savefig(COMPARISON / "gravity.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_gravity()
    for row, spec in zip(inputs(), CASES, strict=True):
        render(row, spec)
