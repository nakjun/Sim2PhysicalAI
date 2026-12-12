"""Two synchronized cameras and full-rate IPC timelines for held-out Panda replays."""
import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv

from replay_line_v014c_confirmation import DATA, OUT, inputs, read
from render_nedo_robot_demo import RobotGeometry, font, make_panel, load_mujoco, to_world

CASES = [
    ("hang-release", "Lift and release", "HOOD long sleeve", "#056DDC", (0.25, -1., .3)),
    ("handoff", "Two-arm handoff", "HOOD long sleeve", "#EC286F", (1., -.27, .2)),
    ("sequential-fold", "Sequential fold", "Square cloth", "#007CBF", (1., -.38, 1.2)),
]
W, H = 1080, 450
INK, MUTED, ACCENT = "#102938", "#4B6673", "#097B72"
RISK = ("#D73E40", "#CA570D")


def render(row, spec):
    slug, title, garment, color, direction = spec
    name = row["name"]
    assert name.startswith(slug)
    folder = (DATA / row["colliders"]).resolve().parent
    fixture = read(folder / "robot_metrics.json") | {"visible_worktable": False}
    with np.load(OUT / f"{name}.npz") as saved:
        poses = saved["positions"]
    with np.load(DATA / row["episode"]) as cloth:
        time, faces, grip = cloth["time_s"], cloth["faces"], cloth["active_grasp"]
    with np.load(DATA / row["colliders"]) as collider:
        qpos = collider["qpos"]
        np.testing.assert_array_equal(time, collider["time_s"])
    audit = read(OUT / f"{name}-audit.json")
    risks = [audit["self"]["unsafe_committed_frame_segments"], audit["robot"]["unsafe_frame_paths"]]
    mj = load_mujoco()
    robot = RobotGeometry(mj, mj.MjModel.from_xml_path(str(folder / "workcell.xml")))
    plot = pv.Plotter(shape=(1, 2), window_size=(W, H), off_screen=True, border=False)
    plot.ren_win.SetMultiSamples(0)
    xyz = to_world(poses)
    center = (xyz.min((0,1))+xyz.max((0,1)))/2
    panels = []
    for view in range(2):
        plot.subplot(0, view)
        panels.append(make_panel(plot, robot, robot.points(qpos[0]),
                                 {"positions": poses, "faces": faces}, fixture, cloth_color=color))
        if view == 0:
            target = np.array([-.07, .19 if slug == "hang-release" else 0., 1.03])
            plot.camera_position = [target + [1.8, -.72, .82], target, (0,0,1)]
            plot.camera.parallel_scale = .58 if slug == "hang-release" else .78
        else:
            plot.camera_position = [center + np.array(direction), center, (0,0,1)]
            plot.camera.parallel_scale = np.linalg.norm(xyz-center, axis=2).max()*1.06
        plot.set_background("#EAF0F3" if not view else "#F1F5F7")
    template = Image.new("RGB", (W, H+206), "white")
    draw = ImageDraw.Draw(template)
    draw.text((25, 11), "LiNE   /   v0.14C", font=font(19, bold=True), fill=ACCENT)
    draw.text((25, 38), title, font=font(28, bold=True), fill=INK)
    draw.text((W-25, 11), f"{garment}    /    {poses.shape[1]} vertices    /    5 calls per step",
              font=font(17), fill=MUTED, anchor="ra")
    draw.text((26,H+91), "IPC unsafe paths   /   300 Hz", font=font(16, bold=True), fill=INK)
    draw.text((W-25,H+91), "MuJoCo simulation     /     0.5x playback", font=font(16), fill=MUTED, anchor="ra")
    left, right = 158, 903
    def pixel(i):
        return round(left + (right-left)*i/(len(time)-1))
    for index, (label, ids) in enumerate(zip(("Cloth self", "Robot / cloth"), risks)):
        y = H+132+index*33
        draw.text((26,y),label,font=font(17, bold=True),fill=INK,anchor="lm")
        draw.rounded_rectangle((left,y-5,right,y+5),radius=4,fill="#DDE8EB")
        for i in ids:
            draw.rectangle((pixel(i-1),y-5,pixel(i),y+5),fill=RISK[index])
        draw.text((W-25,y), f"{len(ids):,} / {len(time)-1:,}",font=font(18,bold=True),
                  fill=RISK[index] if ids else ACCENT,anchor="rm")
    frames = []
    ticks = np.linspace(0,len(time)-1,round(time[-1]*40)+1).round().astype(int)
    for i in ticks:
        body = robot.points(qpos[i])
        for view, (model, mesh) in enumerate(panels):
            plot.subplot(0, view)
            model.points = body.copy()
            mesh.points = xyz[i].copy()
            mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            plot.reset_camera_clipping_range()
        plot.render()
        image = template.copy()
        image.paste(Image.fromarray(plot.screenshot(return_img=True)), (0,80))
        draw = ImageDraw.Draw(image)
        draw.line((W//2,80,W//2,H+79),fill="white",width=3)
        draw.text((W-25,40), f"{int(grip[i].sum())} grasped    /    {time[i]:.2f} s",
                  font=font(22,bold=True),anchor="ra",fill=INK)
        x = pixel(i)
        draw.line((x,H+120,x,H+179),width=3,fill=INK)
        frames.append(image.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
    plot.close()
    path = OUT / f"{slug}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], optimize=False, loop=0,
                   duration=[50]*(len(frames)-1)+[850])
    print(path, len(frames), flush=True)


if __name__ == "__main__":
    for row, spec in zip(inputs(), CASES, strict=True):
        render(row, spec)
