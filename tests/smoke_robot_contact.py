"""Check independent robot CCD and the moving-body path through LiNE."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from robot_cloth_contact import COLLIDER_FIELDS, audit_robot_contact, clear_conflicting_virtual_guides


CUBE = np.asarray(list(product((-.02, .02), repeat=3)))
CUBE_FACES = np.asarray([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                         [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                         [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int32)


def test_crossing_with_clear_endpoints():
    cloth = np.array([[0., 0., 0.], [.06, 0., 0.], [0., .06, 0.]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    edges = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
    trajectory = np.stack([CUBE + [0, 0, z] for z in (-.1, .1)])
    collider = dict(zip(COLLIDER_FIELDS, (trajectory, CUBE_FACES, [0, len(CUBE_FACES)], ["cube"])))
    fixed = np.array([[True, False, False]] * 2)
    poses = np.repeat(cloth[None], 2, axis=0)
    result = audit_robot_contact(poses, faces, edges, collider, fixed)
    assert result["penetrating_frames"] == [] and result["unsafe_frame_paths"] == [1], result
    stationary_worktop = np.repeat((CUBE + [0, 0, -.3])[None], 2, axis=0)
    two_parts = dict(zip(COLLIDER_FIELDS, (np.concatenate((trajectory, stationary_worktop), axis=1),
                                         np.vstack((CUBE_FACES, CUBE_FACES + len(CUBE))),
                                         [0, len(CUBE_FACES), 2 * len(CUBE_FACES)], ["cube", "worktop/1"])))
    assert audit_robot_contact(poses, faces, edges, two_parts, fixed)["unsafe_frame_paths"] == [1]
    assert audit_robot_contact(poses, faces, edges, two_parts, fixed, worktop=True)["unsafe_frame_paths"] == []
    collider["body_positions"][:] = CUBE
    result = audit_robot_contact(poses, faces, edges, collider, fixed)
    assert result["penetrating_frames"] == [0, 1] and result["fixed_vertex_interior_frames"] == [0, 1], result
    trace = np.zeros((3, 2, 3))
    trace[[0, 2]] += .1
    collider["body_positions"] = np.repeat(CUBE[None], 3, axis=0)
    fixed = np.ones((3, 2), dtype=bool)
    active = np.tile([False, True], (3, 1))
    repaired, report = clear_conflicting_virtual_guides(trace, fixed, active, collider)
    np.testing.assert_array_equal(repaired, active)
    assert report["grasp_conflict_frames"] == 1


def test_surface_sampling():
    import torch
    from run_nedo_fold import MovingBodyContact
    from nedo.collision.body import BodyContactQuery

    points = torch.tensor([[-.06, .005, -.06], [.06, .005, -.06], [0., .005, .12]], device="cuda")
    body = torch.as_tensor(CUBE, device="cuda", dtype=torch.float32)
    faces = torch.as_tensor(CUBE_FACES, device="cuda")
    edges = torch.tensor([[0, 1], [0, 2], [1, 2]], device="cuda")
    triangles = torch.tensor([[0, 1, 2]], device="cuda")
    vertices = MovingBodyContact(BodyContactQuery(faces), points, .025).query(points, body, body)
    surface = MovingBodyContact(BodyContactQuery(faces), points, .025, edges=edges, faces=triangles).query(points, body, body)
    assert torch.all(((points[:, None] - vertices.collision_points) * vertices.collision_normals).sum(-1) > 0)
    assert torch.all(((points[:, None] - surface.collision_points) * surface.collision_normals).sum(-1) < 0)
    # The long first edge clips the solid although its midpoint and the face centroid are outside.
    points = torch.tensor([[-.03, .18, -.03], [0., 0., 0.], [.005, .005, .36]], device="cuda").T
    assert not points.is_contiguous()
    surface = MovingBodyContact(BodyContactQuery(faces), points, .025, edges=edges, faces=triangles).query(points, body, body)
    gaps = ((points[:, None] - surface.collision_points) * surface.collision_normals).sum(-1)
    assert torch.all(gaps[:2] < 0) and gaps[2, 0] > 0, gaps


def short_contact_scene():
    from run_nedo_fold import sheet

    times = 7
    rest, faces, _ = sheet(7, .1)
    targets = np.repeat(rest.numpy()[None], times, axis=0)
    fixed = np.zeros(targets.shape[:2], dtype=bool)
    body = np.stack([np.vstack((CUBE + [0, y, 0], CUBE + [.5, 0, 0]))
                     for y in np.linspace(-.03, -.018, times)]).astype(np.float32)
    return {"rest": rest.numpy(), "faces": faces.numpy(), "targets": targets, "masks": fixed,
            "time_s": np.arange(times) / 300, "body_positions": body,
            "body_faces": np.vstack((CUBE_FACES, CUBE_FACES + len(CUBE)))}


def test_cloth_responds_in_five_updates(checkpoint):
    import torch

    from nedo_compact import FiveUpdateCloth, LEARNED_REFINEMENTS, load_optimizer
    from nedo.state import State

    data = short_contact_scene()
    rest, faces, targets, fixed = (data[key] for key in ("rest", "faces", "targets", "masks"))
    times = len(data["time_s"])
    model = load_optimizer(checkpoint)
    moving = FiveUpdateCloth(rest, faces, targets, fixed, model,
                             body_motion=(data["body_positions"], data["body_faces"]))
    reference = FiveUpdateCloth(rest, faces, targets, fixed, model)
    solver = moving.solver
    initial = solver.model.rest
    probe = State(initial.clone(), torch.zeros_like(initial))
    solver.prepare(probe, moving.controls[-1][2])
    center = int(np.square(rest).sum(axis=-1).argmin())
    velocities = probe.body_contact.collision_displacement[center, :, 1]
    torch.testing.assert_close(velocities.max(), velocities.new_tensor(.002))
    assert probe.body_contact.collision_points[center, :, 1].max() > 0
    _, (positions, trace) = moving.run(trace=True, capture_update=True)
    _, (no_body, _) = reference.run(trace=True, capture_update=True)
    assert [row[1] for row in trace] == list(range(-1, LEARNED_REFINEMENTS)) * (times - 1)
    assert np.isfinite(positions).all()
    movement = float(np.max(np.linalg.norm(positions - no_body, axis=-1)))
    assert movement > 1e-6, movement
    print(f"Moving collider changed cloth positions by up to {movement * 1000:.3f} mm in a short replay")


def test_newton_backends_respond():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/cloth_benchmark"))
    from nedo_compact import IterativeCloth
    from newton_backend import replay
    from runner import is_diverged, newton_config
    from shared_vbd import attach_shared_vbd
    from train_nedo_startup import capture_rollout

    data = short_contact_scene()
    baseline = {name: value for name, value in data.items() if name not in COLLIDER_FIELDS}
    steps = len(data["time_s"]) - 1
    for method in ("mss", "xpbd", "vbd"):
        substeps, iterations = newton_config("robot-square", data, method)
        _, with_body = replay(data, method, iterations, substeps, steps, True)
        _, no_body = replay(baseline, method, iterations, substeps, steps, True)
        assert not is_diverged(no_body, data["rest"]), (method, "no-collider run diverged")
        assert not is_diverged(with_body, data["rest"]), (method, "moving-collider run diverged")
        rise = with_body[-1, :, 1].max() - no_body[-1, :, 1].max()
        assert rise > .0001, (method, rise)
        print(f"{method}: moving collider raised the cloth by {1000 * rise:.3f} mm", flush=True)
    args = (data["rest"], data["faces"], data["targets"], data["masks"])
    tracks = []
    for body in ((data["body_positions"], data["body_faces"]), None):
        sim = IterativeCloth(*args, body_motion=body)
        attach_shared_vbd(sim)
        tracks.append(capture_rollout(sim, None, 5))
    rise = tracks[0][-1, :, 1].max() - tracks[1][-1, :, 1].max()
    assert rise > .0001, rise
    print(f"vbd-shared5: moving collider raised the cloth by {1000 * rise:.3f} mm", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Also check the CUDA solver with this five-update model")
    parser.add_argument("--newton", action="store_true", help="Also check MSS, XPBD and both VBD backends")
    args = parser.parse_args()
    test_crossing_with_clear_endpoints()
    if args.checkpoint is not None:
        test_surface_sampling()
        test_cloth_responds_in_five_updates(args.checkpoint)
    if args.newton:
        test_newton_backends_respond()
    print("Robot contact smoke checks passed.")
