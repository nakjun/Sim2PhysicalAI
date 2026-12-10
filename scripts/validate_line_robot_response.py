"""Select the learned optimizer's robot contact query schedule on synthetic validation motions."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch

from check_nedo_fold import ipc
from nedo_compact import FiveUpdateCloth, LEARNED_REFINEMENTS, load_optimizer
from robot_cloth_contact import audit_robot_contact
from run_nedo_fold import sheet
from run_nedo_robot_four_layer import audit_reference, write_json
from train_nedo_startup import capture_rollout


SCHEDULES = ("committed", "candidate", "candidate-midpoint")
BOX = np.asarray(list(product((-1., 1.), repeat=3)))
FACES = np.asarray([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                    [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                    [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int32)


def box_scene(resolution, hanging, start, shift, halfsize):
    frame = np.linspace(0., 1., 241)
    u = np.clip((frame - .12) / .72, 0., 1.)
    t = u**3 * (10. + u * (-15. + 6. * u))
    original, faces, _ = sheet(resolution, .26)
    rest = original.numpy().copy()
    if hanging:
        rest = rest[:, [0, 2, 1]].copy()
        pinned = (rest[:, 1] == rest[:, 1].max()) & (np.abs(rest[:, 0]) >= .08)
    else:
        pinned = (rest[:, 2] == rest[:, 2].min()) & (np.abs(rest[:, 0]) >= .08)
    targets = np.broadcast_to(rest, (len(frame), *rest.shape)).copy()
    masks = np.broadcast_to(pinned, targets.shape[:2]).copy()
    centers = np.asarray(start) + t[:, None] * np.asarray(shift)
    body = (BOX * np.asarray(halfsize) + centers[:, None]).astype(np.float32)
    motion = {"body_positions": body, "body_faces": FACES, "body_parts": ["box"],
              "body_face_offsets": np.asarray([0, len(FACES)])}
    return (rest, faces.numpy(), targets, masks), motion


def validation_scenes():
    for name, resolution, hanging, start, shift, halfsize in (
        ("lift-flat-patch", 11, False, (0., -.047, 0.), (.023, .088, .01), (.028, .016, .035)),
        ("sweep-across-hanging-patch", 13, True, (-.032, -.034, -.05), (.082, -.012, .077), (.020, .026, .014)),
        ("thin-edge-approach", 9, True, (.042, -.019, .035), (-.051, -.025, -.064), (.012, .018, .009)),
    ):
        yield name, *box_scene(resolution, hanging, start, shift, halfsize)


def evaluate(model, schedules):
    results = {name: {} for name in schedules}
    for scene, args, motion in validation_scenes():
        mesh = motion["body_positions"], motion["body_faces"]
        for schedule in schedules:
            model.robot_contact_response = schedule
            sim = FiveUpdateCloth(*args, model, body_motion=mesh, body_surface_contacts=True)
            poses = capture_rollout(sim, model, LEARNED_REFINEMENTS, capture_update=True)
            rigid = audit_robot_contact(poses, sim.faces, sim.edges, motion, sim.masks)
            self_audit = audit_reference(poses, sim.rest, sim.faces, sim.edges)
            pin_error = np.linalg.norm((poses - sim.targets)[sim.masks], axis=-1).max(initial=0.)
            row = {"robot_paths": len(rigid["unsafe_frame_paths"]), "robot_poses": len(rigid["penetrating_frames"]),
                   "self_paths": len(self_audit["unsafe_committed_frame_segments"]),
                   "maximum_pin_error_mm": float(1000 * pin_error)}
            results[schedule][scene] = row
            print(scene, schedule, row, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    model = load_optimizer(args.checkpoint)
    result = evaluate(model, SCHEDULES)

    def totals(schedule):
        return tuple(sum(row[key] for row in result[schedule].values())
                     for key in ("self_paths", "robot_paths", "robot_poses"))

    eligible = [mode for mode in SCHEDULES if totals(mode)[0] <= totals("committed")[0]
                and max(row["maximum_pin_error_mm"] for row in result[mode].values()) <= .02]
    if not eligible:
        raise RuntimeError("No contact schedule preserved the validation constraints")
    best = min(eligible, key=lambda mode: totals(mode)[1:])
    args.output.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state["robot_contact_response"] = best
    torch.save(state, args.output / "selected.pt")
    write_json(args.output / "validation.json", {
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "selected_response": best, "eligible": eligible, "validation_only": "independent synthetic box motions",
        "per_scene": result, "total_self_paths_robot_paths_robot_poses": {mode: totals(mode) for mode in SCHEDULES}})
    print("SELECTED", best, flush=True)


if __name__ == "__main__":
    main()
