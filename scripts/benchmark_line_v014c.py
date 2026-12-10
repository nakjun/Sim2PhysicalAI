"""Measure five-update LiNE and NeDO repeatability on two held-out robot sequences."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_nedo_mixed import DEFAULT_ROBOT_COLLIDERS, setup
from benchmark_nedo_robot_compact import audit_solver_updates, robot_jitter, shared_controls
from build_line_v014c_robot import OUTPUT
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive
from nedo_compact import FiveUpdateCloth, IterativeCloth, LEARNED_REFINEMENTS, load_optimizer
from robot_cloth_contact import audit_robot_contact, refine_robot_controls
from run_nedo_fold import WEIGHTS
from run_nedo_robot_demo import support_clearance
from run_nedo_robot_dangle import dangle_motion_metrics
from run_nedo_robot_four_layer import OUTPUT as SQUARE, audit_reference, stack_summary
from train_line_v014c import atomic_json
from train_nedo_startup import capture_rollout


CASES = ("robot-dangle", "robot-square")
METHODS = ("teacher10", "student")


def state_update(folder, phase, message):
    path = folder.parent / "status.json"
    status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    atomic_json(path, status | {"phase": phase, "activity": [message]})


def save_array(path, data):
    pending = path.with_suffix(".tmp.npy")
    np.save(pending, data)
    pending.replace(path)


def save_archive(path, **arrays):
    pending = path.with_suffix(".tmp.npz")
    np.savez(pending, **arrays)
    pending.replace(path)


def common_robot_setup(case):
    if case != "robot-square":
        return setup(case, {}, DEFAULT_ROBOT_COLLIDERS, refined_robot_contact=True)
    teacher, geometry, metadata = setup(case, {}, DEFAULT_ROBOT_COLLIDERS)
    reference, _, actual, _, _, _ = shared_controls(SQUARE, 4)
    active = geometry["active_grasp"]
    targets = teacher.targets.copy()
    grasps = reference["grip_ids"][:2]
    for arm, vertex in enumerate(grasps):
        used = active[:, vertex]
        targets[used, vertex] = actual[used, arm]
    masks, geometry["active_grasp"], constraints = refine_robot_controls(
        targets, teacher.masks, active, geometry, grasp_sites=grasps)
    if constraints["grasp_conflict_frames"]:
        raise ValueError("The prescribed Panda grasp trajectory enters a robot collider")
    body = geometry["body_positions"], geometry["body_faces"]
    model = IterativeCloth(teacher.rest, teacher.faces, targets, masks, body_motion=body, body_surface_contacts=True)
    metadata["robot_contact"].update(constraints | {"surface_samples": True,
                                                    "grasp_boundary": "measured TCP, one material vertex per arm",
                                                    "active_grasp_vertices": grasps.tolist()})
    return model, geometry, metadata


def replay(case, output, checkpoint, repeats, phase):
    run = output / case
    run.mkdir(parents=True, exist_ok=True)
    teacher, geometry, scenery = common_robot_setup(case)
    candidate = load_optimizer(checkpoint)
    student = FiveUpdateCloth(teacher.rest, teacher.faces, teacher.targets, teacher.masks, candidate,
                              body_motion=(geometry["body_positions"], geometry["body_faces"]),
                              body_parts=geometry["body_parts"], body_surface_contacts=True)
    methods = {"teacher10": (teacher, None, 10), "student": (student, candidate, LEARNED_REFINEMENTS)}
    input_path = run / "input.npz"
    metadata = scenery | {"scene": case, "vertices": len(teacher.rest), "physics_steps": len(teacher.controls),
                          "repeats": repeats, "warmup_steps": 90, "gpu": torch.cuda.get_device_name(),
                          "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                          "nedo_sha256": sha256(WEIGHTS.read_bytes()).hexdigest(),
                          "mesh_sha256": sha256(teacher.rest.tobytes() + teacher.faces.tobytes()).hexdigest(),
                          "control_sha256": sha256(teacher.targets.tobytes() + teacher.masks.tobytes()).hexdigest(),
                          "methods": {key: {"passes": updates, "dat": network is None,
                                            "parameters": sum(p.numel() for p in sim.initial_network.parameters())}
                                      for key, (sim, network, updates) in methods.items()}}
    if phase == "timing":
        if (run / "input.json").exists():
            if json.loads((run / "input.json").read_text(encoding="utf-8")) != metadata:
                raise ValueError(f"{case}: choose a new output folder for changed timing inputs")
        else:
            save_archive(input_path, **geometry, rest=teacher.rest, faces=teacher.faces, edges=teacher.edges,
                         targets=teacher.targets, masks=teacher.masks)
            atomic_json(run / "input.json", metadata)
    else:
        recorded = json.loads((run / "input.json").read_text(encoding="utf-8"))
        if metadata != recorded:
            raise ValueError(f"{case}: timed and replayed inputs differ")
    for sim, model, updates in methods.values():
        controls = sim.controls
        sim.controls = controls[:90]
        try:
            sim.run(model, updates, capture_update=True)
        finally:
            sim.controls = controls
    for i in range(repeats):
        for key in METHODS[i % len(METHODS):] + METHODS[:i % len(METHODS)]:
            file = run / f"{phase}-{key}-{i}.npy"
            if file.exists():
                continue
            sim, model, updates = methods[key]
            values = (sim.run(model, updates, capture_update=True)[0] if phase == "timing" else
                      capture_rollout(sim, model, updates, capture_update=True))
            expected = len(sim.controls) + (phase == "capture")
            if len(values) != expected or not np.isfinite(values).all():
                raise RuntimeError(f"{case}, {key}: {phase} produced an invalid rollout")
            save_array(file, values)
            record = f"p95 {np.quantile(values, .95):.2f} ms" if phase == "timing" else f"{len(values)} 자세"
            print(case, key, phase, i + 1, record, flush=True)
            state_update(output, "evaluation", f"{case} · {key} · {i + 1}/{repeats}회 · {record}")
    if phase != "capture":
        return
    internal = run / "accepted-updates.npz"
    if internal.exists():
        return
    _, (poses, trace) = student.run(trace=True, capture_update=True)
    frames, iterations, start, _, _, accepted = map(np.asarray, zip(*trace))
    if not (np.array_equal(iterations, np.tile(np.arange(-1, LEARNED_REFINEMENTS), len(student.controls))) and
            np.array_equal(frames, np.repeat(np.arange(1, len(poses)), LEARNED_REFINEMENTS + 1))):
        raise RuntimeError("LiNE must commit five learned proposals per physics step")
    save_archive(internal, frames=frames, iterations=iterations, start=start, accepted=accepted, positions=poses)


def final_heading_ids(case, rest):
    if case == "robot-dangle":
        ids = np.flatnonzero(rest[:, 1] < rest[:, 1].min() + 1e-5)
        reference = rest[ids, 0]
    else:
        # The far edge on the quadrant moved by both folds. Keep material correspondences.
        ids = np.flatnonzero((rest[:, 2] >= rest[:, 2].max() - 1e-5) & (rest[:, 0] > 1e-5))
        reference = rest[ids, 0]
    if len(ids) < 2:
        raise ValueError("The selected material edge lacks two endpoints")
    return ids[[reference.argmin(), reference.argmax()]]


def orientation(positions, ids):
    vector = positions[ids[1]] - positions[ids[0]]
    length = np.linalg.norm(vector)
    return vector / length if length >= .001 else None


def angle(a, b):
    return None if a is None or b is None else float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def position_rmse(a, b, free):
    return float(1000 * np.sqrt(np.square(a[free] - b[free]).sum(1).mean()))


def audit_capture(job):
    case, run, key, index = job
    ipc.set_logger_level(ipc.LoggerLevel.error)
    data = archive(run / "input.npz")
    track = np.load(run / f"capture-{key}-{index}.npy")
    self_check = audit_reference(track, data["rest"], data["faces"], data["edges"])
    body_check = audit_robot_contact(track, data["faces"], data["edges"], data, data["masks"])
    active = data["active_grasp"]
    return {"run": index + 1, "ccd": self_check, "robot_contact_ccd": body_check,
            "grasp_error_mm": float(1000 * np.linalg.norm((track - data["targets"])[active], axis=-1).max(initial=0))}


def stage_results(case, run, executor):
    metadata = json.loads((run / "input.json").read_text(encoding="utf-8"))
    repeats = metadata["repeats"]
    data = archive(run / "input.npz")
    time, rest, faces, masks = (data[key] for key in ("time_s", "rest", "faces", "masks"))
    free = ~masks[-1]
    heading = final_heading_ids(case, rest)
    reports = {"scene": case, "physics_steps": len(time) - 1, "vertices": len(rest), "repeats": repeats,
               "heading_vertex_ids": heading.tolist(), "robot_contact": metadata["robot_contact"], "methods": {}}
    saved_poses = {}
    wall_clocks = {}
    reference = np.load(run / "capture-teacher10-0.npy")[-1]
    reference_heading = orientation(reference, heading)
    video_meta = metadata | {"methods": {}, "dangle": case == "robot-dangle"}
    jobs = [(case, run, key, i) for key in METHODS for i in range(repeats)]
    pending = {}
    for job in jobs:
        _, _, key, i = job
        audit_path = run / f"audit-{key}-{i}.json"
        pending[key, i] = (audit_path, None if audit_path.is_file() else executor.submit(audit_capture, job))
    for key in METHODS:
        rows, finals, directions, jitters = [], [], [], []
        for i in range(repeats):
            track = np.load(run / f"capture-{key}-{i}.npy")
            timing = np.load(run / f"timing-{key}-{i}.npy")
            audit_path, job = pending[key, i]
            if job is None:
                audited = json.loads(audit_path.read_text(encoding="utf-8"))
            else:
                audited = job.result()
                atomic_json(audit_path, audited)
            own, body = audited["ccd"], audited["robot_contact_ccd"]
            final = track[-1]
            direction = orientation(final, heading)
            finals.append(final)
            directions.append(direction)
            centers = track[-1, free].mean(axis=0)
            row = {"run": i + 1, "p95_ms": float(np.quantile(timing, .95)), "total_ms": float(timing.sum()),
                   "final_free_centroid_mm": (1000 * centers).tolist(),
                   "final_material_edge_unit_xyz": None if direction is None else direction.tolist(),
                   "final_rmse_to_nedo_first_mm": position_rmse(final, reference, free),
                   "final_angle_to_nedo_first_deg": angle(direction, reference_heading),
                   "self_poses": len(own["pose_intersections_frames"]), "self_paths": len(own["unsafe_committed_frame_segments"]),
                   "robot_poses": len(body["penetrating_frames"]), "robot_paths": len(body["unsafe_frame_paths"]),
                   "max_robot_penetration_mm": body["max_vertex_penetration_mm"], "grasp_error_mm": audited["grasp_error_mm"]}
            jitter = robot_jitter(rest, faces, time, masks, {key: track}, lift=metadata.get("lift"))["methods"][key]
            jitters.append(jitter)
            row["settling_jitter_rms_mm"] = jitter["by_cutoff_hz"]["20"]["settling"]["rms_mm"]
            if case == "robot-square":
                row["final_stack"] = stack_summary(final, faces, False)
                row["table_clearance"] = support_clearance({"positions": track}, metadata["fixture"])
            else:
                row.update(dangle_motion_metrics(track, rest, time, data["grip_ids"], metadata["lift"]["hold_start_s"]))
            rows.append(row)
            print(case, key, "audit", i + 1, row["self_paths"], row["robot_paths"], flush=True)
            state_update(run.parent, "evaluation", f"{case} · {key} · {i + 1}/{repeats}회 IPC 검사")
            if i == 0:
                saved_poses[key] = track
                video_meta["methods"][key] = metadata["methods"][key] | {"ccd": own, "robot_contact_ccd": body}
        pairs = list(combinations(range(repeats), 2))
        angles = [angle(directions[i], directions[j]) for i, j in pairs]
        positions = [position_rmse(finals[i], finals[j], free) for i, j in pairs]
        center_delta = [float(np.linalg.norm(np.asarray(rows[i]["final_free_centroid_mm"]) -
                                             rows[j]["final_free_centroid_mm"])) for i, j in pairs]
        equivalent = {"p95_ms": float(np.median([row["p95_ms"] for row in rows])),
                      "final_angle_pair_max_deg": max(angles) if all(value is not None for value in angles) else None,
                      "final_rmse_pair_max_mm": max(positions), "centroid_pair_max_mm": max(center_delta),
                      "runs": rows, "pairwise": [{"first": i + 1, "second": j + 1, "rmse_mm": p, "angle_deg": a}
                                                  for (i, j), p, a in zip(pairs, positions, angles)]}
        for metric in ("self_poses", "self_paths", "robot_poses", "robot_paths"):
            prefix, unit = metric.split("_")
            equivalent[f"{prefix}_{unit.removesuffix('s')}_max"] = max(row[metric] for row in rows)
        reports["methods"][key] = metadata["methods"][key] | equivalent
        representative = int(np.argsort([row["total_ms"] for row in rows])[repeats // 2])
        wall_clocks[key] = np.r_[0., np.cumsum(np.load(run / f"timing-{key}-{representative}.npy")) / 1000.]
        video_meta["methods"][key]["timing"] = {"p95_ms": equivalent["p95_ms"]}
        video_meta.setdefault("jitter", {"methods": {}})["methods"][key] = jitters[0]
    internal = run / "accepted-updates.npz"
    traced = archive(internal)
    rows = list(zip(traced["frames"], traced["iterations"], traced["start"], traced["accepted"], traced["accepted"], traced["accepted"]))
    initialization = audit_solver_updates([row for row in rows if row[1] < 0], rest, faces, data["edges"])
    updates = audit_solver_updates([row for row in rows if row[1] >= 0], rest, faces, data["edges"])
    reports["traced_student"] = {"initialization_count": len(initialization["unsafe_accepted_paths"]),
                                 "updates_count": len(updates["unsafe_accepted_paths"]),
                                 "final_delta_to_first_mm": position_rmse(traced["positions"][-1], saved_poses["student"][-1], free),
                                 "final_angle_to_first_deg": angle(orientation(traced["positions"][-1], heading),
                                                                    orientation(saved_poses["student"][-1], heading))}
    reports["p95_ratio"] = reports["methods"]["student"]["p95_ms"] / reports["methods"]["teacher10"]["p95_ms"]
    atomic_json(run / "repeatability.json", reports)
    atomic_json(run / "metrics.json", video_meta)
    np.savez_compressed(run / "rollout.npz", rest=rest, faces=faces, time_s=time, qpos=data["qpos"],
                        **{f"{key}_positions": value for key, value in saved_poses.items()},
                        **{f"{key}_wall_s": value for key, value in wall_clocks.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "capture", "audit"))
    parser.add_argument("--output", type=Path, default=OUTPUT / "evaluation")
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "selected.pt")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    if args.repeats < 3 or args.workers < 1:
        parser.error("At least three replays and one audit worker are required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    state_update(args.output, "evaluation", {"timing": "NeDO와 LiNE의 3회 GPU 속도 계측", "capture": "동일 조건의 전체 궤적 반복 재생",
                                            "audit": "별도 오프라인 IPC와 최종 위치·방향 검사"}[args.phase])
    if args.phase == "audit":
        ipc.set_logger_level(ipc.LoggerLevel.error)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for case in args.cases:
                stage_results(case, args.output / case, pool)
    else:
        for case in args.cases:
            replay(case, args.output, args.checkpoint, args.repeats, args.phase)


if __name__ == "__main__":
    main()
