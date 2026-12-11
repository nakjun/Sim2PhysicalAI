"""Measure and audit the mixed-data Student on the fixed cloth and Panda tasks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_nedo_compact import HOLDOUT, PUBLIC_TEST, make_case
from benchmark_nedo_robot_compact import audit_solver_updates, robot_jitter, shared_controls, summaries
from benchmark_nedo_speed_jitter import PIN_MARGIN_S, evaluation_windows, motion_metrics, stable_free_area
from build_public_double_folds import layer_check
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import archive, rollout
from evaluate_public_cloth import model_from
from nedo_compact import FiveUpdateCloth, IterativeCloth, LEARNED_REFINEMENTS, load_optimizer
from robot_cloth_contact import audit_robot_contact, load_colliders, refine_robot_controls
from run_nedo_fold import WEIGHTS
from run_nedo_robot_demo import CLOTH_Z, support_clearance
from run_nedo_robot_dangle import SCENE as DANGLE, dangle_motion_metrics
from run_nedo_robot_four_layer import OUTPUT as SQUARE, audit_reference, stack_summary, write_json
from run_nedo_robot_skirt import SCENE as SKIRT
from run_nedo_robot_tshirt import SCENE as TSHIRT
from run_nedo_robot_tshirt_lift import CASE as TSHIRT_LIFT_CASE, SCENE as TSHIRT_LIFT
from train_nedo_mixed import MIXED, RUN
from train_nedo_startup import capture_rollout
from train_public_cloth import DESTINATION


ROBOTS = {"robot-square": SQUARE, "robot-tshirt": TSHIRT, "robot-skirt": SKIRT, "robot-dangle": DANGLE}
DEFAULT_CASES = HOLDOUT + PUBLIC_TEST + tuple(name for name in ROBOTS if name != "robot-dangle")
ROBOTS[TSHIRT_LIFT_CASE] = TSHIRT_LIFT
CASES = DEFAULT_CASES + ("robot-dangle", TSHIRT_LIFT_CASE)
DEFAULT_ROBOT_COLLIDERS = SQUARE.parent / "colliders"


def body_motion(geometry):
    if "body_positions" in geometry:
        return geometry["body_positions"], geometry["body_faces"]
    return None


def setup(name, entries, robot_colliders=None, refined_robot_contact=False):
    if name not in ROBOTS:
        sim, geometry = make_case(name, entries)
        return sim, geometry, {}
    if name == TSHIRT_LIFT_CASE and not refined_robot_contact:
        raise ValueError("The tabletop pickup requires robot and worktop surface contacts")
    scene = ROBOTS[name]
    ref, robot, _, targets, masks, active = shared_controls(scene, 4)
    geometry = {"time_s": ref["time_s"], "active_grasp": active, "qpos": robot["qpos"], "grip_ids": ref["grip_ids"]}
    guide_report = {}
    if robot_colliders is not None:
        path = robot_colliders / f"{name}.npz"
        geometry.update(load_colliders(path, geometry["time_s"], geometry["qpos"]))
        if refined_robot_contact:
            sites = ref["top_grip"] if name == "robot-skirt" else None
            masks, geometry["active_grasp"], guide_report = refine_robot_controls(
                targets, masks, active, geometry, grasp_sites=sites)
    sim = IterativeCloth(ref["rest"], ref["faces"], targets, masks, body_motion=body_motion(geometry),
                         body_surface_contacts=refined_robot_contact)
    fixture = json.loads((scene / "robot_metrics.json").read_text(encoding="utf-8"))
    scenery = {"fixture": fixture}
    if robot_colliders is not None:
        scenery["robot_contact"] = {"colliders_sha256": sha256(path.read_bytes()).hexdigest(),
                                    "shapes": len(geometry["body_parts"]),
                                    "vertices": geometry["body_positions"].shape[1],
                                    "surface_samples": refined_robot_contact} | guide_report
    if name in ("robot-skirt", "robot-dangle", TSHIRT_LIFT_CASE):
        scenery["lift"] = json.loads((scene / "source_metrics.json").read_text(encoding="utf-8"))
        if name == "robot-dangle":
            scenery["dangle"] = True
        if name == TSHIRT_LIFT_CASE:
            scenery["neck_lift"] = True
    else:
        geometry["floor_m"] = float(fixture["support_height_m"] - CLOTH_Z)
        if name == "robot-tshirt":
            geometry["guide_reference"] = ref["positions"]
            scenery["garment"] = True
    return sim, geometry, scenery


def timing_case(name, output, entries, models, repeats, *, five=False, robot_colliders=None,
                refined_robot_contact=False):
    sim, geometry, scenery = setup(name, entries, robot_colliders, refined_robot_contact)
    time = geometry["time_s"]
    warmup = min(90, len(time) - 1)
    data = {"rest": sim.rest, "edges": sim.edges, "faces": sim.faces, "time_s": time,
            "positions": sim.rest[None]}
    options = {"robot": False, "device": "cuda", "floor": geometry.get("floor_m", -10.), "cuda_graph": True}
    solvers = {"teacher10": (sim, None, 10)}
    if five:
        for key, model in models.items():
            student = FiveUpdateCloth(sim.rest, sim.faces, sim.targets, sim.masks, model,
                                      body_motion=body_motion(geometry), body_surface_contacts=refined_robot_contact,
                                      body_parts=geometry.get("body_parts"))
            solvers[key] = (student, model, LEARNED_REFINEMENTS)

    def run(key, stop=None, *, capture=False):
        if key not in solvers:
            end = len(time) if stop is None else stop + 1
            poses, latency = rollout(models[key], data | {"time_s": time[:end]}, sim.masks[:end], sim.targets[:end],
                                     **options, collect_positions=capture)
            return poses if capture else latency
        scene, network, updates = solvers[key]
        controls = scene.controls
        try:
            if stop is not None:
                scene.controls = controls[:stop]
            if capture:
                return capture_rollout(scene, network, updates, capture_update=True)
            latency, _ = scene.run(network, updates, capture_update=True)
            return latency
        finally:
            scene.controls = controls

    order = ["teacher10", *models]
    samples = {key: [] for key in order}
    for key in order:
        run(key, warmup)
    for repeat in range(repeats):
        for index in range(len(order)):
            key = order[(index + repeat) % len(order)]
            samples[key].append(run(key))
    poses = {key: run(key, capture=True) for key in order}
    report = {"vertices": len(sim.rest), "physics_steps": len(time) - 1, "duration_s": float(time[-1]),
              "scene": name, "warmup_steps": warmup, "methods": {},
              "mesh_sha256": sha256(sim.rest.tobytes() + sim.faces.tobytes()).hexdigest(),
              "control_sha256": sha256(sim.targets.tobytes() + sim.masks.tobytes()).hexdigest()} | scenery
    arrays = {**geometry, "rest": sim.rest, "faces": sim.faces, "edges": sim.edges,
              "targets": sim.targets, "masks": sim.masks}
    arrays.pop("spec", None)
    for key, track in poses.items():
        if not np.isfinite(track).all():
            raise RuntimeError(f"{name}: {key} diverged")
        timing, wall = summaries(np.asarray(samples[key]), time, {})
        report["methods"][key] = {"timing": timing}
        arrays[key + "_positions"] = track
        arrays[key + "_wall_s"] = wall
    if "spec" in geometry:
        report["motion_end_s"] = geometry["spec"].get("duration_s")
    ours_end = arrays["student_wall_s"][-1]
    frame = np.searchsorted(arrays["teacher10_wall_s"], ours_end, side="right") - 1
    report["teacher_simulated_s_at_student_finish"] = float(time[frame])
    path = output / name
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "rollout.npz", **arrays)
    write_json(path / "timing.json", report)
    print(name, {key: round(method["timing"]["p95_ms"], 3) for key, method in report["methods"].items()}, flush=True)


def grade_case(name, output, student=None, *, compare_audit_replay=False, capture_report="timing.json"):
    path = output / name
    report = json.loads((path / capture_report).read_text(encoding="utf-8"))
    data = archive(path / "rollout.npz")
    rest, faces, edges, time, masks = (data[key] for key in ("rest", "faces", "edges", "time_s", "masks"))
    iteration_audit = None
    if student is not None:
        if compare_audit_replay and "student_ordinary_positions" not in data and (path / "metrics.json").is_file():
            previous = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
            if "refinement_ccd" in previous["methods"]["student"]:
                raise ValueError(f"{name}: capture the ordinary replay again before comparing it with the trace")
        ordinary = data.get("student_ordinary_positions", data["student_positions"])
        sim = FiveUpdateCloth(rest, faces, data["targets"], masks, student, body_motion=body_motion(data),
                              body_surface_contacts=report.get("robot_contact", {}).get("surface_samples", False),
                              body_parts=data.get("body_parts"))
        _, (positions, trace) = sim.run(trace=True, capture_update=True)
        per_frame = np.asarray([(frame, phase) for frame, phase, *_ in trace])
        expected = np.tile(np.arange(-1, LEARNED_REFINEMENTS), len(time) - 1)
        if not np.array_equal(per_frame[:, 1], expected) or not np.array_equal(
                per_frame[:, 0], np.repeat(np.arange(1, len(time)), LEARNED_REFINEMENTS + 1)):
            raise RuntimeError("The committed trace must have exactly five updates per physical step")
        initial = [row for row in trace if row[1] == -1]
        learned = [row for row in trace if row[1] >= 0]
        iteration_audit = {"initialization": audit_solver_updates(initial, rest, faces, edges),
                           "updates": audit_solver_updates(learned, rest, faces, edges),
                           "replay_max_delta_mm": float(1000 * np.linalg.norm(
                               positions - ordinary, axis=-1).max())}
        if compare_audit_replay:
            data["student_ordinary_positions"] = ordinary
            iteration_audit["ordinary_replay_ccd"] = audit_reference(ordinary, rest, faces, edges)
            if "body_positions" in data:
                iteration_audit["ordinary_replay_robot_ccd"] = audit_robot_contact(ordinary, faces, edges, data, masks)
                if name == TSHIRT_LIFT_CASE:
                    iteration_audit["ordinary_replay_worktop_ccd"] = audit_robot_contact(ordinary, faces, edges, data, masks, worktop=True)
            iteration_audit["ordinary_to_traced_final_rmse_mm"] = float(1000 * np.sqrt(np.square(
                ordinary[-1, ~masks[-1]] - positions[-1, ~masks[-1]]).sum(axis=-1).mean()))
        data["student_positions"] = positions
        pending = path / "rollout.tmp.npz"
        np.savez_compressed(pending, **data)
        pending.replace(path / "rollout.npz")
    poses = {key: data[key + "_positions"] for key in report["methods"]}
    if name in ROBOTS:
        report["jitter"] = robot_jitter(rest, faces, time, masks, poses, lift=report.get("lift"))
    else:
        geometry = data | {"spec": {"duration_s": report["motion_end_s"]}}
        bounds, windows = evaluation_windows(geometry)
        hz = 1 / (time[1] - time[0])
        weights = stable_free_area(rest, faces, masks, round(PIN_MARGIN_S * hz))
        report["jitter"] = {"windows_s": bounds, "methods": {key: motion_metrics(x, windows, weights, hz)
                                                              for key, x in poses.items()}}
    free = ~masks
    active = data["active_grasp"]
    teacher = poses["teacher10"]
    model_info = json.loads((output / "setup.json").read_text(encoding="utf-8"))["methods"]
    for key, track in poses.items():
        row = report["methods"][key]
        row.update(model_info[key])
        err = np.square(track - teacher).sum(axis=-1)
        row["free_rollout_rmse_mm"] = float(1000 * np.sqrt(err[free].mean()))
        row["free_final_rmse_mm"] = float(1000 * np.sqrt(err[-1, free[-1]].mean()))
        row["peak_grasp_error_mm"] = float(1000 * np.linalg.norm((track - data["targets"])[active], axis=-1).max(initial=0))
        row["ccd"] = audit_reference(track, rest, faces, edges)
        if "body_positions" in data:
            row["robot_contact_ccd"] = audit_robot_contact(track, faces, edges, data, masks)
            row["meets_robot_collision_goal"] = not (row["robot_contact_ccd"]["penetrating_frames"]
                                                     or row["robot_contact_ccd"]["unsafe_frame_paths"])
            print(f"{name} {key}: {len(row['robot_contact_ccd']['penetrating_frames'])} robot penetration poses",
                  flush=True)
        if "guide_reference" in data:
            row["final_stack"] = layer_check(rest, faces, data["guide_reference"][-1], track[-1], True)
        elif name == "robot-square":
            row["final_stack"] = stack_summary(track[-1], faces, False)
        if name in ("robot-square", "robot-tshirt"):
            row["table_clearance"] = support_clearance({"positions": track}, report["fixture"])
        if name == "robot-skirt":
            hem = rest[:, 1] <= np.quantile(rest[:, 1], .10)
            first = np.searchsorted(time, report["lift"]["lift_start_s"])
            row["hem_median_lift_mm"] = float(1000 * np.median(track[-1, hem, 1] - track[first, hem, 1]))
        if name == "robot-dangle":
            row.update(dangle_motion_metrics(track, rest, time, data["grip_ids"], report["lift"]["hold_start_s"]))
        if name == TSHIRT_LIFT_CASE:
            row["worktop_ccd"] = audit_robot_contact(track, faces, edges, data, masks, worktop=True)
            row["table_clearance"] = support_clearance({"positions": track}, report["fixture"])
            grasp_frame = np.searchsorted(time, report["lift"]["grasp_start_s"])
            pull_frame = np.searchsorted(time, report["lift"]["pull_start_s"])
            site = int(data["grip_ids"][0])
            grip = track[:, site]
            row["grasp_engagement_gap_mm"] = float(1000 * np.linalg.norm(grip[max(0, grasp_frame - 1)] - data["targets"][grasp_frame, site]))
            row["grip_lift_mm"] = float(1000 * (grip[-1, 1] - grip[grasp_frame, 1]))
            row["grip_pull_mm"] = float(1000 * np.linalg.norm(grip[-1, [0, 2]] - grip[pull_frame, [0, 2]]))
            row["center_lift_mm"] = float(1000 * (track[-1, :, 1] - track[0, :, 1]).mean())
    student, teacher = report["methods"]["student"], report["methods"]["teacher10"]
    if "timing" in student and "timing" in teacher:
        ratio = student["timing"]["p95_ms"] / teacher["timing"]["p95_ms"]
        student["p95_ratio_to_nedo"] = ratio
        student["meets_p95_goal"] = ratio <= .80
    student["meets_self_collision_goal"] = not (student["ccd"]["pose_intersections_frames"]
                                                or student["ccd"]["unsafe_committed_frame_segments"])
    if iteration_audit is not None:
        student["refinement_ccd"] = iteration_audit
        student["meets_self_collision_goal"] &= not (
            iteration_audit["initialization"]["unsafe_accepted_paths"] or
            iteration_audit["updates"]["unsafe_accepted_paths"])
        if compare_audit_replay:
            saved = iteration_audit["ordinary_replay_ccd"]
            student["meets_self_collision_goal"] &= not (saved["pose_intersections_frames"] or saved["unsafe_committed_frame_segments"])
            if "ordinary_replay_robot_ccd" in iteration_audit:
                saved_robot = iteration_audit["ordinary_replay_robot_ccd"]
                student["meets_robot_collision_goal"] &= not (saved_robot["penetrating_frames"] or saved_robot["unsafe_frame_paths"])
    write_json(path / "metrics.json", report)
    print(name, {key: (len(row["ccd"]["pose_intersections_frames"]),
                       len(row["ccd"]["unsafe_committed_frame_segments"]))
                 for key, row in report["methods"].items()}, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "audit"))
    parser.add_argument("--dataset", type=Path, default=MIXED / "dataset.json")
    parser.add_argument("--output", type=Path, default=RUN / "evaluation")
    parser.add_argument("--before", type=Path, default=DESTINATION / "student.pt")
    parser.add_argument("--skip-before", action="store_true", help="Compare NeDO with the selected checkpoint only")
    parser.add_argument("--checkpoint", type=Path, default=RUN / "student.pt")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=DEFAULT_CASES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--five", action="store_true", help="Use five-update checkpoints without DAT")
    parser.add_argument("--compare-audit-replay", action="store_true",
                        help="Audit the ordinary capture separately from the five-update instrumented replay")
    parser.add_argument("--robot-colliders", type=Path, help="Directory of exported Panda collider motion for timing")
    contact = parser.add_mutually_exclusive_group()
    contact.add_argument("--refined-robot-contact", action="store_true",
                         help="Use edge and face contact and revise conflicting robot guides (default for robot five-update timing)")
    contact.add_argument("--vertex-robot-contact", action="store_true",
                         help="Replay the prior robot comparison with vertex contact and original guides")
    contact.add_argument("--no-robot-contact", action="store_true",
                         help="Replay the former gripper-only reference without Panda collision shapes")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.compare_audit_replay and (args.phase != "audit" or not args.five):
        parser.error("--compare-audit-replay requires five-update audit")
    if args.robot_colliders is not None and (not args.five or args.phase != "timing"):
        parser.error("--robot-colliders requires five-update timing; audit uses the captured colliders")
    if (args.refined_robot_contact or args.vertex_robot_contact or args.no_robot_contact) and (
        not args.five or args.phase != "timing"
    ):
        parser.error("Robot contact options require five-update timing; audit uses the captured configuration")
    if args.no_robot_contact and args.robot_colliders is not None:
        parser.error("--no-robot-contact cannot be combined with --robot-colliders")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.phase == "audit":
        ipc.set_logger_level(ipc.LoggerLevel.error)
        student = load_optimizer(args.checkpoint) if args.five else None
        if student is not None:
            recorded = json.loads((args.output / "setup.json").read_text(encoding="utf-8"))["methods"]["student"]
            if recorded["checkpoint_sha256"] != sha256(args.checkpoint.read_bytes()).hexdigest():
                raise ValueError("The audit checkpoint differs from the measured checkpoint")
        for name in args.cases:
            grade_case(name, args.output, student, compare_audit_replay=args.compare_audit_replay)
        return
    manifest = json.loads(args.dataset.read_text(encoding="utf-8"))
    entries = {row["name"]: row for row in manifest["episodes"]
               if row["eligible"] and row["split"] == "test_public_fold"}
    args.output.mkdir(parents=True, exist_ok=True)
    loader = load_optimizer if args.five else model_from
    teacher = sum(p.numel() for p in torch.load(WEIGHTS, map_location="cpu", weights_only=True)["network"].values())
    student_weights = {"student": args.checkpoint} if args.skip_before else {"previous": args.before, "student": args.checkpoint}
    models = {key: loader(path) for key, path in student_weights.items()}
    weights = {"teacher10": WEIGHTS} | student_weights
    counts = {"teacher10": teacher} | {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    robot_colliders = args.robot_colliders
    if robot_colliders is None and args.five and not args.no_robot_contact and any(name in ROBOTS for name in args.cases):
        robot_colliders = DEFAULT_ROBOT_COLLIDERS
    refined_robot_contact = robot_colliders is not None and not args.vertex_robot_contact
    methods = {key: {"parameters": counts[key], "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
                     "passes": 10 if key == "teacher10" else LEARNED_REFINEMENTS if args.five else 1,
                     "dat": key == "teacher10"}
               for key, path in weights.items()}
    if args.five:
        for key, model in models.items():
            methods[key]["robot_contact_response"] = model.robot_contact_response
    write_json(args.output / "setup.json", {"gpu": torch.cuda.get_device_name(), "pytorch": str(torch.__version__),
                                           "repeats": args.repeats, "methods": methods, "cuda_graph": True,
                                           "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest()})
    for name in args.cases:
        timing_case(name, args.output, entries, models, args.repeats, five=args.five,
                    robot_colliders=robot_colliders, refined_robot_contact=refined_robot_contact)


if __name__ == "__main__":
    main()
