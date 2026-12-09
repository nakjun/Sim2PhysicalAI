"""Select a compact iteration budget on validation data and grade held-out rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from errno import ENOMEM
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from audit_cloth_pins import committed_guides, grasp_mask
from benchmark_nedo_acceleration import experiment, projection_probe
from build_public_double_folds import OUTPUT as PUBLIC, layer_check
from check_nedo_fold import check, ipc
from evaluate_nedo_endtoend import archive
from nedo_compact import GRASP_TOLERANCE_M, IterativeCloth, OUTPUT, load_optimizer
from run_nedo_hard_tests import SUITE
from run_nedo_robot_four_layer import write_json
from train_nedo_endtoend import Episode, ROOT


VALIDATION = ("r13_g04", "codim-sheet-offset")
CONTACT_VALIDATION = "codim-sheet-cross"
HOLDOUT = ("diagonal_slide", "delayed_twist", "reopen_refold")
PUBLIC_TEST = ("diffcloth-flag-cross", "diffcloth-flag-offset")
SAFETY = ("pose_intersections_frames", "unsafe_accepted_iteration_traces", "unsafe_committed_frame_segments")
GRIP_TOLERANCE_MM = GRASP_TOLERANCE_M * 1000


def make_case(name, entries, handoff_only=False, retry_grasps=False, adaptive_screen=False):
    if name in SUITE:
        original = experiment(name)
        rest, faces = original.rest.numpy(), original.faces.numpy()
        pinned = original.pinned.numpy()
        pin_targets = original.pin_targets.cpu().numpy()
        targets = np.broadcast_to(rest, (len(pin_targets), *rest.shape)).copy()
        targets[:, pinned] = pin_targets
        commits = np.zeros(len(targets), dtype=bool) if handoff_only or adaptive_screen else None
        geometry = {"time_s": np.arange(len(targets)) * original.dt, "grip": original.grip.numpy(),
                    "active_grasp": np.broadcast_to(original.grip.numpy(), targets.shape[:2]),
                    "base": rest[:, 0] <= 0, "spec": SUITE[name]}
        sim = IterativeCloth(rest, faces, targets, pinned, commit_frames=commits,
                            active_grasps=geometry["active_grasp"] if retry_grasps else None)
        return sim, geometry
    entry = entries[name]
    episode = Episode(entry, "cpu")
    raw = archive(ROOT / entry["path"])
    has_phase = "phase" in raw and "phase_names" in raw
    public = has_phase and "grip_ids" in raw and "guide_reference" in raw
    targets = committed_guides(raw) if public else episode.targets.numpy()
    commits = None
    if adaptive_screen:
        commits = np.full(len(targets), public, dtype=bool)
    elif handoff_only:
        commits = (raw["phase_names"][raw["phase"]] == "handoff" if public
                   else np.zeros(len(targets), dtype=bool))
    masks = episode.mask.numpy()
    geometry = {"time_s": raw["time_s"], "spec": {"title": name, "vertices": len(raw["rest"])},
                "grip": raw.get("grip", np.zeros(len(raw["rest"]), dtype=bool)),
                "base": raw["rest"][:, 0] <= 0}
    if has_phase:
        geometry["phase"] = raw["phase"]
        geometry["phase_names"] = raw["phase_names"]
    if "active_grasp" in raw:
        active = np.broadcast_to(raw["active_grasp"].astype(bool), targets.shape[:2])
        if np.any(active & ~masks):
            raise ValueError(f"An active grasp is missing its boundary condition in {name}")
        geometry["active_grasp"] = active
    elif public:
        geometry["active_grasp"] = grasp_mask(raw)
    elif geometry["grip"].any():
        geometry["active_grasp"] = geometry["grip"] & np.broadcast_to(masks, targets.shape[:2])
    if public:
        geometry["guide_reference"] = raw["guide_reference"]
    if "floor_m" in raw:
        geometry["floor_m"] = float(raw["floor_m"])
    settle = (geometry["phase_names"][geometry["phase"]] == "settle" if has_phase else None)
    sim = IterativeCloth(raw["rest"], raw["faces"], targets, masks, commit_frames=commits,
                         active_grasps=geometry.get("active_grasp") if retry_grasps else None, settle_frames=settle)
    return sim, geometry


def timing(sim, methods, repeats, capture, recovery, warmup_frames=None):
    controls = sim.controls
    try:
        if warmup_frames is not None:
            sim.controls = controls[:warmup_frames]
        for network, count, dat in methods.values():
            options = recovery if network is not None and dat else {}
            sim.run(network, count, dat=dat, capture_update=capture, **options)
    finally:
        sim.controls = controls
    measures = {label: [] for label in methods}
    labels = list(methods)
    for repeat in range(repeats):
        offset = repeat % len(labels)
        order = labels[offset:] + labels[:offset]
        if (repeat // len(labels)) % 2:
            order.reverse()
        for label in order:
            network, count, dat = methods[label]
            options = recovery if network is not None and dat else {}
            times, _ = sim.run(network, count, dat=dat, capture_update=capture, **options)
            measures[label].append({"p50_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)),
                                    "total_ms": float(times.sum())})
    return {label: {key: float(np.median([item[key] for item in runs])) for key in runs[0]} | {"runs": runs}
            for label, runs in measures.items()}


def write_trace(sim, geometry, destination, snapshots):
    destination.mkdir(parents=True, exist_ok=True)
    poses, rows = snapshots
    frames, iterations, current, raw, proposed, accepted = zip(*rows)
    pinned = sim.masks[0] if (sim.masks == sim.masks[0]).all() else sim.masks
    np.savez(destination / "fold_trajectory.npz", positions=poses, rest=sim.rest, edges=sim.edges, faces=sim.faces,
             time_s=geometry["time_s"], pinned=pinned, grip=geometry["grip"], base=geometry["base"])
    np.savez_compressed(destination / "fold_dat_trace.npz", frame=np.asarray(frames, dtype=np.int32),
                        iteration=np.asarray(iterations, dtype=np.int16), current=np.stack(current),
                        raw_proposal=np.stack(raw), proposed=np.stack(proposed), accepted=np.stack(accepted))


def audit(folder, *, reuse=False):
    ipc.set_logger_level(ipc.LoggerLevel.error)
    report = folder / "fold_ccd_summary.json"
    inputs = (folder / "fold_trajectory.npz", folder / "fold_dat_trace.npz")
    if not reuse or not report.is_file() or report.stat().st_mtime_ns < max(x.stat().st_mtime_ns for x in inputs):
        check(folder, label_candidates=False)
    item = json.loads(report.read_text(encoding="utf-8"))
    return {key: len(item[key]) for key in SAFETY} | {
        "unsafe_frame_indices": item["unsafe_committed_frame_segments"],
        "unsafe_raw": len(item["unsafe_raw_proposal_traces"]),
        "unsafe_pre_dat": len(item["unsafe_scale_limited_proposal_traces"]),
        "dat_truncated_trials_over_0_01_mm": item["dat_truncated_trials_over_0_01_mm"],
    }


def startup_quality(sim, positions, teacher, dt, seconds=.3334):
    n = min(len(positions), int(seconds / dt) + 1)
    p, y = positions[:n], teacher[:n]
    free = ~sim.masks[:n]
    edge_a, edge_b = sim.edges.T
    edge_len = np.linalg.norm(p[:, edge_a] - p[:, edge_b], axis=-1)
    rest_len = np.linalg.norm(sim.rest[edge_a] - sim.rest[edge_b], axis=-1)
    accel = np.linalg.norm(np.diff(p, n=2, axis=0), axis=-1)[free[2:]] / dt**2
    moves = np.linalg.norm(np.diff(p, axis=0), axis=-1)[free[1:]] * 1000
    diff = np.linalg.norm(p - y, axis=-1)[free] * 1000
    return {"free_rmse_mm": float(np.sqrt(np.mean(diff**2))), "edge_peak_ratio": float((edge_len / rest_len).max()),
            "edge_extension_p99_mm": float(np.quantile((edge_len - rest_len) * 1000, .99)),
            "free_peak_step_mm": float(moves.max()), "free_acceleration_p99_m_s2": float(np.quantile(accel, .99)),
            "free_peak_acceleration_m_s2": float(accel.max())}


def rollout_quality(sim, geometry, poses, reference):
    delta = np.linalg.norm(poses - reference, axis=-1)
    free_rmse = np.array([np.square(row[~mask]).mean()**.5 for row, mask in zip(delta, sim.masks)]) * 1000
    pin_error = np.linalg.norm(poses[-1, sim.masks[-1]] - sim.targets[-1, sim.masks[-1]], axis=-1)
    metrics = {"shape_rmse_p95_mm": float(np.quantile(free_rmse, .95)),
               "shape_rmse_final_mm": float(free_rmse[-1]), "final_pin_error_mm": float(pin_error.max(initial=0) * 1000)}
    if "active_grasp" in geometry:
        grasp = geometry["active_grasp"]
        active_errors = np.linalg.norm(poses - sim.targets, axis=2) * 1000
        errors = active_errors[grasp]
        metrics["active_grip_error_peak_mm"] = float(errors.max(initial=0))
        metrics["active_grip_error_p95_mm"] = float(np.quantile(errors, .95)) if len(errors) else 0.0
        misses = np.flatnonzero(np.any((active_errors > GRIP_TOLERANCE_MM) & grasp, axis=1))
        metrics["active_grip_frames_over_tolerance"] = misses.tolist()
    if "guide_reference" in geometry:
        metrics["final_stack"] = layer_check(sim.rest, sim.faces, geometry["guide_reference"][-1], poses[-1], True)
    dt = float(geometry["time_s"][1] - geometry["time_s"][0])
    metrics["startup"] = {label: startup_quality(sim, poses, reference, dt, seconds)
                          for label, seconds in (("first_333_ms", .3334), ("first_833_ms", .8334))}
    return metrics


def record_case(name, entries, methods, destination, repeats, capture, recovery, handoff_only=False):
    use_grasps = recovery["grip_retries"] > 0 or recovery["local_recovery"]
    sim, geometry = make_case(name, entries, handoff_only, retry_grasps=use_grasps,
                              adaptive_screen=recovery["adaptive_screen"])
    destination.mkdir(parents=True, exist_ok=True)
    timers = timing(sim, methods, repeats, capture, recovery)
    write_json(destination / "timing.json", timers)
    print(name, "timed p95 ms", {label: round(row["p95_ms"], 3) for label, row in timers.items()}, flush=True)
    results = {}
    reference = None
    path_by_label = {label: destination / label for label in methods}
    for label, (network, count, dat) in methods.items():
        options = recovery if network is not None and dat else {}
        guarded = options.get("guard_commit", False)
        _, trace = sim.run(network, count, dat=dat, trace=True, capture_update=capture, **options)
        poses = trace[0]
        if not np.isfinite(poses).all():
            raise RuntimeError(f"{name} / {label} produced nonfinite poses")
        if label == "teacher10":
            reference = poses
        write_trace(sim, geometry, path_by_label[label], trace)
        metrics = {"iterations": count, "dat": dat, "guarded_commit": guarded, "timing": timers[label],
                   "recovery": sim.recovery,
                   "guarded_frames": int(sim.commit_frames[1:].sum()) if guarded else 0,
                   "p95_ratio": timers[label]["p95_ms"] / timers["teacher10"]["p95_ms"]}
        results[label] = metrics | rollout_quality(sim, geometry, poses, reference)
        del trace, poses
    write_json(destination / "rollout_metrics.json", results)
    return geometry, path_by_label, results


def grade_case(name, geometry, paths, results, audits):
    for label, record in zip(paths, audits):
        results[label]["ccd"] = record
        if "phase_names" in geometry:
            kinds = geometry["phase_names"][geometry["phase"][record["unsafe_frame_indices"]]]
            names, counts = np.unique(kinds, return_counts=True)
            record["unsafe_frame_phases"] = dict(zip(names.tolist(), counts.tolist()))
    equality = None
    if name in SUITE:
        equality = projection_probe(experiment(name), paths["teacher10"])
    teacher = results["teacher10"]
    teacher_ok = not any(teacher["ccd"][k] for k in SAFETY)
    for label, item in results.items():
        safe = not any(item["ccd"][k] for k in SAFETY)
        pin_ok = (item["final_pin_error_mm"] <= GRIP_TOLERANCE_MM
                  and item.get("active_grip_error_peak_mm", 0)
                  <= teacher.get("active_grip_error_peak_mm", 0) + GRIP_TOLERANCE_MM)
        layers_ok = item.get("final_stack", {}).get("match_ratio", 1) >= .86
        proposal_ok = (equality is None or (item["dat"] and
                       equality["recorded_teacher_safe_on_hazardous"] == equality["shared_dat_safe_on_hazardous"]
                       and equality["new_crossings_on_safe"] == 0))
        item["passes"] = bool(teacher_ok and safe and pin_ok and layers_ok and proposal_ok and item["p95_ratio"] <= .80)
        print(name, label, "p95", round(item["timing"]["p95_ms"], 3), "ratio", round(item["p95_ratio"], 3),
              "pose/iteration/sweep", *(item["ccd"][key] for key in SAFETY), "pin mm", item["final_pin_error_mm"],
              "peak grasp mm", item.get("active_grip_error_peak_mm"),
              "shape p95 mm", round(item["shape_rmse_p95_mm"], 2), "passes", item["passes"], flush=True)
    output = {"spec": geometry["spec"], "teacher_valid": teacher_ok, "common_proposal_replay": equality, "methods": results}
    write_json(paths["teacher10"].parent / "evaluation.json", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation", "test", "public"))
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "width48" / "student.pt")
    parser.add_argument("--output", type=Path, default=OUTPUT / "benchmark48")
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--iterations", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eager-update", action="store_true")
    parser.add_argument("--guard-commit", action="store_true", help="Audit the candidate's full frame move with native DAT")
    parser.add_argument("--handoff-only", action="store_true", help="Use the frame commit guard during fixture handoffs")
    parser.add_argument("--screened-commit", action="store_true", help="Use CCD to check before truncating a frame move")
    parser.add_argument("--adaptive-screen", action="store_true", help="Screen DAT-flagged moves across dynamic folds")
    parser.add_argument("--grip-retries", type=int, default=0, help="Extra native iterations if the real grip misses its command")
    parser.add_argument("--local-recovery", action="store_true", help="CCD-checked recovery of blocked attachments")
    parser.add_argument("--reuse-static-validation", type=Path,
                        help="Reuse identical unguarded validation runs for cases without handoffs")
    parser.add_argument("--without-dat-ablation", action="store_true")
    parser.add_argument("--extra-fold-validation", action="store_true", help="Add the other Codim fold axis to validation")
    parser.add_argument("--alternate-checkpoint", type=Path, help="Compare a second candidate on validation cases")
    args = parser.parse_args()
    if min(*(args.iterations or []), args.repeats, args.workers) < 1:
        parser.error("Iteration, repeat, and worker counts must be positive")
    if args.handoff_only and not args.guard_commit:
        parser.error("--handoff-only requires --guard-commit")
    if args.screened_commit and not (args.guard_commit and (args.handoff_only or args.adaptive_screen)):
        parser.error("Screened commits require a handoff or adaptive schedule")
    if args.adaptive_screen and (not args.screened_commit or args.handoff_only):
        parser.error("Adaptive screening is an alternative to handoff-only screening")
    if args.grip_retries < 0:
        parser.error("Grasp retries must be nonnegative")
    if args.reuse_static_validation and (args.phase != "validation" or not (args.handoff_only or args.adaptive_screen)):
        parser.error("Static validation reuse requires a dynamic-fold commit schedule")
    if (args.extra_fold_validation or args.alternate_checkpoint is not None) and args.phase != "validation":
        parser.error("Additional validation cases and candidates are reserved for validation")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model = load_optimizer(args.checkpoint)
    if args.iterations is None:
        args.iterations = [model.physical_iterations] if model.physical_iterations is not None else [4, 6, 8]
    methods = {"teacher10": (None, 10, True)}
    candidates = {}
    if args.phase == "validation":
        cases = VALIDATION + ((CONTACT_VALIDATION,) if args.extra_fold_validation else ())
        methods.update({f"compact{k}": (model, k, True) for k in args.iterations})
        candidates.update({f"compact{k}": str(args.checkpoint) for k in args.iterations})
        if args.alternate_checkpoint is not None:
            alternate = load_optimizer(args.alternate_checkpoint)
            methods.update({f"alternate{k}": (alternate, k, True) for k in args.iterations})
            candidates.update({f"alternate{k}": str(args.alternate_checkpoint) for k in args.iterations})
    else:
        cases = HOLDOUT if args.phase == "test" else PUBLIC_TEST
        select = json.loads((args.output / "validation.json").read_text(encoding="utf-8"))
        if Path(select.get("selected_checkpoint", select["checkpoint"])).resolve() != args.checkpoint.resolve():
            raise ValueError("Use the same checkpoint for validation and held-out assessment")
        if (select.get("guarded_commit", False) != args.guard_commit
                or select.get("handoff_only", False) != args.handoff_only
                or select.get("screened_commit", False) != args.screened_commit
                or select.get("adaptive_screen", False) != args.adaptive_screen
                or select.get("grip_retries", 0) != args.grip_retries
                or select.get("local_recovery", False) != args.local_recovery):
            raise ValueError("Keep the validation contact policy for held-out assessment")
        winner = select["selected_method"]
        count = select["cases"][VALIDATION[0]]["methods"][winner]["iterations"]
        methods[winner] = (model, count, True)
        if args.without_dat_ablation:
            methods["compact_without_dat"] = (model, count, False)
    entries = json.loads(args.dataset.read_text(encoding="utf-8"))["episodes"]
    entries = {row["name"]: row for row in entries if row.get("eligible")}
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(args.checkpoint), "neural_cuda_graph": not args.eager_update,
               "guarded_commit": args.guard_commit, "handoff_only": args.handoff_only,
               "screened_commit": args.screened_commit, "grip_retries": args.grip_retries,
               "adaptive_screen": args.adaptive_screen,
               "local_recovery": args.local_recovery,
               "parameters": sum(p.numel() for p in model.parameters()), "cases": {}}
    recovery = {"guard_commit": args.guard_commit, "screened_commit": args.screened_commit,
                "grip_retries": args.grip_retries, "local_recovery": args.local_recovery,
                "adaptive_screen": args.adaptive_screen}
    reused = {}
    if args.reuse_static_validation:
        prior = json.loads(args.reuse_static_validation.read_text(encoding="utf-8"))
        prior_static_guard = (prior.get("guarded_commit", False)
                              and not (prior.get("handoff_only", False) or prior.get("adaptive_screen", False)))
        if (Path(prior["checkpoint"]).resolve() != args.checkpoint.resolve() or prior_static_guard
                or prior.get("grip_retries", 0) != args.grip_retries
                or prior.get("local_recovery", False) != args.local_recovery
                or prior["neural_cuda_graph"] != summary["neural_cuda_graph"]):
            raise ValueError("Validation reuse requires the same checkpoint and matching runtime")
        reused = prior["cases"]
        summary["static_validation_reference"] = str(args.reuse_static_validation)
    pending = {}
    for index, case in enumerate(cases):
        use = {key: value for key, value in methods.items() if key != "compact_without_dat" or index == 0}
        if case in reused and "source_asset" not in entries[case] and set(use) <= reused[case]["methods"].keys():
            summary["cases"][case] = reused[case] | {"reused_static_case": True}
            print(case, "identical static validation reused", flush=True)
            continue
        pending[case] = record_case(case, entries, use, args.output / args.phase / case, args.repeats,
                                    not args.eager_update, recovery, args.handoff_only)
    # Start offline CCD after all timing runs so CPU audit work cannot skew latency.
    def grade(audit_results):
        for case, (geometry, paths, results) in pending.items():
            records = [next(audit_results) for _ in paths]
            summary["cases"][case] = grade_case(case, geometry, paths, results, records)
            write_json(args.output / (args.phase + ".json"), summary)

    folders = [folder for _, paths, _ in pending.values() for folder in paths.values()]
    if args.workers == 1 or not folders:
        grade(map(audit, folders))
    else:
        from multiprocessing import get_context

        try:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
                grade(pool.map(audit, folders))
        except (MemoryError, OSError) as error:
            if isinstance(error, OSError) and error.errno != ENOMEM:
                raise
            print("Parallel CCD exhausted memory; continuing serially from the saved traces", flush=True)
            grade(map(partial(audit, reuse=True), folders))
    if args.phase == "validation":
        def score(label):
            rows = [v["methods"][label] for v in summary["cases"].values()]
            collisions = sum(sum(row["ccd"][k] for k in SAFETY) for row in rows)
            peak_grip = max(row.get("active_grip_error_peak_mm", 0) for row in rows)
            shape = sum(row["shape_rmse_p95_mm"] for row in rows)
            if args.extra_fold_validation:
                raw = sum(row["ccd"]["unsafe_pre_dat"] / row["iterations"] for row in rows)
                return (-sum(row["passes"] for row in rows), collisions, peak_grip, raw, shape)
            return (-sum(row["passes"] for row in rows), collisions, shape)

        winner = min(candidates, key=score)
        summary["candidate_checkpoints"] = candidates
        summary["selected_checkpoint"] = candidates[winner]
    summary["selected_method"] = winner
    summary["passes_all"] = all(row["methods"][winner]["passes"] for row in summary["cases"].values())
    write_json(args.output / (args.phase + ".json"), summary)


if __name__ == "__main__":
    main()
