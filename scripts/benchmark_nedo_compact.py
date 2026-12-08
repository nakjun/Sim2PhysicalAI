"""Select a compact iteration budget on validation data and grade held-out rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from audit_cloth_pins import committed_guides, grasp_mask
from benchmark_nedo_acceleration import experiment, projection_probe
from build_public_double_folds import OUTPUT as PUBLIC, layer_check
from check_nedo_fold import check, ipc
from evaluate_nedo_endtoend import archive
from nedo_compact import IterativeCloth, OUTPUT, load_optimizer
from run_nedo_hard_tests import SUITE
from run_nedo_robot_four_layer import write_json
from train_nedo_endtoend import Episode, ROOT


VALIDATION = ("r13_g04", "codim-sheet-offset")
HOLDOUT = ("diagonal_slide", "delayed_twist", "reopen_refold")
PUBLIC_TEST = ("diffcloth-flag-cross", "diffcloth-flag-offset")
SAFETY = ("pose_intersections_frames", "unsafe_accepted_iteration_traces", "unsafe_committed_frame_segments")


def make_case(name, entries, handoff_only=False):
    if name in SUITE:
        original = experiment(name)
        rest, faces = original.rest.numpy(), original.faces.numpy()
        pinned = original.pinned.numpy()
        pin_targets = original.pin_targets.cpu().numpy()
        targets = np.broadcast_to(rest, (len(pin_targets), *rest.shape)).copy()
        targets[:, pinned] = pin_targets
        commits = np.zeros(len(targets), dtype=bool) if handoff_only else None
        sim = IterativeCloth(rest, faces, targets, pinned, commit_frames=commits)
        geometry = {"time_s": np.arange(len(targets)) * original.dt, "grip": original.grip.numpy(),
                    "active_grasp": np.broadcast_to(original.grip.numpy(), targets.shape[:2]),
                    "base": rest[:, 0] <= 0, "spec": SUITE[name]}
        return sim, geometry, original
    entry = entries[name]
    episode = Episode(entry, "cpu")
    raw = archive(ROOT / entry["path"])
    public = "phase" in raw and "grip_ids" in raw
    targets = committed_guides(raw) if public else episode.targets.numpy()
    commits = None
    if handoff_only:
        commits = (raw["phase_names"][raw["phase"]] == "handoff" if public
                   else np.zeros(len(targets), dtype=bool))
    sim = IterativeCloth(raw["rest"], raw["faces"], targets, episode.mask.numpy(), commit_frames=commits)
    geometry = {"time_s": raw["time_s"], "spec": {"title": name, "vertices": len(raw["rest"])},
                "grip": raw.get("grip", np.zeros(len(raw["rest"]), dtype=bool)),
                "base": raw["rest"][:, 0] <= 0}
    if public:
        geometry["guide_reference"] = raw["guide_reference"]
        geometry["phase"] = raw["phase"]
        geometry["phase_names"] = raw["phase_names"]
        geometry["active_grasp"] = grasp_mask(raw)
    return sim, geometry, None


def timing(sim, methods, repeats, capture, guard=False):
    for network, count, dat in methods.values():
        sim.run(network, count, dat=dat, capture_update=capture, guard_commit=guard and network is not None and dat)
    measures = {label: [] for label in methods}
    labels = list(methods)
    for repeat in range(repeats):
        order = labels if repeat % 2 == 0 else labels[::-1]
        for label in order:
            network, count, dat = methods[label]
            times, _ = sim.run(network, count, dat=dat, capture_update=capture,
                               guard_commit=guard and network is not None and dat)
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
    np.savez(destination / "fold_dat_trace.npz", frame=np.asarray(frames, dtype=np.int32),
             iteration=np.asarray(iterations, dtype=np.int16), current=np.stack(current),
             raw_proposal=np.stack(raw), proposed=np.stack(proposed), accepted=np.stack(accepted))


def audit(folder):
    ipc.set_logger_level(ipc.LoggerLevel.error)
    check(folder, label_candidates=False)
    item = json.loads((folder / "fold_ccd_summary.json").read_text(encoding="utf-8"))
    return {key: len(item[key]) for key in SAFETY} | {
        "unsafe_raw": len(item["unsafe_raw_proposal_traces"]),
        "unsafe_pre_dat": len(item["unsafe_scale_limited_proposal_traces"]),
        "dat_truncated_trials_over_0_01_mm": item["dat_truncated_trials_over_0_01_mm"],
    }


def evaluate_case(name, entries, methods, destination, repeats, capture, workers, guard=False, handoff_only=False):
    sim, geometry, original = make_case(name, entries, handoff_only)
    destination.mkdir(parents=True, exist_ok=True)
    timers = timing(sim, methods, repeats, capture, guard)
    write_json(destination / "timing.json", timers)
    print(name, "timed p95 ms", {label: round(row["p95_ms"], 3) for label, row in timers.items()}, flush=True)
    results = {}
    reference = None
    path_by_label = {label: destination / label for label in methods}
    for label, (network, count, dat) in methods.items():
        guarded = guard and network is not None and dat
        _, trace = sim.run(network, count, dat=dat, trace=True, capture_update=capture, guard_commit=guarded)
        poses = trace[0]
        if not np.isfinite(poses).all():
            raise RuntimeError(f"{name} / {label} produced nonfinite poses")
        if label == "teacher10":
            reference = poses
        write_trace(sim, geometry, path_by_label[label], trace)
        delta = np.linalg.norm(poses - reference, axis=-1)
        free_rmse = np.array([np.square(row[~mask]).mean()**.5 for row, mask in zip(delta, sim.masks)]) * 1000
        pin_error = np.linalg.norm(poses[-1, sim.masks[-1]] - sim.targets[-1, sim.masks[-1]], axis=-1)
        metrics = {"iterations": count, "dat": dat, "guarded_commit": guarded, "timing": timers[label],
                   "guarded_frames": int(sim.commit_frames[1:].sum()) if guarded else 0,
                   "p95_ratio": timers[label]["p95_ms"] / timers["teacher10"]["p95_ms"],
                   "shape_rmse_p95_mm": float(np.quantile(free_rmse, .95)),
                   "shape_rmse_final_mm": float(free_rmse[-1]), "final_pin_error_mm": float(pin_error.max(initial=0) * 1000)}
        if "active_grasp" in geometry:
            grasp = geometry["active_grasp"]
            errors = np.linalg.norm(poses[grasp] - sim.targets[grasp], axis=1) * 1000
            metrics["active_grip_error_peak_mm"] = float(errors.max(initial=0))
            metrics["active_grip_error_p95_mm"] = float(np.quantile(errors, .95)) if len(errors) else 0.0
        if "guide_reference" in geometry:
            metrics["final_stack"] = layer_check(sim.rest, sim.faces, geometry["guide_reference"][-1], poses[-1], True)
        results[label] = metrics
        del trace, poses
    if workers == 1:
        audits = [audit(folder) for folder in path_by_label.values()]
    else:
        from multiprocessing import get_context

        # Spawn keeps GPU solver state out of the independent CPU audit workers.
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            audits = list(pool.map(audit, path_by_label.values()))
    for label, record in zip(path_by_label, audits):
        results[label]["ccd"] = record
    equality = None
    if original is not None:
        equality = projection_probe(original, path_by_label["teacher10"])
    teacher = results["teacher10"]
    teacher_ok = not any(teacher["ccd"][k] for k in SAFETY)
    for label, item in results.items():
        safe = not any(item["ccd"][k] for k in SAFETY)
        pin_ok = (item["final_pin_error_mm"] <= .02
                  and item.get("active_grip_error_peak_mm", 0) <= teacher.get("active_grip_error_peak_mm", 0) + .02)
        layers_ok = item.get("final_stack", {}).get("match_ratio", 1) >= .86
        proposal_ok = (equality is None or (item["dat"] and
                       equality["recorded_teacher_safe_on_hazardous"] == equality["shared_dat_safe_on_hazardous"]
                       and equality["new_crossings_on_safe"] == 0))
        item["passes"] = bool(teacher_ok and safe and pin_ok and layers_ok and proposal_ok and item["p95_ratio"] <= .80)
        print(name, label, "p95", round(item["timing"]["p95_ms"], 3), "ratio", round(item["p95_ratio"], 3),
              "pose/iteration/sweep", *(item["ccd"][key] for key in SAFETY), "pin mm", item["final_pin_error_mm"],
              "shape p95 mm", round(item["shape_rmse_p95_mm"], 2), "passes", item["passes"], flush=True)
    output = {"spec": geometry["spec"], "teacher_valid": teacher_ok, "common_proposal_replay": equality, "methods": results}
    write_json(destination / "evaluation.json", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation", "test", "public"))
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "width48" / "student.pt")
    parser.add_argument("--output", type=Path, default=OUTPUT / "benchmark48")
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--iterations", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eager-update", action="store_true")
    parser.add_argument("--guard-commit", action="store_true", help="Audit the candidate's full frame move with native DAT")
    parser.add_argument("--handoff-only", action="store_true", help="Use the frame commit guard during fixture handoffs")
    parser.add_argument("--reuse-static-validation", type=Path,
                        help="Reuse identical unguarded validation runs for cases without handoffs")
    parser.add_argument("--without-dat-ablation", action="store_true")
    args = parser.parse_args()
    if min(*args.iterations, args.repeats, args.workers) < 1:
        parser.error("Iteration, repeat, and worker counts must be positive")
    if args.handoff_only and not args.guard_commit:
        parser.error("--handoff-only requires --guard-commit")
    if args.reuse_static_validation and (args.phase != "validation" or not args.handoff_only):
        parser.error("Static validation reuse requires validation with --handoff-only")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model = load_optimizer(args.checkpoint)
    methods = {"teacher10": (None, 10, True)}
    if args.phase == "validation":
        cases = VALIDATION
        methods.update({f"compact{k}": (model, k, True) for k in args.iterations})
    else:
        cases = HOLDOUT if args.phase == "test" else PUBLIC_TEST
        select = json.loads((args.output / "validation.json").read_text(encoding="utf-8"))
        if Path(select["checkpoint"]).resolve() != args.checkpoint.resolve():
            raise ValueError("Use the same checkpoint for validation and held-out assessment")
        if (select.get("guarded_commit", False) != args.guard_commit
                or select.get("handoff_only", False) != args.handoff_only):
            raise ValueError("Keep the validation commit method for held-out assessment")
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
               "parameters": sum(p.numel() for p in model.parameters()), "cases": {}}
    reused = {}
    if args.reuse_static_validation:
        prior = json.loads(args.reuse_static_validation.read_text(encoding="utf-8"))
        if (Path(prior["checkpoint"]).resolve() != args.checkpoint.resolve() or prior.get("guarded_commit", False)
                or prior["neural_cuda_graph"] != summary["neural_cuda_graph"]):
            raise ValueError("Validation reuse requires the same checkpoint and matching runtime")
        reused = prior["cases"]
        summary["static_validation_reference"] = str(args.reuse_static_validation)
    for index, case in enumerate(cases):
        use = {key: value for key, value in methods.items() if key != "compact_without_dat" or index == 0}
        if case in reused and "source_asset" not in entries[case] and set(use) <= reused[case]["methods"].keys():
            summary["cases"][case] = reused[case] | {"reused_static_case": True}
            print(case, "identical static validation reused", flush=True)
            continue
        summary["cases"][case] = evaluate_case(case, entries, use, args.output / args.phase / case,
                                               args.repeats, not args.eager_update, args.workers, args.guard_commit,
                                               args.handoff_only)
        write_json(args.output / (args.phase + ".json"), summary)
    if args.phase == "validation":
        def score(label):
            rows = [v["methods"][label] for v in summary["cases"].values()]
            return (-sum(row["passes"] for row in rows), sum(sum(row["ccd"][k] for k in SAFETY) for row in rows),
                    sum(row["shape_rmse_p95_mm"] for row in rows))
        winner = min([label for label in methods if label != "teacher10"], key=score)
    summary["selected_method"] = winner
    summary["passes_all"] = all(row["methods"][winner]["passes"] for row in summary["cases"].values())
    write_json(args.output / (args.phase + ".json"), summary)


if __name__ == "__main__":
    main()
