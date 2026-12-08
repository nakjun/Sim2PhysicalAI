"""Time fixed and learned NeDO policies, trace trajectories, or audit a saved run."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np

from build_nedo_contact_dataset import read_json, write_json
from check_nedo_fold import check
from nedo_acceleration import FIXED, METHODS, OUTPUT, FoldExperiment, load_policy
from nedo_dense_cases import DENSE_SUITE, dense_targets
from run_nedo_hard_tests import HOLD_S, SUITE, OUTPUT as CONTACT_OUTPUT, indices, hard_targets


SUITES = {"original": SUITE, "dense": DENSE_SUITE}


def experiment(case):
    if case in DENSE_SUITE:
        spec = DENSE_SUITE[case]
        target = partial(dense_targets, spec["motion"])
    else:
        spec = SUITE[case]
        target = partial(hard_targets, case)
    return FoldExperiment(spec["resolution"], indices(spec), target, spec["duration_s"], spec.get("hold_s", HOLD_S))


def reference_trajectory(output, case):
    if case in DENSE_SUITE:
        return output / "traces" / case / "fixed10"
    return CONTACT_OUTPUT / "hard-tests" / "ground-truth" / case


def timing(exp, methods, policy, repeats, output, digest):
    # Complete the warm-up so every contact phase has initialized its kernels.
    exp.rollout("fixed10")
    history = {method: [] for method in methods}
    for n in range(repeats):
        offset = n % len(methods)
        order = methods[offset:] + methods[:offset]
        if n % 2:
            order = order[::-1]
        for method in order:
            times, steps, _ = exp.rollout(method, policy)
            history[method].append({"p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
                                    "total_ms": float(times.sum()), "mean_iterations": float(steps.mean()),
                                    "iterations_histogram": {int(k): int((steps == k).sum()) for k in np.unique(steps)}})
            print(output.stem, n + 1, method, f"p95 {history[method][-1]['p95_ms']:.3f} ms", flush=True)
        write_json(output, {"completed_repeats": n + 1, "frame_synchronized": True,
                            "checkpoint_sha256": digest, "runs": history})


def trace(exp, methods, policy, destination, digest):
    for method in methods:
        path = destination / method
        marker = path / "rollout.json"
        if marker.is_file() and all((path / file).is_file() for file in ("fold_trajectory.npz", "fold_dat_trace.npz")):
            if read_json(marker).get("checkpoint_sha256") == (digest if method not in FIXED else None):
                continue
            raise ValueError(f"{path} belongs to a different checkpoint; use a separate --output directory")
        _, iterations, poses = exp.rollout(method, policy, trace=True)
        exp.write_trace(path, poses)
        target = exp.pin_targets.cpu().numpy()
        pin_error = 1000 * np.linalg.norm(poses[0][:, exp.pinned.numpy()] - target, axis=2)
        write_json(marker, {"method": method, "frames": exp.steps, "checkpoint_sha256": digest if method not in FIXED else None,
                            "final_pin_error_mm": float(pin_error[-1].max()),
                            "max_pin_error_mm": float(pin_error.max()), "iterations": iterations.tolist()})
        print(f"Recorded {destination.name} {method}", flush=True)


def projection_probe(exp, directory):
    import torch
    from types import SimpleNamespace
    from nedo_contact_student import ClothContacts

    audit = read_json(directory / "fold_ccd_summary.json")
    hazardous = np.array(audit["unsafe_scale_limited_proposal_traces"], dtype=int)
    with np.load(directory / "fold_dat_trace.npz") as archive:
        start, planned, teacher = (archive[key] for key in ("current", "proposed", "accepted"))
    safe = np.setdiff1d(np.arange(len(start)), hazardous)
    safe = safe[np.linspace(0, len(safe) - 1, 24, dtype=int)]
    safety = ClothContacts(exp.rest.numpy(), exp.edges, exp.faces.numpy(), exp.pinned.numpy())
    exp.solver.trace_enabled = False
    exp.solver.observe_projection = False
    output = {"hazardous_inputs": len(hazardous), "safe_controls": len(safe),
              "recorded_teacher_safe_on_hazardous": 0, "shared_dat_safe_on_hazardous": 0, "new_crossings_on_safe": 0}
    with torch.no_grad():
        for idx in np.r_[hazardous, safe]:
            a, b = (torch.as_tensor(array[idx], device=exp.device) for array in (start, planned))
            context = SimpleNamespace(positions=a, candidate=a, collision_snapshot=exp.solver.detect(a))
            c = exp.solver._truncate(context, b).cpu().numpy()
            accepted = safety.is_safe(start[idx], c)
            if idx in hazardous:
                output["recorded_teacher_safe_on_hazardous"] += int(safety.is_safe(start[idx], teacher[idx]))
                output["shared_dat_safe_on_hazardous"] += int(accepted)
            else:
                output["new_crossings_on_safe"] += int(not accepted)
    return output


def audit_trace(folder):
    if not (folder / "fold_ccd_summary.json").is_file():
        check(folder, label_candidates=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("timing", "trace", "audit", "probe"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "student.pt")
    parser.add_argument("--suite", choices=SUITES, default="original")
    parser.add_argument("--cases", nargs="+", choices=(*SUITE, *DENSE_SUITE))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(FIXED))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--label", default="fixed")
    parser.add_argument("--workers", type=int, default=1, help="Number of CPU audit workers")
    args = parser.parse_args()
    if args.repeats < 1 or args.workers < 1:
        parser.error("repeats and workers must be positive")
    cases = args.cases if args.cases is not None else list(SUITES[args.suite])
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "audit":
        folders = [args.output / "traces" / case / method for case in cases for method in args.methods]
        if args.workers == 1:
            for folder in folders:
                audit_trace(folder)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(audit_trace, folders))
        return
    policy = load_policy(args.checkpoint) if args.phase in ("timing", "trace") and any(k not in FIXED for k in args.methods) else None
    digest = sha256(args.checkpoint.read_bytes()).hexdigest() if policy is not None else None
    for case in cases:
        if args.phase == "timing":
            folder = args.output / "timing" / args.label
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{case}.json"
            if path.is_file():
                saved = read_json(path)
                if saved.get("checkpoint_sha256") != digest:
                    raise ValueError(f"{path} belongs to a different checkpoint; choose a distinct --label")
                if saved["completed_repeats"] == args.repeats and set(saved["runs"]) == set(args.methods):
                    continue
            timing(experiment(case), args.methods, policy, args.repeats, path, digest)
        elif args.phase == "trace":
            trace(experiment(case), args.methods, policy, args.output / "traces" / case, digest)
        elif args.phase == "probe":
            path = args.output / "shared_dat_probe.json"
            results = read_json(path) if path.is_file() else {}
            results[case] = projection_probe(experiment(case), reference_trajectory(args.output, case))
            write_json(path, results)


if __name__ == "__main__":
    main()
