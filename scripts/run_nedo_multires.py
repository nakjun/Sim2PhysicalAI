"""Generate matched one-point NeDO folds on three mesh resolutions."""

import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "nedo-multires-dataset"
RESOLUTIONS = (9, 13, 21)
GRIPS_CM = ((30, -15), (30, 0), (15, -15), (15, 15), (30, 30))
REUSABLE = {(13, 1): "fold_05", (13, 5): "fold_01"}
CONDITIONS = dict(iterations=10, duration=1.2, hold=0.55, max_scale=0.0015)


def split_for(resolution, grip_group):
    if resolution == 21:
        return {4: "analysis_only", 5: "test_joint"}.get(grip_group, "test_resolution")
    return {4: "validation", 5: "test_motion"}.get(grip_group, "train")


def episode_spec(resolution, grip_group, grip_cm):
    grid_cm = np.linspace(-30, 30, resolution)
    x, z = (int(np.abs(grid_cm - coord).argmin()) for coord in grip_cm)
    if not np.allclose([grid_cm[x], grid_cm[z]], grip_cm) or grid_cm[x] <= 0:
        raise ValueError(f"Grip {grip_cm} cm must coincide with a moving-half vertex at {resolution}")
    return {
        "episode": f"r{resolution:02d}_g{grip_group:02d}",
        "resolution": resolution,
        "grip_group": grip_group,
        "grip_xz_cm": list(grip_cm),
        "grip_vertex": x * resolution + z,
        "split": split_for(resolution, grip_group),
    }


def matches(summary, spec):
    conditions = {"solver_iterations": CONDITIONS["iterations"], "fold_command_s": CONDITIONS["duration"],
                  "hold_s": CONDITIONS["hold"], "max_neural_axis_scale_m": CONDITIONS["max_scale"],
                  "side_m": 0.6, "contact_activation_m": 0.003, "final_grip_target_gap_m": 0.002}
    return (summary["resolution"] == spec["resolution"]
            and summary["grip_vertex_ids"] == [spec["grip_vertex"]]
            and np.allclose(100 * np.asarray(summary["grip_initial_xyz_m"])[0, [0, 2]], spec["grip_xz_cm"])
            and all(np.isclose(summary[key], value) for key, value in conditions.items())
            and summary["backend"].startswith("NeDO CUDA solver"))


def ensure_episode(spec, output):
    from run_nedo_fold import run

    directory = output / "episodes" / spec["episode"]
    files = ("fold_trajectory.npz", "fold_dat_trace.npz", "fold_summary.json")
    if all((directory / name).is_file() for name in files):
        summary = json.loads((directory / "fold_summary.json").read_text(encoding="utf-8"))
        if not matches(summary, spec):
            raise ValueError(f"Existing artifacts do not match {spec['episode']}")
        print(f"{spec['episode']}: already complete", flush=True)
        return

    reuse = REUSABLE.get((spec["resolution"], spec["grip_group"]))
    if reuse is not None:
        source = ROOT / "outputs" / "nedo-single-grip" / reuse
        if all((source / name).is_file() for name in files):
            summary = json.loads((source / "fold_summary.json").read_text(encoding="utf-8"))
            if matches(summary, spec):
                directory.mkdir(parents=True, exist_ok=True)
                for name in files + ("fold_ccd_summary.json",):
                    if (source / name).is_file():
                        shutil.copyfile(source / name, directory / name)
                spec["reused_from"] = str(source.relative_to(ROOT))
                print(f"{spec['episode']}: reused matching GPU episode {reuse}", flush=True)
                return

    args = SimpleNamespace(device="cuda", resolution=spec["resolution"], **CONDITIONS)
    run(args, directory, grip_vertex=spec["grip_vertex"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resolutions", type=int, choices=RESOLUTIONS, nargs="+", default=RESOLUTIONS)
    args = parser.parse_args()
    if len(set(args.resolutions)) != len(args.resolutions):
        parser.error("Each resolution should be listed once")
    specs = [episode_spec(resolution, i, grip) for resolution in args.resolutions
             for i, grip in enumerate(GRIPS_CM, 1)]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "episodes.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        episodes = {spec["episode"]: spec for spec in previous["episodes"]}
    else:
        episodes = {}
    for spec in specs:
        existing = episodes.get(spec["episode"], {})
        spec.update({key: existing[key] for key in ("reused_from",) if key in existing})
        ensure_episode(spec, args.output)
        episodes[spec["episode"]] = spec
        manifest.write_text(json.dumps({"conditions": CONDITIONS, "episodes": list(episodes.values())}, indent=2) + "\n",
                            encoding="utf-8")


if __name__ == "__main__":
    main()
