"""Roll out NeDO cloth with the contact student and an independent CCD guard."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from build_nedo_contact_dataset import read_json, write_json
from check_nedo_fold import check
from nedo_contact_student import ClothContacts, load_student
from run_nedo_fold import as_array, run
from run_nedo_multires import CONDITIONS, DEFAULT_OUTPUT, GRIPS_CM, RESOLUTIONS, episode_spec
from train_nedo_contact_student import OUTPUT


def projector_for(networks, decisions):
    def make_projector(model):
        contact = ClothContacts(as_array(model.rest), as_array(model.edges), as_array(model.faces), as_array(model.pinned))

        def project(current, proposal, fallback):
            a, b = as_array(current), as_array(proposal)
            value, route = contact.choose_step(networks, a, b, lambda: as_array(fallback()))
            decisions.append(route)
            return torch.as_tensor(value, device=current.device), route

        return project

    return make_projector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "contact_student.pt")
    parser.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=21)
    parser.add_argument("--grip-group", type=int, choices=range(1, len(GRIPS_CM) + 1), default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    spec = episode_spec(args.resolution, args.grip_group, GRIPS_CM[args.grip_group - 1])
    output = args.output or OUTPUT / "rollouts" / spec["episode"]
    networks = load_student(args.checkpoint, "cuda")
    decisions = []
    run(SimpleNamespace(device="cuda", resolution=args.resolution, **CONDITIONS), output,
        grip_vertex=spec["grip_vertex"], projector_factory=projector_for(networks, decisions))
    check(output, label_candidates=False)
    routes = Counter({key: 0 for key in ("proposal", "student", "teacher", "held")})
    routes.update(decisions)
    baseline = DEFAULT_OUTPUT / "episodes" / spec["episode"]
    summary = read_json(output / "fold_summary.json")
    comparison = {"episode": spec, "projection_routes": dict(routes), "student_rollout": summary,
                  "student_rollout_ccd": read_json(output / "fold_ccd_summary.json"),
                  "teacher_rollout": read_json(baseline / "fold_summary.json"),
                  "teacher_rollout_ccd": read_json(baseline / "fold_ccd_summary.json")}
    write_json(output / "student_rollout_metrics.json", comparison)
    print(f"Projection routes: {dict(routes)}", flush=True)


if __name__ == "__main__":
    main()
