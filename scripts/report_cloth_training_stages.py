"""Compare all curriculum checkpoints on the same saved validation probes and rollouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from check_nedo_fold import ipc
from nedo_endtoend import ClothStep
from train_cloth_collision import Probes, audit_probes
from train_nedo_endtoend import Episode, OUTPUT


STAGES = ("strain", "collision-focused", "collision-local", "collision-rollout")
PROBE_SOURCES = {"nonlocal": "collision-probes", "local": "collision-probes-local"}


def check_probe_inputs(probes):
    checks = []
    for replay in probes:
        episode = replay.episode
        indices = torch.arange(replay.size, device=replay.device)
        _, starts, targets, pinned, *_ = replay.batch(indices)
        proposals = replay.data["proposal"]
        if not torch.equal(proposals[pinned], targets[pinned]):
            raise ValueError(f"Prescribed positions differ in {episode.entry['name']}")
        arrays = (a.cpu().numpy() for a in (episode.graph.rest, episode.graph.edges, episode.graph.faces))
        rest, edges, faces = arrays
        mesh = ipc.CollisionMesh(rest.astype(np.float64), edges.astype(np.int32), faces.astype(np.int32))
        broad = ipc.SweepAndPrune()
        ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.0)
        raw_unsafe, target_unsafe = 0, 0
        for start, proposal, target in zip(starts.cpu().numpy(), proposals.cpu().numpy(), targets.cpu().numpy()):
            a, p, b = (np.asfortranarray(x, dtype=np.float64) for x in (start, proposal, target))
            raw_unsafe += not ipc.is_step_collision_free(mesh, a, p, 0.0, broad, ccd)
            target_unsafe += not ipc.is_step_collision_free(mesh, a, b, 0.0, broad, ccd)
        checks.append({"episode": episode.entry["name"], "scope": replay.scope, "probes": replay.size,
                       "unsafe_incoming_proposals": raw_unsafe, "unsafe_reference_targets": target_unsafe})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    ipc.set_logger_level(ipc.LoggerLevel.error)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    manifest = json.loads((args.output / "dataset.json").read_text(encoding="utf-8"))
    validation = {row["name"]: Episode(row, args.device) for row in manifest["episodes"]
                  if row.get("eligible", False) and row["split"] == "validation"}
    probes = []
    for scope, name in PROBE_SOURCES.items():
        root = args.output / name
        for row in json.loads((root / "manifest.json").read_text(encoding="utf-8")):
            if row["split"] == "validation":
                probes.append(Probes(validation[row["name"]], root / row["path"], scope))
    input_check = check_probe_inputs(probes)
    for row in input_check:
        if row["unsafe_incoming_proposals"] != row["probes"] or row["unsafe_reference_targets"] != 0:
            raise ValueError(f"Invalid validation probe paths: {row}")
    print(f"Verified all {sum(row['probes'] for row in input_check)} saved probe and target paths", flush=True)
    stages = []
    for number, name in enumerate(STAGES, 1):
        folder = args.output / name
        checkpoint = torch.load(folder / "student.pt", map_location=args.device, weights_only=True)
        model = ClothStep(**checkpoint["config"]).to(args.device).eval()
        model.load_state_dict(checkpoint["model"])
        audit = audit_probes(model, probes, limit=max(p.size for p in probes))
        replay = {scope: {field: sum(row[field] for key, row in audit.items() if key.startswith(scope + "/"))
                          for field in ("probes", "unsafe", "vt_probes", "ee_probes", "unsafe_in_vt_probes", "unsafe_in_ee_probes")}
                  for scope in PROBE_SOURCES}
        with (folder / "student.pt").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        evaluation = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        stages.append({"stage": number, "run": name, "attempted_updates": training["updates"][-1]["update"],
                       "selected_total_update": checkpoint["update"], "selected_fine_tune_updates": checkpoint.get("fine_tune_updates"),
                       "parameters": sum(value.numel() for value in model.parameters()),
                       "checkpoint_sha256": digest, "shared_probe_replay": replay, "shared_probe_detail": audit,
                       "held_out_rollouts": evaluation})
        print(name, json.dumps(replay), flush=True)
    (args.output / "training-stages.json").write_text(
        json.dumps({"probe_input_ipc_checks": input_check, "stages": stages}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
