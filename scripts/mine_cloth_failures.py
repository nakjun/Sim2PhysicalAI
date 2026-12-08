"""Collect actual Student failures with independently audited NeDO next states."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from audit_cloth_pins import committed_guides
from build_cloth_collision_probes import safe_segment, separation
from check_nedo_fold import ipc
from evaluate_nedo_endtoend import CapturedClothRollout, archive
from evaluate_public_cloth import model_from
from run_nedo_fold import make_fold_problem
from run_nedo_robot_four_layer import write_json
from train_nedo_endtoend import Episode, OUTPUT, ROOT
from train_public_cloth import PUBLIC, STABILITY


DESTINATION = OUTPUT / "collision-onpolicy"
TRAIN = ("diffcloth-tshirt-cross", "diffcloth-tshirt-offset", "codim-mat-cross",
         "diffcloth-fabric-mesh-oblique", "garmentcode-dress-oblique", "garmentcode-hoody-offset",
         "vto-tshirt", "hood-longsleeve", "sequential-r19", "sequential-r23")
VALIDATION = ("codim-sheet-cross", "codim-sheet-mesh-oblique", "vto-dress", "sequential-r27")
PAIR_LIMIT = 8


class TeacherStep:
    def __init__(self, episode):
        graph = episode.graph
        options = SimpleNamespace(device="cuda", iterations=10, max_scale=0.0015)
        self.solver, *_ = make_fold_problem(options, surface=(graph.rest, graph.faces, episode.mask[0].clone()))
        self.solver.trace_enabled = False
        self.empty = graph.rest.new_empty((0, 3))
        self.mask = None
        self.dt = episode.dt

    def __call__(self, previous, current, target, mask):
        from nedo.state import Control, State

        solver = self.solver
        if self.mask is None or not torch.equal(mask, self.mask):
            self.mask = mask.clone()
            solver.model.pinned.copy_(mask)
            solver.pin_indices = mask.nonzero().flatten()
            solver.has_pins = bool(solver.pin_indices.numel())
        state = State(current, (current - previous) / self.dt)
        control = Control(self.empty, self.empty, target[solver.pin_indices])
        solver.prepare(state, control)
        for _ in range(10):
            solver.accept(state, solver.iterate(state, control, compute_energy=False))
        solver.finish(state)
        return state.positions


def collision_pairs(mesh, start, proposal, target, broad, ccd):
    candidates = ipc.Candidates()
    candidates.build(mesh, start, proposal, 0.0, broad)
    hits = []
    for kind, pairs in enumerate((candidates.fv_candidates, candidates.ee_candidates)):
        for pair in pairs:
            # The pair's vertex order must match the CCD and closest-point calls.
            ids = (np.r_[pair.vertex_id, mesh.faces[pair.face_id]] if kind == 0
                   else mesh.edges[[pair.edge0_id, pair.edge1_id]].ravel())
            a, b = start[ids], proposal[ids]
            hit, toi = pair.ccd(a.ravel(), b.ravel(), 0.0, 1.0, ccd)
            if not hit:
                continue
            weights, normal, distance = separation(a + max(0.0, toi - 0.025) * (b - a), kind)
            if distance < 1e-8 or min(weights @ a @ normal, weights @ target[ids] @ normal) <= 0:
                weights, normal, distance = separation(a, kind)
            if distance > 1e-8 and min(weights @ a @ normal, weights @ target[ids] @ normal) > 0:
                hits.append((float(toi), kind, ids, weights, normal))
    return sorted(hits, key=lambda item: item[0])[:PAIR_LIMIT]


def store(samples, output):
    names = ("frame", "previous", "current", "proposal", "truth")
    values = {name: np.stack([sample[name] for sample in samples]) for name in names}
    n = len(samples)
    ids = np.zeros((n, PAIR_LIMIT, 4), dtype=np.int64)
    weights = np.zeros_like(ids, dtype=np.float32)
    normal = np.zeros((n, PAIR_LIMIT, 3), dtype=np.float32)
    kind = np.zeros((n, PAIR_LIMIT), dtype=np.int8)
    toi = np.ones((n, PAIR_LIMIT), dtype=np.float32)
    pair_mask = np.zeros((n, PAIR_LIMIT), dtype=bool)
    for row, sample in enumerate(samples):
        for col, (t, k, indices, w, direction) in enumerate(sample["hits"]):
            ids[row, col], weights[row, col], normal[row, col] = indices, w, direction
            toi[row, col], kind[row, col], pair_mask[row, col] = t, k, True
    np.savez_compressed(output, **values, ids=ids, weights=weights, normal=normal,
                        kind=kind, toi=toi, pair_mask=pair_mask)


@torch.no_grad()
def mine(model, entry, output, limit, restart, align_guides):
    ep = Episode(entry, "cuda")
    graph = ep.graph
    raw = archive(ROOT / entry["path"])
    if align_guides and "source_asset" in entry:
        ep.targets.copy_(torch.as_tensor(committed_guides(raw), device=ep.targets.device))
    frames = len(ep.positions)
    phase = (raw["phase_names"][raw["phase"]] if "phase" in raw
             else np.array([f"quarter_{i}" for i in np.arange(frames) * 4 // frames]))
    cap = (limit + len(set(phase)) - 1) // len(set(phase))
    mesh = ipc.CollisionMesh(raw["rest"].astype(np.float64), raw["edges"].astype(np.int32),
                            raw["faces"].astype(np.int32))
    broad = ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(max_iterations=10_000, conservative_rescaling=1.0)
    teacher = TeacherStep(ep)
    runner = CapturedClothRollout(model, ep.positions[0], ep.targets[1:2], ep.mask[1:2], graph, ep.dt, ep.floor)
    samples, counts, outcomes = [], Counter(), Counter()
    gt = raw["positions"]
    previous = current = gt[0]
    for k in range(1, frames):
        if (k - 1) % restart == 0:
            previous, current = gt[max(0, k - 2)], gt[k - 1]
            runner.previous.copy_(ep.positions[max(0, k - 2):max(0, k - 2) + 1])
            runner.current.copy_(ep.positions[k - 1:k])
        predicted = runner.step(ep.targets[k:k + 1], ep.mask[k:k + 1]).cpu().numpy()
        valid = np.isfinite(predicted).all()
        if valid and safe_segment(mesh, current, predicted, broad, ccd):
            previous, current = current, predicted
            continue
        if valid:
            outcomes["unsafe_proposals"] += 1
        adopted = None
        if valid and counts[phase[k]] < cap and len(samples) < limit and not ipc.has_intersections(mesh, current, broad):
            old = torch.as_tensor(previous, device="cuda")
            start = torch.as_tensor(current, device="cuda")
            fixed = ep.mask[k].cpu().numpy()
            correction = teacher(old, start, ep.targets[k], ep.mask[k]).cpu().numpy()
            if not np.isfinite(correction).all():
                outcomes["nonfinite_teacher"] += 1
            else:
                restored = not np.array_equal(correction[fixed], predicted[fixed])
                if restored:
                    correction[fixed] = predicted[fixed]
                if (ipc.has_intersections(mesh, correction, broad)
                        or not safe_segment(mesh, current, correction, broad, ccd)):
                    outcomes["unsafe_teacher_with_exact_pins"] += 1
                else:
                    a, b, c = (np.asfortranarray(x, dtype=np.float64) for x in (current, predicted, correction))
                    hits = collision_pairs(mesh, a, b, c, broad, ccd)
                    if hits:
                        samples.append(dict(frame=k - 1, previous=previous, current=current, proposal=predicted,
                                            truth=correction, hits=hits))
                        counts[phase[k]] += 1
                        adopted = correction
                        outcomes["accepted_with_restored_pins"] += int(restored)
                    else:
                        outcomes["without_signed_pair"] += 1
        if adopted is None:
            # In the offline collector, start the next proposal from an audited source pose.
            previous, current = gt[k - 1], gt[k]
        else:
            previous, current = current, adopted
        runner.previous.copy_(torch.as_tensor(previous[None], device="cuda"))
        runner.current.copy_(torch.as_tensor(current[None], device="cuda"))
        if len(samples) >= limit:
            break
    if not samples:
        return {"name": entry["name"], "split": entry["split"], "count": 0, "outcomes": dict(outcomes)}
    path = output / (entry["name"] + ".npz")
    store(samples, path)
    return {"name": entry["name"], "split": entry["split"], "path": path.name, "count": len(samples),
            "pairs": sum(len(sample["hits"]) for sample in samples), "phases": dict(counts), "outcomes": dict(outcomes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--checkpoint", type=Path, default=STABILITY / "student.pt")
    parser.add_argument("--output", type=Path, default=DESTINATION / "replay")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--restart", type=int, default=84)
    parser.add_argument("--align-guides", action="store_true",
                        help="Mine with committed virtual guides and unchanged gripper commands")
    parser.add_argument("--cases", nargs="+", choices=TRAIN + VALIDATION, default=TRAIN + VALIDATION)
    args = parser.parse_args()
    if args.limit < 1 or args.restart < 2:
        parser.error("--limit must be positive and --restart at least 2")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ipc.set_logger_level(ipc.LoggerLevel.error)
    args.output.mkdir(parents=True, exist_ok=True)
    entries = json.loads(args.dataset.read_text(encoding="utf-8"))["episodes"]
    by_name = {e["name"]: e for e in entries if e.get("eligible") and e["split"] in ("train", "validation")}
    model = model_from(args.checkpoint)
    report = {"checkpoint": str(args.checkpoint), "dataset": str(args.dataset),
              "restart": args.restart, "pair_limit": PAIR_LIMIT, "episodes": [],
              "virtual_guide_policy": "teacher_committed" if args.align_guides else "nominal"}
    for case in args.cases:
        if case not in by_name or by_name[case]["split"] != ("train" if case in TRAIN else "validation"):
            raise ValueError(f"Replay case does not match its split: {case}")
        row = mine(model, by_name[case], args.output, args.limit, args.restart, args.align_guides)
        report["episodes"].append(row)
        print(json.dumps(row), flush=True)
    write_json(args.output / "manifest.json", report)


if __name__ == "__main__":
    main()
