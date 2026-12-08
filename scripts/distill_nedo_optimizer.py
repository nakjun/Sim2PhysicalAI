"""Train a narrower recurrent NeDO-compatible optimizer by update distillation."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from audit_cloth_pins import committed_guides
from build_public_double_folds import OUTPUT as PUBLIC
from evaluate_nedo_endtoend import archive
from nedo_compact import IterativeCloth, OUTPUT, load_optimizer
from run_nedo_fold import WEIGHTS, as_array
from run_nedo_robot_four_layer import write_json
from train_nedo_endtoend import Episode, ROOT


TRAIN = ("r09_g01", "r13_g02", "sequential-r19", "diffcloth-tshirt-cross", "garmentcode-shirt-offset", "vto-tshirt")
VALIDATION = ("r13_g04", "codim-sheet-offset", "vto-dress")
CONTACT_TRAIN = ("diffcloth-tshirt-offset", "diffcloth-fabric-cross", "diffcloth-fabric-offset",
                 "diffcloth-fabric-mesh-oblique", "codim-mat-cross", "codim-mat-offset", "garmentcode-dress-oblique")


class TeacherTrace:
    def __init__(self, stride, teacher_query=None, *, contact=False, dense_frames=None):
        self.stride = stride
        self.teacher_query = teacher_query
        self.contact = contact
        self.dense_frames = dense_frames
        self.values = {key: [] for key in ("features", "direction", "controller", "log_scale", "pinned")}
        if contact:
            self.values.update(accepted=[], rejected=[], student_truncated=[])

    def collects(self, frame, iteration):
        stride = self.stride
        if self.dense_frames is not None and self.dense_frames[frame]:
            stride = max(1, stride // 2)
        return frame % stride == 0

    def iteration(self, solver, state, control, fixed):
        from nedo.nn.network import node_features
        from nedo.state import History

        inputs = solver.network_inputs(state, state.candidate)
        features, _ = node_features(gradient=inputs["gradient"], history=inputs["history"], pinned=fixed)
        update, history = (solver.network_update(inputs) if self.teacher_query is None else self.teacher_query(**inputs))
        directions = update / history.log_scale.exp().clamp_min(1e-12)
        values = (features[0], directions[0], (history.log_scale - state.history.log_scale)[0, 0],
                  state.history.log_scale[0, 0], fixed)
        for key, value in zip(self.values, values):
            self.values[key].append(value.to(torch.float16) if key != "pinned" else value.clone())

        def evaluate(context, proposal, memory):
            scale = memory.log_scale.clamp_max(solver.max_log_scale)
            limited = proposal * (scale - memory.log_scale).exp()
            adjusted = History(memory.last_gradient, limited, scale)
            return limited[0], solver.evaluate_update(context, control, limited, adjusted, compute_energy=False)

        reference = state.candidate
        if self.teacher_query is None:
            teacher_limited, result = evaluate(state, update, history)
            teacher_accepted = result.positions - reference
            student_truncated = teacher_limited - teacher_accepted
        else:
            if self.contact:
                # Query the teacher on the same positions without replacing the live snapshot.
                teacher_limited, proposed = evaluate(replace(state), update, history)
                teacher_accepted = proposed.positions - reference
            student_update, student_history = solver.network_update(inputs)
            student_limited, result = evaluate(state, student_update, student_history)
            student_truncated = student_limited - (result.positions - reference)
        if self.contact:
            self.values["accepted"].append((teacher_accepted * 1000).half())
            self.values["rejected"].append(((teacher_limited - teacher_accepted) * 1000).half())
            touched = student_truncated.abs().amax(-1) > 1e-5
            self.values["student_truncated"].append(touched & ~fixed)
        return result

    def arrays(self):
        return {key: as_array(torch.stack(series)) for key, series in self.values.items()}


def collect(dataset, folder, stride, entries, rollin_path=None, *, contact=False):
    from nedo.nn.network import MeshGraph

    folder.mkdir(parents=True, exist_ok=True)
    meta = []
    original_digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    rollin_digest = hashlib.sha256(rollin_path.read_bytes()).hexdigest() if rollin_path is not None else ""
    rollin = load_optimizer(rollin_path) if rollin_path is not None else None
    training = TRAIN + (CONTACT_TRAIN if contact else ())
    for name in (*training, *VALIDATION):
        train = name in training
        entry = entries[name]
        if entry["split"] != ("train" if train else "validation"):
            raise ValueError(f"Unexpected teacher episode split: {name}")
        path = folder / f"{name}.npz"
        if not path.is_file():
            episode = Episode(entry, "cpu")
            raw = archive(ROOT / entry["path"])
            targets = committed_guides(raw) if "grip_ids" in raw and "phase" in raw else episode.targets.numpy()
            exp = IterativeCloth(episode.graph.rest.numpy(), episode.graph.faces.numpy(), targets, episode.mask.numpy())
            teacher_query = exp.solver.inference_network() if rollin is not None else None
            dense = None
            if contact and "phase_names" in raw:
                dense = np.isin(raw["phase_names"][raw["phase"]], ("handoff", "second_fold"))
            trace = TeacherTrace(stride, teacher_query=teacher_query, contact=contact, dense_frames=dense)
            exp.run(rollin, 6 if rollin is not None else 10, capture=trace, guard_commit=rollin is not None and not contact)
            arrays = trace.arrays()
            if not all(np.isfinite(value).all() for value in arrays.values()):
                raise ValueError(f"Nonfinite teacher state in {name}")
            topology = exp.solver.graph
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays, neighbors=as_array(topology.neighbors), row_ptr=as_array(topology.row_ptr),
                                stride=stride, teacher=original_digest, rollin=rollin_digest, contact=contact)
            tmp.replace(path)
        with np.load(path) as data:
            if data["stride"] != stride or str(data["teacher"]) != original_digest:
                raise ValueError(f"The cached distillation data belongs to different settings: {path}")
            if str(data["rollin"] if "rollin" in data else "") != rollin_digest:
                raise ValueError(f"The cached roll-in data belongs to a different Student: {path}")
            if bool(data["contact"] if "contact" in data else False) != contact:
                raise ValueError(f"The cached trace uses a different contact recipe: {path}")
            count = len(data["features"])
            graph = MeshGraph(torch.as_tensor(data["neighbors"], device="cuda"),
                              torch.as_tensor(data["row_ptr"], device="cuda"))
            item = {key: torch.as_tensor(data[key], device="cuda") for key in
                    ("features", "direction", "controller", "log_scale", "pinned")}
            hard_count = 0
            if contact:
                for key in ("accepted", "rejected", "student_truncated"):
                    item[key] = torch.as_tensor(data[key], device="cuda")
                hard = item["student_truncated"].any(-1)
                item["sampling_weight"] = 1.0 + 4.0 * hard
                hard_count = int(hard.sum())
        label = f"{name}-rollin" if rollin is not None else name
        meta.append((label, entry["split"], count, graph, item))
        print(name, entry["split"], count, "teacher iterations", hard_count, "DAT-truncated samples", flush=True)
    write_json(folder / "manifest.json", {"checkpoint_sha256": original_digest, "rollin_sha256": rollin_digest,
               "frame_stride": stride, "contact_training": contact,
               "dataset": str(dataset), "episodes": [
                   {"name": n, "split": s, "samples": c} |
                   ({"dat_truncated_samples": int(row["student_truncated"].any(-1).sum())} if contact else {})
                   for n, s, c, _, row in meta]})
    return meta


class BatchedMesh:
    def __init__(self, graph, vertices):
        self.graph = graph
        self.vertices = vertices

    def neighbor_mean(self, values):
        x = values.reshape(-1, self.vertices, values.shape[-1]).transpose(0, 1).contiguous()
        return self.graph.neighbor_mean(x).transpose(0, 1).reshape_as(values)


def loss(network, graph, data, indices, *, local_contact=False):
    x = data["features"][indices].float()
    batch, vertices, _ = x.shape
    hidden, direction = network.encode(x.flatten(0, 1), BatchedMesh(graph, vertices))
    direction = direction.reshape(batch, vertices, 3)
    scale_delta = network.scale_controller(hidden.reshape(batch, vertices, -1).mean(1))
    teacher_direction, teacher_delta = data["direction"][indices].float(), data["controller"][indices].float()
    now = data["log_scale"][indices].float()
    cap = np.log(.0015)
    scale = (now + scale_delta).clamp(-20.0, cap)
    teacher_scale = (now + teacher_delta).clamp(-20.0, cap)
    shift = direction * (scale - cap).exp()[:, None]
    reference = teacher_direction * (teacher_scale - cap).exp()[:, None]
    free = ~data["pinned"][indices]
    result = (F.smooth_l1_loss(shift, reference, reduction="none", beta=.03).sum(-1) * free).sum() / free.sum().clamp_min(1)
    imitation = (F.smooth_l1_loss(direction, teacher_direction, reduction="none", beta=.1).sum(-1)
                 * free).sum() / free.sum().clamp_min(1)
    adaptive = F.smooth_l1_loss(scale_delta, teacher_delta, beta=.15)
    total = result + .65 * imitation + .30 * adaptive
    if "rejected" in data:
        # Penalize motion beyond the teacher's accepted step on the side removed by DAT.
        rejected = data["rejected"][indices].float()
        magnitude = rejected.norm(dim=-1)
        normal = rejected / magnitude.clamp_min(1e-5)[..., None]
        contact = (magnitude > .01) & free
        accepted = data["accepted"][indices].float()
        excess = ((shift * 1.5 - accepted) * normal).sum(-1).relu() / 1.5
        barrier = F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=.02, reduction="none")
        total = total + .45 * (barrier * contact).sum() / contact.sum().clamp_min(1)
        if local_contact:
            touched = data["student_truncated"][indices] & free
            local = F.smooth_l1_loss(shift, accepted / 1.5, beta=.03, reduction="none").sum(-1)
            total = total + .35 * (local * touched).sum() / touched.sum().clamp_min(1)
    return total


@torch.no_grad()
def validate(network, data, *, local_contact=False):
    measures = {}
    for name, _, count, graph, row in data:
        subset = torch.linspace(0, count - 1, min(384, count), device="cuda").long()
        measures[name] = float(torch.stack([loss(network, graph, row, ids, local_contact=local_contact)
                                            for ids in subset.split(8)]).mean())
    return measures


def fit(args, data):
    from nedo.nn.network import LearnedOptimizer

    model = LearnedOptimizer(width=args.width, depth=1).cuda()
    if args.start is not None:
        state = torch.load(args.start, weights_only=True, map_location="cuda")
        model.load_state_dict(state["network"])
    original = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    teacher_params = sum(v.numel() for v in original["network"].values())
    start = perf_counter()
    train = [row for row in data if row[1] == "train"]
    val = [row for row in data if row[1] == "validation"]
    optimizers = (
        torch.optim.Muon([p for p in model.parameters() if p.ndim == 2], lr=args.lr, weight_decay=0.0),
        torch.optim.AdamW([p for p in model.parameters() if p.ndim != 2], lr=args.lr, weight_decay=0.0),
    )
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, args.epochs, eta_min=1e-7) for o in optimizers]
    report = {"parameters": sum(p.numel() for p in model.parameters()), "teacher_parameters": teacher_params,
              "width": args.width, "depth": 1, "epochs": args.epochs, "batch_size": 8,
              "optimizer": "Muon + AdamW", "lr_initial": args.lr, "lr_final": 1e-7,
              "contact_training": args.contact_training, "local_contact_loss": args.local_contact_loss,
              "epochs_run": []}
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = []
        for _, _, count, graph, row in train:
            if "sampling_weight" in row:
                choices = torch.multinomial(row["sampling_weight"], min(count, args.samples), replacement=False)
            else:
                choices = torch.randperm(count, device="cuda")[:args.samples]
            for indices in choices.split(8):
                for o in optimizers:
                    o.zero_grad(set_to_none=True)
                error = loss(model, graph, row, indices, local_contact=args.local_contact_loss)
                error.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                for o in optimizers:
                    o.step()
                train_loss.append(float(error.detach()))
        for scheduler in schedulers:
            scheduler.step()
        errors = validate(model.eval(), val, local_contact=args.local_contact_loss)
        score = float(np.mean(list(errors.values())))
        result = {"epoch": epoch, "train_loss": float(np.mean(train_loss)), "validation_loss": score,
                  "validation_episodes": errors}
        report["epochs_run"].append(result)
        if score < best:
            best = score
            path = args.output / "student.tmp.pt"
            torch.save({"config": {"width": args.width, "depth": 1}, "network": model.state_dict(),
                        "epoch": epoch, "teacher_checkpoint": WEIGHTS.name}, path)
            path.replace(args.output / "student.pt")
            report["selected_epoch"] = epoch
        report["training_seconds"] = perf_counter() - start
        write_json(args.output / "training.json", report)
        print(json.dumps(result), flush=True)


def save_direction_blend(anchor_path, tuned_path, destination, fraction):
    anchor, tuned = (torch.load(path, weights_only=True, map_location="cpu")
                     for path in (anchor_path, tuned_path))
    if anchor["config"] != tuned["config"]:
        raise ValueError("Direction blending needs matching optimizer architectures")
    network = {key: (value.lerp(tuned["network"][key], fraction) if key.startswith("direction_head.") else value)
               for key, value in anchor["network"].items()}
    sources = {key: hashlib.sha256(path.read_bytes()).hexdigest()
               for key, path in (("anchor_sha256", anchor_path), ("tuned_sha256", tuned_path))}
    temporary = destination.with_suffix(".tmp.pt")
    torch.save(anchor | {"network": network, "direction_blend": {"fraction": fraction} | sources}, temporary)
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--examples", type=Path, default=OUTPUT / "teacher-iterations")
    parser.add_argument("--dataset", type=Path, default=PUBLIC / "dataset.json")
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--samples", type=int, default=480)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--roll-in", type=Path, help="Also query the teacher on this checkpoint's DAT-accepted states")
    parser.add_argument("--roll-in-examples", type=Path, default=OUTPUT / "student-iterations")
    parser.add_argument("--contact-training", action="store_true", help="Add double folds and DAT supervision")
    parser.add_argument("--local-contact-loss", action="store_true", help="Match the teacher's admitted move at truncated vertices")
    parser.add_argument("--direction-blend", type=Path, help="Mix the direction head from this checkpoint into --start")
    parser.add_argument("--blend-fraction", type=float, default=.25)
    args = parser.parse_args()
    if min(args.width, args.epochs, args.stride, args.samples) < 1 or not args.lr > 0:
        parser.error("Width, epochs, stride, samples, and learning rate must be positive")
    if args.local_contact_loss and not args.contact_training:
        parser.error("Local contact supervision requires --contact-training traces")
    if args.output is None:
        args.output = OUTPUT / ("width48-direction" if args.direction_blend is not None else "width48")
    if args.direction_blend is not None:
        if args.start is None or not 0 <= args.blend_fraction <= 1:
            parser.error("Direction blending requires --start and a fraction from 0 to 1")
        destination = args.output / "student.pt"
        if destination.resolve() in (args.start.resolve(), args.direction_blend.resolve()):
            parser.error("Use an output directory separate from both source checkpoints")
        args.output.mkdir(parents=True, exist_ok=True)
        save_direction_blend(args.start, args.direction_blend, destination, args.blend_fraction)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(47)
    entries = json.loads(args.dataset.read_text(encoding="utf-8"))["episodes"]
    selected = {r["name"]: r for r in entries if r.get("eligible") and r["split"] in ("train", "validation")}
    data = collect(args.dataset, args.examples, args.stride, selected, contact=args.contact_training)
    if args.roll_in is not None:
        data.extend(collect(args.dataset, args.roll_in_examples, args.stride, selected, args.roll_in,
                            contact=args.contact_training))
    fit(args, data)


if __name__ == "__main__":
    main()
