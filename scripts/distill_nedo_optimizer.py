"""Train a narrower recurrent NeDO-compatible optimizer by update distillation."""

import argparse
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


class TeacherTrace:
    def __init__(self, stride, teacher_query=None):
        self.stride = stride
        self.teacher_query = teacher_query
        self.values = {key: [] for key in ("features", "direction", "controller", "log_scale", "pinned")}

    def collects(self, frame, iteration):
        return frame % self.stride == 0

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
        if self.teacher_query is not None:
            update, history = solver.network_update(inputs)
        log_scale = history.log_scale.clamp_max(solver.max_log_scale)
        limited = update * (log_scale - history.log_scale).exp()
        return solver.evaluate_update(state, control, limited, History(history.last_gradient, limited, log_scale),
                                      compute_energy=False)

    def arrays(self):
        return {key: as_array(torch.stack(series)) for key, series in self.values.items()}


def collect(dataset, folder, stride, entries, rollin_path=None):
    from nedo.nn.network import MeshGraph

    folder.mkdir(parents=True, exist_ok=True)
    meta = []
    original_digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    rollin_digest = hashlib.sha256(rollin_path.read_bytes()).hexdigest() if rollin_path is not None else ""
    rollin = load_optimizer(rollin_path) if rollin_path is not None else None
    for name in (*TRAIN, *VALIDATION):
        train = name in TRAIN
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
            trace = TeacherTrace(stride, teacher_query=teacher_query)
            exp.run(rollin, 6 if rollin is not None else 10, capture=trace, guard_commit=rollin is not None)
            arrays = trace.arrays()
            if not all(np.isfinite(value).all() for value in arrays.values()):
                raise ValueError(f"Nonfinite teacher state in {name}")
            topology = exp.solver.graph
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays, neighbors=as_array(topology.neighbors), row_ptr=as_array(topology.row_ptr),
                                stride=stride, teacher=original_digest, rollin=rollin_digest)
            tmp.replace(path)
        with np.load(path) as data:
            if data["stride"] != stride or str(data["teacher"]) != original_digest:
                raise ValueError(f"The cached distillation data belongs to different settings: {path}")
            if str(data["rollin"] if "rollin" in data else "") != rollin_digest:
                raise ValueError(f"The cached roll-in data belongs to a different Student: {path}")
            count = len(data["features"])
            graph = MeshGraph(torch.as_tensor(data["neighbors"], device="cuda"),
                              torch.as_tensor(data["row_ptr"], device="cuda"))
            item = {key: torch.as_tensor(data[key], device="cuda") for key in
                    ("features", "direction", "controller", "log_scale", "pinned")}
        label = f"{name}-rollin" if rollin is not None else name
        meta.append((label, entry["split"], count, graph, item))
        print(name, entry["split"], count, "teacher iterations", flush=True)
    write_json(folder / "manifest.json", {"checkpoint_sha256": original_digest, "rollin_sha256": rollin_digest,
               "frame_stride": stride,
               "dataset": str(dataset), "episodes": [{"name": n, "split": s, "samples": c} for n, s, c, _, _ in meta]})
    return meta


class BatchedMesh:
    def __init__(self, graph, vertices):
        self.graph = graph
        self.vertices = vertices

    def neighbor_mean(self, values):
        x = values.reshape(-1, self.vertices, values.shape[-1]).transpose(0, 1).contiguous()
        return self.graph.neighbor_mean(x).transpose(0, 1).reshape_as(values)


def loss(network, graph, data, indices):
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
    return result + .65 * imitation + .30 * adaptive


@torch.no_grad()
def validate(network, data):
    measures = {}
    for name, _, count, graph, row in data:
        subset = torch.linspace(0, count - 1, min(384, count), device="cuda").long()
        measures[name] = float(torch.stack([loss(network, graph, row, ids) for ids in subset.split(8)]).mean())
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
              "optimizer": "Muon + AdamW", "lr_initial": args.lr, "lr_final": 1e-7, "epochs_run": []}
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = []
        for _, _, count, graph, row in train:
            choices = torch.randperm(count, device="cuda")[:args.samples]
            for indices in choices.split(8):
                for o in optimizers:
                    o.zero_grad(set_to_none=True)
                error = loss(model, graph, row, indices)
                error.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                for o in optimizers:
                    o.step()
                train_loss.append(float(error.detach()))
        for scheduler in schedulers:
            scheduler.step()
        errors = validate(model.eval(), val)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "width48")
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
    args = parser.parse_args()
    if min(args.width, args.epochs, args.stride, args.samples) < 1 or not args.lr > 0:
        parser.error("Width, epochs, stride, samples, and learning rate must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(47)
    args.output.mkdir(parents=True, exist_ok=True)
    entries = json.loads(args.dataset.read_text(encoding="utf-8"))["episodes"]
    selected = {r["name"]: r for r in entries if r.get("eligible") and r["split"] in ("train", "validation")}
    data = collect(args.dataset, args.examples, args.stride, selected)
    if args.roll_in is not None:
        data.extend(collect(args.dataset, args.roll_in_examples, args.stride, selected, args.roll_in))
    fit(args, data)


if __name__ == "__main__":
    main()
