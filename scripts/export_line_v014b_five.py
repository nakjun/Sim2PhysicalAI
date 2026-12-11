"""Package native LiNE training weights for the existing five-call evaluator."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch

from nedo_compact import LEARNED_REFINEMENTS
from train_line_v014c import save_pt


def export_checkpoint(source, output, step):
    native = torch.load(source, weights_only=True, map_location="cpu")
    config = native["config"]["network"]
    parameters = sum(value.numel() for value in native["network"].values())
    if config["width"] != 48 or config["depth"] != 1 or parameters != 29142:
        raise ValueError("This export expects the original width-48 LiNE GNN")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_pt(output, {"config": config, "network": native["network"], "physical_iterations": LEARNED_REFINEMENTS,
                     "minimum_step_m": 0., "inertial_blend": 1., "dat": False,
                     "training_step": step, "source_sha256": sha256(source.read_bytes()).hexdigest()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", required=True, type=int)
    args = parser.parse_args()
    export_checkpoint(args.source, args.output, args.step)


if __name__ == "__main__":
    main()
