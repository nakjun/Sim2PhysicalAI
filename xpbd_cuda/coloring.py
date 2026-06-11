"""Constraint graph coloring utilities.

The CUDA solver updates particle positions in-place. Constraints that share a
particle must therefore be separated into different batches to avoid write
races without relying on atomics for the common distance solve path.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_graph_coloring(
    num_particles: int, constraints: Sequence[Sequence[int]]
) -> list[np.ndarray]:
    """Greedily color pair constraints into independent batches.

    Args:
        num_particles: Number of particles in the mesh.
        constraints: Sequence of ``(i, j)`` particle index pairs.

    Returns:
        A list of int32 arrays. Each array contains constraint indices that can
        be solved in parallel because no two constraints in the same batch share
        a particle.
    """

    if num_particles <= 0:
        raise ValueError("num_particles must be positive")

    num_constraints = len(constraints)
    if num_constraints == 0:
        return []

    particle_to_constraints: list[list[int]] = [[] for _ in range(num_particles)]
    for c_idx, pair in enumerate(constraints):
        i, j = int(pair[0]), int(pair[1])
        if i < 0 or i >= num_particles or j < 0 or j >= num_particles:
            raise ValueError(f"constraint {c_idx} has an out-of-range particle index")
        particle_to_constraints[i].append(c_idx)
        particle_to_constraints[j].append(c_idx)

    colors = [-1] * num_constraints
    num_colors = 0

    for c_idx, pair in enumerate(constraints):
        i, j = int(pair[0]), int(pair[1])
        used = set()
        for neighbor in particle_to_constraints[i]:
            color = colors[neighbor]
            if color >= 0:
                used.add(color)
        for neighbor in particle_to_constraints[j]:
            color = colors[neighbor]
            if color >= 0:
                used.add(color)

        color = 0
        while color in used:
            color += 1
        colors[c_idx] = color
        num_colors = max(num_colors, color + 1)

    batches: list[list[int]] = [[] for _ in range(num_colors)]
    for c_idx, color in enumerate(colors):
        batches[color].append(c_idx)

    return [np.asarray(batch, dtype=np.int32) for batch in batches if batch]
