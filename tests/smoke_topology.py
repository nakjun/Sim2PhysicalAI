"""CPU-only topology checks for the XPBD cloth package."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from xpbd_cuda.coloring import compute_graph_coloring


def test_coloring_batches_are_independent() -> None:
    constraints = [(0, 1), (1, 2), (2, 3), (0, 3), (4, 5)]
    batches = compute_graph_coloring(6, constraints)
    assert batches
    for batch in batches:
        used = set()
        for c_idx in batch:
            i, j = constraints[int(c_idx)]
            assert i not in used
            assert j not in used
            used.add(i)
            used.add(j)


if __name__ == "__main__":
    test_coloring_batches_are_independent()
    print("topology smoke test passed")
