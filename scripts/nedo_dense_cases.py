"""Held-out multi-gripper cloth trajectories on matched 60 cm square meshes."""

import math

from run_nedo_hard_tests import ease


MOTIONS = {
    "stagger_and_sweep": {"title": "Three-point staggered fold and sweep",
                          "grips_cm": [[15, 0], [30, -22.5], [30, 22.5]], "duration_s": 2.05},
    "split_reopen": {"title": "Asymmetric reopen, twist and refold",
                     "grips_cm": [[30, -15], [30, 15]], "duration_s": 2.20},
}
DENSE_SUITE = {f"{motion}_{resolution}": spec | {"motion": motion, "resolution": resolution, "hold_s": 0.30}
               for motion, spec in MOTIONS.items() for resolution in (33, 41)}


def dense_targets(motion, rest, grip, pinned, t, duration, final_gap):
    targets = rest[pinned].clone()
    rows = grip[pinned].nonzero().flatten().tolist()
    angles = []
    for k, row in enumerate(rows):
        radius = float(targets[row, 0])
        gap = final_gap + 0.001 * k
        end_angle = math.pi - math.asin(gap / radius)
        if motion == "stagger_and_sweep":
            # The interior grip leads. Staggered outer grips draw in the sides
            # before all three drag the folded layer along the fixed half.
            start = (0.0, 0.17, 0.28)[k]
            finish = (1.29, 1.47, 1.57)[k]
            progress = ease(t, start, finish)
            sweep = ease(t, 1.55, duration)
            angle = end_angle * progress
            x_slide = (0.014 if k == 0 else 0.031) * sweep
            z_slide = (0.018 if k == 1 else -0.015 if k == 2 else 0.0) * math.sin(math.pi * progress)
            z_slide += 0.062 * sweep
            lift = 0.004 * math.sin(math.pi * sweep)
        elif motion == "split_reopen":
            # The negative-z corner reopens substantially while the other end
            # remains folded. Sliding in opposite directions twists the overlap.
            fold = ease(t, 0.14 * k, 1.02 + 0.15 * k)
            reopen = ease(t, 1.08 + 0.16 * k, 1.48 + 0.08 * k) - ease(t, 1.48 + 0.08 * k, duration)
            angle = end_angle * fold - math.radians((52, 13)[k]) * reopen
            sweep = ease(t, 1.22, 1.94)
            x_slide = (0.018, 0.008)[k] * sweep
            z_slide = (-0.042, 0.035)[k] * sweep
            lift = 0.0
        else:
            raise ValueError(f"Unknown dense motion {motion}")
        targets[row, 0] = radius * math.cos(angle) + x_slide
        targets[row, 1] = radius * math.sin(angle) + lift
        targets[row, 2] += z_slide
        angles.append(angle)
    return targets, sum(angles) / len(angles)
