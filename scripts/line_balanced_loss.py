"""Dimensionless, teacher-free trajectory/contact objectives for LiNE v0.17C."""

import math
import torch


PROFILE = {
    'physical_weight': .10, 'pose_weight': 1., 'motion_weight': .25,
    'terminal_weight': .5, 'pose_scale_mm': 10., 'motion_scale_mm': 2.,
    'contact_scale_mm': 1.5, 'contact_tail_fraction': .10,
    'pose_tail_fraction': .20, 'stretch_weight': .20, 'acceleration_weight': .005,
    'path_samples': [.25, .5, .75, 1.],
}
LOSSES = {'position_weight': 0., 'contact_weights': (.5, .5),
          'self_proposal_weight': .1, 'robot_proposal_weight': .1,
          'mask_inactive_contacts': True, 'isolate_contact_queries': True,
          'balanced_objective': PROFILE}
STAGES = [
    {'id': 1, 'name': '일반 운동 중심 + 접촉 유지', 'updates': 500, 'horizon': 8, 'mix': [.7,.15,.15]},
    {'id': 2, 'name': '자기접촉 중심 + 형상·로봇 유지', 'updates': 1500, 'horizon': 16, 'mix': [.3,.5,.2]},
    {'id': 3, 'name': '로봇·외부 접촉 + 형상·자기접촉', 'updates': 2000, 'horizon': 32, 'mix': [.2,.3,.5]},
]


def mean_and_tail(values, fraction):
    """Keep both global accuracy and the worst vertices/contacts visible."""
    if not values.numel():
        return values.sum()
    flat = values.reshape(-1)
    k = max(1, math.ceil(flat.numel() * fraction))
    return .5 * (flat.mean() + flat.topk(k).values.mean())


def contact_objective(gap, radius, profile=PROFILE):
    depth = (radius-gap).relu() * (1000./profile['contact_scale_mm'])
    active = depth[depth.detach() > 0]
    # Quadratic near contact; linear beyond 3 mm avoids one corrupt/deep
    # contact dominating all other gradients. The loss remains unbounded.
    robust = torch.where(active < 2., .5*active.square(), 2.*active-2.)
    return mean_and_tail(robust, profile['contact_tail_fraction'])


def trajectory_objectives(candidate, previous, target, previous_target, free, profile=PROFILE):
    error = (candidate-target)[free] * (1000./profile['pose_scale_mm'])
    motion = (candidate-previous-target+previous_target)[free] * (1000./profile['motion_scale_mm'])
    pose = mean_and_tail(error.square().sum(-1), profile['pose_tail_fraction'])
    delta = motion.square().sum(-1).mean() if motion.numel() else motion.sum()
    return pose, delta
