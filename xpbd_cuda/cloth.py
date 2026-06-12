"""High-level XPBD cloth simulator built on Numba CUDA."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from numba import cuda

from .coloring import compute_graph_coloring
from .kernels import (
    compute_constraint_priority_kernel,
    compute_particle_priority_kernel,
    predict_positions_kernel,
    reset_lambdas_kernel,
    solve_distance_xpbd_colored_kernel,
    solve_plane_collision_kernel,
    solve_sphere_collision_kernel,
    update_velocity_kernel,
)


@dataclass
class XPBDMaterial:
    """Material and integration parameters for XPBD cloth."""

    stretch_compliance: float = 1.0e-7
    shear_compliance: float = 5.0e-7
    bending_compliance: float = 5.0e-4
    damping: float = 0.995
    gravity_y: float = -9.81
    max_velocity: float = 50.0


@dataclass
class QoSConfig:
    """Perceptual priority settings for adaptive XPBD scheduling."""

    enabled: bool = False
    mode: str = "uniform"
    adaptive_threshold: float = 0.20
    adaptive_min_saved_work: float = 1_000_000.0
    gaze_radius: float = 1.5
    hand_radius: float = 0.75
    contact_radius: float = 0.25
    gaze_weight: float = 0.45
    hand_weight: float = 0.55
    contact_weight: float = 0.75
    height_weight: float = 0.0
    low_iterations: int = 2
    medium_extra_iterations: int = 2
    high_extra_iterations: int = 2
    medium_threshold: float = 0.35
    high_threshold: float = 0.50


@dataclass
class SchedulerStats:
    """Last-step scheduler statistics."""

    step_time_ms: float = 0.0
    stretch_batches: int = 0
    shear_batches: int = 0
    bending_batches: int = 0
    qos_enabled: bool = False
    qos_mode: str = "uniform"
    active_solver_mode: str = "uniform"
    estimated_qos_savings_ratio: float = 0.0
    estimated_qos_saved_work: float = 0.0
    solver_passes: int = 0


class XPBDClothSimulator:
    """CUDA XPBD cloth simulator with optional QoS-aware iteration scheduling.

    The implementation follows the structure of the reference PBD cloth project:
    particles live on a regular grid, constraints are graph-colored into
    independent CUDA batches, and the solver runs on Numba CUDA arrays.
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        physical_width: float = 2.0,
        dt: float = 1.0 / 60.0,
        substeps: int = 4,
        solver_iterations: int = 6,
        material: XPBDMaterial | None = None,
        qos: QoSConfig | None = None,
        pin_mode: str = "top_corners",
        initial_height: float = 1.5,
    ) -> None:
        if width < 3 or height < 3:
            raise ValueError("width and height must be at least 3")
        if not cuda.is_available():
            raise RuntimeError("CUDA is not available. Install a CUDA-capable driver/GPU.")

        self.width = int(width)
        self.height = int(height)
        self.num_particles = self.width * self.height
        self.physical_width = float(physical_width)
        self.spacing = self.physical_width / float(self.width - 1)
        self.physical_height = self.spacing * float(self.height - 1)
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.solver_iterations = int(solver_iterations)
        self.material = material or XPBDMaterial()
        self.qos = qos or QoSConfig()
        self.threads_per_block = 256
        self.blocks_particles = _ceil_div(self.num_particles, self.threads_per_block)
        self.stats = SchedulerStats()

        positions = self._build_initial_positions(initial_height)
        self.h_reference_pos = positions.copy()
        inv_mass = self._build_inverse_masses(pin_mode)
        faces = self._build_faces()
        self.faces = faces

        stretch, stretch_rest, shear, shear_rest, bending, bending_rest = self._build_constraints()
        self.h_stretch = stretch
        self.h_stretch_rest = stretch_rest
        self.h_shear = shear
        self.h_shear_rest = shear_rest
        self.h_bending = bending
        self.h_bending_rest = bending_rest
        self.num_stretch_constraints = len(stretch)
        self.num_shear_constraints = len(shear)
        self.num_bending_constraints = len(bending)

        self.d_pos = cuda.to_device(positions)
        self.d_pos_pred = cuda.to_device(positions.copy())
        self.d_vel = cuda.to_device(np.zeros_like(positions))
        self.d_inv_mass = cuda.to_device(inv_mass)

        self.d_stretch = cuda.to_device(stretch)
        self.d_stretch_rest = cuda.to_device(stretch_rest)
        self.d_stretch_lambda = cuda.device_array(self.num_stretch_constraints, dtype=np.float32)
        self.d_stretch_priority = cuda.to_device(np.ones(self.num_stretch_constraints, dtype=np.float32))

        self.d_shear = cuda.to_device(shear)
        self.d_shear_rest = cuda.to_device(shear_rest)
        self.d_shear_lambda = cuda.device_array(self.num_shear_constraints, dtype=np.float32)
        self.d_shear_priority = cuda.to_device(np.ones(self.num_shear_constraints, dtype=np.float32))

        self.d_bending = cuda.to_device(bending)
        self.d_bending_rest = cuda.to_device(bending_rest)
        self.d_bending_lambda = cuda.device_array(self.num_bending_constraints, dtype=np.float32)
        self.d_bending_priority = cuda.to_device(np.ones(self.num_bending_constraints, dtype=np.float32))

        self.h_stretch_batches = compute_graph_coloring(self.num_particles, stretch.tolist())
        self.h_shear_batches = compute_graph_coloring(self.num_particles, shear.tolist())
        self.h_bending_batches = compute_graph_coloring(self.num_particles, bending.tolist())
        self.stretch_batches = _to_device_batches(self.h_stretch_batches)
        self.shear_batches = _to_device_batches(self.h_shear_batches)
        self.bending_batches = _to_device_batches(self.h_bending_batches)

        self.d_particle_priority = cuda.to_device(np.ones(self.num_particles, dtype=np.float32))
        default_target = np.array(
            [self.physical_width * 0.5, initial_height, self.physical_height * 0.5],
            dtype=np.float32,
        )
        self.d_gaze_point = cuda.to_device(default_target.copy())
        self.d_hand_point = cuda.to_device(default_target.copy())
        self.h_gaze_point = default_target.copy()
        self.h_hand_point = default_target.copy()

        self.h_sphere = np.array(
            [
                self.physical_width * 0.5,
                initial_height - self.physical_width * 0.75,
                self.physical_height * 0.5,
                self.physical_width * 0.20,
            ],
            dtype=np.float32,
        )
        self.d_sphere = cuda.to_device(self.h_sphere)
        self.enable_sphere_collision = False
        self.sphere_friction = 0.02
        self.collision_margin = self.spacing * 0.25
        self.ground_y = -1.0
        self.ground_friction = 0.35
        self.qos_medium_batches = self._empty_qos_batches()
        self.qos_high_batches = self._empty_qos_batches()
        self.qos_work_estimate: dict[str, float] = {
            "uniform_work": 0.0,
            "qos_work": 0.0,
            "saved_work": 0.0,
            "estimated_savings_ratio": 0.0,
            "medium_constraint_ratio": 0.0,
            "high_constraint_ratio": 0.0,
        }
        self.h_qos_particle_priority = np.ones(self.num_particles, dtype=np.float32)
        self.h_qos_constraint_priority: dict[str, np.ndarray] = {
            "stretch": np.ones(self.num_stretch_constraints, dtype=np.float32),
            "shear": np.ones(self.num_shear_constraints, dtype=np.float32),
            "bending": np.ones(self.num_bending_constraints, dtype=np.float32),
        }
        self._rebuild_qos_batches()

    def set_qos_targets(
        self,
        *,
        gaze_point: tuple[float, float, float] | np.ndarray | None = None,
        hand_point: tuple[float, float, float] | np.ndarray | None = None,
    ) -> None:
        """Update gaze and hand targets used by QoS scheduling."""

        if gaze_point is not None:
            self.h_gaze_point = np.asarray(gaze_point, dtype=np.float32)
            self.d_gaze_point.copy_to_device(self.h_gaze_point)
        if hand_point is not None:
            self.h_hand_point = np.asarray(hand_point, dtype=np.float32)
            self.d_hand_point.copy_to_device(self.h_hand_point)
        self._rebuild_qos_batches()

    def set_sphere_collision(
        self,
        center: tuple[float, float, float] | np.ndarray,
        radius: float,
        *,
        enabled: bool = True,
        friction: float | None = None,
    ) -> None:
        self.h_sphere = np.asarray([center[0], center[1], center[2], radius], dtype=np.float32)
        self.d_sphere.copy_to_device(self.h_sphere)
        self.enable_sphere_collision = enabled
        if friction is not None:
            self.sphere_friction = float(friction)
        self._rebuild_qos_batches()

    def step(self) -> SchedulerStats:
        """Advance the simulation by one frame."""

        started = time.perf_counter()
        dt_sub = self.dt / float(self.substeps)
        active_mode = self._active_solver_mode()
        passes = 0

        for _ in range(self.substeps):
            predict_positions_kernel[self.blocks_particles, self.threads_per_block](
                self.d_pos,
                self.d_vel,
                self.d_pos_pred,
                self.d_inv_mass,
                dt_sub,
                self.material.gravity_y,
                self.num_particles,
            )

            if self.enable_sphere_collision:
                solve_sphere_collision_kernel[self.blocks_particles, self.threads_per_block](
                    self.d_pos_pred,
                    self.d_pos,
                    self.d_inv_mass,
                    self.d_sphere,
                    self.sphere_friction,
                    self.collision_margin,
                    self.num_particles,
                )

            solve_plane_collision_kernel[self.blocks_particles, self.threads_per_block](
                self.d_pos_pred,
                self.d_pos,
                self.d_inv_mass,
                self.ground_y,
                self.ground_friction,
                self.num_particles,
            )

            self._reset_lambdas()
            self._update_qos_priorities()
            passes = self._solve_constraints(dt_sub, active_mode)

            update_velocity_kernel[self.blocks_particles, self.threads_per_block](
                self.d_pos,
                self.d_vel,
                self.d_pos_pred,
                dt_sub,
                self.material.damping,
                self.material.max_velocity,
                self.num_particles,
            )

        cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.stats = SchedulerStats(
            step_time_ms=elapsed_ms,
            stretch_batches=len(self.stretch_batches),
            shear_batches=len(self.shear_batches),
            bending_batches=len(self.bending_batches),
            qos_enabled=self.qos.enabled,
            qos_mode=self.qos.mode,
            active_solver_mode=active_mode,
            estimated_qos_savings_ratio=self.qos_work_estimate["estimated_savings_ratio"],
            estimated_qos_saved_work=self.qos_work_estimate["saved_work"],
            solver_passes=passes,
        )
        return self.stats

    def get_positions(self) -> np.ndarray:
        return self.d_pos.copy_to_host()

    def get_velocities(self) -> np.ndarray:
        return self.d_vel.copy_to_host()

    def get_particle_priorities(self) -> np.ndarray:
        return self.d_particle_priority.copy_to_host()

    def get_sphere(self) -> np.ndarray | None:
        """Return ``[cx, cy, cz, radius]`` when sphere collision is enabled."""

        if not self.enable_sphere_collision:
            return None
        return self.d_sphere.copy_to_host()

    def compute_quality_metrics(self, positions: np.ndarray | None = None) -> dict[str, float]:
        """Compute CPU-side quality metrics for perceptual QoS evaluation.

        The key metrics are high-priority constraint violation and sphere contact
        penetration. They are designed to support the claim "same perceived
        quality, less time" by separating high-priority regions from the whole
        cloth.
        """

        if positions is None:
            positions = self.get_positions()

        all_constraints = (
            (self.h_stretch, self.h_stretch_rest, self.h_qos_constraint_priority["stretch"]),
            (self.h_shear, self.h_shear_rest, self.h_qos_constraint_priority["shear"]),
            (self.h_bending, self.h_bending_rest, self.h_qos_constraint_priority["bending"]),
        )
        all_abs = []
        high_abs = []
        contact_abs = []

        for constraints, rest_lengths, priorities in all_constraints:
            if constraints.size == 0:
                continue
            p0 = positions[constraints[:, 0]]
            p1 = positions[constraints[:, 1]]
            lengths = np.linalg.norm(p0 - p1, axis=1)
            abs_violation = np.abs(lengths - rest_lengths)
            all_abs.append(abs_violation)
            high_mask = priorities >= self.qos.high_threshold
            if np.any(high_mask):
                high_abs.append(abs_violation[high_mask])
            contact_mask = priorities >= self.qos.medium_threshold
            if np.any(contact_mask):
                contact_abs.append(abs_violation[contact_mask])

        particle_priority = self.h_qos_particle_priority
        high_particle_mask = particle_priority >= self.qos.high_threshold
        medium_particle_mask = particle_priority >= self.qos.medium_threshold

        sphere_pen = np.zeros(self.num_particles, dtype=np.float32)
        if self.enable_sphere_collision:
            center = self.h_sphere[:3].reshape(1, 3)
            radius = float(self.h_sphere[3]) + self.collision_margin
            dist = np.linalg.norm(positions - center, axis=1)
            sphere_pen = np.maximum(0.0, radius - dist).astype(np.float32)

        return {
            **_violation_metrics("all", _concat_or_empty(all_abs)),
            **_violation_metrics("high", _concat_or_empty(high_abs)),
            **_violation_metrics("medium", _concat_or_empty(contact_abs)),
            "high_priority_particle_ratio": float(np.mean(high_particle_mask)),
            "medium_priority_particle_ratio": float(np.mean(medium_particle_mask)),
            "contact_max_penetration": float(np.max(sphere_pen)) if sphere_pen.size else 0.0,
            "contact_mean_penetration": float(np.mean(sphere_pen)) if sphere_pen.size else 0.0,
            "contact_active_particle_ratio": float(np.mean(sphere_pen > 1e-6)) if sphere_pen.size else 0.0,
        }

    def _solve_constraints(self, dt_sub: float, active_mode: str) -> int:
        if active_mode == "uniform":
            return self._solve_uniform_constraints(dt_sub)

        schedule = (
            (
                self.stretch_batches,
                self.shear_batches,
                self.bending_batches,
                max(0, self.qos.low_iterations),
            ),
            (
                self.qos_medium_batches["stretch"],
                self.qos_medium_batches["shear"],
                self.qos_medium_batches["bending"],
                max(0, self.qos.medium_extra_iterations),
            ),
            (
                self.qos_high_batches["stretch"],
                self.qos_high_batches["shear"],
                self.qos_high_batches["bending"],
                max(0, self.qos.high_extra_iterations),
            ),
        )
        total_passes = 0
        for stretch_batches, shear_batches, bending_batches, iterations in schedule:
            for _ in range(iterations):
                total_passes += 1
                self._solve_constraint_family(
                    self.d_stretch,
                    self.d_stretch_rest,
                    self.d_stretch_lambda,
                    self.d_stretch_priority,
                    stretch_batches,
                    dt_sub,
                    self.material.stretch_compliance,
                    -1.0,
                )
                self._solve_constraint_family(
                    self.d_shear,
                    self.d_shear_rest,
                    self.d_shear_lambda,
                    self.d_shear_priority,
                    shear_batches,
                    dt_sub,
                    self.material.shear_compliance,
                    -1.0,
                )
                self._solve_constraint_family(
                    self.d_bending,
                    self.d_bending_rest,
                    self.d_bending_lambda,
                    self.d_bending_priority,
                    bending_batches,
                    dt_sub,
                    self.material.bending_compliance,
                    -1.0,
                )
        return total_passes

    def _solve_uniform_constraints(self, dt_sub: float) -> int:
        for _ in range(self.solver_iterations):
            self._solve_constraint_family(
                self.d_stretch,
                self.d_stretch_rest,
                self.d_stretch_lambda,
                self.d_stretch_priority,
                self.stretch_batches,
                dt_sub,
                self.material.stretch_compliance,
                -1.0,
            )
            self._solve_constraint_family(
                self.d_shear,
                self.d_shear_rest,
                self.d_shear_lambda,
                self.d_shear_priority,
                self.shear_batches,
                dt_sub,
                self.material.shear_compliance,
                -1.0,
            )
            self._solve_constraint_family(
                self.d_bending,
                self.d_bending_rest,
                self.d_bending_lambda,
                self.d_bending_priority,
                self.bending_batches,
                dt_sub,
                self.material.bending_compliance,
                -1.0,
            )
        return self.solver_iterations

    def _empty_qos_batches(self):
        return {"stretch": [], "shear": [], "bending": []}

    def _rebuild_qos_batches(self) -> None:
        particle_priority = self._compute_host_particle_priority()
        self.h_qos_particle_priority = particle_priority
        self.h_qos_constraint_priority = {
            "stretch": self._constraint_priorities(self.h_stretch, particle_priority),
            "shear": self._constraint_priorities(self.h_shear, particle_priority),
            "bending": self._constraint_priorities(self.h_bending, particle_priority),
        }
        self.qos_medium_batches = {
            "stretch": self._filter_batches(self.h_stretch_batches, self.h_stretch, particle_priority, self.qos.medium_threshold),
            "shear": self._filter_batches(self.h_shear_batches, self.h_shear, particle_priority, self.qos.medium_threshold),
            "bending": self._filter_batches(self.h_bending_batches, self.h_bending, particle_priority, self.qos.medium_threshold),
        }
        self.qos_high_batches = {
            "stretch": self._filter_batches(self.h_stretch_batches, self.h_stretch, particle_priority, self.qos.high_threshold),
            "shear": self._filter_batches(self.h_shear_batches, self.h_shear, particle_priority, self.qos.high_threshold),
            "bending": self._filter_batches(self.h_bending_batches, self.h_bending, particle_priority, self.qos.high_threshold),
        }
        self.qos_work_estimate = self._estimate_qos_work()

    def _estimate_qos_work(self) -> dict[str, float]:
        total_constraints = (
            self.num_stretch_constraints
            + self.num_shear_constraints
            + self.num_bending_constraints
        )
        medium_constraints = _count_device_batch_items(self.qos_medium_batches)
        high_constraints = _count_device_batch_items(self.qos_high_batches)
        uniform_work = float(total_constraints * max(0, self.solver_iterations))
        qos_work = float(
            total_constraints * max(0, self.qos.low_iterations)
            + medium_constraints * max(0, self.qos.medium_extra_iterations)
            + high_constraints * max(0, self.qos.high_extra_iterations)
        )
        saved_work = max(0.0, uniform_work - qos_work)
        if uniform_work <= 0.0:
            savings_ratio = 0.0
        else:
            savings_ratio = max(0.0, 1.0 - qos_work / uniform_work)
        return {
            "uniform_work": uniform_work,
            "qos_work": qos_work,
            "saved_work": saved_work,
            "estimated_savings_ratio": savings_ratio,
            "medium_constraint_ratio": medium_constraints / total_constraints if total_constraints else 0.0,
            "high_constraint_ratio": high_constraints / total_constraints if total_constraints else 0.0,
        }

    def _compute_host_particle_priority(self) -> np.ndarray:
        pos = self.h_reference_pos
        gaze_delta = pos - self.h_gaze_point.reshape(1, 3)
        gaze_dist_sq = np.sum(gaze_delta * gaze_delta, axis=1)
        gaze_term = np.exp(-gaze_dist_sq / max(self.qos.gaze_radius * self.qos.gaze_radius, 1e-8))

        hand_delta = pos - self.h_hand_point.reshape(1, 3)
        hand_dist_sq = np.sum(hand_delta * hand_delta, axis=1)
        hand_term = np.exp(-hand_dist_sq / max(self.qos.hand_radius * self.qos.hand_radius, 1e-8))

        contact_term = np.zeros(self.num_particles, dtype=np.float32)
        if self.enable_sphere_collision:
            sphere_delta = pos - self.h_sphere[:3].reshape(1, 3)
            surface_dist = np.abs(np.linalg.norm(sphere_delta, axis=1) - float(self.h_sphere[3]))
            contact_term = np.exp(
                -(surface_dist * surface_dist) / max(self.qos.contact_radius * self.qos.contact_radius, 1e-8)
            )

        height_term = np.zeros(self.num_particles, dtype=np.float32)
        below_hand = pos[:, 1] < self.h_hand_point[1]
        height_term[below_hand] = np.minimum(
            1.0,
            (self.h_hand_point[1] - pos[below_hand, 1]) / max(self.qos.hand_radius, 1e-8),
        )

        priority = (
            self.qos.gaze_weight * gaze_term
            + self.qos.hand_weight * hand_term
            + self.qos.contact_weight * contact_term
            + self.qos.height_weight * height_term
        )
        return np.clip(priority, 0.0, 1.0).astype(np.float32)

    def _constraint_priorities(self, constraints: np.ndarray, particle_priority: np.ndarray) -> np.ndarray:
        if constraints.size == 0:
            return np.empty(0, dtype=np.float32)
        return np.maximum(
            particle_priority[constraints[:, 0]],
            particle_priority[constraints[:, 1]],
        ).astype(np.float32)

    def _filter_batches(
        self,
        host_batches: list[np.ndarray],
        constraints: np.ndarray,
        particle_priority: np.ndarray,
        threshold: float,
    ):
        device_batches = []
        for batch in host_batches:
            if batch.size == 0:
                continue
            pairs = constraints[batch]
            active = np.maximum(particle_priority[pairs[:, 0]], particle_priority[pairs[:, 1]]) >= threshold
            filtered = batch[active].astype(np.int32)
            if filtered.size > 0:
                device_batches.append(cuda.to_device(filtered))
        return device_batches

    def _solve_constraint_family(
        self,
        d_constraints,
        d_rest,
        d_lambdas,
        d_priority,
        batches,
        dt_sub: float,
        compliance: float,
        min_priority: float,
    ) -> None:
        for batch in batches:
            blocks = _ceil_div(batch.shape[0], self.threads_per_block)
            solve_distance_xpbd_colored_kernel[blocks, self.threads_per_block](
                self.d_pos_pred,
                self.d_inv_mass,
                d_constraints,
                d_rest,
                d_lambdas,
                d_priority,
                batch,
                dt_sub,
                compliance,
                min_priority,
            )

    def _reset_lambdas(self) -> None:
        for lambdas, count in (
            (self.d_stretch_lambda, self.num_stretch_constraints),
            (self.d_shear_lambda, self.num_shear_constraints),
            (self.d_bending_lambda, self.num_bending_constraints),
        ):
            blocks = _ceil_div(count, self.threads_per_block)
            reset_lambdas_kernel[blocks, self.threads_per_block](lambdas, count)

    def _update_qos_priorities(self) -> None:
        if self._active_solver_mode() == "uniform":
            return

        compute_particle_priority_kernel[self.blocks_particles, self.threads_per_block](
            self.d_pos_pred,
            self.d_particle_priority,
            self.d_gaze_point,
            self.d_hand_point,
            self.d_sphere,
            1 if self.enable_sphere_collision else 0,
            self.qos.gaze_radius,
            self.qos.hand_radius,
            self.qos.contact_radius,
            self.qos.gaze_weight,
            self.qos.hand_weight,
            self.qos.contact_weight,
            self.qos.height_weight,
            self.num_particles,
        )

        for constraints, priority, count in (
            (self.d_stretch, self.d_stretch_priority, self.num_stretch_constraints),
            (self.d_shear, self.d_shear_priority, self.num_shear_constraints),
            (self.d_bending, self.d_bending_priority, self.num_bending_constraints),
        ):
            blocks = _ceil_div(count, self.threads_per_block)
            compute_constraint_priority_kernel[blocks, self.threads_per_block](
                self.d_particle_priority, constraints, priority, count
            )

    def _active_solver_mode(self) -> str:
        mode = self.qos.mode.lower()
        if not self.qos.enabled or mode == "uniform":
            return "uniform"
        if mode == "qos":
            return "qos"
        if mode == "adaptive":
            if (
                self.qos_work_estimate["estimated_savings_ratio"] >= self.qos.adaptive_threshold
                and self.qos_work_estimate["saved_work"] >= self.qos.adaptive_min_saved_work
            ):
                return "qos"
            return "uniform"
        raise ValueError("QoS mode must be one of: uniform, qos, adaptive")

    def _build_initial_positions(self, initial_height: float) -> np.ndarray:
        pos = np.zeros((self.num_particles, 3), dtype=np.float32)
        for y in range(self.height):
            for x in range(self.width):
                idx = y * self.width + x
                pos[idx, 0] = x * self.spacing
                pos[idx, 1] = initial_height
                pos[idx, 2] = y * self.spacing
        return pos

    def _build_inverse_masses(self, pin_mode: str) -> np.ndarray:
        inv_mass = np.ones(self.num_particles, dtype=np.float32)
        pin_mode = pin_mode.lower()
        if pin_mode == "none":
            return inv_mass
        if pin_mode == "top_corners":
            inv_mass[0] = 0.0
            inv_mass[self.width - 1] = 0.0
            return inv_mass
        if pin_mode == "top_edge":
            inv_mass[: self.width] = 0.0
            return inv_mass
        raise ValueError("pin_mode must be one of: none, top_corners, top_edge")

    def _build_constraints(self):
        stretch: list[tuple[int, int]] = []
        shear: list[tuple[int, int]] = []
        bending: list[tuple[int, int]] = []
        stretch_rest: list[float] = []
        shear_rest: list[float] = []
        bending_rest: list[float] = []

        diag = self.spacing * math.sqrt(2.0)
        bend = self.spacing * 2.0
        for y in range(self.height):
            for x in range(self.width):
                idx = y * self.width + x
                if x + 1 < self.width:
                    stretch.append((idx, idx + 1))
                    stretch_rest.append(self.spacing)
                if y + 1 < self.height:
                    stretch.append((idx, idx + self.width))
                    stretch_rest.append(self.spacing)
                if x + 1 < self.width and y + 1 < self.height:
                    shear.append((idx, idx + self.width + 1))
                    shear_rest.append(diag)
                    shear.append((idx + 1, idx + self.width))
                    shear_rest.append(diag)
                if x + 2 < self.width:
                    bending.append((idx, idx + 2))
                    bending_rest.append(bend)
                if y + 2 < self.height:
                    bending.append((idx, idx + 2 * self.width))
                    bending_rest.append(bend)

        return (
            np.asarray(stretch, dtype=np.int32),
            np.asarray(stretch_rest, dtype=np.float32),
            np.asarray(shear, dtype=np.int32),
            np.asarray(shear_rest, dtype=np.float32),
            np.asarray(bending, dtype=np.int32),
            np.asarray(bending_rest, dtype=np.float32),
        )

    def _build_faces(self) -> np.ndarray:
        faces = []
        for y in range(self.height - 1):
            for x in range(self.width - 1):
                idx = y * self.width + x
                faces.append((idx, idx + 1, idx + self.width + 1))
                faces.append((idx, idx + self.width + 1, idx + self.width))
        return np.asarray(faces, dtype=np.int32)


def _to_device_batches(batches: list[np.ndarray]):
    return [cuda.to_device(batch) for batch in batches]


def _ceil_div(n: int, d: int) -> int:
    return (int(n) + int(d) - 1) // int(d)


def _count_device_batch_items(batch_groups: dict[str, list]) -> int:
    count = 0
    for batches in batch_groups.values():
        for batch in batches:
            count += int(batch.shape[0])
    return count


def _concat_or_empty(parts: list[np.ndarray]) -> np.ndarray:
    if not parts:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(parts)


def _violation_metrics(prefix: str, values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            f"{prefix}_constraint_rms": float("nan"),
            f"{prefix}_constraint_mean_abs": float("nan"),
            f"{prefix}_constraint_max_abs": float("nan"),
        }
    return {
        f"{prefix}_constraint_rms": float(np.sqrt(np.mean(values * values))),
        f"{prefix}_constraint_mean_abs": float(np.mean(values)),
        f"{prefix}_constraint_max_abs": float(np.max(values)),
    }
