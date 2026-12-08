"""Build and audit multi-resolution NeDO contact-pair training examples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import json
from pathlib import Path

import numpy as np

from check_nedo_fold import check, ipc
from run_nedo_multires import DEFAULT_OUTPUT, GRIPS_CM, RESOLUTIONS, matches


CONTACT_M = 0.003
CONTACT_SEARCH_DEPTH = 8
CONTACT_ROUNDOFF_M = 1e-9
FRAME_STRIDE = 24
MAX_NEGATIVES_PER_EPISODE = 4096
SCHEMA_VERSION = 2
SPLITS = ("train", "validation", "test_motion", "test_resolution", "test_joint", "analysis_only")
FEATURE_NAMES = (
    "is_vertex_triangle", "is_edge_edge", "start_distance_by_contact_radius",
    "proposed_end_distance_by_contact_radius",
    *(f"start_p{i}_{axis}_centered_by_contact_radius" for i in range(4) for axis in "xyz"),
    *(f"delta_p{i}_{axis}_by_contact_radius" for i in range(4) for axis in "xyz"),
)
PAIR_DTYPE = np.dtype([
    ("trace_index", "i4"), ("pair_kind", "u1"), ("primitive_ids", "i4", (2,)),
    ("started_within_3mm", "?"), ("target_enter_3mm_valid", "?"),
    ("target_enter_3mm", "?"), ("target_intersect_0mm", "?"),
    ("toi_3mm", "f4"), ("toi_0mm", "f4"), ("features", "f4", (len(FEATURE_NAMES),)),
])
SAFETY_FIELDS = ("pose_intersections_frames", "unsafe_committed_frame_segments", "unsafe_accepted_iteration_traces")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def safety_report(directory, summary):
    path = directory / "fold_ccd_summary.json"
    if not path.is_file():
        check(directory, label_candidates=False)
    report = read_json(path)
    steps = summary["physical_steps"]
    if (report["poses_checked"] != steps + 1 or report["frame_segments_checked"] != steps
            or report["iterations_including_inertial_checked"] != summary["dat_trials"]):
        raise ValueError(f"Incomplete CCD audit for {directory.name}")
    return report


def contact_entry(pair, start, delta, kind, distance_start, distance_end):
    """Find a witnessed entry or certify separation with a relative-motion bound."""
    split = kind + 1  # Point vs. triangle, or two endpoints vs. two endpoints.
    motion = delta.reshape(4, 3)
    relative = motion[:split, None] - motion[None, split:]
    speed = np.sqrt(np.einsum("ijk,ijk->ij", relative, relative).max())
    intervals = [(0.0, 1.0, distance_start, distance_end, 0)]
    unresolved = False
    while intervals:
        lo, hi, d_lo, d_hi, depth = intervals.pop()
        # Distance to a convex primitive is bounded by the maximum relative
        # vertex motion. Every time is within half an interval of an endpoint.
        if min(d_lo, d_hi) - speed * (hi - lo) / 2 > CONTACT_M + CONTACT_ROUNDOFF_M:
            continue
        if d_lo <= CONTACT_M:
            return True, True, lo
        if depth == CONTACT_SEARCH_DEPTH:
            if d_hi <= CONTACT_M:
                return True, True, hi
            unresolved = True
            continue
        mid = (lo + hi) / 2
        d_mid = np.sqrt(max(0.0, pair.compute_distance(start + mid * delta)))
        intervals.append((mid, hi, d_mid, d_hi, depth + 1))
        intervals.append((lo, mid, d_lo, d_mid, depth + 1))
    return False, not unresolved, np.nan


def trial_examples(mesh, start, proposal, trace_index, can_intersect, candidates, broad_phase, ccd):
    # Each primitive's swept box is expanded by half the pairwise distance threshold.
    start, proposal = np.asfortranarray(start), np.asfortranarray(proposal)
    candidates.build(mesh, start, proposal, CONTACT_M / 2, broad_phase)
    edges, faces = mesh.edges, mesh.faces
    for kind, pairs in enumerate((candidates.fv_candidates, candidates.ee_candidates)):
        for pair in pairs:
            a = pair.dof(start, edges, faces)
            b = pair.dof(proposal, edges, faces)
            start_distance = np.sqrt(max(0.0, pair.compute_distance(a)))
            end_distance = np.sqrt(max(0.0, pair.compute_distance(b)))
            delta = b - a
            started_close = start_distance <= CONTACT_M
            enters, valid, toi_3mm = ((False, False, np.nan) if started_close else
                                      contact_entry(pair, a, delta, kind, start_distance, end_distance))
            intersects, toi_0mm = pair.ccd(a, b, 0.0, 1.0, ccd) if can_intersect else (False, np.nan)
            ids = ((pair.vertex_id, pair.face_id) if kind == 0 else (pair.edge0_id, pair.edge1_id))
            positions = a.reshape(4, 3)
            features = np.concatenate((
                [kind == 0, kind == 1, start_distance / CONTACT_M, end_distance / CONTACT_M],
                ((positions - positions.mean(axis=0)) / CONTACT_M).ravel(), delta.ravel() / CONTACT_M,
            ))
            yield (trace_index, kind, ids, started_close, valid, enters, intersects, toi_3mm,
                   toi_0mm if intersects else np.nan, features)


def count_labels(rows):
    counts = {name: int(rows[name].sum()) for name in
              ("started_within_3mm", "target_enter_3mm_valid", "target_enter_3mm", "target_intersect_0mm")}
    return {"pairs": len(rows), "undecided_3mm": len(rows) - counts["started_within_3mm"]
            - counts["target_enter_3mm_valid"], **counts}


def extract_episode(task):
    root, spec = task
    name = spec["episode"]
    directory = root / "episodes" / name
    report_file, data_file = directory / "contact_labels.json", directory / "contact_pairs.npz"
    if report_file.is_file() and data_file.is_file():
        cached = read_json(report_file)
        if cached["schema_version"] == SCHEMA_VERSION:
            return spec | cached

    summary = read_json(directory / "fold_summary.json")
    if not matches(summary, spec):
        raise ValueError(f"Archive conditions do not match {name}")
    print(f"{name}: auditing NeDO trajectories", flush=True)
    report = safety_report(directory, summary)
    safety = {key: len(report[key]) for key in SAFETY_FIELDS}
    with np.load(directory / "fold_trajectory.npz") as data:
        mesh = ipc.CollisionMesh(data["rest"].astype(np.float64), data["edges"].astype(np.int32),
                                 data["faces"].astype(np.int32))
    with np.load(directory / "fold_dat_trace.npz") as data:
        frames, iterations = data["frame"], data["iteration"]
        regular = (frames % FRAME_STRIDE == 0) & np.isin(iterations, (0, iterations.max()))
        unsafe = frozenset(report["unsafe_raw_proposal_traces"])
        sampled = np.union1d(np.flatnonzero(regular), list(unsafe)).astype(int)
        starts = data["current"][sampled].astype(np.float64)
        proposals = data["raw_proposal"][sampled].astype(np.float64)
    if not (np.isfinite(starts).all() and np.isfinite(proposals).all()):
        raise ValueError(f"Non-finite input geometry in {name}")

    candidates, broad_phase = ipc.Candidates(), ipc.SweepAndPrune()
    ccd = ipc.TightInclusionCCD(conservative_rescaling=1.0)
    valid = np.ones(len(sampled), dtype=bool)
    if any(safety.values()):
        valid = np.array([not ipc.has_intersections(mesh, x, broad_phase) for x in starts])
    rows = np.fromiter(chain.from_iterable(
        trial_examples(mesh, a, b, i, i in unsafe, candidates, broad_phase, ccd)
        for i, a, b in zip(sampled[valid], starts[valid], proposals[valid])
    ), dtype=PAIR_DTYPE)
    if not unsafe.intersection(sampled[valid]).issubset(rows["trace_index"][rows["target_intersect_0mm"]]):
        raise ValueError(f"Pair labels do not reproduce raw swept hits for {name}")

    before_sampling = count_labels(rows)
    risk = rows["target_enter_3mm"] | rows["target_intersect_0mm"]
    negatives = np.flatnonzero(~risk)
    if len(negatives) > MAX_NEGATIVES_PER_EPISODE:
        rng = np.random.default_rng([spec["resolution"], spec["grip_group"], SCHEMA_VERSION])
        negatives = rng.choice(negatives, size=MAX_NEGATIVES_PER_EPISODE, replace=False)
        rows = rows[np.sort(np.concatenate((np.flatnonzero(risk), negatives)))]

    indices = rows["trace_index"]
    np.savez_compressed(data_file, **{key: rows[key] for key in PAIR_DTYPE.names},
                        frame=frames[indices], iteration=iterations[indices])
    stats = {"schema_version": SCHEMA_VERSION, "accepted_trajectory_passes_audit": not any(safety.values()),
             "safety_audit": safety, "trial_paths_labeled": int(valid.sum()),
             "trial_paths_skipped_due_to_start_intersections": int((~valid).sum()),
             "raw_intersecting_trial_paths": len(unsafe), "before_negative_subsampling": before_sampling,
             **count_labels(rows)}
    write_json(report_file, stats)
    print(f"{name}: {len(rows):,} pairs, {stats['target_enter_3mm']:,} enter 3 mm, "
          f"{stats['target_intersect_0mm']:,} hit 0 mm", flush=True)
    return spec | stats


def combine(output, episodes):
    chunks = []
    for index, episode in enumerate(episodes):
        with np.load(output / "episodes" / episode["episode"] / "contact_pairs.npz") as data:
            rows = {key: data[key] for key in data.files}
        count = len(rows["trace_index"])
        chunks.append(rows | {"episode_index": np.full(count, index, dtype=np.int16),
                              "resolution": np.full(count, episode["resolution"], dtype=np.uint8),
                              "split_id": np.full(count, SPLITS.index(episode["split"]), dtype=np.uint8)})
    combined = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
    features = combined["features"]
    if not np.isfinite(features).all() or features.shape != (len(combined["trace_index"]), len(FEATURE_NAMES)):
        raise ValueError("Invalid feature shape or values")
    valid_entry = combined["target_enter_3mm_valid"]
    if np.any(combined["started_within_3mm"] & valid_entry) or np.any(combined["target_enter_3mm"] & ~valid_entry):
        raise ValueError("Inconsistent contact-entry validity mask")
    for label, toi in (("target_enter_3mm", "toi_3mm"), ("target_intersect_0mm", "toi_0mm")):
        times, hits = combined[toi], combined[label]
        if not (np.isnan(times[~hits]).all() and np.all((times[hits] >= 0) & (times[hits] <= 1))):
            raise ValueError(f"Invalid times for {label}")
    manifest = {"schema_version": SCHEMA_VERSION, "contact_radius_m": CONTACT_M, "feature_names": FEATURE_NAMES,
                "contact_search_depth": CONTACT_SEARCH_DEPTH, "contact_roundoff_margin_m": CONTACT_ROUNDOFF_M,
                "splits_in_id_order": SPLITS, "candidate_types_in_id_order": ["vertex-triangle", "edge-edge"],
                "frame_stride": FRAME_STRIDE, "max_negatives_per_episode": MAX_NEGATIVES_PER_EPISODE,
                "episodes_in_index_order": episodes, "totals": report_counts(episodes),
                "by_resolution": {r: report_counts([e for e in episodes if e["resolution"] == r]) for r in RESOLUTIONS},
                "by_split": {s: report_counts([e for e in episodes if e["split"] == s]) for s in SPLITS}}
    np.savez_compressed(output / "contact_pairs.npz", **combined)
    write_json(output / "dataset_manifest.json", manifest)
    print(json.dumps(manifest["totals"], indent=2), flush=True)


def report_counts(episodes):
    keys = ("pairs", "target_enter_3mm_valid", "target_enter_3mm", "undecided_3mm", "target_intersect_0mm",
            "trial_paths_labeled")
    return {"episodes": len(episodes), **{key: sum(e[key] for e in episodes) for key in keys}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resolutions", type=int, choices=RESOLUTIONS, nargs="+", default=RESOLUTIONS)
    parser.add_argument("--extract-only", action="store_true", help="Audit and label episodes without assembling the dataset")
    args = parser.parse_args()
    specs = sorted(read_json(args.output / "episodes.json")["episodes"], key=lambda x: x["episode"])
    selected = [spec for spec in specs if spec["resolution"] in args.resolutions]
    if not selected:
        parser.error("No generated episodes match the requested resolutions")
    work = [(args.output, spec) for spec in selected]
    if args.workers == 1:
        episodes = list(map(extract_episode, work))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            episodes = list(pool.map(extract_episode, work))
    if not args.extract_only:
        expected = {(r, g) for r in RESOLUTIONS for g in range(1, len(GRIPS_CM) + 1)}
        if {(e["resolution"], e["grip_group"]) for e in episodes} != expected:
            parser.error("The combined dataset requires every resolution and grip group. Use --extract-only for subsets.")
        combine(args.output, episodes)


if __name__ == "__main__":
    main()
