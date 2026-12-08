"""Compare high-frequency motion and late settling in saved GT/Pred trajectories."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "outputs" / "nedo-acceleration" / "dense-holdout"
CUTOFFS_HZ = (15, 20, 30)
MAIN_CUTOFF_HZ = 20
EDGE_TRIM_S = 0.05
SETTLING_EXCLUSION_S = 0.10
METHOD_NAMES = {"fixed10": "GT", "warm6": "Pred"}
CONTROL = "fixed6"
CONTROL_NAME = "NeDO 6 iterations"


def rest_area_weights(rest, faces, free):
    tri = rest[faces].astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    vertex_area = np.bincount(faces.ravel(), weights=np.repeat(area / 3, 3), minlength=len(rest))
    weights = vertex_area[free]
    return weights / weights.sum()


def rms_over_space(values, weights):
    return np.sqrt(np.einsum("tvc,tvc,v->t", values, values, weights, optimize=True))


def high_pass(values, sample_hz, cutoff_hz):
    filter_sos = butter(4, cutoff_hz, btype="highpass", fs=sample_hz, output="sos")
    return sosfiltfilt(filter_sos, values, axis=0)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def read_case(directory, spec):
    files = ("time_s", "positions", "velocities", "rest", "faces", "pinned", "pin_targets")
    methods = METHOD_NAMES.copy()
    if (directory / CONTROL / "rollout.json").is_file():
        methods[CONTROL] = CONTROL_NAME
    by_method = {}
    for method in methods:
        path = directory / method / "fold_trajectory.npz"
        with np.load(path) as archive:
            by_method[method] = {key: archive[key] for key in files}
    gt = by_method["fixed10"]
    for method, trajectory in by_method.items():
        if method != "fixed10":
            for key in ("time_s", "rest", "faces", "pinned", "pin_targets"):
                np.testing.assert_array_equal(gt[key], trajectory[key])

    time = gt["time_s"]
    dt = np.diff(time)
    if not np.allclose(dt, dt[0], rtol=1e-10, atol=1e-10):
        raise ValueError(f"Expected uniform sampling in {directory.name}")
    fs = 1 / dt[0]
    hold_start = spec["duration_s"]
    late_start, late_end = hold_start + SETTLING_EXCLUSION_S, time[-1] - EDGE_TRIM_S
    within = lambda a, b: (time >= a - 1e-9) & (time < b - 1e-9)
    moving = within(EDGE_TRIM_S, hold_start - EDGE_TRIM_S)
    late_hold = within(late_start, late_end)
    if not moving.any() or not late_hold.any():
        raise ValueError(f"Missing comparison window in {directory.name}")
    hold_commands = gt["pin_targets"][time >= hold_start - 1e-9]
    if np.abs(hold_commands - hold_commands[0]).max() > 1e-7:
        raise ValueError(f"Pin commands changed during the hold in {directory.name}")

    free = ~gt["pinned"]
    weights = rest_area_weights(gt["rest"], gt["faces"], free)
    curves = {}
    records = {}
    for method, data in by_method.items():
        pos = data["positions"][:, free].astype(np.float64) * 1000
        vel = data["velocities"][:, free].astype(np.float64) * 1000
        if not np.isfinite(pos).all() or not np.isfinite(vel).all():
            raise ValueError(f"Non-finite trajectory in {directory.name}/{method}")
        bands = {}
        for hz in CUTOFFS_HZ:
            trace = rms_over_space(high_pass(pos, fs, hz), weights)
            bands[str(hz)] = {"moving_rms_mm": rms(trace[moving]), "late_hold_rms_mm": rms(trace[late_hold]),
                              "moving_p95_mm": float(np.percentile(trace[moving], 95))}
            if hz == MAIN_CUTOFF_HZ:
                curves[method] = trace
        records[methods[method]] = {"cutoffs_hz": bands,
                                    "late_hold_speed_mm_s": rms(rms_over_space(vel[late_hold], weights))}

    return {"spec": spec, "vertices": len(free), "free_vertices": int(free.sum()), "sampling_hz": fs,
            "moving_window_s": [EDGE_TRIM_S, hold_start - EDGE_TRIM_S],
            "late_hold_window_s": [late_start, late_end], "hold_start_s": hold_start,
            "moving_frames": int(moving.sum()), "late_hold_frames": int(late_hold.sum()), "methods": records}, time, curves


def plot(cases, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#284654", "xtick.color": "#405660", "ytick.color": "#405660"})
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.5), sharey=True)
    fig.patch.set_facecolor("#ffffff")
    colors = {"fixed10": "#125584", "warm6": "#bf4a27", CONTROL: "#60529a"}
    names = METHOD_NAMES | {CONTROL: CONTROL_NAME}
    for ax, (record, time, curves) in zip(axes.flat, cases):
        for method, values in curves.items():
            ax.plot(time, values, color=colors[method], linewidth=1.3,
                    linestyle="--" if method == CONTROL else "-", label=names[method])
        ax.axvspan(record["hold_start_s"], time[-1], color="#dcece8", alpha=0.53, label="Hold")
        ax.axvspan(*record["late_hold_window_s"], color="#abcac0", alpha=0.42, label="Measured hold")
        ax.set_xlim(EDGE_TRIM_S, time[-1] - EDGE_TRIM_S)
        ax.set_yscale("log")
        ax.grid(alpha=0.26, which="major", axis="y", color="#91a7b0")
        motion = "Three-point fold and slide" if record["spec"]["motion"] == "stagger_and_sweep" else "Asymmetric reopen and refold"
        ax.set_title(f"{motion}  |  {record['vertices']:,} vertices", loc="left", fontsize=11, color="#173443", pad=9)
    axes[0, 0].set_ylabel("Position residual RMS (mm)")
    axes[1, 0].set_ylabel("Position residual RMS (mm)")
    for ax in axes[1]:
        ax.set_xlabel("Simulation time (s)")
    legend = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    labels = [label for label in (*names.values(), "Hold", "Measured hold") if label in legend]
    fig.legend([legend[label] for label in labels], labels, ncol=len(labels), loc="upper left",
               bbox_to_anchor=(0.069, 0.921), frameon=False, fontsize=10)
    fig.suptitle(f"Cloth motion above a {MAIN_CUTOFF_HZ} Hz high-pass cutoff", x=0.081, y=0.974, ha="left",
                 fontsize=19, fontweight="bold", color="#173443")
    fig.text(0.081, 0.026, "Area-weighted RMS over free vertices. Log scale. Green shows the stationary gripper interval.",
             color="#405660", fontsize=9)
    fig.subplots_adjust(left=0.082, right=0.987, top=0.843, bottom=0.102, hspace=0.34, wspace=0.17)
    fig.savefig(output / "jitter_comparison.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.data / "jitter"
    output.mkdir(parents=True, exist_ok=True)
    experiment = json.loads((args.data / "results.json").read_text(encoding="utf-8"))
    cases = {key: read_case(args.data / "traces" / key, value["spec"])
             for key, value in experiment["cases"]["warm6"].items()}
    summary = {"primary_cutoff_hz": MAIN_CUTOFF_HZ, "cutoffs_hz": CUTOFFS_HZ,
               "filter": "4th-order Butterworth high-pass applied forward and backward",
               "weighting": "rest triangle area distributed equally to incident free vertices and renormalized",
               "cases": {key: value[0] for key, value in cases.items()}}
    (output / "jitter_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output / "jitter_timeseries.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "time_s", "gt_highpass_rms_mm", "pred_highpass_rms_mm", "fixed6_highpass_rms_mm"))
        for case, (_, time, curves) in cases.items():
            writer.writerows(zip([case] * len(time), time, curves["fixed10"], curves["warm6"],
                                 curves.get(CONTROL, [""] * len(time))))
    plot(list(cases.values()), output)
    for case, (record, _, _) in cases.items():
        print(case, {key: data["cutoffs_hz"][str(MAIN_CUTOFF_HZ)] | {"late_hold_speed_mm_s": data["late_hold_speed_mm_s"]}
                     for key, data in record["methods"].items()})


if __name__ == "__main__":
    main()
