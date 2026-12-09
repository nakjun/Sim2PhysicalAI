"""Plot the resolution sweep for the five cloth methods."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from runner import OUT


STYLE = {
    "mss": ("MSS", "#5D6670", "D"),
    "xpbd": ("XPBD", "#594C9D", "^"),
    "vbd": ("VBD", "#BC492A", "s"),
    "nedo10": ("NeDO · 10 updates", "#267643", "P"),
    "line5": ("LiNE · 5 updates", "#006F85", "o"),
}


def main():
    entries = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    entries = [v for v in entries if v["case"].startswith("square-")]
    if not entries:
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    for method, (label, color, marker) in STYLE.items():
        rows = sorted((v for v in entries if v["method"] == method), key=lambda v: v["vertices"])
        ax.plot([v["vertices"] for v in rows], [v["p95_ms"] if v["status"] == "completed" else float("nan")
                                              for v in rows], color=color, marker=marker, lw=2, label=label)
    ax.axhline(1000 / 60, ls="--", lw=1, color="#303030", alpha=.75, label="60 Hz budget · 16.67 ms")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sorted({v["vertices"] for v in entries}))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in (1000 / 60, 25, 50, 100, 200) if low <= tick <= high])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}" if value > 17 else f"{value:.2f}"))
    ax.set(xlabel="Cloth vertices", ylabel="Output frame p95 (ms)")
    ax.set_title("Refold resolution sweep", loc="left", weight="bold", fontsize=14)
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.supxlabel("RTX 3070 Laptop GPU · 5 physics steps per output frame · three timing replays", fontsize=8)
    fig.savefig(OUT / "scaling.png", dpi=170)


if __name__ == "__main__":
    main()
