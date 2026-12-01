'''
Figures for the evaluation, saved as 200 dpi PNGs in results/figures; plot numbers come from results/data CSVs.
'''
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config.config as config

DPI = 200
CURVES = {"location": "Matching location and scale", "orientation": "Matching location, scale, and orientation"}
SETUP = {
    # experiment: (x label, paper's chosen value or None, x is categorical)
    "fig3": ("Number of scales sampled per octave", 3, False),
    "fig4": ("Prior smoothing for each octave (sigma)", 1.6, False),
    "fig6": ("Image noise (%)", None, False),
    "fig9": ("Viewpoint angle (degrees)", None, False),
}


def _figures_dir() -> str:
    path = os.path.join(config.RESULTS_DIR, "figures")
    os.makedirs(path, exist_ok=True)
    return path


def read_summary(experiment: str) -> list:
    with open(os.path.join(config.RESULTS_DIR, "data", f"{experiment}_summary.csv")) as f:
        return list(csv.DictReader(f))


def plot_experiment(experiment: str, n_images: int, repeats: int):
    '''
    Repeatability curves (and keypoint counts for Figure 3, bars for doubling).
    '''
    if experiment == "doubling":
        return plot_doubling(n_images, repeats)
    summary = read_summary(experiment)
    xlabel, chosen, _ = SETUP[experiment]
    x = np.array([float(r["value"]) for r in summary])
    if experiment == "fig6":
        x = 100 * x
    title = f"{n_images} images, {repeats} transforms per image"

    rows = 2 if experiment == "fig3" else 1
    fig, axes = plt.subplots(rows, 1, figsize=(6.4, 4.2 * rows), squeeze=False)
    ax = axes[0, 0]
    for curve, label in CURVES.items():
        y = np.array([float(r[f"{curve}_mean_pct"]) for r in summary])
        ax.plot(x, y, marker="o", label=label)
    ax.set_ylim(0, 100)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Repeatability (%)")
    ax.set_title(title)
    if chosen is not None:
        ax.axvline(chosen, linestyle="--", color="grey", linewidth=1)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    if experiment == "fig3":
        ax2 = axes[1, 0]
        ax2.plot(x, [float(r["mean_original_after_edges"]) for r in summary], marker="o", label="Total number of keypoints")
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel("Number of keypoints per image")
        ax2.axvline(chosen, linestyle="--", color="grey", linewidth=1)
        ax2.grid(alpha=0.3)
        ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(_figures_dir(), f"{experiment}.png"), dpi=DPI)
    plt.close(fig)


def plot_doubling(n_images: int, repeats: int):
    '''
    Keypoint counts with doubling on and off, with the ratio, against the paper's "almost 4x".
    '''
    summary = {r["value"]: r for r in read_summary("doubling")}
    on, off = summary["True"], summary["False"]
    counts = [float(off["mean_original_after_edges"]), float(on["mean_original_after_edges"])]
    ratio = counts[1] / counts[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    bars = ax1.bar(["Doubling off", "Doubling on"], counts, color=["#9aa5b1", "#3b6ea5"])
    ax1.bar_label(bars, fmt="%.0f")
    ax1.set_ylabel("Keypoints per image (after edge test)")
    ax1.set_title(f"Ratio {ratio:.2f}x (paper: almost 4x)")
    labels = list(CURVES.values())
    width = 0.35
    pos = np.arange(len(labels))
    for i, (name, r) in enumerate((("off", off), ("on", on))):
        vals = [float(r[f"{c}_mean_pct"]) for c in CURVES]
        b = ax2.bar(pos + (i - 0.5) * width, vals, width, label=f"Doubling {name}", color=["#9aa5b1", "#3b6ea5"][i])
        ax2.bar_label(b, fmt="%.1f")
    ax2.set_xticks(pos, ["Location and scale", "+ orientation"])
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Repeatability (%)")
    ax2.legend(loc="lower right")
    fig.suptitle(f"{n_images} images, {repeats} transforms per image")
    fig.tight_layout()
    fig.savefig(os.path.join(_figures_dir(), "doubling.png"), dpi=DPI)
    plt.close(fig)


def plot_figure5(result, image: np.ndarray):
    '''
    Figure 5 panels: (a) image, (b) candidates as circles, (c) after contrast and (d) after edges as arrows.
    '''
    fig, axes = plt.subplots(2, 2, figsize=(11, 11 * image.shape[0] / image.shape[1] + 0.6))
    panels = [("(a) Image", None), (f"(b) {result.counts['candidates']} candidates", "candidates"),
              (f"(c) {result.counts['after_contrast']} after contrast threshold", "after_contrast"),
              (f"(d) {result.counts['after_edges']} after edge test", "after_edges")]
    for ax, (title, name) in zip(axes.ravel(), panels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_axis_off()
        if name is None:
            continue
        a = result.arrays[name]
        if name == "candidates":
            for x, y, s in zip(a["x"], a["y"], a["sigma"]):
                ax.add_patch(plt.Circle((x, y), s, fill=False, color="yellow", linewidth=0.4))
        else:
            theta = np.nan_to_num(a["theta"])
            ax.quiver(a["x"], a["y"], a["sigma"] * np.cos(theta), a["sigma"] * np.sin(theta), color="yellow",
                      angles="xy", scale_units="xy", scale=1 / 3, width=0.0015, headwidth=3)  # length 3 sigma, y down
    fig.tight_layout()
    fig.savefig(os.path.join(_figures_dir(), "fig5.png"), dpi=DPI)
    plt.close(fig)
    with open(os.path.join(config.RESULTS_DIR, "data", "fig5_counts.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "count", "paper"])
        for stage, paper in (("candidates", 832), ("after_contrast", 729), ("after_edges", 536)):
            writer.writerow([stage, result.counts[stage], paper])
