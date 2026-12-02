'''
Figures for the three-way comparison (ours, scikit-image, OpenCV), saved to <results>/figures/comparison/; one colour per method throughout.
'''
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.comparison import METHODS, LIKE_FOR_LIKE, SWEEPS, RATES

DPI = 200


def _save(results_dir: str, fig, name: str):
    folder = os.path.join(results_dir, "figures", "comparison")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    if os.path.exists(path):
        plt.close(fig)
        raise FileExistsError(f"Refusing to overwrite {path}.")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _title(n_images: int, repeats: int) -> str:
    return f"{n_images} images, {repeats} transform{'s' if repeats != 1 else ''} per image"


def plot_table(results_dir: str, summary: list, n_images: int, repeats: int):
    header = ["Method", "Locations\nper image", "Location\n+ scale", "+ orientation", "Orientation\nagreement (all)",
              "Nearest\ndescriptor", "Time per\nimage"]
    cells = [[s["label"], f"{s['locations_per_image']:.0f}", f"{s['location_mean_pct']:.1f}%", f"{s['orientation_mean_pct']:.1f}%",
              f"{s['cond_all_mean_pct']:.1f}%", f"{s['nearest_mean_pct']:.1f}%", f"{s['seconds_per_image']:.2f} s"] for s in summary]
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(cells) + 1.4))
    ax.set_axis_off()
    table = ax.table(cellText=cells, colLabels=header, loc="center", cellLoc="center", colLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.0)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
        elif c == 0:
            cell.set_text_props(color=METHODS[summary[r - 1]["method"]][1], weight="bold", ha="left")
    table.auto_set_column_width(list(range(len(header))))
    ax.set_title(f"Default setting (1% noise, no tilt); {_title(n_images, repeats)}; time is one process with descriptors", fontsize=10)
    _save(results_dir, fig, "comparison_table.png")


def plot_bars(results_dir: str, summary: list, n_images: int, repeats: int, name: str = "comparison_bars.png"):
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(summary)
    pos = np.arange(len(RATES))
    for k, s in enumerate(summary):
        bars = ax.bar(pos + (k - (len(summary) - 1) / 2) * width, [s[f"{r}_mean_pct"] for r in RATES], width,
                      color=METHODS[s["method"]][1], label=s["label"])
        ax.bar_label(bars, fmt="%.0f", fontsize=7)
    ax.set_xticks(pos, ["Matching location\nand scale", "Matching location,\nscale, and orientation",
                        "Orientation agrees\n(all orientations)", "Nearest descriptor\nin database"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Repeatability (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title(f"Default setting (1% noise, no tilt); {_title(n_images, repeats)}", fontsize=10)
    _save(results_dir, fig, name)


def _x(sweep: str, rows: list):
    v = np.array([float(r["value"]) for r in rows])
    return 100 * v if sweep == "noise" else v


def plot_sweeps(results_dir: str, sweeps: dict, n_images: int, repeats: int):
    for sweep, summary in sweeps.items():
        _, _, xlabel = SWEEPS[sweep]
        # Like for like: location + scale solid, nearest descriptor dashed.
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for m in LIKE_FOR_LIKE:
            rows = [s for s in summary if s["method"] == m]
            label, colour = METHODS[m]
            ax.plot(_x(sweep, rows), [r["location_mean_pct"] for r in rows], "-", marker="o", markersize=4, color=colour,
                    label=f"{label}: matching location and scale")
            ax.plot(_x(sweep, rows), [r["nearest_mean_pct"] for r in rows], "--", marker="s", markersize=4, color=colour,
                    label=f"{label}: nearest descriptor in database")
        _finish(ax, xlabel, f"Like for like (Lowe's 0.03 threshold); {_title(n_images, repeats)}")
        _save(results_dir, fig, f"{sweep}_like_for_like.png")
        # All five methods, nearest descriptor only.
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for m, (label, colour) in METHODS.items():
            rows = [s for s in summary if s["method"] == m]
            ax.plot(_x(sweep, rows), [r["nearest_mean_pct"] for r in rows], "-", marker="o", markersize=4, color=colour, label=label)
        _finish(ax, xlabel, f"Nearest descriptor in database, all methods; {_title(n_images, repeats)}")
        _save(results_dir, fig, f"{sweep}_all.png")


def _finish(ax, xlabel: str, title: str):
    ax.set_ylim(0, 100)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Repeatability (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.set_title(title, fontsize=10)


def plot_keypoints(results_dir: str, summary: list, n_images: int, repeats: int):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(range(len(summary)), [s["locations_per_image"] for s in summary], color=[METHODS[s["method"]][1] for s in summary],
                  label=[s["label"] for s in summary])
    ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_xticks(range(len(summary)), [s["label"].replace(", ", "\n", 1) for s in summary], fontsize=8)
    ax.set_ylabel("Keypoint locations per image")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"Locations per original image (orientation copies counted once); {n_images} images", fontsize=10)
    _save(results_dir, fig, "keypoints_per_image.png")


def plot_all(results_dir: str, default_summary: list, sweeps: dict, n_images: int, repeats: int):
    plot_table(results_dir, default_summary, n_images, repeats)
    plot_bars(results_dir, default_summary, n_images, repeats)
    plot_sweeps(results_dir, sweeps, n_images, repeats)
    plot_keypoints(results_dir, default_summary, n_images, repeats)
