'''
Figures for the evaluation, saved as 200 dpi PNGs in <results>/figures; plot numbers come from <results>/data CSVs.
'''
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DPI = 200
CURVES = {"location": "Matching location and scale", "orientation": "Matching location, scale, and orientation"}
CONDITIONAL = {"cond_highest": "Orientation agrees (highest peak)", "cond_all": "Orientation agrees (all orientations)"}
NEAREST = {"nearest": "Nearest descriptor in database"}
SETUP = {
    # experiment: (x label, paper's chosen value or None)
    "fig3": ("Number of scales sampled per octave", 3),
    "fig3_fixed": ("Number of scales sampled per octave", 3),
    "fig4": ("Prior smoothing for each octave (sigma)", 1.6),
    "fig6": ("Image noise (%)", None),
    "fig9": ("Viewpoint angle (degrees)", None),
}
for _base in ("fig6", "fig9"):
    for _suffix in ("_skimage", "_skimage_default"):
        SETUP[_base + _suffix] = SETUP[_base]
EXTRACTOR_LABEL = {"": "ours", "_skimage": "scikit-image, c_dog 0.03", "_skimage_default": "scikit-image, default c_dog 0.0133"}


def _has(summary: list, field: str) -> bool:
    return bool(summary) and field in summary[0] and any(np.isfinite(float(r[field])) for r in summary)


def _title(n_images: int, repeats: int) -> str:
    return f"{n_images} images, {repeats} transform{'s' if repeats != 1 else ''} per image"


def _save(results_dir: str, fig, name: str, skip_existing: bool = False):
    '''
    Saves a figure; refuses to replace an existing file (or quietly skips it when skip_existing).
    '''
    folder = os.path.join(results_dir, "figures")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    if os.path.exists(path):
        plt.close(fig)
        if skip_existing:
            return
        raise FileExistsError(f"Refusing to overwrite {path}.")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _exists(results_dir: str, name: str) -> bool:
    return os.path.exists(os.path.join(results_dir, "figures", name))


def read_csv(results_dir: str, name: str):
    path = os.path.join(results_dir, "data", name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def _x(experiment: str, rows: list) -> np.ndarray:
    x = np.array([float(r["value"]) for r in rows])
    return 100 * x if experiment.startswith("fig6") else x


def plot_experiment(results_dir: str, experiment: str, n_images: int, repeats: int):
    '''
    Repeatability curves (keypoint counts for Figure 3, bars for doubling), plus the conditional orientation rates.
    '''
    if experiment == "doubling":
        return plot_doubling(results_dir, n_images, repeats)
    summary = read_csv(results_dir, f"{experiment}_summary.csv")
    xlabel, chosen = SETUP[experiment]
    x = _x(experiment, summary)

    is_fig3 = experiment.startswith("fig3")
    skimage = "_skimage" in experiment
    top = {**CURVES, **(NEAREST if _has(summary, "nearest_mean_pct") else {})}
    conditional = {"cond_all": CONDITIONAL["cond_all"]} if skimage else CONDITIONAL  # its copies are not ordered by peak height
    fig, axes = plt.subplots(3 if is_fig3 else 2, 1, figsize=(6.4, 3.8 * (3 if is_fig3 else 2)), squeeze=False)
    panels = [(axes[0, 0], top, "Repeatability (%)"), (axes[1, 0], conditional, "Among location-and-scale matches (%)")]
    for ax, curves, ylabel in panels:
        for curve, label in curves.items():
            ax.plot(x, [float(r[f"{curve}_mean_pct"]) for r in summary], marker="o", label=label,
                    linestyle="--" if curve == "nearest" else "-")
        ax.set_ylim(0, 100)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if chosen is not None:
            ax.axvline(chosen, linestyle="--", color="grey", linewidth=1)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
    suffix = " (fixed 0.03 threshold)" if experiment == "fig3_fixed" else ""
    for key in ("_skimage_default", "_skimage"):
        if experiment.endswith(key):
            suffix = f" ({EXTRACTOR_LABEL[key]})"
            break
    axes[0, 0].set_title(_title(n_images, repeats) + suffix, fontsize=10)

    if is_fig3:
        ax = axes[2, 0]
        ax.plot(x, [float(r["mean_original_after_edges"]) for r in summary], marker="o", label="Total number of keypoints")
        if _has(summary, "mean_nearest_correct_per_transform"):
            ax.plot(x, [float(r["mean_nearest_correct_per_transform"]) for r in summary], marker="s", linestyle="--",
                    label="Correctly matched (nearest descriptor), per transformed image")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of keypoints per image")
        ax.axvline(chosen, linestyle="--", color="grey", linewidth=1)
        ax.grid(alpha=0.3)
        ax.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    _save(results_dir, fig, f"{experiment}.png")


def plot_doubling(results_dir: str, n_images: int, repeats: int):
    '''
    Keypoint counts with doubling on and off, with the ratio, against the paper's "almost 4x".
    '''
    summary = {r["value"]: r for r in read_csv(results_dir, "doubling_summary.csv")}
    on, off = summary["True"], summary["False"]
    counts = [float(off["mean_original_after_edges"]), float(on["mean_original_after_edges"])]
    ratio = counts[1] / counts[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    bars = ax1.bar(["Doubling off", "Doubling on"], counts, color=["#9aa5b1", "#3b6ea5"])
    ax1.bar_label(bars, fmt="%.0f")
    ax1.set_ylabel("Keypoints per image (after edge test)")
    ax1.set_title(f"Ratio {ratio:.2f}x (paper: almost 4x)")
    rates = {**CURVES, **CONDITIONAL}
    labels = ["Location\nand scale", "+ orientation", "Agrees\n(highest)", "Agrees\n(all)"]
    width = 0.35
    pos = np.arange(len(rates))
    for i, (name, r) in enumerate((("off", off), ("on", on))):
        b = ax2.bar(pos + (i - 0.5) * width, [float(r[f"{c}_mean_pct"]) for c in rates], width,
                    label=f"Doubling {name}", color=["#9aa5b1", "#3b6ea5"][i])
        ax2.bar_label(b, fmt="%.1f", fontsize=7)
    ax2.set_xticks(pos, labels)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("%")
    ax2.legend(loc="lower right")
    fig.suptitle(_title(n_images, repeats))
    fig.tight_layout()
    _save(results_dir, fig, "doubling.png")


def plot_extras(results_dir: str, n_images: int, repeats: int):
    '''
    Keypoint counts with scaled vs fixed threshold, and rates per octave at the default setting.
    '''
    scaled, fixed = read_csv(results_dir, "fig3_summary.csv"), read_csv(results_dir, "fig3_fixed_summary.csv")
    if scaled and fixed and not _exists(results_dir, "fig3_threshold_comparison.png"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        for rows, label in ((scaled, "Threshold scaled with s (ours)"), (fixed, "Fixed 0.03 for every s")):
            x = _x("fig3", rows)
            ax1.plot(x, [float(r["mean_original_after_edges"]) for r in rows], marker="o", label=label)
            ax2.plot(x, [float(r["location_mean_pct"]) for r in rows], marker="o", label=label)
        for ax, ylabel in ((ax1, "Number of keypoints per image"), (ax2, "Repeatability, location and scale (%)")):
            ax.set_xlabel("Number of scales sampled per octave")
            ax.set_ylabel(ylabel)
            ax.axvline(3, linestyle="--", color="grey", linewidth=1)
            ax.grid(alpha=0.3)
            ax.legend()
        ax2.set_ylim(0, 100)
        fig.suptitle(_title(n_images, repeats))
        fig.tight_layout()
        _save(results_dir, fig, "fig3_threshold_comparison.png", skip_existing=True)

    for base in ("fig6", "fig9"):
        plot_baseline_overlay(results_dir, base, n_images, repeats)

    octaves = read_csv(results_dir, "fig3_octave_summary.csv")
    if octaves and not _exists(results_dir, "octaves.png"):
        rows = [r for r in octaves if r["value"] == "3"]
        o = np.array([int(r["octave"]) for r in rows])
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.2
        for i, (rate, label) in enumerate({**CURVES, **CONDITIONAL}.items()):
            vals = [float(r[f"{rate}_pooled_pct"]) for r in rows]
            b = ax.bar(o + (i - 1.5) * width, vals, width, label=label)
            ax.bar_label(b, fmt="%.0f", fontsize=6)
        ax.set_xticks(o, [f"octave {v}\nn = {r['location_denominator']}" for v, r in zip(o, rows)])
        ax.set_ylim(0, 105)
        ax.set_ylabel("% (pooled)")
        ax.set_title("By octave of the transformed keypoint, s = 3 (" + _title(n_images, repeats) + ")", fontsize=9)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        fig.tight_layout()
        _save(results_dir, fig, "octaves.png")


def plot_baseline_overlay(results_dir: str, base: str, n_images: int, repeats: int):
    '''
    Figure 6 or 9 for ours (solid) with scikit-image overlaid (dashed: c_dog 0.03, dotted: its default).
    '''
    name = f"{base}_baseline.png"
    ours = read_csv(results_dir, f"{base}_summary.csv")
    others = {k: read_csv(results_dir, f"{base}{k}_summary.csv") for k in ("_skimage", "_skimage_default")}
    if not ours or not any(others.values()) or _exists(results_dir, name):
        return
    xlabel, _ = SETUP[base]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = {"location": "#1f77b4", "orientation": "#ff7f0e", "nearest": "#2ca02c"}
    labels = {**CURVES, **NEAREST}
    for key, style in (("", "-"), ("_skimage", "--"), ("_skimage_default", ":")):
        summary = ours if key == "" else others[key]
        if not summary:
            continue
        x = _x(base, summary)
        for rate, color in colors.items():
            if not _has(summary, f"{rate}_mean_pct"):
                continue
            ax.plot(x, [float(r[f"{rate}_mean_pct"]) for r in summary], linestyle=style, color=color, marker="o", markersize=3,
                    label=f"{labels[rate]} ({EXTRACTOR_LABEL[key]})")
    ax.set_ylim(0, 100)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("%")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.set_title(f"Ours (solid) vs scikit-image (dashed, dotted); {_title(n_images, repeats)}", fontsize=9)
    fig.tight_layout()
    _save(results_dir, fig, name)


def plot_fig8(results_dir: str, n_images: int, repeats: int):
    '''
    Figure 8: % correct nearest descriptor against descriptor width n, one line per number of orientation bins r.
    '''
    rows = read_csv(results_dir, "fig8_summary.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    top = 60
    for r in sorted({int(row["r"]) for row in rows}):
        g = sorted((row for row in rows if int(row["r"]) == r), key=lambda row: int(row["n"]))
        y = [float(row["nearest_mean_pct"]) for row in g]
        top = max(top, max(y))
        ax.plot([int(row["n"]) for row in g], y, marker="o", label=f"With {r} orientations")
    ax.set_ylim(0, 10 * np.ceil(top / 10))
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Width n of descriptor (angle 50 deg, noise 4%)")
    ax.set_ylabel("Correct nearest descriptor (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(_title(n_images, repeats), fontsize=10)
    fig.tight_layout()
    _save(results_dir, fig, "fig8.png")


def plot_fig10(results_dir: str, n_images: int, repeats: int):
    '''
    Figure 10: % correct nearest descriptor (exact and BBF) and repeatability against database size.
    '''
    rows = read_csv(results_dir, "fig10_summary.csv")
    x = [float(r["mean_database_rows"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.plot(x, [float(r["repeatability_mean_pct"]) for r in rows], "-", marker="o", label="Matching location, scale, and orientation")
    ax.plot(x, [float(r["exact_mean_pct"]) for r in rows], "--", marker="o", label="Nearest descriptor in database (exact)")
    ax.plot(x, [float(r["bbf_mean_pct"]) for r in rows], "-.", marker="s", label="Nearest descriptor in database (BBF, 200 checks)")
    ax.set_xscale("log")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Number of keypoints in database (log scale; ours stops at about 23k)")
    ax.set_ylabel("Repeatability (%)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(_title(n_images, repeats) + ", 30 deg, 2% noise", fontsize=10)
    fig.tight_layout()
    _save(results_dir, fig, "fig10.png")


def plot_fig11(results_dir: str, n_images: int, repeats: int):
    '''
    Figure 11: probability density of the distance ratio for correct (solid) and incorrect (dotted) nearest neighbours.
    '''
    rows = read_csv(results_dir, "fig11_keypoints.csv")
    ratio = np.array([float(r["ratio"]) for r in rows])
    correct = np.array([r["correct"] == "True" for r in rows])
    ok = np.isfinite(ratio)
    bins = np.arange(0, 1.0001, 0.02)
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    for mask, style, label in ((correct, "-", "PDF for correct matches"), (~correct, ":", "PDF for incorrect matches")):
        density, edges = np.histogram(ratio[mask & ok], bins=bins, density=True)
        ax.plot((edges[:-1] + edges[1:]) / 2, density, style, color="black", label=f"{label} (n = {int((mask & ok).sum())})")
    ax.axvline(0.8, color="grey", linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Ratio of distances (closest / next closest)")
    ax.set_ylabel("Probability density")
    ax.legend()
    ax.set_title(_title(n_images, repeats) + ", 30 deg, 2% noise", fontsize=10)
    fig.tight_layout()
    _save(results_dir, fig, "fig11.png")


def plot_figure5(results_dir: str, result, image: np.ndarray):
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
    _save(results_dir, fig, "fig5.png")
    path = os.path.join(results_dir, "data", "fig5_counts.csv")
    if os.path.exists(path):
        raise FileExistsError(f"Refusing to overwrite {path}.")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "count", "paper"])
        for stage, paper in (("candidates", 832), ("after_contrast", 729), ("after_edges", 536)):
            writer.writerow([stage, result.counts[stage], paper])
