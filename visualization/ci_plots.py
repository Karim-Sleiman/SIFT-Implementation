'''
The evaluation figures redrawn with 95% bootstrap intervals: shaded bands on curves, error bars on bars.
Saved to <results>/figures/with_ci/ as PNG and PDF; called by evaluation/bootstrap.py.
'''
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from evaluation.report_io import save_figure, METHOD_COLOURS

TOP = {"location": "Matching location and scale", "orientation": "Matching location, scale, and orientation",
       "nearest": "Nearest descriptor in database"}
CONDITIONAL = {"cond_highest": "Orientation agrees (highest peak)", "cond_all": "Orientation agrees (all orientations)"}
SETUP = {  # x label, paper's chosen value, title
    "fig3": ("Number of scales sampled per octave, s", 3, "Figure 3: scales sampled per octave"),
    "fig4": ("Prior smoothing for each octave, σ (pixels)", 1.6, "Figure 4: prior smoothing"),
    "fig6": ("Image noise (% of the intensity range)", None, "Figure 6: image noise"),
    "fig9": ("Viewpoint angle (degrees)", None, "Figure 9: viewpoint change"),
}
BAND = "shaded: 95% bootstrap interval over images"
METHOD_LABELS = {"ours": "Ours", "skimage_0.03": "scikit-image, c_dog 0.03", "skimage_default": "scikit-image, default c_dog 0.0133",
                 "opencv_0.09": "OpenCV, contrastThreshold 0.09 (= 0.03)", "opencv_0.04": "OpenCV, default contrastThreshold 0.04"}


def _path(results_dir: str, name: str) -> str:
    return os.path.join(results_dir, "figures", "with_ci", name)


def _band(ax, x, rows, colour, style="-", marker="o", label=None):
    y = np.array([r["mean"] for r in rows]); lo = np.array([r["lower"] for r in rows]); hi = np.array([r["upper"] for r in rows])
    ax.plot(x, y, style, marker=marker, markersize=4, color=colour, label=label)
    ax.fill_between(x, lo, hi, color=colour, alpha=0.2, linewidth=0)


def _sub(ci, curve, **match):
    return [c for c in ci if c["curve"] == curve and all(c[k] == v for k, v in match.items())]


def curves(results_dir: str, name: str, ci: list, rows: list):
    xlabel, chosen, title = SETUP[name]
    n_images = len({r["image_index"] for r in rows}); repeats = rows[0]["repeats"]
    is_fig3 = name == "fig3"
    fig, axes = plt.subplots(3 if is_fig3 else 2, 1, figsize=(6.6, 3.9 * (3 if is_fig3 else 2)), squeeze=False)
    panels = [(axes[0, 0], TOP, "Repeatability (%)"), (axes[1, 0], CONDITIONAL, "Among location-and-scale matches (%)")]
    for ax, group, ylabel in panels:
        for k, (curve, label) in enumerate(group.items()):
            sub = _sub(ci, curve)
            x = np.array([float(c["value"]) for c in sub]) * (100 if name == "fig6" else 1)
            _band(ax, x, sub, f"C{k}", "--" if curve == "nearest" else "-", label=label)
        ax.set_ylim(0, 100); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(alpha=0.3)
        if chosen is not None:
            ax.axvline(chosen, linestyle="--", color="grey", linewidth=1)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles + [Patch(color="grey", alpha=0.25)], labels + [BAND], loc="lower right", fontsize=7.5)
    if is_fig3:
        ax = axes[2, 0]
        for k, (curve, label, style) in enumerate((("keypoints_per_image", "Total number of keypoints", "-"),
                                                   ("nearest_correct_per_transform", "Correctly matched (nearest descriptor), per transformed image", "--"))):
            sub = _sub(ci, curve)
            _band(ax, np.array([float(c["value"]) for c in sub]), sub, f"C{k}", style, label=label)
        ax.set_xlabel(xlabel); ax.set_ylabel("Number of keypoints per image"); ax.grid(alpha=0.3)
        ax.axvline(chosen, linestyle="--", color="grey", linewidth=1)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles + [Patch(color="grey", alpha=0.25)], labels + [BAND], loc="upper left", fontsize=7.5)
    fig.suptitle(f"{title}\n{n_images} images x {repeats} transforms, with 95% bootstrap intervals", fontsize=10)
    fig.tight_layout()
    save_figure(fig, _path(results_dir, f"{name}.png"))


def fig8(results_dir: str, ci: list, rows: list):
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for k, r in enumerate(sorted({c["r"] for c in ci})):
        sub = sorted((c for c in ci if c["r"] == r), key=lambda c: c["n"])
        _band(ax, [c["n"] for c in sub], sub, f"C{k}", label=f"With {r} orientations")
    ax.set_ylim(0, 60); ax.set_xticks(range(1, 6))
    ax.set_xlabel("Width n of descriptor (n x n cells; 50° viewpoint, 4% noise)")
    ax.set_ylabel("Correct nearest descriptor (%)"); ax.grid(alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [Patch(color="grey", alpha=0.25)], labels + [BAND], fontsize=8)
    ax.set_title(f"Figure 8: descriptor width and orientation bins, {len({r['image_index'] for r in rows})} images, "
                 "with 95% bootstrap intervals", fontsize=9.5)
    fig.tight_layout()
    save_figure(fig, _path(results_dir, "fig8.png"))


def fig10(results_dir: str, ci: list, summary: list):
    x_of = {int(s["target_size"]): float(s["mean_database_rows"]) for s in summary}
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for k, (curve, label, style, marker) in enumerate((("repeatability", "Matching location, scale, and orientation", "-", "o"),
                                                       ("exact", "Nearest descriptor in database (exact)", "--", "o"),
                                                       ("bbf", "Nearest descriptor in database (BBF, 200 checks)", "-.", "s"))):
        sub = _sub(ci, curve)
        _band(ax, [x_of[c["target_size"]] for c in sub], sub, f"C{k}", style, marker, label)
    ax.set_xscale("log"); ax.set_ylim(0, 100)
    ax.set_xlabel("Number of keypoints in database (log scale)"); ax.set_ylabel("Repeatability (%)")
    ax.grid(alpha=0.3, which="both")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [Patch(color="grey", alpha=0.25)], labels + [BAND], loc="lower left", fontsize=7.5)
    ax.set_title("Figure 10: database size (30° rotation, 2% noise), with 95% bootstrap intervals", fontsize=9.5)
    fig.tight_layout()
    save_figure(fig, _path(results_dir, "fig10.png"))


def fig11(results_dir: str, ci: list):
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for curve, style, label in (("density_correct", "-", "PDF for correct matches"), ("density_incorrect", ":", "PDF for incorrect matches")):
        sub = _sub(ci, curve)
        _band(ax, np.array([c["ratio"] for c in sub]), sub, "black", style, None, label)
    ax.axvline(0.8, color="grey", linestyle="--", linewidth=1, label="ratio 0.8")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Ratio of distances (closest / next closest)"); ax.set_ylabel("Probability density (1 / ratio unit)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [Patch(color="black", alpha=0.2)], labels + [BAND], fontsize=8)
    ax.set_title("Figure 11: distance-ratio densities, with 95% bootstrap intervals", fontsize=9.5)
    fig.tight_layout()
    save_figure(fig, _path(results_dir, "fig11.png"))


def comparison(results_dir: str, ci: list):
    rates = {"location": "Matching location\nand scale", "orientation": "Matching location,\nscale, and orientation",
             "cond_all": "Orientation agrees\n(all orientations)", "nearest": "Nearest descriptor\nin database"}
    methods = list(METHOD_LABELS)
    fig, ax = plt.subplots(figsize=(11, 5))
    width, pos = 0.8 / len(methods), np.arange(len(rates))
    for k, m in enumerate(methods):
        sub = [next(c for c in ci if c["method"] == m and c["curve"] == r) for r in rates]
        y = np.array([c["mean"] for c in sub])
        err = np.array([[c["mean"] - c["lower"] for c in sub], [c["upper"] - c["mean"] for c in sub]])
        bars = ax.bar(pos + (k - (len(methods) - 1) / 2) * width, y, width, yerr=err, capsize=2, color=METHOD_COLOURS[m],
                      label=METHOD_LABELS[m], error_kw={"elinewidth": 0.8})
        ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=4)
    ax.set_xticks(pos, list(rates.values()))
    ax.set_ylim(0, 105); ax.set_ylabel("Repeatability (%)"); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, title="error bars: 95% bootstrap interval over images",
              title_fontsize=8)
    ax.set_title("Default setting (1% noise, no tilt), 32 images x 3 transforms, with 95% bootstrap intervals", fontsize=10)
    save_figure(fig, _path(results_dir, "comparison_bars.png"))


def smoothing(results_dir: str, ci: list):
    from evaluation.histogram_smoothing import VARIANTS, SETTINGS
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    width, pos = 0.8 / len(VARIANTS), np.arange(len(SETTINGS))
    for ax, rate, name in zip(axes, ("cond_all", "nearest"), ("Orientation agrees (all orientations)", "Nearest descriptor in database")):
        for k, (v, (label, colour)) in enumerate(VARIANTS.items()):
            sub = [next(c for c in ci if c["variant"] == v and c["setting"] == s and c["curve"] == rate) for s in SETTINGS]
            err = np.array([[c["mean"] - c["lower"] for c in sub], [c["upper"] - c["mean"] for c in sub]])
            bars = ax.bar(pos + (k - (len(VARIANTS) - 1) / 2) * width, [c["mean"] for c in sub], width, yerr=err, capsize=2,
                          color=colour, label=label, error_kw={"elinewidth": 0.8})
            ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=4)
        ax.set_xticks(pos, list(SETTINGS.values())); ax.set_xlabel("Setting")
        ax.set_ylim(0, 100); ax.set_title(name, fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Repeatability (%)")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.0, -0.13), ncol=3,
                   title="error bars: 95% bootstrap interval over images", title_fontsize=8)
    fig.suptitle("Orientation histogram smoothing (not in Lowe 2004); 32 images x 3 transforms, with 95% bootstrap intervals", fontsize=11)
    save_figure(fig, _path(results_dir, "histogram_smoothing.png"))


def draw(results_dir: str, kind: str, name: str, ci: list, extra):
    '''Draws one figure from its interval rows.'''
    if kind == "curves":
        curves(results_dir, name, ci, extra)
    elif kind == "fig8":
        fig8(results_dir, ci, extra)
    elif kind == "fig10":
        fig10(results_dir, ci, extra)
    elif kind == "fig11":
        fig11(results_dir, ci)
    elif kind == "comparison":
        comparison(results_dir, ci)
    elif kind == "smoothing":
        smoothing(results_dir, ci)
