'''
Step-by-step figures of our SIFT pipeline (Lowe 2004 as written, no histogram smoothing) on one image, default kodim01.
Writes <results>/figures/pipeline/*.png and <results>/data/pipeline/selected_keypoints.csv. Run: python -m visualization.pipeline_steps
'''
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

import config.config as config
from data.data import Dataloader
from processing.sigma import Sigma
from processing.pyramid import Pyramid
from processing.detection import Detection
from processing.gradient import Gradient
from processing.orientation import Orientation
from processing.descriptor import Descriptor
from processing.bookkeeping import Bookkeeping

DPI = 200
# One colour per meaning, in every panel.
KEPT = "#ffd400"           # keypoints that survive the stage shown
CONTRAST = "#e41a1c"       # removed by the contrast test
EDGE = "#ff00ff"           # removed by the edge test
WINDOW = "#00e5ff"         # orientation window, Gaussian weight and descriptor grid
PEAKS = ["#ff7f0e", "#2ca02c"]  # first and second orientation (arrows, histogram peaks)
SEARCHED = "#2ca02c"       # DoG levels searched for extrema
CROP = "#00e5ff"           # crop rectangles
FIGURES = ["00_overview.png", "01_input.png", "02_gaussian_pyramid.png", "03_dog.png", "04_detection_stages.png",
           "05_orientation.png", "06_descriptor.png", "07_final_keypoints.png"]


class Pipeline:
    def __init__(self, image: np.ndarray):
        '''Runs every stage and keeps each intermediate result.'''
        self.image = image
        self.sigma = Sigma(sigma_zero=config.BASE_SIGMA, scale_samples=config.SCALE_SAMPLES, doubling_flag=config.DOUBLING_FLAG,
                           min_octave_size=config.MIN_OCTAVE_SIZE, sigma_camera_blur=config.CAMERA_SIGMA)
        self.bk = Bookkeeping(self.sigma)
        self.pyramid = Pyramid(image, self.sigma); self.pyramid.build()
        self.doubled = self.pyramid.upsample(image)
        self.detection = Detection(self.pyramid, self.sigma)
        self.candidates = self.detection.detect_extrema()
        # Refinement outcomes, to find the candidates the contrast test removes.
        self.low_contrast = []
        for c in self.candidates:
            refined, outcome = self.detection._refine_with_outcome(c)
            if refined is not None and not self.detection.passes_contrast(refined):
                self.low_contrast.append(refined)
        self.refined, self.refinement_counts = self.detection.refine_and_threshold(self.candidates)
        self.final, self.edge_counts = self.detection.eliminate_edges(self.refined)
        final_keys = {(k.octave, k.level, k.x, k.y) for k in self.final}
        self.edge_removed = [k for k in self.refined if (k.octave, k.level, k.x, k.y) not in final_keys]
        self.gradient = Gradient(self.pyramid); self.gradient.build()
        self.orientation = Orientation(self.gradient, self.sigma)
        self.oriented, self.orientation_counts = self.orientation.assign_all(self.final)
        self.descriptor = Descriptor(self.gradient, self.sigma)
        self.described, _ = self.descriptor.describe_all(self.oriented)

    def original(self, kps: list, refined: bool = True) -> tuple:
        '''(x, y, sigma, theta) arrays in original pixels.'''
        if not kps:
            z = np.zeros(0)
            return z, z, z, z
        if refined:
            return self.bk.keypoint_to_original(kps)
        x, y = zip(*[self.bk.octave_to_original_position(k.octave, k.x, k.y) for k in kps])
        s = [self.bk.octave_to_original_scale(k.octave, k.level) for k in kps]
        return np.array(x, float), np.array(y, float), np.array(s), np.full(len(kps), np.nan)

    def octave_sigma(self, kp) -> float:
        '''Keypoint sigma in octave pixels.'''
        return self.sigma.sigma_at_level_in_octave_pixels(kp.refined_level)

    def inside(self, kp, radius: float) -> bool:
        '''True if the circle of the given radius (octave pixels) lies inside the octave image.'''
        h, w = self.pyramid.octave_shape(kp.octave)
        return radius <= kp.refined_x <= w - 1 - radius and radius <= kp.refined_y <= h - 1 - radius

    def copies(self, kp) -> list:
        '''Oriented copies of a final keypoint, highest peak first.'''
        key = (kp.octave, kp.level, kp.x, kp.y)
        return [k for k in self.oriented if (k.octave, k.level, k.x, k.y) == key]


# Selection rules (deterministic)
RULES = {
    "orientation_single": "largest |D(x_hat)| among final keypoints with exactly one orientation, sigma >= 3 original px, window inside the image",
    "orientation_double": "largest |D(x_hat)| among final keypoints with exactly two orientations, sigma >= 3 original px, window inside the image",
    "descriptor": "largest sigma among final keypoints with |D(x_hat)| in the top quartile and the whole descriptor window inside the image (highest-peak copy)",
    "contrast_rejected": "largest sigma among candidates that converge but fail the contrast test, at least 4 sigma from the image border",
    "edge_rejected": "largest sigma among keypoints removed by the edge test, at least 4 sigma from the image border",
}


def select(p: Pipeline) -> dict:
    '''The example keypoints, chosen by RULES.'''
    out = {}
    for name, n in (("orientation_single", 1), ("orientation_double", 2)):
        pool = [k for k in p.final if len(p.copies(k)) == n and p.bk.octave_to_original_scale(k.octave, k.refined_level) >= 3
                and p.inside(k, config.ORIENTATION_RADIUS_FACTOR * config.ORIENTATION_SIGMA_FACTOR * p.octave_sigma(k))]
        out[name] = max(pool, key=lambda k: abs(k.contrast))
    q = np.quantile([abs(k.contrast) for k in p.final], 0.75)
    pool = [k for k in p.final if abs(k.contrast) >= q and p.inside(k, p.descriptor.window_geometry(k)[3])]
    out["descriptor"] = p.copies(max(pool, key=lambda k: p.bk.octave_to_original_scale(k.octave, k.refined_level)))[0]
    H, W = p.image.shape
    for name, kps in (("contrast_rejected", p.low_contrast), ("edge_rejected", p.edge_removed)):
        x, y, s, _ = p.original(kps)
        ok = (x >= 4 * s) & (x <= W - 1 - 4 * s) & (y >= 4 * s) & (y <= H - 1 - 4 * s)
        idx = np.flatnonzero(ok)
        out[name] = kps[int(idx[np.argmax(s[idx])])]
    return out


# Small drawing helpers
def _circles(ax, x, y, s, colour, lw=0.4):
    for xi, yi, si in zip(x, y, s):
        ax.add_patch(plt.Circle((xi, yi), si, fill=False, color=colour, linewidth=lw))


def _arrows(ax, x, y, s, theta, colour, length=3, width=0.0015):
    ax.quiver(x, y, s * np.cos(theta), s * np.sin(theta), color=colour, angles="xy", scale_units="xy", scale=1 / length,
              width=width, headwidth=3)  # y down


def _image(ax, img, title=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)


def _save(folder: str, fig, name: str):
    path = os.path.join(folder, name)
    if os.path.exists(path):
        plt.close(fig)
        raise FileExistsError(f"Refusing to overwrite {path}.")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# 1. Input
CROP_SIZE = 48


def crop_origin(p: Pipeline) -> tuple:
    '''Top-left corner of the doubling crop, at the image centre.'''
    H, W = p.image.shape
    return int(np.clip(W // 2 - CROP_SIZE // 2, 0, W - CROP_SIZE)), int(np.clip(H // 2 - CROP_SIZE // 2, 0, H - CROP_SIZE))


def draw_input(p: Pipeline, ax_full, ax_orig=None, ax_double=None):
    H, W = p.image.shape
    _image(ax_full, p.image, f"Preprocessed grayscale input ({W} x {H})")
    x0, y0 = crop_origin(p)
    ax_full.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), CROP_SIZE, CROP_SIZE, fill=False, color=CROP, linewidth=1.2))
    if ax_orig is None:
        return
    ax_orig.imshow(p.image[y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax_orig.set_title(f"Crop of the original ({CROP_SIZE} x {CROP_SIZE} px)", fontsize=9)
    d = p.doubled[2 * y0:2 * y0 + 2 * CROP_SIZE, 2 * x0:2 * x0 + 2 * CROP_SIZE]
    ax_double.imshow(d, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    dh, dw = p.doubled.shape
    ax_double.set_title(f"Same crop of the doubled image ({2 * CROP_SIZE} x {2 * CROP_SIZE} px;\nfull image {dw} x {dh}, linear interpolation)",
                        fontsize=9)
    for ax in (ax_orig, ax_double):
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(CROP); spine.set_linewidth(2)


def figure_input(p: Pipeline, folder: str):
    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    draw_input(p, *axes)
    axes[0].legend(handles=[Patch(fill=False, edgecolor=CROP, label="crop shown on the right")], loc="lower right", fontsize=8)
    fig.suptitle("Step 1: input image and doubling (section 3.3)", fontsize=11)
    _save(folder, fig, "01_input.png")


# 2 and 3. Pyramid grids at true relative size
TILE = 2.3    # width of an octave-0 tile, inches
LABEL = 0.42  # strip under each tile for its label, inches
GAP = 0.12


def _grid(p: Pipeline, stacks: list, labels, title: str, cmap="gray", limits=None, searched=(), colorbar_label=None):
    o_count = len(stacks)
    h0, w0 = stacks[0].shape[1:]
    columns = stacks[0].shape[0]
    left, top, right = 1.25, 0.55, 0.9 if colorbar_label else 0.2
    heights = [TILE * s.shape[1] / w0 for s in stacks]
    fig_w = left + columns * (TILE + GAP) + right
    fig_h = top + sum(h + LABEL + GAP for h in heights) + 0.1
    fig = plt.figure(figsize=(fig_w, fig_h))
    y = fig_h - top
    image = None
    for o, stack in enumerate(stacks):
        h, w = stack.shape[1:]
        tw, th = TILE * w / w0, heights[o]
        y -= th
        for j in range(columns):
            ax = fig.add_axes([(left + j * (TILE + GAP)) / fig_w, y / fig_h, tw / fig_w, th / fig_h])
            if limits is None:
                image = ax.imshow(stack[j], cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            else:
                image = ax.imshow(stack[j] / limits[o], cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(2.5 if j in searched else 0.5)
                spine.set_color(SEARCHED if j in searched else "black")
            fig.text((left + j * (TILE + GAP)) / fig_w, (y - 0.04) / fig_h, labels(o, j), fontsize=6.5, va="top", ha="left")
        row = f"octave {o}\n{w} x {h}" + (f"\nlimit ±{limits[o]:.4f}" if limits is not None else "")
        fig.text(0.1 / fig_w, (y + th / 2) / fig_h, row, fontsize=7.5, va="center", ha="left")
        y -= LABEL + GAP
    fig.suptitle(title, fontsize=11, y=1 - 0.12 / fig_h, va="top")
    if colorbar_label:
        cax = fig.add_axes([(fig_w - right + 0.2) / fig_w, (fig_h - top - heights[0]) / fig_h, 0.15 / fig_w, heights[0] / fig_h])
        fig.colorbar(image, cax=cax).set_label(colorbar_label, fontsize=7)
        cax.tick_params(labelsize=6)
    return fig


def figure_gaussian(p: Pipeline, folder: str):
    s = p.sigma
    stacks = [p.pyramid.gaussian_octave(o) for o in range(p.pyramid.number_of_octaves())]
    labels = lambda o, j: f"level {j}: σ = {s.sigma_at_level_in_octave_pixels(j):.2f} octave px\n= {s.sigma_in_original_pixels(o, j):.2f} original px"
    fig = _grid(p, stacks, labels, f"Step 2: Gaussian scale space, {len(stacks)} octaves x {s.gaussian_levels_per_octave()} levels "
                                   f"(s = {s.scale_samples}), tiles at true relative size")
    _save(folder, fig, "02_gaussian_pyramid.png")


def dog_limits(p: Pipeline) -> list:
    '''99th percentile of |D| per octave.'''
    return [float(np.percentile(np.abs(p.pyramid.dog_octave(o)), 99)) for o in range(p.pyramid.number_of_octaves())]


def figure_dog(p: Pipeline, folder: str):
    s = p.sigma
    stacks = [p.pyramid.dog_octave(o) for o in range(p.pyramid.number_of_octaves())]
    searched = s.searchable_levels_indices()
    labels = lambda o, j: (f"DoG {j} = G{j + 1} - G{j}" + (" (searched)" if j in searched else "") +
                           f"\nσ = {s.sigma_at_level_in_octave_pixels(j):.2f} octave px = {s.sigma_in_original_pixels(o, j):.2f} original px")
    fig = _grid(p, stacks, labels, f"Step 3: Difference of Gaussians, {s.dog_levels_per_octave()} levels per octave; "
                                   f"levels {searched[0]} to {searched[-1]} are searched for extrema",
                cmap="RdBu_r", limits=dog_limits(p), searched=searched, colorbar_label="D / limit\n(limit = 99th percentile\nof |D| per octave)")
    fig.legend(handles=[Patch(fill=False, edgecolor=SEARCHED, linewidth=2.5, label="searched for extrema (levels 1 to s)")],
               loc="upper right", fontsize=8, frameon=False)
    _save(folder, fig, "03_dog.png")


# 4. Detection stages
def _inset(p: Pipeline, ax, kp, colour, label, corner, others):
    x, y, s, _ = p.original([kp])
    x, y, s = x[0], y[0], s[0]
    half = max(4 * s, 12)
    ins = ax.inset_axes(corner)
    ins.imshow(p.image, cmap="gray", vmin=0, vmax=1)
    for xs, ys, ss, c in others:
        near = (np.abs(xs - x) < half + ss) & (np.abs(ys - y) < half + ss)
        _circles(ins, xs[near], ys[near], ss[near], c, lw=0.8)
    ins.add_patch(plt.Circle((x, y), s, fill=False, color=colour, linewidth=2))
    ins.set_xlim(x - half, x + half); ins.set_ylim(y + half, y - half)
    ins.set_xticks([]); ins.set_yticks([])
    for spine in ins.spines.values():
        spine.set_color(colour); spine.set_linewidth(1.5)
    ins.set_title(label, fontsize=7, color="black", backgroundcolor="white", pad=2)
    ax.indicate_inset_zoom(ins, edgecolor=colour, linewidth=1)


def draw_detection(p: Pipeline, axes, examples=None, stages=(0, 1, 2)):
    cand = p.original(p.candidates, refined=False)
    refined = p.original(p.refined)
    final = p.original(p.final)
    low = p.original(p.low_contrast)
    edge = p.original(p.edge_removed)
    titles = [f"(a) {len(p.candidates)} candidates (DoG extrema)", f"(b) {len(p.refined)} after the contrast test",
              f"(c) {len(p.final)} after the edge test"]
    for ax, stage in zip(axes, stages):
        _image(ax, p.image, titles[stage])
        if stage == 0:
            _circles(ax, *cand[:3], KEPT)
            handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=KEPT, label="candidate (radius σ)")]
        elif stage == 1:
            _circles(ax, *low[:3], CONTRAST)
            _circles(ax, *refined[:3], KEPT)
            handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=KEPT, label="kept (radius σ)"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec=CONTRAST, label=f"removed by contrast ({len(p.low_contrast)})")]
            if examples:
                _inset(p, ax, examples["contrast_rejected"], CONTRAST, "removed by contrast", [0.62, 0.02, 0.36, 0.36],
                       [(*refined[:3], KEPT)])
        else:
            _circles(ax, *edge[:3], EDGE)
            _circles(ax, *final[:3], KEPT)
            handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=KEPT, label="kept (radius σ)"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec=EDGE, label=f"removed by edge test ({len(p.edge_removed)})")]
            if examples:
                _inset(p, ax, examples["edge_rejected"], EDGE, "removed by edge test", [0.62, 0.02, 0.36, 0.36],
                       [(*final[:3], KEPT)])
        ax.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.85)


def figure_detection(p: Pipeline, examples: dict, folder: str):
    H, W = p.image.shape
    fig, axes = plt.subplots(1, 3, figsize=(18, 18 / 3 * H / W + 0.8))
    draw_detection(p, axes, examples)
    rc = p.refinement_counts
    fig.suptitle(f"Step 4: keypoint detection (Figure 5 of the paper). Refinement also drops {rc['singular']} singular, "
                 f"{rc['out_of_range']} out of range, {rc['not_converged']} unconverged and {rc['duplicate']} duplicate candidates",
                 fontsize=10)
    fig.tight_layout()
    _save(folder, fig, "04_detection_stages.png")


# 5. Orientation
def draw_orientation_patch(p: Pipeline, ax, kp, title):
    sigma_w = config.ORIENTATION_SIGMA_FACTOR * p.octave_sigma(kp)
    radius = config.ORIENTATION_RADIUS_FACTOR * sigma_w
    img = p.pyramid.gaussian_level(kp.octave, kp.nearest_gaussian_level())
    m = radius * 1.25
    x0, x1 = int(np.floor(kp.refined_x - m)), int(np.ceil(kp.refined_x + m))
    y0, y1 = int(np.floor(kp.refined_y - m)), int(np.ceil(kp.refined_y + m))
    extent = (x0 - 0.5, x1 + 0.5, y1 + 0.5, y0 - 0.5)
    ax.imshow(img[y0:y1 + 1, x0:x1 + 1], cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    d2 = (xs - kp.refined_x) ** 2 + (ys - kp.refined_y) ** 2
    weight = np.where(d2 <= radius * radius, np.exp(-d2 / (2 * sigma_w ** 2)), 0)
    overlay = np.zeros(weight.shape + (4,))
    overlay[..., :3] = matplotlib.colors.to_rgb(WINDOW)
    overlay[..., 3] = 0.45 * weight
    ax.imshow(overlay, extent=extent, interpolation="nearest")
    ax.add_patch(plt.Circle((kp.refined_x, kp.refined_y), radius, fill=False, color=WINDOW, linewidth=1.5))
    for k, c in enumerate(p.copies(kp)):
        ax.annotate("", xy=(kp.refined_x + radius * np.cos(c.orientation), kp.refined_y + radius * np.sin(c.orientation)),
                    xytext=(kp.refined_x, kp.refined_y), arrowprops=dict(arrowstyle="-|>", color=PEAKS[k], lw=2))
    ax.plot(kp.refined_x, kp.refined_y, "+", color=KEPT, ms=8, mew=1.5)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (octave px)", fontsize=8); ax.set_ylabel("y (octave px)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(handles=[Line2D([], [], color=WINDOW, label=f"window, radius 3 x 1.5σ = {radius:.1f} px"),
                       Patch(color=WINDOW, alpha=0.45, label=f"Gaussian weight, σ_w = 1.5σ = {sigma_w:.2f} px"),
                       Line2D([], [], marker="+", ls="", color=KEPT, label="refined position")] +
              [Line2D([], [], color=PEAKS[k], lw=2, label=f"orientation {k + 1}: {np.degrees(c.orientation):.1f}°")
               for k, c in enumerate(p.copies(kp))], fontsize=6.5, loc="upper left", framealpha=0.85)


def draw_orientation_histogram(p: Pipeline, ax, kp, title):
    h = p.orientation.build_histogram(p.orientation.window_samples(kp))
    peaks = p.orientation.find_peaks(h)
    centres = (np.arange(36) + 0.5) * 10
    colours = ["#9e9e9e"] * 36
    for k, i in enumerate(peaks):
        colours[i] = PEAKS[k]
    ax.bar(centres, h, width=9.2, color=colours)
    ax.axhline(config.ORIENTATION_PEAK_RATIO * h.max(), color="black", ls="--", lw=1, label="80% of the highest bin")
    for k, i in enumerate(peaks):
        hl, hc, hr = h[(i - 1) % 36], h[i], h[(i + 1) % 36]
        a, b = 0.5 * (hl + hr) - hc, 0.5 * (hr - hl)  # parabola a t^2 + b t + hc through t = -1, 0, 1
        t = np.linspace(-1, 1, 60)
        ax.plot(centres[i] + 10 * t, a * t * t + b * t + hc, color="black", lw=1.2, label="parabola through 3 bins" if k == 0 else None)
        t_peak = -b / (2 * a) if a != 0 else 0.0
        angle = np.degrees(p.orientation.interpolate_peak(h, i))
        ax.plot(centres[i] + 10 * t_peak, a * t_peak ** 2 + b * t_peak + hc, "v", color=PEAKS[k], ms=8, mec="black",
                label=f"peak {k + 1}: {angle:.1f}°")
    ax.set_xlim(-12, 372)
    ax.set_ylim(0, 1.3 * h.max())
    ax.set_xticks(range(0, 361, 45))
    ax.set_xlabel("gradient orientation (degrees), 36 bins of 10°", fontsize=8)
    ax.set_ylabel("weighted magnitude", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color="#9e9e9e", label="other bins"))
    ax.legend(handles=handles, fontsize=6.5, loc="upper right")


def figure_orientation(p: Pipeline, examples: dict, folder: str):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), gridspec_kw={"width_ratios": [1, 1.5]})
    for row, (name, label) in enumerate((("orientation_single", "one orientation"), ("orientation_double", "two orientations"))):
        kp = examples[name]
        x, y, s, _ = p.original([kp])
        head = f"Keypoint with {label}: octave {kp.octave}, σ = {s[0]:.2f} original px, |D| = {abs(kp.contrast):.4f}"
        draw_orientation_patch(p, axes[row, 0], kp, head)
        draw_orientation_histogram(p, axes[row, 1], kp, f"Orientation histogram ({label}), no smoothing")
    fig.suptitle("Step 5: orientation assignment (section 5)", fontsize=11)
    fig.tight_layout()
    _save(folder, fig, "05_orientation.png")


# 6. Descriptor
def draw_descriptor_patch(p: Pipeline, ax, kp, title):
    sigma, w, _, radius = p.descriptor.window_geometry(kp)
    n = config.DESCRIPTOR_WIDTH
    img = p.pyramid.gaussian_level(kp.octave, kp.nearest_gaussian_level())
    x0, x1 = int(np.floor(kp.refined_x - radius)), int(np.ceil(kp.refined_x + radius))
    y0, y1 = int(np.floor(kp.refined_y - radius)), int(np.ceil(kp.refined_y + radius))
    extent = (x0 - 0.5, x1 + 0.5, y1 + 0.5, y0 - 0.5)
    ax.imshow(img[y0:y1 + 1, x0:x1 + 1], cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    c, s = np.cos(kp.orientation), np.sin(kp.orientation)
    to_xy = lambda u, v: (kp.refined_x + w * (u * c - v * s), kp.refined_y + w * (u * s + v * c))
    for g in np.arange(-n / 2, n / 2 + 1):
        ax.plot(*to_xy(np.array([g, g]), np.array([-n / 2, n / 2])), color=WINDOW, lw=1)
        ax.plot(*to_xy(np.array([-n / 2, n / 2]), np.array([g, g])), color=WINDOW, lw=1)
    ax.annotate("", xy=to_xy(n / 2, 0), xytext=(kp.refined_x, kp.refined_y), arrowprops=dict(arrowstyle="-|>", color=PEAKS[0], lw=2.2))
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (octave px)", fontsize=8); ax.set_ylabel("y (octave px)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(handles=[Line2D([], [], color=WINDOW, label=f"4 x 4 grid, cell 3σ = {w:.1f} px (window 12σ)"),
                       Line2D([], [], color=PEAKS[0], lw=2, label=f"orientation {np.degrees(kp.orientation):.1f}°")],
              fontsize=7, loc="upper left", framealpha=0.85)


def draw_descriptor_grid(p: Pipeline, ax, kp, title):
    hist = p.descriptor.accumulate(p.descriptor.window_samples(kp))
    n, r = hist.shape[0], hist.shape[2]
    scale = 0.48 / hist.max()
    for row in range(n):
        for col in range(n):
            for o in range(r):
                phi = o * 2 * np.pi / r
                ax.plot([col, col + scale * hist[row, col, o] * np.cos(phi)], [row, row + scale * hist[row, col, o] * np.sin(phi)],
                        color=PEAKS[0], lw=1.6, solid_capstyle="round")
            ax.plot(col, row, ".", color="black", ms=3)
    for g in np.arange(-0.5, n):
        ax.axvline(g, color="#9e9e9e", lw=0.8); ax.axhline(g, color="#9e9e9e", lw=0.8)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    ax.legend(handles=[Line2D([], [], color=PEAKS[0], lw=1.6, label="8 bins per cell, length ∝ bin value")], fontsize=7,
              loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False)


def draw_descriptor_bars(p: Pipeline, ax_before, ax_after, kp):
    raw = p.descriptor.accumulate(p.descriptor.window_samples(kp)).ravel()
    before = raw / np.linalg.norm(raw)
    after = p.descriptor.normalize(raw)
    capped = int((before > config.DESCRIPTOR_CLIP).sum())
    for ax, v, label, colour in ((ax_before, before, f"unit length, before the cap ({capped} values above 0.2)", "#9e9e9e"),
                                 (ax_after, after, "after capping at 0.2 and renormalizing (the final descriptor)", PEAKS[0])):
        ax.bar(np.arange(len(v)), v, width=0.9, color=colour)
        ax.axhline(config.DESCRIPTOR_CLIP, color=CONTRAST, ls="--", lw=1, label="0.2 cap")
        ax.set_xlim(-1, len(v))
        ax.set_ylim(0, max(before.max(), after.max()) * 1.08)
        ax.set_title(label, fontsize=9)
        ax.set_ylabel("value", fontsize=8)
        ax.set_xticks(range(0, 129, 16))
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, loc="upper right")
    ax_after.set_xlabel("descriptor index (row, column, orientation bin)", fontsize=8)


def figure_descriptor(p: Pipeline, examples: dict, folder: str):
    kp = examples["descriptor"]
    _, _, s, _ = p.original([kp])
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.35)
    top = gs[0, :].subgridspec(1, 2)
    draw_descriptor_patch(p, fig.add_subplot(top[0, 0]), kp, f"Keypoint: octave {kp.octave}, σ = {s[0]:.2f} original px, |D| = {abs(kp.contrast):.4f}")
    draw_descriptor_grid(p, fig.add_subplot(top[0, 1]), kp, "4 x 4 orientation histograms in the keypoint frame (as in Figure 7)")
    bars = gs[1, :].subgridspec(2, 1, hspace=0.6)
    draw_descriptor_bars(p, fig.add_subplot(bars[0]), fig.add_subplot(bars[1]), kp)
    fig.suptitle("Step 6: keypoint descriptor, 4 x 4 x 8 = 128 values (section 6)", fontsize=11)
    _save(folder, fig, "06_descriptor.png")


# 7. Final keypoints
def draw_final(p: Pipeline, ax, width=0.0012):
    x, y, s, t = p.original(p.oriented)
    _image(ax, p.image, f"{len(p.oriented)} oriented keypoints at {len(p.final)} locations")
    _arrows(ax, x, y, s, t, KEPT, width=width)
    ax.legend(handles=[Line2D([], [], color=KEPT, lw=1.5, label="keypoint: start at the location, length 3σ, along the orientation")],
              loc="upper left", fontsize=7, framealpha=0.85)


def figure_final(p: Pipeline, folder: str):
    H, W = p.image.shape
    fig, ax = plt.subplots(figsize=(12, 12 * H / W + 0.5))
    draw_final(p, ax)
    ax.set_title(f"Step 7: final keypoints, {len(p.oriented)} oriented keypoints at {len(p.final)} locations", fontsize=11)
    _save(folder, fig, "07_final_keypoints.png")


# 0. Overview
def figure_overview(p: Pipeline, examples: dict, folder: str):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    draw_input(p, axes[0, 0])
    axes[0, 0].set_title("1. Input (grayscale, doubled for octave 0)", fontsize=10)
    limit = dog_limits(p)[1]
    im = axes[0, 1].imshow(p.pyramid.dog_level(1, 1) / limit, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0, 1].set_axis_off()
    axes[0, 1].set_title("2. Difference of Gaussians (octave 1, level 1)", fontsize=10)
    fig.colorbar(im, ax=axes[0, 1], fraction=0.035, pad=0.02).set_label("D / 99th percentile of |D|", fontsize=8)
    draw_detection(p, [axes[0, 2]], stages=(2,))
    axes[0, 2].set_title(f"3. Detection: {len(p.final)} keypoints after the contrast and edge tests", fontsize=10)
    draw_orientation_histogram(p, axes[1, 0], examples["orientation_double"], "4. Orientation histogram (two peaks kept)")
    draw_descriptor_grid(p, axes[1, 1], examples["descriptor"], "5. Descriptor: 4 x 4 cells x 8 orientations")
    draw_final(p, axes[1, 2], width=0.0016)
    axes[1, 2].set_title(f"6. Final: {len(p.oriented)} oriented keypoints", fontsize=10)
    fig.suptitle("SIFT pipeline on kodim01 (Lowe 2004 as written)", fontsize=13)
    fig.tight_layout()
    _save(folder, fig, "00_overview.png")


def write_selected(p: Pipeline, examples: dict, path: str):
    if os.path.exists(path):
        raise FileExistsError(f"Refusing to overwrite {path}.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["role", "octave", "level", "refined_level", "refined_x_octave", "refined_y_octave", "x_original", "y_original",
                         "sigma_octave", "sigma_original", "orientation_deg", "orientations", "contrast", "rule"])
        for role, kp in examples.items():
            x, y, s, _ = p.original([kp])
            copies = p.copies(kp) if role.startswith(("orientation", "descriptor")) else []
            angle = f"{np.degrees(kp.orientation):.3f}" if kp.orientation is not None else ""
            if role.startswith("orientation"):
                angle = ";".join(f"{np.degrees(c.orientation):.3f}" for c in copies)
            writer.writerow([role, kp.octave, kp.level, f"{kp.refined_level:.4f}", f"{kp.refined_x:.3f}", f"{kp.refined_y:.3f}",
                             f"{x[0]:.3f}", f"{y[0]:.3f}", f"{p.octave_sigma(kp):.4f}", f"{s[0]:.4f}", angle, len(copies),
                             f"{kp.contrast:.6f}", RULES[role]])


def outputs(results_dir: str) -> list:
    folder = os.path.join(results_dir, "figures", "pipeline")
    return [os.path.join(folder, f) for f in FIGURES] + [os.path.join(results_dir, "data", "pipeline", "selected_keypoints.csv")]


def run(results_dir: str, image_index: int = 8):
    '''Builds every stage on one image and draws all the panels.'''
    paths = outputs(results_dir)
    clashes = [q for q in paths if os.path.exists(q)]
    if clashes:
        raise SystemExit("Refusing to overwrite existing outputs:\n  " + "\n  ".join(clashes))
    folder, csv_path = os.path.dirname(paths[0]), paths[-1]
    os.makedirs(folder, exist_ok=True)
    config.VERIFY_CHECKS = False
    p = Pipeline(Dataloader(config.DATABASE_MAIN).get_item(image_index))
    examples = select(p)
    figure_input(p, folder)
    figure_gaussian(p, folder)
    figure_dog(p, folder)
    figure_detection(p, examples, folder)
    figure_orientation(p, examples, folder)
    figure_descriptor(p, examples, folder)
    figure_final(p, folder)
    figure_overview(p, examples, folder)
    write_selected(p, examples, csv_path)
    print(f"candidates {len(p.candidates)}, after contrast {len(p.refined)} (contrast removed {len(p.low_contrast)}), "
          f"after edges {len(p.final)} (edge removed {len(p.edge_removed)}), oriented {len(p.oriented)}, described {len(p.described)}")
    for name in paths:
        print("saved", name)


def main():
    parser = argparse.ArgumentParser(description="Step-by-step figures of the SIFT pipeline.")
    parser.add_argument("--results-dir", default="results", help="existing outputs are never overwritten")
    parser.add_argument("--image", type=int, default=8, help="image index (8 = kodim01)")
    args = parser.parse_args()
    run(args.results_dir, args.image)


if __name__ == "__main__":
    main()
