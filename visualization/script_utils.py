'''
Helpers shared by the user-facing scripts (detect.py, match.py, detect_custom.py): loading, drawing, printing, saving.
'''
import argparse
import os
import time

import numpy as np

KEYPOINT = "#ffd400"  # same yellow as the pipeline and all-images figures
CORRECT, INCORRECT = "#2ca02c", "#d62728"


class DefaultsFormatter(argparse.ArgumentDefaultsHelpFormatter):
    '''Shows "(default: ...)" only for real values, not for None or off switches.'''
    def _get_help_string(self, action):
        if action.default in (None, False):
            return action.help
        return super()._get_help_string(action)


def use_backend(show: bool):
    '''Non-interactive backend unless a window is wanted.'''
    import matplotlib
    if not show:
        matplotlib.use("Agg")


def load_image(path: str) -> np.ndarray:
    '''Any image file as grayscale floats in [0, 1], through the project's preprocessing.'''
    import skimage as ski
    from processing.preprocessing import preprocess
    if not os.path.isfile(path):
        raise SystemExit(f"No such image: {path}")
    raw = ski.io.imread(path)
    if raw.ndim == 3 and raw.shape[2] == 4:
        raw = (ski.color.rgba2rgb(raw) * np.iinfo(raw.dtype).max).astype(raw.dtype) if raw.dtype.kind in "ui" else ski.color.rgba2rgb(raw)
    if raw.dtype.kind in "ui":
        raw = preprocess(raw).normalize()
    else:
        raw = np.clip(raw.astype(np.float64), 0.0, 1.0)
    return preprocess(raw).gray_scale()


def draw_keypoints(ax, image: np.ndarray, result, lw: float = 0.5):
    '''Final keypoints: a circle of radius sigma per location and a tick along each orientation.'''
    from matplotlib.collections import EllipseCollection, LineCollection
    edges, oriented = result.arrays["after_edges"], result.arrays["oriented"]
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.add_collection(EllipseCollection(2 * edges["sigma"], 2 * edges["sigma"], np.zeros(len(edges["x"])), units="xy",
                                        offsets=np.column_stack([edges["x"], edges["y"]]), offset_transform=ax.transData,
                                        facecolors="none", edgecolors=KEYPOINT, linewidths=lw))
    x, y, s, t = oriented["x"], oriented["y"], oriented["sigma"], oriented["theta"]
    ticks = np.stack([np.column_stack([x, y]), np.column_stack([x + s * np.cos(t), y + s * np.sin(t)])], axis=1)  # y down
    ax.add_collection(LineCollection(ticks, colors=KEYPOINT, linewidths=lw))
    ax.set_xlim(-0.5, image.shape[1] - 0.5); ax.set_ylim(image.shape[0] - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])


def timed_extract(extractor, image: np.ndarray):
    '''(result, seconds) for one extraction with descriptors.'''
    start = time.perf_counter()
    result = extractor.extract(image, describe=True)
    return result, time.perf_counter() - start


def print_counts(result, seconds: float, label: str = ""):
    c = result.counts
    print(f"{label}candidates {c['candidates']}, after contrast {c['after_contrast']}, after edges {c['after_edges']}, "
          f"oriented {c['oriented']}, described {c['described']}  ({seconds:.1f} s)")


def keypoint_figure(image: np.ndarray, result, title: str):
    '''One image with its final keypoints and a legend.'''
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    h, w = image.shape
    fig, ax = plt.subplots(figsize=(10 * w / max(h, w) + 0.2, 10 * h / max(h, w) + 0.6))
    draw_keypoints(ax, image, result)
    ax.set_title(title, fontsize=11)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec=KEYPOINT, label="circle: radius σ"),
                       Line2D([], [], color=KEYPOINT, label="tick: orientation")], loc="upper left", fontsize=8, framealpha=0.85)
    return fig


def finish(fig, out: str, show: bool):
    '''Saves the figure (200 dpi) and optionally shows it.'''
    import matplotlib.pyplot as plt
    folder = os.path.dirname(os.path.abspath(out))
    os.makedirs(folder, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")
    if show:
        plt.show()
    plt.close(fig)
