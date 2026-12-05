'''
Our SIFT (Lowe 2004 as written) on every image: one keypoint overlay per image, a contact sheet and per-image counts.
Run: python -m visualization.all_images
'''
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.lines import Line2D
import numpy as np

import config.config as config
from data.data import Dataloader
from processing.extractor import Extractor
from processing.sigma import Sigma
from evaluation.report_io import refuse_existing, save_figure, write_table

KEYPOINT = "#ffd400"  # same yellow as the pipeline figures
COLUMNS = 4


def image_type(name: str, shape: tuple) -> str:
    '''Kodak, aerial 512 or aerial 1024.'''
    return "Kodak" if name.startswith("kodim") else f"aerial {max(shape)}"


def draw(ax, image, result, lw=0.5):
    '''Final keypoints: a circle of radius sigma per location and a tick along each orientation.'''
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


def outputs(results_dir: str) -> list:
    folder, data = os.path.join(results_dir, "figures", "all_images"), os.path.join(results_dir, "data", "all_images")
    stems = [os.path.splitext(n)[0] for n in Dataloader(config.DATABASE_MAIN).all_items()]
    return ([os.path.join(folder, f"{s}_keypoints.png") for s in stems] + [os.path.join(folder, "contact_sheet.png")] +
            [os.path.join(data, f) for f in ("counts.csv", "counts.md", "counts_by_type.csv", "counts_by_type.md")])


def run(results_dir: str):
    '''Extracts every image once (single process) and writes the overlays, contact sheet and counts.'''
    folder = os.path.join(results_dir, "figures", "all_images")
    data = os.path.join(results_dir, "data", "all_images")
    loader = Dataloader(config.DATABASE_MAIN)
    names = loader.all_items()
    stems = [os.path.splitext(n)[0] for n in names]
    refuse_existing(outputs(results_dir))
    config.VERIFY_CHECKS = False
    extractor = Extractor()
    sigma = Sigma(sigma_zero=config.BASE_SIGMA, scale_samples=config.SCALE_SAMPLES, doubling_flag=config.DOUBLING_FLAG,
                  min_octave_size=config.MIN_OCTAVE_SIZE, sigma_camera_blur=config.CAMERA_SIGMA)
    rows, kept = [], []
    for i, (name, stem) in enumerate(zip(names, stems)):
        image = loader.get_item(i)
        start = time.perf_counter()
        result = extractor.extract(image, describe=True)
        seconds = time.perf_counter() - start
        c = result.counts
        rows.append({"image": name, "type": image_type(name, image.shape), "width": image.shape[1], "height": image.shape[0],
                     "octaves": sigma.number_of_octaves(image.shape), "candidates": c["candidates"], "after_contrast": c["after_contrast"],
                     "after_edges": c["after_edges"], "oriented": c["oriented"], "described": c["described"],
                     "multiple_orientations_pct": 100 * c["orientation"]["multiple"] / max(1, c["after_edges"]), "seconds": seconds})
        h, w = image.shape
        fig, ax = plt.subplots(figsize=(10 * w / max(h, w) + 0.2, 10 * h / max(h, w) + 0.6))
        draw(ax, image, result)
        ax.set_title(f"{name}: {c['after_edges']} keypoint locations, {c['oriented']} oriented keypoints", fontsize=11)
        ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec=KEYPOINT, label="circle: radius σ"),
                           Line2D([], [], color=KEYPOINT, label="tick: orientation")], loc="upper left", fontsize=8, framealpha=0.85)
        save_figure(fig, os.path.join(folder, f"{stem}_keypoints.png"), pdf=False)
        kept.append((name, image, result))
        print(f"{name}: {c['after_edges']} locations, {c['oriented']} oriented, {seconds:.1f} s", flush=True)

    # Contact sheet: 4 columns, each tile labelled with name and count.
    n_rows = int(np.ceil(len(kept) / COLUMNS))
    fig, axes = plt.subplots(n_rows, COLUMNS, figsize=(10, 2.45 * n_rows + 0.6))
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, (name, image, result) in zip(axes.ravel(), kept):
        ax.set_axis_on()
        draw(ax, image, result, lw=0.25)
        ax.set_title(f"{os.path.splitext(name)[0]}: {result.counts['oriented']} keypoints", fontsize=9, pad=3)
    fig.suptitle(f"Our SIFT on all {len(kept)} images (Lowe 2004 as written): circles of radius σ, ticks along the orientation",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    save_figure(fig, os.path.join(folder, "contact_sheet.png"), pdf=False)

    write_table(rows, os.path.join(data, "counts.csv"), title="Our SIFT on every image",
                note="Counts after each stage; seconds is one single-process extraction with descriptors (preprocessing excluded).")
    fields = ["octaves", "candidates", "after_contrast", "after_edges", "oriented", "described", "multiple_orientations_pct", "seconds"]
    by_type = []
    for t in ("Kodak", "aerial 512", "aerial 1024"):
        g = [r for r in rows if r["type"] == t]
        for stat, f in (("mean", np.mean), ("median", np.median)):
            by_type.append({"type": t, "images": len(g), "statistic": stat, **{k: float(f([r[k] for r in g])) for k in fields}})
    write_table(by_type, os.path.join(data, "counts_by_type.csv"), title="Counts per image type (mean and median over images)")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Keypoint overlays and counts for every image.")
    parser.add_argument("--results-dir", default="results", help="existing outputs are never overwritten")
    run(parser.parse_args().results_dir)


if __name__ == "__main__":
    main()
