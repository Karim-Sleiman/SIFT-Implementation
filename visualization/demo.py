'''
Matching demo: an original and its transform side by side, ratio-test matches coloured by correctness, the largest Hough cluster drawn thicker.
'''
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config.config as config
from data.data import Dataloader
from processing.extractor import Extractor
from evaluation import experiments as ex
from evaluation.transforms import sample_parameters, affine_matrix, apply
from evaluation.repeatability import project_to_original, within_tolerance
from evaluation.matching_eval import build_database
from matching.ratio import match
from matching.hough import Hough
from visualization.plots import _save

DEMO_TRANSFORM = {"rotation": np.radians(30), "scale": 0.6, "tilt_deg": 20, "tilt_axis": 0.0, "stretch": 1.0,
                  "contrast": 1.0, "brightness": 0.0, "noise": 0.0}


def run_demo(results_dir: str, image_index: int, images: list):
    '''
    Matches the transformed image against every original and draws the result.
    '''
    loader = Dataloader(config.DATABASE_MAIN)
    names = loader.all_items()
    extractor = Extractor()
    images = sorted(set(images) | {image_index})
    originals =[ex.original_result(results_dir, extractor, loader.get_item(i), names[i]) for i in images]
    database = build_database(originals, images)
    image = loader.get_item(image_index)
    params = sample_parameters(np.random.default_rng(0))
    params.update(DEMO_TRANSFORM)
    M, _ = affine_matrix(params, image.shape)
    timg, _ = apply(image, params)
    t = extractor.extract(timg, describe=True)
    q = t.arrays["described"]

    matches = match(t.descriptors, database, "exact")
    accepted = [m for m in matches if m.accepted]
    rows = np.array([m.nearest for m in accepted], dtype=int)
    qi = np.array([m.query for m in accepted], dtype=int)
    projected = project_to_original({k: q[k][qi] for k in ("x", "y", "sigma", "theta")}, M)
    geometry = {"x": database.x, "y": database.y, "sigma": database.sigma, "theta": database.theta}
    same_image = database.image[rows] == image_index if len(rows) else np.zeros(0, bool)
    correct = same_image & within_tolerance(projected, geometry, rows) if len(rows) else np.zeros(0, bool)

    hough = Hough(database)
    hough.vote(matches, q)
    clusters = hough.clusters()
    top_key, top_members = clusters[0] if clusters else (None, [])
    in_top = {matches[i].query for i in top_members}

    # Side by side: original on the left, transform on the right.
    h1, w1 = image.shape
    h2, w2 = timg.shape
    gap = 20
    canvas = np.ones((max(h1, h2), w1 + gap + w2))
    canvas[:h1, :w1] = image
    canvas[:h2, w1 + gap:] = timg
    fig, ax = plt.subplots(figsize=(14, 14 * canvas.shape[0] / canvas.shape[1] + 1))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    for k, m in enumerate(accepted):
        if not same_image[k]:
            continue
        thick = m.query in in_top and top_key is not None and top_key[0] == image_index
        ax.plot([database.x[m.nearest], q["x"][m.query] + w1 + gap], [database.y[m.nearest], q["y"][m.query]],
                color="#2ca02c" if correct[k] else "#d62728", linewidth=1.8 if thick else 0.5, alpha=0.9 if thick else 0.6)
    other = int((~same_image).sum())
    top_text = (f"largest Hough cluster: {len(top_members)} matches to {names[top_key[0]]} (thick)" if top_key is not None
                else "no Hough cluster")
    ax.set_title(f"{names[image_index]}: 30 deg rotation, 0.6 scale, 20 deg tilt. {len(accepted)} matches pass the ratio test: "
                 f"{int(correct.sum())} correct (green), {int((same_image & ~correct).sum())} incorrect (red)"
                 f"{f', {other} to other images (not drawn)' if other else ''}.\n{top_text}", fontsize=10)
    ax.set_axis_off()
    fig.tight_layout()
    _save(results_dir, fig, "demo.png")

    path = os.path.join(results_dir, "data", "demo_matches.csv")
    if os.path.exists(path):
        raise FileExistsError(f"Refusing to overwrite {path}.")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query", "database_row", "database_image", "ratio", "correct", "in_largest_cluster"])
        for k, m in enumerate(accepted):
            w.writerow([m.query, m.nearest, names[database.image[m.nearest]], round(m.ratio, 4), bool(correct[k]), m.query in in_top])
