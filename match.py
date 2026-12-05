'''
Transform an image, match it back to the original with SIFT, and draw the matches.
Usage: python match.py <image_path> [--rotation DEG] [--scale S] [--tilt DEG] [--noise P] [--seed N] [--bbf] [--out <png_path>] [--show]
'''
import argparse
import os

import numpy as np

from visualization import script_utils as su

DEFAULTS = {"rotation": 30.0, "scale": 0.6, "tilt": 20.0, "noise": 0.01}


def transform_parameters(args) -> dict:
    '''The fixed default transform, or a random one from the evaluation ranges (--seed); explicit values win.'''
    from evaluation.transforms import sample_parameters
    if args.seed is None:
        params = sample_parameters(np.random.default_rng(0))
        params.update(stretch=1.0, stretch_axis=0.0, contrast=1.0, brightness=0.0, tilt_axis=0.0,
                      rotation=np.radians(DEFAULTS["rotation"]), scale=DEFAULTS["scale"], tilt_deg=DEFAULTS["tilt"],
                      noise=DEFAULTS["noise"])
    else:
        params = sample_parameters(np.random.default_rng(args.seed), noise=DEFAULTS["noise"])
    if args.rotation is not None:
        params["rotation"] = np.radians(args.rotation)
    if args.scale is not None:
        params["scale"] = args.scale
    if args.tilt is not None:
        params["tilt_deg"] = args.tilt
    if args.noise is not None:
        params["noise"] = args.noise
    return params


def main():
    parser = argparse.ArgumentParser(description="Transform an image, match it to the original, and draw the matches. "
                                                 "Defaults: rotation 30, scale 0.6, tilt 20, noise 0.01; with --seed and no explicit "
                                                 "values, a random transform from the evaluation ranges is drawn instead.")
    parser.add_argument("image", help="path to the image")
    parser.add_argument("--rotation", type=float, default=None, help="rotation in degrees (default 30)")
    parser.add_argument("--scale", type=float, default=None, help="scale factor (default 0.6)")
    parser.add_argument("--tilt", type=float, default=None, help="viewpoint tilt in degrees, a cos(tilt) foreshortening (default 20)")
    parser.add_argument("--noise", type=float, default=None, help="uniform noise amplitude, as a fraction of the range (default 0.01)")
    parser.add_argument("--seed", type=int, default=None, help="draw a random transform with this seed")
    parser.add_argument("--bbf", action="store_true", help="Best-Bin-First search (200 checks) instead of exact search")
    parser.add_argument("--out", default=None, help="output PNG (default: <image_name>_matches.png in the working directory)")
    parser.add_argument("--show", action="store_true", help="also open the figure in a window")
    args = parser.parse_args()
    if args.scale is not None and args.scale <= 0:
        parser.error("--scale must be positive")
    if args.tilt is not None and not 0 <= args.tilt < 90:
        parser.error("--tilt must be in [0, 90)")
    if args.noise is not None and args.noise < 0:
        parser.error("--noise must be >= 0")
    su.use_backend(args.show)

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from processing.extractor import Extractor
    from evaluation.transforms import affine_matrix, apply
    from evaluation.repeatability import project_to_original, within_tolerance
    from matching.database import MatchDatabase
    from matching.ratio import match
    from matching.hough import Hough
    import config.config as config

    image = su.load_image(args.image)
    name = os.path.basename(args.image)
    params = transform_parameters(args)
    print(f"transform: rotation {np.degrees(params['rotation']):.1f} deg, scale {params['scale']:.3f}, tilt {params['tilt_deg']:.1f} deg, "
          f"noise {params['noise']:.3f}, stretch {params['stretch']:.3f}, contrast {params['contrast']:.3f}, "
          f"brightness {params['brightness']:+.3f}")
    M, _ = affine_matrix(params, image.shape)
    timg, _ = apply(image, params)

    extractor = Extractor()
    original, s1 = su.timed_extract(extractor, image)
    su.print_counts(original, s1, "original:    ")
    transformed, s2 = su.timed_extract(extractor, timg)
    su.print_counts(transformed, s2, "transformed: ")

    database = MatchDatabase([original], [0])
    q = transformed.arrays["described"]
    method = "bbf" if args.bbf else "exact"
    matches = match(transformed.descriptors, database, method)
    accepted = [m for m in matches if m.accepted]
    rows = np.array([m.nearest for m in accepted], dtype=int)
    qi = np.array([m.query for m in accepted], dtype=int)
    if len(accepted):
        projected = project_to_original({k: q[k][qi] for k in ("x", "y", "sigma", "theta")}, M)
        geometry = {"x": database.x, "y": database.y, "sigma": database.sigma, "theta": database.theta}
        correct = within_tolerance(projected, geometry, rows)
    else:
        correct = np.zeros(0, dtype=bool)
    hough = Hough(database)
    hough.vote(matches, q)
    clusters = hough.clusters()
    in_top = {matches[i].query for i in clusters[0][1]} if clusters else set()
    share = 100 * correct.mean() if len(correct) else 0.0
    print(f"matching ({method}, ratio {config.MATCH_RATIO}): {len(accepted)} of {len(matches)} matches accepted, "
          f"{int(correct.sum())} correct ({share:.1f}%), largest Hough cluster {len(in_top)} matches")

    h1, w1 = image.shape
    h2, w2 = timg.shape
    gap = 20
    canvas = np.ones((max(h1, h2), w1 + gap + w2))
    canvas[:h1, :w1] = image
    canvas[:h2, w1 + gap:] = timg
    fig, ax = plt.subplots(figsize=(14, 14 * canvas.shape[0] / canvas.shape[1] + 1))
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    for k, m in enumerate(accepted):
        thick = m.query in in_top
        ax.plot([database.x[m.nearest], q["x"][m.query] + w1 + gap], [database.y[m.nearest], q["y"][m.query]],
                color=su.CORRECT if correct[k] else su.INCORRECT, linewidth=1.8 if thick else 0.5, alpha=0.9 if thick else 0.6)
    ax.legend(handles=[Line2D([], [], color=su.CORRECT, label=f"correct under the known transform ({int(correct.sum())})"),
                       Line2D([], [], color=su.INCORRECT, label=f"incorrect ({int((~correct).sum())})"),
                       Line2D([], [], color="black", lw=1.8, label=f"thick: largest Hough cluster ({len(in_top)})")],
              loc="lower left", fontsize=8, framealpha=0.85)
    ax.set_title(f"{name} (left) and its transform (right): rotation {np.degrees(params['rotation']):.0f}°, scale {params['scale']:.2f}, "
                 f"tilt {params['tilt_deg']:.0f}°, noise {params['noise']:.2f}\n{len(accepted)} matches pass the {config.MATCH_RATIO} "
                 f"ratio test ({method} search), {share:.0f}% correct", fontsize=10)
    ax.set_axis_off()
    fig.tight_layout()
    su.finish(fig, args.out or f"{os.path.splitext(name)[0]}_matches.png", args.show)


if __name__ == "__main__":
    main()
