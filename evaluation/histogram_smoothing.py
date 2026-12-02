'''
Histogram smoothing experiment: smoothing the 36-bin orientation histogram (not in Lowe 2004) on the comparison protocol.
The pipeline itself is unchanged; smoothing exists only inside this experiment. Run: python -m evaluation.histogram_smoothing
'''
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config.config as config
from data.data import Dataloader
from processing.extractor import ExtractionResult, _original_arrays
from processing.sigma import Sigma
from processing.pyramid import Pyramid
from processing.detection import Detection
from processing.gradient import Gradient
from processing.orientation import Orientation
from processing.descriptor import Descriptor
from processing.bookkeeping import Bookkeeping
from evaluation import experiments as ex
from evaluation.transforms import affine_matrix, apply
from evaluation.repeatability import repeatability, total, eligible, candidates, project_to_original
from evaluation.matching_eval import build_database, query_packet, evaluate_packet

TWO_PI = 2 * np.pi
VARIANTS = {"none": ("None (Lowe 2004 as written)", "#1f77b4"),
            "opencv": ("OpenCV-style: [1, 4, 6, 4, 1]/16, one pass", "#2ca02c"),
            "skimage": ("scikit-image-style: [1, 1, 1]/3, six passes", "#ff7f0e")}
SETTINGS = {"default": "Default (1% noise)", "noise10": "10% noise", "tilt50": "50° tilt"}
RATES = {"cond_highest": ("cond_highest_agree", "cond_locations"), "cond_all": ("cond_all_agree", "cond_copies"),
         "orientation": ("orientation_matched", "orientation_eligible"), "nearest": ("nearest_correct", "nearest_eligible"),
         "errors_over_15": ("errors_over_15", "errors_counted")}
COUNTS = ("location_eligible", "location_matched", "orientation_eligible", "orientation_matched", "cond_locations",
          "cond_highest_agree", "cond_copies", "cond_all_agree", "nearest_eligible", "nearest_correct", "errors_counted", "errors_over_15")
K5 = np.array([1, 4, 6, 4, 1]) / 16


class SmoothedOrientation(Orientation):
    def __init__(self, gradient, sigma, smoothing: str):
        '''Orientation whose histogram is smoothed before finding peaks.'''
        super().__init__(gradient, sigma)
        self.smoothing = smoothing

    def smooth(self, h: np.ndarray) -> np.ndarray:
        '''Circular smoothing of the 36-bin histogram.'''
        if self.smoothing == "opencv":
            return sum(c * np.roll(h, s) for c, s in zip(K5, (-2, -1, 0, 1, 2)))
        for _ in range(6):
            h = (np.roll(h, 1) + h + np.roll(h, -1)) / 3
        return h

    def peak_angles(self, keypoint) -> list:
        '''Peak angles of the smoothed histogram, highest first.'''
        h = self.smooth(self.build_histogram(self.window_samples(keypoint)))
        return [self.interpolate_peak(h, i) for i in self.find_peaks(h)]


def extract_variants(image: np.ndarray) -> dict:
    '''Stages 1-4 once, then orientations and descriptors per variant.'''
    sigma = Sigma(sigma_zero=config.BASE_SIGMA, scale_samples=config.SCALE_SAMPLES, doubling_flag=config.DOUBLING_FLAG,
                  min_octave_size=config.MIN_OCTAVE_SIZE, sigma_camera_blur=config.CAMERA_SIGMA)
    bookkeeping = Bookkeeping(sigma)
    pyramid = Pyramid(image, sigma); pyramid.build()
    after_edges, _ = Detection(pyramid, sigma).run()
    gradient = Gradient(pyramid); gradient.build()
    edges = _original_arrays(bookkeeping, after_edges, refined=True)
    location = {(k.octave, k.level, k.x, k.y): i for i, k in enumerate(after_edges)}
    out = {}
    for v in VARIANTS:
        o = Orientation(gradient, sigma) if v == "none" else SmoothedOrientation(gradient, sigma, v)
        oriented, _ = o.assign_all(after_edges)
        described, _ = Descriptor(gradient, sigma).describe_all(oriented)
        r = ExtractionResult()
        r.keypoints = {}
        r.image_shape = tuple(int(d) for d in image.shape)
        r.arrays["after_edges"] = edges
        r.arrays["oriented"] = _original_arrays(bookkeeping, oriented, refined=True)
        r.arrays["oriented"]["parent"] = np.array([location[(k.octave, k.level, k.x, k.y)] for k in oriented], dtype=int)
        r.arrays["described"] = _original_arrays(bookkeeping, described, refined=True)
        r.descriptors = np.array([k.descriptor for k in described]) if described else np.zeros((0, 128))
        r.counts = {"after_edges": len(after_edges), "oriented": len(oriented)}
        out[v] = r
    return out


def orientation_errors(original, transformed, matrix, mask) -> np.ndarray:
    '''Smallest error (degrees) of each transformed copy at a location match, against all copies of the matched originals.'''
    o_e, o_o, t_e, t_o = (original.arrays["after_edges"], original.arrays["oriented"],
                          transformed.arrays["after_edges"], transformed.arrays["oriented"])
    idx = np.flatnonzero(eligible(t_e, mask, config.EVAL_ELIGIBLE_RADIUS))
    if not len(idx) or not len(t_o["x"]):
        return np.zeros(0)
    cands = candidates(project_to_original({k: t_e[k][idx] for k in ("x", "y", "sigma")}, matrix), o_e)
    theta = project_to_original({k: t_o[k] for k in ("x", "y", "sigma", "theta")}, matrix)["theta"]
    orig_copies, trans_copies = {}, {}
    for k, p in enumerate(o_o["parent"]):
        orig_copies.setdefault(int(p), []).append(k)
    for j, p in enumerate(t_o["parent"]):
        trans_copies.setdefault(int(p), []).append(j)
    errors = []
    for i, c in zip(idx, cands):
        others = np.array([o_o["theta"][k] for m in c for k in orig_copies.get(int(m), [])])
        if not len(others):
            continue
        for j in trans_copies.get(int(i), []):
            errors.append(np.degrees(np.min(np.abs(np.mod(others - theta[j] + np.pi, TWO_PI) - np.pi))))
    return np.array(errors)


def transform(image_index: int, repeat: int, setting: str) -> dict:
    '''The comparison run's transform, with the setting's noise or tilt.'''
    params = ex.transform_parameters(image_index, repeat)
    params["noise"] = 0.10 if setting == "noise10" else config.EVAL_NOISE
    if setting == "tilt50":
        params["tilt_deg"] = 50
    return params


def run_task(image_index: int, repeats: int):
    '''Originals and every transform of one image for all variants and settings: counts and query packets.'''
    config.VERIFY_CHECKS = False
    image = Dataloader(config.DATABASE_MAIN).get_item(image_index)
    originals = extract_variants(image)
    counts = {(v, s): {c: 0 for c in COUNTS} | {"skipped_repeats": 0} for v in VARIANTS for s in SETTINGS}
    packets = {(v, s): [] for v in VARIANTS for s in SETTINGS}
    for s in SETTINGS:
        for r in range(repeats):
            params = transform(image_index, r, s)
            M, _ = affine_matrix(params, image.shape)
            timg, mask = apply(image, params)
            try:
                transformed = extract_variants(timg)
            except ValueError:
                for v in VARIANTS:
                    counts[(v, s)]["skipped_repeats"] += 1
                continue
            for v in VARIANTS:
                o, t = originals[v], transformed[v]
                c = total(repeatability(o.arrays["after_edges"], o.arrays["oriented"], t.arrays["after_edges"], t.arrays["oriented"],
                                        M, mask, config.EVAL_ELIGIBLE_RADIUS))
                err = orientation_errors(o, t, M, mask)
                c["errors_counted"], c["errors_over_15"] = len(err), int((err > 15).sum())
                for k, val in c.items():
                    counts[(v, s)][k] += val
                packets[(v, s)].append(query_packet(t, mask, M))
    return image_index, originals, counts, packets


def _pct(num, den):
    return 100 * num / den if den else float("nan")


def outputs(results_dir: str) -> list:
    data = os.path.join(results_dir, "data", "histogram_smoothing")
    return [os.path.join(data, "per_image.csv"), os.path.join(data, "summary.csv"),
            os.path.join(results_dir, "figures", "histogram_smoothing.png")]


def run(results_dir: str, images: list, repeats: int, workers: int):
    '''Runs every variant and setting, scores nearest descriptors per variant database, and writes the CSVs and figure.'''
    with ProcessPoolExecutor(workers, initializer=ex.worker_init) as pool:
        results = list(pool.map(run_task, images, [repeats] * len(images)))
    names = Dataloader(config.DATABASE_MAIN).all_items()
    rows = []
    for v in VARIANTS:
        database = build_database([res[1][v] for res in results], images)
        for s in SETTINGS:
            for image_index, originals, counts, packets in results:
                c = dict(counts[(v, s)])
                for packet in packets[(v, s)]:
                    f = evaluate_packet(packet, database, image_index)
                    c["nearest_eligible"] += len(f["correct"]); c["nearest_correct"] += int(f["correct"].sum())
                row = {"variant": v, "setting": s, "image": names[image_index], "image_index": image_index, "repeats": repeats,
                       "original_locations": originals[v].counts["after_edges"], "original_oriented": originals[v].counts["oriented"], **c}
                row["location_pct"] = _pct(c["location_matched"], c["location_eligible"])
                for rate, (num, den) in RATES.items():
                    row[f"{rate}_pct"] = _pct(c[num], c[den])
                rows.append(row)
    summary = []
    for v in VARIANTS:
        for s in SETTINGS:
            g = [r for r in rows if r["variant"] == v and r["setting"] == s]
            entry = {"variant": v, "label": VARIANTS[v][0], "setting": s, "images": len(g),
                     "oriented_per_image": float(np.mean([r["original_oriented"] for r in g]))}
            for rate in ("location",) + tuple(RATES):
                per = [r[f"{rate}_pct"] for r in g if not np.isnan(r[f"{rate}_pct"])]
                entry[f"{rate}_mean_pct"] = float(np.mean(per)) if per else float("nan")
                entry[f"{rate}_std_pct"] = float(np.std(per)) if per else float("nan")
            summary.append(entry)
    data = os.path.join(results_dir, "data", "histogram_smoothing")
    ex.write_csv(os.path.join(data, "per_image.csv"), rows)
    ex.write_csv(os.path.join(data, "summary.csv"), summary)
    plot(results_dir, summary, len(images), repeats)
    return summary


def plot(results_dir: str, summary: list, n_images: int, repeats: int):
    '''Grouped bars: agreement (all orientations) and nearest descriptor, one group per setting.'''
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = outputs(results_dir)[2]
    if os.path.exists(path):
        raise FileExistsError(f"Refusing to overwrite {path}.")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    width, pos = 0.8 / len(VARIANTS), np.arange(len(SETTINGS))
    for ax, rate, name in zip(axes, ("cond_all", "nearest"), ("Orientation agrees (all orientations)", "Nearest descriptor in database")):
        for k, (v, (label, colour)) in enumerate(VARIANTS.items()):
            values = [next(e for e in summary if e["variant"] == v and e["setting"] == s)[f"{rate}_mean_pct"] for s in SETTINGS]
            bars = ax.bar(pos + (k - (len(VARIANTS) - 1) / 2) * width, values, width, color=colour, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
        ax.set_xticks(pos, list(SETTINGS.values()))
        ax.set_ylim(0, 100)
        ax.set_title(name, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Repeatability (%)")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.0, -0.08), ncol=3)
    fig.suptitle(f"Orientation histogram smoothing (not in Lowe 2004); {n_images} images, {repeats} transform{'s' if repeats != 1 else ''} per image",
                 fontsize=11)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Orientation histogram smoothing (not in Lowe 2004).")
    parser.add_argument("--results-dir", default="results", help="existing outputs are never overwritten")
    parser.add_argument("--images", type=int, default=None, help="use only the first N images")
    parser.add_argument("--repeats", type=int, default=config.EVAL_REPEATS)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    ex.worker_init()
    clashes = [p for p in outputs(args.results_dir) if os.path.exists(p)]
    if clashes:
        raise SystemExit("Refusing to overwrite existing outputs:\n  " + "\n  ".join(clashes))
    n = len(Dataloader(config.DATABASE_MAIN).all_items())
    images = list(range(n if args.images is None else min(args.images, n)))
    start = time.perf_counter()
    summary = run(args.results_dir, images, args.repeats, args.workers)
    for e in summary:
        print(f"{e['variant']:<8} {e['setting']:<8} highest {e['cond_highest_mean_pct']:.1f}  all {e['cond_all_mean_pct']:.1f}  "
              f"loc+ori {e['orientation_mean_pct']:.1f}  nearest {e['nearest_mean_pct']:.1f}  "
              f"errors>15 {e['errors_over_15_mean_pct']:.1f}", flush=True)
    print(f"histogram_smoothing: done in {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
