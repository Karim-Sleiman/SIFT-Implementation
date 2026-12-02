'''
Three-way comparison (ours, scikit-image, OpenCV) in one run: same images, transforms and seeds for every method.
Outputs: <results>/data/comparison/, <results>/figures/comparison/, <results>/comparison_summary.md.
'''
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config.config as config
from data.data import Dataloader
from processing.extractor import Extractor, ExtractionResult
from evaluation import experiments as ex
from evaluation.transforms import affine_matrix, apply
from evaluation.repeatability import repeatability, total
from evaluation.matching_eval import build_database, query_packet, evaluate_packet
from evaluation.baseline import SkimageExtractor, OpenCVExtractor, SKIMAGE_DEFAULT_C_DOG

METHODS = {  # in this order everywhere: name -> (label, colour)
    "ours": ("Ours", "#1f77b4"),
    "skimage_0.03": ("scikit-image, c_dog 0.03", "#ff7f0e"),
    "skimage_default": ("scikit-image, default c_dog 0.0133", "#8c564b"),
    "opencv_0.09": ("OpenCV, contrastThreshold 0.09 (= 0.03)", "#2ca02c"),
    "opencv_0.04": ("OpenCV, default contrastThreshold 0.04", "#9467bd"),
}
LIKE_FOR_LIKE = ["ours", "skimage_0.03", "opencv_0.09"]
SWEEPS = {"noise": ("noise", ex.NOISE_VALUES, "Image noise (%)"), "tilt": ("tilt_deg", ex.TILT_VALUES, "Viewpoint angle (degrees)")}
RATES = {"location": ("location_matched", "location_eligible", "Matching location and scale"),
         "orientation": ("orientation_matched", "orientation_eligible", "Matching location, scale, and orientation"),
         "cond_all": ("cond_all_agree", "cond_copies", "Orientation agrees (all orientations)"),
         "nearest": ("nearest_correct", "nearest_eligible", "Nearest descriptor in database")}
COUNTS = ("location_eligible", "location_matched", "orientation_eligible", "orientation_matched", "cond_copies", "cond_all_agree",
          "nearest_eligible", "nearest_correct")


def make(method: str):
    return {"ours": lambda: Extractor(), "skimage_0.03": lambda: SkimageExtractor(0.03),
            "skimage_default": lambda: SkimageExtractor(SKIMAGE_DEFAULT_C_DOG), "opencv_0.09": lambda: OpenCVExtractor(0.09),
            "opencv_0.04": lambda: OpenCVExtractor(0.04)}[method]()


def method_settings(method: str) -> str:
    e = make(method)
    if method == "ours":
        keys = ("BASE_SIGMA", "CAMERA_SIGMA", "SCALE_SAMPLES", "DOUBLING_FLAG", "CONTRAST_THRESHOLD", "CONTRAST_SCALE_WITH_S", "EDGE_RATIO",
                "ORIENTATION_BINS", "ORIENTATION_PEAK_RATIO", "DESCRIPTOR_WIDTH", "DESCRIPTOR_ORIENTATION_BINS", "DESCRIPTOR_CLIP")
        return json.dumps({k: getattr(config, k) for k in keys})
    if method.startswith("skimage"):
        return json.dumps({"extractor": "skimage.feature.SIFT", "upsampling": 2, "n_scales": 3, "sigma_min": 1.6, "sigma_in": 0.5,
                           "c_dog": e.c_dog, "c_edge": 10, "angle": "pi/2 - theta", "position": "-0.25 px"})
    return json.dumps(e.settings())


def versions() -> dict:
    import scipy, skimage, matplotlib, cv2
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_image": skimage.__version__, "opencv": cv2.__version__, "matplotlib": matplotlib.__version__}


def _cache(results_dir: str, method: str, name: str) -> str:
    return os.path.join(results_dir, "cache", "comparison", method, os.path.splitext(name)[0] + ".npz")


def cache_original(results_dir: str, method: str, image_index: int):
    config.VERIFY_CHECKS = False
    loader = Dataloader(config.DATABASE_MAIN)
    path = _cache(results_dir, method, loader.all_items()[image_index])
    if not os.path.exists(path):
        make(method).extract(loader.get_item(image_index), describe=True).save(path)


_DB = {}
def _database(results_dir: str, method: str, images: list):
    if method not in _DB:
        _DB.clear()
        names = Dataloader(config.DATABASE_MAIN).all_items()
        _DB[method] = build_database([ExtractionResult.load(_cache(results_dir, method, names[i])) for i in images], images)
    return _DB[method]


def run_task(results_dir: str, method: str, image_index: int, images: list, repeats: int) -> list:
    '''
    Every noise and tilt setting for one method and one image: repeatability counts and nearest descriptor in its own database.
    '''
    config.VERIFY_CHECKS = False
    loader = Dataloader(config.DATABASE_MAIN)
    name = loader.all_items()[image_index]
    image = loader.get_item(image_index)
    extractor = make(method)
    original = ExtractionResult.load(_cache(results_dir, method, name))
    database = _database(results_dir, method, images)
    done = {}  # the 1% noise and 0 degree transforms are the same; extract them once
    rows = []
    for sweep, (field, values, _) in SWEEPS.items():
        for value in values:
            row = {"method": method, "sweep": sweep, "value": value, "image": name, "image_index": image_index, "repeats": repeats,
                   "original_locations": original.counts["after_edges"], "original_oriented": original.counts["oriented"],
                   **{c: 0 for c in COUNTS}, "skipped_repeats": 0}
            for r in range(repeats):
                params = ex.transform_parameters(image_index, r)
                params[field] = value
                key = (r, params["noise"], params["tilt_deg"])
                if key not in done:
                    M, _ = affine_matrix(params, image.shape)
                    timg, mask = apply(image, params)
                    try:
                        t = extractor.extract(timg, describe=True)
                    except ValueError:
                        done[key] = None
                    else:
                        c = total(repeatability(original.arrays["after_edges"], original.arrays["oriented"], t.arrays["after_edges"],
                                                t.arrays["oriented"], M, mask, config.EVAL_ELIGIBLE_RADIUS))
                        f = evaluate_packet(query_packet(t, mask, M), database, image_index)
                        c["nearest_eligible"], c["nearest_correct"] = len(f["correct"]), int(f["correct"].sum())
                        done[key] = c
                if done[key] is None:
                    row["skipped_repeats"] += 1
                    continue
                for c in COUNTS:
                    row[c] += done[key][c]
            rows.append(row)
    return rows


def _pct(num, den):
    return 100 * num / den if den else float("nan")


def summarize(rows: list, keys: tuple) -> list:
    out = []
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    for key, g in groups.items():
        entry = dict(zip(keys, key))
        entry["label"] = METHODS[entry["method"]][0]
        entry["images"] = len(g)
        entry["locations_per_image"] = float(np.mean([r["original_locations"] for r in g]))
        entry["oriented_per_image"] = float(np.mean([r["original_oriented"] for r in g]))
        for rate, (num, den, _) in RATES.items():
            per = [_pct(r[num], r[den]) for r in g if r[den]]
            entry[f"{rate}_mean_pct"] = float(np.mean(per)) if per else float("nan")
            entry[f"{rate}_std_pct"] = float(np.std(per)) if per else float("nan")
            entry[f"{rate}_pooled_pct"] = _pct(sum(r[num] for r in g), sum(r[den] for r in g))
        if "seconds" in g[0]:
            entry["seconds_per_image"] = float(np.mean([r["seconds"] for r in g]))
            entry["seconds_per_image_median"] = float(np.median([r["seconds"] for r in g]))
        out.append(entry)
    order = list(METHODS)
    return sorted(out, key=lambda e: (order.index(e["method"]),) + tuple(ex._sort_key(e[k]) for k in keys[1:]))


def position_offset(results_dir: str, method: str, images: list) -> dict:
    '''
    Median offset of a method's locations from ours on the same originals (nearest pair within sigma, scale ratio within 1.1).
    '''
    from scipy.spatial import cKDTree
    names = Dataloader(config.DATABASE_MAIN).all_items()
    dx, dy = [], []
    for i in images:
        a = ExtractionResult.load(_cache(results_dir, method, names[i])).arrays["after_edges"]
        b = ExtractionResult.load(_cache(results_dir, "ours", names[i])).arrays["after_edges"]
        if not len(a["x"]) or not len(b["x"]):
            continue
        tree = cKDTree(np.column_stack([b["x"], b["y"]]))
        for x, y, s in zip(a["x"], a["y"], a["sigma"]):
            near = np.array(tree.query_ball_point([x, y], r=s), dtype=int)
            if not len(near):
                continue
            near = near[np.abs(np.log(b["sigma"][near] / s)) <= np.log(1.1)]
            if not len(near):
                continue
            j = near[np.argmin(np.hypot(b["x"][near] - x, b["y"][near] - y))]
            dx.append(x - b["x"][j]); dy.append(y - b["y"][j])
    dx, dy = np.array(dx), np.array(dy)
    return {"method": method, "pairs": len(dx), "median_dx": float(np.median(dx)), "median_dy": float(np.median(dy)),
            "median_distance": float(np.median(np.hypot(dx, dy)))}


def outputs(results_dir: str) -> list:
    data, figures = os.path.join(results_dir, "data", "comparison"), os.path.join(results_dir, "figures", "comparison")
    files = [os.path.join(data, f) for f in ("default_per_image.csv", "default_summary.csv", "noise_sweep.csv", "noise_sweep_summary.csv",
                                             "tilt_sweep.csv", "tilt_sweep_summary.csv", "position_offset.csv")]
    files += [os.path.join(figures, f) for f in ("comparison_table.png", "comparison_bars.png", "noise_like_for_like.png",
                                                 "tilt_like_for_like.png", "noise_all.png", "tilt_all.png", "keypoints_per_image.png")]
    return files + [os.path.join(results_dir, "comparison_summary.md")]


def _with_meta(rows: list, vers: dict, settings: dict) -> list:
    return [{**r, **{f"version_{k}": v for k, v in vers.items()}, "settings": settings[r["method"]]} for r in rows]


def run(results_dir: str, images: list, repeats: int, workers: int):
    start = time.perf_counter()
    methods = list(METHODS)
    with ProcessPoolExecutor(workers, initializer=ex.worker_init) as pool:
        tasks = [(m, i) for m in methods for i in images]
        list(pool.map(cache_original, [results_dir] * len(tasks), *zip(*tasks)))
        print(f"  comparison: originals extracted ({time.perf_counter() - start:.0f} s)", flush=True)
        futures = [pool.submit(run_task, results_dir, m, i, images, repeats) for m, i in tasks]
        rows = []
        for n, fut in enumerate(futures, 1):
            rows += fut.result()
            if n % len(images) == 0:
                print(f"  comparison: {methods[n // len(images) - 1]} done ({time.perf_counter() - start:.0f} s)", flush=True)

    # Single-process time per image, with descriptors (OpenCV limited to one thread).
    ex.worker_init()
    loader = Dataloader(config.DATABASE_MAIN)
    seconds = {}
    for m in methods:
        e = make(m)
        for i in images:
            image = loader.get_item(i)
            t = time.perf_counter(); e.extract(image, describe=True); seconds[(m, i)] = time.perf_counter() - t
    print(f"  comparison: timing done ({time.perf_counter() - start:.0f} s)", flush=True)

    vers = versions()
    settings = {m: method_settings(m) for m in methods}
    data = os.path.join(results_dir, "data", "comparison")
    default = [dict(r, seconds=seconds[(r["method"], r["image_index"])]) for r in rows
               if r["sweep"] == "noise" and r["value"] == config.EVAL_NOISE]
    for r in default:
        r["sweep"], r["value"] = "default", "noise 1%, tilt 0"
    order = {m: k for k, m in enumerate(methods)}
    default.sort(key=lambda r: (order[r["method"]], r["image_index"]))
    default_summary = summarize(default, ("method",))
    ex.write_csv(os.path.join(data, "default_per_image.csv"), _with_meta(default, vers, settings))
    ex.write_csv(os.path.join(data, "default_summary.csv"), _with_meta(default_summary, vers, settings))
    sweeps = {}
    for sweep in SWEEPS:
        part = sorted((r for r in rows if r["sweep"] == sweep), key=lambda r: (order[r["method"]], ex._sort_key(r["value"]), r["image_index"]))
        sweeps[sweep] = summarize(part, ("method", "value"))
        ex.write_csv(os.path.join(data, f"{sweep}_sweep.csv"), _with_meta(part, vers, settings))
        ex.write_csv(os.path.join(data, f"{sweep}_sweep_summary.csv"), _with_meta(sweeps[sweep], vers, settings))
    offsets = [position_offset(results_dir, m, images) for m in methods if m != "ours"]
    ex.write_csv(os.path.join(data, "position_offset.csv"), offsets)

    from visualization import comparison_plots
    comparison_plots.plot_all(results_dir, default_summary, sweeps, len(images), repeats)
    write_summary(results_dir, default_summary, offsets, vers, len(images), repeats)


def write_summary(results_dir: str, summary: list, offsets: list, vers: dict, n_images: int, repeats: int):
    path = os.path.join(results_dir, "comparison_summary.md")
    if os.path.exists(path):
        raise FileExistsError(f"Refusing to overwrite {path}.")
    lines = [f"# SIFT comparison: ours, scikit-image, OpenCV", "",
             f"Default setting (noise 1%, no tilt), {n_images} images x {repeats} transforms, the same images, transforms and seeds for every method. "
             "Rates are the mean over images of each image's percentage. Nearest descriptor uses each method's own database of the "
             f"{n_images} originals. Time is per image in one process, with descriptors (OpenCV limited to one thread).", "",
             "| Method | Locations per image | Location + scale | + orientation | Orientation agreement (all) | Nearest descriptor | Time per image |",
             "|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['label']} | {s['locations_per_image']:.0f} | {s['location_mean_pct']:.1f}% | {s['orientation_mean_pct']:.1f}% | "
                     f"{s['cond_all_mean_pct']:.1f}% | {s['nearest_mean_pct']:.1f}% | {s['seconds_per_image']:.2f} s |")
    lines += ["", "## OpenCV orientation conversion", "",
              "theta = radians(kp.angle), wrapped to [0, 2 pi). Found with the rot90 check (tests/test_opencv.py): it gives 100% orientation "
              "agreement in octave 0 at 90, 180 and 270 degrees; radians(360 - angle) gives about 10% at 90 and 270 degrees. "
              "OpenCV measures dy with y pointing up and then stores 360 - angle, so the two flips cancel.", "",
              "## Position offset from our keypoints", "",
              "Nearest pairs on the same original images (within sigma pixels, scale ratio within 1.1). Positive dx means to the right of ours.", "",
              "| Method | Pairs | Median dx | Median dy | Median distance |", "|---|---|---|---|---|"]
    for o in offsets:
        lines.append(f"| {METHODS[o['method']][0]} | {o['pairs']} | {o['median_dx']:+.3f} px | {o['median_dy']:+.3f} px | {o['median_distance']:.3f} px |")
    lines += ["", "scikit-image's positions are already shifted by -0.25 px in the adapter; OpenCV's are taken from kp.pt as they are.", "",
              "## Library versions", ""] + [f"- {k}: {v}" for k, v in vers.items()] + [""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
