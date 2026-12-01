'''
Phase A experiments (Figures 3, 4, 5, 6, 9 and the doubling claim). Run: python -m evaluation.experiments --help
'''
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import config.config as config
from data.data import Dataloader
from processing.extractor import Extractor, ExtractionResult
from evaluation.transforms import sample_parameters, affine_matrix, apply
from evaluation.repeatability import repeatability

EXPERIMENTS = {
    # name: (config key varied, values, transform field varied)
    "fig3": ("SCALE_SAMPLES", list(range(1, 9)), None),
    "fig4": ("BASE_SIGMA", [round(1.0 + 0.1 * i, 1) for i in range(11)], None),
    "doubling": ("DOUBLING_FLAG", [True, False], None),
    "fig6": (None, [round(0.01 * i, 2) for i in range(11)], "noise"),
    "fig9": (None, [0, 10, 20, 30, 40, 50], "tilt_deg"),
}


def _cache_path(overrides: dict, image_name: str) -> str:
    key = "default" if not overrides else "_".join(f"{k}={v}" for k, v in sorted(overrides.items()))
    return os.path.join(config.RESULTS_DIR, "cache", key, os.path.splitext(image_name)[0] + ".npz")


def original_result(extractor: Extractor, image: np.ndarray, image_name: str) -> ExtractionResult:
    '''
    Original-image extraction, cached on disk per setting.
    '''
    path = _cache_path(extractor.overrides, image_name)
    if os.path.exists(path):
        return ExtractionResult.load(path)
    result = extractor.extract(image, describe=False)
    result.save(path)
    return result


def transform_parameters(image_index: int, repeat: int) -> dict:
    '''
    Fixed transform for (image, repeat): every setting sees exactly the same one.
    '''
    return sample_parameters(np.random.default_rng([config.EVAL_SEED, image_index, repeat]), noise=config.EVAL_NOISE)


def run_image(experiment: str, image_index: int, repeats: int) -> list:
    '''
    One row per setting value for one image.
    '''
    key, values, field = EXPERIMENTS[experiment]
    loader = Dataloader(config.DATABASE_MAIN)
    name = loader.all_items()[image_index]
    image = loader.get_item(image_index)
    rows = []
    for value in values:
        overrides = {key: value} if key else {}
        extractor = Extractor(overrides)
        original = original_result(extractor, image, name)
        row = {"experiment": experiment, "value": value, "image": name, "image_index": image_index, "repeats": repeats,
               "location_eligible": 0, "location_matched": 0, "orientation_eligible": 0, "orientation_matched": 0,
               "original_candidates": original.counts["candidates"], "original_after_contrast": original.counts["after_contrast"],
               "original_after_edges": original.counts["after_edges"], "original_oriented": original.counts["oriented"],
               "transformed_after_edges": 0, "skipped_repeats": 0,
               "time_original": round(original.times["total"], 3), "time_transformed": 0.0}
        for r in range(repeats):
            params = transform_parameters(image_index, r)
            if field:
                params[field] = value
            M, _ = affine_matrix(params, image.shape)
            transformed, mask = apply(image, params)
            try:
                t = extractor.extract(transformed, describe=False)
            except ValueError:  # transformed image smaller than the minimum octave size
                row["skipped_repeats"] += 1
                continue
            rep = repeatability(original.arrays["after_edges"], original.arrays["oriented"],
                                t.arrays["after_edges"], t.arrays["oriented"], M, mask, config.EVAL_ELIGIBLE_RADIUS)
            for k, v in rep.items():
                row[k] += v
            row["transformed_after_edges"] += t.counts["after_edges"]
            row["time_transformed"] += round(t.times["total"], 3)
        rows.append(row)
    return rows


def summarize(rows: list) -> list:
    '''
    Per setting: mean of per-image percentages, pooled percentages and mean keypoint counts.
    '''
    summary = []
    for value in sorted({r["value"] for r in rows}, key=lambda v: (isinstance(v, bool), v)):
        group = [r for r in rows if r["value"] == value]
        entry = {"value": value, "images": len(group)}
        for curve in ("location", "orientation"):
            per_image = [100 * r[f"{curve}_matched"] / r[f"{curve}_eligible"] for r in group if r[f"{curve}_eligible"] > 0]
            matched, eligible = sum(r[f"{curve}_matched"] for r in group), sum(r[f"{curve}_eligible"] for r in group)
            entry[f"{curve}_mean_pct"] = float(np.mean(per_image)) if per_image else float("nan")
            entry[f"{curve}_std_pct"] = float(np.std(per_image)) if per_image else float("nan")
            entry[f"{curve}_pooled_pct"] = 100 * matched / eligible if eligible else float("nan")
            entry[f"{curve}_eligible"] = eligible
        for count in ("original_candidates", "original_after_contrast", "original_after_edges", "original_oriented"):
            entry[f"mean_{count}"] = float(np.mean([r[count] for r in group]))
        entry["mean_time_original"] = float(np.mean([r["time_original"] for r in group]))
        summary.append(entry)
    return summary


def write_csv(path: str, rows: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(experiment: str, images: list, repeats: int, workers: int) -> list:
    '''
    Runs one experiment over the images in parallel and writes the per-image and summary CSVs.
    '''
    start = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_image, experiment, i, repeats) for i in images]
        for n, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"  {experiment}: {n}/{len(images)} images done ({time.perf_counter() - start:.0f} s)", flush=True)
    rows.sort(key=lambda r: (str(r["value"]), r["image_index"]))
    data_dir = os.path.join(config.RESULTS_DIR, "data")
    write_csv(os.path.join(data_dir, f"{experiment}_rows.csv"), rows)
    write_csv(os.path.join(data_dir, f"{experiment}_summary.csv"), summarize(rows))
    return rows


def run_figure5(image_index: int):
    '''
    Extracts one image with display orientations for the four Figure 5 panels.
    '''
    loader = Dataloader(config.DATABASE_MAIN)
    result = Extractor().extract(loader.get_item(image_index), describe=False, contrast_orientations=True)
    result.save(os.path.join(config.RESULTS_DIR, "data", "fig5_result.npz"))
    return result


def main():
    parser = argparse.ArgumentParser(description="Phase A repeatability experiments.")
    parser.add_argument("--experiments", nargs="+", default=["fig5"] + list(EXPERIMENTS), choices=["fig5"] + list(EXPERIMENTS))
    parser.add_argument("--images", type=int, default=None, help="use only the first N images")
    parser.add_argument("--repeats", type=int, default=config.EVAL_REPEATS)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--fig5-image", type=int, default=8)
    args = parser.parse_args()

    n_images = len(Dataloader(config.DATABASE_MAIN).all_items())
    images = list(range(n_images if args.images is None else min(args.images, n_images)))
    from visualization import plots
    for experiment in args.experiments:
        print(f"{experiment}: {len(images)} images x {args.repeats} transforms, {args.workers} workers", flush=True)
        if experiment == "fig5":
            plots.plot_figure5(run_figure5(args.fig5_image), Dataloader(config.DATABASE_MAIN).get_item(args.fig5_image))
            continue
        run_experiment(experiment, images, args.repeats, args.workers)
        plots.plot_experiment(experiment, n_images=len(images), repeats=args.repeats)


if __name__ == "__main__":
    main()
