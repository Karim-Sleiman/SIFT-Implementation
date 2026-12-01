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
from evaluation.repeatability import repeatability, total, COUNT_FIELDS

EXPERIMENTS = {
    # name: (config key varied, values, transform field varied, fixed extra overrides)
    "fig3": ("SCALE_SAMPLES", list(range(1, 9)), None, {}),
    "fig3_fixed": ("SCALE_SAMPLES", list(range(1, 9)), None, {"CONTRAST_SCALE_WITH_S": False}),
    "fig4": ("BASE_SIGMA", [round(1.0 + 0.1 * i, 1) for i in range(11)], None, {}),
    "doubling": ("DOUBLING_FLAG", [True, False], None, {}),
    "fig6": (None, [round(0.01 * i, 2) for i in range(11)], "noise", {}),
    "fig9": (None, [0, 10, 20, 30, 40, 50], "tilt_deg", {}),
}


def _cache_path(results_dir: str, overrides: dict, image_name: str) -> str:
    key = "default" if not overrides else "_".join(f"{k}={v}" for k, v in sorted(overrides.items()))
    return os.path.join(results_dir, "cache", key, os.path.splitext(image_name)[0] + ".npz")


def original_result(results_dir: str, extractor: Extractor, image: np.ndarray, image_name: str) -> ExtractionResult:
    '''
    Original-image extraction, cached on disk per setting (written only if absent).
    '''
    path = _cache_path(results_dir, extractor.overrides, image_name)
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


def run_image(results_dir: str, experiment: str, image_index: int, repeats: int):
    '''
    (one row per setting value, per-octave rows) for one image.
    '''
    key, values, field, extra = EXPERIMENTS[experiment]
    loader = Dataloader(config.DATABASE_MAIN)
    name = loader.all_items()[image_index]
    image = loader.get_item(image_index)
    rows, octave_rows = [], []
    for value in values:
        overrides = dict(extra)
        if key:
            overrides[key] = value
        extractor = Extractor(overrides)
        original = original_result(results_dir, extractor, image, name)
        row = {"experiment": experiment, "value": value, "image": name, "image_index": image_index, "repeats": repeats,
               **{f: 0 for f in COUNT_FIELDS},
               "original_candidates": original.counts["candidates"], "original_after_contrast": original.counts["after_contrast"],
               "original_after_edges": original.counts["after_edges"], "original_oriented": original.counts["oriented"],
               "transformed_after_edges": 0, "skipped_repeats": 0,
               "time_original": round(original.times["total"], 3), "time_transformed": 0.0}
        by_octave = {}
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
            per_octave = repeatability(original.arrays["after_edges"], original.arrays["oriented"],
                                       t.arrays["after_edges"], t.arrays["oriented"], M, mask, config.EVAL_ELIGIBLE_RADIUS)
            for octave, counts in per_octave.items():
                entry = by_octave.setdefault(octave, {f: 0 for f in COUNT_FIELDS})
                for f in COUNT_FIELDS:
                    entry[f] += counts[f]
            for f, v in total(per_octave).items():
                row[f] += v
            row["transformed_after_edges"] += t.counts["after_edges"]
            row["time_transformed"] += round(t.times["total"], 3)
        rows.append(row)
        for octave in sorted(by_octave):
            octave_rows.append({"experiment": experiment, "value": value, "image": name, "image_index": image_index,
                                "octave": octave, **by_octave[octave]})
    return rows, octave_rows


RATES = {  # name: (numerator, denominator)
    "location": ("location_matched", "location_eligible"),
    "orientation": ("orientation_matched", "orientation_eligible"),
    "cond_highest": ("cond_highest_agree", "cond_locations"),
    "cond_all": ("cond_all_agree", "cond_copies"),
}


def _sort_key(v):
    return (isinstance(v, bool), v)


def summarize(rows: list) -> list:
    '''
    Per setting: mean of per-image percentages, pooled percentages and mean keypoint counts.
    '''
    summary = []
    for value in sorted({r["value"] for r in rows}, key=_sort_key):
        group = [r for r in rows if r["value"] == value]
        entry = {"value": value, "images": len(group)}
        for rate, (num, den) in RATES.items():
            per_image = [100 * r[num] / r[den] for r in group if r[den] > 0]
            matched, eligible = sum(r[num] for r in group), sum(r[den] for r in group)
            entry[f"{rate}_mean_pct"] = float(np.mean(per_image)) if per_image else float("nan")
            entry[f"{rate}_std_pct"] = float(np.std(per_image)) if per_image else float("nan")
            entry[f"{rate}_pooled_pct"] = 100 * matched / eligible if eligible else float("nan")
            entry[f"{rate}_denominator"] = eligible
        for count in ("original_candidates", "original_after_contrast", "original_after_edges", "original_oriented"):
            entry[f"mean_{count}"] = float(np.mean([r[count] for r in group]))
        entry["mean_time_original"] = float(np.mean([r["time_original"] for r in group]))
        entry["skipped_repeats"] = sum(r["skipped_repeats"] for r in group)
        summary.append(entry)
    return summary


def summarize_octaves(octave_rows: list) -> list:
    '''
    Pooled rates per (setting, octave of the transformed keypoint).
    '''
    out = []
    keys = sorted({(r["value"], r["octave"]) for r in octave_rows}, key=lambda k: (_sort_key(k[0]), k[1]))
    for value, octave in keys:
        group = [r for r in octave_rows if r["value"] == value and r["octave"] == octave]
        entry = {"value": value, "octave": octave}
        for rate, (num, den) in RATES.items():
            n, d = sum(r[num] for r in group), sum(r[den] for r in group)
            entry[f"{rate}_pooled_pct"] = 100 * n / d if d else float("nan")
            entry[f"{rate}_denominator"] = d
        out.append(entry)
    return out


def write_csv(path: str, rows: list):
    '''
    Writes a CSV; refuses to replace an existing file.
    '''
    if os.path.exists(path):
        raise FileExistsError(f"Refusing to overwrite {path}.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def outputs(results_dir: str, experiment: str) -> list:
    data = os.path.join(results_dir, "data")
    if experiment == "fig5":
        return [os.path.join(data, "fig5_result.npz"), os.path.join(data, "fig5_counts.csv"),
                os.path.join(results_dir, "figures", "fig5.png")]
    return [os.path.join(data, f"{experiment}_{part}.csv") for part in ("rows", "summary", "octave_rows", "octave_summary")]


def run_experiment(results_dir: str, experiment: str, images: list, repeats: int, workers: int):
    '''
    Runs one experiment over the images in parallel and writes its CSVs.
    '''
    start = time.perf_counter()
    rows, octave_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_image, results_dir, experiment, i, repeats) for i in images]
        for n, future in enumerate(as_completed(futures), 1):
            r, o = future.result()
            rows.extend(r); octave_rows.extend(o)
            print(f"  {experiment}: {n}/{len(images)} images done ({time.perf_counter() - start:.0f} s)", flush=True)
    rows.sort(key=lambda r: (str(r["value"]), r["image_index"]))
    octave_rows.sort(key=lambda r: (str(r["value"]), r["image_index"], r["octave"]))
    rows_path, summary_path, octave_rows_path, octave_summary_path = outputs(results_dir, experiment)
    write_csv(rows_path, rows)
    write_csv(summary_path, summarize(rows))
    write_csv(octave_rows_path, octave_rows)
    write_csv(octave_summary_path, summarize_octaves(octave_rows))


def run_figure5(results_dir: str, image_index: int):
    '''
    Extracts one image with display orientations for the four Figure 5 panels.
    '''
    loader = Dataloader(config.DATABASE_MAIN)
    result = Extractor().extract(loader.get_item(image_index), describe=False, contrast_orientations=True)
    result.save(os.path.join(results_dir, "data", "fig5_result.npz"))
    return result


def main():
    parser = argparse.ArgumentParser(description="Phase A repeatability experiments.")
    parser.add_argument("--results-dir", required=True, help="output folder; existing outputs are never overwritten")
    parser.add_argument("--experiments", nargs="+", default=["fig5"] + list(EXPERIMENTS), choices=["fig5"] + list(EXPERIMENTS))
    parser.add_argument("--images", type=int, default=None, help="use only the first N images")
    parser.add_argument("--repeats", type=int, default=config.EVAL_REPEATS)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--fig5-image", type=int, default=8)
    args = parser.parse_args()

    # Check every output before computing anything.
    clashes = [p for e in args.experiments for p in outputs(args.results_dir, e) if os.path.exists(p)]
    if clashes:
        raise SystemExit("Refusing to overwrite existing outputs:\n  " + "\n  ".join(clashes))

    n_images = len(Dataloader(config.DATABASE_MAIN).all_items())
    images = list(range(n_images if args.images is None else min(args.images, n_images)))
    from visualization import plots
    for experiment in args.experiments:
        print(f"{experiment}: {len(images)} images x {args.repeats} transforms, {args.workers} workers", flush=True)
        if experiment == "fig5":
            plots.plot_figure5(args.results_dir, run_figure5(args.results_dir, args.fig5_image),
                               Dataloader(config.DATABASE_MAIN).get_item(args.fig5_image))
            continue
        run_experiment(args.results_dir, experiment, images, args.repeats, args.workers)
        plots.plot_experiment(args.results_dir, experiment, n_images=len(images), repeats=args.repeats)
    plots.plot_extras(args.results_dir, n_images=len(images), repeats=args.repeats)


if __name__ == "__main__":
    main()
