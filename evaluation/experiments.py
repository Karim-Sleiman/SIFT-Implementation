'''
Repeatability and nearest-descriptor experiments (Figures 3, 4, 6, 9, the doubling claim, and the scikit-image baseline).
Run every figure: python -m evaluation.experiments --results-dir <new folder>   (see --help and the README)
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
from evaluation.matching_eval import build_database, query_packet, evaluate_packet
from evaluation.baseline import SkimageExtractor, SKIMAGE_DEFAULT_C_DOG

NOISE_VALUES = [round(0.01 * i, 2) for i in range(11)]
TILT_VALUES = [0, 10, 20, 30, 40, 50]
EXPERIMENTS = {
    # name: config key varied, its values, transform field varied, fixed overrides, extractor
    "fig3": dict(key="SCALE_SAMPLES", values=list(range(1, 9))),
    "fig3_fixed": dict(key="SCALE_SAMPLES", values=list(range(1, 9)), extra={"CONTRAST_SCALE_WITH_S": False}),
    "fig4": dict(key="BASE_SIGMA", values=[round(1.0 + 0.1 * i, 1) for i in range(11)]),
    "doubling": dict(key="DOUBLING_FLAG", values=[True, False]),
    "fig6": dict(field="noise", values=NOISE_VALUES),
    "fig9": dict(field="tilt_deg", values=TILT_VALUES),
    "fig6_skimage": dict(field="noise", values=NOISE_VALUES, extractor=("skimage", 0.03)),
    "fig6_skimage_default": dict(field="noise", values=NOISE_VALUES, extractor=("skimage", SKIMAGE_DEFAULT_C_DOG)),
    "fig9_skimage": dict(field="tilt_deg", values=TILT_VALUES, extractor=("skimage", 0.03)),
    "fig9_skimage_default": dict(field="tilt_deg", values=TILT_VALUES, extractor=("skimage", SKIMAGE_DEFAULT_C_DOG)),
}
OTHER_FIGURES = ["fig5", "fig8", "fig10_11", "baseline", "demo"]
ALL = ["fig5", "fig3", "fig3_fixed", "fig4", "doubling", "fig6", "fig9", "fig6_skimage", "fig6_skimage_default",
       "fig9_skimage", "fig9_skimage_default", "fig8", "fig10_11", "baseline", "demo", "comparison", "histogram_smoothing",
       "pipeline", "all_images", "speed", "bootstrap"]
REPORT_EXTRAS = ["histogram_smoothing", "pipeline", "all_images", "speed", "bootstrap"]  # bootstrap reads the CSVs written above


def worker_init():
    '''
    Experiments skip the per-stage self-checks (they are covered by the tests).
    '''
    config.VERIFY_CHECKS = False


def make_extractor(spec: dict, value):
    '''
    The extractor for one setting of an experiment.
    '''
    kind = spec.get("extractor", ("ours",))
    if kind[0] == "skimage":
        return SkimageExtractor(kind[1])
    overrides = dict(spec.get("extra", {}))
    if spec.get("key"):
        overrides[spec["key"]] = value
    return Extractor(overrides)


def _cache_path(results_dir: str, extractor, image_name: str) -> str:
    key = getattr(extractor, "cache_key", None)
    if key is None:
        key = "default" if not extractor.overrides else "_".join(f"{k}={v}" for k, v in sorted(extractor.overrides.items()))
    return os.path.join(results_dir, "cache", key, os.path.splitext(image_name)[0] + ".npz")


def original_result(results_dir: str, extractor, image: np.ndarray, image_name: str) -> ExtractionResult:
    '''
    Original-image extraction with descriptors, cached on disk per setting (written only if absent).
    '''
    path = _cache_path(results_dir, extractor, image_name)
    if os.path.exists(path):
        return ExtractionResult.load(path)
    result = extractor.extract(image, describe=True)
    result.save(path)
    return result


def transform_parameters(image_index: int, repeat: int) -> dict:
    '''
    Fixed transform for (image, repeat): every setting sees exactly the same one.
    '''
    return sample_parameters(np.random.default_rng([config.EVAL_SEED, image_index, repeat]), noise=config.EVAL_NOISE)


def cache_original(results_dir: str, experiment: str, value, image_index: int):
    '''
    Extracts and caches one original (run once per distinct setting before the transform tasks).
    '''
    loader = Dataloader(config.DATABASE_MAIN)
    original_result(results_dir, make_extractor(EXPERIMENTS[experiment], value), loader.get_item(image_index),
                    loader.all_items()[image_index])


def run_task(results_dir: str, experiment: str, value, image_index: int, repeats: int, describe: bool):
    '''
    (row, per-octave rows, query packets) for one setting value and one image.
    '''
    spec = EXPERIMENTS[experiment]
    loader = Dataloader(config.DATABASE_MAIN)
    name = loader.all_items()[image_index]
    image = loader.get_item(image_index)
    extractor = make_extractor(spec, value)
    original = original_result(results_dir, extractor, image, name)
    row = {"experiment": experiment, "value": value, "image": name, "image_index": image_index, "repeats": repeats,
           **{f: 0 for f in COUNT_FIELDS}, "nearest_eligible": 0, "nearest_correct": 0,
           "original_candidates": original.counts["candidates"], "original_after_contrast": original.counts["after_contrast"],
           "original_after_edges": original.counts["after_edges"], "original_oriented": original.counts["oriented"],
           "transformed_after_edges": 0, "skipped_repeats": 0,
           "time_original": round(original.times["total"], 3), "time_transformed": 0.0}
    by_octave, packets = {}, []
    for r in range(repeats):
        params = transform_parameters(image_index, r)
        if spec.get("field"):
            params[spec["field"]] = value
        M, _ = affine_matrix(params, image.shape)
        transformed, mask = apply(image, params)
        try:
            t = extractor.extract(transformed, describe=describe)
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
        if describe:
            packets.append(query_packet(t, mask, M))
    octave_rows = [{"experiment": experiment, "value": value, "image": name, "image_index": image_index, "octave": o, **by_octave[o]}
                   for o in sorted(by_octave)]
    return row, octave_rows, packets


RATES = {  # name: (numerator, denominator)
    "location": ("location_matched", "location_eligible"),
    "orientation": ("orientation_matched", "orientation_eligible"),
    "cond_highest": ("cond_highest_agree", "cond_locations"),
    "cond_all": ("cond_all_agree", "cond_copies"),
    "nearest": ("nearest_correct", "nearest_eligible"),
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
        done = [r["repeats"] - r["skipped_repeats"] for r in group]
        entry["mean_nearest_correct_per_transform"] = float(np.mean([r["nearest_correct"] / d for r, d in zip(group, done) if d > 0]))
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
        for rate, (num, den) in list(RATES.items())[:4]:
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
    if experiment == "comparison":
        from evaluation import comparison
        return comparison.outputs(results_dir)
    if experiment in REPORT_EXTRAS:
        return _extra_module(experiment).outputs(results_dir)
    if experiment in OTHER_FIGURES:
        from evaluation import phase_b
        return phase_b.outputs(results_dir, experiment)
    return [os.path.join(data, f"{experiment}_{part}.csv") for part in ("rows", "summary", "octave_rows", "octave_summary")]


def _extra_module(experiment: str):
    import importlib
    return importlib.import_module({"histogram_smoothing": "evaluation.histogram_smoothing", "pipeline": "visualization.pipeline_steps",
                                    "all_images": "visualization.all_images", "speed": "evaluation.speed",
                                    "bootstrap": "evaluation.bootstrap"}[experiment])


def run_extra(experiment: str, results_dir: str, images: list, repeats: int, workers: int):
    '''The report extras; speed runs in its own process so its one-thread settings apply before NumPy loads.'''
    if experiment == "speed":
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "evaluation.speed", "--results-dir", results_dir], check=True)
    elif experiment == "histogram_smoothing":
        _extra_module(experiment).run(results_dir, images, repeats, workers)
    elif experiment == "bootstrap":
        _extra_module(experiment).run(results_dir, [results_dir])
    else:
        _extra_module(experiment).run(results_dir)


def load_originals(results_dir: str, extractor, images: list) -> list:
    '''
    Cached original extractions (with descriptors) of the given images for one setting.
    '''
    names = Dataloader(config.DATABASE_MAIN).all_items()
    return [ExtractionResult.load(_cache_path(results_dir, extractor, names[i])) for i in images]


def run_experiment(results_dir: str, experiment: str, images: list, repeats: int, workers: int, describe: bool = True):
    '''
    Runs one experiment over the images in parallel, scores nearest descriptors per setting, and writes its CSVs.
    '''
    spec = EXPERIMENTS[experiment]
    start = time.perf_counter()
    results = []
    tasks = [(value, i) for value in spec["values"] for i in images]
    names = Dataloader(config.DATABASE_MAIN).all_items()
    distinct = {}  # one original extraction per (setting, image), shared by values that only change the transform
    for v, i in tasks:
        distinct.setdefault(_cache_path(results_dir, make_extractor(spec, v), names[i]), (v, i))
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        list(pool.map(cache_original, *zip(*[(results_dir, experiment, v, i) for v, i in distinct.values()])))
        futures = [pool.submit(run_task, results_dir, experiment, v, i, repeats, describe) for v, i in tasks]
        for n, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if n % len(images) == 0 or n == len(tasks):
                print(f"  {experiment}: {n}/{len(tasks)} (setting, image) tasks done ({time.perf_counter() - start:.0f} s)", flush=True)

    if describe:  # nearest descriptor in a database of every original at the same setting
        for value in spec["values"]:
            group = [res for res in results if res[0]["value"] == value]
            database = build_database(load_originals(results_dir, make_extractor(spec, value), images), images)
            for row, _, packets in group:
                for packet in packets:
                    found = evaluate_packet(packet, database, row["image_index"])
                    row["nearest_eligible"] += len(found["correct"])
                    row["nearest_correct"] += int(found["correct"].sum())
        print(f"  {experiment}: nearest-descriptor scoring done ({time.perf_counter() - start:.0f} s)", flush=True)

    rows = sorted((res[0] for res in results), key=lambda r: (str(r["value"]), r["image_index"]))
    octave_rows = sorted((o for res in results for o in res[1]), key=lambda r: (str(r["value"]), r["image_index"], r["octave"]))
    rows_path, summary_path, octave_rows_path, octave_summary_path = outputs(results_dir, experiment)
    write_csv(rows_path, rows)
    write_csv(summary_path, summarize(rows))
    write_csv(octave_rows_path, octave_rows)
    write_csv(octave_summary_path, summarize_octaves(octave_rows))
    return time.perf_counter() - start


def run_figure5(results_dir: str, image_index: int):
    '''
    Extracts one image with display orientations for the four Figure 5 panels.
    '''
    loader = Dataloader(config.DATABASE_MAIN)
    result = Extractor().extract(loader.get_item(image_index), describe=False, contrast_orientations=True)
    result.save(os.path.join(results_dir, "data", "fig5_result.npz"))
    return result


def _log_time(results_dir: str, experiment: str, seconds: float, images: int, repeats: int, workers: int):
    path = os.path.join(results_dir, "data", "runtimes.csv")
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["experiment", "seconds", "images", "repeats", "workers"])
        w.writerow([experiment, round(seconds), images, repeats, workers])


def main():
    parser = argparse.ArgumentParser(description="Repeatability and matching experiments (Lowe 2004, Phase A and B).")
    parser.add_argument("--results-dir", required=True, help="output folder; existing outputs are never overwritten")
    parser.add_argument("--experiments", nargs="+", default=ALL, choices=ALL, help="default: all of them")
    parser.add_argument("--images", type=int, default=None, help="use only the first N images")
    parser.add_argument("--repeats", type=int, default=config.EVAL_REPEATS)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--fig5-image", type=int, default=8)
    parser.add_argument("--demo-image", type=int, default=8, help="index of the demo image (8 = kodim01)")
    parser.add_argument("--no-describe", action="store_true", help="Phase A only: skip descriptors and the nearest-descriptor curve")
    args = parser.parse_args()
    worker_init()

    # Check every output before computing anything.
    clashes = [p for e in args.experiments for p in outputs(args.results_dir, e) if os.path.exists(p)]
    if clashes:
        raise SystemExit("Refusing to overwrite existing outputs:\n  " + "\n  ".join(clashes))

    n_images = len(Dataloader(config.DATABASE_MAIN).all_items())
    images = list(range(n_images if args.images is None else min(args.images, n_images)))
    from visualization import plots
    from evaluation import phase_b
    for experiment in args.experiments:
        print(f"{experiment}: {len(images)} images x {args.repeats} transforms, {args.workers} workers", flush=True)
        start = time.perf_counter()
        if experiment == "fig5":
            plots.plot_figure5(args.results_dir, run_figure5(args.results_dir, args.fig5_image),
                               Dataloader(config.DATABASE_MAIN).get_item(args.fig5_image))
        elif experiment == "comparison":
            from evaluation import comparison
            comparison.run(args.results_dir, images, args.repeats, args.workers)
        elif experiment in REPORT_EXTRAS:
            run_extra(experiment, args.results_dir, images, args.repeats, args.workers)
        elif experiment in EXPERIMENTS:
            run_experiment(args.results_dir, experiment, images, args.repeats, args.workers, not args.no_describe)
            plots.plot_experiment(args.results_dir, experiment, n_images=len(images), repeats=args.repeats)
        else:
            phase_b.run(args.results_dir, experiment, images, args.repeats, args.workers, demo_image=args.demo_image)
        _log_time(args.results_dir, experiment, time.perf_counter() - start, len(images), args.repeats, args.workers)
        print(f"{experiment}: done in {time.perf_counter() - start:.0f} s", flush=True)
    plots.plot_extras(args.results_dir, n_images=len(images), repeats=args.repeats)


if __name__ == "__main__":
    main()
