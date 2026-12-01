'''
Phase B figures that need more than one setting per extraction: Figure 8 (descriptor shape), Figures 10 and 11
(database size, BBF, distance ratio), the scikit-image baseline table, and the matching demo.
'''
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config.config as config
from data.data import Dataloader
from processing.extractor import Extractor, ExtractionResult
from evaluation.transforms import affine_matrix, apply
from evaluation.repeatability import repeatability, total
from evaluation.matching_eval import build_database, query_packet, evaluate_packet
from evaluation.baseline import SkimageExtractor, SKIMAGE_DEFAULT_C_DOG
from evaluation import experiments as ex
from matching.bbf import BBFMatcher

FIG8_WIDTHS = [1, 2, 3, 4, 5]
FIG8_BINS = [4, 8, 16]
FIG8_TRANSFORM = {"tilt_deg": 50, "noise": 0.04}  # section 6.2
FIG10_TRANSFORM = {"tilt_deg": 30, "noise": 0.02}  # section 7.1
FIG10_SIZES = 8  # database sizes on a log scale from about 1,000 to everything
RATIO_SWEEP = [round(0.5 + 0.05 * i, 2) for i in range(11)]


def outputs(results_dir: str, experiment: str) -> list:
    data, figures = os.path.join(results_dir, "data"), os.path.join(results_dir, "figures")
    return {
        "fig8": [os.path.join(data, "fig8_rows.csv"), os.path.join(data, "fig8_summary.csv"), os.path.join(figures, "fig8.png")],
        "fig10_11": [os.path.join(data, f) for f in ("fig11_keypoints.csv", "fig11_sweep.csv", "fig10_rows.csv", "fig10_summary.csv")]
                    + [os.path.join(figures, "fig10.png"), os.path.join(figures, "fig11.png")],
        "baseline": [os.path.join(data, "baseline_timing.csv"), os.path.join(data, "baseline_table.csv")],
        "demo": [os.path.join(figures, "demo.png"), os.path.join(data, "demo_matches.csv")],
    }[experiment]


def _transformed(image_index: int, repeat: int, image: np.ndarray, extra: dict):
    params = ex.transform_parameters(image_index, repeat)
    params.update(extra)
    M, _ = affine_matrix(params, image.shape)
    timg, mask = apply(image, params)
    return M, timg, mask


def _slim(result: ExtractionResult) -> ExtractionResult:
    '''
    Only what a database needs: described arrays, descriptors and the image shape.
    '''
    out = ExtractionResult()
    out.arrays = {"described": result.arrays["described"]}
    out.descriptors, out.image_shape = result.descriptors, result.image_shape
    return out


# Figure 8: descriptor width n and orientation bins r
def fig8_variants() -> list:
    return [{"DESCRIPTOR_WIDTH": n, "DESCRIPTOR_ORIENTATION_BINS": r} for r in FIG8_BINS for n in FIG8_WIDTHS]


def fig8_task(image_index: int, repeats: int):
    '''
    Stages 1-5 once per image, then all 15 descriptor shapes for the original and each transform.
    '''
    image = Dataloader(config.DATABASE_MAIN).get_item(image_index)
    variants = fig8_variants()
    originals = [_slim(r) for r in Extractor().extract_variants(image, variants)]
    packets = [[] for _ in variants]
    for rep in range(repeats):
        M, timg, mask = _transformed(image_index, rep, image, FIG8_TRANSFORM)
        try:
            results = Extractor().extract_variants(timg, variants)
        except ValueError:
            continue
        for k, r in enumerate(results):
            packets[k].append(query_packet(r, mask, M))
    return image_index, originals, packets


def run_fig8(results_dir: str, images: list, repeats: int, workers: int):
    variants = fig8_variants()
    with ProcessPoolExecutor(workers, initializer=ex.worker_init) as pool:
        done = list(pool.map(fig8_task, images, [repeats] * len(images)))
    rows = []
    for k, v in enumerate(variants):
        database = build_database([d[1][k] for d in done], [d[0] for d in done])
        for image_index, _, packets in done:
            correct = eligible = 0
            for p in packets[k]:
                found = evaluate_packet(p, database, image_index)
                correct += int(found["correct"].sum()); eligible += len(found["correct"])
            rows.append({"n": v["DESCRIPTOR_WIDTH"], "r": v["DESCRIPTOR_ORIENTATION_BINS"], "dimensions": v["DESCRIPTOR_WIDTH"] ** 2 * v["DESCRIPTOR_ORIENTATION_BINS"],
                         "image_index": image_index, "eligible": eligible, "correct": correct, "database_rows": len(database)})
    summary = []
    for v in variants:
        g = [r for r in rows if r["n"] == v["DESCRIPTOR_WIDTH"] and r["r"] == v["DESCRIPTOR_ORIENTATION_BINS"]]
        pct = [100 * r["correct"] / r["eligible"] for r in g if r["eligible"]]
        summary.append({"n": g[0]["n"], "r": g[0]["r"], "dimensions": g[0]["dimensions"], "nearest_mean_pct": float(np.mean(pct)),
                        "nearest_pooled_pct": 100 * sum(r["correct"] for r in g) / max(1, sum(r["eligible"] for r in g)),
                        "eligible": sum(r["eligible"] for r in g)})
    data = os.path.join(results_dir, "data")
    ex.write_csv(os.path.join(data, "fig8_rows.csv"), rows)
    ex.write_csv(os.path.join(data, "fig8_summary.csv"), summary)


# Figures 10 and 11: database size, BBF, distance ratio
def fig10_extract(results_dir: str, image_index: int, repeats: int):
    '''
    Original (cached) and transformed extractions: query packets plus location+scale+orientation counts.
    '''
    loader = Dataloader(config.DATABASE_MAIN)
    image = loader.get_item(image_index)
    extractor = Extractor()
    original = ex.original_result(results_dir, extractor, image, loader.all_items()[image_index])
    packets, counts = [], {"orientation_matched": 0, "orientation_eligible": 0}
    for rep in range(repeats):
        M, timg, mask = _transformed(image_index, rep, image, FIG10_TRANSFORM)
        try:
            t = extractor.extract(timg, describe=True)
        except ValueError:
            continue
        rep_counts = total(repeatability(original.arrays["after_edges"], original.arrays["oriented"], t.arrays["after_edges"],
                                         t.arrays["oriented"], M, mask, config.EVAL_ELIGIBLE_RADIUS))
        for k in counts:
            counts[k] += rep_counts[k]
        p = query_packet(t, mask, M); p["repeat"] = rep
        packets.append(p)
    return image_index, packets, counts


_FULL = {}
def _full_database(results_dir: str, images: list):
    key = (results_dir, tuple(images))
    if key not in _FULL:
        _FULL.clear()
        _FULL[key] = build_database(ex.load_originals(results_dir, Extractor(), images), images)
    return _FULL[key]


def database_sizes(total_rows: int) -> list:
    return sorted({int(round(v)) for v in np.logspace(np.log10(1000), np.log10(total_rows), FIG10_SIZES)})


def fig10_task(results_dir: str, images: list, image_index: int, packets: list):
    '''
    Per database size: own original plus a seeded random subset of the others; exact and BBF nearest descriptors.
    '''
    full = _full_database(results_dir, images)
    own = np.flatnonzero(full.image == image_index)
    others = np.flatnonzero(full.image != image_index)
    out = []
    for size in database_sizes(len(full)):
        if size >= len(full):
            rows = np.arange(len(full))
        else:
            rng = np.random.default_rng([config.EVAL_SEED, image_index, size])
            extra = rng.choice(others, max(0, size - len(own)), replace=False)
            rows = np.sort(np.concatenate([own, extra]))
        db = full.subset(rows)
        bbf = BBFMatcher(db, different_object=False)
        entry = {"image_index": image_index, "target_size": size, "database_rows": len(db), "eligible": 0, "exact_correct": 0,
                 "bbf_correct": 0, "bbf_lost": 0, "bbf_checked": 0, "exact_checked": 0, "exact_time": 0.0, "bbf_time": 0.0}
        for p in packets:
            t = time.perf_counter(); e = evaluate_packet(p, db, image_index, "exact"); entry["exact_time"] += time.perf_counter() - t
            t = time.perf_counter(); b = evaluate_packet(p, db, image_index, "bbf", bbf); entry["bbf_time"] += time.perf_counter() - t
            entry["eligible"] += len(e["correct"])
            entry["exact_correct"] += int(e["correct"].sum()); entry["bbf_correct"] += int(b["correct"].sum())
            entry["bbf_lost"] += int((e["correct"] & ~b["correct"]).sum())
            entry["exact_checked"] += int(e["checked"].sum()); entry["bbf_checked"] += int(b["checked"].sum())
        out.append(entry)
    return out


def run_fig10_11(results_dir: str, images: list, repeats: int, workers: int):
    with ProcessPoolExecutor(workers, initializer=ex.worker_init) as pool:
        extracted = list(pool.map(fig10_extract, [results_dir] * len(images), images, [repeats] * len(images)))
    data = os.path.join(results_dir, "data")

    # Figure 11: every eligible keypoint against the full database (exact).
    full = _full_database(results_dir, images)
    keypoints = []
    for image_index, packets, _ in extracted:
        for p in packets:
            found = evaluate_packet(p, full, image_index)
            for k in range(len(found["correct"])):
                keypoints.append({"image_index": image_index, "repeat": p["repeat"], "d1": float(found["d1"][k]), "d2": float(found["d2"][k]),
                                  "ratio": float(found["ratio"][k]), "correct": bool(found["correct"][k])})
    ex.write_csv(os.path.join(data, "fig11_keypoints.csv"), keypoints)
    ratio = np.array([k["ratio"] for k in keypoints]); correct = np.array([k["correct"] for k in keypoints])
    sweep = []
    for cut in RATIO_SWEEP:
        accepted = ratio <= cut  # nan (d2 = 0) counts as rejected
        sweep.append({"cutoff": cut, "correct_kept_pct": 100 * (accepted & correct).sum() / max(1, correct.sum()),
                      "correct_lost_pct": 100 * (~accepted & correct).sum() / max(1, correct.sum()),
                      "incorrect_removed_pct": 100 * (~accepted & ~correct).sum() / max(1, (~correct).sum()),
                      "accepted": int(accepted.sum()), "accepted_correct_pct": 100 * (accepted & correct).sum() / max(1, accepted.sum())})
    ex.write_csv(os.path.join(data, "fig11_sweep.csv"), sweep)

    # Figure 10: database size, exact vs BBF, against repeatability.
    with ProcessPoolExecutor(workers, initializer=ex.worker_init) as pool:
        parts = list(pool.map(fig10_task, [results_dir] * len(extracted), [images] * len(extracted),
                              [e[0] for e in extracted], [e[1] for e in extracted]))
    rows = [r for part in parts for r in part]
    rep = {e[0]: e[2] for e in extracted}
    for r in rows:
        c = rep[r["image_index"]]
        r["orientation_matched"], r["orientation_eligible"] = c["orientation_matched"], c["orientation_eligible"]
    ex.write_csv(os.path.join(data, "fig10_rows.csv"), rows)
    summary = []
    for size in sorted({r["target_size"] for r in rows}):
        g = [r for r in rows if r["target_size"] == size]
        mean = lambda num, den: float(np.mean([100 * r[num] / r[den] for r in g if r[den]]))
        eligible = sum(r["eligible"] for r in g)
        summary.append({"target_size": size, "mean_database_rows": float(np.mean([r["database_rows"] for r in g])),
                        "exact_mean_pct": mean("exact_correct", "eligible"), "bbf_mean_pct": mean("bbf_correct", "eligible"),
                        "repeatability_mean_pct": mean("orientation_matched", "orientation_eligible"),
                        "bbf_lost_pct_of_exact_correct": 100 * sum(r["bbf_lost"] for r in g) / max(1, sum(r["exact_correct"] for r in g)),
                        "exact_distances_per_query": sum(r["exact_checked"] for r in g) / max(1, eligible),
                        "bbf_distances_per_query": sum(r["bbf_checked"] for r in g) / max(1, eligible),
                        "exact_ms_per_query": 1e3 * sum(r["exact_time"] for r in g) / max(1, eligible),
                        "bbf_ms_per_query": 1e3 * sum(r["bbf_time"] for r in g) / max(1, eligible), "eligible": eligible})
    ex.write_csv(os.path.join(data, "fig10_summary.csv"), summary)


# Baseline: timing and the comparison table
def run_baseline(results_dir: str, images: list):
    '''
    Single-process time per image for ours and scikit-image (both thresholds), then the default-setting table.
    '''
    import csv
    loader = Dataloader(config.DATABASE_MAIN)
    extractors = {"ours": Extractor(), "skimage_0.03": SkimageExtractor(0.03), "skimage_default": SkimageExtractor(SKIMAGE_DEFAULT_C_DOG)}
    timing = []
    for name, extractor in extractors.items():
        for i in images:
            image = loader.get_item(i)
            t = time.perf_counter(); r = extractor.extract(image, describe=True); seconds = time.perf_counter() - t
            timing.append({"extractor": name, "image_index": i, "seconds": seconds, "locations": r.counts["after_edges"],
                           "described": r.counts["described"]})
    ex.write_csv(os.path.join(results_dir, "data", "baseline_timing.csv"), timing)

    sources = {"ours": "fig6", "skimage_0.03": "fig6_skimage", "skimage_default": "fig6_skimage_default"}
    table = []
    for name, experiment in sources.items():
        path = os.path.join(results_dir, "data", f"{experiment}_summary.csv")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            row = next(r for r in csv.DictReader(f) if float(r["value"]) == config.EVAL_NOISE)
        times = [t["seconds"] for t in timing if t["extractor"] == name]
        table.append({"extractor": name, "locations_per_image": float(row["mean_original_after_edges"]),
                      "oriented_per_image": float(row["mean_original_oriented"]),
                      "location_pct": float(row["location_mean_pct"]), "orientation_pct": float(row["orientation_mean_pct"]),
                      "cond_highest_pct": float(row["cond_highest_mean_pct"]) if name == "ours" else float("nan"),
                      "cond_all_pct": float(row["cond_all_mean_pct"]), "nearest_pct": float(row["nearest_mean_pct"]),
                      "seconds_per_image": float(np.mean(times)), "seconds_per_image_median": float(np.median(times))})
    ex.write_csv(os.path.join(results_dir, "data", "baseline_table.csv"), table)


def run(results_dir: str, experiment: str, images: list, repeats: int, workers: int, demo_image: int = 8):
    from visualization import plots
    if experiment == "fig8":
        run_fig8(results_dir, images, repeats, workers)
        plots.plot_fig8(results_dir, len(images), repeats)
    elif experiment == "fig10_11":
        run_fig10_11(results_dir, images, repeats, workers)
        plots.plot_fig10(results_dir, len(images), repeats)
        plots.plot_fig11(results_dir, len(images), repeats)
    elif experiment == "baseline":
        run_baseline(results_dir, images)
    elif experiment == "demo":
        from visualization.demo import run_demo
        run_demo(results_dir, demo_image, images)
