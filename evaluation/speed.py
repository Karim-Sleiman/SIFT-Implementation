'''
Speed comparison on three image sizes: ours (timed per stage), scikit-image (c_dog 0.03) and OpenCV (contrastThreshold 0.09).
One process, one thread everywhere, one warm-up then the median of 5 timed runs. Run alone: python -m evaluation.speed
'''
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # before NumPy is imported

import argparse
import platform
import time

import numpy as np

import config.config as config
from data.data import Dataloader
from processing.preprocessing import preprocess
from processing.sigma import Sigma
from processing.pyramid import Pyramid
from processing.detection import Detection
from processing.gradient import Gradient
from processing.orientation import Orientation
from processing.descriptor import Descriptor
from evaluation.baseline import SkimageExtractor, OpenCVExtractor
from evaluation.report_io import refuse_existing, save_figure, write_table, METHOD_COLOURS

IMAGES = {"aerials1.tiff": "512 x 512 (aerial)", "kodim01.png": "768 x 512 (Kodak)", "aerials4.tiff": "1024 x 1024 (aerial)"}
METHODS = {"ours": "Ours", "skimage_0.03": "scikit-image, c_dog 0.03", "opencv_0.09": "OpenCV, contrastThreshold 0.09 (= 0.03)"}
STAGES = ["preprocessing", "pyramid", "extrema", "refinement_contrast", "edge_test", "gradients", "orientation", "descriptor"]
STAGE_LABELS = {"preprocessing": "Preprocessing", "pyramid": "Pyramid (doubling, Gaussians, DoG)", "extrema": "Extrema detection",
                "refinement_contrast": "Refinement and contrast test", "edge_test": "Edge test", "gradients": "Gradients",
                "orientation": "Orientation", "descriptor": "Descriptor"}
RUNS = 5


def prepare(raw: np.ndarray) -> np.ndarray:
    '''The shared preprocessing: scale to [0, 1], then grayscale.'''
    return preprocess(preprocess(raw).normalize()).gray_scale()


def ours(raw: np.ndarray):
    '''(stage times, described keypoints) for one full run of our pipeline.'''
    t = {}
    def tick(name, start):
        t[name] = time.perf_counter() - start
    s = time.perf_counter(); image = prepare(raw); tick("preprocessing", s)
    s = time.perf_counter()
    sigma = Sigma(sigma_zero=config.BASE_SIGMA, scale_samples=config.SCALE_SAMPLES, doubling_flag=config.DOUBLING_FLAG,
                  min_octave_size=config.MIN_OCTAVE_SIZE, sigma_camera_blur=config.CAMERA_SIGMA)
    pyramid = Pyramid(image, sigma); pyramid.build(); tick("pyramid", s)
    detection = Detection(pyramid, sigma)
    s = time.perf_counter(); candidates = detection.detect_extrema(); tick("extrema", s)
    s = time.perf_counter(); refined, _ = detection.refine_and_threshold(candidates); tick("refinement_contrast", s)
    s = time.perf_counter(); final, _ = detection.eliminate_edges(refined); tick("edge_test", s)
    s = time.perf_counter(); gradient = Gradient(pyramid); gradient.build(); tick("gradients", s)
    s = time.perf_counter(); oriented, _ = Orientation(gradient, sigma).assign_all(final); tick("orientation", s)
    s = time.perf_counter(); described, _ = Descriptor(gradient, sigma).describe_all(oriented); tick("descriptor", s)
    return t, len(described)


def library(extractor, raw: np.ndarray):
    '''(total seconds, described keypoints) for preprocessing plus the library extraction.'''
    s = time.perf_counter()
    result = extractor.extract(prepare(raw), describe=True)
    return time.perf_counter() - s, int(result.counts["described"])


def outputs(results_dir: str) -> list:
    data, figures = os.path.join(results_dir, "data", "speed"), os.path.join(results_dir, "figures", "speed")
    return ([os.path.join(data, f"{n}.{e}") for n in ("speed", "ours_stages", "speed_summary") for e in ("csv", "md")] +
            [os.path.join(figures, f"{n}.{e}") for n in ("total_time", "ours_stages") for e in ("png", "pdf")])


def run(results_dir: str):
    '''Times every method on every image and writes the tables and figures.'''
    import cv2
    cv2.setNumThreads(1)
    refuse_existing(outputs(results_dir))
    config.VERIFY_CHECKS = False
    loader = Dataloader(config.DATABASE_MAIN, preprocessed=False)
    names = loader.all_items()
    extractors = {"skimage_0.03": SkimageExtractor(0.03), "opencv_0.09": OpenCVExtractor(0.09)}
    rows, stage_rows = [], []
    for name, size in IMAGES.items():
        raw = loader.get_item(names.index(name))
        for method in METHODS:
            stage_runs = []
            for run_index in range(RUNS + 1):  # run 0 is the warm-up
                if method == "ours":
                    stages, keypoints = ours(raw)
                    total = sum(stages.values())
                else:
                    total, keypoints = library(extractors[method], raw)
                if run_index == 0:
                    continue
                if method == "ours":
                    stage_runs.append(stages)
                rows.append({"method": method, "image": name, "size": size, "run": run_index, "total_seconds": total,
                             "keypoints": keypoints, "ms_per_keypoint": 1000 * total / max(1, keypoints)})
            med = np.median([r["total_seconds"] for r in rows if r["method"] == method and r["image"] == name])
            print(f"{name} {method}: median {med:.3f} s", flush=True)
            if method == "ours":
                medians = {st: float(np.median([s[st] for s in stage_runs])) for st in STAGES}
                whole = sum(medians.values())
                stage_rows += [{"image": name, "size": size, "stage": st, "median_seconds": medians[st], "share_pct": 100 * medians[st] / whole}
                               for st in STAGES]
    data = os.path.join(results_dir, "data", "speed")
    env = (f"One process, cv2.setNumThreads(1), OMP/OPENBLAS/MKL_NUM_THREADS=1; one warm-up then {RUNS} timed runs. "
           f"Every total includes the same preprocessing (scale to [0, 1], grayscale). {platform.processor() or platform.machine()}, "
           f"Python {platform.python_version()}.")
    write_table(rows, os.path.join(data, "speed.csv"), title="Speed: every timed run", note=env)
    write_table(stage_rows, os.path.join(data, "ours_stages.csv"), title="Our stage times (median of the timed runs)",
                note="share_pct is the stage's share of the sum of the stage medians.")
    summary = []
    for name, size in IMAGES.items():
        med = {m: float(np.median([r["total_seconds"] for r in rows if r["method"] == m and r["image"] == name])) for m in METHODS}
        kp = {m: int(np.median([r["keypoints"] for r in rows if r["method"] == m and r["image"] == name])) for m in METHODS}
        summary.append({"image": name, "size": size, **{f"{m}_seconds": med[m] for m in METHODS}, **{f"{m}_keypoints": kp[m] for m in METHODS},
                        "ours_vs_skimage_x": med["ours"] / med["skimage_0.03"], "ours_vs_opencv_x": med["ours"] / med["opencv_0.09"]})
    write_table(summary, os.path.join(data, "speed_summary.csv"), title="Speed summary: median seconds per image",
                note=env + " The _x columns say how many times slower ours is than each library.")
    plot(results_dir, rows, stage_rows)
    return summary


def plot(results_dir: str, rows: list, stage_rows: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = os.path.join(results_dir, "figures", "speed")
    sizes = list(IMAGES.values())
    fig, ax = plt.subplots(figsize=(8.5, 5))
    width, pos = 0.8 / len(METHODS), np.arange(len(IMAGES))
    for k, (m, label) in enumerate(METHODS.items()):
        med = [np.median([r["total_seconds"] for r in rows if r["method"] == m and r["image"] == name]) for name in IMAGES]
        bars = ax.bar(pos + (k - (len(METHODS) - 1) / 2) * width, med, width, color=METHOD_COLOURS[m], label=label)
        ax.bar_label(bars, labels=[f"{v:.2f} s" for v in med], fontsize=7, padding=2)
    ax.set_yscale("log")
    ax.set_xticks(pos, sizes); ax.set_xlabel("Image size (width x height, pixels)")
    ax.set_ylabel("Time per image (seconds, log scale)")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Extraction time with descriptors, one thread, median of {RUNS} runs", fontsize=10)
    save_figure(fig, os.path.join(figures, "total_time.png"))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bottom = np.zeros(len(IMAGES))
    colours = plt.get_cmap("tab10").colors
    for k, st in enumerate(STAGES):
        vals = np.array([next(r["median_seconds"] for r in stage_rows if r["image"] == name and r["stage"] == st) for name in IMAGES])
        ax.bar(sizes, vals, 0.55, bottom=bottom, color=colours[k], label=STAGE_LABELS[st])
        bottom += vals
    for x, total in zip(sizes, bottom):
        ax.annotate(f"{total:.2f} s", (x, total), ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xlabel("Image size (width x height, pixels)"); ax.set_ylabel("Time per image (seconds)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", title="Stage (bottom to top)", title_fontsize=8)
    ax.set_title(f"Our pipeline: median time per stage, one thread, {RUNS} runs", fontsize=10)
    save_figure(fig, os.path.join(figures, "ours_stages.png"))


def main():
    parser = argparse.ArgumentParser(description="Speed comparison (run with nothing else running).")
    parser.add_argument("--results-dir", default="results", help="existing outputs are never overwritten")
    for r in run(parser.parse_args().results_dir):
        print(r)


if __name__ == "__main__":
    main()
