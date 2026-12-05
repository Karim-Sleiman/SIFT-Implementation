'''
Bootstrap 95% confidence intervals over images, from the existing per-image CSVs only (no new extractions).
Images are resampled with replacement (2000 resamples, fixed seed); paired differences reuse the same resamples on both sides.
Run: python -m evaluation.bootstrap
'''
import argparse
import csv
import os

import numpy as np

from evaluation.report_io import write_table, write_markdown, refuse_existing

SEED = 2004
RESAMPLES = 2000
RATES = {"location": ("location_matched", "location_eligible"), "orientation": ("orientation_matched", "orientation_eligible"),
         "cond_highest": ("cond_highest_agree", "cond_locations"), "cond_all": ("cond_all_agree", "cond_copies"),
         "nearest": ("nearest_correct", "nearest_eligible")}
CURVE_EXPERIMENTS = ("fig3", "fig4", "fig6", "fig9")
COMPARISON_METHODS = ("ours", "skimage_0.03", "skimage_default", "opencv_0.09", "opencv_0.04")
COMPARISON_RATES = ("location", "orientation", "cond_all", "nearest")
SMOOTHING_RATES = ("location", "cond_highest", "cond_all", "orientation", "nearest", "errors_over_15")
DEFAULT_SOURCES = ("results/phaseB", "results")


class Bootstrap:
    def __init__(self, n_images: int):
        '''Fixed resample indices, shared by every experiment so differences are paired.'''
        self.idx = np.random.default_rng(SEED).integers(0, n_images, (RESAMPLES, n_images))

    def means(self, values: np.ndarray):
        '''(point, resamples) for the mean over images of an (images x points) array; NaN images are skipped.'''
        with np.errstate(all="ignore"), _quiet():
            return np.nanmean(values, axis=0), np.nanmean(values[self.idx], axis=1)

    def pooled(self, num: np.ndarray, den: np.ndarray):
        '''(point, resamples) for 100 x sum(num) / sum(den) over images.'''
        with np.errstate(all="ignore"):
            return 100 * num.sum(0) / den.sum(0), 100 * num[self.idx].sum(1) / den[self.idx].sum(1)


class _quiet:
    def __enter__(self):
        import warnings
        self.w = warnings.catch_warnings(); self.w.__enter__(); warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self.w.__exit__(*a)


def interval(point, boot) -> list:
    '''Per point: mean, 2.5% and 97.5% percentiles of the resamples, and the half-width.'''
    with _quiet():
        lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
    return [{"mean": float(p), "lower": float(l), "upper": float(h), "half_width": float((h - l) / 2)}
            for p, l, h in zip(np.atleast_1d(point), np.atleast_1d(lo), np.atleast_1d(hi))]


def read(sources: list, name: str):
    '''Rows of data/<name> from the first source folder that has it, or None.'''
    for src in sources:
        path = os.path.join(src, "data", name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return list(csv.DictReader(f)), path
    return None, None


def _matrix(rows: list, points: list, key, field) -> np.ndarray:
    '''(images x points) array of field(row), images sorted by index.'''
    images = sorted({int(r["image_index"]) for r in rows})
    m = np.full((len(images), len(points)), np.nan)
    pos = {p: j for j, p in enumerate(points)}
    row_of = {i: k for k, i in enumerate(images)}
    for r in rows:
        m[row_of[int(r["image_index"])], pos[key(r)]] = field(r)
    return m


def _pct(num, den):
    num, den = float(num), float(den)
    return 100 * num / den if den > 0 else np.nan


def curves(boot: Bootstrap, rows: list, experiment: str):
    '''CI for every curve of Figures 3, 4, 6 and 9 (rates, keypoints per image, correct nearest per transform).'''
    values = sorted({r["value"] for r in rows}, key=float)
    key = lambda r: r["value"]
    out, matrices = [], {}
    fields = {rate: (lambda r, n=n, d=d: _pct(r[n], r[d])) for rate, (n, d) in RATES.items()}
    fields["keypoints_per_image"] = lambda r: float(r["original_after_edges"])
    fields["nearest_correct_per_transform"] = lambda r: (float(r["nearest_correct"]) / (int(r["repeats"]) - int(r["skipped_repeats"]))
                                                         if int(r["repeats"]) > int(r["skipped_repeats"]) else np.nan)
    for curve, f in fields.items():
        m = _matrix(rows, values, key, f)
        matrices[curve] = m
        for v, ci in zip(values, interval(*boot.means(m))):
            out.append({"experiment": experiment, "curve": curve, "value": v, **ci})
    return out, matrices, values


def fig8(boot: Bootstrap, rows: list):
    points = sorted({(int(r["n"]), int(r["r"])) for r in rows})
    m = _matrix(rows, points, lambda r: (int(r["n"]), int(r["r"])), lambda r: _pct(r["correct"], r["eligible"]))
    return [{"experiment": "fig8", "curve": "nearest", "n": n, "r": rr, **ci} for (n, rr), ci in zip(points, interval(*boot.means(m)))]


def fig10(boot: Bootstrap, rows: list):
    sizes = sorted({int(r["target_size"]) for r in rows})
    key = lambda r: int(r["target_size"])
    out = []
    for curve, (n, d) in {"exact": ("exact_correct", "eligible"), "bbf": ("bbf_correct", "eligible"),
                          "repeatability": ("orientation_matched", "orientation_eligible")}.items():
        m = _matrix(rows, sizes, key, lambda r, n=n, d=d: _pct(r[n], r[d]))
        out += [{"experiment": "fig10", "curve": curve, "target_size": s, **ci} for s, ci in zip(sizes, interval(*boot.means(m)))]
    lost = _matrix(rows, sizes, key, lambda r: float(r["bbf_lost"]))
    base = _matrix(rows, sizes, key, lambda r: float(r["exact_correct"]))
    out += [{"experiment": "fig10", "curve": "bbf_lost_pct_of_exact_correct (pooled)", "target_size": s, **ci}
            for s, ci in zip(sizes, interval(*boot.pooled(lost, base)))]
    return out


def fig11(boot: Bootstrap, keypoints: list, cutoffs: list, n_images: int):
    '''Ratio-test sweep (pooled over keypoints, as in the paper) and the two densities, resampling images.'''
    img = np.array([int(r["image_index"]) for r in keypoints])
    ratio = np.array([float(r["ratio"]) for r in keypoints])
    correct = np.array([r["correct"] == "True" for r in keypoints])
    weights = np.zeros((RESAMPLES, n_images))
    for b in range(RESAMPLES):
        weights[b] = np.bincount(boot.idx[b], minlength=n_images)
    ones = np.ones((1, n_images))

    def per_image(mask):
        return np.bincount(img[mask], minlength=n_images).astype(float)

    sweep = []
    for cut in cutoffs:
        acc = ratio <= cut  # NaN (d2 = 0) counts as rejected
        counts = {k: per_image(m) for k, m in {"ck": acc & correct, "c": correct, "ir": ~acc & ~correct, "i": ~correct,
                                               "a": acc}.items()}
        for name, num, den in (("correct_kept_pct", "ck", "c"), ("incorrect_removed_pct", "ir", "i"), ("accepted_correct_pct", "ck", "a")):
            point = 100 * (ones @ counts[num]) / np.maximum(1, ones @ counts[den])
            res = 100 * (weights @ counts[num]) / np.maximum(1, weights @ counts[den])
            sweep.append({"experiment": "fig11", "curve": name, "cutoff": cut, **interval(point, res[:, None])[0]})
    bins = np.arange(0, 1.0001, 0.02)
    centres = (bins[:-1] + bins[1:]) / 2
    density = []
    for name, mask in (("correct", correct), ("incorrect", ~correct)):
        ok = mask & np.isfinite(ratio)
        h = np.zeros((n_images, len(centres)))
        for i in range(n_images):
            h[i] = np.histogram(ratio[ok & (img == i)], bins=bins)[0]
        point = h.sum(0) / (h.sum() * 0.02)
        res = weights @ h
        res = res / (res.sum(1, keepdims=True) * 0.02)
        density += [{"experiment": "fig11", "curve": f"density_{name}", "ratio": float(c), **ci}
                    for c, ci in zip(centres, interval(point, res))]
    return sweep, density


def comparison(boot: Bootstrap, rows: list):
    '''CI per method and rate at the default setting, and paired differences ours - library.'''
    out, per = [], {}
    fields = {rate: (lambda r, n=RATES[rate][0], d=RATES[rate][1]: _pct(r[n], r[d])) for rate in COMPARISON_RATES}
    fields["locations_per_image"] = lambda r: float(r["original_locations"])
    fields["seconds_per_image"] = lambda r: float(r["seconds"])
    for method in COMPARISON_METHODS:
        g = [r for r in rows if r["method"] == method]
        for rate, f in fields.items():
            m = _matrix(g, [0], lambda r: 0, f)
            per[(method, rate)] = m
            out.append({"experiment": "comparison", "method": method, "curve": rate, **interval(*boot.means(m))[0]})
    paired = []
    for method in COMPARISON_METHODS[1:]:
        for rate in COMPARISON_RATES:
            a, b = boot.means(per[("ours", rate)]), boot.means(per[(method, rate)])
            paired.append(_paired("comparison", rate, "ours", method, a, b))
    return out, paired


def _paired(experiment, curve, left, right, a, b) -> dict:
    ci = interval(a[0] - b[0], a[1] - b[1])[0]
    return {"experiment": experiment, "curve": curve, "left": left, "right": right, "difference": ci["mean"], "lower": ci["lower"],
            "upper": ci["upper"], "half_width": ci["half_width"], "excludes_zero": bool(ci["lower"] > 0 or ci["upper"] < 0)}


def smoothing(boot: Bootstrap, rows: list):
    out = []
    for variant in ("none", "opencv", "skimage"):
        for setting in ("default", "noise10", "tilt50"):
            g = [r for r in rows if r["variant"] == variant and r["setting"] == setting]
            for rate in SMOOTHING_RATES:
                m = _matrix(g, [0], lambda r: 0, lambda r, rate=rate: float(r[f"{rate}_pct"]) if r[f"{rate}_pct"] not in ("", "nan") else np.nan)
                out.append({"experiment": "histogram_smoothing", "variant": variant, "setting": setting, "curve": rate,
                            **interval(*boot.means(m))[0]})
    return out


def _check(label: str, ours: list, summary: list, match, field: str, tol=1e-6):
    '''Our point estimates must equal the existing summary values.'''
    worst = 0.0
    for e in ours:
        s = [r for r in summary if match(e, r)]
        if s and s[0].get(field, "") not in ("", "nan"):
            worst = max(worst, abs(e["mean"] - float(s[0][field])))
    print(f"  check {label}: largest difference from the saved summary {worst:.2e}", flush=True)
    if worst > tol:
        raise SystemExit(f"{label}: bootstrap means differ from the saved summary by {worst}.")


def outputs(results_dir: str) -> list:
    data = os.path.join(results_dir, "data", "bootstrap")
    names = [f"{e}_ci" for e in CURVE_EXPERIMENTS + ("fig8", "fig10", "fig11", "fig11_density", "comparison", "histogram_smoothing")]
    names += ["paired_differences", "comparison_table_ci", "half_widths"]
    return [os.path.join(data, f"{n}.{ext}") for n in names for ext in ("csv", "md")]


def run(results_dir: str, sources: list):
    '''Computes every interval, writes the tables and draws the figures with bands and error bars.'''
    refuse_existing(outputs(results_dir))
    data = os.path.join(results_dir, "data", "bootstrap")
    from visualization import ci_plots
    plots = []
    missing, used = [], {}
    boots = {}
    def for_rows(rows):  # one fixed set of resamples per number of images
        n = len({int(r["image_index"]) for r in rows})
        return boots.setdefault(n, Bootstrap(n))
    all_ci, paired = {}, []

    for e in CURVE_EXPERIMENTS:
        rows, path = read(sources, f"{e}_rows.csv")
        if rows is None:
            missing.append(f"{e}: no {e}_rows.csv"); continue
        used[e] = path
        ci, matrices, values = curves(boot := for_rows(rows), rows, e)
        summary, _ = read(sources, f"{e}_summary.csv")
        for rate in RATES:
            _check(f"{e} {rate}", [c for c in ci if c["curve"] == rate], summary, lambda c, s: s["value"] == c["value"], f"{rate}_mean_pct")
        _check(f"{e} keypoints", [c for c in ci if c["curve"] == "keypoints_per_image"], summary, lambda c, s: s["value"] == c["value"],
               "mean_original_after_edges")
        all_ci[e] = ci
        if e == "fig3":
            loc = matrices["location"]
            j = {v: k for k, v in enumerate(values)}
            for other in ("4", "8"):
                a = boot.means(loc[:, [j["3"]]]); b = boot.means(loc[:, [j[other]]])
                paired.append(_paired("fig3", "location", "s = 3", f"s = {other}", (a[0][0], a[1][:, 0]), (b[0][0], b[1][:, 0])))
        plots.append(("curves", e, ci, rows))

    rows, path = read(sources, "fig8_rows.csv")
    if rows is None:
        missing.append("fig8: no fig8_rows.csv")
    else:
        used["fig8"] = path
        all_ci["fig8"] = fig8(for_rows(rows), rows)
        summary, _ = read(sources, "fig8_summary.csv")
        _check("fig8", all_ci["fig8"], summary, lambda c, s: int(s["n"]) == c["n"] and int(s["r"]) == c["r"], "nearest_mean_pct")
        plots.append(("fig8", "fig8", all_ci["fig8"], rows))

    rows, path = read(sources, "fig10_rows.csv")
    if rows is None:
        missing.append("fig10: no fig10_rows.csv")
    else:
        used["fig10"] = path
        all_ci["fig10"] = fig10(for_rows(rows), rows)
        summary, _ = read(sources, "fig10_summary.csv")
        for curve, field in (("exact", "exact_mean_pct"), ("bbf", "bbf_mean_pct"), ("repeatability", "repeatability_mean_pct")):
            _check(f"fig10 {curve}", [c for c in all_ci["fig10"] if c["curve"] == curve], summary,
                   lambda c, s: int(s["target_size"]) == c["target_size"], field)
        plots.append(("fig10", "fig10", all_ci["fig10"], summary))

    rows, path = read(sources, "fig11_keypoints.csv")
    sweep_rows, _ = read(sources, "fig11_sweep.csv")
    if rows is None or sweep_rows is None:
        missing.append("fig11: no fig11_keypoints.csv")
    else:
        used["fig11"] = path
        n = len({int(r["image_index"]) for r in rows})
        all_ci["fig11"], all_ci["fig11_density"] = fig11(for_rows(rows), rows, [float(r["cutoff"]) for r in sweep_rows], n)
        for curve in ("correct_kept_pct", "incorrect_removed_pct", "accepted_correct_pct"):
            _check(f"fig11 {curve}", [c for c in all_ci["fig11"] if c["curve"] == curve], sweep_rows,
                   lambda c, s: float(s["cutoff"]) == c["cutoff"], curve)
        plots.append(("fig11", "fig11", all_ci["fig11_density"], None))

    rows, path = read(sources, "comparison/default_per_image.csv")
    if rows is None:
        missing.append("comparison: no comparison/default_per_image.csv")
    else:
        used["comparison"] = path
        all_ci["comparison"], comp_paired = comparison(for_rows(rows), rows)
        paired += comp_paired
        summary, _ = read(sources, "comparison/default_summary.csv")
        for rate in COMPARISON_RATES:
            _check(f"comparison {rate}", [c for c in all_ci["comparison"] if c["curve"] == rate], summary,
                   lambda c, s: s["method"] == c["method"], f"{rate}_mean_pct")
        plots.append(("comparison", "comparison", all_ci["comparison"], None))

    rows, path = read(sources, "histogram_smoothing/per_image.csv")
    if rows is None:
        missing.append("histogram_smoothing: no histogram_smoothing/per_image.csv")
    else:
        used["histogram_smoothing"] = path
        all_ci["histogram_smoothing"] = smoothing(for_rows(rows), rows)
        summary, _ = read(sources, "histogram_smoothing/summary.csv")
        for rate in SMOOTHING_RATES:
            _check(f"smoothing {rate}", [c for c in all_ci["histogram_smoothing"] if c["curve"] == rate], summary,
                   lambda c, s: s["variant"] == c["variant"] and s["setting"] == c["setting"], f"{rate}_mean_pct")
        plots.append(("smoothing", "histogram_smoothing", all_ci["histogram_smoothing"], None))

    note = f"Bootstrap over images: {RESAMPLES} resamples with replacement, seed {SEED}, 95% percentile intervals for the mean over images."
    for name, ci in all_ci.items():
        write_table(ci, os.path.join(data, f"{name}_ci.csv"), title=f"{name}: 95% bootstrap intervals", note=note + f" Source: {used.get(name.replace('_density', ''), '')}")
    if paired:
        write_table(paired, os.path.join(data, "paired_differences.csv"), title="Paired differences (same resampled images on both sides)",
                    note=note + " difference = left - right, in percentage points.")
    if "comparison" in all_ci:
        table = []
        for method in COMPARISON_METHODS:
            entry = {"method": method}
            for c in all_ci["comparison"]:
                if c["method"] == method:
                    fmt = "{:.0f} [{:.0f}, {:.0f}]" if c["curve"] == "locations_per_image" else \
                          "{:.2f} [{:.2f}, {:.2f}]" if c["curve"] == "seconds_per_image" else "{:.1f} [{:.1f}, {:.1f}]"
                    entry[c["curve"]] = fmt.format(c["mean"], c["lower"], c["upper"])
            table.append(entry)
        write_table(table, os.path.join(data, "comparison_table_ci.csv"), title="Default-setting comparison: mean [95% bootstrap interval]",
                    note=note + " Rates in %, locations per original image, seconds per image (single process).")
    half = []
    for name, ci in all_ci.items():
        for curve in sorted({c["curve"] for c in ci}):
            hw = np.array([c["half_width"] for c in ci if c["curve"] == curve and np.isfinite(c["half_width"])])
            if len(hw):
                half.append({"experiment": name, "curve": curve, "points": len(hw), "median_half_width": float(np.median(hw)),
                             "max_half_width": float(hw.max())})
    if half:
        write_table(half, os.path.join(data, "half_widths.csv"), title="Typical 95% interval half-widths",
                    note="Units follow each curve: percentage points for rates, keypoints for counts, density for fig11_density.")

    for kind, name, ci, extra in plots:
        ci_plots.draw(results_dir, kind, name, ci, extra)
    if missing:
        print("No per-image data for:\n  " + "\n  ".join(missing))
    return half, paired, missing


def main():
    parser = argparse.ArgumentParser(description="Bootstrap confidence intervals from the saved per-image CSVs.")
    parser.add_argument("--results-dir", default="results", help="where data/bootstrap and figures/with_ci are written")
    parser.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES),
                        help="folders whose data/ holds the per-image CSVs, searched in order")
    args = parser.parse_args()
    half, paired, _ = run(args.results_dir, args.sources)
    for p in paired:
        print(f"{p['experiment']} {p['curve']}: {p['left']} - {p['right']} = {p['difference']:.2f} [{p['lower']:.2f}, {p['upper']:.2f}]")


if __name__ == "__main__":
    main()
