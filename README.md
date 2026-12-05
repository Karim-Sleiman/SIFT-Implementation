# SIFT from scratch (Lowe 2004)

A from-scratch implementation of SIFT (Lowe, *Distinctive Image Features from Scale-Invariant Keypoints*, IJCV 2004), written for an image processing course at Concordia. It covers keypoint detection, description and matching. The evaluation recreates the paper's experiments (Figures 3–6 and 8–11) on 32 images, with scikit-image's SIFT as a baseline.

## Quick start

```
pip install -r requirements.txt
python detect.py examples/kodim01.png
python match.py examples/kodim01.png
python detect_custom.py examples/kodim01.png --scales 5
```

Output of `python detect.py examples/kodim01.png`:

![Keypoints on kodim01](examples/kodim01_keypoints.png)

kodim01, Kodak Lossless True Color Image Suite (https://r0k.us/graphics/kodak/)

## Data

The evaluation uses 32 images, which are not in the repository:
- **Kodak images** (24, `kodim01.png` to `kodim24.png`, including the example above): Kodak Lossless True Color Image Suite, https://r0k.us/graphics/kodak/
- **Aerial images** (8, saved as `aerials1.tiff` to `aerials8.tiff`; 512 × 512 and 1024 × 1024): USC-SIPI Image Database, Volume 2: Aerials, https://sipi.usc.edu/database/database.php?volume=aerials

Put all 32 files in one folder, `data/database/` by default (set by `DATABASE_MAIN` in `config/config.py`). The three scripts above need only `examples/kodim01.png`.

## Folders

| Folder | What it does |
|---|---|
| `detect.py`, `match.py`, `detect_custom.py` | The three user-facing scripts (see Quick start). |
| `examples/` | `kodim01.png` and the output of `detect.py` on it. |
| `config/` | Every parameter in one file (`config.py`), each marked with its paper section or "not in paper". |
| `data/` | Image loading (`data.py`, never doubles), the `Keypoint` and `Match` data classes, and the 32 test images (`data/database/`: 8 aerials, 24 Kodak). |
| `utils/` | Gaussian kernels, separable convolution and border handling (`maths.py`). |
| `processing/` | The pipeline. Stage 1: `sigma.py` and `pyramid.py` (scale space). Stages 2–4: `detection.py` (extrema, refinement, edges). `gradient.py`. Stage 5: `orientation.py`. Stage 6: `descriptor.py`. `bookkeeping.py` converts octave to original-image coordinates. `extractor.py` runs it all with temporary config overrides. |
| `matching/` | Stage 7: `exact.py` (brute force), `kdtree.py` and `bbf.py` (Best-Bin-First), `ratio.py` (distance-ratio test), `database.py`. Stage 8: `hough.py` (pose clustering). |
| `evaluation/` | Random transforms, repeatability counting, nearest-descriptor scoring, the scikit-image and OpenCV adapters (`baseline.py`), and the experiment runner (`experiments.py`, `phase_b.py`, `comparison.py`), the histogram smoothing experiment (`histogram_smoothing.py`), bootstrap intervals (`bootstrap.py`), the speed comparison (`speed.py`), and shared PNG/PDF and CSV/Markdown output helpers (`report_io.py`). |
| `visualization/` | Every figure (`plots.py`, `comparison_plots.py`) and the matching demo (`demo.py`), the step-by-step pipeline figures (`pipeline_steps.py`), the all-images overlays (`all_images.py`), and the figures with confidence intervals (`ci_plots.py`), plus the helpers shared by the three scripts (`script_utils.py`). |
| `tests/` | 15 test scripts and a runner. |
| `results/` | Outputs (git-ignored). Each run writes `data/*.csv` and `figures/*.png` into its own folder and never overwrites existing files. |

## Setup and running

```
pip install -r requirements.txt
```

Every command runs from the repository root.

**Every experiment** (about 4 hours on 14 worker processes):

```
python -m evaluation.experiments --results-dir results/my_run
```

**One figure:** name it with `--experiments`. Several names can follow, and a later command can write into the same folder.

| Command (`python -m evaluation.experiments --results-dir results/my_run --experiments ...`) | Output | Runtime |
|---|---|---|
| `fig5` | Figure 5: detection stages on one image | 12 s |
| `fig3` | Figure 3: scales per octave s = 1..8 | 17 min |
| `fig3_fixed` | Figure 3 with the contrast threshold fixed at 0.03 | 19 min |
| `fig4` | Figure 4: prior smoothing σ₀ = 1.0..2.0 | 23 min |
| `doubling` | Keypoints with and without doubling the image | 3 min |
| `fig6` | Figure 6: image noise 0..10% | 17 min |
| `fig9` | Figure 9: viewpoint tilt 0..50° | 8 min |
| `fig6_skimage` / `fig6_skimage_default` | Figure 6 for scikit-image (c_dog 0.03 / its default 0.0133) | 6 min / 24 min |
| `fig9_skimage` / `fig9_skimage_default` | Figure 9 for scikit-image | 2 min / 11 min |
| `fig8` | Figure 8: descriptor width n and orientation bins r | 4 min |
| `fig10_11` | Figure 10 (database size, BBF) and Figure 11 (distance-ratio densities) | 4 min |
| `baseline` | Single-process timing and the comparison table (needs the three `fig6*` runs first) | 6 min |
| `demo` | Matching demo on kodim01 | 6 s |
| `comparison` | Ours vs scikit-image vs OpenCV (five methods) on the same images, transforms and seeds: default table, noise and tilt sweeps, timing. Writes `data/comparison/`, `figures/comparison/` and `comparison_summary.md` | 86 min |
| `histogram_smoothing` | Orientation histogram smoothing experiment (see below) | 5 min |
| `pipeline` | Step-by-step pipeline figures on kodim01 (see below) | 34 s |
| `all_images` | Keypoint overlays and counts for all 32 images (see below) | 3 min |
| `speed` | Speed comparison (see below); runs in its own single-threaded process | 3 min |
| `bootstrap` | Bootstrap confidence intervals from the CSVs written above (see below); run it last | 8 s |

The last five can also be run on their own, as shown below; by default they write into `results/`.

**Histogram smoothing** (about 6 minutes):

```
python -m evaluation.histogram_smoothing
```

Lowe (2004) does not smooth the 36-bin orientation histogram, but OpenCV (one [1, 4, 6, 4, 1]/16 pass) and scikit-image (six [1, 1, 1]/3 passes) both do. This experiment shows that smoothing explains our orientation gap to both libraries. It uses the comparison protocol: the same 32 images, transforms and seeds, at 1% noise, 10% noise and 50° tilt, with each variant using its own database. Smoothing is applied only inside the experiment; the pipeline itself stays as the paper describes it. Writes `data/histogram_smoothing/per_image.csv`, `data/histogram_smoothing/summary.csv` and `figures/histogram_smoothing.png`.

**Pipeline steps:**

```
python -m visualization.pipeline_steps
```

Draws every stage of our pipeline on kodim01, as the paper describes it (no histogram smoothing). Writes to `figures/pipeline/`:
- `00_overview.png`: small versions of the main steps in one figure
- `01_input.png`: the grayscale input and one crop before and after doubling
- `02_gaussian_pyramid.png`: every Gaussian level of every octave at true relative size, labelled with σ
- `03_dog.png`: every DoG level, with the searched levels 1 to s marked
- `04_detection_stages.png`: candidates, after the contrast test and after the edge test (as in Figure 5), with one zoomed rejection of each kind
- `05_orientation.png`: two keypoints (one and two orientations) with their window and 36-bin histogram
- `06_descriptor.png`: one keypoint's rotated 4 × 4 grid, its 4 × 4 × 8 histograms (as in Figure 7), and the 128 values before and after the 0.2 cap
- `07_final_keypoints.png`: every final keypoint as an arrow

It also writes `data/pipeline/selected_keypoints.csv`, which lists the example keypoints and the rule used to choose each.

**All images:**

```
python -m visualization.all_images
```

Runs our pipeline (as the paper describes it) on all 32 images, one at a time. Writes:
- `figures/all_images/<image>_keypoints.png`: final keypoints as circles of radius σ with a tick along each orientation
- `figures/all_images/contact_sheet.png`: all 32 overlays as labelled thumbnails
- `data/all_images/counts.csv` (and `.md`): per image, its type, size, octaves, the count after each stage, the share of locations with more than one orientation, and the extraction time
- `data/all_images/counts_by_type.md` (and `.csv`): means and medians per image type (Kodak, aerial 512, aerial 1024)

**Bootstrap confidence intervals:**

```
python -m evaluation.bootstrap
```

Reads the saved per-image CSVs only (no new extractions; by default from `results/phaseB` and `results`, set with `--sources`). It resamples the 32 images with replacement 2000 times (fixed seed) and gives 95% percentile intervals for the mean over images. Paired differences reuse the same resamples on both sides. Writes:
- `data/bootstrap/<experiment>_ci.csv` (and `.md`): mean, lower and upper bound per curve point, for Figures 3, 4, 6, 8, 9, 10 and 11, the comparison and histogram smoothing
- `data/bootstrap/paired_differences.csv`: s = 3 against s = 4 and s = 8 (Figure 3, location and scale), and ours against each library for every rate
- `data/bootstrap/comparison_table_ci.md`: the comparison table with each value as mean [lower, upper]
- `data/bootstrap/half_widths.csv`: the typical interval half-width per curve
- `figures/with_ci/`: the same figures with shaded 95% bands on curves and error bars on bars (PNG and PDF)

**Speed:**

```
python -m evaluation.speed
```

Times ours, scikit-image (c_dog 0.03) and OpenCV (contrastThreshold 0.09) on a 512 × 512 aerial, kodim01 (768 × 512) and a 1024 × 1024 aerial, all with doubling. It runs in one process with one thread (`cv2.setNumThreads(1)`, and OMP, OpenBLAS and MKL limited to one thread before NumPy loads), with one warm-up and then the median of 5 runs. Every total includes the same preprocessing. Our pipeline is also timed stage by stage. Run it with nothing else running. Writes `data/speed/speed.csv`, `ours_stages.csv` and `speed_summary.md` (each with a `.csv` and `.md`), plus `figures/speed/total_time` and `figures/speed/ours_stages` (PNG and PDF).

**Report file index:** `results/REPORT_FILES.md` lists every figure and table, what it shows, the paper figure or section it reproduces, and the command that regenerates it.

**Plots:** `fig6_baseline.png`, `fig9_baseline.png`, `octaves.png` and `fig3_threshold_comparison.png` are drawn as soon as their inputs exist.

**Options:**
- `--images N` and `--repeats R` give a quick small run (for example `--images 3 --repeats 1` takes about 13 minutes; `all_images` and `speed` always use their full image sets, about 5 of those minutes).
- `--no-describe` reproduces Phase A only.
- `--workers W` sets the number of processes.

The runner checks every output before it starts and refuses to overwrite anything.

**Tests:**

```
python tests/run_all.py            # everything, about 3 to 8 minutes
python tests/run_all.py --quick    # skips the three real-data scripts
```

The tests cover:
- each stage against a slow reference, with hand-built cases
- the evaluation plumbing
- identity and rot90 checks (100% in octave 0, for ours and the scikit-image and OpenCV adapters)
- shuffled-database checks (near 0%)
- matching, BBF and Hough clustering

## Self-checks

Each stage has a `verify_*` method, run after it builds when `VERIFY_CHECKS = True` in `config.py`, which is the default. The experiment runner switches them off, because the tests already cover them and they roughly double the detection time.

## Choices not fixed by the paper

**Detection**
- The contrast threshold is 0.03 × (k − 1)/(2^(1/3) − 1). It equals the paper's 0.03 at s = 3 and keeps the DoG threshold consistent for other s; `CONTRAST_SCALE_WITH_S = False` keeps 0.03 for every s, which is what `fig3_fixed` measures.
- An unconverged refinement is dropped after 5 moves. Extrema need a 1-pixel border. Octaves stop below 64 px.
- The image is doubled with linear interpolation. Every grid puts pixel centres at whole numbers, matching scikit-image's resize.

**Orientation and descriptor**
- The orientation window has a radius of 3 × its σ.
- A descriptor cell is 3σ wide, and its Gaussian weight has σ equal to half the window (n/2 cells).

**Evaluation**
- Transforms:
  - rotation U(0, 2π), scale U(0.2, 0.9), stretch U(0.9, 1.1) along a random axis
  - contrast U(0.8, 1.2), brightness U(−0.1, 0.1), ±1% uniform noise
  - an anti-alias blur before downscaling; tilt is a cos(tilt) foreshortening
  - seeded per image and repeat, so every setting sees the same transforms
- A keypoint is counted only if every pixel within 3σ of it is valid.
- Match tolerances: σ pixels in position, √2 in scale, 15° in orientation.
- Orientations map back to the original by Aᵀ (gradients are covariant), not by A⁻¹.
- A nearest descriptor is correct when it comes from the same image and passes those three tolerances.

**Matching**
- The ratio test accepts d1/d2 ≤ 0.8 inclusive, comparing d1² ≤ r²·d2² with r² computed from r: 0.8² is 0.6400000000000001 in floating point, so a typed 0.64 would reject a ratio of exactly 0.8.
- A match is rejected when d2 = 0 or when there is no second neighbour.
- BBF uses one point per leaf and stops after 200 checks. It also stops early when the closest unexplored bin is already farther than the second-best point, which changes no result.
- Hough votes predict the training image's centre. Location bins use the scale bin's nominal value, and the object id is part of the key. Votes are counted literally, so two orientation copies of one location are two votes.

**scikit-image adapter**
- Its angles become θ = π/2 − θ_sk, because it measures from the row axis. Without this, rot90 orientation agreement drops to 12% at 90° and 270°.
- Its positions are shifted by −0.25 px to our pixel-centre convention.
- It lists orientation copies by histogram bin, not peak height, so its "highest peak" agreement is not reported.

**OpenCV adapter** (`cv2.SIFT_create`: 3 layers, σ 1.6, edge threshold 10, no feature cap)
- `contrastThreshold` 0.09 equals Lowe's 0.03, because OpenCV divides it by the number of layers; 0.04 is the library default.
- The input is the same [0, 1] image as `round(img * 255)` in uint8. OpenCV doubles it itself.
- θ = radians(kp.angle). The rot90 check picked it: radians(360 − angle) gives about 10% orientation agreement at 90° and 270°.
- σ = kp.size / 2. The octave is decoded from the low byte of kp.octave, and shifted by one so that 0 is the doubled octave, as in ours.
- Positions are kp.pt as given. They sit +0.25 px from ours in x and y, the same pixel-centre difference that the scikit-image adapter corrects.
- Like scikit-image, its orientation copies are not ordered by peak height.

**Databases**
- The full database holds about 23k keypoints from 32 images, against the paper's roughly 40k–100k. Figure 10's x-axis stops there.
