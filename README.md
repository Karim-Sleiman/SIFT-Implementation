# SIFT from scratch (Lowe 2004)

This is an implementation of SIFT written from scratch, following Lowe's paper *Distinctive Image Features from Scale-Invariant Keypoints* (IJCV 2004), for an image processing course at Concordia. It finds keypoints that stay the same when an image is rotated, scaled or slightly tilted, gives each one a 128-value descriptor, and matches descriptors between images. The pipeline uses only NumPy, SciPy and scikit-image for basic operations: the blurring, the pyramid, detection, orientation, the descriptor and matching are all written here. OpenCV and scikit-image's own SIFT are used only as baselines to compare against.

![Keypoints on kodim01](examples/kodim01_keypoints.png)

*kodim01, Kodak Lossless True Color Image Suite (https://r0k.us/graphics/kodak/). Each circle is a keypoint with radius σ; the tick shows its orientation.*

## How to use it

The examples use `examples/kodim01.png`, but **any path to an image can be passed instead** (PNG, JPEG, TIFF; colour images are converted to grayscale).

1. **Get the code** and move into the folder:
   ```
   git clone https://github.com/Karim-Sleiman/SIFT-Implementation.git
   cd SIFT-Implementation
   ```
   Run every following command from this folder.

2. **Create a virtual environment and install the requirements** (Python 3.13). Activate the environment in a way that matches your system:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # macOS / Linux
   pip install -r requirements.txt
   ```
   On Windows PowerShell, if activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` first.

3. **Detect keypoints** with the paper's settings:
   ```
   python detect.py examples/kodim01.png
   ```
   It prints how many keypoints survive each stage (candidates, contrast test, edge test, orientations) and saves `kodim01_keypoints.png` in the current folder.

4. **Match an image against a transformed copy of itself:**
   ```
   python match.py examples/kodim01.png
   ```
   The image is rotated 30°, scaled to 0.6, tilted 20° and given 1% noise, and then matched back to the original. Because the transform is known, each match can be checked. The figure `kodim01_matches.png` draws correct matches in green, wrong ones in red, and the largest Hough cluster with thicker lines. You can choose the transform with `--rotation`, `--scale`, `--tilt` and `--noise`, or draw a random one with `--seed N`.

5. **Detect with your own parameters:**
   ```
   python detect_custom.py examples/kodim01.png --scales 5
   ```
   This is the same as `detect.py`, but any main parameter can be changed for that run, for example `--sigma0`, `--scales`, `--no-doubling`, `--contrast` or `--edge-ratio`. The settings in use are printed first. `config/config.py` itself is never edited.

6. **Use your own image:** replace the example path with any image file, for example:
   ```
   python detect.py C:\path\to\photo.jpg
   python match.py ~/Pictures/photo.png --rotation 45 --scale 0.5
   ```
   Each output is named after the input (`photo_keypoints.png`, `photo_matches.png`) and saved in the current folder.

Each script takes about 10 seconds on a 768 × 512 image, and longer on bigger ones. `--out` sets the output file, and `--show` also opens the figure in a window.

## How it works

The code follows the paper's stages in order (`processing/`, then `matching/`):

1. **Scale space** (`sigma.py`, `pyramid.py`): the image is doubled, then blurred into octaves of Gaussian levels, and neighbouring levels are subtracted to give the Difference of Gaussians (DoG).
2. **Extrema** (`detection.py`): each pixel is compared with its 26 neighbours in space and scale.
3. **Refinement and contrast test:** a quadratic fit gives the sub-pixel position, and weak extrema are dropped.
4. **Edge test:** points whose principal curvatures differ by more than r = 10 are dropped.
5. **Orientation** (`orientation.py`): a 36-bin gradient histogram gives one orientation for the highest peak, plus one for any other peak within 80% of it.
6. **Descriptor** (`descriptor.py`): 4 × 4 cells × 8 orientation bins = 128 values, normalised, capped at 0.2 and normalised again.
7. **Matching** (`matching/`): nearest neighbours by exact search or Best-Bin-First, with the 0.8 distance-ratio test.
8. **Pose clustering:** a Hough transform groups matches that agree on the same pose.

Every parameter is in `config/config.py`, and each one is marked with its paper section or "not in paper". The paper's own values are used wherever it gives one: σ₀ = 1.6, s = 3, an assumed camera blur of 0.5, contrast 0.03, r = 10, 36 orientation bins, the 80% peak rule, n = 4, r = 8, the 0.2 cap, the 0.8 ratio, BBF stopping after 200 checks, and the Hough bin sizes.

## Implementation decisions

Lowe leaves some values and details open. I chose these from the theory behind each step:

- **Contrast threshold scaled with s:** 0.03 × (k − 1)/(2^(1/3) − 1), where k = 2^(1/s). A DoG value is roughly (k − 1) times the scale-normalised Laplacian, so a fixed 0.03 would mean a different threshold for every s. This form equals the paper's 0.03 at s = 3. Setting `CONTRAST_SCALE_WITH_S = False` keeps a fixed 0.03, and the `fig3_fixed` experiment measures that version.
- **Gaussian kernels cut at 4σ:** the tail beyond that is negligible (under 0.01%), and the blur is applied separably for speed.
- **Image border:** blurring reflects the image at its edges, which keeps edge pixels from darkening. Extrema need a 1-pixel border, the minimum for a full 3 × 3 × 3 neighbourhood.
- **Refinement:** the sample point moves when an offset exceeds 0.5 (as in the paper), and a point that has not settled after 5 moves is dropped, so oscillating points cannot loop forever.
- **Smallest octave 64 px:** below that, a keypoint's descriptor window covers most of the image, so the extra octaves add little.
- **Orientation window radius 3σ_w:** the Gaussian weight is negligible beyond 3σ, so the window is cut there.
- **Descriptor cell 3σ wide:** the paper fixes the 4 × 4 grid and its Gaussian weight (σ = half the window) but not the cell size. 3σ is the value OpenCV and VLFeat use.
- **No orientation histogram smoothing:** the paper does not smooth the histogram, so neither does this code. OpenCV and scikit-image do, and a separate experiment (`histogram_smoothing`) shows that this explains most of the gap in orientation accuracy between them and this implementation.
- **Pixel centres at whole numbers:** every grid (doubling, downsampling, back to the original image) uses this convention, so positions convert exactly between octaves.
- **Ratio test:** a ratio of exactly 0.8 is accepted. A match with no second neighbour, or with d2 = 0, is rejected.

The evaluation follows section 3.2 of the paper: random rotation, scale 0.2–0.9, stretch, contrast and brightness changes, and noise. The transforms are seeded, so every setting sees the same ones. A keypoint counts as repeated if it is within σ pixels, a factor of √2 in scale and 15° in orientation.

## Reproducing the experiments

The evaluation uses 32 images, which are not in the repository:
- **Kodak images** (24): Kodak Lossless True Color Image Suite, https://r0k.us/graphics/kodak/
- **Aerial images** (8, 512 × 512 and 1024 × 1024): USC-SIPI Image Database, Volume 2: Aerials, https://sipi.usc.edu/database/database.php?volume=aerials

Put all 32 files in `data/database/` (or change `DATABASE_MAIN` in `config/config.py`). Then run:

```
python -m evaluation.experiments --results-dir results/my_run                                  # everything, about 4 hours
python -m evaluation.experiments --results-dir results/my_run --experiments fig9 --images 3 --repeats 1   # one quick experiment
```

The runner reproduces Figures 3–6 and 8–11 of the paper. It also compares against scikit-image and OpenCV, runs the histogram smoothing experiment, computes bootstrap confidence intervals and times the three implementations. Results go into the chosen folder, and existing files are never overwritten.
