'''
Global parameters for the whole algorithm
'''

DATABASE_MAIN = r"./data/database"

BORDER_MODE = "reflection" # reflection, replication, zeros.

CAMERA_SIGMA = 0.5 # The paper assumes a 0.5 gaussian blur is induced by the camera capture.

BASE_SIGMA = 1.6 # The paper assumes a 1.6 gaussian blur the base blur that starts in every octave, to insure consistency.

MIN_OCTAVE_SIZE = 64 # The paper does not mention this, but it is assumed that the minimum size of an octave is 64 pixels.

DOUBLING_FLAG = True # The paper assumes that the image is doubled in size before being processed.
# To increase the number of keypoints detected.

SCALE_SAMPLES = 3 # The paper assumes that there are 3 scale samples per octave. (parameter s in the paper)

TRUNCATION_FACTOR = 4 # Implementation choice to keep the blurring as close to reality as possible.

VERIFY_CHECKS = True # not in paper: run each stage's self-check after building it; the experiment runner turns this off.

DESCRIPTOR_WIDTH = 4 # n in the paper: n x n array of orientation histograms (section 6.1).

DESCRIPTOR_ORIENTATION_BINS = 8 # r in the paper: orientation bins per histogram (section 6.1).

DESCRIPTOR_UNIT_TOL = 1e-6 # Allowed deviation from unit length for a stored descriptor.

EXTREMA_BORDER = 1 # not in paper: the minimum needed for a full 3x3x3 neighbourhood.

CONTRAST_THRESHOLD = 0.03 # section 4, for pixel values in [0, 1], stated for s = 3.

CONTRAST_SCALE_WITH_S = True # not in paper: scale the threshold by (k - 1) / (2^(1/3) - 1); False keeps 0.03 for every s.

MAX_REFINEMENT_MOVES = 5 # not in paper: moves allowed before an unconverged candidate is discarded.

EDGE_RATIO = 10 # section 4.1: r, the largest allowed ratio between principal curvatures.

ORIENTATION_BINS = 36 # section 5: 10 degrees per bin.

ORIENTATION_SIGMA_FACTOR = 1.5 # section 5: window sigma = 1.5 x the keypoint scale.

ORIENTATION_PEAK_RATIO = 0.8 # section 5: extra orientations for local peaks within 80% of the highest.

ORIENTATION_RADIUS_FACTOR = 3 # not in paper: window radius = 3 x the window sigma.

DESCRIPTOR_CELL_FACTOR = 3 # not in paper: one descriptor subregion is 3 x sigma wide.

DESCRIPTOR_CLIP = 0.2 # section 6.1: cap on each unit-vector entry before renormalizing.

MATCH_RATIO = 0.8 # section 7.1: reject a match when nearest / second-nearest distance is above this.

BBF_MAX_CANDIDATES = 200 # section 7.2: Best-Bin-First stops after checking this many database points.

KDTREE_LEAF_SIZE = 1 # not in paper: one point per leaf, so "candidates checked" counts points directly.

SECOND_NEIGHBOUR_DIFFERENT_OBJECT = False # section 7.1: second neighbour must come from a different object (several images per object).

HOUGH_ORIENTATION_BIN = 30 # section 7.3: orientation bin width in degrees.

HOUGH_SCALE_FACTOR = 2 # section 7.3: each scale bin spans a factor of 2.

HOUGH_LOCATION_FRACTION = 0.25 # section 7.3: location bin = this x the training image's largest dimension x the scale.

HOUGH_MIN_VOTES = 3 # section 7.3: a bin needs at least 3 entries to be a cluster.

# Evaluation (not in paper unless stated)
EVAL_REPEATS = 3 # random transforms per image.

EVAL_SEED = 2004 # base seed; every image and repeat gets its own fixed stream.

EVAL_NOISE = 0.01 # base image noise, +-1% uniform (section 3.2).

EVAL_ELIGIBLE_RADIUS = 3 # a transformed keypoint counts only if every pixel within this many sigma is valid.

RESULTS_DIR = r"./results"