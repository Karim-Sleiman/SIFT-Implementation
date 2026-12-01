'''
Orientation assignment: Stage 5 (Lowe 2004, section 5).
'''
import numpy as np

from config.config import ORIENTATION_BINS, ORIENTATION_SIGMA_FACTOR, ORIENTATION_PEAK_RATIO, ORIENTATION_RADIUS_FACTOR
from data.keypoint import Keypoint
from processing.gradient import Gradient
from processing.sigma import Sigma
import config.config as config

TWO_PI = 2 * np.pi
VERIFY_SAMPLE = 50 # keypoints whose histograms verify_orientations rebuilds
VERIFY_TOL = 1e-9


class Orientation:
    def __init__(self, gradient: Gradient, sigma: Sigma):
        '''
        Stores built gradients and the Sigma schedule.
        '''
        if not gradient.built:
            raise RuntimeError("The gradients have not been built yet; call build() first.")
        self.gradient = gradient
        self.sigma = sigma
        self.oriented = None
        self.counts = None

    def keypoint_scale(self, keypoint: Keypoint) -> float:
        '''
        Keypoint sigma in octave pixels, from the refined level.
        '''
        return self.sigma.sigma_at_level_in_octave_pixels(keypoint.refined_level)

    def window_samples(self, keypoint: Keypoint):
        '''
        (m, theta, weight) of every pixel within the window around the refined position.
        '''
        if not keypoint.is_refined():
            raise RuntimeError("Cannot orient a keypoint that has not been refined.")
        level = keypoint.nearest_gaussian_level()
        m_img = self.gradient.magnitude_level(keypoint.octave, level)
        theta_img = self.gradient.orientation_level(keypoint.octave, level)
        h, w = m_img.shape

        sigma_w = ORIENTATION_SIGMA_FACTOR * self.keypoint_scale(keypoint)
        radius = ORIENTATION_RADIUS_FACTOR * sigma_w
        rx, ry = keypoint.refined_x, keypoint.refined_y

        # Whole pixels in the bounding box, clipped to the image (pixels outside are skipped).
        x0, x1 = max(int(np.ceil(rx - radius)), 0), min(int(np.floor(rx + radius)), w - 1)
        y0, y1 = max(int(np.ceil(ry - radius)), 0), min(int(np.floor(ry + radius)), h - 1)
        if x0 > x1 or y0 > y1:
            empty = np.zeros(0)
            return empty, empty.copy(), empty.copy()
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        d2 = (xs - rx) ** 2 + (ys - ry) ** 2
        inside = d2 <= radius * radius

        m = m_img[ys[inside], xs[inside]]
        theta = theta_img[ys[inside], xs[inside]]
        weight = m * np.exp(-d2[inside] / (2 * sigma_w * sigma_w))
        return m, theta, weight

    @staticmethod
    def build_histogram(samples) -> np.ndarray:
        '''
        36-bin histogram; bin i covers [10i, 10(i+1)) degrees, each sample adds its weight to one bin.
        '''
        _, theta, weight = samples
        bins = np.minimum((theta / (TWO_PI / ORIENTATION_BINS)).astype(int), ORIENTATION_BINS - 1) # guard float rounding at 2pi
        return np.bincount(bins, weights=weight, minlength=ORIENTATION_BINS).astype(np.float64)

    @staticmethod
    def find_peaks(histogram: np.ndarray) -> list:
        '''
        Highest bin, then every other strict local peak (wrap-around) >= 0.8 x the highest, by height.
        '''
        top = int(np.argmax(histogram))
        highest = histogram[top]
        if highest <= 0:
            return []
        left, right = np.roll(histogram, 1), np.roll(histogram, -1)
        local = (histogram > left) & (histogram > right) & (histogram >= ORIENTATION_PEAK_RATIO * highest)
        others = [int(i) for i in np.flatnonzero(local) if i != top]
        others.sort(key=lambda i: -histogram[i])
        return [top] + others

    @staticmethod
    def interpolate_peak(histogram: np.ndarray, i: int) -> float:
        '''
        Parabola vertex through bins i-1, i, i+1 (wrap-around), as an angle in [0, 2pi).
        '''
        n = len(histogram)
        hl, hc, hr = histogram[(i - 1) % n], histogram[i], histogram[(i + 1) % n]
        denominator = hl - 2 * hc + hr
        delta = 0.0 if denominator == 0 else 0.5 * (hl - hr) / denominator
        delta = min(max(delta, -0.5), 0.5)
        angle = ((i + 0.5 + delta) * TWO_PI / n) % TWO_PI
        return 0.0 if angle >= TWO_PI else angle

    def peak_angles(self, keypoint: Keypoint) -> list:
        '''
        Interpolated angles of the keypoint's histogram peaks, highest first.
        '''
        histogram = self.build_histogram(self.window_samples(keypoint))
        return [self.interpolate_peak(histogram, i) for i in self.find_peaks(histogram)]

    def assign_orientations(self, keypoint: Keypoint) -> list:
        '''
        One new keypoint per peak, highest first; the input is left unchanged.
        '''
        return [keypoint.with_orientation(angle) for angle in self.peak_angles(keypoint)]

    def assign_all(self, keypoints: list):
        '''
        (oriented keypoints, counts) for a list of refined keypoints.
        '''
        counts = {"input": len(keypoints), "multiple": 0, "dropped": 0, "output": 0}
        oriented = []
        for kp in keypoints:
            new = self.assign_orientations(kp)
            if not new:
                counts["dropped"] += 1
            elif len(new) > 1:
                counts["multiple"] += 1
            oriented.extend(new)
        counts["output"] = len(oriented)

        if config.VERIFY_CHECKS:
            self.verify_orientations(oriented)
        self.oriented = oriented
        self.counts = counts
        return oriented, counts

    def verify_orientations(self, keypoints: list):
        '''
        Checks orientations and raises an error naming the failed check.
        '''
        def fail(check, kp):
            raise ValueError(f"Orientation check failed: {check} for {kp!r}.")

        # 1. Every orientation is set and in [0, 2pi).
        for kp in keypoints:
            if not kp.has_orientation() or not 0 <= kp.orientation < TWO_PI:
                fail("orientation missing or outside [0, 2pi)", kp)

        # 2. For a sample, the angle comes from a histogram peak >= 0.8 x the highest.
        step = max(1, len(keypoints) // VERIFY_SAMPLE)
        for kp in keypoints[::step]:
            histogram = self.build_histogram(self.window_samples(kp))
            peaks = self.find_peaks(histogram)
            angles = np.array([self.interpolate_peak(histogram, i) for i in peaks])
            if len(angles) == 0:
                fail("empty histogram", kp)
            diff = np.abs(np.mod(angles - kp.orientation + np.pi, TWO_PI) - np.pi)
            j = int(np.argmin(diff))
            if diff[j] > VERIFY_TOL:
                fail("orientation does not match any histogram peak", kp)
            if histogram[peaks[j]] < ORIENTATION_PEAK_RATIO * histogram.max():
                fail("orientation comes from a peak below 0.8 x the highest", kp)
