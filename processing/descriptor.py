'''
Keypoint descriptor: Stage 6 (Lowe 2004, sections 6.1 and 6.2).
'''
import numpy as np

import config.config as config
from data.keypoint import Keypoint
from processing.gradient import Gradient
from processing.sigma import Sigma

TWO_PI = 2 * np.pi
VERIFY_SAMPLE = 50 # keypoints whose descriptors verify_descriptors recomputes


class Descriptor:
    def __init__(self, gradient: Gradient, sigma: Sigma):
        '''
        Stores built gradients and the Sigma schedule.
        '''
        if not gradient.built:
            raise RuntimeError("The gradients have not been built yet; call build() first.")
        self.gradient = gradient
        self.sigma = sigma
        self.described = None
        self.counts = None

    # Geometry
    def window_geometry(self, keypoint: Keypoint):
        '''
        (sigma, cell width w, Gaussian sigma_g, pixel radius), all in octave pixels.
        '''
        n = config.DESCRIPTOR_WIDTH
        sigma = self.sigma.sigma_at_level_in_octave_pixels(keypoint.refined_level)
        w = config.DESCRIPTOR_CELL_FACTOR * sigma
        sigma_g = n * w / 2
        radius = np.sqrt(2) * (n / 2 + 0.5) * w
        return sigma, w, sigma_g, radius

    def _window(self, keypoint: Keypoint):
        '''
        ((u, v, phi, weight), number of contributing positions that fell outside the image).
        '''
        if not keypoint.has_orientation():
            raise RuntimeError("Cannot describe a keypoint that has no orientation.")
        n = config.DESCRIPTOR_WIDTH
        level = keypoint.nearest_gaussian_level()
        m_img = self.gradient.magnitude_level(keypoint.octave, level)
        theta_img = self.gradient.orientation_level(keypoint.octave, level)
        h, w_img = m_img.shape
        _, w, _, radius = self.window_geometry(keypoint)
        rx, ry, theta = keypoint.refined_x, keypoint.refined_y, keypoint.orientation

        # Every whole pixel within the radius, before clipping to the image.
        ys, xs = np.mgrid[int(np.ceil(ry - radius)):int(np.floor(ry + radius)) + 1,
                          int(np.ceil(rx - radius)):int(np.floor(rx + radius)) + 1]
        dx, dy = xs - rx, ys - ry
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        u = (cos_t * dx + sin_t * dy) / w
        v = (-sin_t * dx + cos_t * dy) / w
        limit = n / 2 + 0.5
        valid = (dx * dx + dy * dy <= radius * radius) & (np.abs(u) < limit) & (np.abs(v) < limit)
        inside = (xs >= 0) & (xs < w_img) & (ys >= 0) & (ys < h)
        skipped = int(np.count_nonzero(valid & ~inside))
        keep = valid & inside

        yk, xk = ys[keep], xs[keep]
        u, v = u[keep], v[keep]
        phi = np.mod(theta_img[yk, xk] - theta, TWO_PI)
        phi = np.where(phi >= TWO_PI, 0.0, phi)
        weight = m_img[yk, xk] * np.exp(-(u * u + v * v) / (2 * (n / 2) ** 2)) # sigma_g = n/2 cells
        return (u, v, phi, weight), skipped

    def window_samples(self, keypoint: Keypoint):
        '''
        (u, v, phi, weight) per pixel, in cell units of the rotated keypoint frame.
        '''
        return self._window(keypoint)[0]

    # Histogram and vector
    @staticmethod
    def accumulate(samples) -> np.ndarray:
        '''
        (n, n, r) histogram by trilinear interpolation; orientation wraps, out-of-range cells are dropped.
        '''
        n, r = config.DESCRIPTOR_WIDTH, config.DESCRIPTOR_ORIENTATION_BINS
        u, v, phi, weight = samples
        col = u + n / 2 - 0.5 # bin centres at -1.5, -0.5, 0.5, 1.5 cells -> 0..n-1
        row = v + n / 2 - 0.5
        ori = phi / (TWO_PI / r) # bin centres at 0, 45, ... degrees -> 0..r-1

        r0, c0, o0 = np.floor(row).astype(int), np.floor(col).astype(int), np.floor(ori).astype(int)
        dr, dc, do = row - r0, col - c0, ori - o0

        indices, weights = [], []
        for ri, wr in ((r0, 1 - dr), (r0 + 1, dr)):
            for ci, wc in ((c0, 1 - dc), (c0 + 1, dc)):
                for oi, wo in ((o0, 1 - do), (o0 + 1, do)):
                    ok = (ri >= 0) & (ri < n) & (ci >= 0) & (ci < n)
                    indices.append(((ri * n + ci) * r + oi % r)[ok])
                    weights.append((weight * wr * wc * wo)[ok])
        flat = np.bincount(np.concatenate(indices), weights=np.concatenate(weights), minlength=n * n * r)
        return flat.reshape(n, n, r)

    @staticmethod
    def normalize(raw: np.ndarray):
        '''
        Flatten (row, column, orientation), unit length, cap at 0.2, unit length again; None if all zero.
        '''
        vector = np.asarray(raw, dtype=np.float64).ravel()
        norm = np.linalg.norm(vector)
        if norm == 0:
            return None
        vector = np.minimum(vector / norm, config.DESCRIPTOR_CLIP)
        return vector / np.linalg.norm(vector)

    # Keypoints
    def _describe(self, keypoint: Keypoint):
        samples, skipped = self._window(keypoint)
        vector = self.normalize(self.accumulate(samples))
        if vector is None:
            return None, skipped
        described = keypoint.with_orientation(keypoint.orientation)
        described.set_descriptor(vector)
        return described, skipped

    def compute_descriptor(self, keypoint: Keypoint):
        '''
        New keypoint with the descriptor set, or None if the vector is all zero.
        '''
        return self._describe(keypoint)[0]

    def describe_all(self, keypoints: list):
        '''
        (described keypoints, counts) for a list of oriented keypoints.
        '''
        counts = {"input": len(keypoints), "dropped": 0, "edge_skipped": 0, "output": 0}
        described = []
        for kp in keypoints:
            new, skipped = self._describe(kp)
            if skipped:
                counts["edge_skipped"] += 1
            if new is None:
                counts["dropped"] += 1
                continue
            described.append(new)
        counts["output"] = len(described)

        if config.VERIFY_CHECKS:
            self.verify_descriptors(described)
        self.described = described
        self.counts = counts
        return described, counts

    def verify_descriptors(self, keypoints: list):
        '''
        Checks descriptors and raises an error naming the failed check.
        '''
        def fail(check, kp):
            raise ValueError(f"Descriptor check failed: {check} for {kp!r}.")

        length = config.DESCRIPTOR_ORIENTATION_BINS * config.DESCRIPTOR_WIDTH ** 2
        for kp in keypoints:
            d = kp.descriptor
            if d is None or d.shape != (length,):
                fail(f"descriptor missing or not of length {length}", kp)
            if abs(np.linalg.norm(d) - 1) > config.DESCRIPTOR_UNIT_TOL:
                fail(f"norm {np.linalg.norm(d)} is not 1", kp)
            if d.min() < 0:
                fail("negative entry", kp)

        step = max(1, len(keypoints) // VERIFY_SAMPLE)
        for kp in keypoints[::step]:
            fresh = self.normalize(self.accumulate(self.window_samples(kp)))
            if fresh is None or not np.array_equal(fresh, kp.descriptor):
                fail("recomputed descriptor differs from the stored one", kp)
