'''
Coordinate conversions between octave pixels and original-image pixels. Positions are (x, y) = (column, row).
Pixel i has its centre at coordinate i in every grid (matches scikit-image's resize).
'''
import numpy as np

from processing.sigma import Sigma
import config.config as config

VERIFY_TOL = 1e-9
VERIFY_OCTAVES = 6 # octaves covered by the self-check


class Bookkeeping:
    def __init__(self, sigma: Sigma):
        '''
        Stores the Sigma schedule and verifies the conversions.
        '''
        self.sigma = sigma
        if config.VERIFY_CHECKS:
            self.verify_bookkeeping()

    def position_offset(self) -> float:
        '''
        0.5 / u - 0.5: -0.25 with doubling, 0 without.
        '''
        return 0.5 / self.sigma.upsample_factor() - 0.5

    def octave_to_original_position(self, o: int, x, y):
        '''
        factor(o) * position + offset, for single values or arrays.
        '''
        factor = self.sigma.octave_to_original_factor(o)
        offset = self.position_offset()
        return factor * np.asarray(x, dtype=np.float64) + offset, factor * np.asarray(y, dtype=np.float64) + offset

    def original_to_octave_position(self, o: int, x, y):
        '''
        Inverse of octave_to_original_position.
        '''
        factor = self.sigma.octave_to_original_factor(o)
        offset = self.position_offset()
        return (np.asarray(x, dtype=np.float64) - offset) / factor, (np.asarray(y, dtype=np.float64) - offset) / factor

    def octave_to_original_length(self, o: int, d):
        '''
        Length times factor(o), no offset.
        '''
        return np.asarray(d, dtype=np.float64) * self.sigma.octave_to_original_factor(o)

    def octave_to_original_scale(self, o: int, level):
        '''
        Blur sigma of (octave, level) in original pixels.
        '''
        return self.sigma.sigma_in_original_pixels(o, level)

    def keypoint_to_original(self, keypoint):
        '''
        (x, y, sigma, orientation) in original pixels; a list of keypoints gives arrays.
        '''
        if isinstance(keypoint, (list, tuple)):
            converted = [self.keypoint_to_original(k) for k in keypoint]
            if not converted:
                empty = np.zeros(0)
                return empty, empty.copy(), empty.copy(), empty.copy()
            xs, ys, sigmas, thetas = zip(*converted)
            thetas = [np.nan if t is None else t for t in thetas]
            return np.array(xs), np.array(ys), np.array(sigmas), np.array(thetas)

        if not keypoint.is_refined():
            raise RuntimeError("Cannot convert a keypoint that has not been refined.")
        x, y = self.octave_to_original_position(keypoint.octave, keypoint.refined_x, keypoint.refined_y)
        sigma = self.octave_to_original_scale(keypoint.octave, keypoint.refined_level)
        return float(x), float(y), float(sigma), keypoint.orientation

    def verify_bookkeeping(self):
        '''
        Checks the conversions and raises an error naming the failed check.
        '''
        def fail(check, got, expected):
            raise ValueError(f"Bookkeeping check failed: {check} (got {got}, expected {expected}).")

        def close(a, b):
            return np.allclose(a, b, rtol=VERIFY_TOL, atol=VERIFY_TOL)

        u = self.sigma.upsample_factor()
        rng = np.random.default_rng(0)

        # 1. Round trip original -> octave -> original for random sub-pixel points.
        for o in range(VERIFY_OCTAVES):
            px, py = rng.uniform(-0.5, 1000, 50), rng.uniform(-0.5, 1000, 50)
            bx, by = self.octave_to_original_position(o, *self.original_to_octave_position(o, px, py))
            if not (close(bx, px) and close(by, py)):
                fail(f"round trip in octave {o}", np.abs(np.r_[bx - px, by - py]).max(), 0)

        # 2. Known positions for the active upsample factor.
        j = np.arange(10, dtype=np.float64)
        for o in range(VERIFY_OCTAVES):
            if u == 2:
                expected = (2 ** o) / 2 * j - 0.25 # octave 0 pixel 0 -> -0.25, octave 1 j -> j - 0.25, ...
            else:
                expected = (2 ** o) * j # exact, no offset
            gx, gy = self.octave_to_original_position(o, j, j)
            if not (close(gx, expected) and close(gy, expected)):
                fail(f"known positions in octave {o} (u={u})", gx[:3], expected[:3])

        # 3. Lengths get the factor only.
        for o in range(VERIFY_OCTAVES):
            got = self.octave_to_original_length(o, 1)
            expected = self.sigma.octave_to_original_factor(o)
            if not close(got, expected):
                fail(f"length of 1 in octave {o}", got, expected)

        # 4. Base scale is sigma_0 / u (0.8 with doubling, 1.6 without for sigma_0 = 1.6).
        got = self.octave_to_original_scale(0, 0)
        expected = self.sigma.sigma_zero / u
        if not close(got, expected):
            fail("scale of octave 0, level 0", got, expected)
