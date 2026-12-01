'''
Keypoint detection: Stage 2 finds DoG extrema (section 3.1), Stage 3 refines them (section 4), Stage 4 removes edges (section 4.1).
'''
import numpy as np

from config.config import EXTREMA_BORDER, CONTRAST_THRESHOLD, CONTRAST_SCALE_WITH_S, MAX_REFINEMENT_MOVES, EDGE_RATIO
from data.keypoint import Keypoint
from processing.pyramid import Pyramid
from processing.sigma import Sigma
import config.config as config

# The 26 neighbour offsets (dj, dy, dx) of a sample in a 3x3x3 neighbourhood.
NEIGHBOUR_OFFSETS = [(dj, dy, dx) for dj in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                     if (dj, dy, dx) != (0, 0, 0)]


class Detection:
    def __init__(self, pyramid: Pyramid, sigma: Sigma):
        '''
        Stores a built pyramid, the Sigma schedule, the searchable levels and the border.
        '''
        if not pyramid.built:
            raise RuntimeError("The pyramid has not been built yet; call build() first.")
        if not isinstance(EXTREMA_BORDER, int) or EXTREMA_BORDER < 1:
            raise ValueError("EXTREMA_BORDER must be a whole number >= 1.")
        self.pyramid = pyramid
        self.sigma = sigma
        self.searchable_levels = sigma.searchable_levels_indices()
        self.border = EXTREMA_BORDER
        self.candidates = None
        self.counts = {}
        self.refined = None
        self.refinement_counts = None
        self.final = None
        self.edge_counts = None

    # Stage 2: scale-space extrema
    @staticmethod
    def is_extremum_reference(dog_octave: np.ndarray, j: int, y: int, x: int) -> bool:
        '''
        Per-pixel reference: strictly above or below all 26 neighbours (test only).
        '''
        centre = dog_octave[j, y, x]
        is_max, is_min = True, True
        for dj, dy, dx in NEIGHBOUR_OFFSETS:
            neighbour = dog_octave[j + dj, y + dy, x + dx]
            if is_max and not centre > neighbour:
                is_max = False
            if is_min and not centre < neighbour:
                is_min = False
            if not (is_max or is_min):
                return False
        return True

    def extrema_masks(self, dog_octave: np.ndarray, j: int):
        '''
        (maxima, minima) masks of level j, comparing the interior with 26 shifted arrays.
        '''
        _, h, w = dog_octave.shape
        b = self.border
        maxima = np.zeros((h, w), dtype=bool)
        minima = np.zeros((h, w), dtype=bool)
        if h <= 2 * b or w <= 2 * b:
            return maxima, minima

        centre = dog_octave[j, b:h - b, b:w - b]
        is_max = np.ones(centre.shape, dtype=bool)
        is_min = np.ones(centre.shape, dtype=bool)
        for dj, dy, dx in NEIGHBOUR_OFFSETS:
            neighbour = dog_octave[j + dj, b + dy:h - b + dy, b + dx:w - b + dx]
            is_max &= centre > neighbour
            is_min &= centre < neighbour

        maxima[b:h - b, b:w - b] = is_max
        minima[b:h - b, b:w - b] = is_min
        return maxima, minima

    def find_extrema_in_octave(self, o: int) -> list:
        '''
        Candidate keypoints of octave o, ordered by level, then y, then x.
        '''
        dog_octave = self.pyramid.dog_octave(o)
        keypoints = []
        for j in self.searchable_levels:
            maxima, minima = self.extrema_masks(dog_octave, j)
            self.counts[(o, j)] = (int(maxima.sum()), int(minima.sum()))
            for y, x in np.argwhere(maxima | minima): # row-major: y, then x
                keypoints.append(Keypoint(o, j, int(x), int(y)))
        return keypoints

    def detect_extrema(self) -> list:
        '''
        Candidates from every octave, stored and verified.
        '''
        self.counts = {}
        candidates = []
        for o in range(self.pyramid.number_of_octaves()):
            candidates.extend(self.find_extrema_in_octave(o))
        self.candidates = candidates
        if config.VERIFY_CHECKS:
            self.verify_extrema(candidates)
        return candidates

    def extrema_counts(self) -> dict:
        '''
        Maxima, minima and totals per (octave, level), per octave, and overall.
        '''
        if self.candidates is None:
            raise RuntimeError("No candidates yet; call detect_extrema() first.")
        per_level = {key: {"maxima": mx, "minima": mn, "total": mx + mn} for key, (mx, mn) in sorted(self.counts.items())}
        per_octave = {}
        for (o, _), c in per_level.items():
            entry = per_octave.setdefault(o, {"maxima": 0, "minima": 0, "total": 0})
            for name in entry:
                entry[name] += c[name]
        overall = {name: sum(c[name] for c in per_octave.values()) for name in ("maxima", "minima", "total")}
        return {"per_level": per_level, "per_octave": per_octave, "overall": overall}

    def verify_extrema(self, keypoints: list):
        '''
        Checks candidates and raises an error naming the failed check.
        '''
        def fail(check, kp):
            raise ValueError(f"Extrema check failed: {check} for {kp!r}.")

        low, high = self.searchable_levels[0], self.searchable_levels[-1]
        b = self.border
        seen = set()
        for kp in keypoints:
            # 1. Level is searchable (1 to s).
            if not low <= kp.level <= high:
                fail(f"level outside [{low}, {high}]", kp)

            # 2. At least the border away from every edge.
            h, w = self.pyramid.octave_shape(kp.octave)
            if not (b <= kp.x <= w - 1 - b and b <= kp.y <= h - 1 - b):
                fail(f"position closer than {b} pixel(s) to the edge of a {w}x{h} octave", kp)

            # 3. No duplicates.
            key = (kp.octave, kp.level, kp.x, kp.y)
            if key in seen:
                fail("duplicate candidate", kp)
            seen.add(key)

            # 4. Passes the literal per-pixel test.
            if not self.is_extremum_reference(self.pyramid.dog_octave(kp.octave), kp.level, kp.y, kp.x):
                fail("not a strict extremum of its 26 neighbours", kp)

    # Stage 3: sub-pixel refinement and contrast threshold
    def contrast_threshold(self) -> float:
        '''
        0.03 * (k - 1) / (2^(1/3) - 1): exactly 0.03 at s = 3 (the s scaling is our extension, switchable).
        '''
        if not CONTRAST_SCALE_WITH_S:
            return CONTRAST_THRESHOLD
        return CONTRAST_THRESHOLD * self.sigma.dog_factor() / (2 ** (1 / 3) - 1)

    @staticmethod
    def derivatives(dog_octave: np.ndarray, level: int, y: int, x: int):
        '''
        (gradient, Hessian) from the 3x3x3 cube, axis order (x, y, level).
        '''
        c = dog_octave[level - 1:level + 2, y - 1:y + 2, x - 1:x + 2] # indexed [level, y, x]
        centre = c[1, 1, 1]

        dx = (c[1, 1, 2] - c[1, 1, 0]) / 2
        dy = (c[1, 2, 1] - c[1, 0, 1]) / 2
        ds = (c[2, 1, 1] - c[0, 1, 1]) / 2

        dxx = c[1, 1, 2] - 2 * centre + c[1, 1, 0]
        dyy = c[1, 2, 1] - 2 * centre + c[1, 0, 1]
        dss = c[2, 1, 1] - 2 * centre + c[0, 1, 1]
        dxy = (c[1, 2, 2] - c[1, 0, 2] - c[1, 2, 0] + c[1, 0, 0]) / 4
        dxs = (c[2, 1, 2] - c[2, 1, 0] - c[0, 1, 2] + c[0, 1, 0]) / 4
        dys = (c[2, 2, 1] - c[2, 0, 1] - c[0, 2, 1] + c[0, 0, 1]) / 4

        gradient = np.array([dx, dy, ds])
        hessian = np.array([[dxx, dxy, dxs],
                            [dxy, dyy, dys],
                            [dxs, dys, dss]])
        return gradient, hessian

    @staticmethod
    def solve_offset(gradient: np.ndarray, hessian: np.ndarray):
        '''
        x_hat = -H^-1 grad (equation 3), or None if H is singular or the result isn't finite.
        '''
        try:
            offset = -np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(offset)):
            return None
        return offset

    def _in_valid_range(self, o: int, level: int, y: int, x: int) -> bool:
        h, w = self.pyramid.octave_shape(o)
        b = self.border
        return (self.searchable_levels[0] <= level <= self.searchable_levels[-1]
                and b <= x <= w - 1 - b and b <= y <= h - 1 - b)

    def _refine_with_outcome(self, keypoint: Keypoint):
        '''
        (refined keypoint or None, outcome name); the input keypoint is left unchanged.
        '''
        o = keypoint.octave
        dog_octave = self.pyramid.dog_octave(o)
        level, y, x = keypoint.level, keypoint.y, keypoint.x

        for _ in range(MAX_REFINEMENT_MOVES + 1): # first try plus up to MAX moves
            gradient, hessian = self.derivatives(dog_octave, level, y, x)
            offset = self.solve_offset(gradient, hessian)
            if offset is None:
                return None, "singular"

            if np.all(np.abs(offset) <= 0.5):
                contrast = dog_octave[level, y, x] + 0.5 * gradient @ offset
                refined = Keypoint(o, level, x, y)
                refined.set_refinement(x, y, level, offset[0], offset[1], offset[2], contrast)
                return refined, "converged"

            step = (np.sign(offset) * np.floor(np.abs(offset) + 0.5)).astype(int) # round halves away from 0
            x, y, level = x + step[0], y + step[1], level + step[2]
            if not self._in_valid_range(o, level, y, x):
                return None, "out_of_range"

        return None, "not_converged"

    def refine_candidate(self, keypoint: Keypoint):
        '''
        Refined copy of the candidate, or None if it is discarded.
        '''
        return self._refine_with_outcome(keypoint)[0]

    def passes_contrast(self, keypoint: Keypoint) -> bool:
        '''
        True if |D(x_hat)| >= the contrast threshold (raw DoG values).
        '''
        return abs(keypoint.contrast) >= self.contrast_threshold()

    def refine_and_threshold(self, candidates: list = None):
        '''
        (kept keypoints, outcome counts) after refinement, contrast test and duplicate removal.
        '''
        if candidates is None:
            if self.candidates is None:
                raise RuntimeError("No candidates yet; call detect_extrema() first.")
            candidates = self.candidates

        counts = {"candidates": len(candidates), "singular": 0, "out_of_range": 0, "not_converged": 0,
                  "low_contrast": 0, "duplicate": 0, "kept": 0}
        kept, seen = [], set()
        for candidate in candidates:
            refined, outcome = self._refine_with_outcome(candidate)
            if refined is None:
                counts[outcome] += 1
                continue
            if not self.passes_contrast(refined):
                counts["low_contrast"] += 1
                continue
            key = (refined.octave, refined.level, refined.x, refined.y)
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            kept.append(refined)
        counts["kept"] = len(kept)

        if config.VERIFY_CHECKS:
            self.verify_refinement(kept)
        self.refined = kept
        self.refinement_counts = counts
        return kept, counts

    def verify_refinement(self, keypoints: list, tol: float = 1e-12):
        '''
        Checks refined keypoints and raises an error naming the failed check.
        '''
        def fail(check, kp):
            raise ValueError(f"Refinement check failed: {check} for {kp!r}.")

        threshold = self.contrast_threshold()
        seen = set()
        for kp in keypoints:
            # 1. Refined, with offsets of at most 0.5.
            if not kp.is_refined():
                fail("not refined", kp)
            stored = np.array([kp.refined_x - kp.x, kp.refined_y - kp.y, kp.refined_level - kp.level])
            if np.any(np.abs(stored) > 0.5 + tol):
                fail(f"offset {stored} larger than 0.5", kp)

            # 2. Final sample inside the valid range.
            if not self._in_valid_range(kp.octave, kp.level, kp.y, kp.x):
                fail("final sample outside the valid levels or too close to the edge", kp)

            # 3. Contrast passes the threshold.
            if abs(kp.contrast) < threshold:
                fail(f"|contrast| below {threshold}", kp)

            # 4. No duplicates.
            key = (kp.octave, kp.level, kp.x, kp.y)
            if key in seen:
                fail("duplicate final sample", kp)
            seen.add(key)

            # 5. Stored offset and contrast match a fresh recomputation.
            dog_octave = self.pyramid.dog_octave(kp.octave)
            gradient, hessian = self.derivatives(dog_octave, kp.level, kp.y, kp.x)
            offset = self.solve_offset(gradient, hessian)
            if offset is None:
                fail("Hessian singular at the final sample", kp)
            contrast = dog_octave[kp.level, kp.y, kp.x] + 0.5 * gradient @ offset
            if not (np.allclose(offset, stored, rtol=0, atol=1e-9) and abs(contrast - kp.contrast) <= 1e-9):
                fail(f"recomputed offset {offset} / contrast {contrast} differ from stored", kp)

    # Stage 4: edge response elimination
    @staticmethod
    def edge_threshold() -> float:
        '''
        (r + 1)^2 / r: 12.1 for r = 10.
        '''
        return (EDGE_RATIO + 1) ** 2 / EDGE_RATIO

    def spatial_hessian(self, keypoint: Keypoint):
        '''
        (D_xx, D_yy, D_xy) at the keypoint's final sample, from Stage 3's derivatives.
        '''
        _, hessian = self.derivatives(self.pyramid.dog_octave(keypoint.octave), keypoint.level, keypoint.y, keypoint.x)
        return hessian[0, 0], hessian[1, 1], hessian[0, 1]

    @staticmethod
    def curvature_ratio(dxx: float, dyy: float, dxy: float):
        '''
        Tr^2 / Det, or None when Det <= 0.
        '''
        det = dxx * dyy - dxy * dxy
        if det <= 0:
            return None
        return (dxx + dyy) ** 2 / det

    @staticmethod
    def edge_outcome(dxx: float, dyy: float, dxy: float) -> str:
        '''
        "negative_det", "zero_det", "ratio_too_high" or "kept".
        '''
        trace = dxx + dyy
        det = dxx * dyy - dxy * dxy
        if det < 0:
            return "negative_det"
        if det == 0:
            return "zero_det"
        # r * Tr^2 < (r + 1)^2 * Det is Tr^2 / Det < (r + 1)^2 / r without dividing.
        if not EDGE_RATIO * trace * trace < (EDGE_RATIO + 1) ** 2 * det:
            return "ratio_too_high"
        return "kept"

    def passes_edge_test(self, keypoint: Keypoint) -> bool:
        '''
        True if Det > 0 and Tr^2 / Det < (r + 1)^2 / r (strict).
        '''
        return self.edge_outcome(*self.spatial_hessian(keypoint)) == "kept"

    def eliminate_edges(self, keypoints: list = None):
        '''
        (kept keypoints, outcome counts) after the edge test.
        '''
        if keypoints is None:
            if self.refined is None:
                raise RuntimeError("No refined keypoints yet; call refine_and_threshold() first.")
            keypoints = self.refined

        counts = {"input": len(keypoints), "negative_det": 0, "zero_det": 0, "ratio_too_high": 0, "kept": 0}
        kept = []
        for kp in keypoints:
            outcome = self.edge_outcome(*self.spatial_hessian(kp))
            counts[outcome] += 1
            if outcome == "kept":
                kept.append(kp)

        if counts["negative_det"] + counts["zero_det"] + counts["ratio_too_high"] + counts["kept"] != counts["input"]:
            raise ValueError(f"Edge counts do not add up: {counts}.")
        if config.VERIFY_CHECKS:
            self.verify_edges(kept)
        self.final = kept
        self.edge_counts = counts
        return kept, counts

    def verify_edges(self, keypoints: list):
        '''
        Checks edge-tested keypoints and raises an error naming the failed check.
        '''
        def fail(check, kp):
            raise ValueError(f"Edge check failed: {check} for {kp!r}.")

        threshold = self.edge_threshold()
        seen = set()
        for kp in keypoints:
            if not kp.is_refined():
                fail("not refined", kp)
            ratio = self.curvature_ratio(*self.spatial_hessian(kp))
            if ratio is None:
                fail("determinant <= 0", kp)
            if not ratio < threshold:
                fail(f"curvature ratio {ratio} not below {threshold}", kp)
            key = (kp.octave, kp.level, kp.x, kp.y)
            if key in seen:
                fail("duplicate final sample", kp)
            seen.add(key)

    # Convenience
    def run(self):
        '''
        Stages 2 to 4; returns (final keypoints, counts after each stage).
        '''
        candidates = self.detect_extrema()
        refined, refinement_counts = self.refine_and_threshold(candidates)
        final, edge_counts = self.eliminate_edges(refined)
        counts = {"candidates": len(candidates), "after_contrast": len(refined), "after_edges": len(final),
                  "refinement": refinement_counts, "edges": edge_counts}
        return final, counts
