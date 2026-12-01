'''
Gradient magnitude and orientation of every Gaussian level (Lowe 2004, section 5). y is the row, growing downward.
'''
import math
import numpy as np

from processing.pyramid import Pyramid
from utils.maths import Border
import config.config as config

TWO_PI = 2 * np.pi
VERIFY_TOL = 1e-12


class Gradient:
    def __init__(self, pyramid: Pyramid):
        '''
        Stores a built pyramid; computes nothing yet.
        '''
        if not pyramid.built:
            raise RuntimeError("The pyramid has not been built yet; call build() first.")
        self.pyramid = pyramid
        self.magnitude_stack = []
        self.orientation_stack = []
        self.built = False

    # Formulas
    @staticmethod
    def differences(image: np.ndarray):
        '''
        dx = L(x+1, y) - L(x-1, y) and dy = L(x, y+1) - L(x, y-1), padded by the configured border mode.
        '''
        padded = Border.pad_configured(matrix=image, kernel_size=3) # pads by 1
        dx = padded[1:-1, 2:] - padded[1:-1, :-2] # columns
        dy = padded[2:, 1:-1] - padded[:-2, 1:-1] # rows
        return dx, dy

    @staticmethod
    def magnitude(dx, dy):
        '''
        sqrt(dx^2 + dy^2).
        '''
        return np.sqrt(dx * dx + dy * dy)

    @staticmethod
    def orientation(dx, dy):
        '''
        atan2(dy, dx) wrapped into [0, 2pi).
        '''
        theta = np.mod(np.arctan2(dy, dx), TWO_PI)
        return np.where(theta >= TWO_PI, 0.0, theta)

    @staticmethod
    def compute_level(image: np.ndarray):
        '''
        (m, theta) of one image.
        '''
        dx, dy = Gradient.differences(image)
        return Gradient.magnitude(dx, dy), Gradient.orientation(dx, dy)

    # Building
    def build(self):
        '''
        m and theta for every Gaussian level of every octave, stored read-only, then verified.
        '''
        self.magnitude_stack = []
        self.orientation_stack = []
        for o in range(self.pyramid.number_of_octaves()):
            gaussian_octave = self.pyramid.gaussian_octave(o)
            m = np.empty_like(gaussian_octave)
            theta = np.empty_like(gaussian_octave)
            for i in range(gaussian_octave.shape[0]):
                m[i], theta[i] = self.compute_level(gaussian_octave[i])
            m.setflags(write=False)
            theta.setflags(write=False)
            self.magnitude_stack.append(m)
            self.orientation_stack.append(theta)
        self.built = True
        if config.VERIFY_CHECKS:
            self.verify_gradients()

    # Accessors
    def _check_octave(self, o: int):
        if not self.built:
            raise RuntimeError("The gradients have not been built yet; call build() first.")
        if not 0 <= o < len(self.magnitude_stack):
            raise IndexError(f"Octave index {o} is out of range [0, {len(self.magnitude_stack) - 1}].")

    def _check_level(self, stack: np.ndarray, i: int):
        if not 0 <= i < stack.shape[0]:
            raise IndexError(f"Level {i} is out of range [0, {stack.shape[0] - 1}].")

    def magnitude_octave(self, o: int) -> np.ndarray:
        '''
        3D magnitude stack of octave o.
        '''
        self._check_octave(o)
        return self.magnitude_stack[o]

    def orientation_octave(self, o: int) -> np.ndarray:
        '''
        3D orientation stack of octave o.
        '''
        self._check_octave(o)
        return self.orientation_stack[o]

    def magnitude_level(self, o: int, i: int) -> np.ndarray:
        '''
        Magnitude of Gaussian level i in octave o.
        '''
        stack = self.magnitude_octave(o)
        self._check_level(stack, i)
        return stack[i]

    def orientation_level(self, o: int, i: int) -> np.ndarray:
        '''
        Orientation of Gaussian level i in octave o.
        '''
        stack = self.orientation_octave(o)
        self._check_level(stack, i)
        return stack[i]

    # Verification
    def verify_gradients(self):
        '''
        Checks the stored gradients and raises an error naming the failed check.
        '''
        def fail(check):
            raise ValueError(f"Gradient check failed: {check}.")

        n = self.pyramid.number_of_octaves()
        if len(self.magnitude_stack) != n or len(self.orientation_stack) != n:
            fail(f"octave count {len(self.magnitude_stack)}/{len(self.orientation_stack)}, expected {n}")

        for o in range(n):
            g = self.pyramid.gaussian_octave(o)
            m, theta = self.magnitude_stack[o], self.orientation_stack[o]

            # 1. Shapes match the pyramid.
            if m.shape != g.shape or theta.shape != g.shape:
                fail(f"octave {o} shapes {m.shape}/{theta.shape}, expected {g.shape}")

            # 2. m >= 0 and theta in [0, 2pi).
            if m.min() < 0:
                fail(f"octave {o} has a negative magnitude {m.min()}")
            if theta.min() < 0 or theta.max() >= TWO_PI:
                fail(f"octave {o} orientation in [{theta.min()}, {theta.max()}], outside [0, 2pi)")

        # 3. Recomputing one level gives exactly the stored values.
        o, i = n - 1, self.pyramid.sigma.downsample_level()
        m_new, theta_new = self.compute_level(self.pyramid.gaussian_level(o, i))
        if not (np.array_equal(m_new, self.magnitude_stack[o][i]) and np.array_equal(theta_new, self.orientation_stack[o][i])):
            fail(f"recomputing octave {o} level {i} does not match the stored values")

        # 4. A few interior pixels match the literal formula.
        L = self.pyramid.gaussian_level(0, 0)
        h, w = L.shape
        for y, x in ((1, 1), (h // 2, w // 2), (h - 2, w - 2), (1, w - 2), (h - 2, 1)):
            dx = float(L[y, x + 1]) - float(L[y, x - 1])
            dy = float(L[y + 1, x]) - float(L[y - 1, x])
            m_hand = math.sqrt(dx * dx + dy * dy)
            theta_hand = math.atan2(dy, dx) % (2 * math.pi)
            theta_hand = 0.0 if theta_hand >= 2 * math.pi else theta_hand
            m_stored, theta_stored = self.magnitude_stack[0][0, y, x], self.orientation_stack[0][0, y, x]
            angle_diff = abs((theta_stored - theta_hand + math.pi) % (2 * math.pi) - math.pi)
            if abs(m_stored - m_hand) > VERIFY_TOL or angle_diff > VERIFY_TOL:
                fail(f"pixel (x={x}, y={y}) stored (m={m_stored}, theta={theta_stored}) vs formula (m={m_hand}, theta={theta_hand})")
