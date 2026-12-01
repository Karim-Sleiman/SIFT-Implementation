'''
Gaussian and Difference-of-Gaussian scale-space pyramid (Lowe 2004, section 3).
'''
import numpy as np

from processing.preprocessing import preprocess
from processing.sigma import Sigma
from utils.maths import Matrix
import config.config as config

RANGE_TOL = 1e-12 # float noise allowed around [0, 1]

class Pyramid:
    def __init__(self, image: np.ndarray, sigma: Sigma):
        '''
        Stores the preprocessed (not doubled) image and the Sigma schedule; builds nothing.
        '''
        if not isinstance(image, np.ndarray) or image.ndim != 2:
            raise ValueError("The image must be a 2D numpy array.")
        if image.dtype != np.float64:
            raise ValueError(f"The image must be float64, got {image.dtype}.")
        if not (image.min() >= 0 and image.max() <= 1):
            raise ValueError("The image values must be within [0, 1].")

        self.image = image
        self.sigma = sigma
        self.original_shape = image.shape
        self.gaussian_stack = []
        self.dog_stack = []
        self.built = False

    # Building
    def upsample(self, image: np.ndarray) -> np.ndarray:
        '''
        Doubles the image with linear interpolation if the upsample factor is 2 (section 3.3).
        '''
        if self.sigma.upsample_factor() != 2:
            return image
        return np.clip(preprocess(image).double_size(), 0.0, 1.0)

    def build_gaussian_octave(self, base: np.ndarray, octave_index: int) -> np.ndarray:
        '''
        Builds the s + 3 Gaussian levels of one octave by incremental blurring (section 3, figure 1).
        '''
        steps = self.sigma.blur_steps_for_octave(octave_index)
        if octave_index == 0:
            levels = [Matrix.gaussian_blur(base, steps[0])]
            steps = steps[1:]
        else:
            levels = [base]
        for step in steps:
            levels.append(Matrix.gaussian_blur(levels[-1], step))
        return np.stack(levels)

    def build_dog_octave(self, gaussian_octave: np.ndarray) -> np.ndarray:
        '''
        Raw differences of neighbouring Gaussian levels, s + 2 levels (section 3, equation 1).
        '''
        return gaussian_octave[1:] - gaussian_octave[:-1]

    def downsample(self, gaussian_octave: np.ndarray) -> np.ndarray:
        '''
        Every second pixel of level s, starting at index 0 (new pixel j = old pixel 2j).
        '''
        return gaussian_octave[self.sigma.downsample_level()][::2, ::2].copy()

    def build(self):
        '''
        Builds and stores the Gaussian and DoG stacks for every octave, then verifies them.
        '''
        self.gaussian_stack = []
        self.dog_stack = []
        n_octaves = self.sigma.number_of_octaves(self.original_shape)

        base = self.upsample(self.image)
        for o in range(n_octaves):
            gaussian_octave = self.build_gaussian_octave(base, o)
            self.gaussian_stack.append(gaussian_octave)
            self.dog_stack.append(self.build_dog_octave(gaussian_octave))
            if o < n_octaves - 1:
                base = self.downsample(gaussian_octave)

        self.built = True
        if config.VERIFY_CHECKS:
            self.verify_pyramid()

    # Accessors
    def _check_built(self):
        if not self.built:
            raise RuntimeError("The pyramid has not been built yet; call build() first.")

    def _check_octave(self, o: int):
        self._check_built()
        if not 0 <= o < len(self.gaussian_stack):
            raise IndexError(f"Octave index {o} is out of range [0, {len(self.gaussian_stack) - 1}].")

    def number_of_octaves(self) -> int:
        '''
        How many octaves were built.
        '''
        self._check_built()
        return len(self.gaussian_stack)

    def gaussian_octave(self, o: int) -> np.ndarray:
        '''
        3D Gaussian stack of octave o.
        '''
        self._check_octave(o)
        return self.gaussian_stack[o]

    def gaussian_level(self, o: int, i: int) -> np.ndarray:
        '''
        Gaussian level i of octave o.
        '''
        octave = self.gaussian_octave(o)
        if not 0 <= i < octave.shape[0]:
            raise IndexError(f"Gaussian level {i} is out of range [0, {octave.shape[0] - 1}].")
        return octave[i]

    def dog_octave(self, o: int) -> np.ndarray:
        '''
        3D DoG stack of octave o.
        '''
        self._check_octave(o)
        return self.dog_stack[o]

    def dog_level(self, o: int, j: int) -> np.ndarray:
        '''
        DoG level j of octave o.
        '''
        octave = self.dog_octave(o)
        if not 0 <= j < octave.shape[0]:
            raise IndexError(f"DoG level {j} is out of range [0, {octave.shape[0] - 1}].")
        return octave[j]

    def octave_shape(self, o: int) -> tuple:
        '''
        (height, width) of octave o.
        '''
        return self.gaussian_octave(o).shape[1:]

    # Verification
    def verify_pyramid(self):
        '''
        Checks the built pyramid and raises an error naming the failed check.
        '''
        def fail(check):
            raise ValueError(f"Pyramid check failed: {check}.")

        s = self.sigma.scale_samples
        d = self.sigma.downsample_level()
        n = self.sigma.number_of_octaves(self.original_shape)

        # 1. Octave count matches Sigma.
        if len(self.gaussian_stack) != n or len(self.dog_stack) != n:
            fail(f"octave count {len(self.gaussian_stack)} (DoG {len(self.dog_stack)}), expected {n}")

        expected_shape = tuple(dim * self.sigma.upsample_factor() for dim in self.original_shape)
        for o in range(n):
            g = self.gaussian_stack[o]
            dog = self.dog_stack[o]

            # 2. Level counts, all levels the same size.
            if g.ndim != 3 or g.shape[0] != s + 3:
                fail(f"octave {o} has {g.shape[0]} Gaussian levels, expected {s + 3}")
            if dog.ndim != 3 or dog.shape[0] != s + 2:
                fail(f"octave {o} has {dog.shape[0]} DoG levels, expected {s + 2}")
            if dog.shape[1:] != g.shape[1:]:
                fail(f"octave {o} DoG size {dog.shape[1:]} differs from Gaussian size {g.shape[1:]}")

            # 3. Octave 0 is original x upsample factor; later octaves halve, rounded up.
            if g.shape[1:] != expected_shape:
                fail(f"octave {o} shape {g.shape[1:]}, expected {expected_shape}")
            expected_shape = tuple(-(-dim // 2) for dim in expected_shape)

            # 4. Each later base is the previous level s, subsampled, exactly.
            if o > 0 and not np.array_equal(g[0], self.gaussian_stack[o - 1][d][::2, ::2]):
                fail(f"octave {o} base is not octave {o - 1} level {d} subsampled")

            # 5. Each DoG level is the difference of its Gaussian neighbours.
            if not np.array_equal(dog, g[1:] - g[:-1]):
                fail(f"octave {o} DoG levels are not differences of neighbouring Gaussian levels")

            # 6. Every Gaussian level stays within [0, 1].
            if g.min() < -RANGE_TOL or g.max() > 1 + RANGE_TOL:
                fail(f"octave {o} Gaussian values in [{g.min()}, {g.max()}], outside [0, 1]")
