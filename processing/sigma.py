'''
Settings for dynamically assigning the gaussian variance to the pyramid and the whole algorithm.
'''
import numpy as np

from config.config import CAMERA_SIGMA, MIN_OCTAVE_SIZE, DOUBLING_FLAG, SCALE_SAMPLES, BASE_SIGMA
import config.config as config

class Sigma:
    def __init__(self, sigma_zero=BASE_SIGMA,
                  scale_samples=SCALE_SAMPLES,
                  doubling_flag=DOUBLING_FLAG,
                  min_octave_size=MIN_OCTAVE_SIZE, 
                  sigma_camera_blur=CAMERA_SIGMA):
        self.sigma_zero = sigma_zero
        self.scale_samples = scale_samples
        self.sigma_camera_blur = sigma_camera_blur
        self.doubling_flag = doubling_flag
        self.min_octave_size = min_octave_size

        # checks
        if self.input_blur() > self.sigma_zero:
            raise(ValueError("The input blur is greater than the base sigma. This is not allowed."))
        if self.min_octave_size < 1:
            raise(ValueError("The minimum octave size must be greater than 0."))
        if type(self.scale_samples) != int:
            raise(ValueError("The number of scale samples must be an integer."))
        if self.scale_samples < 1:
            raise(ValueError("The number of scale samples must be greater than 0."))

        # check schedule consistency
        if config.VERIFY_CHECKS:
            self.verify_schedule()

    # Functions for calculating the sigmas and other parameters of the algorithm.
    def k(self):
        '''
        the scale ratio between neighbouring levels
        '''
        return 2**(1/self.scale_samples)

    def upsample_factor(self):
        '''
        the factor by which the image is upsampled to create the first octave.
        '''
        if self.doubling_flag:
            return 2
        else:
            return 1

    def input_blur(self):
        '''
        the amount of blur that is assumed to be present in the input image.
        '''
        return self.sigma_camera_blur*self.upsample_factor()

    def gaussian_levels_per_octave(self):
        '''
        the number of gaussian levels per octave.
        '''
        return self.scale_samples + 3

    def dog_levels_per_octave(self):
        '''
        the number of dog levels per octave.
        '''
        return self.scale_samples + 2

    def searchable_levels_indices(self):
        '''
        Indices of the Difference-of-Gaussian (DoG) levels searched for extrema:
        every DoG level except the lowest and the highest, which lack a neighbour on one side.
        '''
        return list(range(1, self.dog_levels_per_octave()-1))

    def downsample_level(self):
        '''
        the level at which the image is downsampled to create the next octave.
        '''
        return self.gaussian_levels_per_octave() - 3

    def dog_factor(self):
        '''
        the factor for your contrast threshold
        '''
        return self.k() - 1

    # Functions for one octave schedule.
    def total_sigmas(self):
        '''
        the list of sigmas per octave.
        '''
        list_sigmas = []
        for i in range(self.gaussian_levels_per_octave()):
            list_sigmas.append(self.sigma_zero * (self.k() ** i))
        return list_sigmas

    def base_extra_blur(self):
        '''
        the extra Gaussian blur applied once, only to octave 0's base, taking it from the input blur to the base sigma.
        '''
        return np.sqrt(self.sigma_zero**2 - self.input_blur()**2)

    def incremental_blurs(self):
        '''
        Blur applied to the previous Gaussian level to produce each level after the first; the same in every octave.
        '''
        list_sigmas = self.total_sigmas()
        incremental_sigmas = []
        for i in range(1,len(list_sigmas)):
            incremental_sigmas.append(np.sqrt(list_sigmas[i]**2 - list_sigmas[i-1]**2))
        return incremental_sigmas

    def blur_steps_for_octave(self, octave_index:int):
        '''
        The blur steps for a given octave.
        for octave 0, returns the base blur followed by the incremental blurs;
        for later octaves, returns the incremental blurs only.
        '''
        if octave_index == 0:
            return [self.base_extra_blur()] + self.incremental_blurs()
        else:
            return self.incremental_blurs()

    # Functions for the whole pyramid schedule.
    # For an image of size (h,w), the number of octaves is determined by the minimum dimension of the image.
    def number_of_octaves(self, image_shape:tuple):
        '''
        the number of octaves in the pyramid.
        '''
        min_dim = min(image_shape) * self.upsample_factor()

        # check for small images
        if min_dim < self.min_octave_size:
            raise(ValueError("The minimum dimension of the image is smaller than the minimum octave size."))
        return int(np.floor(np.log2(min_dim/self.min_octave_size))) + 1 

    # Absolute scale
    def octave_to_original_factor(self, octave_index:int):
        '''
        how big octave o's pixel is in original pixels.
        '''
        return (2**octave_index)/self.upsample_factor()

    def sigma_at_level_in_octave_pixels(self, level_index:float):
        '''
        Blur sigma at a certain level, in octave pixels, the same in every octave.
        '''
        return self.sigma_zero * 2 **(level_index/self.scale_samples)

    def sigma_in_original_pixels(self, octave_index:int, level_index:float):
        '''
        Blur sigma at a certain level in a certain octave, in original pixels.
        '''
        return self.sigma_at_level_in_octave_pixels(level_index) * self.octave_to_original_factor(octave_index)

    def full_schedule(self, image_shape:tuple):
        '''
        Returns the full schedule for the image pyramid.
        Returns a list of lists, where each sub-list is the schedule for octave i, 
        and each element in the sub-list is a tuple of (octave_index, level_index, sigma_in_original_pixels).
        '''
        schedule = []
        for o in range(self.number_of_octaves(image_shape)):
            sub_list = []
            for l in range(self.gaussian_levels_per_octave()):
                sub_list.append((o, l, self.sigma_in_original_pixels(o, l)))
            schedule.append(sub_list)   
        return schedule
    
    def verify_schedule(self, tol: float = 1e-9):
        '''
        Checks the schedule's internal consistency within a small tolerance,
        and raises an error naming the failed check and its values.
        '''
        def close(a, b):
            return np.isclose(a, b, rtol=tol, atol=tol)

        def fail(check, got, expected):
            raise ValueError(f"Schedule check failed: {check} (got {got}, expected {expected}).")

        totals = self.total_sigmas()
        k = self.k()
        d = self.downsample_level()

        # 1.The downsampling level has exactly twice the base sigma.
        if not close(totals[d], 2 * self.sigma_zero):
            fail("downsampling level is not twice the base sigma", totals[d], 2 * self.sigma_zero)

        # 2. Each level is the previous one times the scale ratio.
        for i in range(1, len(totals)):
            ratio = totals[i] / totals[i - 1]
            if not close(ratio, k):
                fail(f"ratio between levels {i - 1} and {i}", ratio, k)

        # 3. Input blur combined with the base extra blur gives the base sigma.
        combined = np.sqrt(self.input_blur() ** 2 + self.base_extra_blur() ** 2)
        if not close(combined, self.sigma_zero):
            fail("input blur + base extra blur", combined, self.sigma_zero)

        # 4. Each incremental blur combined with the previous level gives the next level.
        steps = self.incremental_blurs()
        if len(steps) != len(totals) - 1:
            fail("number of incremental blurs", len(steps), len(totals) - 1)
        for i, step in enumerate(steps, start=1):
            combined = np.sqrt(totals[i - 1] ** 2 + step ** 2)
            if not close(combined, totals[i]):
                fail(f"level {i - 1} + incremental blur -> level {i}", combined, totals[i])

        # 5. The octave-pixel sigma function matches the totals at whole-number levels.
        for i, total in enumerate(totals):
            value = self.sigma_at_level_in_octave_pixels(i)
            if not close(value, total):
                fail(f"sigma at level {i} in octave pixels", value, total)

        # 6. Octave 0, level 0 in original pixels is the base sigma divided by the upsample factor.
        expected = self.sigma_zero / self.upsample_factor()
        value = self.sigma_in_original_pixels(0, 0)
        if not close(value, expected):
            fail("octave 0, level 0 in original pixels", value, expected)

        # 7. Each octave's downsampling level equals the next octave's level 0, in original pixels.
        #    The property is the same for every octave, so the first few are enough.
        for o in range(3):
            top = self.sigma_in_original_pixels(o, d)
            bottom = self.sigma_in_original_pixels(o + 1, 0)
            if not close(top, bottom):
                fail(f"continuity between octave {o} and {o + 1}", top, bottom)