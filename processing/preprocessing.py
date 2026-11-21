import numpy as np
import skimage as ski
from config.config import INITIAL_SIGMA
from utils.maths import Gaussian, Matrix

class preprocess:
    def __init__(self, image):
        self.image = image

    def gray_scale(self):
        if self.image.ndim == 3:
            return ski.color.rgb2gray(self.image)
        return self.image

    def normalize(self):
        return (self.image - np.min(self.image)) / (np.max(self.image) - np.min(self.image))

    def camera_blur(self):
        return Matrix.convolve(self.image, Gaussian.gaussian_kernel_2D(kernel_size=7, sigma=INITIAL_SIGMA))

    def double_size(self):
        '''
        double the size of the image and fill the new pixels using linear interpolation.
        '''
        return ski.transform.resize(self.image, (self.image.shape[0] * 2, self.image.shape[1] * 2), order=1)

    