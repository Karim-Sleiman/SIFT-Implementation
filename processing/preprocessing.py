import numpy as np
import skimage as ski
from utils.maths import Border

class preprocess:
    def __init__(self, image):
        self.image = image

    def gray_scale(self):
        if self.image.ndim == 3:
            return ski.color.rgb2gray(self.image)
        return self.image

    def normalize(self):
        '''
        normalize with respect to the maximum value of the type of image to keep contrast.
        '''
        typ = self.image.dtype
        max_val = np.iinfo(typ).max
        return self.image/max_val

    def double_size(self):
        '''
        double the size of the image and fill the new pixels using linear interpolation.
        '''
        return ski.transform.resize(self.image, (self.image.shape[0] * 2, self.image.shape[1] * 2), order=1, mode=Border.numpy_mode(), cval=0)

    