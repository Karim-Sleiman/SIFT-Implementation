'''
This file is for the implementation of mathematical concepts used in the paper such as gaussian distribution.
'''
import numpy as np
from config.config import BORDER_MODE, TRUNCATION_FACTOR

class Gaussian:

    @staticmethod
    def kernel_radius(sigma:float)->int:
        '''
        ceil(TRUNCATION_FACTOR * sigma), rounded first to avoid float noise.
        '''
        if sigma <= 0:
            raise ValueError("sigma must be positive.")
        return int(np.ceil(round(TRUNCATION_FACTOR*sigma, 9)))

    @staticmethod
    def gaussian_kernel_1D(sigma:float)->np.ndarray:
        '''
        Normalized 1D gaussian kernel of length 2*radius + 1.
        '''
        r = Gaussian.kernel_radius(sigma=sigma)
        x = np.arange(-r, r + 1, dtype=np.float64)
        kernel = np.exp(-(x*x)/(2*sigma*sigma))
        return Matrix.normalize_kernel(kernel)

    @staticmethod
    def gaussian_distribution_pdf(x:float, y:float, sigma: float)-> float:
        '''
        implementation of the gaussian distribution following the formula in the original sift paper, page 5.
        '''
        return (1/(2*np.pi*sigma*sigma))*(np.exp(-1*(x*x + y*y)*(1/(2*sigma*sigma))))


    @staticmethod
    def gaussian_distribution_seperable(x:float, sigma: float)-> float:
        '''
        Seperating the horizental and vertical applications, to enhance compute efficiency
        '''
        return (1/(np.sqrt(2*np.pi)*sigma))*(np.exp(-1*(x*x)*(1/(2*sigma*sigma))))

    @staticmethod
    def gaussian_kernel_2D(sigma:float)-> np.ndarray:
        '''
        Reference 2D gaussian kernel, used to test the separable version.
        '''
        r = Gaussian.kernel_radius(sigma=sigma)
        offsets = np.arange(-r, r + 1, dtype=np.float64)
        x, y = np.meshgrid(offsets, offsets, indexing="ij")
        kernel = np.exp(-(x*x + y*y)/(2*sigma*sigma))
        return Matrix.normalize_kernel(kernel)

class Matrix:
    @staticmethod
    def normalize_kernel(kernel:np.ndarray)-> np.ndarray:
        '''
        Normalize kernels.
        '''
        return kernel/np.sum(kernel)

    @staticmethod
    def convolve(Input: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        rotated_kernel = np.rot90(kernel, k=2)
        paddedInput = Border.pad_configured(matrix=Input, kernel_size=kernel.shape[0])
        output = np.zeros(Input.shape)
        k_rows, k_cols = rotated_kernel.shape

        for i in range(Input.shape[0]):
            for j in range(Input.shape[1]):
                window = paddedInput[i:i + k_rows, j:j + k_cols]
                output[i, j] = np.sum(window * rotated_kernel)

        return output

    @staticmethod
    def convolve_separable(Input: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        '''
        Convolve rows then columns with a 1D kernel, looping over taps not pixels.
        '''
        h, w = Input.shape
        size = kernel.shape[0]
        flipped = kernel[::-1]
        padded = Border.pad_configured(matrix=Input.astype(np.float64), kernel_size=size)

        rows = np.zeros((padded.shape[0], w))
        for t in range(size):
            rows += flipped[t] * padded[:, t:t + w]

        output = np.zeros((h, w))
        for t in range(size):
            output += flipped[t] * rows[t:t + h, :]

        return output

    @staticmethod
    def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
        '''
        Blur with a separable gaussian; sigma 0 returns the image unchanged.
        '''
        if sigma == 0:
            return image.copy()
        kernel = Gaussian.gaussian_kernel_1D(sigma=sigma)
        return Matrix.convolve_separable(Input=image, kernel=kernel)

class Border:
    @staticmethod
    def pad_zeros(matrix:np.ndarray,kernel_size:int)->np.ndarray:
        return np.pad(matrix, pad_width=kernel_size//2, mode="constant", constant_values=0)

    @staticmethod
    def pad_reflection(matrix:np.ndarray,kernel_size:int)->np.ndarray:
        return np.pad(matrix, pad_width=kernel_size//2, mode="symmetric")

    @staticmethod
    def pad_replication(matrix:np.ndarray,kernel_size:int)->np.ndarray:
        return np.pad(matrix, pad_width=kernel_size//2, mode="edge")

    @staticmethod
    def numpy_mode()->str:
        '''
        NumPy/scikit-image mode name for the configured BORDER_MODE.
        '''
        modes = {"reflection": "symmetric", "replication": "edge", "zeros": "constant"}
        if BORDER_MODE not in modes:
            raise ValueError("The Border mode in the configuration file needs to have an exact name.")
        return modes[BORDER_MODE]

    @staticmethod
    def pad_configured(matrix:np.ndarray,kernel_size:int)->np.ndarray:
        return np.pad(matrix, pad_width=kernel_size//2, mode=Border.numpy_mode())