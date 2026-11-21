'''
This file is for the implementation of mathematical concepts used in the paper such as gaussian distribution.
'''
import numpy as np
from config.config import BORDER_MODE

class Gaussian:
    def gaussian_distribution_pdf(x:float, y:float, sigma: float, mean : float = 0)-> float:
        '''
        implementation of the gaussian distribution following the formula in the original sift paper, page 5.
        '''
        return (0.5*np.pi*sigma*sigma)*(np.exp(-1*(x*x + y*y)*(1/(2*sigma*sigma))))


    def gaussian_distribution_seperable(x:float, sigma: float, mean : float = 0)-> float:
        '''
        Seperating the horizental and vertical applications, to enhance compute efficiency
        '''
        return (0.5*np.pi*sigma*sigma)*(np.exp(-1*(x*x)*(1/(2*sigma*sigma))))

    def gaussian_kernel_2D(kernel_size:int, sigma:float)-> np.ndarray:
        # TODO: optimize this fucntion using numpy and no loops.
        '''
        We design a kernel to be able to convolute in the spatial domain.
        '''
        matrix = np.zeros(shape=(kernel_size,kernel_size))
        R = (float)((kernel_size-1)/2)
        for i in range(kernel_size):
            for j in range(kernel_size):
                x_iter = -R + i
                y_iter = -R + j
                matrix[i][j] = Gaussian.gaussian_distribution_pdf(x=x_iter, y=y_iter, sigma=sigma)
        return Matrix.normalize_kernel(matrix)

class Matrix:
    def normalize_kernel(kernel:np.ndarray)-> np.ndarray:
        '''
        Normalize kernels.
        '''
        return kernel/np.sum(kernel)

    def convolve(Input: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        # TODO: seperatable convolution + numpy efficient
        rotated_kernel = np.rot90(kernel, k=2)
        paddedInput = Border.pad_configured(matrix=Input, kernel_size=kernel.shape[0])
        output = np.zeros(Input.shape)
        k_rows, k_cols = rotated_kernel.shape

        for i in range(Input.shape[0]):
            for j in range(Input.shape[1]):
                window = paddedInput[i:i + k_rows, j:j + k_cols]
                output[i, j] = np.sum(window * rotated_kernel)

        return output
    
class Border:
    def pad_zeros(matrix:np.ndarray,kernel_size:int)->np.ndarray:
        return np.pad(matrix, pad_width=kernel_size//2, mode="constant", constant_values=0)

    def pad_reflection(matrix:np.ndarray,kernel_size:int)->np.ndarray:
        return np.pad(matrix, pad_width=kernel_size//2, mode="symmetric")

    def pad_replication(matrix:np.ndarray,kernel_size:int)->np.ndarray:
        return np.pad(matrix, pad_width=kernel_size//2, mode="edge")

    def pad_configured(matrix:np.ndarray,kernel_size:int)->np.ndarray:
            if BORDER_MODE == "reflection":
                return Border.pad_reflection(matrix, kernel_size)
            elif BORDER_MODE == "replication":
                return Border.pad_replication(matrix, kernel_size)
            elif BORDER_MODE == "zeros":
                return Border.pad_zeros(matrix, kernel_size)
            else:
                raise ValueError("The Border mode in the configuration file needs to have an exact name.")