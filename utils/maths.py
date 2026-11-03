'''
This file is for the implementation of mathematical concepts used in the paper such as gaussian distribution.
'''
import numpy as np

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

def normalize_kernel(kernel:np.ndarray)-> np.ndarray:
    '''
    Normalize kernels.
    '''
    return kernel/np.sum(kernel)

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
            matrix[i][j] = gaussian_distribution_pdf(x=x_iter, y=y_iter, sigma=sigma)
    return normalize_kernel(matrix)

def convolve(Input:np.ndarray, kernel:np.ndarray, implementation:str = "numpy")-> np.ndarray:
    if implementation == "numpy":
        return np.convolve(Input,kernel)
    elif implementation == "manual":
        rotated_kernel = np.rot90(kernel, k=2)
        print(rotated_kernel)


M = gaussian_kernel_2D(kernel_size=7,sigma=0.84089642)
print(gaussian_kernel_2D(kernel_size=7,sigma=0.84089642)[3][3])
print(np.sum(M))

