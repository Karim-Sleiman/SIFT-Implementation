'''
scikit-image's SIFT as a baseline, returned in the same form as our ExtractionResult (original pixels, unit descriptors).
'''
import time

import numpy as np
import skimage as ski

import config.config as config
from processing.extractor import ExtractionResult

SKIMAGE_DEFAULT_C_DOG = 0.04 / 3  # scikit-image's default


def _grouped(result: ExtractionResult, x, y, sigma, theta, octave, desc, size_key):
    '''
    Fills after_edges (unique locations), oriented (copies consecutive, with parent) and described (unit descriptors).
    '''
    keys = np.stack([x, y, size_key], axis=1) if len(x) else np.zeros((0, 3))
    _, first, parent = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    parent = parent.ravel()
    order_loc = np.argsort(first)  # locations in order of first appearance
    relabel = np.empty_like(order_loc); relabel[order_loc] = np.arange(len(order_loc))
    parent = relabel[parent] if len(parent) else parent.astype(int)
    locs = first[order_loc]
    order = np.argsort(parent, kind="stable")
    result.arrays["after_edges"] = {"x": x[locs], "y": y[locs], "sigma": sigma[locs], "theta": np.full(len(locs), np.nan),
                                    "octave": octave[locs]}
    result.arrays["oriented"] = {"x": x[order], "y": y[order], "sigma": sigma[order], "theta": theta[order],
                                 "octave": octave[order], "parent": parent[order].astype(int)}
    result.counts = {"candidates": float("nan"), "after_contrast": float("nan"), "after_edges": int(len(locs)), "oriented": int(len(x))}
    if desc is not None:
        d = desc[order]
        norm = np.linalg.norm(d, axis=1, keepdims=True)
        keep = norm[:, 0] > 0
        result.arrays["described"] = {k: v[keep] for k, v in result.arrays["oriented"].items() if k != "parent"}
        result.descriptors = d[keep] / norm[keep]
        result.counts["described"] = int(keep.sum())
    return result


class OpenCVExtractor:
    # Found with the rot90 check (tests/test_opencv.py): theta = radians(angle) gives 100% in octave 0, radians(360 - angle)
    # gives about 10% at 90 and 270 degrees. (OpenCV takes dy with y up, then stores 360 - angle; the two flips cancel.)
    ANGLE_MODES = {"direct": lambda a: np.radians(a), "flipped": lambda a: np.radians(360.0 - a)}

    def __init__(self, contrast_threshold: float = 0.09, angle_mode: str = "direct"):
        '''
        cv2.SIFT_create with 3 layers, sigma 1.6, edge threshold 10, no feature cap; OpenCV divides the threshold by 3.
        '''
        import cv2
        self.contrast_threshold = float(contrast_threshold)
        self.angle_mode = angle_mode
        self.overrides = {}
        self.cache_key = f"opencv_ct={self.contrast_threshold:.6g}"
        self.version = cv2.__version__

    def settings(self) -> dict:
        return {"extractor": "opencv", "opencv_version": self.version, "contrastThreshold": self.contrast_threshold,
                "nOctaveLayers": 3, "sigma": 1.6, "edgeThreshold": 10, "nfeatures": 0, "angle": self.angle_mode,
                "input": "round(img * 255) as uint8; OpenCV doubles the image itself"}

    def extract(self, image: np.ndarray, describe: bool = True, contrast_orientations: bool = False) -> ExtractionResult:
        '''
        Oriented keypoints (with descriptors) in original pixels, plus the unique locations as "after_edges".
        '''
        import cv2
        cv2.setNumThreads(1)
        result = ExtractionResult()
        result.image_shape = tuple(int(d) for d in image.shape)
        result.settings = self.settings()
        img8 = np.clip(np.round(np.asarray(image, dtype=np.float64) * 255), 0, 255).astype(np.uint8)
        t = time.perf_counter()
        sift = cv2.SIFT_create(nfeatures=0, nOctaveLayers=3, contrastThreshold=self.contrast_threshold, edgeThreshold=10, sigma=1.6)
        if describe:
            kps, desc = sift.detectAndCompute(img8, None)
        else:
            kps, desc = sift.detect(img8, None), None
        result.times["total"] = time.perf_counter() - t
        n = len(kps)
        x = np.array([k.pt[0] for k in kps], dtype=np.float64)
        y = np.array([k.pt[1] for k in kps], dtype=np.float64)
        size = np.array([k.size for k in kps], dtype=np.float64)
        low = np.array([k.octave & 255 for k in kps], dtype=int)
        octave = np.where(low > 127, low - 256, low) + 1  # OpenCV's -1 (doubled) becomes our octave 0
        theta = np.mod(self.ANGLE_MODES[self.angle_mode](np.array([k.angle for k in kps], dtype=np.float64)), 2 * np.pi)
        d = None if desc is None else (np.asarray(desc, dtype=np.float64) if n else np.zeros((0, 128)))
        return _grouped(result, x, y, size / 2, theta, octave.astype(int), d, size)


class SkimageExtractor:
    def __init__(self, c_dog: float = 0.03, convert_angle: bool = True, shift_position: bool = True):
        '''
        Paper settings: upsampling 2, 3 scales, sigma_min 1.6, sigma_in 0.5, c_edge 10; c_dog is the DoG threshold.
        '''
        self.c_dog = float(c_dog)
        self.convert_angle = convert_angle  # theta_ours = pi/2 - theta_skimage (it measures from the row axis)
        self.shift_position = shift_position  # its positions are delta * index; ours put pixel centres at integers
        self.overrides = {}
        self.cache_key = f"skimage_c_dog={self.c_dog:.6g}"

    def _detector(self):
        return ski.feature.SIFT(upsampling=2, n_scales=config.SCALE_SAMPLES, sigma_min=config.BASE_SIGMA,
                                sigma_in=config.CAMERA_SIGMA, c_dog=self.c_dog, c_edge=config.EDGE_RATIO)

    def extract(self, image: np.ndarray, describe: bool = True, contrast_orientations: bool = False) -> ExtractionResult:
        '''
        Oriented keypoints (with descriptors), plus the unique locations as "after_edges".
        '''
        result = ExtractionResult()
        result.image_shape = tuple(int(d) for d in image.shape)
        result.settings = {"extractor": "skimage", "c_dog": self.c_dog}
        t = time.perf_counter()
        sift = self._detector()
        try:
            sift.detect_and_extract(np.asarray(image, dtype=np.float64)) if describe else sift.detect(np.asarray(image, dtype=np.float64))
            rows, cols = sift.positions[:, 0].astype(np.float64), sift.positions[:, 1].astype(np.float64)
            sigma, theta, octave = sift.sigmas.astype(np.float64), sift.orientations.astype(np.float64), sift.octaves.astype(int)
            desc = sift.descriptors.astype(np.float64) if describe else None
        except RuntimeError:  # no keypoints found
            rows = cols = sigma = theta = np.zeros(0)
            octave = np.zeros(0, dtype=int)
            desc = np.zeros((0, 128)) if describe else None
        result.times["total"] = time.perf_counter() - t

        shift = (0.5 - 0.5 / 2) if self.shift_position else 0.0  # x_ours = delta * index + (0.5 / u - 0.5)
        x, y = cols - shift, rows - shift
        if self.convert_angle:
            theta = np.mod(np.pi / 2 - theta, 2 * np.pi)

        # Group orientation copies by location; copies keep scikit-image's order (first listed, not necessarily highest).
        keys = np.stack([x, y, sigma], axis=1) if len(x) else np.zeros((0, 3))
        _, first, parent = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        parent = parent.ravel()
        order_loc = np.argsort(first)  # locations in order of first appearance
        relabel = np.empty_like(order_loc); relabel[order_loc] = np.arange(len(order_loc))
        parent = relabel[parent] if len(parent) else parent.astype(int)
        locs = first[order_loc]
        order = np.argsort(parent, kind="stable")  # copies of one location consecutive

        result.arrays["after_edges"] = {"x": x[locs], "y": y[locs], "sigma": sigma[locs], "theta": np.full(len(locs), np.nan),
                                        "octave": octave[locs]}
        result.arrays["oriented"] = {"x": x[order], "y": y[order], "sigma": sigma[order], "theta": theta[order],
                                     "octave": octave[order], "parent": parent[order].astype(int)}
        result.counts = {"candidates": float("nan"), "after_contrast": float("nan"), "after_edges": int(len(locs)),
                         "oriented": int(len(x))}
        if describe:
            d = desc[order]
            norm = np.linalg.norm(d, axis=1, keepdims=True)
            keep = norm[:, 0] > 0
            result.arrays["described"] = {k: v[keep] for k, v in result.arrays["oriented"].items() if k != "parent"}
            result.descriptors = d[keep] / norm[keep]
            result.counts["described"] = int(keep.sum())
        return result
