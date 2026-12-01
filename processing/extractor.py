'''
Full SIFT extraction (Stages 1-6) with temporary config overrides, and a saveable result.
'''
import copy
import json
import os
import sys
import time
from contextlib import contextmanager

import numpy as np

import config.config as config
# Import every pipeline module now, so override() can patch their copies of config values.
from processing.sigma import Sigma
from processing.pyramid import Pyramid
from processing.detection import Detection
from processing.gradient import Gradient
from processing.orientation import Orientation
from processing.descriptor import Descriptor
from processing.bookkeeping import Bookkeeping
import utils.maths  # noqa: F401
import data.keypoint  # noqa: F401

PROJECT_PACKAGES = {"config", "processing", "utils", "data", "evaluation", "visualization"}


@contextmanager
def override(values: dict):
    '''
    Temporarily sets config values (and their imported copies), always restoring them.
    '''
    values = values or {}
    unknown = [key for key in values if not hasattr(config, key)]
    if unknown:
        raise KeyError(f"Unknown config values: {unknown}.")
    saved = []
    try:
        for key, value in values.items():
            old = getattr(config, key)
            for module in list(sys.modules.values()):
                name = getattr(module, "__name__", "") or ""
                if name.split(".")[0] not in PROJECT_PACKAGES:
                    continue
                namespace = vars(module)
                if key in namespace and (namespace[key] is old or namespace[key] == old):
                    saved.append((namespace, key, namespace[key]))
                    namespace[key] = value
        yield
    finally:
        for namespace, key, old in reversed(saved):
            namespace[key] = old


def current_settings() -> dict:
    '''
    Every upper-case config value, as plain Python types.
    '''
    return {k: getattr(config, k) for k in dir(config) if k.isupper() and isinstance(getattr(config, k), (int, float, str, bool))}


def _original_arrays(bookkeeping: Bookkeeping, keypoints: list, refined: bool) -> dict:
    '''
    x, y, sigma (and theta) in original pixels; unrefined keypoints use their whole-number sample.
    '''
    if not keypoints:
        empty = np.zeros(0)
        return {"x": empty, "y": empty.copy(), "sigma": empty.copy(), "theta": empty.copy(), "octave": np.zeros(0, dtype=int)}
    o = np.array([k.octave for k in keypoints])
    if refined:
        x, y, s, t = bookkeeping.keypoint_to_original(keypoints)
        return {"x": x, "y": y, "sigma": s, "theta": t, "octave": o}
    xs, ys = np.zeros(len(keypoints)), np.zeros(len(keypoints))
    sig = np.zeros(len(keypoints))
    for i, k in enumerate(keypoints):
        xs[i], ys[i] = bookkeeping.octave_to_original_position(k.octave, k.x, k.y)
        sig[i] = bookkeeping.octave_to_original_scale(k.octave, k.level)
    return {"x": xs, "y": ys, "sigma": sig, "theta": np.full(len(keypoints), np.nan), "octave": o}


class ExtractionResult:
    LISTS = ("candidates", "after_contrast", "after_edges", "oriented")

    def __init__(self):
        self.keypoints = {name: None for name in self.LISTS + ("described",)}  # Keypoint objects (not saved)
        self.arrays = {}  # list name -> {"x", "y", "sigma", "theta"} in original pixels
        self.descriptors = np.zeros((0, 0))
        self.counts = {}
        self.times = {}
        self.settings = {}
        self.image_shape = None

    def save(self, path: str):
        '''
        Writes the arrays, counts, times and settings to an .npz file (atomically).
        '''
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {f"{name}__{field}": values for name, fields in self.arrays.items() for field, values in fields.items()}
        payload["descriptors"] = self.descriptors
        payload["meta"] = np.array(json.dumps({"counts": self.counts, "times": self.times, "settings": self.settings,
                                               "image_shape": self.image_shape}))
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "ExtractionResult":
        '''
        Reads a result written by save(); keypoint objects are not restored.
        '''
        result = cls()
        with np.load(path) as data:
            for key in data.files:
                if "__" in key:
                    name, field = key.split("__", 1)
                    result.arrays.setdefault(name, {})[field] = data[key]
            result.descriptors = data["descriptors"]
            meta = json.loads(str(data["meta"]))
        result.counts, result.times, result.settings = meta["counts"], meta["times"], meta["settings"]
        result.image_shape = tuple(meta["image_shape"]) if meta["image_shape"] else None
        return result


class Extractor:
    def __init__(self, overrides: dict = None):
        '''
        Stores the config overrides applied on every extraction.
        '''
        self.overrides = dict(overrides or {})
        with override(self.overrides):  # fail early on unknown names
            pass

    def extract(self, image: np.ndarray, describe: bool = True, contrast_orientations: bool = False) -> ExtractionResult:
        '''
        Pyramid -> Detection -> Gradient -> Orientation -> Descriptor, under the overrides.
        '''
        return self.extract_variants(image, [{}] if describe else None, contrast_orientations)[0]

    def extract_variants(self, image: np.ndarray, variants: list = None, contrast_orientations: bool = False) -> list:
        '''
        Stages 1-5 once, then descriptors once per variant (extra overrides, e.g. DESCRIPTOR_WIDTH); one result per variant.
        '''
        result = ExtractionResult()
        with override(self.overrides):
            sigma = Sigma(sigma_zero=config.BASE_SIGMA, scale_samples=config.SCALE_SAMPLES,
                          doubling_flag=config.DOUBLING_FLAG, min_octave_size=config.MIN_OCTAVE_SIZE,
                          sigma_camera_blur=config.CAMERA_SIGMA)
            bookkeeping = Bookkeeping(sigma)
            result.settings = current_settings()
            result.image_shape = tuple(int(d) for d in image.shape)

            t = time.perf_counter()
            pyramid = Pyramid(image, sigma); pyramid.build()
            result.times["pyramid"] = time.perf_counter() - t

            t = time.perf_counter()
            detection = Detection(pyramid, sigma)
            after_edges, stage_counts = detection.run()
            result.times["detection"] = time.perf_counter() - t

            t = time.perf_counter()
            gradient = Gradient(pyramid); gradient.build()
            result.times["gradient"] = time.perf_counter() - t

            t = time.perf_counter()
            orientation = Orientation(gradient, sigma)
            oriented, orientation_counts = orientation.assign_all(after_edges)
            result.times["orientation"] = time.perf_counter() - t

            result.keypoints.update(candidates=detection.candidates, after_contrast=detection.refined,
                                    after_edges=after_edges, oriented=oriented)
            result.arrays["candidates"] = _original_arrays(bookkeeping, detection.candidates, refined=False)
            for name in ("after_contrast", "after_edges", "oriented"):
                result.arrays[name] = _original_arrays(bookkeeping, result.keypoints[name], refined=True)
            # Link each oriented copy to its after-edges location (copies of one location are consecutive, highest peak first).
            location = {(k.octave, k.level, k.x, k.y): i for i, k in enumerate(after_edges)}
            result.arrays["oriented"]["parent"] = np.array([location[(k.octave, k.level, k.x, k.y)] for k in oriented], dtype=int)
            if contrast_orientations:  # display only: highest-peak angle for the after-contrast and after-edges keypoints
                for name, kps in (("after_contrast", detection.refined), ("after_edges", after_edges)):
                    angles = [orientation.peak_angles(k) for k in kps]
                    result.arrays[name]["theta"] = np.array([a[0] if a else np.nan for a in angles])

            result.counts = {"candidates": stage_counts["candidates"], "after_contrast": stage_counts["after_contrast"],
                             "after_edges": stage_counts["after_edges"], "oriented": len(oriented),
                             "refinement": stage_counts["refinement"], "edges": stage_counts["edges"],
                             "orientation": orientation_counts}

            if variants is None:
                result.times["total"] = sum(result.times.values())
                return [result]
            out = []
            for variant in variants:
                with override(variant):
                    one = copy.copy(result)
                    one.keypoints, one.arrays, one.counts, one.times = dict(result.keypoints), dict(result.arrays), dict(result.counts), dict(result.times)
                    one.settings = current_settings()
                    t = time.perf_counter()
                    described, descriptor_counts = Descriptor(gradient, sigma).describe_all(oriented)
                    one.times["descriptor"] = time.perf_counter() - t
                    one.keypoints["described"] = described
                    one.arrays["described"] = _original_arrays(bookkeeping, described, refined=True)
                    one.descriptors = np.array([k.descriptor for k in described]) if described else \
                        np.zeros((0, config.DESCRIPTOR_ORIENTATION_BINS * config.DESCRIPTOR_WIDTH ** 2))
                    one.counts["described"] = len(described)
                    one.counts["descriptor"] = descriptor_counts
                    one.times["total"] = sum(one.times.values())
                out.append(one)
        return out
