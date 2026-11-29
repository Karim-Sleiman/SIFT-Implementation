'''
Keypoint data class, filled in stage by stage (detection, refinement, orientation, descriptor).
'''
import copy
import numpy as np

import config.config as config

TWO_PI = 2 * np.pi
MAX_OFFSET = 0.5


def _is_whole(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


class Keypoint:
    def __init__(self, octave: int, level: int, x: int, y: int):
        '''
        Sets the detection fields (stage 2); everything else starts empty.
        '''
        if not _is_whole(octave) or octave < 0:
            raise ValueError(f"octave must be a whole number >= 0, got {octave!r}.")
        if not _is_whole(level):
            raise ValueError(f"level must be a whole number, got {level!r}.")
        if not _is_whole(x) or not _is_whole(y) or x < 0 or y < 0:
            raise ValueError(f"x and y must be whole numbers >= 0, got ({x!r}, {y!r}).")

        self.octave = int(octave)
        self.level = int(level)
        self.x = int(x)
        self.y = int(y)

        self.refined_x = None
        self.refined_y = None
        self.refined_level = None
        self.contrast = None
        self.orientation = None
        self.descriptor = None

    # Setters, one per stage
    def set_refinement(self, final_x: int, final_y: int, final_level: int,
                       offset_x: float, offset_y: float, offset_level: float, contrast: float):
        '''
        Stores the final sample point, refined = sample + offset, and the contrast D(x_hat) (stage 3).
        '''
        if not _is_whole(final_level):
            raise ValueError(f"final level must be a whole number, got {final_level!r}.")
        if not _is_whole(final_x) or not _is_whole(final_y) or final_x < 0 or final_y < 0:
            raise ValueError(f"final x and y must be whole numbers >= 0, got ({final_x!r}, {final_y!r}).")
        for name, offset in (("x", offset_x), ("y", offset_y), ("level", offset_level)):
            if not np.isfinite(offset) or abs(offset) > MAX_OFFSET:
                raise ValueError(f"offset {name} must be at most {MAX_OFFSET} in size, got {offset!r}.")
        if not np.isfinite(contrast):
            raise ValueError(f"contrast must be finite, got {contrast!r}.")

        self.x = int(final_x)
        self.y = int(final_y)
        self.level = int(final_level)
        self.refined_x = float(self.x + offset_x)
        self.refined_y = float(self.y + offset_y)
        self.refined_level = float(self.level + offset_level)
        self.contrast = float(contrast)

    def set_orientation(self, theta: float):
        '''
        Stores theta in radians, wrapped into [0, 2pi) (stage 5).
        '''
        if not self.is_refined():
            raise RuntimeError("Cannot set an orientation on a keypoint that has not been refined.")
        if not np.isfinite(theta):
            raise ValueError(f"orientation must be finite, got {theta!r}.")
        wrapped = float(theta) % TWO_PI
        self.orientation = 0.0 if wrapped >= TWO_PI else wrapped

    def with_orientation(self, theta: float) -> "Keypoint":
        '''
        Copy of this keypoint with orientation theta and no descriptor (extra peaks, section 5).
        '''
        new = copy.copy(self)
        new.descriptor = None
        new.set_orientation(theta)
        return new

    def set_descriptor(self, vector):
        '''
        Stores the unit-length descriptor of length r * n^2 (stage 6).
        '''
        if not self.has_orientation():
            raise RuntimeError("Cannot set a descriptor on a keypoint that has no orientation.")
        vector = np.asarray(vector, dtype=np.float64)
        expected = config.DESCRIPTOR_ORIENTATION_BINS * config.DESCRIPTOR_WIDTH ** 2
        if vector.ndim != 1 or vector.shape[0] != expected:
            raise ValueError(f"descriptor must be a 1D vector of length {expected}, got shape {vector.shape}.")
        norm = np.linalg.norm(vector)
        if not abs(norm - 1) <= config.DESCRIPTOR_UNIT_TOL:
            raise ValueError(f"descriptor must have unit length, got norm {norm}.")
        self.descriptor = vector.copy()

    # Status
    def is_refined(self) -> bool:
        return self.refined_level is not None

    def has_orientation(self) -> bool:
        return self.orientation is not None

    def has_descriptor(self) -> bool:
        return self.descriptor is not None

    # Helpers
    def nearest_gaussian_level(self) -> int:
        '''
        Refined level rounded to the nearest whole number, halves rounded up (the flagged choice).
        '''
        if not self.is_refined():
            raise RuntimeError("The keypoint has not been refined yet.")
        return int(np.floor(self.refined_level + 0.5))

    def is_maximum(self) -> bool:
        '''
        True if the contrast is positive (a DoG maximum).
        '''
        if not self.is_refined():
            raise RuntimeError("The keypoint has not been refined yet.")
        return self.contrast > 0

    def to_record(self) -> dict:
        '''
        Flat dictionary of all fields; descriptor values become descriptor_0 ... descriptor_{len-1}.
        '''
        record = {
            "octave": self.octave, "level": self.level, "x": self.x, "y": self.y,
            "refined_x": self.refined_x, "refined_y": self.refined_y, "refined_level": self.refined_level,
            "contrast": self.contrast, "orientation": self.orientation,
            "descriptor_length": 0 if self.descriptor is None else len(self.descriptor),
        }
        if self.descriptor is not None:
            for i, value in enumerate(self.descriptor):
                record[f"descriptor_{i}"] = float(value)
        return record

    def __repr__(self) -> str:
        if self.is_refined():
            position = f"refined=({self.refined_x:.3f}, {self.refined_y:.3f}, level {self.refined_level:.3f}), contrast={self.contrast:+.4f}"
        else:
            position = f"sample=({self.x}, {self.y}), not refined"
        angle = "none" if self.orientation is None else f"{np.degrees(self.orientation):.1f} deg"
        return (f"Keypoint(octave={self.octave}, level={self.level}, {position}, "
                f"orientation={angle}, descriptor={'yes' if self.has_descriptor() else 'no'})")
