'''
Descriptor database for matching (section 7): descriptors from several images, with each row's keypoint geometry.
'''
import numpy as np

import config.config as config

FIELDS = ("x", "y", "sigma", "theta")  # original-image pixels, kept for Stage 8 (Hough)


class MatchDatabase:
    def __init__(self, results: list, image_ids: list = None, object_ids: list = None):
        '''
        Stacks the descriptors of several ExtractionResults (extracted with describe=True).
        '''
        image_ids = list(range(len(results))) if image_ids is None else list(image_ids)
        object_ids = list(image_ids) if object_ids is None else list(object_ids)
        if not (len(results) == len(image_ids) == len(object_ids)):
            raise ValueError("results, image_ids and object_ids must have the same length.")

        widths = {np.asarray(r.descriptors).shape[1] for r in results if np.asarray(r.descriptors).ndim == 2 and len(r.descriptors)}
        if len(widths) > 1:
            raise ValueError(f"Descriptors of different lengths {sorted(widths)} cannot share a database.")
        width = widths.pop() if widths else config.DESCRIPTOR_ORIENTATION_BINS * config.DESCRIPTOR_WIDTH ** 2
        # image id -> (width, height) in original pixels, for the Hough centre and location bins (None if unknown)
        self.image_size = {i: (r.image_shape[1], r.image_shape[0]) if r.image_shape else None for r, i in zip(results, image_ids)}
        blocks, image, obj, keypoint = [], [], [], []
        geometry = {f: [] for f in FIELDS}
        for result, image_id, object_id in zip(results, image_ids, object_ids):
            if "described" not in result.arrays:
                raise ValueError(f"Image {image_id} has no descriptors; extract with describe=True.")
            d = np.asarray(result.descriptors, dtype=np.float64).reshape(-1, width)
            if len(d) != len(result.arrays["described"]["x"]):
                raise ValueError(f"Image {image_id}: {len(d)} descriptors but {len(result.arrays['described']['x'])} keypoints.")
            blocks.append(d)
            image.append(np.full(len(d), image_id))
            obj.append(np.full(len(d), object_id))
            keypoint.append(np.arange(len(d)))
            for f in FIELDS:
                geometry[f].append(np.asarray(result.arrays["described"][f], dtype=np.float64))

        self.descriptors = np.vstack(blocks) if blocks else np.zeros((0, width))
        self.image = np.concatenate(image) if image else np.zeros(0, dtype=int)
        self.object = np.concatenate(obj) if obj else np.zeros(0, dtype=int)
        self.keypoint = np.concatenate(keypoint) if keypoint else np.zeros(0, dtype=int)
        for f in FIELDS:
            setattr(self, f, np.concatenate(geometry[f]) if geometry[f] else np.zeros(0))
        self._tree = None

    def subset(self, rows: np.ndarray) -> "MatchDatabase":
        '''
        A new database holding only the given rows (in that order).
        '''
        rows = np.asarray(rows, dtype=int)
        sub = MatchDatabase.__new__(MatchDatabase)
        sub.image_size = dict(self.image_size)
        sub.descriptors = self.descriptors[rows]
        for name in ("image", "object", "keypoint") + FIELDS:
            setattr(sub, name, getattr(self, name)[rows])
        sub._tree = None
        return sub

    def __len__(self) -> int:
        return len(self.descriptors)

    def tree(self):
        '''
        k-d tree over the descriptors, built on first use.
        '''
        if self._tree is None:
            from matching.kdtree import KDTree
            self._tree = KDTree().build(self.descriptors)
        return self._tree
