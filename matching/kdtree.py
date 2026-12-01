'''
k-d tree for Best-Bin-First search (section 7.2): split on the highest-variance dimension at its median.
'''
import numpy as np

import config.config as config


class KDTree:
    def __init__(self, leaf_size: int = None):
        '''
        Empty tree; call build().
        '''
        self.leaf_size = config.KDTREE_LEAF_SIZE if leaf_size is None else int(leaf_size)
        if self.leaf_size < 1:
            raise ValueError(f"leaf size must be at least 1, got {self.leaf_size}.")
        self.points = None
        # Per node: split dimension (-1 for a leaf), split value, children, and for leaves a slice of `order`.
        self.dim = self.value = self.left = self.right = self.start = self.stop = None
        self.order = None

    def build(self, descriptors: np.ndarray) -> "KDTree":
        '''
        Builds the tree over the rows of descriptors; returns self.
        '''
        self.points = np.asarray(descriptors, dtype=np.float64)
        dim, value, left, right, start, stop = [], [], [], [], [], []
        order = []

        def new_node():
            for lst, v in ((dim, -1), (value, 0.0), (left, -1), (right, -1), (start, 0), (stop, 0)):
                lst.append(v)
            return len(dim) - 1

        root = new_node()
        stack = [(root, np.arange(len(self.points)))]
        while stack:
            node, idx = stack.pop()
            if len(idx) <= self.leaf_size:
                start[node], stop[node] = len(order), len(order) + len(idx)
                order.extend(idx.tolist())
                continue
            pts = self.points[idx]
            d = int(np.argmax(pts.var(axis=0)))
            mid = len(idx) // 2
            part = np.argpartition(pts[:, d], mid)
            lower, upper = idx[part[:mid]], idx[part[mid:]]
            v_low, v_up = pts[part[:mid], d].max(), pts[part[mid], d]  # part[mid] holds the smallest upper value
            dim[node] = d
            value[node] = float(v_up) if len(idx) % 2 else float((v_low + v_up) / 2)  # median
            left[node], right[node] = new_node(), new_node()
            stack.append((right[node], upper))
            stack.append((left[node], lower))

        self.dim, self.value = np.array(dim), np.array(value)
        self.left, self.right = np.array(left), np.array(right)
        self.start, self.stop = np.array(start), np.array(stop)
        self.order = np.array(order, dtype=int)
        return self

    def is_leaf(self, node: int) -> bool:
        return self.dim[node] < 0

    def leaf_rows(self, node: int) -> np.ndarray:
        return self.order[self.start[node]:self.stop[node]]

    def __len__(self) -> int:
        return len(self.dim)
