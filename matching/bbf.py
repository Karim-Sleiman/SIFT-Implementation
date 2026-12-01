'''
Best-Bin-First search on a k-d tree (section 7.2): approximate nearest and second-nearest neighbours.
'''
import heapq
import itertools

import numpy as np

import config.config as config


class BBFMatcher:
    def __init__(self, database, max_candidates=None, different_object: bool = None):
        '''
        Uses the database's k-d tree; max_candidates=None takes the config value, float("inf") removes the limit.
        '''
        self.database = database
        self.tree = database.tree()
        self.max_candidates = config.BBF_MAX_CANDIDATES if max_candidates is None else max_candidates
        self.different_object = config.SECOND_NEIGHBOUR_DIFFERENT_OBJECT if different_object is None else different_object

    def two_nearest(self, query: np.ndarray) -> dict:
        '''
        nearest, second (-1 if none), d1, d2 (inf if none) and the number of points checked, for one query.
        '''
        q = np.asarray(query, dtype=np.float64)
        tree, points, objects = self.tree, self.tree.points, self.database.object
        best = [np.inf, -1, np.inf, -1]  # d1², nearest, d2², second
        checked = 0
        if len(points) == 0:
            return self._result(best, checked)

        counter = itertools.count()  # tie-break so the heap never compares offsets
        # Heap entry: (squared distance from q to the bin, tie-break, node, {dimension: offset on the far side}).
        heap = [(0.0, next(counter), 0, {})]
        while heap and checked < self.max_candidates:
            dist, _, node, offsets = heapq.heappop(heap)
            if dist > best[2]:  # not in paper: every remaining bin is farther than the second-best, so the answer is exact
                break
            while not tree.is_leaf(node):
                d, split = tree.dim[node], tree.value[node]
                diff = q[d] - split
                near, far = (tree.left[node], tree.right[node]) if diff < 0 else (tree.right[node], tree.left[node])
                far_offsets = dict(offsets)
                far_offsets[d] = diff
                heapq.heappush(heap, (dist - offsets.get(d, 0.0) ** 2 + diff * diff, next(counter), far, far_offsets))
                node = near
            for row in tree.leaf_rows(node):
                if checked >= self.max_candidates:
                    break
                checked += 1
                self._consider(best, float(np.sum((points[row] - q) ** 2)), int(row), objects)
        return self._result(best, checked)

    def _consider(self, best: list, sq: float, row: int, objects: np.ndarray):
        '''
        Updates [d1², nearest, d2², second] with one checked point.
        '''
        if self.different_object:
            if sq < best[0]:
                if best[1] >= 0 and objects[row] != objects[best[1]]:
                    best[2], best[3] = best[0], best[1]  # the old nearest is the closest of another object
                best[0], best[1] = sq, row
            elif sq < best[2] and objects[row] != objects[best[1]]:
                best[2], best[3] = sq, row
        else:
            if sq < best[0]:
                best[2], best[3] = best[0], best[1]
                best[0], best[1] = sq, row
            elif sq < best[2]:
                best[2], best[3] = sq, row

    @staticmethod
    def _result(best: list, checked: int) -> dict:
        return {"nearest": best[1], "second": best[3], "d1": float(np.sqrt(best[0])), "d2": float(np.sqrt(best[2])),
                "checked": checked}
