'''
Exact nearest and second-nearest neighbours by Euclidean distance (section 7.1); the reference for BBF.
'''
import numpy as np

import config.config as config

CHUNK_ENTRIES = 25_000_000  # distance-table entries per chunk (about 200 MB of float64)


class ExactMatcher:
    def __init__(self, database, different_object: bool = None):
        '''
        Compares queries with every database row.
        '''
        self.database = database
        self.different_object = config.SECOND_NEIGHBOUR_DIFFERENT_OBJECT if different_object is None else different_object

    def two_nearest(self, queries: np.ndarray) -> dict:
        '''
        Per query: nearest, second (-1 if none), d1, d2 (inf if none), in chunks of queries.
        '''
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float64))
        db = self.database.descriptors
        n, m = len(queries), len(db)
        out = {"nearest": np.full(n, -1), "second": np.full(n, -1), "d1": np.full(n, np.inf), "d2": np.full(n, np.inf)}
        if n == 0 or m == 0:
            return out
        db_sq = np.einsum("ij,ij->i", db, db)
        chunk = max(1, CHUNK_ENTRIES // m)
        rows = np.arange(m)
        for start in range(0, n, chunk):
            q = queries[start:start + chunk]
            sq = np.einsum("ij,ij->i", q, q)[:, None] + db_sq[None, :] - 2.0 * q @ db.T  # ranking only
            nearest = np.argmin(sq, axis=1)
            if self.different_object:
                sq[self.database.object[None, :] == self.database.object[nearest][:, None]] = np.inf
            else:
                sq[np.arange(len(q)), nearest] = np.inf
            second = np.argmin(sq, axis=1)
            has_second = np.isfinite(sq[np.arange(len(q)), second])
            second = np.where(has_second, second, -1)

            # Exact distances for the chosen rows (the expanded form above loses precision near 0).
            d1 = np.linalg.norm(q - db[nearest], axis=1)
            d2 = np.where(has_second, np.linalg.norm(q - db[np.maximum(second, 0)], axis=1), np.inf)
            if not self.different_object:  # keep d1 <= d2 if rounding swapped a near-tie
                swap = has_second & (d2 < d1)
                nearest[swap], second[swap] = second[swap], nearest[swap]
                d1[swap], d2[swap] = d2[swap], d1[swap]
            sl = slice(start, start + len(q))
            out["nearest"][sl], out["second"][sl], out["d1"][sl], out["d2"][sl] = rows[nearest], second, d1, d2
        return out
