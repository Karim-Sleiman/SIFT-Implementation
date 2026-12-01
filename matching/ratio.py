'''
Distance-ratio test (section 7.1) and matching of query descriptors against a database.
'''
import numpy as np

import config.config as config
from data.match import Match
from matching.exact import ExactMatcher
from matching.bbf import BBFMatcher


def accept(d1: float, d2: float, ratio: float = None) -> bool:
    '''
    True when d1 / d2 <= ratio (0.8 exactly is accepted); rejects d2 = 0 and a missing second neighbour.
    '''
    r = config.MATCH_RATIO if ratio is None else ratio
    if not (d2 > 0) or not np.isfinite(d2):  # not in paper: identical neighbours are ambiguous; no second means no test
        return False
    return d1 * d1 <= (r * r) * (d2 * d2)  # r * r, not a typed 0.64: 0.8 ** 2 is 0.6400000000000001 in floating point


def _ratio(d1: float, d2: float) -> float:
    if d2 == 0:
        return float("nan")
    return float(d1 / d2)


def match(queries: np.ndarray, database, method: str = "bbf", ratio: float = None, max_candidates=None,
          different_object: bool = None) -> list:
    '''
    One Match per query row, each matched on its own (several queries may share a database row).
    '''
    queries = np.atleast_2d(np.asarray(queries, dtype=np.float64))
    if method == "exact":
        found = ExactMatcher(database, different_object).two_nearest(queries)
        rows = [{k: found[k][i] for k in ("nearest", "second", "d1", "d2")} | {"checked": None} for i in range(len(queries))]
    elif method == "bbf":
        matcher = BBFMatcher(database, max_candidates, different_object)
        rows = [matcher.two_nearest(q) for q in queries]
    else:
        raise ValueError(f"method must be 'exact' or 'bbf', got {method!r}.")
    return [Match(query=i, nearest=int(r["nearest"]), second=int(r["second"]), d1=float(r["d1"]), d2=float(r["d2"]),
                  ratio=_ratio(r["d1"], r["d2"]), accepted=accept(r["d1"], r["d2"], ratio), method=method,
                  checked=r["checked"]) for i, r in enumerate(rows)]
