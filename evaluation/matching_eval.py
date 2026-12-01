'''
"Nearest descriptor in database" evaluation (sections 6.2 and 7): is a transformed keypoint's nearest database descriptor its true match?
'''
import numpy as np

import config.config as config
from evaluation.repeatability import eligible, project_to_original, within_tolerance
from matching.database import MatchDatabase
from matching.exact import ExactMatcher
from matching.bbf import BBFMatcher


def build_database(results: list, image_ids: list = None) -> MatchDatabase:
    '''
    MatchDatabase of the originals (extracted with descriptors, same settings as the queries).
    '''
    return MatchDatabase(results, image_ids)


def query_packet(result, mask: np.ndarray, matrix: np.ndarray) -> dict:
    '''
    The eligible described keypoints of a transformed image, with their descriptors and the transform.
    '''
    arrays = result.arrays["described"]
    keep = eligible(arrays, mask, config.EVAL_ELIGIBLE_RADIUS) if len(arrays["x"]) else np.zeros(0, dtype=bool)
    packet = {k: np.asarray(arrays[k])[keep] for k in ("x", "y", "sigma", "theta", "octave")}
    packet["descriptors"] = np.asarray(result.descriptors)[keep]
    packet["matrix"] = matrix
    return packet


def nearest_descriptor_eval(query_arrays: dict, descriptors: np.ndarray, eligible_mask: np.ndarray, matrix: np.ndarray,
                            database: MatchDatabase, image_id, method: str = "exact", bbf: BBFMatcher = None) -> dict:
    '''
    Per eligible query keypoint: nearest row, d1, d2, ratio, checked (BBF) and whether the nearest is its true match.
    '''
    idx = np.flatnonzero(eligible_mask)
    q = np.asarray(descriptors)[idx]
    if len(idx) == 0 or len(database) == 0:
        z = np.zeros(len(idx))
        return {"nearest": z.astype(int) - 1, "d1": z, "d2": z, "ratio": z, "correct": z.astype(bool), "checked": z.astype(int)}
    if method == "exact":
        found = ExactMatcher(database, different_object=False).two_nearest(q)
        checked = np.full(len(idx), len(database))
    else:
        bbf = bbf or BBFMatcher(database, different_object=False)
        rows = [bbf.two_nearest(v) for v in q]
        found = {k: np.array([r[k] for r in rows]) for k in ("nearest", "second", "d1", "d2")}
        checked = np.array([r["checked"] for r in rows])
    nearest = found["nearest"].astype(int)
    projected = project_to_original({k: np.asarray(query_arrays[k])[idx] for k in ("x", "y", "sigma", "theta")}, matrix)
    geometry = {"x": database.x, "y": database.y, "sigma": database.sigma, "theta": database.theta}
    correct = (database.image[nearest] == image_id) & within_tolerance(projected, geometry, nearest)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(found["d2"] > 0, found["d1"] / found["d2"], np.nan)
    return {"nearest": nearest, "d1": found["d1"], "d2": found["d2"], "ratio": ratio, "correct": correct, "checked": checked}


def evaluate_packet(packet: dict, database: MatchDatabase, image_id, method: str = "exact", bbf: BBFMatcher = None) -> dict:
    '''
    nearest_descriptor_eval on a query_packet (all of its keypoints are eligible).
    '''
    return nearest_descriptor_eval(packet, packet["descriptors"], np.ones(len(packet["x"]), dtype=bool), packet["matrix"],
                                   database, image_id, method, bbf)
