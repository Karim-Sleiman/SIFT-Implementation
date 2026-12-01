'''
Repeatability of keypoints under a known transform (sections 3.2 and 5), counted from the transformed image back to the original.
'''
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

SCALE_TOLERANCE = np.sqrt(2) # section 3.2
ORIENTATION_TOLERANCE = np.radians(15) # section 5
COUNT_FIELDS = ("location_eligible", "location_matched", "orientation_eligible", "orientation_matched",
                "cond_locations", "cond_highest_agree", "cond_copies", "cond_all_agree")


def project_to_original(arrays: dict, matrix: np.ndarray) -> dict:
    '''
    Maps transformed-image x, y, sigma, theta back to the original image.
    '''
    inverse = np.linalg.inv(matrix)
    A = matrix[:2, :2]
    xy = inverse @ np.vstack([arrays["x"], arrays["y"], np.ones(len(arrays["x"]))])
    sigma = arrays["sigma"] / np.sqrt(abs(np.linalg.det(A)))
    # Orientation is a gradient direction, which maps back by A^T (exact for any affine A; equals the inverse direction for similarities).
    theta = arrays.get("theta")
    if theta is not None and np.all(np.isnan(theta)):
        theta = None
    if theta is not None:
        g = A.T @ np.vstack([np.cos(theta), np.sin(theta)])
        theta = np.mod(np.arctan2(g[1], g[0]), 2 * np.pi)
    return {"x": xy[0], "y": xy[1], "sigma": sigma, "theta": theta}


def eligible(arrays: dict, mask: np.ndarray, radius_factor: float) -> np.ndarray:
    '''
    True where every pixel within radius_factor * sigma of the keypoint is valid (outside the frame counts as invalid).
    '''
    padded = np.pad(mask, 1, constant_values=False)
    distance = distance_transform_edt(padded)[1:-1, 1:-1] # distance to the nearest invalid pixel
    x, y = np.rint(arrays["x"]).astype(int), np.rint(arrays["y"]).astype(int)
    h, w = mask.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ok = np.zeros(len(x), dtype=bool)
    ok[inside] = distance[y[inside], x[inside]] > radius_factor * arrays["sigma"][inside] + 0.5
    return ok


def candidates(projected: dict, original: dict) -> list:
    '''
    For each projected keypoint, the original indices within sigma pixels and sqrt(2) in scale.
    '''
    n = len(projected["x"])
    if n == 0 or len(original["x"]) == 0:
        return [np.zeros(0, dtype=int) for _ in range(n)]
    tree = cKDTree(np.column_stack([original["x"], original["y"]]))
    neighbours = tree.query_ball_point(np.column_stack([projected["x"], projected["y"]]), r=projected["sigma"])
    out = []
    for i, near in enumerate(neighbours):
        c = np.array(near, dtype=int)
        ratio = original["sigma"][c] / projected["sigma"][i]
        out.append(c[(ratio <= SCALE_TOLERANCE) & (ratio >= 1 / SCALE_TOLERANCE)])
    return out


def within_tolerance(projected: dict, original: dict, index: np.ndarray) -> np.ndarray:
    '''
    Per projected keypoint i: original row index[i] is within sigma pixels, sqrt(2) in scale and 15 degrees.
    '''
    index = np.asarray(index, dtype=int)
    ox, oy, os_, ot = (np.asarray(original[k])[index] for k in ("x", "y", "sigma", "theta"))
    near = np.hypot(ox - projected["x"], oy - projected["y"]) <= projected["sigma"]
    ratio = os_ / projected["sigma"]
    scale = (ratio <= SCALE_TOLERANCE) & (ratio >= 1 / SCALE_TOLERANCE)
    angle = np.abs(np.mod(ot - projected["theta"] + np.pi, 2 * np.pi) - np.pi) <= ORIENTATION_TOLERANCE
    return near & scale & angle


def _agrees(theta: float, others: np.ndarray) -> bool:
    if len(others) == 0:
        return False
    return bool((np.abs(np.mod(others - theta + np.pi, 2 * np.pi) - np.pi) <= ORIENTATION_TOLERANCE).any())


def repeatability(original_edges: dict, original_oriented: dict, transformed_edges: dict, transformed_oriented: dict,
                  matrix: np.ndarray, mask: np.ndarray, radius_factor: float) -> dict:
    '''
    Counts per transformed-keypoint octave: {octave: {field: count}} for the fields in COUNT_FIELDS.
    '''
    per_octave = {}
    def add(octave, field, value=1):
        entry = per_octave.setdefault(int(octave), {f: 0 for f in COUNT_FIELDS})
        entry[field] += int(value)

    # Location and scale, on the after-edges lists (one per location).
    keep = eligible(transformed_edges, mask, radius_factor)
    loc_idx = np.flatnonzero(keep)
    projected = project_to_original({k: transformed_edges[k][loc_idx] for k in ("x", "y", "sigma")}, matrix)
    loc_cands = candidates(projected, original_edges)
    matched_loc = {}
    for i, c in zip(loc_idx, loc_cands):
        octave = transformed_edges["octave"][i]
        add(octave, "location_eligible")
        if len(c):
            add(octave, "location_matched")
            matched_loc[i] = c

    # Location, scale and orientation, on the oriented lists (one per orientation); eligibility follows the location.
    t_par, o_par = transformed_oriented["parent"], original_oriented["parent"]
    ori_idx = np.flatnonzero(keep[t_par]) if len(t_par) else np.zeros(0, dtype=int)
    t_proj = project_to_original({k: transformed_oriented[k][ori_idx] for k in ("x", "y", "sigma", "theta")}, matrix)
    ori_cands = candidates(t_proj, original_oriented)
    t_theta = {int(j): th for j, th in zip(ori_idx, t_proj["theta"] if len(ori_idx) else [])}
    for j, c in zip(ori_idx, ori_cands):
        octave = transformed_oriented["octave"][j]
        add(octave, "orientation_eligible")
        if _agrees(t_theta[int(j)], original_oriented["theta"][c]):
            add(octave, "orientation_matched")

    # Orientation agreement among location-and-scale matches (the paper's conditional rate, section 5).
    orig_copies = {}
    for k, p in enumerate(o_par):
        orig_copies.setdefault(int(p), []).append(k)
    trans_copies = {}
    for j in ori_idx:
        trans_copies.setdefault(int(t_par[j]), []).append(int(j))
    for i, c in matched_loc.items():
        copies = trans_copies.get(int(i), [])
        if not copies:
            continue
        octave = transformed_edges["octave"][i]
        highest_original = np.array([original_oriented["theta"][orig_copies[int(m)][0]] for m in c if int(m) in orig_copies])
        all_original = np.array([original_oriented["theta"][k] for m in c for k in orig_copies.get(int(m), [])])
        add(octave, "cond_locations")
        if _agrees(t_theta[copies[0]], highest_original):
            add(octave, "cond_highest_agree")
        for j in copies:
            add(octave, "cond_copies")
            if _agrees(t_theta[j], all_original):
                add(octave, "cond_all_agree")
    return per_octave


def total(per_octave: dict) -> dict:
    '''
    Sums the per-octave counts.
    '''
    return {f: sum(entry[f] for entry in per_octave.values()) for f in COUNT_FIELDS}
