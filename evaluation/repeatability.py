'''
Repeatability of keypoints under a known transform (sections 3.2 and 5), counted from the transformed image back to the original.
'''
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

SCALE_TOLERANCE = np.sqrt(2) # section 3.2
ORIENTATION_TOLERANCE = np.radians(15) # section 5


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


def match(projected: dict, original: dict, use_orientation: bool) -> np.ndarray:
    '''
    True for each projected keypoint with an original keypoint within sigma pixels, sqrt(2) in scale (and 15 degrees).
    '''
    n = len(projected["x"])
    found = np.zeros(n, dtype=bool)
    if n == 0 or len(original["x"]) == 0:
        return found
    tree = cKDTree(np.column_stack([original["x"], original["y"]]))
    neighbours = tree.query_ball_point(np.column_stack([projected["x"], projected["y"]]), r=projected["sigma"])
    for i, candidates in enumerate(neighbours):
        if not candidates:
            continue
        c = np.array(candidates)
        ratio = original["sigma"][c] / projected["sigma"][i]
        ok = (ratio <= SCALE_TOLERANCE) & (ratio >= 1 / SCALE_TOLERANCE)
        if use_orientation:
            diff = np.abs(np.mod(original["theta"][c] - projected["theta"][i] + np.pi, 2 * np.pi) - np.pi)
            ok &= diff <= ORIENTATION_TOLERANCE
        found[i] = bool(ok.any())
    return found


def repeatability(original_edges: dict, original_oriented: dict, transformed_edges: dict, transformed_oriented: dict,
                  matrix: np.ndarray, mask: np.ndarray, radius_factor: float) -> dict:
    '''
    Eligible and matched counts for location+scale (after-edges lists) and +orientation (oriented lists).
    '''
    out = {}
    for name, (orig, trans, use_ori) in {"location": (original_edges, transformed_edges, False),
                                         "orientation": (original_oriented, transformed_oriented, True)}.items():
        keep = eligible(trans, mask, radius_factor)
        subset = {k: v[keep] for k, v in trans.items() if v is not None}
        projected = project_to_original(subset, matrix)
        matched = match(projected, orig, use_ori)
        out[f"{name}_eligible"] = int(keep.sum())
        out[f"{name}_matched"] = int(matched.sum())
    return out
