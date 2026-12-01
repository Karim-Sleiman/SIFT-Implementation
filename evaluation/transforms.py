'''
Random image transforms for the repeatability experiments (section 3.2), recorded so they can be undone.
'''
import numpy as np
import skimage as ski

from utils.maths import Matrix


def sample_parameters(rng: np.random.Generator, noise: float = 0.01, tilt_deg: float = 0.0) -> dict:
    '''
    Draws rotation, scale, stretch, contrast, brightness and axes; noise and tilt are set, not drawn.
    '''
    return {
        "rotation": float(rng.uniform(0, 2 * np.pi)),
        "scale": float(rng.uniform(0.2, 0.9)),
        "stretch": float(rng.uniform(0.9, 1.1)),
        "stretch_axis": float(rng.uniform(0, np.pi)),
        "contrast": float(rng.uniform(0.8, 1.2)),
        "brightness": float(rng.uniform(-0.1, 0.1)),
        "tilt_axis": float(rng.uniform(0, np.pi)),
        "noise_seed": int(rng.integers(0, 2 ** 31 - 1)),
        "noise": float(noise),
        "tilt_deg": float(tilt_deg),
    }


def _axis_scale(angle: float, factor: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, -s], [s, c]])
    return r @ np.diag([factor, 1.0]) @ r.T


def linear_part(params: dict) -> np.ndarray:
    '''
    2x2 matrix acting on (x, y): scale * rotation * stretch * tilt foreshortening.
    '''
    c, s = np.cos(params["rotation"]), np.sin(params["rotation"])
    rotation = np.array([[c, -s], [s, c]])
    stretch = _axis_scale(params["stretch_axis"], params["stretch"])
    tilt = _axis_scale(params["tilt_axis"], np.cos(np.radians(params["tilt_deg"])))
    return params["scale"] * rotation @ stretch @ tilt


def affine_matrix(params: dict, shape: tuple):
    '''
    (3x3 matrix from original (x, y, 1) to transformed pixels, output shape), whole image kept in frame.
    '''
    h, w = shape
    A = linear_part(params)
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float64)
    mapped = corners @ A.T
    shift = -mapped.min(axis=0)
    M = np.eye(3)
    M[:2, :2] = A
    M[:2, 2] = shift
    out_w, out_h = np.ceil(mapped.max(axis=0) + shift).astype(int) + 1
    return M, (int(out_h), int(out_w))


def apply(image: np.ndarray, params: dict):
    '''
    (transformed image, valid-pixel mask): anti-alias blur, warp, a*I + b, noise.
    '''
    M, out_shape = affine_matrix(params, image.shape)
    h, w = image.shape

    # Anti-alias so the 0.5 camera-blur assumption still holds after shrinking.
    smallest = np.linalg.svd(M[:2, :2], compute_uv=False).min()
    pre_blur = 0.5 * np.sqrt(1 / smallest ** 2 - 1) if smallest < 1 else 0.0
    source = Matrix.gaussian_blur(image, pre_blur) if pre_blur > 0 else image

    # Warp with linear interpolation; skimage maps output (x, y) to input (x, y) with pixel centres at integers.
    inverse = np.linalg.inv(M)
    warped = ski.transform.warp(source, ski.transform.AffineTransform(matrix=inverse), output_shape=out_shape,
                                order=1, mode="constant", cval=0.0, preserve_range=True)
    ys, xs = np.mgrid[0:out_shape[0], 0:out_shape[1]]
    src = inverse @ np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    eps = 1e-9
    valid = ((src[0] >= -eps) & (src[0] <= w - 1 + eps) & (src[1] >= -eps) & (src[1] <= h - 1 + eps)).reshape(out_shape)

    out = np.clip(params["contrast"] * warped + params["brightness"], 0, 1)
    out[~valid] = 0.0
    if params["noise"] > 0:
        noise_rng = np.random.default_rng(params["noise_seed"])
        out = np.clip(out + params["noise"] * noise_rng.uniform(-1, 1, out.shape), 0, 1)
    return out.astype(np.float64), valid
