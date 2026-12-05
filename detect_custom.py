'''
Detect SIFT keypoints with chosen parameters and draw them; values are applied through override(), so config.py never changes.
Usage: python detect_custom.py <image_path> [--sigma0 S] [--scales N] [--no-doubling] [--contrast C] [--edge-ratio R]
       [--descriptor-width N] [--descriptor-bins R] [--min-octave-size P] [--border-mode M] [--out <png_path>] [--show]
'''
import argparse
import os

import config.config as config
from visualization import script_utils as su

OPTIONS = {  # argument -> (config key, type, help)
    "sigma0": ("BASE_SIGMA", float, "prior smoothing sigma0 of each octave's base level (section 3.3)"),
    "scales": ("SCALE_SAMPLES", int, "scales sampled per octave, s (section 3.2)"),
    "contrast": ("CONTRAST_THRESHOLD", float, "DoG contrast threshold for pixel values in [0, 1], stated for s = 3 (section 4)"),
    "edge_ratio": ("EDGE_RATIO", float, "largest allowed ratio of principal curvatures, r (section 4.1)"),
    "descriptor_width": ("DESCRIPTOR_WIDTH", int, "descriptor width n: n x n cells (section 6.1)"),
    "descriptor_bins": ("DESCRIPTOR_ORIENTATION_BINS", int, "orientation bins per descriptor cell, r (section 6.1)"),
    "min_octave_size": ("MIN_OCTAVE_SIZE", int, "smallest octave side in pixels; octaves stop below it"),
}
BORDER_MODES = ("reflection", "replication", "zeros")


def parse():
    parser = argparse.ArgumentParser(description="Detect SIFT keypoints with chosen parameters and draw them. "
                                                 "Defaults come from config/config.py, which is never changed.",
                                     formatter_class=su.DefaultsFormatter)
    parser.add_argument("image", help="path to the image")
    for arg, (key, typ, text) in OPTIONS.items():
        parser.add_argument("--" + arg.replace("_", "-"), type=typ, default=getattr(config, key), help=text)
    parser.add_argument("--no-doubling", action="store_true", help=f"do not double the image first (config: DOUBLING_FLAG = {config.DOUBLING_FLAG})")
    parser.add_argument("--border-mode", choices=BORDER_MODES, default=config.BORDER_MODE, help="how blurring treats the image border")
    parser.add_argument("--out", default=None, help="output PNG (default: <image_name>_keypoints_custom.png in the working directory)")
    parser.add_argument("--show", action="store_true", help="also open the figure in a window")
    args = parser.parse_args()

    for arg, low in (("scales", 1), ("descriptor_width", 1), ("descriptor_bins", 1), ("min_octave_size", 8)):
        if getattr(args, arg) < low:
            parser.error(f"--{arg.replace('_', '-')} must be at least {low}")
    for arg in ("sigma0", "contrast"):
        if getattr(args, arg) <= 0:
            parser.error(f"--{arg} must be positive")
    if args.edge_ratio < 1:
        parser.error("--edge-ratio must be at least 1 (it is a ratio of curvatures)")
    overrides = {key: getattr(args, arg) for arg, (key, _, _) in OPTIONS.items()}
    overrides["DOUBLING_FLAG"] = not args.no_doubling
    overrides["BORDER_MODE"] = args.border_mode
    return parser, args, overrides


def main():
    parser, args, overrides = parse()
    su.use_backend(args.show)
    from processing.extractor import Extractor, override
    from processing.sigma import Sigma
    from processing.detection import Detection

    image = su.load_image(args.image)
    name = os.path.basename(args.image)
    with override(overrides):
        try:  # the Sigma class rejects impossible combinations (for example sigma0 below the input blur)
            sigma = Sigma(sigma_zero=config.BASE_SIGMA, scale_samples=config.SCALE_SAMPLES, doubling_flag=config.DOUBLING_FLAG,
                          min_octave_size=config.MIN_OCTAVE_SIZE, sigma_camera_blur=config.CAMERA_SIGMA)
            octaves = sigma.number_of_octaves(image.shape)
        except ValueError as e:
            blur = config.CAMERA_SIGMA * (2 if config.DOUBLING_FLAG else 1)
            parser.error(f"{e} (--sigma0 must be at least the input blur, {blur} here)")
        dog_threshold = Detection.contrast_threshold(type("D", (), {"sigma": sigma})())
    print(f"{name}: {image.shape[1]} x {image.shape[0]} pixels")
    print("effective settings:")
    for key, value in overrides.items():
        changed = "" if value == getattr(config, key) else f"   (config: {getattr(config, key)})"
        print(f"  {key} = {value}{changed}")
    print(f"  -> {octaves} octaves, DoG threshold {dog_threshold:.5f}, descriptor length "
          f"{overrides['DESCRIPTOR_WIDTH'] ** 2 * overrides['DESCRIPTOR_ORIENTATION_BINS']}")

    result, seconds = su.timed_extract(Extractor(overrides), image)
    su.print_counts(result, seconds)
    out = args.out or f"{os.path.splitext(name)[0]}_keypoints_custom.png"
    changed = ", ".join(f"{k}={v}" for k, v in overrides.items() if v != getattr(config, k)) or "default settings"
    fig = su.keypoint_figure(image, result, f"{name} ({changed}): {result.counts['after_edges']} keypoint locations, "
                                            f"{result.counts['oriented']} oriented keypoints")
    su.finish(fig, out, args.show)


if __name__ == "__main__":
    main()
