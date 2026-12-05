'''
Detect SIFT keypoints (Lowe 2004, default settings) on one image and draw them.
Usage: python detect.py <image_path> [--out <png_path>] [--show]
'''
import argparse
import os

from visualization import script_utils as su


def main():
    parser = argparse.ArgumentParser(description="Detect SIFT keypoints with the default settings and draw them.",
                                     formatter_class=su.DefaultsFormatter)
    parser.add_argument("image", help="path to the image (any format scikit-image reads)")
    parser.add_argument("--out", default=None, help="output PNG (default: <image_name>_keypoints.png in the working directory)")
    parser.add_argument("--show", action="store_true", help="also open the figure in a window")
    args = parser.parse_args()
    su.use_backend(args.show)

    from processing.extractor import Extractor
    image = su.load_image(args.image)
    name = os.path.basename(args.image)
    print(f"{name}: {image.shape[1]} x {image.shape[0]} pixels")
    result, seconds = su.timed_extract(Extractor(), image)
    su.print_counts(result, seconds)
    out = args.out or f"{os.path.splitext(name)[0]}_keypoints.png"
    fig = su.keypoint_figure(image, result, f"{name}: {result.counts['after_edges']} keypoint locations, "
                                            f"{result.counts['oriented']} oriented keypoints")
    su.finish(fig, out, args.show)


if __name__ == "__main__":
    main()
