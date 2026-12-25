#!/usr/bin/env python3
"""Convert a visible DNG Bayer plane to ZKDB."""
import argparse
from pathlib import Path
import numpy as np
import rawpy
from zkdb import encode, PATTERNS

# LibRaw's cam_xyz maps XYZ to camera RGB; composed with the IEC sRGB matrix it gives the
# camera-to-linear-sRGB matrix applied after white balance (column vectors).
XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])

def dng_color_matrix(path, channels):
    """D65 XYZ-to-camera matrix from the DNG tags, for files LibRaw has no matrix for."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        tags = image.tag_v2
        # ColorMatrix2 (tag 50722) with CalibrationIlluminant2 (tag 50779) = 21 is D65.
        if len(channels) != 3 or tags.get(50779) != 21 or len(tags.get(50722, ())) != 9: return np.zeros((3, 3))
        return np.array(tags[50722], dtype=np.float64).reshape(3, 3)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--crop', type=int, nargs=4, required=True, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    p.add_argument('--bits', type=int, choices=(12, 14), default=14)
    args = p.parse_args()
    x, y, w, h = args.crop
    with rawpy.imread(str(args.input)) as raw:
        image = raw.raw_image_visible
        colors = raw.raw_colors_visible
        if min(x, y) < 0 or w <= 0 or h <= 0 or w % 2 or h % 2 or y+h > image.shape[0] or x+w > image.shape[1]:
            p.error('crop must have even positive dimensions and fit the visible plane')
        desc = raw.color_desc.decode('ascii')
        indices = colors[y:y+2, x:x+2]
        pattern = ''.join(desc[i] for i in indices.flat)
        if pattern not in PATTERNS or not np.array_equal(colors[y:y+h, x:x+w], np.tile(indices, (h//2, w//2))):
            p.error('input is not a supported 2x2 Bayer pattern')
        black = [int(raw.black_level_per_channel[i]) for i in indices.flat]
        white = int(raw.white_level)
        wb = np.array(raw.camera_whitebalance, dtype=np.float64)
        channels = [desc.index(c) for c in 'RGB']
        gains = wb[channels]
        if np.any(~np.isfinite(gains)) or np.any(gains <= 0): p.error('missing as-shot white balance')
        # rawpy exposes as-shot gains, not the literal AsShotNeutral tag.
        neutral = gains[1] / gains
        cam_xyz = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[channels, :]
        if not cam_xyz.any(): cam_xyz = dng_color_matrix(args.input, channels)
        # White-balanced camera white must map to sRGB white: normalize the rows of the
        # sRGB-to-camera matrix to unit sum before inverting it (as LibRaw/dcraw do).
        cam_srgb = cam_xyz @ np.linalg.inv(XYZ_TO_SRGB)
        sums = cam_srgb.sum(axis=1, keepdims=True)
        if not np.all(np.isfinite(sums)) or np.any(np.abs(sums) < 1e-9): p.error('degenerate camera color matrix')
        try: matrix = np.linalg.inv(cam_srgb / sums)
        except np.linalg.LinAlgError: p.error('missing or singular camera color matrix')
        output = encode(PATTERNS.index(pattern), args.bits, image[y:y+h, x:x+w], black, white, neutral, matrix)
    args.output.write_bytes(output)
    print(f'{w}x{h} {pattern}, black={black}, white={white}')
if __name__ == '__main__': main()
