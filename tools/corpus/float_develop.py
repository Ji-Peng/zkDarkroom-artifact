#!/usr/bin/env python3
"""Float64 reference Bayer development to an 8-bit sRGB PNG."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from zkdb import read, PATTERNS

# Malvar-He-Cutler filters, divided by 8. Boundary samples use reflection.
G = np.array([[0,0,-1,0,0],[0,0,2,0,0],[-1,2,4,2,-1],[0,0,2,0,0],[0,0,-1,0,0]], dtype=float)/8
H = np.array([[0,0,0.5,0,0],[0,-1,0,-1,0],[-1,4,5,4,-1],[0,-1,0,-1,0],[0,0,0.5,0,0]], dtype=float)/8
X = np.array([[0,0,-1.5,0,0],[0,2,0,2,0],[-1.5,0,6,0,-1.5],[0,2,0,2,0],[0,0,-1.5,0,0]], dtype=float)/8

def convolve(image, kernel):
    padded = np.pad(image, 2, mode='reflect')
    result = np.zeros_like(image)
    for y in range(5):
        for x in range(5):
            if kernel[y, x]: result += kernel[y, x] * padded[y:y+image.shape[0], x:x+image.shape[1]]
    return result

def develop(frame, exposure=0.0, tone=0.0):
    cfa, _, data, black, white, neutral, matrix = frame
    if not np.isfinite(exposure) or not np.isfinite(tone) or tone < 0: raise ValueError('invalid exposure or tone')
    h, w = data.shape
    pattern = PATTERNS[cfa]
    mosaic = np.empty((h, w), dtype=np.float64)
    masks = {c: np.zeros((h, w), dtype=bool) for c in 'RGB'}
    for i, c in enumerate(pattern):
        sl = (slice(i//2, None, 2), slice(i%2, None, 2))
        masks[c][sl] = True
        mosaic[sl] = np.maximum(data[sl].astype(np.float64) - black[i], 0) / (white-black[i]) / neutral['RGB'.index(c)]
    green = convolve(mosaic, G)
    horiz = convolve(mosaic, H)
    vert = convolve(mosaic, H.T)
    cross = convolve(mosaic, X)
    rgb = np.empty((h, w, 3), dtype=np.float64)
    rgb[:, :, 1] = np.where(masks['G'], mosaic, green)
    for channel, color, opposite in ((0, 'R', 'B'), (2, 'B', 'R')):
        # At green sites, select the filter aligned with the target colour.
        rows = np.zeros((h, w), dtype=bool)
        for i, c in enumerate(pattern):
            if c == 'G' and pattern[i ^ 1] == color: rows[i//2::2, i%2::2] = True
        rgb[:, :, channel] = np.where(masks[color], mosaic, np.where(masks[opposite], cross, np.where(rows, horiz, vert)))
    rgb = np.maximum(rgb @ matrix.T * (2.0 ** exposure), 0)
    if tone: rgb = rgb / (1 + tone * rgb)
    rgb = np.clip(rgb, 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1/2.4) - 0.055)
    return np.floor(rgb * 255 + 0.5).astype(np.uint8)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--exposure', type=float, default=0, help='exposure in stops')
    p.add_argument('--tone', type=float, default=0, help='nonnegative compression strength; 0 disables')
    args = p.parse_args()
    Image.fromarray(develop(read(args.input), args.exposure, args.tone), 'RGB').save(args.output)
if __name__ == '__main__': main()
