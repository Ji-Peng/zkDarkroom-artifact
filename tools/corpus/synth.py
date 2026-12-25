#!/usr/bin/env python3
"""Generate reproducible synthetic Bayer frames."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from zkdb import encode

GOLDEN = 'c9ce7c1b62ad85305b11602753c7d42c274a9b1e9fb21f00d8fa8ed4e8688f63'
MASK = (1 << 64) - 1

def generate(width, height, seed):
    if width < 2 or height < 2 or width % 2 or height % 2 or not 0 <= seed <= MASK:
        raise ValueError('dimensions must be positive even numbers and seed a u64')
    state = seed
    data = np.empty((height, width), dtype=np.uint16)
    for y in range(height):
        for x in range(width):
            state = (state + 0x9e3779b97f4a7c15) & MASK
            z = state
            z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
            z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
            z ^= z >> 31
            value = 64 + x*7000//(width-1) + y*4000//(height-1) + z % 64
            if x >= width//2: value += 2500
            if y < height//4 and x < width//4: value = 2048
            if y >= height*3//4 and x < width//4: value = 64
            if y < height//4 and x >= width*3//4: value = 16383
            if z % 997 == 0: value = 16383
            data[y, x] = value
    return encode(0, 14, data, [64]*4, 16383, [1.0]*3, np.eye(3))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('--width', type=int, default=4000)
    parser.add_argument('--height', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        digest = hashlib.sha256(generate(64, 48, 1)).hexdigest()
        if digest != GOLDEN: raise SystemExit(f'self-test failed: {digest}')
        print('self-test passed:', digest)
    elif args.output:
        args.output.write_bytes(generate(args.width, args.height, args.seed))
    else: parser.error('output is required unless --self-test is given')
if __name__ == '__main__': main()
