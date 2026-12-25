"""ZKDB v1 serialization shared by the corpus tools."""
import struct
import numpy as np

HEADER = struct.Struct('<4sHBBII4HHH3d9d')
PATTERNS = ('RGGB', 'GRBG', 'GBRG', 'BGGR')

def encode(cfa, bits, data, black, white, neutral, matrix):
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError('Bayer data must be two-dimensional')
    h, w = data.shape
    if cfa not in range(4) or bits not in (12, 14) or not w or not h or w % 2 or h % 2:
        raise ValueError('invalid CFA, bit depth, or dimensions')
    if len(black) != 4 or not 0 < white < 2**bits or any(b < 0 or b >= white for b in black):
        raise ValueError('invalid black or white level')
    if np.any(data < 0) or np.any(data >= 2**bits):
        raise ValueError('sample outside bit depth')
    neutral = np.asarray(neutral, dtype=np.float64).reshape(3)
    matrix = np.asarray(matrix, dtype=np.float64).reshape(9)
    if not np.all(np.isfinite(neutral)) or np.any(neutral <= 0) or not np.all(np.isfinite(matrix)):
        raise ValueError('invalid metadata')
    return HEADER.pack(b'ZKDB', 1, cfa, bits, w, h, *black, white, 0, *neutral, *matrix) + data.astype('<u2').tobytes()

def read(path):
    payload = path.read_bytes()
    if len(payload) < HEADER.size:
        raise ValueError('truncated header')
    magic, version, cfa, bits, w, h, *rest = HEADER.unpack_from(payload)
    black, white, reserved = rest[:4], rest[4], rest[5]
    neutral, matrix = rest[6:9], rest[9:18]
    if magic != b'ZKDB' or version != 1 or reserved or len(payload) != HEADER.size + 2*w*h:
        raise ValueError('invalid header or length')
    data = np.frombuffer(payload, dtype='<u2', offset=HEADER.size).reshape(h, w)
    encode(cfa, bits, data, black, white, neutral, matrix)
    return cfa, bits, data, black, white, np.array(neutral), np.array(matrix).reshape(3, 3)
