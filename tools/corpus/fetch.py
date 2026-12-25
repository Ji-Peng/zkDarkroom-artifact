#!/usr/bin/env python3
"""Fetch and verify the optional RAW corpus."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*', help='manifest IDs (default: all)')
    args = parser.parse_args()
    with (ROOT / 'corpus/manifest.toml').open('rb') as f: entries = tomllib.load(f)['images']
    unknown = set(args.names) - entries.keys()
    if unknown: parser.error('unknown IDs: ' + ', '.join(sorted(unknown)))
    dest = ROOT / 'corpus/raw'
    dest.mkdir(parents=True, exist_ok=True)
    for name in args.names or entries:
        entry = entries[name]
        target = dest / (name + '.dng')
        if target.exists() and digest(target) == entry['sha256']:
            print(name, 'verified'); continue
        print(name, 'downloading', flush=True)
        with tempfile.NamedTemporaryFile(dir=dest, prefix='.download-', delete=False) as f:
            tmp = Path(f.name)
            try:
                with urllib.request.urlopen(entry['url']) as src:
                    while chunk := src.read(1024 * 1024): f.write(chunk)
                f.flush()
                if digest(tmp) != entry['sha256']: raise ValueError(f'{name}: SHA-256 mismatch')
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
        print(name, 'verified')
if __name__ == '__main__': main()
