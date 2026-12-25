# Bayer corpus tools

Python 3.10 or later, NumPy, rawpy and Pillow are required. Python 3.10 also needs `tomli`; Python 3.11 and later include the TOML parser. Install with `python -m pip install numpy rawpy Pillow tomli`. Rust tests additionally use the `sha256sum` command.

The manifest lists optional 14-bit DNGs under CC0 1.0. Images are downloaded from the source and are not part of this repository. Check the source licence before redistributing them. Crops are `[x, y, width, height]` relative to rawpy's visible plane, based on the DNG active-area dimensions; offsets are even and within one pixel pair of the center. The converter verifies that the chosen rectangle fits. The 6000×5000 crop is listed only where the documented crop dimensions permit it.

```sh
python tools/corpus/fetch.py ricoh_gr_iii   # omit the ID to fetch all
python tools/corpus/dng2zkdb.py corpus/raw/ricoh_gr_iii.dng corpus/ricoh.zkdb --crop 1010 512 4000 3000
python tools/corpus/synth.py corpus/synth.zkdb --width 64 --height 48 --seed 1
python tools/corpus/synth.py --self-test
python tools/corpus/float_develop.py corpus/synth.zkdb /tmp/synth.png --exposure 0 --tone 0
```

When LibRaw supplies no camera matrix (for example Sigma fp L), the converter falls back to the DNG `ColorMatrix2` tag if its calibration illuminant is D65.

The converter uses rawpy's as-shot white-balance gains to derive a green-normalized neutral, rather than reading the original DNG tag directly. Its color transform inverts LibRaw's XYZ-to-camera matrix and applies the standard D65 XYZ-to-linear-sRGB matrix; it does not perform chromatic adaptation or interpolate DNG calibration illuminants. Unsupported CFA patterns, missing metadata, invalid levels and out-of-range samples are rejected. The `--bits` option selects the sensor depth (14 by default); it is not inferred from the container.

The reference developer subtracts each position's black level, normalizes by white minus black, applies inverse neutral gains, then applies the 5×5 Malvar-He-Cutler filters with reflected boundaries. It applies the color matrix, exposure in stops, optional `x / (1 + tone*x)` compression, clipping, sRGB transfer function and round-half-up conversion to 8 bits. It is a numerical reference, not a camera's proprietary rendering.
