"""Convert between .npy and the raw float32 .bin format that onnxcc uses (docs/bin_format.md).

    python scripts/npy_bin.py to-bin in.npy in.bin
    python scripts/npy_bin.py to-npy out.bin out.npy --shape 1,2
"""
import argparse
import os
import sys

import numpy as np

# little-endian 4-byte float, the only format onnxcc reads and writes
BIN_DTYPE = np.dtype("<f4")


def to_bin(src, dst):
    arr = np.load(src)
    # float64 -> float32 is expected (numpy's default), but int -> float32 silently rounds
    # anything above 2^24 (16777217 becomes 16777216), so refuse non-float arrays
    if not np.issubdtype(arr.dtype, np.floating):
        sys.exit(f"error: '{src}' holds {arr.dtype}, onnxcc only takes float arrays")
    # astype converts float64 or big-endian arrays, ascontiguousarray makes the bytes row-major
    out = np.ascontiguousarray(arr.astype(BIN_DTYPE))
    out.tofile(dst)
    # the .bin keeps no shape, so print it for whoever reads the file back
    print(f"wrote {dst}: shape {list(out.shape)}, {out.nbytes} bytes")


def to_npy(src, dst, shape):
    expected = int(np.prod(shape)) * BIN_DTYPE.itemsize
    actual = os.path.getsize(src)
    # same check as read_bin in C++: the file size is the only thing we can verify
    if actual != expected:
        sys.exit(f"error: '{src}' has {actual} bytes but shape {shape} needs {expected} bytes (float32)")
    arr = np.fromfile(src, dtype=BIN_DTYPE).reshape(shape)
    # np.save adds .npy when it is missing, add it here so the printed name is the real file
    if not dst.endswith(".npy"):
        dst += ".npy"
    np.save(dst, arr)
    print(f"wrote {dst}: shape {shape}")


def parse_shape(text):
    try:
        dims = [int(d) for d in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"shape must look like 1,4 (got '{text}')")
    if any(d < 0 for d in dims):
        raise argparse.ArgumentTypeError(f"shape cannot have negative dims (got '{text}')")
    return dims


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("to-bin", help=".npy -> .bin")
    b.add_argument("src")
    b.add_argument("dst")

    n = sub.add_parser("to-npy", help=".bin -> .npy (needs --shape, the .bin has none)")
    n.add_argument("src")
    n.add_argument("dst")
    n.add_argument("--shape", required=True, type=parse_shape, help="comma separated, e.g. 1,4")

    args = p.parse_args()
    if args.cmd == "to-bin":
        to_bin(args.src, args.dst)
    else:
        to_npy(args.src, args.dst, args.shape)


if __name__ == "__main__":
    main()
