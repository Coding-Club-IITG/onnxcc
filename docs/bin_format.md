# The .bin tensor format

`onnxcc run` reads its input and writes its output as `.bin` files. The golden files from
`scripts/generate_golden.py` (`expected_<model>.bin`) use the same format.

## Layout

- **float32 only**, 4 bytes per value (IEEE 754 single precision)
- **little-endian**: the lowest byte of each value comes first
- **no header**: the file holds only the values, back to back
- **row-major order**: for shape `[2, 3]`, the 3 values of row 0 come first, then the 3 values of row 1

The file does not store the shape. The shape comes from the model's input or output.
So the file size must be exactly:

```
number of elements * 4 bytes
```

For example, the input of `mlp.onnx` has shape `[1, 4]`, so its file is 1 * 4 * 4 = 16 bytes.
If the size is different, `onnxcc` stops with an error that states both sizes:

```
'in.bin' has 12 bytes but shape [1, 4] needs 16 bytes (float32)
```

## Byte example

The value `1.0` is `0x3F800000`. Little-endian stores it as these 4 bytes:

```
00 00 80 3F
```

## Reading and writing it from Python

```python
import numpy as np

x = np.fromfile("out.bin", dtype="<f4").reshape(1, 2)   # read
x.astype("<f4").tofile("in.bin")                         # write
```

`"<f4"` means little-endian (`<`) 4-byte float (`f4`). Always give the shape when you read,
because the file does not have it.

`scripts/npy_bin.py` converts between `.npy` and `.bin`:

```
python scripts/npy_bin.py to-bin in.npy in.bin
python scripts/npy_bin.py to-npy out.bin out.npy --shape 1,2
```

## Reading and writing it from C++

`src/onnxcc/io/bin_io.h`:

- `write_bin(path, data)` writes the floats. An existing file is overwritten.
- `read_bin(path, shape, out)` checks the file size against the shape and reads the floats.
  It returns an error Status for a dynamic shape, a missing file, a path that is not a regular
  file, or a wrong size. On error, `out` is not changed.
