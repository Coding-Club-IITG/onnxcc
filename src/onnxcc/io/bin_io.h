#pragma once

#include <span>
#include <string_view>
#include <vector>

#include "onnxcc/ir/status.h"
#include "onnxcc/ir/tensor_shape.h"

namespace onnxcc {

// .bin format (interface 5.6): raw contiguous float32, little-endian, no header.
// The file holds only the values. The shape comes from the model, not from the file.

// Writes data to path as raw float32. An existing file at path is overwritten.
// Returns an error Status if the file cannot be opened or written.
Status write_bin(std::string_view path, std::span<const float> data);

// Reads a .bin file that must hold exactly shape.num_elements() float32 values.
// Returns an error Status if:
//   - the shape is dynamic (a dimension is unknown, so the size is unknown)
//   - the file does not exist or is not a regular file
//   - the file size is not num_elements * 4 bytes (the message states both sizes)
// On error, out is not changed.
Status read_bin(std::string_view path, const TensorShape& shape, std::vector<float>& out);

}  // namespace onnxcc
