#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/status.h"

namespace onnxcc::parser {

// Checks that path names an existing regular file, without opening it.
// Returns an error Status if the file does not exist or is not a regular file (a directory,
// a device, a fifo). parse_file and the CLI both use it, so a bad path reads the same everywhere.
Status check_model_file(std::string_view path);

// Reads an ONNX model from a file on disk and fills out.
// Returns an error Status if:
//   - the file does not exist (path is included in the error message)
//   - the file is not a regular file (e.g. a directory)
//   - the file is larger than 2 GiB (protobuf cannot parse it, external data is not supported)
//   - the bytes are not a valid ONNX model
//   - the model has no ir_version, no opset for the default domain, or uses an unsupported data type
// out is only changed on success, a failed parse leaves it exactly as it was.
//
// warnings is optional. When given, findings that do not stop the parse (an ir_version newer than
// this build knows, an opset outside the tested range) are appended to it. The parser never
// prints, the caller decides where warnings are shown.
Status parse_file(std::string_view path, Graph& out, std::vector<std::string>* warnings = nullptr);

// Reads an ONNX model from raw bytes already in memory.
// Useful for testing with truncated, zero-byte, or crafted inputs.
// Returns an error Status under the same conditions as parse_file, minus the file checks.
// out and warnings behave as in parse_file.
Status parse_bytes(std::span<const std::byte> bytes, Graph& out, std::vector<std::string>* warnings = nullptr);

}
