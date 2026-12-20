#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/status.h"

// Internal contract between parser stages.
// parser.cpp uses protobuf directly and is the ONLY file that includes
// <onnx/onnx_pb.h>. This header only forward-declares the ONNX type it names, so including it
// never pulls protobuf in and future tasks never need to link against protobuf directly.
namespace onnx {
class ModelProto;
}

namespace onnxcc::parser::internal {

// Error Status if a model of this many bytes is too large to parse (over INT_MAX).
// Separate from parse_bytes so the limit can be tested without a 2 GiB buffer.
Status check_model_size(std::size_t bytes);

// Converts a decoded protobuf ModelProto into the Graph IR.
// Returns an error Status if:
//   - the model has no graph
//   - the model has no ir_version, or no opset for the default domain
//   - a tensor uses an unsupported DataType
//   - a required field is missing
// out is only changed on success. warnings is optional, see parse_file in parser.h.
Status model_to_graph(const onnx::ModelProto& model, Graph& out,
                      std::vector<std::string>* warnings = nullptr);

}
