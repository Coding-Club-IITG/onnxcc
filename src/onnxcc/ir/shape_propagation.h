#pragma once

#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/status.h"
#include "onnxcc/operators/op_registry.h"

namespace onnxcc {

// Fills out with the shape of every tensor in the graph: inputs, initializers and node outputs.
// Returns an error for an unsupported operator, a dynamic input or a node that fails validation.
// out is only changed on success
Status propagate_shapes(const Graph& graph, const OpRegistry& registry, TensorShapeMap& out);

}  // namespace onnxcc