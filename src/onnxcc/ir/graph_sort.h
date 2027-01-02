#pragma once

#include <cstddef>
#include <vector>

#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/status.h"

namespace onnxcc {

// Fills order with indices into graph.nodes, producers before consumers.
// Ties go to the lowest index. Returns an error for a bad graph or a cycle.
// order is only changed on success
Status topological_sort(const Graph& graph, std::vector<std::size_t>& order);

}  // namespace onnxcc
