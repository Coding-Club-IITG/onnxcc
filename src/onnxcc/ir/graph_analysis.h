#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnxcc/ir/graph.h"
#include "onnxcc/ir/status.h"

namespace onnxcc {


struct ProducerConsumerMaps {
    // Graph inputs and initializers have no entry, no node produces them they are listed separately
    std::unordered_map<std::string, std::size_t> producer;

    // // Ascending, each node listed once. A tensor nobody reads has no entry
    std::unordered_map<std::string, std::vector<std::size_t>> consumer;
};

// Returns an error if a tensor has two producers, or if a node input or graph output has none.
// Cycles are not detected here. out is only changed on success
Status build_maps(const Graph& graph, ProducerConsumerMaps& out);

}  // namespace onnxcc
