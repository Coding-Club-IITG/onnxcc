#include "onnxcc/ir/graph_analysis.h"

#include <format>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace onnxcc {

Status build_maps(const Graph& graph, ProducerConsumerMaps& out) {
    ProducerConsumerMaps maps;

    // Tensors that exist as inputs or initializers
    std::unordered_set<std::string_view> inputs_initializers;
    for (const auto& input : graph.inputs) {
        inputs_initializers.insert(input.name);
    }
    for (const auto& init : graph.initializers) {
        inputs_initializers.insert(init.name);
    }

    // All producers first, so the result does not depend on node order
    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        const Node& node = graph.nodes[i];
        for (const auto& out_name : node.outputs) {
            // Absent optional output
            if (out_name.empty()) {
                continue;
            }

            //A single tensor can only have one producer
            //If node output already present in inputs or initializers
            if (inputs_initializers.contains(out_name)) {
                return Status::error(std::format(
                    "node '{}' ({}) produces tensor '{}', which is already a graph input or initializer",
                    node.name, node.op_type, out_name));
            }
            //If node output is also another nodes's output
            if (maps.producer.contains(out_name)) {
                return Status::error(std::format("tensor '{}' has two producers: node '{}' and node '{}'",
                                                 out_name, graph.nodes[maps.producer[out_name]].name, node.name));
            }
            maps.producer[out_name] = i;
        }
    }

    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        const Node& node = graph.nodes[i];
        for (const auto& in_name : node.inputs) {
            // Absent optional input
            if (in_name.empty()) {
                continue;
            }

            //Input tensor has no producer(dangling input)
            if (!maps.producer.contains(in_name) && !inputs_initializers.contains(in_name)) {
                return Status::error(std::format("node '{}' ({}) reads tensor '{}', which nothing produces",
                                                 node.name, node.op_type, in_name));
            }
            // A node can read the same tensor twice, e.g. Add(x, x). Counting only once
            auto& consumers = maps.consumer[in_name];
            if (consumers.empty() || consumers.back() != i) {
                consumers.push_back(i);
            }
        }
    }

    for (const auto& output : graph.outputs) {
        if (!maps.producer.contains(output.name) && !inputs_initializers.contains(output.name)) {
            return Status::error(std::format("graph output '{}' is not produced by any node", output.name));
        }
    }

    out = std::move(maps);
    return Status::ok_value();
}

}  // namespace onnxcc
