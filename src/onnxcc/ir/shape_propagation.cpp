#include "onnxcc/ir/shape_propagation.h"
#include "onnxcc/ir/graph_sort.h"

#include <cstddef>
#include <stdexcept>
#include <vector>
#include <format>
#include <utility>

namespace onnxcc {

Status propagate_shapes(const Graph& graph, const OpRegistry& registry, TensorShapeMap& out) {
    TensorShapeMap shapes;

    for (const Tensor& input : graph.inputs) {
        if (input.shape.is_dynamic()) {
            return Status::error(std::format("graph input '{}' has a dynamic shape {}",
                                             input.name, input.shape.to_string()));
        }
        shapes[input.name] = input.shape;
    }

    for (const Tensor& initializer : graph.initializers) {
        shapes[initializer.name] = initializer.shape;
    }

    std::vector<std::size_t> order;
    const Status sorted = topological_sort(graph, order);
    if (!sorted.ok()) {
        return sorted;
    }

    for (std::size_t index : order) {
        const Node& node = graph.nodes[index];
        const OpCompiler* compiler = registry.get(node.op_type);
        if (compiler == nullptr) {
            return Status::error(std::format("node '{}': unsupported operator '{}'",
                                             node.name, node.op_type));
        }

        const Status status = compiler->validate(node, graph, shapes);
        if (!status.ok()) {
            return status;
        }

        const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);
        if (out_shapes.size() != node.outputs.size()) {
            throw std::logic_error(std::format("node '{}': infer_shape returned {} shapes for {} outputs",
                                               node.name, out_shapes.size(), node.outputs.size()));
        }

        for (std::size_t i = 0; i < node.outputs.size(); ++i) {
            if (!node.outputs[i].empty()) {
                shapes[node.outputs[i]] = out_shapes[i];
            }
        }
    }

    out = std::move(shapes);
    return Status::ok_value();
}

}  // namespace onnxcc