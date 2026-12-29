#include "onnxcc/operators/relu.h"

#include <cstddef>
#include <format>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace onnxcc {
namespace {

class ReluKernel final : public OpKernel {
public:
    void execute(const std::vector<TensorView*>& inputs,
                 std::vector<TensorView*>& outputs) override {
        // outputs[0] points to pre-allocated memory in the arena.
        const std::span<const float> in = std::as_const(*inputs[0]).as<float>(); //read-only input float window.
        const std::span<float> out = outputs[0]->as<float>(); //write window for output

        // Reference scalar loop: keep positive values,negatives to 0.
        for (std::size_t i = 0; i < in.size(); ++i) {
            out[i] = in[i] < 0.0f ? 0.0f : in[i];
        }
    }
};

class ReluCompiler final : public OpCompiler {
public:
    Status validate(const Node& node, const Graph&,
                    const TensorShapeMap& shapes) const override {
        // Relu must have exactly 1 input and 1 output.
        if (node.inputs.size() != 1 || node.outputs.size() != 1) {
            return Status::error(std::format(
                "node '{}': Relu needs 1 input and 1 output, got {} and {}",
                node.name, node.inputs.size(), node.outputs.size()));
        }
        // Empty input name marks an absent optional input (invalid for Relu).
        if (node.inputs[0].empty()) {
            return Status::error(std::format(
                "node '{}': Relu input name is empty", node.name));
        }
        // Input tensor must have a known shape in the shape map.
        if (!shapes.contains(node.inputs[0])) {
            return Status::error(std::format(
                "node '{}': no shape for input '{}'", node.name, node.inputs[0]));
        }
        return Status::ok_value();
    }

    std::unique_ptr<OpKernel> compile(const Node&, const Graph&,const TensorShapeMap&) const override {
        // Relu has no attributes or weights to copy from Node or Graph.
        return std::make_unique<ReluKernel>();
    }

    std::vector<TensorShape> infer_shape(const Node& node, const Graph&,
                                         const TensorShapeMap& shapes) const override {
        // Relu doesn't change shape: output shape equals input shape.
        return {shapes.at(node.inputs[0])};
    }

    std::string_view name() const override { return "Relu"; }
};

}  // namespace

std::unique_ptr<OpCompiler> make_relu_compiler() {
    return std::make_unique<ReluCompiler>();
}

}  // namespace onnxcc