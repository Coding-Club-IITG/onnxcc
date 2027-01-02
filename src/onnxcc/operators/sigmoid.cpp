#include "onnxcc/operators/sigmoid.h"

#include <cmath>
#include <cstddef>
#include <format>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace onnxcc {
namespace {

class SigmoidKernel final : public OpKernel {
public:
    void execute(const std::vector<TensorView*>& inputs,
                 std::vector<TensorView*>& outputs) override {
        // outputs[0] points to pre-allocated memory in the arena.
        const std::span<const float> in = std::as_const(*inputs[0]).as<float>(); //read-only input float window.
        const std::span<float> out = outputs[0]->as<float>(); //write window for output

        // Split by sign so std::exp never receives a large positive value and overflows.
        // For NaN, x >= 0 is false, so it goes through the else branch and stays NaN.
        for (std::size_t i = 0; i < in.size(); ++i) {
            const float x = in[i];
            if (x >= 0.0f) {
                out[i] = 1.0f / (1.0f + std::exp(-x));
            } 
            else {
                const float z = std::exp(x);
                out[i] = z / (1.0f + z);
            }
        }
    }
};

class SigmoidCompiler final : public OpCompiler {
public:
    Status validate(const Node& node, const Graph&, const TensorShapeMap& shapes) const override {
        
        // Sigmoid must have exactly 1 input and 1 output.
        if (node.inputs.size() != 1 || node.outputs.size() != 1) {
            return Status::error(std::format(
                "node '{}': Sigmoid needs 1 input and 1 output, got {} and {}",
                node.name, node.inputs.size(), node.outputs.size()));
        }
        
        // Empty input name marks an absent optional input (invalid for Sigmoid).
        if (node.inputs[0].empty()) {
            return Status::error(std::format(
                "node '{}': Sigmoid input name is empty", node.name));
        }
        
        // Input tensor must have a known shape in the shape map.
        if (!shapes.contains(node.inputs[0])) {
            return Status::error(std::format(
                "node '{}': no shape for input '{}'", node.name, node.inputs[0]));
        }
        return Status::ok_value();
    }

    std::unique_ptr<OpKernel> compile(const Node&, const Graph&, const TensorShapeMap&) const override {
        // Sigmoid has no attributes or weights to copy from Node or Graph.
        return std::make_unique<SigmoidKernel>();
    }

    std::vector<TensorShape> infer_shape(const Node& node, const Graph&, const TensorShapeMap& shapes) const override {
        // Sigmoid doesn't change shape: output shape equals input shape.
        return {shapes.at(node.inputs[0])};
    }

    std::string_view name() const override { return "Sigmoid"; }
};

} // namespace

std::unique_ptr<OpCompiler> make_sigmoid_compiler() {
    return std::make_unique<SigmoidCompiler>();
}

}  // namespace onnxcc