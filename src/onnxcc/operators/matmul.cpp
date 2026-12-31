#include "onnxcc/operators/matmul.h"

#include <cstddef>
#include <format>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace onnxcc {
namespace {

// Plain scalar reference kernel for MatMul
class MatMulKernel final : public OpKernel {
public:
    void execute(const std::vector<TensorView*>& inputs,
                 std::vector<TensorView*>& outputs) override {
        const std::span<const float> a = std::as_const(*inputs[0]).as<float>();
        const std::span<const float> b = std::as_const(*inputs[1]).as<float>();
        const std::span<float> c = outputs[0]->as<float>();

        const auto m = static_cast<std::size_t>(inputs[0]->shape().dims[0]);
        const auto k = static_cast<std::size_t>(inputs[0]->shape().dims[1]);
        const auto n = static_cast<std::size_t>(inputs[1]->shape().dims[1]);

        // a -> [m,k] and b -> [k,n] therefore, c -> [m,n]
        for (std::size_t i = 0; i < m; i++) {
            for (std::size_t j = 0; j < n; j++) {
                float sum = 0.0f;
                for (std::size_t p = 0; p < k; p++) {
                    sum += a[i * k + p] * b[n * p + j];
                }
                c[i * n + j] = sum;
            }
        }
    }
};

class MatMulCompiler final : public OpCompiler {
public:
    // check that the node has 2 inputs and 1 output, input shapes are known
    // and that the input shapes can be multiplied
    Status validate(const Node& node, const Graph&, const TensorShapeMap& shapes) const override {
        if (node.inputs.size() != 2 || node.outputs.size() != 1) {
            return Status::error(std::format("node '{}': MatMul needs 2 inputs and 1 output, got {} and {}",
                                             node.name, node.inputs.size(), node.outputs.size()));
        }
        if (node.inputs[0].empty() || node.inputs[1].empty()) {
            return Status::error(std::format("node '{}': MatMul has an empty input name", node.name));
        }
        if (!shapes.contains(node.inputs[0]) || !shapes.contains(node.inputs[1])) {
            return Status::error(std::format("node '{}': no shape for input '{}' or '{}'",
                                             node.name, node.inputs[0], node.inputs[1]));
        }
        const TensorShape& a = shapes.at(node.inputs[0]);
        const TensorShape& b = shapes.at(node.inputs[1]);
        if (a.dims.size() != 2 || b.dims.size() != 2 || a.is_dynamic() || b.is_dynamic()) {
            return Status::error(std::format("node '{}': MatMul inputs must be static 2D, got {} and {}",
                                             node.name, a.to_string(), b.to_string()));
        }
        if (a.dims[1] != b.dims[0]) {
            return Status::error(std::format("node '{}': MatMul inner dimensions differ, {} x {}",
                                             node.name, a.to_string(), b.to_string()));
        }
        return Status::ok_value();
    }

    std::unique_ptr<OpKernel> compile(const Node&, const Graph&, const TensorShapeMap&) const override {
        return std::make_unique<MatMulKernel>();
    }

    std::vector<TensorShape> infer_shape(const Node& node, const Graph&,
                                         const TensorShapeMap& shapes) const override {
        const TensorShape& a = shapes.at(node.inputs[0]);
        const TensorShape& b = shapes.at(node.inputs[1]);
        return {TensorShape{{a.dims[0], b.dims[1]}}};
    }

    std::string_view name() const override {
        return "MatMul";
    }
};

}  // namespace

std::unique_ptr<OpCompiler> make_matmul_compiler() {
    return std::make_unique<MatMulCompiler>();
}

}  // namespace onnxcc