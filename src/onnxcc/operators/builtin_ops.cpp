#include "onnxcc/operators/builtin_ops.h"

#include "onnxcc/operators/relu.h"  // ReluCompiler + ReluKernel
#include "onnxcc/operators/sigmoid.h" //SigmoidCompiler + SigmoidKernel
#include "onnxcc/operators/matmul.h"  // MatMulCompiler + MatMulKernel


#include <algorithm>
#include <format>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace onnxcc {
namespace {

// A dummy operator that copies its input to its output. It is only used to test the registry
class DummyKernel final : public OpKernel {
public:
    void execute(const std::vector<TensorView*>& inputs, std::vector<TensorView*>& outputs) override {
        const std::span<const float> in = std::as_const(*inputs[0]).as<float>();
        const std::span<float> out = outputs[0]->as<float>();
        std::copy(in.begin(), in.end(), out.begin());
    }
};

class DummyCompiler final : public OpCompiler {
public:
    // check that the node has 1 input and 1 output, and that the input shape is known
    Status validate(const Node& node, const Graph&, const TensorShapeMap& shapes) const override {
        if (node.inputs.size() != 1 || node.outputs.size() != 1) {
            return Status::error(std::format("node '{}': Dummy needs 1 input and 1 output, got {} and {}",
                                             node.name, node.inputs.size(), node.outputs.size()));
        }
        if (!shapes.contains(node.inputs[0])) {
            return Status::error(std::format("node '{}': no shape for input '{}'", node.name, node.inputs[0]));
        }
        return Status::ok_value();
    }

    // returns a kernel that copies its input to its output
    std::unique_ptr<OpKernel> compile(const Node&, const Graph&, const TensorShapeMap&) const override {
        return std::make_unique<DummyKernel>();
    }

    // the output shape is the same as the input shape
    std::vector<TensorShape> infer_shape(const Node& node, const Graph&, const TensorShapeMap& shapes) const override {
        return {shapes.at(node.inputs[0])};
    }

    // gives the operator name, used in error messages and diagnostics
    std::string_view name() const override { return "Dummy"; }
};

void add(OpRegistry& registry, std::string op_type, std::unique_ptr<OpCompiler> compiler) {
    const Status status = registry.register_op(std::move(op_type), std::move(compiler));
    if (!status.ok()) {
        throw std::logic_error(std::string(status.message()));
    }
}

}  // namespace

// Registers every built-in operator.
void register_builtin_ops(OpRegistry& registry) {
    add(registry, "Dummy", std::make_unique<DummyCompiler>());
    add(registry, "Relu", make_relu_compiler());  // register Relu
    add(registry, "Sigmoid", make_sigmoid_compiler()); //register Sigmoid
    add(registry, "MatMul", make_matmul_compiler());  // register MatMul
}

}  // namespace onnxcc