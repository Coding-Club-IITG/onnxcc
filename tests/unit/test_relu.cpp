#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <cmath>
#include <limits>

#include "onnxcc/operators/builtin_ops.h"
#include "onnxcc/operators/relu.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

TEST(Relu, RegisteredAndComputesElementwise) {
    // 1. Confirm Relu is registered in OpRegistry via register_builtin_ops.
    OpRegistry registry;
    register_builtin_ops(registry);
    const OpCompiler* compiler = registry.get("Relu");
    ASSERT_NE(compiler, nullptr);
    EXPECT_EQ(compiler->name(), "Relu");

    // 2. Build a tiny 1-node Relu graph and provide input shape [2, 3].
    const Graph graph = TestGraphBuilder().add_node("Relu", {"x"}, {"y"}).build();
    const Node& node = graph.nodes[0];
    const TensorShapeMap shapes{{"x", TensorShape{{2, 3}}}};

    // 3. Validate and infer output shape (must match input shape [2, 3]).
    ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());
    const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);
    ASSERT_EQ(out_shapes.size(), 1u);
    EXPECT_EQ(out_shapes[0].dims, (std::vector<std::int64_t>{2, 3}));

    // 4. Wrap raw float arrays as TensorViews (simulating arena memory).
    float in_values[6] = {-3.5f, 0.0f, 1.25f, -0.01f, 4.0f, -100.0f};
    float out_values[6] = {9.0f, 9.0f, 9.0f, 9.0f, 9.0f, 9.0f};  // pre-filled to prove overwrite
    TensorView in(reinterpret_cast<std::byte*>(in_values), sizeof(in_values),
                  shapes.at("x"), DataType::FLOAT32);
    TensorView out(reinterpret_cast<std::byte*>(out_values), sizeof(out_values),
                   out_shapes[0], DataType::FLOAT32);
    std::vector<TensorView*> outputs{&out};

    // 5. Compile and execute the kernel.
    std::unique_ptr<OpKernel> kernel = compiler->compile(node, graph, shapes);
    ASSERT_NE(kernel, nullptr);
    kernel->execute({&in}, outputs);

    // 6. Check every element.
    const float expected[6] = {0.0f, 0.0f, 1.25f, 0.0f, 4.0f, 0.0f};
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(out_values[i], expected[i]);
    }
}

// Verify validate() returns an error Status (instead of crashing) on bad nodes.
TEST(Relu, ValidateRejectsBadNodes) {
    const std::unique_ptr<OpCompiler> compiler = make_relu_compiler();
    const TensorShapeMap shapes{{"x", TensorShape{{2}}}};

    const Graph two_inputs = TestGraphBuilder().add_node("Relu", {"x", "z"}, {"y"}).build();
    EXPECT_FALSE(compiler->validate(two_inputs.nodes[0], two_inputs, shapes).ok());

    const Graph two_outputs = TestGraphBuilder().add_node("Relu", {"x"}, {"y1", "y2"}).build();
    EXPECT_FALSE(compiler->validate(two_outputs.nodes[0], two_outputs, shapes).ok());

    const Graph empty_input = TestGraphBuilder().add_node("Relu", {""}, {"y"}).build();
    EXPECT_FALSE(compiler->validate(empty_input.nodes[0], empty_input, shapes).ok());

    const Graph missing_shape = TestGraphBuilder().add_node("Relu", {"x"}, {"y"}).build();
    EXPECT_FALSE(compiler->validate(missing_shape.nodes[0], missing_shape, {}).ok());
}

// Verify NaN propagates through Relu 
TEST(Relu, PreservesNaN) {
    // 1. Build a 1 element Relu node with shape [1].
    const std::unique_ptr<OpCompiler> compiler = make_relu_compiler();
    const Graph graph = TestGraphBuilder().add_node("Relu", {"x"}, {"y"}).build();
    const TensorShapeMap shapes{{"x", TensorShape{{1}}}};

    // 2. Feed NaN in; pre-fill output with 0.0f so a passing test proves NaN was written.
    float in_val = std::numeric_limits<float>::quiet_NaN();
    float out_val = 0.0f;
    TensorView in(reinterpret_cast<std::byte*>(&in_val), sizeof(in_val),
                  shapes.at("x"), DataType::FLOAT32);
    TensorView out(reinterpret_cast<std::byte*>(&out_val), sizeof(out_val),
                   shapes.at("x"), DataType::FLOAT32);
    std::vector<TensorView*> outputs{&out};

    // 3. Run Relu and check with std::isnan (EXPECT_EQ fails because NaN == NaN is false).
    compiler->compile(graph.nodes[0], graph, shapes)->execute({&in}, outputs);
    EXPECT_TRUE(std::isnan(out_val));
}

}  // namespace
}  // namespace onnxcc