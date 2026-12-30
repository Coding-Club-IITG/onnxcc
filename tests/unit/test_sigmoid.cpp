#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "onnxcc/operators/builtin_ops.h"
#include "onnxcc/operators/sigmoid.h"
#include "test_graph_builder.h"

namespace onnxcc {
namespace {

TEST(Sigmoid, RegisteredAndComputesValues) {

    // 1. Confirm Sigmoid is registered in OpRegistry via register_builtin_ops.
    OpRegistry registry;
    register_builtin_ops(registry);
    const OpCompiler* compiler = registry.get("Sigmoid");
    ASSERT_NE(compiler, nullptr);
    EXPECT_EQ(compiler->name(), "Sigmoid");

    // 2. Build a 1 node Sigmoid graph and give input "x" shape [2, 2].
    const Graph graph = TestGraphBuilder().add_node("Sigmoid", {"x"}, {"y"}).build();
    const Node& node = graph.nodes[0];
    const TensorShapeMap shapes{{"x", TensorShape{{2, 2}}}};

    // 3. Validate the node and confirm output shape matches input shape [2, 2].
    ASSERT_TRUE(compiler->validate(node, graph, shapes).ok());
    const std::vector<TensorShape> out_shapes = compiler->infer_shape(node, graph, shapes);
    ASSERT_EQ(out_shapes.size(), 1u);
    EXPECT_EQ(out_shapes[0].dims, (std::vector<std::int64_t>{2, 2}));

    // 4. Pre-fill output with 9.0f (outside (0, 1)) to prove every element is overwritten.
    float in_values[4] = {-2.0f, 0.0f, 1.0f, 2.0f};
    float out_values[4] = {9.0f, 9.0f, 9.0f, 9.0f};
    TensorView in(reinterpret_cast<std::byte*>(in_values), sizeof(in_values),
                  shapes.at("x"), DataType::FLOAT32);
    TensorView out(reinterpret_cast<std::byte*>(out_values), sizeof(out_values),
                   out_shapes[0], DataType::FLOAT32);
    std::vector<TensorView*> outputs{&out};

    // 5. Compile and execute the Sigmoid kernel.
    std::unique_ptr<OpKernel> kernel = compiler->compile(node, graph, shapes);
    ASSERT_NE(kernel, nullptr);
    kernel->execute({&in}, outputs);

    // 6. Compare against computed 1 / (1 + exp(-x)) values within 1e-5.
    const float expected[4] = {0.11920292f, 0.5f, 0.73105858f, 0.88079708f};
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(out_values[i], expected[i], 1e-5f);
    }
}

// Large |x| must stay finite instead of overflowing exp(-x) to inf or NaN.
TEST(Sigmoid, ExtremeInputsStayFinite) {

    // 1. Build a 4-element Sigmoid node.
    const std::unique_ptr<OpCompiler> compiler = make_sigmoid_compiler();
    const Graph graph = TestGraphBuilder().add_node("Sigmoid", {"x"}, {"y"}).build();
    const TensorShapeMap shapes{{"x", TensorShape{{4}}}};

    // 2. Test larger  values.
    //    Pre-fill output with 0.5f so a pass proves values were actually updated.
    float in_values[4] = {100.0f, -100.0f, 1000.0f, -1000.0f};
    float out_values[4] = {0.5f, 0.5f, 0.5f, 0.5f};

    TensorView in(reinterpret_cast<std::byte*>(in_values), sizeof(in_values),
                  shapes.at("x"), DataType::FLOAT32);
    TensorView out(reinterpret_cast<std::byte*>(out_values), sizeof(out_values),
                   shapes.at("x"), DataType::FLOAT32);
    std::vector<TensorView*> outputs{&out};

    // 3. Execute and verify none overflowed to inf or NaN.
    compiler->compile(graph.nodes[0], graph, shapes)->execute({&in}, outputs);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(std::isfinite(out_values[i]));
    }

    // 4. Positive extremes saturate to 1.0f; negative extremes saturate to 0.0f.
    EXPECT_FLOAT_EQ(out_values[0], 1.0f);
    EXPECT_NEAR(out_values[1], 0.0f, 1e-6f);
    EXPECT_FLOAT_EQ(out_values[2], 1.0f);
    EXPECT_FLOAT_EQ(out_values[3], 0.0f);
}

// Verify NaN propagates through Sigmoid instead of being masked as a finite value.

TEST(Sigmoid, PreservesNaN) {

    // 1. Build a 1 element Sigmoid node.
    const std::unique_ptr<OpCompiler> compiler = make_sigmoid_compiler();
    const Graph graph = TestGraphBuilder().add_node("Sigmoid", {"x"}, {"y"}).build();
    const TensorShapeMap shapes{{"x", TensorShape{{1}}}};

    // 2. Feed NaN in; pre-fill output with 0.0f so a pass proves NaN was written.
    float in_val = std::numeric_limits<float>::quiet_NaN();
    float out_val = 0.0f;
    TensorView in(reinterpret_cast<std::byte*>(&in_val), sizeof(in_val),
                  shapes.at("x"), DataType::FLOAT32);
    TensorView out(reinterpret_cast<std::byte*>(&out_val), sizeof(out_val),
                   shapes.at("x"), DataType::FLOAT32);
    std::vector<TensorView*> outputs{&out};

    // 3. Check with std::isnan 
    compiler->compile(graph.nodes[0], graph, shapes)->execute({&in}, outputs);
    EXPECT_TRUE(std::isnan(out_val));
}

// Verify validate() returns an error Status (instead of crashing) on bad nodes.

TEST(Sigmoid, ValidateRejectsBadNodes) {
    const std::unique_ptr<OpCompiler> compiler = make_sigmoid_compiler();
    const TensorShapeMap shapes{{"x", TensorShape{{2}}}};

    // Wrong input count (2 instead of 1).
    const Graph two_inputs = TestGraphBuilder().add_node("Sigmoid", {"x", "z"}, {"y"}).build();
    EXPECT_FALSE(compiler->validate(two_inputs.nodes[0], two_inputs, shapes).ok());

    // Wrong output count (2 instead of 1).
    const Graph two_outputs = TestGraphBuilder().add_node("Sigmoid", {"x"}, {"y1", "y2"}).build();
    EXPECT_FALSE(compiler->validate(two_outputs.nodes[0], two_outputs, shapes).ok());

    // Empty input name (absent optional input is invalid for Sigmoid).
    const Graph empty_input = TestGraphBuilder().add_node("Sigmoid", {""}, {"y"}).build();
    EXPECT_FALSE(compiler->validate(empty_input.nodes[0], empty_input, shapes).ok());

    // Missing input shape in the shape map.
    const Graph missing_shape = TestGraphBuilder().add_node("Sigmoid", {"x"}, {"y"}).build();
    EXPECT_FALSE(compiler->validate(missing_shape.nodes[0], missing_shape, {}).ok());
}

}  // namespace
}  // namespace onnxcc